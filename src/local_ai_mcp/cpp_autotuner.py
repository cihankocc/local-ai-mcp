"""Closed-loop hardware-in-the-loop C/C++ kernel autotuner combining CUDA warp surrogate + WSL GCC."""

from __future__ import annotations

import itertools
import random
import re
import time
from typing import Any

from . import cpp_sandbox, gpu_optimizer
from .memory import EpisodicMemory

_MACRO_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _inject_defines(code: str, params: dict[str, int]) -> str:
    defines = "\n".join(f"#define {k} {int(v)}" for k, v in params.items())
    return f"{defines}\n{code}"


def _surrogate_suggest_next(
    dim: int,
    upper_bounds: list[int],
    observed_x: list[list[float]],
    observed_y: list[float],
    unvisited: list[tuple[int, ...]],
    seed: int,
) -> tuple[tuple[int, ...], str]:
    """Run RTX 4050 CUDA WOA over an IDW+UCB surrogate fitted on verified timing runs."""
    import torch

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    try:
        torch.manual_seed(int(seed))
        if use_cuda:
            torch.cuda.init()
            torch.cuda.manual_seed_all(int(seed))

        x_obs = torch.tensor(observed_x, dtype=torch.float32, device=device)
        y_obs = torch.tensor(observed_y, dtype=torch.float32, device=device)
        y_span = float(torch.std(y_obs).item()) if len(observed_y) > 1 else max(1.0, float(observed_y[0]) * 0.1)
        ucb_beta = max(0.05, 0.15 * y_span)

        def eval_surrogate(pos: Any) -> Any:
            diff = pos.unsqueeze(1) - x_obs.unsqueeze(0)
            dist2 = (diff * diff).sum(dim=-1)
            weights = 1.0 / (dist2 + 1e-3)
            pred = (weights * y_obs.unsqueeze(0)).sum(dim=-1) / weights.sum(dim=-1)
            min_dist = torch.sqrt(dist2.min(dim=-1).values + 1e-6)
            return pred - ucb_beta * min_dist

        lb = torch.zeros((1, dim), dtype=torch.float32, device=device)
        ub = torch.tensor([float(u) for u in upper_bounds], dtype=torch.float32, device=device).unsqueeze(0)
        n = 128
        pos = lb + torch.rand((n, dim), dtype=torch.float32, device=device) * (ub - lb)
        obj = eval_surrogate(pos)
        _, best_pos, _, backend_used = gpu_optimizer._run_woa(
            pos,
            obj,
            eval_surrogate,
            lb,
            ub,
            selection="migration",
            iterations=30,
            rho=1.0 / 32.0,
            seed=seed,
        )

        cand = tuple(
            max(0, min(upper_bounds[d], int(round(best_pos[d]))))
            for d in range(dim)
        )
        unvisited_set = set(unvisited)
        if cand in unvisited_set:
            return cand, backend_used

        cand_tensor = torch.tensor(
            [[float(v) for v in tup] for tup in unvisited],
            dtype=torch.float32,
            device=device,
        )
        scores = eval_surrogate(cand_tensor)
        best_idx = int(torch.argmin(scores).item())
        return unvisited[best_idx], backend_used
    finally:
        if use_cuda:
            torch.cuda.empty_cache()


def autotune_cpp_kernel(
    code: str,
    harness_code: str,
    param_space: dict[str, list[int]],
    lang: str = "cpp",
    max_evals: int = 12,
    bench_repeats: int = 5,
    pin_cpu_core: int = 2,
    strict_warnings: bool = False,
    seed: int = 42,
    record_to_memory: bool = False,
    project: str = "",
    memory: EpisodicMemory | None = None,
) -> dict[str, Any]:
    """Autotune `#define` C/C++ kernel parameters against ASan/UBSan + real `-O3` timings."""
    t0 = time.perf_counter()
    if not code or not code.strip():
        return {"ok": False, "error": "code must not be empty."}
    if not harness_code or not harness_code.strip():
        return {"ok": False, "error": "harness_code with MODE_VERIFY/MODE_BENCH is required."}
    if not isinstance(param_space, dict) or not param_space:
        return {"ok": False, "error": "param_space must map parameter names to non-empty integer lists."}

    keys: list[str] = []
    choices: dict[str, list[int]] = {}
    for raw_k, raw_vals in param_space.items():
        k = str(raw_k).strip()
        if not _MACRO_NAME_RE.match(k):
            return {"ok": False, "error": f"Invalid macro identifier '{raw_k}' in param_space."}
        if not isinstance(raw_vals, (list, tuple)) or not raw_vals:
            return {"ok": False, "error": f"param_space['{k}'] must be a non-empty list of integers."}
        dedup: list[int] = []
        for v in raw_vals:
            if isinstance(v, bool) or not isinstance(v, int):
                return {"ok": False, "error": f"param_space['{k}'] contains non-integer value: {v!r}"}
            if v not in dedup:
                dedup.append(int(v))
        keys.append(k)
        choices[k] = dedup

    budget = max(2, min(32, int(max_evals)))
    repeats = max(3, min(15, int(bench_repeats)))
    dim = len(keys)
    upper_bounds = [len(choices[k]) - 1 for k in keys]

    total_combos = 1
    for k in keys:
        total_combos *= len(choices[k])

    rng = random.Random(int(seed))
    if total_combos <= 4096:
        all_tuples = list(itertools.product(*[range(len(choices[k])) for k in keys]))
    else:
        sampled: set[tuple[int, ...]] = {(0,) * dim, tuple(upper_bounds)}
        while len(sampled) < 512:
            sampled.add(tuple(rng.randint(0, upper_bounds[d]) for d in range(dim)))
        all_tuples = sorted(sampled)

    unvisited: list[tuple[int, ...]] = list(all_tuples)
    evaluated: dict[tuple[int, ...], dict[str, Any]] = {}
    trials: list[dict[str, Any]] = []

    def _record_result(idx_tup: tuple[int, ...], phase: str, res: dict[str, Any]) -> dict[str, Any]:
        params = {keys[d]: choices[keys[d]][idx_tup[d]] for d in range(dim)}
        s1 = res.get("stage1_safety") or {}
        s2 = res.get("stage2_perf") or {}
        bench = s2.get("benchmark") or {}
        passed = bool(res.get("success")) and bench.get("median_us") is not None
        median_us = round(float(bench["median_us"]), 3) if passed else None
        trial = {
            "trial": len(trials) + 1,
            "phase": phase,
            "params": params,
            "passed": passed,
            "stage1_passed": bool(s1.get("passed")),
            "median_us": median_us,
            "iqr_pct": bench.get("iqr_pct") if passed else None,
            "vec_loops": int(s2.get("vec_loops", 0)) if s2 else 0,
            "packed_simd_insns": int(s2.get("packed_simd_insns", 0)) if s2 else 0,
            "reason": None
            if passed
            else (s1.get("report") or res.get("sanitizer_report") or res.get("compiler_stderr") or "Verification failed"),
        }
        evaluated[idx_tup] = trial
        if idx_tup in unvisited:
            unvisited.remove(idx_tup)
        trials.append(trial)
        return trial

    def evaluate_tuple(idx_tup: tuple[int, ...], phase: str) -> dict[str, Any]:
        params = {keys[d]: choices[keys[d]][idx_tup[d]] for d in range(dim)}
        cand_src = _inject_defines(code, params)
        res = cpp_sandbox.verify_two_stage(
            code=cand_src,
            lang=lang,
            execute_if_main=True,
            strict_warnings=strict_warnings,
            benchmark=True,
            bench_repeats=repeats,
            pin_cpu_core=pin_cpu_core,
            harness_code=harness_code,
        )
        return _record_result(idx_tup, phase, res)

    # 1. Phase A: Batch-parallel compile + serial pinned benchmark for baseline & exploration corners
    baseline_tup = (0,) * dim
    target_total = min(budget, len(all_tuples))
    k_explore = min(target_total, max(3, min(dim + 2, max(3, target_total // 2))))
    seed_candidates: list[tuple[int, ...]] = [
        tuple(upper_bounds),
        tuple(u // 2 for u in upper_bounds),
    ]
    for d in range(dim):
        if upper_bounds[d] > 0:
            probe = [0] * dim
            probe[d] = upper_bounds[d]
            seed_candidates.append(tuple(probe))
            if upper_bounds[d] > 1:
                probe_mid = [0] * dim
                probe_mid[d] = upper_bounds[d] // 2
                seed_candidates.append(tuple(probe_mid))

    explore_queue: list[tuple[tuple[int, ...], str]] = [(baseline_tup, "baseline")]
    queued_set: set[tuple[int, ...]] = {baseline_tup}
    remaining_pool = [t for t in unvisited if t != baseline_tup]

    for cand in seed_candidates:
        if len(explore_queue) >= k_explore:
            break
        if cand not in queued_set and cand in all_tuples:
            explore_queue.append((cand, "explore"))
            queued_set.add(cand)
            if cand in remaining_pool:
                remaining_pool.remove(cand)

    while len(explore_queue) < k_explore and remaining_pool:
        pick = rng.choice(remaining_pool)
        remaining_pool.remove(pick)
        explore_queue.append((pick, "explore"))
        queued_set.add(pick)

    batch_sources = [
        _inject_defines(code, {keys[d]: choices[keys[d]][tup[d]] for d in range(dim)})
        for tup, _ in explore_queue
    ]
    batch_results = cpp_sandbox.evaluate_cpp_batch_two_stage(
        candidates=batch_sources,
        lang=lang,
        harness_code=harness_code,
        strict_warnings=strict_warnings,
        bench_repeats=repeats,
        pin_cpu_core=pin_cpu_core,
    )
    baseline_trial: dict[str, Any] = {"params": {}, "passed": False, "median_us": None}
    for (tup, phase), res in zip(explore_queue, batch_results):
        tr = _record_result(tup, phase, res)
        if tup == baseline_tup:
            baseline_trial = tr

    # 3. Phase B: Closed-loop RTX 4050 CUDA WOA surrogate exploitation
    surrogate_backend = "none"
    while len(trials) < target_total and unvisited:
        passing_vals = [float(t["median_us"]) for t in trials if t["passed"] and t["median_us"] is not None]
        if passing_vals and any(u > 0 for u in upper_bounds):
            fail_penalty = max(passing_vals) * 4.0 + 100.0
            obs_x = [[float(idx) for idx in tup] for tup in evaluated.keys()]
            obs_y = [
                float(tr["median_us"]) if (tr["passed"] and tr["median_us"] is not None) else fail_penalty
                for tr in evaluated.values()
            ]
            next_tup, surrogate_backend = _surrogate_suggest_next(
                dim=dim,
                upper_bounds=upper_bounds,
                observed_x=obs_x,
                observed_y=obs_y,
                unvisited=unvisited,
                seed=int(seed) + len(trials) * 17,
            )
            evaluate_tuple(next_tup, "cuda_surrogate")
        else:
            evaluate_tuple(rng.choice(unvisited), "explore")

    passing_trials = [t for t in trials if t["passed"] and t["median_us"] is not None]
    failed_trials = [t for t in trials if not t["passed"]]

    if not passing_trials:
        return {
            "ok": False,
            "error": "All tested parameter combinations failed Stage 1 verification or benchmarking.",
            "lang": lang,
            "evaluated_count": len(trials),
            "passed_count": 0,
            "failed_count": len(failed_trials),
            "surrogate_backend": surrogate_backend,
            "trials": trials,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    leaderboard = sorted(
        passing_trials,
        key=lambda t: (float(t["median_us"]), -int(t["packed_simd_insns"])),
    )
    best = leaderboard[0]
    best_us = float(best["median_us"])

    base_us = float(baseline_trial["median_us"]) if baseline_trial["passed"] and baseline_trial["median_us"] is not None else None
    ref_us = base_us if base_us is not None else max(float(t["median_us"]) for t in passing_trials)
    speedup = round(ref_us / max(best_us, 1e-6), 3)

    best_define_flags = [f"-D{k}={int(v)}" for k, v in best["params"].items()]
    memory_ep_id: int | None = None
    if record_to_memory and memory is not None and speedup >= 1.03:
        rec = memory.record(
            title=f"cpp_autotune {' '.join(best_define_flags)} ({speedup:.2f}x)",
            problem=f"Tune {lang} kernel macros {list(keys)} for minimum runtime under ASan+UBSan gate",
            root_cause=f"Best verified macro configuration produced {best_us:.3f} us vs {ref_us:.3f} us reference",
            solution=f"Compile with {' '.join(best_define_flags)} ({best['packed_simd_insns']} packed SIMD insns)",
            kind="optimization",
            project=project or "cpp-autotune",
            tags=["cpp", "autotune", "simd"],
        )
        if rec.get("ok"):
            memory_ep_id = rec.get("episode_id")

    return {
        "ok": True,
        "lang": lang,
        "baseline_params": baseline_trial["params"],
        "baseline_passed": baseline_trial["passed"],
        "baseline_median_us": base_us,
        "best_params": best["params"],
        "best_define_flags": best_define_flags,
        "best_median_us": best_us,
        "speedup": speedup,
        "best_vec_loops": best["vec_loops"],
        "best_packed_simd": best["packed_simd_insns"],
        "evaluated_count": len(trials),
        "passed_count": len(passing_trials),
        "failed_count": len(failed_trials),
        "surrogate_backend": surrogate_backend,
        "leaderboard": leaderboard[:5],
        "trials": trials,
        "memory_episode_id": memory_ep_id,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
