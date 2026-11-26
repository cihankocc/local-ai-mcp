"""Bridge to the user's NeuroGraph-DQ compiler sandbox, knowledge graph, and sleep consolidator."""

from __future__ import annotations

import contextlib
import importlib
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import config, cpp_sandbox, runtimes

_SANDBOX_SINGLETON: Any = None


def _import_neurograph_module(module_name: str) -> Any:
    """Import a module from NEUROGRAPH_DIR while guarding MCP stdout."""
    ng_dir = str(config.NEUROGRAPH_DIR)
    if ng_dir not in sys.path:
        sys.path.insert(0, ng_dir)
    with contextlib.redirect_stdout(sys.stderr):
        return importlib.import_module(module_name)


def _get_sandbox() -> Any:
    global _SANDBOX_SINGLETON
    if _SANDBOX_SINGLETON is None:
        mod = _import_neurograph_module("compiler_sandbox")
        with contextlib.redirect_stdout(sys.stderr):
            _SANDBOX_SINGLETON = mod.CompilerSandbox()
    return _SANDBOX_SINGLETON


def _get_router() -> tuple[Any, dict[int, str], dict[int, str], str]:
    mod = _import_neurograph_module("chat_my_model")
    dataset_path = str(config.NEUROGRAPH_DIR / "train_master_dataset.jsonl")
    dq_state_path = str(config.NEUROGRAPH_DIR / "trained_model_lora" / "neurograph_dq_state.pt")
    with contextlib.redirect_stdout(sys.stderr):
        router = mod.ConceptGraphDijkstraRouter(dataset_path, dq_state_path)
    return router, mod.CONCEPT_NAMES, mod.DOMAIN_NAMES, mod.SYSTEM_PROMPT


def get_neurograph_status() -> dict[str, Any]:
    """Inspect NeuroGraph-DQ project files and dataset size."""
    ng_dir = config.NEUROGRAPH_DIR
    files = {
        "compiler_sandbox": ng_dir / "compiler_sandbox.py",
        "chat_my_model": ng_dir / "chat_my_model.py",
        "dream_consolidate": ng_dir / "dream_consolidate.py",
        "dataset": ng_dir / "train_master_dataset.jsonl",
        "lora_adapter": ng_dir / "trained_model_lora" / "adapter_model.safetensors",
        "dq_state": ng_dir / "trained_model_lora" / "neurograph_dq_state.pt",
    }
    status: dict[str, Any] = {
        "available": ng_dir.exists() and files["compiler_sandbox"].exists(),
        "directory": str(ng_dir),
        "files": {},
        "dataset_nodes": 0,
    }
    for key, p in files.items():
        exists = p.exists()
        status["files"][key] = {
            "exists": exists,
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if exists else 0.0,
        }

    ds = files["dataset"]
    if ds.exists():
        with ds.open("r", encoding="utf-8", errors="replace") as fh:
            status["dataset_nodes"] = sum(1 for line in fh if line.strip())

    status["two_stage_sandbox"] = cpp_sandbox.get_two_stage_sandbox_status()
    return status


def verify_c_cpp_code(
    code: str,
    lang: str = "c",
    execute_if_main: bool = True,
    strict_warnings: bool = False,
    benchmark: bool = False,
    bench_repeats: int = 7,
    pin_cpu_core: int = 2,
    baseline_code: str | None = None,
    harness_code: str | None = None,
) -> dict[str, Any]:
    """Verify and profile C/C++ code using the 2-stage WSL GCC sandbox (ASan safety + clean -O3 perf)."""
    ts_status = cpp_sandbox.get_two_stage_sandbox_status()
    if ts_status.get("available"):
        return cpp_sandbox.verify_two_stage(
            code=code,
            lang=lang,
            execute_if_main=execute_if_main,
            strict_warnings=strict_warnings,
            benchmark=benchmark,
            bench_repeats=bench_repeats,
            pin_cpu_core=pin_cpu_core,
            baseline_code=baseline_code,
            harness_code=harness_code,
        )

    sandbox = _get_sandbox()
    with contextlib.redirect_stdout(sys.stderr):
        res = sandbox.verify_and_profile(code, lang=lang, execute_if_main=execute_if_main)
        payload = res.to_dict()
        payload["pipeline"] = "legacy_compiler_sandbox"
        return payload


def route_concept_query(query: str) -> dict[str, Any]:
    """Route a systems/C/C++ query through the 3-hop geodesic concept graph and Min-Plus Dijkstra."""
    router, concept_names, domain_names, _ = _get_router()
    with contextlib.redirect_stdout(sys.stderr):
        dom_id, start_c, mid_c, target_c, layer_path, ref_snippet, beta_conf, route_ms = (
            router.route_query(query)
        )
    return {
        "ok": True,
        "domain_id": dom_id,
        "domain_name": domain_names.get(dom_id, f"Domain {dom_id}"),
        "concept_chain": [
            {"id": start_c, "name": concept_names.get(start_c, f"Concept {start_c}")},
            {"id": mid_c, "name": concept_names.get(mid_c, f"Concept {mid_c}")},
            {"id": target_c, "name": concept_names.get(target_c, f"Concept {target_c}")},
        ],
        "layer_corridor": layer_path,
        "beta_confidence": round(float(beta_conf), 4),
        "ref_snippet": ref_snippet,
        "route_ms": round(float(route_ms), 2),
    }


def distill_solution(
    user_query: str,
    verified_response: str,
    domain_id: int | None = None,
    concept_node: int | None = None,
    verify_code_first: bool = True,
) -> dict[str, Any]:
    """Verify (optional) and append a deduplicated solution node to train_master_dataset.jsonl."""
    sandbox = _get_sandbox()
    router, _, _, system_prompt = _get_router()

    verification: dict[str, Any] | None = None
    if verify_code_first:
        with contextlib.redirect_stdout(sys.stderr):
            lang, code_block = sandbox.extract_code_block(verified_response)
        if code_block:
            verification = verify_c_cpp_code(code_block, lang=lang, execute_if_main=True)
            if not verification.get("success"):
                return {
                    "ok": False,
                    "added": False,
                    "rejected": True,
                    "reason": "Code failed compiler/sanitizer verification.",
                    "verification": verification,
                }

    if domain_id is None or concept_node is None:
        with contextlib.redirect_stdout(sys.stderr):
            inferred_dom, inferred_concept, *_ = router.route_query(user_query)
        if domain_id is None:
            domain_id = inferred_dom
        if concept_node is None:
            concept_node = inferred_concept

    with contextlib.redirect_stdout(sys.stderr):
        added, total_nodes = router.autonomous_grow_knowledge_graph(
            system_prompt, user_query, verified_response, int(domain_id), int(concept_node)
        )

    return {
        "ok": True,
        "added": bool(added),
        "total_nodes": int(total_nodes),
        "domain_id": int(domain_id),
        "concept_node": int(concept_node),
        "verification": verification,
    }


def run_sleep_consolidation(
    steps: int = 3,
    dry_run: bool = True,
    target_concept: int | None = None,
) -> dict[str, Any]:
    """Run dream_consolidate.py in an isolated subprocess after freeing Ollama VRAM."""
    unload_res = runtimes.ollama_unload_all()
    script_path = config.NEUROGRAPH_DIR / "dream_consolidate.py"
    if not script_path.exists():
        return {"ok": False, "error": f"dream_consolidate.py not found at {script_path}"}

    cmd = [config.PYTHON_EXE, str(script_path), "--steps", str(max(1, int(steps)))]
    if dry_run:
        cmd.append("--dry-run")
    if target_concept is not None:
        cmd.extend(["--target-concept", str(int(target_concept))])

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(config.NEUROGRAPH_DIR),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        timeout=240.0,
        creationflags=runtimes._win_creationflags(),
    )
    elapsed_s = round(time.perf_counter() - t0, 2)
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""

    peak_vram_mb = None
    peak_vram_gb = None
    vram_match = re.search(
        r"Tepe VRAM Tüketimi\s*:\s*([\d\.]+)\s*MB\s*\(([\d\.]+)\s*GB", stdout
    )
    if vram_match:
        peak_vram_mb = float(vram_match.group(1))
        peak_vram_gb = float(vram_match.group(2))

    avg_loss = None
    loss_match = re.search(r"Ortalama Loss:\s*([\d\.]+)", stdout)
    if loss_match:
        avg_loss = float(loss_match.group(1))

    parsed_concept = target_concept
    concept_name = None
    concept_match = re.search(r"Pekiştirilen Kavram:\s*#(\d+)\s*-\s*(.+)", stdout)
    if concept_match:
        parsed_concept = int(concept_match.group(1))
        concept_name = concept_match.group(2).strip()

    corridor_path = None
    corridor_match = re.search(r"Dijkstra Yolu\s*:\s*(\[[^\]]+\])", stdout)
    if corridor_match:
        corridor_path = corridor_match.group(1)

    return {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "dry_run": bool(dry_run),
        "steps": int(steps),
        "unloaded_ollama_models": unload_res.get("unloaded", []),
        "target_concept": parsed_concept,
        "concept_name": concept_name,
        "corridor_path": corridor_path,
        "avg_loss": avg_loss,
        "peak_vram_mb": peak_vram_mb,
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": elapsed_s,
        "stdout_tail": "\n".join(stdout.splitlines()[-15:]),
        "stderr_tail": "\n".join(stderr.splitlines()[-10:]) if stderr.strip() else "",
    }
