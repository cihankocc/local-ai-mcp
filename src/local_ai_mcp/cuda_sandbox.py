"""RTX 4050 CUDA kernel compiler, PTXAS resource/occupancy profiler, verifier, and autotuner."""

from __future__ import annotations

import itertools
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import cpp_autotuner, gpu_optimizer, runtimes
from .memory import EpisodicMemory

_CUDA_STATUS_CACHE: dict[str, Any] | None = None
_MACRO_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_PTXAS_ENTRY_RE = re.compile(
    r"Compiling entry function '([^']+)' for '(sm_\d+)'",
    re.IGNORECASE,
)
_PTXAS_PROPS_RE = re.compile(
    r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads",
    re.IGNORECASE,
)
_PTXAS_USED_RE = re.compile(r"ptxas info\s*:\s*Used\s+(\d+)\s+registers(.*)", re.IGNORECASE)
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes smem", re.IGNORECASE)
_PTXAS_LMEM_RE = re.compile(r"(\d+)\s+bytes lmem", re.IGNORECASE)
_PTXAS_CMEM_RE = re.compile(r"(\d+)\s+bytes cmem\[0\]", re.IGNORECASE)

_CUDA_RUNTIME_ERR_RE = re.compile(
    r"(?:cudaError|CUDA_ERROR_|illegal memory access|invalid configuration argument|launch failure|VERIFY_FAIL)",
    re.IGNORECASE,
)
_WARNING_LINE_RE = re.compile(r"(?:\bwarning\b|#\d+-D)", re.IGNORECASE)

# Hardware limits per SM by compute capability (defaulting to Ada Lovelace SM 8.9 RTX 4050)
_ARCH_LIMITS: dict[str, dict[str, int]] = {
    "8.9": {"max_threads_sm": 1536, "max_warps_sm": 48, "max_blocks_sm": 24, "regs_sm": 65536, "max_regs_thread": 255, "max_smem_sm": 102400},
    "8.6": {"max_threads_sm": 1536, "max_warps_sm": 48, "max_blocks_sm": 16, "regs_sm": 65536, "max_regs_thread": 255, "max_smem_sm": 102400},
    "8.0": {"max_threads_sm": 2048, "max_warps_sm": 64, "max_blocks_sm": 32, "regs_sm": 65536, "max_regs_thread": 255, "max_smem_sm": 163840},
    "7.5": {"max_threads_sm": 1024, "max_warps_sm": 32, "max_blocks_sm": 16, "regs_sm": 65536, "max_regs_thread": 255, "max_smem_sm": 65536},
}


def get_cuda_sandbox_status(refresh: bool = False) -> dict[str, Any]:
    """Probe nvcc, MSVC vcvars64, and active NVIDIA GPU architecture."""
    global _CUDA_STATUS_CACHE
    if _CUDA_STATUS_CACHE is not None and not refresh:
        return dict(_CUDA_STATUS_CACHE)

    nvcc = gpu_optimizer._find_nvcc()
    vcvars = gpu_optimizer._find_vcvars64()
    gpu = runtimes.get_gpu_status()
    arch_code = gpu_optimizer.detect_cuda_arch_code()

    nvcc_version = ""
    if nvcc:
        try:
            proc = subprocess.run(
                [nvcc, "--version"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                timeout=8.0,
                creationflags=runtimes._win_creationflags(),
            )
            lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
            nvcc_version = lines[-1] if lines else ""
        except Exception:
            nvcc_version = ""

    msvc_ok = (os.name != "nt") or bool(vcvars)
    available = bool(nvcc and msvc_ok and gpu.get("available"))
    status = {
        "available": available,
        "nvcc_path": nvcc,
        "nvcc_version": nvcc_version,
        "vcvars64_found": bool(vcvars),
        "gpu_name": gpu.get("name"),
        "compute_cap": gpu.get("compute_cap") or "8.9",
        "sm_arch": gpu.get("sm_arch") or f"sm_{arch_code}",
        "arch_code": arch_code,
        "error": None if available else "nvcc, MSVC BuildTools, or CUDA GPU unavailable.",
    }
    _CUDA_STATUS_CACHE = status
    return dict(status)


def _estimate_occupancy(
    registers: int,
    smem_bytes: int,
    compute_cap: str = "8.9",
    block_size: int = 256,
) -> tuple[float, str, int]:
    """Compute theoretical SM occupancy percentage and primary limiter."""
    limits = _ARCH_LIMITS.get(compute_cap, _ARCH_LIMITS["8.9"])
    bs = max(32, min(1024, ((int(block_size) + 31) // 32) * 32))
    warps_per_block = max(1, (bs + 31) // 32)

    blocks_by_threads = max(1, limits["max_threads_sm"] // bs)
    blocks_by_warps = max(1, limits["max_warps_sm"] // warps_per_block)
    blocks_by_hw = limits["max_blocks_sm"]

    # Register allocation granularity on Ampere/Ada is 256 registers per warp
    if registers > 0:
        regs_per_warp = ((registers * 32 + 255) // 256) * 256
        warps_by_regs = limits["regs_sm"] // max(256, regs_per_warp)
        blocks_by_regs = warps_by_regs // warps_per_block
    else:
        blocks_by_regs = blocks_by_hw

    if smem_bytes > 0:
        smem_aligned = ((smem_bytes + 127) // 128) * 128
        blocks_by_smem = limits["max_smem_sm"] // max(128, smem_aligned)
    else:
        blocks_by_smem = blocks_by_hw

    candidates = {
        "threads_per_sm": min(blocks_by_threads, blocks_by_warps),
        "blocks_per_sm": blocks_by_hw,
        "registers": blocks_by_regs,
        "shared_memory": blocks_by_smem,
    }
    limiter = min(candidates, key=lambda k: candidates[k])
    active_blocks = max(0, candidates[limiter])
    active_warps = min(limits["max_warps_sm"], active_blocks * warps_per_block)
    occ_pct = round((active_warps / limits["max_warps_sm"]) * 100.0, 1)
    return occ_pct, limiter, active_blocks


def _clean_kernel_name(mangled: str) -> str:
    m = re.search(r"(?:_Z[NL]?\d+([A-Za-z_][A-Za-z0-9_]*)|(\d+[A-Za-z_][A-Za-z0-9_]*))", mangled)
    if m:
        raw = m.group(1) or m.group(2) or mangled
        return re.sub(r"^\d+", "", raw)
    return mangled


def parse_ptxas_verbose(
    output: str,
    compute_cap: str = "8.9",
    block_size: int = 256,
) -> list[dict[str, Any]]:
    """Parse `nvcc --ptxas-options=-v` diagnostics into structured per-kernel metrics."""
    kernels: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    def _finalize(cur: dict[str, Any]) -> None:
        occ, limiter, blocks_sm = _estimate_occupancy(
            registers=int(cur["registers"]),
            smem_bytes=int(cur["smem_bytes"]),
            compute_cap=compute_cap,
            block_size=block_size,
        )
        cur["theoretical_occupancy_pct"] = occ
        cur["occupancy_limiter"] = limiter
        cur["active_blocks_per_sm"] = blocks_sm
        cur["total_spill_bytes"] = int(cur["spill_stores"]) + int(cur["spill_loads"])
        kernels.append(cur)

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_entry = _PTXAS_ENTRY_RE.search(line)
        if m_entry:
            if current is not None:
                _finalize(current)
            mangled = m_entry.group(1)
            current = {
                "symbol": mangled,
                "name": _clean_kernel_name(mangled),
                "arch": m_entry.group(2),
                "registers": 0,
                "smem_bytes": 0,
                "cmem0_bytes": 0,
                "lmem_bytes": 0,
                "stack_bytes": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "total_spill_bytes": 0,
            }
            continue

        if current is None:
            continue

        m_props = _PTXAS_PROPS_RE.search(line)
        if m_props:
            current["stack_bytes"] = int(m_props.group(1))
            current["spill_stores"] = int(m_props.group(2))
            current["spill_loads"] = int(m_props.group(3))
            continue

        m_used = _PTXAS_USED_RE.search(line)
        if m_used:
            current["registers"] = int(m_used.group(1))
            rest = m_used.group(2)
            m_s = _PTXAS_SMEM_RE.search(rest)
            m_l = _PTXAS_LMEM_RE.search(rest)
            m_c = _PTXAS_CMEM_RE.search(rest)
            if m_s:
                current["smem_bytes"] = int(m_s.group(1))
            if m_l:
                current["lmem_bytes"] = int(m_l.group(1))
            if m_c:
                current["cmem0_bytes"] = int(m_c.group(1))

    if current is not None:
        _finalize(current)
    return kernels


def _extract_cu_code(raw: str) -> str:
    matches = re.findall(r"```(?:cuda|cu|cpp|c\+\+)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    if not matches:
        return raw.strip()
    return max(matches, key=len).strip()


def _prepend_defines(code: str, defines: dict[str, int] | None) -> str:
    if not defines:
        return code
    lines = [f"#define {k} {int(v)}" for k, v in defines.items()]
    return "\n".join(lines) + "\n" + code


def _run_nvcc_compile(
    nvcc: str,
    vcvars: str | None,
    arch_code: str,
    src_path: Path,
    out_path: Path,
    extra_flags: list[str],
    compile_only: bool = False,
    timeout_s: float = 45.0,
) -> subprocess.CompletedProcess[str]:
    msvc_env = gpu_optimizer.get_msvc_env()
    if msvc_env is not None:
        cuda_bin = str(Path(nvcc).parent)
        msvc_env["PATH"] = cuda_bin + os.pathsep + msvc_env.get("PATH", "")
        argv: list[str] = [nvcc]
        if compile_only:
            argv.append("-c")
        argv.extend(
            [
                "-O3",
                "--ptxas-options=-v",
                "-lineinfo",
                "-allow-unsupported-compiler",
                "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
                f"-gencode=arch=compute_{arch_code},code=sm_{arch_code}",
                *extra_flags,
                "-o",
                str(out_path),
                str(src_path),
            ]
        )
        return subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            env=msvc_env,
            timeout=timeout_s,
            creationflags=runtimes._win_creationflags(),
        )

    mode_flag = "-c " if compile_only else ""
    extra = " ".join(extra_flags)
    nvcc_cmd = (
        f'"{nvcc}" {mode_flag}-O3 --ptxas-options=-v -lineinfo '
        f'-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH '
        f'-gencode=arch=compute_{arch_code},code=sm_{arch_code} {extra} '
        f'-o "{out_path}" "{src_path}"'
    )
    full_cmd = f'call "{vcvars}" >nul && {nvcc_cmd}' if vcvars else nvcc_cmd
    return subprocess.run(
        full_cmd,
        shell=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        creationflags=runtimes._win_creationflags(),
    )


def _runtime_env(nvcc: str) -> dict[str, str]:
    env = dict(os.environ)
    cuda_bin = str(Path(nvcc).parent)
    env["PATH"] = cuda_bin + os.pathsep + env.get("PATH", "")
    return env


def _compile_cuda_candidate_into_dir(
    tmp: Path,
    code: str,
    harness_code: str | None,
    status: dict[str, Any],
    block_size_hint: int,
    extra_defines: dict[str, int] | None,
    benchmark: bool,
    compile_timeout_s: int,
) -> dict[str, Any]:
    """Thread-safe NVCC compile stage (builds verify + optional bench binaries in an isolated dir)."""
    t0 = time.perf_counter()
    nvcc = str(status["nvcc_path"])
    vcvars = gpu_optimizer._find_vcvars64()
    arch_code = str(status["arch_code"])
    compute_cap = str(status["compute_cap"])
    effective_block = int((extra_defines or {}).get("BLOCK_SIZE", block_size_hint))

    cand_clean = _prepend_defines(_extract_cu_code(code), extra_defines)
    harness_clean = _extract_cu_code(harness_code) if harness_code and harness_code.strip() else ""
    has_main = bool(re.search(r"\bint\s+main\s*\(", cand_clean))
    combined_src = f"{cand_clean}\n\n{harness_clean}\n" if harness_clean else cand_clean

    run_verify = bool(harness_clean or has_main)
    has_bench_mode = bool("MODE_BENCH" in combined_src or (benchmark and has_main and not harness_clean))
    run_bench = bool(benchmark and has_bench_mode)

    cu_path = tmp / "kernel_tu.cu"
    cu_path.write_text(combined_src, encoding="utf-8")

    if run_verify:
        verify_out = tmp / "verify_kernel.exe"
        c_flags = ["-DMODE_VERIFY"] if harness_clean else []
        compile_only = False
    else:
        verify_out = tmp / "kernel_tu.obj"
        c_flags = []
        compile_only = True

    try:
        comp_proc = _run_nvcc_compile(
            nvcc=nvcc,
            vcvars=vcvars,
            arch_code=arch_code,
            src_path=cu_path,
            out_path=verify_out,
            extra_flags=c_flags,
            compile_only=compile_only,
            timeout_s=float(compile_timeout_s),
        )
    except subprocess.TimeoutExpired:
        return {
            "compiled": False,
            "error": "CUDA nvcc compilation timed out.",
            "kernels": [],
            "compile_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    compile_log = f"{comp_proc.stdout or ''}\n{comp_proc.stderr or ''}".strip()
    warnings = sum(1 for ln in compile_log.splitlines() if _WARNING_LINE_RE.search(ln))
    ptxas_kernels = parse_ptxas_verbose(compile_log, compute_cap=compute_cap, block_size=effective_block)

    if comp_proc.returncode != 0 or not verify_out.exists():
        return {
            "compiled": False,
            "warnings": warnings,
            "compiler_output": "\n".join(compile_log.splitlines()[-12:])[:1200],
            "error": "CUDA compilation failed.",
            "kernels": ptxas_kernels,
            "compile_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    bench_exe: Path | None = None
    bench_build_error: str | None = None
    if run_bench:
        if harness_clean:
            bench_candidate = tmp / "bench_kernel.exe"
            try:
                b_comp = _run_nvcc_compile(
                    nvcc=nvcc,
                    vcvars=vcvars,
                    arch_code=arch_code,
                    src_path=cu_path,
                    out_path=bench_candidate,
                    extra_flags=["-DMODE_BENCH"],
                    compile_only=False,
                    timeout_s=float(compile_timeout_s),
                )
                if b_comp.returncode == 0 and bench_candidate.exists():
                    bench_exe = bench_candidate
                    b_log = f"{b_comp.stdout or ''}\n{b_comp.stderr or ''}"
                    b_kernels = parse_ptxas_verbose(b_log, compute_cap=compute_cap, block_size=effective_block)
                    if b_kernels:
                        ptxas_kernels = b_kernels
                else:
                    b_log = f"{b_comp.stdout or ''}\n{b_comp.stderr or ''}".strip()
                    tail = "\n".join(b_log.splitlines()[-8:])[:600]
                    bench_build_error = (
                        f"Benchmark build failed: {tail}" if tail else "Benchmark build failed."
                    )
            except subprocess.TimeoutExpired:
                bench_build_error = "Benchmark build timed out."
        else:
            bench_exe = verify_out

    return {
        "compiled": True,
        "warnings": warnings,
        "kernels": ptxas_kernels,
        "run_verify": run_verify,
        "needs_ok_token": ("VERIFY_OK" in combined_src),
        "verify_out": verify_out,
        "run_bench": run_bench,
        "bench_exe": bench_exe,
        "bench_build_error": bench_build_error,
        "compile_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _run_compiled_cuda_candidate(
    comp: dict[str, Any],
    status: dict[str, Any],
    bench_repeats: int,
    run_timeout_s: int,
) -> dict[str, Any]:
    """Run compiled verify + cudaEvent benchmark strictly exclusively on RTX 4050."""
    t0 = time.perf_counter()
    if not comp.get("compiled"):
        return {
            "success": False,
            "compiled": False,
            "executed": False,
            "warnings": int(comp.get("warnings", 0)),
            "compiler_output": comp.get("compiler_output", ""),
            "error": comp.get("error") or "CUDA compilation failed.",
            "kernels": comp.get("kernels", []),
            "elapsed_ms": float(comp.get("compile_ms", 0.0)),
        }

    env = _runtime_env(str(status["nvcc_path"]))
    ptxas_kernels = comp.get("kernels", [])
    warnings = int(comp.get("warnings", 0))
    run_verify = bool(comp.get("run_verify"))
    verify_out: Path = comp["verify_out"]
    verify_stdout = ""

    if run_verify:
        try:
            v_proc = subprocess.run(
                [str(verify_out)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=float(run_timeout_s),
                creationflags=runtimes._win_creationflags(),
            )
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "compiled": True,
                "executed": True,
                "warnings": warnings,
                "error": "CUDA verify binary timed out.",
                "kernels": ptxas_kernels,
                "elapsed_ms": round(float(comp.get("compile_ms", 0.0)) + (time.perf_counter() - t0) * 1000.0, 2),
            }

        verify_stdout = f"{v_proc.stdout or ''}\n{v_proc.stderr or ''}".strip()
        token_ok = (not comp.get("needs_ok_token")) or ("VERIFY_OK" in verify_stdout)
        has_rt_err = bool(_CUDA_RUNTIME_ERR_RE.search(verify_stdout))
        if v_proc.returncode != 0 or not token_ok or has_rt_err:
            return {
                "success": False,
                "compiled": True,
                "executed": True,
                "warnings": warnings,
                "verify_output": verify_stdout[:1200],
                "error": "CUDA runtime verification failed." if token_ok else "Harness did not emit VERIFY_OK.",
                "kernels": ptxas_kernels,
                "elapsed_ms": round(float(comp.get("compile_ms", 0.0)) + (time.perf_counter() - t0) * 1000.0, 2),
            }

    bench_info: dict[str, Any] | None = None
    if comp.get("run_bench"):
        bench_exe: Path | None = comp.get("bench_exe")
        if bench_exe is None:
            bench_info = {"repeats": 0, "median_us": None, "errors": [comp.get("bench_build_error") or "Benchmark build failed."]}
        else:
            for _ in range(2):
                try:
                    subprocess.run(
                        [str(bench_exe)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        env=env,
                        timeout=float(run_timeout_s),
                        creationflags=runtimes._win_creationflags(),
                    )
                except Exception:
                    break

            samples_us: list[float] = []
            timing_source = "process_wall"
            errors: list[str] = []
            for _ in range(bench_repeats):
                w0 = time.perf_counter_ns()
                try:
                    bp = subprocess.run(
                        [str(bench_exe)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        encoding="utf-8",
                        errors="replace",
                        env=env,
                        timeout=float(run_timeout_s),
                        creationflags=runtimes._win_creationflags(),
                    )
                    wall_us = (time.perf_counter_ns() - w0) / 1e3
                    if bp.returncode != 0:
                        errors.append(f"exit {bp.returncode}")
                        continue
                    internal_us: float | None = None
                    for ln in (bp.stdout or "").splitlines():
                        s_ln = ln.strip()
                        if s_ln.startswith("CUDA_BENCH_US:"):
                            internal_us = float(s_ln.split(":", 1)[1].strip())
                            timing_source = "cuda_event"
                            break
                        if s_ln.startswith("BENCH_NS:"):
                            internal_us = float(s_ln.split(":", 1)[1].strip()) / 1e3
                            timing_source = "internal_ns"
                            break
                    samples_us.append(internal_us if (internal_us is not None and internal_us > 0.0) else wall_us)
                except subprocess.TimeoutExpired:
                    errors.append("TIMEOUT")

            if samples_us:
                med_us = statistics.median(samples_us)
                iqr_pct = 0.0
                if len(samples_us) >= 4 and med_us > 0.0:
                    qs = statistics.quantiles(samples_us, n=4)
                    iqr_pct = round(((qs[2] - qs[0]) / med_us) * 100.0, 2)
                bench_info = {
                    "repeats": len(samples_us),
                    "timing_source": timing_source,
                    "median_us": round(med_us, 3),
                    "median_ms": round(med_us / 1000.0, 4),
                    "iqr_pct": iqr_pct,
                    "samples_us": [round(x, 3) for x in samples_us],
                    "errors": errors,
                }
            else:
                bench_info = {
                    "repeats": 0,
                    "timing_source": "unavailable",
                    "median_us": None,
                    "median_ms": None,
                    "iqr_pct": None,
                    "samples_us": [],
                    "errors": errors or ["No CUDA benchmark samples recorded."],
                }

    max_regs = max((k["registers"] for k in ptxas_kernels), default=0)
    total_spills = sum(int(k["total_spill_bytes"]) for k in ptxas_kernels)
    max_smem = max((k["smem_bytes"] for k in ptxas_kernels), default=0)
    min_occ = min((k["theoretical_occupancy_pct"] for k in ptxas_kernels), default=0.0)
    total_ms = round(float(comp.get("compile_ms", 0.0)) + (time.perf_counter() - t0) * 1000.0, 2)

    return {
        "success": True,
        "pipeline": "windows_nvcc_cuda",
        "gpu_name": status["gpu_name"],
        "sm_arch": status["sm_arch"],
        "nvcc_version": status["nvcc_version"],
        "compiled": True,
        "executed": run_verify,
        "warnings": warnings,
        "verify_output": verify_stdout[:600] if verify_stdout else "",
        "kernels": ptxas_kernels,
        "max_registers": max_regs,
        "total_spill_bytes": total_spills,
        "max_smem_bytes": max_smem,
        "min_occupancy_pct": min_occ,
        "benchmark": bench_info,
        "elapsed_ms": total_ms,
    }


def _eval_single_cuda_candidate(
    code: str,
    harness_code: str | None,
    status: dict[str, Any],
    block_size_hint: int,
    extra_defines: dict[str, int] | None,
    benchmark: bool,
    bench_repeats: int,
    compile_timeout_s: int,
    run_timeout_s: int,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="local_ai_cuda_", ignore_cleanup_errors=True) as tmp_dir:
        comp = _compile_cuda_candidate_into_dir(
            tmp=Path(tmp_dir),
            code=code,
            harness_code=harness_code,
            status=status,
            block_size_hint=block_size_hint,
            extra_defines=extra_defines,
            benchmark=benchmark,
            compile_timeout_s=compile_timeout_s,
        )
        return _run_compiled_cuda_candidate(
            comp=comp,
            status=status,
            bench_repeats=bench_repeats,
            run_timeout_s=run_timeout_s,
        )


def verify_cuda_kernel(
    code: str,
    harness_code: str | None = None,
    baseline_code: str | None = None,
    block_size_hint: int = 256,
    extra_defines: dict[str, int] | None = None,
    benchmark: bool = True,
    bench_repeats: int = 7,
    compile_timeout_s: int = 45,
    run_timeout_s: int = 15,
) -> dict[str, Any]:
    """Compile, verify on RTX 4050 CUDA hardware, parse `ptxas` registers/spills/occupancy, and benchmark."""
    status = get_cuda_sandbox_status()
    if not status.get("available"):
        return {"success": False, "error": status.get("error") or "CUDA toolchain unavailable."}
    if not code or not code.strip():
        return {"success": False, "error": "CUDA code must not be empty."}

    repeats = max(3, min(21, int(bench_repeats)))
    res = _eval_single_cuda_candidate(
        code=code,
        harness_code=harness_code,
        status=status,
        block_size_hint=block_size_hint,
        extra_defines=extra_defines,
        benchmark=bool(benchmark or baseline_code is not None),
        bench_repeats=repeats,
        compile_timeout_s=max(10, int(compile_timeout_s)),
        run_timeout_s=max(3, int(run_timeout_s)),
    )

    if baseline_code and baseline_code.strip() and res.get("success"):
        base_res = _eval_single_cuda_candidate(
            code=baseline_code,
            harness_code=harness_code,
            status=status,
            block_size_hint=block_size_hint,
            extra_defines=extra_defines,
            benchmark=True,
            bench_repeats=repeats,
            compile_timeout_s=max(10, int(compile_timeout_s)),
            run_timeout_s=max(3, int(run_timeout_s)),
        )
        c_med = (res.get("benchmark") or {}).get("median_us")
        b_med = (base_res.get("benchmark") or {}).get("median_us")
        if base_res.get("success") and c_med and b_med:
            speedup = round(float(b_med) / max(float(c_med), 1e-6), 3)
            res["comparison"] = {
                "baseline_ok": True,
                "baseline_median_us": round(float(b_med), 3),
                "candidate_median_us": round(float(c_med), 3),
                "speedup": speedup,
                "baseline_registers": int(base_res.get("max_registers", 0)),
                "candidate_registers": int(res.get("max_registers", 0)),
                "baseline_spills": int(base_res.get("total_spill_bytes", 0)),
                "candidate_spills": int(res.get("total_spill_bytes", 0)),
                "is_elite": speedup >= 1.03,
            }
        else:
            res["comparison"] = {
                "baseline_ok": False,
                "error": base_res.get("error") or base_res.get("verify_output") or "Baseline failed.",
            }
    else:
        res.setdefault("comparison", None)

    return res


def autotune_cuda_kernel(
    code: str,
    harness_code: str,
    param_space: dict[str, list[int]],
    max_evals: int = 10,
    bench_repeats: int = 5,
    seed: int = 42,
    record_to_memory: bool = False,
    project: str = "",
    memory: EpisodicMemory | None = None,
) -> dict[str, Any]:
    """Closed-loop RTX 4050 CUDA `#define` kernel autotuner using PTXAS + CUDA Events + exact IDW+UCB surrogate."""
    t0 = time.perf_counter()
    status = get_cuda_sandbox_status()
    if not status.get("available"):
        return {"ok": False, "error": status.get("error") or "CUDA toolchain unavailable."}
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

    budget = max(2, min(24, int(max_evals)))
    repeats = max(3, min(15, int(bench_repeats)))
    dim = len(keys)
    upper_bounds = [len(choices[k]) - 1 for k in keys]

    total_combos = math.prod(len(choices[k]) for k in keys)
    rng = random.Random(int(seed))
    if total_combos <= 2048:
        all_tuples = list(itertools.product(*[range(len(choices[k])) for k in keys]))
    else:
        sampled: set[tuple[int, ...]] = {(0,) * dim, tuple(upper_bounds)}
        while len(sampled) < 256:
            sampled.add(tuple(rng.randint(0, upper_bounds[d]) for d in range(dim)))
        all_tuples = sorted(sampled)

    unvisited: list[tuple[int, ...]] = list(all_tuples)
    evaluated: dict[tuple[int, ...], dict[str, Any]] = {}
    trials: list[dict[str, Any]] = []

    def _record_trial(idx_tup: tuple[int, ...], phase: str, res: dict[str, Any]) -> dict[str, Any]:
        params = {keys[d]: choices[keys[d]][idx_tup[d]] for d in range(dim)}
        bench = res.get("benchmark") or {}
        passed = bool(res.get("success")) and bench.get("median_us") is not None
        median_us = round(float(bench["median_us"]), 3) if passed else None
        bench_errs = bench.get("errors") or []
        bench_err_str = "; ".join(str(e) for e in bench_errs) if bench_errs else ""
        raw_reason = (
            None
            if passed
            else str(
                bench_err_str
                or res.get("verify_output")
                or res.get("compiler_output")
                or res.get("error")
                or "Verification failed"
            )
        )
        capped_reason = (
            raw_reason[:240].rstrip() + "..."
            if raw_reason is not None and len(raw_reason) > 240
            else raw_reason
        )
        trial = {
            "trial": len(trials) + 1,
            "phase": phase,
            "params": params,
            "passed": passed,
            "median_us": median_us,
            "iqr_pct": bench.get("iqr_pct") if passed else None,
            "max_registers": int(res.get("max_registers", 0)),
            "total_spill_bytes": int(res.get("total_spill_bytes", 0)),
            "min_occupancy_pct": float(res.get("min_occupancy_pct", 0.0)),
            "reason": capped_reason,
        }
        evaluated[idx_tup] = trial
        if idx_tup in unvisited:
            unvisited.remove(idx_tup)
        trials.append(trial)
        return trial

    # Build Phase A exploration batch (baseline + stratified corners/midpoints)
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

    # Compile Phase A in parallel (nvcc), then verify & cudaEvent-benchmark serially (exclusive GPU)
    tmp_dirs = [Path(tempfile.mkdtemp(prefix=f"local_ai_cuda_p{i}_")) for i in range(len(explore_queue))]
    baseline_trial: dict[str, Any] = {"params": {}, "passed": False, "median_us": None}
    try:
        def _compile_job(job_idx: int) -> dict[str, Any]:
            idx_tup, _ = explore_queue[job_idx]
            params = {keys[d]: choices[keys[d]][idx_tup[d]] for d in range(dim)}
            return _compile_cuda_candidate_into_dir(
                tmp=tmp_dirs[job_idx],
                code=code,
                harness_code=harness_code,
                status=status,
                block_size_hint=int(params.get("BLOCK_SIZE", 256)),
                extra_defines=params,
                benchmark=True,
                compile_timeout_s=45,
            )

        workers = max(1, min(4, len(explore_queue)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            compiled_batch = list(pool.map(_compile_job, range(len(explore_queue))))

        for idx_tup_pair, comp in zip(explore_queue, compiled_batch):
            idx_tup, phase = idx_tup_pair
            res = _run_compiled_cuda_candidate(
                comp=comp,
                status=status,
                bench_repeats=repeats,
                run_timeout_s=15,
            )
            tr = _record_trial(idx_tup, phase, res)
            if idx_tup == baseline_tup:
                baseline_trial = tr
    finally:
        for d in tmp_dirs:
            shutil.rmtree(d, ignore_errors=True)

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
            next_tup, surrogate_backend = cpp_autotuner._surrogate_suggest_next(
                dim=dim,
                upper_bounds=upper_bounds,
                observed_x=obs_x,
                observed_y=obs_y,
                unvisited=unvisited,
                seed=int(seed) + len(trials) * 19,
            )
            params = {keys[d]: choices[keys[d]][next_tup[d]] for d in range(dim)}
            res = _eval_single_cuda_candidate(
                code=code,
                harness_code=harness_code,
                status=status,
                block_size_hint=int(params.get("BLOCK_SIZE", 256)),
                extra_defines=params,
                benchmark=True,
                bench_repeats=repeats,
                compile_timeout_s=45,
                run_timeout_s=15,
            )
            _record_trial(next_tup, "surrogate", res)
        else:
            pick = rng.choice(unvisited)
            params = {keys[d]: choices[keys[d]][pick[d]] for d in range(dim)}
            res = _eval_single_cuda_candidate(
                code=code,
                harness_code=harness_code,
                status=status,
                block_size_hint=int(params.get("BLOCK_SIZE", 256)),
                extra_defines=params,
                benchmark=True,
                bench_repeats=repeats,
                compile_timeout_s=45,
                run_timeout_s=15,
            )
            _record_trial(pick, "explore", res)

    passing_trials = [t for t in trials if t["passed"] and t["median_us"] is not None]
    failed_trials = [t for t in trials if not t["passed"]]

    if not passing_trials:
        return {
            "ok": False,
            "error": "All tested CUDA parameter combinations failed verification or benchmarking.",
            "sm_arch": status["sm_arch"],
            "evaluated_count": len(trials),
            "passed_count": 0,
            "failed_count": len(failed_trials),
            "surrogate_backend": surrogate_backend,
            "trials": trials,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    leaderboard = sorted(
        passing_trials,
        key=lambda t: (float(t["median_us"]), int(t["total_spill_bytes"]), -float(t["min_occupancy_pct"])),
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
            title=f"cuda_autotune {' '.join(best_define_flags)} ({speedup:.2f}x)",
            problem=f"Tune CUDA kernel macros {list(keys)} on {status['sm_arch']}",
            root_cause=f"Best verified config achieved {best_us:.3f} us ({best['max_registers']} regs, {best['min_occupancy_pct']}% occ)",
            solution=f"Compile with {' '.join(best_define_flags)} ({best['total_spill_bytes']}B spill)",
            kind="optimization",
            project=project or "cuda-autotune",
            tags=["cuda", "autotune", str(status["sm_arch"])],
        )
        if rec.get("ok"):
            memory_ep_id = rec.get("episode_id")

    return {
        "ok": True,
        "gpu_name": status["gpu_name"],
        "sm_arch": status["sm_arch"],
        "baseline_params": baseline_trial["params"],
        "baseline_passed": baseline_trial["passed"],
        "baseline_median_us": base_us,
        "best_params": best["params"],
        "best_define_flags": best_define_flags,
        "best_median_us": best_us,
        "speedup": speedup,
        "best_registers": best["max_registers"],
        "best_spill_bytes": best["total_spill_bytes"],
        "best_occupancy_pct": best["min_occupancy_pct"],
        "evaluated_count": len(trials),
        "passed_count": len(passing_trials),
        "failed_count": len(failed_trials),
        "surrogate_backend": surrogate_backend,
        "leaderboard": leaderboard[:5],
        "trials": trials,
        "memory_episode_id": memory_ep_id,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
