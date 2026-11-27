"""Native C++20/AVX2/OpenMP acceleration bridge for Top-K similarity and CSR Dijkstra."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from . import config, gpu_optimizer, runtimes

NATIVE_SRC_PATH = Path(__file__).resolve().parent / "native" / "native_core.cpp"
NATIVE_DLL_NAME = "native_core.dll" if os.name == "nt" else "native_core.so"
NATIVE_DLL_PATH = config.DATA_DIR / NATIVE_DLL_NAME

_NATIVE_DLL_CACHE: ctypes.CDLL | None = None
_NATIVE_LOAD_ATTEMPTED: bool = False
_NATIVE_INFO_CACHE: tuple[int, int] | None = None


def build_native_core(force: bool = False) -> dict[str, Any]:
    """Compile native_core.cpp into data/native_core.dll using MSVC C++20 AVX2 + OpenMP."""
    if not NATIVE_SRC_PATH.exists():
        return {"ok": False, "error": f"Native C++ source not found: {NATIVE_SRC_PATH}"}

    if (
        not force
        and NATIVE_DLL_PATH.exists()
        and NATIVE_DLL_PATH.stat().st_mtime >= NATIVE_SRC_PATH.stat().st_mtime
    ):
        return {"ok": True, "dll_path": str(NATIVE_DLL_PATH), "cached": True, "stderr": ""}

    NATIVE_DLL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if os.name == "nt":
        msvc_env = gpu_optimizer.get_msvc_env()
        if msvc_env is None:
            return {"ok": False, "error": "Visual Studio x64 environment not found."}
        cl_exe = shutil.which("cl.exe", path=msvc_env.get("PATH", ""))
        if not cl_exe:
            return {"ok": False, "error": "MSVC cl.exe not found in BuildTools PATH."}

        with tempfile.TemporaryDirectory(prefix="local_ai_native_", ignore_cleanup_errors=True) as tmp_dir:
            obj_dir = str(Path(tmp_dir))
            imp_lib = str(Path(tmp_dir) / "native_core.lib")
            cmd = [
                cl_exe,
                "/nologo",
                "/O2",
                "/std:c++20",
                "/arch:AVX2",
                "/openmp",
                "/LD",
                "/EHsc",
                f"/Fo:{obj_dir}\\",
                str(NATIVE_SRC_PATH),
                f"/Fe:{NATIVE_DLL_PATH}",
                "/link",
                f"/IMPLIB:{imp_lib}",
            ]
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                env=msvc_env,
                cwd=tmp_dir,
                timeout=60.0,
                creationflags=runtimes._win_creationflags(),
            )
    else:
        gxx = shutil.which("g++") or shutil.which("clang++")
        if not gxx:
            return {"ok": False, "error": "g++ / clang++ not found."}
        cmd = [
            gxx,
            "-O3",
            "-std=c++20",
            "-march=native",
            "-fopenmp",
            "-shared",
            "-fPIC",
            str(NATIVE_SRC_PATH),
            "-o",
            str(NATIVE_DLL_PATH),
        ]
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            timeout=60.0,
        )

    ok = proc.returncode == 0 and NATIVE_DLL_PATH.exists()
    return {
        "ok": ok,
        "dll_path": str(NATIVE_DLL_PATH),
        "cached": False,
        "exit_code": proc.returncode,
        "stdout": (proc.stdout or "").strip(),
        "stderr": (proc.stderr or "").strip(),
    }


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)

    lib.native_info.argtypes = [c_int_p, c_int_p]
    lib.native_info.restype = None

    lib.native_cosine_topk_f32.argtypes = [
        c_float_p,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_int_p,
        c_float_p,
    ]
    lib.native_cosine_topk_f32.restype = ctypes.c_int

    lib.native_quantize_int8.argtypes = [
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        c_i8_p,
        c_float_p,
    ]
    lib.native_quantize_int8.restype = None

    lib.native_cosine_topk_i8.argtypes = [
        c_i8_p,
        c_float_p,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_int_p,
        c_float_p,
    ]
    lib.native_cosine_topk_i8.restype = ctypes.c_int

    lib.native_dijkstra_blast_radius.argtypes = [
        ctypes.c_int,
        c_int_p,
        c_int_p,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_int_p,
        c_int_p,
        c_float_p,
        c_int_p,
    ]
    lib.native_dijkstra_blast_radius.restype = ctypes.c_int

    lib.native_dijkstra_shortest_path.argtypes = [
        ctypes.c_int,
        c_int_p,
        c_int_p,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        c_int_p,
        c_int_p,
        ctypes.c_int,
        c_float_p,
    ]
    lib.native_dijkstra_shortest_path.restype = ctypes.c_int


def load_native_core() -> ctypes.CDLL | None:
    """Build (if missing/stale) and return the cached native_core CDLL."""
    global _NATIVE_DLL_CACHE, _NATIVE_LOAD_ATTEMPTED, _NATIVE_INFO_CACHE
    if _NATIVE_DLL_CACHE is not None:
        return _NATIVE_DLL_CACHE
    if _NATIVE_LOAD_ATTEMPTED:
        return None
    _NATIVE_LOAD_ATTEMPTED = True

    if not NATIVE_DLL_PATH.exists() or (
        NATIVE_SRC_PATH.exists() and NATIVE_DLL_PATH.stat().st_mtime < NATIVE_SRC_PATH.stat().st_mtime
    ):
        res = build_native_core()
        if not res.get("ok"):
            return None

    try:
        lib = ctypes.CDLL(str(NATIVE_DLL_PATH))
        _configure_signatures(lib)
        avx2 = ctypes.c_int(0)
        omp = ctypes.c_int(1)
        lib.native_info(ctypes.byref(avx2), ctypes.byref(omp))
        _NATIVE_INFO_CACHE = (int(avx2.value), int(omp.value))
        _NATIVE_DLL_CACHE = lib
        return lib
    except Exception:
        return None


def get_native_core_status() -> dict[str, Any]:
    """Return runtime status and SIMD/OpenMP capabilities of native_core."""
    lib = load_native_core()
    avx2, omp = _NATIVE_INFO_CACHE if _NATIVE_INFO_CACHE is not None else (0, 1)
    return {
        "available": lib is not None,
        "source_exists": NATIVE_SRC_PATH.exists(),
        "dll_exists": NATIVE_DLL_PATH.exists(),
        "dll_path": str(NATIVE_DLL_PATH),
        "avx2": bool(avx2),
        "omp_threads": int(omp),
    }


def cosine_topk_f32(
    matrix: np.ndarray,
    query: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute exact descending Top-K dot/cosine scores via AVX2+OpenMP."""
    lib = load_native_core()
    if lib is None or matrix.ndim != 2:
        return None
    n, dim = int(matrix.shape[0]), int(matrix.shape[1])
    if n <= 0 or dim <= 0 or top_k <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    mat_c = np.ascontiguousarray(matrix, dtype=np.float32)
    q_c = np.ascontiguousarray(query.ravel(), dtype=np.float32)
    if q_c.shape[0] != dim:
        return None

    k_eff = min(n, int(top_k))
    out_idx = np.empty((k_eff,), dtype=np.int32)
    out_scores = np.empty((k_eff,), dtype=np.float32)
    written = int(
        lib.native_cosine_topk_f32(
            mat_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            dim,
            k_eff,
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            out_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    )
    return out_idx[:written], out_scores[:written]


def quantize_int8(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Quantize float32 row vectors to symmetric per-row int8 (4x memory compression)."""
    lib = load_native_core()
    if lib is None or matrix.ndim != 2:
        return None
    n, dim = int(matrix.shape[0]), int(matrix.shape[1])
    if n <= 0 or dim <= 0:
        return np.empty((0, dim), dtype=np.int8), np.empty((0,), dtype=np.float32)

    mat_c = np.ascontiguousarray(matrix, dtype=np.float32)
    out_q = np.empty((n, dim), dtype=np.int8)
    out_scales = np.empty((n,), dtype=np.float32)
    lib.native_quantize_int8(
        mat_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n,
        dim,
        out_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        out_scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out_q, out_scales


def cosine_topk_i8(
    matrix_q: np.ndarray,
    scales: np.ndarray,
    query: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute Top-K cosine similarity against int8-quantized row vectors via AVX2."""
    lib = load_native_core()
    if lib is None or matrix_q.ndim != 2:
        return None
    n, dim = int(matrix_q.shape[0]), int(matrix_q.shape[1])
    if n <= 0 or dim <= 0 or top_k <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    mq_c = np.ascontiguousarray(matrix_q, dtype=np.int8)
    sc_c = np.ascontiguousarray(scales.ravel(), dtype=np.float32)
    q_c = np.ascontiguousarray(query.ravel(), dtype=np.float32)
    if sc_c.shape[0] != n or q_c.shape[0] != dim:
        return None

    k_eff = min(n, int(top_k))
    out_idx = np.empty((k_eff,), dtype=np.int32)
    out_scores = np.empty((k_eff,), dtype=np.float32)
    written = int(
        lib.native_cosine_topk_i8(
            mq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            sc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            dim,
            k_eff,
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            out_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    )
    return out_idx[:written], out_scores[:written]


def dijkstra_blast_radius(
    num_nodes: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    weights: np.ndarray,
    start_node: int,
    max_depth: int,
    max_results: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Run native CSR Dijkstra blast-radius search."""
    lib = load_native_core()
    if lib is None or num_nodes <= 0:
        return None

    rp = np.ascontiguousarray(row_ptr, dtype=np.int32)
    ci = np.ascontiguousarray(col_idx, dtype=np.int32)
    wt = np.ascontiguousarray(weights, dtype=np.float32)
    cap = min(num_nodes, max_results) if max_results > 0 else num_nodes

    out_nodes = np.empty((cap,), dtype=np.int32)
    out_depths = np.empty((cap,), dtype=np.int32)
    out_costs = np.empty((cap,), dtype=np.float32)
    out_parents = np.full((num_nodes,), -1, dtype=np.int32)

    cnt = int(
        lib.native_dijkstra_blast_radius(
            int(num_nodes),
            rp.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            wt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(start_node),
            int(max_depth),
            int(cap),
            out_nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            out_depths.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            out_costs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_parents.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        )
    )
    return out_nodes[:cnt], out_depths[:cnt], out_costs[:cnt], out_parents


def dijkstra_shortest_path(
    num_nodes: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    weights: np.ndarray,
    src_node: int,
    dst_node: int,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Run native CSR Dijkstra shortest path and return `(nodes, edge_indices, total_cost)`."""
    lib = load_native_core()
    if lib is None or num_nodes <= 0:
        return None

    rp = np.ascontiguousarray(row_ptr, dtype=np.int32)
    ci = np.ascontiguousarray(col_idx, dtype=np.int32)
    wt = np.ascontiguousarray(weights, dtype=np.float32)
    out_nodes = np.empty((num_nodes,), dtype=np.int32)
    out_edges = np.empty((num_nodes,), dtype=np.int32)
    total_cost = ctypes.c_float(0.0)

    plen = int(
        lib.native_dijkstra_shortest_path(
            int(num_nodes),
            rp.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            wt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(src_node),
            int(dst_node),
            out_nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            out_edges.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            int(num_nodes),
            ctypes.byref(total_cost),
        )
    )
    return out_nodes[:plen], out_edges[:plen], float(total_cost.value)
