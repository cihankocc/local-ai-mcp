"""GPU-accelerated metaheuristic optimizer with native CUDA warp-level selection."""

from __future__ import annotations

import ast
import ctypes
import importlib.util
import math
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import config, runtimes

CUDA_SRC_PATH = Path(__file__).resolve().parent / "cuda" / "warp_selection.cu"
CUDA_DLL_PATH = config.DATA_DIR / "warp_selection.dll"

SUPPORTED_ALGORITHMS = ("abc", "woa", "hho")
SUPPORTED_SELECTIONS = ("auto", "tournament", "migration", "ballot_local", "naive")
BUILTIN_OBJECTIVES = (
    "sphere",
    "rastrigin",
    "rosenbrock",
    "ackley",
    "griewank",
    "schwefel",
    "levy",
    "michalewicz",
)

_CUDA_DLL_CACHE: ctypes.CDLL | None = None
_CUDA_LOAD_ATTEMPTED: bool = False
_DLL_DIR_HANDLES: list[Any] = []
_MSVC_ENV_LOCK = threading.Lock()
_MSVC_ENV_CACHE: dict[str, str] | None = None


def _find_nvcc() -> str | None:
    found = shutil.which("nvcc")
    if found:
        return found
    cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if cuda_root.exists():
        for ver_dir in sorted(cuda_root.glob("v*"), reverse=True):
            cand = ver_dir / "bin" / "nvcc.exe"
            if cand.exists():
                return str(cand)
    return None


def _find_vcvars64() -> str | None:
    direct = Path(
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    )
    if direct.exists():
        return str(direct)
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.exists():
        try:
            proc = subprocess.run(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                timeout=5.0,
                creationflags=runtimes._win_creationflags(),
            )
            install_path = (proc.stdout or "").strip().splitlines()
            if install_path:
                cand = Path(install_path[0].strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.exists():
                    return str(cand)
        except Exception:
            pass
    return None


def get_msvc_env(refresh: bool = False) -> dict[str, str] | None:
    """Resolve and cache the Visual Studio x64 BuildTools environment once per process."""
    global _MSVC_ENV_CACHE
    if os.name != "nt":
        return dict(os.environ)

    with _MSVC_ENV_LOCK:
        if _MSVC_ENV_CACHE is not None and not refresh:
            return dict(_MSVC_ENV_CACHE)

        vcvars = _find_vcvars64()
        if not vcvars:
            return None

        try:
            proc = subprocess.run(
                f'call "{vcvars}" >nul && set',
                shell=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                timeout=20.0,
                creationflags=runtimes._win_creationflags(),
            )
        except Exception:
            return None

        if proc.returncode != 0 or not proc.stdout:
            return None

        env_map: dict[str, str] = {}
        seen_upper: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            if not key:
                continue
            upper_k = key.upper()
            canon = "PATH" if upper_k == "PATH" else key
            if upper_k in seen_upper and seen_upper[upper_k] != canon:
                env_map.pop(seen_upper[upper_k], None)
            seen_upper[upper_k] = canon
            env_map[canon] = val

        if "PATH" not in env_map:
            return None
        _MSVC_ENV_CACHE = env_map
        return dict(_MSVC_ENV_CACHE)


def detect_cuda_arch_code() -> str:
    """Detect numeric CUDA compute architecture code (e.g. '89' for RTX 4050 Ada)."""
    env_arch = os.environ.get("LOCAL_AI_CUDA_ARCH", "").strip().lower().replace("sm_", "")
    if env_arch.isdigit():
        return env_arch
    try:
        gpu = runtimes.get_gpu_status()
        cap = str(gpu.get("compute_cap") or "").strip().replace(".", "")
        if cap.isdigit():
            return cap
    except Exception:
        pass
    return "89"


def build_cuda_kernel(force: bool = False) -> dict[str, Any]:
    """Compile warp_selection.cu into data/warp_selection.dll using nvcc and cached MSVC env."""
    if not CUDA_SRC_PATH.exists():
        return {"ok": False, "error": f"CUDA source not found: {CUDA_SRC_PATH}"}

    if (
        not force
        and CUDA_DLL_PATH.exists()
        and CUDA_DLL_PATH.stat().st_mtime >= CUDA_SRC_PATH.stat().st_mtime
    ):
        return {"ok": True, "dll_path": str(CUDA_DLL_PATH), "cached": True, "stderr": ""}

    nvcc = _find_nvcc()
    if not nvcc:
        return {"ok": False, "error": "nvcc compiler not found."}

    vcvars = _find_vcvars64()
    if os.name == "nt" and not vcvars:
        return {"ok": False, "error": "Visual Studio vcvars64.bat not found."}

    arch_code = detect_cuda_arch_code()
    CUDA_DLL_PATH.parent.mkdir(parents=True, exist_ok=True)
    msvc_env = get_msvc_env()
    if msvc_env is not None:
        nvcc_argv = [
            nvcc,
            "--shared",
            "-allow-unsupported-compiler",
            "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
            "-O3",
            f"-gencode=arch=compute_{arch_code},code=sm_{arch_code}",
            "-o",
            str(CUDA_DLL_PATH),
            str(CUDA_SRC_PATH),
        ]
        proc = subprocess.run(
            nvcc_argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            env=msvc_env,
            timeout=90.0,
            creationflags=runtimes._win_creationflags(),
        )
    else:
        nvcc_cmd = (
            f'"{nvcc}" --shared -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH '
            f'-O3 -gencode=arch=compute_{arch_code},code=sm_{arch_code} -o "{CUDA_DLL_PATH}" "{CUDA_SRC_PATH}"'
        )
        full_cmd = f'call "{vcvars}" >nul && {nvcc_cmd}' if vcvars else nvcc_cmd
        proc = subprocess.run(
            full_cmd,
            shell=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            timeout=90.0,
            creationflags=runtimes._win_creationflags(),
        )
    ok = proc.returncode == 0 and CUDA_DLL_PATH.exists()
    return {
        "ok": ok,
        "dll_path": str(CUDA_DLL_PATH),
        "cached": False,
        "exit_code": proc.returncode,
        "stdout": (proc.stdout or "").strip(),
        "stderr": (proc.stderr or "").strip(),
    }


def _load_cuda_dll() -> ctypes.CDLL | None:
    global _CUDA_DLL_CACHE, _CUDA_LOAD_ATTEMPTED
    if _CUDA_DLL_CACHE is not None:
        return _CUDA_DLL_CACHE
    if _CUDA_LOAD_ATTEMPTED:
        return None
    _CUDA_LOAD_ATTEMPTED = True

    if not CUDA_DLL_PATH.exists() or (
        CUDA_SRC_PATH.exists() and CUDA_DLL_PATH.stat().st_mtime < CUDA_SRC_PATH.stat().st_mtime
    ):
        build_res = build_cuda_kernel()
        if not build_res.get("ok"):
            return None

    try:
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            nvcc = _find_nvcc()
            if nvcc:
                cuda_bin = str(Path(nvcc).parent)
                if os.path.isdir(cuda_bin):
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(cuda_bin))
            dll_dir = str(CUDA_DLL_PATH.parent)
            _DLL_DIR_HANDLES.append(os.add_dll_directory(dll_dir))

        lib = ctypes.CDLL(str(CUDA_DLL_PATH))
        lib.launch_warp_tournament.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.launch_warp_tournament.restype = ctypes.c_int

        lib.launch_warp_ballot_local.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_uint,
            ctypes.c_void_p,
        ]
        lib.launch_warp_ballot_local.restype = ctypes.c_int

        lib.launch_surrogate_woa_suggest.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_surrogate_woa_suggest.restype = ctypes.c_int
        _CUDA_DLL_CACHE = lib
        return lib
    except Exception:
        return None


def surrogate_woa_suggest_cuda(
    dim: int,
    upper_bounds: list[int],
    observed_x: list[list[float]],
    observed_y: list[float],
    unvisited: list[tuple[int, ...]],
    seed: int,
    iterations: int = 30,
) -> tuple[tuple[int, ...], str] | None:
    """Run RTX 4050 CUDA C++ IDW+UCB surrogate WOA suggestion directly via warp_selection.dll (zero PyTorch)."""
    if not observed_x or not observed_y or not unvisited or dim <= 0:
        return None
    dll = _load_cuda_dll()
    if dll is None or not hasattr(dll, "launch_surrogate_woa_suggest"):
        return None

    obs_x_arr = np.ascontiguousarray(observed_x, dtype=np.float32)
    obs_y_arr = np.ascontiguousarray(observed_y, dtype=np.float32)
    ub_arr = np.ascontiguousarray(upper_bounds, dtype=np.int32)
    unv_arr = np.ascontiguousarray(unvisited, dtype=np.int32)
    best_idx = ctypes.c_int(0)

    err = int(
        dll.launch_surrogate_woa_suggest(
            ctypes.c_void_p(obs_x_arr.ctypes.data),
            ctypes.c_void_p(obs_y_arr.ctypes.data),
            ctypes.c_int(int(obs_x_arr.shape[0])),
            ctypes.c_int(int(dim)),
            ctypes.c_void_p(ub_arr.ctypes.data),
            ctypes.c_void_p(unv_arr.ctypes.data),
            ctypes.c_int(int(unv_arr.shape[0])),
            ctypes.c_uint(int(seed) & 0xFFFFFFFF),
            ctypes.c_int(int(iterations)),
            ctypes.byref(best_idx),
        )
    )
    if err != 0:
        return None
    idx = max(0, min(len(unvisited) - 1, int(best_idx.value)))
    return unvisited[idx], "cuda_warp_dll"


def _xorshift32_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.uint32).copy()
    x ^= np.left_shift(x, np.uint32(13))
    x ^= np.right_shift(x, np.uint32(17))
    x ^= np.left_shift(x, np.uint32(5))
    return x


def _init_lane_rng_np(seed: int, total_threads: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        idx = np.arange(total_threads, dtype=np.uint32)
        s = np.uint32(seed) + np.uint32(54321) * idx
        s = np.where(s == np.uint32(0), np.uint32(2463534242), s)
        return _xorshift32_np(s)


def reference_warp_tournament(
    obj: np.ndarray,
    ts: int = 3,
    seed: int = 42,
    gb_idx: int = 0,
    rho: float = 0.0,
) -> np.ndarray:
    """Bit-exact CPU/NumPy reference for launch_warp_tournament."""
    obj_f = np.asarray(obj, dtype=np.float32).ravel()
    n = int(obj_f.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.int32)

    num_warps = (n + 31) // 32
    padded = num_warps * 32
    lanes = np.arange(32, dtype=np.int32)
    idx_all = np.arange(padded, dtype=np.int32).reshape(num_warps, 32)
    active = idx_all < n

    my_obj = np.full((num_warps, 32), np.float32(np.inf), dtype=np.float32)
    my_obj.ravel()[:n] = obj_f

    s = _init_lane_rng_np(seed, padded).reshape(num_warps, 32)
    winner = idx_all.copy()
    best_obj = my_obj.copy()

    for _ in range(int(ts)):
        s = _xorshift32_np(s)
        delta = (s & np.uint32(31)).astype(np.int32)
        delta = np.where(delta == 0, 1, delta)
        partner_lane = lanes[None, :] ^ delta
        n_obj = np.take_along_axis(my_obj, partner_lane, axis=1)
        j = (idx_all - lanes[None, :]) + partner_lane
        better = (j < n) & (n_obj < best_obj)
        best_obj = np.where(better, n_obj, best_obj)
        winner = np.where(better, j, winner)

    if rho > 0.0 and 0 <= gb_idx < n:
        with np.errstate(over="ignore"):
            m_init = (
                np.uint32(seed ^ 0x9E3779B9)
                + np.uint32(1234567) * np.arange(padded, dtype=np.uint32)
                + np.uint32(1)
            )
            m_init = np.where(m_init == np.uint32(0), np.uint32(362436069), m_init)
            ms = _xorshift32_np(m_init).reshape(num_warps, 32)
        u = ((ms & np.uint32(0x00FFFFFF)).astype(np.float32)) / np.float32(16777216.0)
        gb_val = np.float32(obj_f[gb_idx])
        adopt = (u < np.float32(rho)) & (gb_val < best_obj)
        winner = np.where(adopt, np.int32(gb_idx), winner)

    return winner.ravel()[:n].astype(np.int32)


def reference_warp_ballot_local(
    obj: np.ndarray,
    ts: int = 3,
    alpha: float = 1.2,
    seed: int = 42,
) -> np.ndarray:
    """Bit-exact CPU/NumPy reference for launch_warp_ballot_local."""
    obj_f = np.asarray(obj, dtype=np.float32).ravel()
    n = int(obj_f.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.int32)

    num_warps = (n + 31) // 32
    padded = num_warps * 32
    lanes = np.arange(32, dtype=np.int32)
    idx_all = np.arange(padded, dtype=np.int32).reshape(num_warps, 32)
    active = idx_all < n

    raw_pad = np.zeros((padded,), dtype=np.float32)
    raw_pad[:n] = obj_f
    raw_2d = raw_pad.reshape(num_warps, 32)

    f_active = np.where(
        raw_2d >= np.float32(0.0),
        np.float32(1.0) / (np.float32(1.0) + raw_2d),
        np.float32(1.0) + np.abs(raw_2d),
    ).astype(np.float32)
    f = np.where(active, f_active, np.float32(-np.inf)).astype(np.float32)

    sum_f = np.where(active, f, np.float32(0.0)).astype(np.float32)
    for offset in (16, 8, 4, 2, 1):
        sum_f = (sum_f + sum_f[:, lanes ^ offset]).astype(np.float32)

    active_counts = active.sum(axis=1, keepdims=True).astype(np.float32)
    warp_mean = np.where(active_counts > 0, sum_f / active_counts, np.float32(0.0)).astype(np.float32)
    threshold = (np.float32(alpha) * warp_mean).astype(np.float32)

    is_elite = active & (f > threshold)
    elite_count = is_elite.sum(axis=1, keepdims=True)
    first_elite_lane = np.argmax(is_elite, axis=1, keepdims=True).astype(np.int32)
    first_elite_idx = (idx_all - lanes[None, :]) + first_elite_lane

    s = _init_lane_rng_np(seed, padded).reshape(num_warps, 32)
    winner = idx_all.copy()
    best_fit = f.copy()

    # Run ts shuffle steps (matches both >=2 and 0 branches; ==1 overwrites below)
    for _ in range(int(ts)):
        s = _xorshift32_np(s)
        delta = (s & np.uint32(31)).astype(np.int32)
        delta = np.where(delta == 0, 1, delta)
        partner_lane = lanes[None, :] ^ delta
        n_fit = np.take_along_axis(f, partner_lane, axis=1)
        n_el = np.take_along_axis(is_elite, partner_lane, axis=1)
        j = (idx_all - lanes[None, :]) + partner_lane

        el_gate = np.where(elite_count >= 2, n_el, True)
        better = (j < n) & el_gate & (n_fit > best_fit)
        best_fit = np.where(better, n_fit, best_fit)
        winner = np.where(better, j, winner)

    redirect = (elite_count >= 2) & (winner == idx_all) & (~is_elite)
    winner = np.where(redirect, first_elite_idx, winner)
    winner = np.where(elite_count == 1, first_elite_idx, winner)

    return winner.ravel()[:n].astype(np.int32)


def select_indices(
    obj_tensor: Any,
    method: str,
    ts: int = 3,
    alpha: float = 1.2,
    seed: int = 42,
    gb_idx: int = 0,
    rho: float = 0.0,
    use_native_cuda: bool = True,
) -> tuple[Any, str]:
    """Select guide/competitor indices via native CUDA warp primitives or exact fallback."""
    import torch

    n = int(obj_tensor.shape[0])
    if method == "naive":
        sel = torch.full((n,), int(gb_idx), dtype=torch.int64, device=obj_tensor.device)
        return sel, "naive_global_best"

    rho_eff = float(rho) if method == "migration" else 0.0
    if use_native_cuda and obj_tensor.is_cuda:
        dll = _load_cuda_dll()
        if dll is not None:
            obj_f32 = obj_tensor.detach().contiguous().to(torch.float32)
            sel_i32 = torch.empty((n,), dtype=torch.int32, device=obj_f32.device)
            if method in {"tournament", "migration"}:
                err = dll.launch_warp_tournament(
                    ctypes.c_void_p(obj_f32.data_ptr()),
                    ctypes.c_int(n),
                    ctypes.c_int(int(ts)),
                    ctypes.c_uint(int(seed) & 0xFFFFFFFF),
                    ctypes.c_int(int(gb_idx)),
                    ctypes.c_float(rho_eff),
                    ctypes.c_void_p(sel_i32.data_ptr()),
                )
            elif method == "ballot_local":
                err = dll.launch_warp_ballot_local(
                    ctypes.c_void_p(obj_f32.data_ptr()),
                    ctypes.c_int(n),
                    ctypes.c_int(int(ts)),
                    ctypes.c_float(float(alpha)),
                    ctypes.c_uint(int(seed) & 0xFFFFFFFF),
                    ctypes.c_void_p(sel_i32.data_ptr()),
                )
            else:
                raise ValueError(f"Unsupported selection method: {method}")

            if err == 0:
                return sel_i32.to(torch.int64), "cuda_warp_dll"

    obj_np = obj_tensor.detach().cpu().numpy().astype(np.float32)
    if method in {"tournament", "migration"}:
        sel_np = reference_warp_tournament(
            obj_np, ts=ts, seed=seed, gb_idx=gb_idx, rho=rho_eff
        )
    elif method == "ballot_local":
        sel_np = reference_warp_ballot_local(obj_np, ts=ts, alpha=alpha, seed=seed)
    else:
        raise ValueError(f"Unsupported selection method: {method}")

    return torch.from_numpy(sel_np).to(device=obj_tensor.device, dtype=torch.int64), "torch_fallback"


_ALLOWED_TORCH_FUNCS = {
    "sin",
    "cos",
    "exp",
    "log",
    "sqrt",
    "abs",
    "sum",
    "mean",
    "clamp",
    "where",
    "pow",
    "maximum",
    "minimum",
}


def _validate_objective_ast(expr: str) -> ast.Expression:
    """Strictly validate custom math expressions to block arbitrary code/attribute injection."""
    tree = ast.parse(expr, mode="eval")
    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.BoolOp,
        ast.Compare,
        ast.IfExp,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.Subscript,
        ast.Slice,
        ast.Tuple,
        ast.List,
        ast.Attribute,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.And,
        ast.Or,
        ast.Eq,
        ast.NotEq,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
    )
    allowed_funcs = set(_ALLOWED_TORCH_FUNCS)

    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError(f"Disallowed AST node in objective expression: {type(node).__name__}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise ValueError(f"Disallowed private/dunder attribute in objective: '{node.attr}'")
            if not (
                isinstance(node.value, ast.Name)
                and node.value.id == "torch"
                and node.attr in _ALLOWED_TORCH_FUNCS
            ):
                raise ValueError(f"Disallowed attribute access in objective: '{node.attr}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in allowed_funcs:
                    raise ValueError(f"Disallowed function call in objective: '{node.func.id}'")
            elif isinstance(node.func, ast.Attribute):
                if not (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "torch"
                    and node.func.attr in _ALLOWED_TORCH_FUNCS
                ):
                    raise ValueError("Disallowed method call in objective expression.")
            else:
                raise ValueError("Disallowed callable target in objective expression.")
    return tree


def _build_objective_fn(
    objective: str,
    dim: int,
    objective_file: str | None = None,
    objective_fn_name: str = "evaluate",
) -> Callable[[Any], Any]:
    import torch

    if objective_file:
        fpath = Path(objective_file).expanduser().resolve()
        if not fpath.exists():
            raise FileNotFoundError(f"objective_file not found: {fpath}")
        spec = importlib.util.spec_from_file_location("_user_gpu_obj", str(fpath))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load objective_file: {fpath}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, objective_fn_name)

        def _ext_eval(X: Any) -> Any:
            try:
                out = fn(X)
            except Exception:
                out = fn(X.detach().cpu().numpy())
            if isinstance(out, torch.Tensor):
                return out.to(device=X.device, dtype=torch.float32).view(-1)
            return torch.as_tensor(np.asarray(out, dtype=np.float32), device=X.device).view(-1)

        return _ext_eval

    name = (objective or "").strip().lower()
    if name == "sphere":
        return lambda X: torch.sum(X * X, dim=1)
    if name == "rastrigin":
        return lambda X: 10.0 * X.shape[1] + torch.sum(
            X * X - 10.0 * torch.cos(2.0 * math.pi * X), dim=1
        )
    if name == "rosenbrock":
        return lambda X: torch.sum(
            100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (X[:, :-1] - 1.0) ** 2, dim=1
        )
    if name == "ackley":
        def _ackley(X: Any) -> Any:
            d = float(X.shape[1])
            s1 = torch.sqrt(torch.sum(X * X, dim=1) / d)
            s2 = torch.sum(torch.cos(2.0 * math.pi * X), dim=1) / d
            return -20.0 * torch.exp(-0.2 * s1) - torch.exp(s2) + 20.0 + math.e

        return _ackley
    if name == "griewank":
        def _griewank(X: Any) -> Any:
            idx_sqrt = torch.sqrt(
                torch.arange(1, X.shape[1] + 1, device=X.device, dtype=X.dtype)
            ).unsqueeze(0)
            return (
                1.0
                + torch.sum(X * X, dim=1) / 4000.0
                - torch.prod(torch.cos(X / idx_sqrt), dim=1)
            )

        return _griewank
    if name == "schwefel":
        return lambda X: 418.9829 * X.shape[1] - torch.sum(
            X * torch.sin(torch.sqrt(torch.abs(X))), dim=1
        )
    if name == "levy":
        def _levy(X: Any) -> Any:
            w = 1.0 + (X - 1.0) / 4.0
            t1 = torch.sin(math.pi * w[:, 0]) ** 2
            tm = torch.sum(
                (w[:, :-1] - 1.0) ** 2 * (1.0 + 10.0 * torch.sin(math.pi * w[:, :-1] + 1.0) ** 2),
                dim=1,
            )
            tn = (w[:, -1] - 1.0) ** 2 * (1.0 + torch.sin(2.0 * math.pi * w[:, -1]) ** 2)
            return t1 + tm + tn

        return _levy
    if name == "michalewicz":
        def _michalewicz(X: Any) -> Any:
            idx = torch.arange(1, X.shape[1] + 1, device=X.device, dtype=X.dtype).unsqueeze(0)
            return float(X.shape[1]) - torch.sum(
                torch.sin(X) * (torch.sin(idx * (X * X) / math.pi) ** 20), dim=1
            )

        return _michalewicz

    # Safe custom math expression over X (shape [N, D]) and x0..x{D-1}
    safe_ns: dict[str, Any] = {
        "__builtins__": {},
        "torch": torch,
        "pi": math.pi,
        "e": math.e,
        "sin": torch.sin,
        "cos": torch.cos,
        "exp": torch.exp,
        "log": torch.log,
        "sqrt": torch.sqrt,
        "abs": torch.abs,
        "sum": torch.sum,
        "mean": torch.mean,
        "clamp": torch.clamp,
        "where": torch.where,
        "pow": torch.pow,
        "maximum": torch.maximum,
        "minimum": torch.minimum,
    }
    validated_tree = _validate_objective_ast(objective)
    compiled = compile(validated_tree, "<gpu_objective>", "eval")

    def _expr_eval(X: Any) -> Any:
        local_ns = {"X": X}
        for d_idx in range(min(dim, 64)):
            local_ns[f"x{d_idx}"] = X[:, d_idx]
        res = eval(compiled, safe_ns, local_ns)
        if not isinstance(res, torch.Tensor):
            res = torch.full((X.shape[0],), float(res), device=X.device, dtype=torch.float32)
        return res.to(device=X.device, dtype=torch.float32).view(-1)

    return _expr_eval


def _run_abc(
    pos: Any,
    obj: Any,
    eval_fn: Callable[[Any], Any],
    lb: Any,
    ub: Any,
    selection: str,
    iterations: int,
    rho: float,
    seed: int,
) -> tuple[float, list[float], list[dict[str, Any]], str]:
    import torch

    n, d = pos.shape
    device = pos.device
    trial = torch.zeros((n,), dtype=torch.int32, device=device)
    limit = min(n * d, 100 * n)
    idx_arange = torch.arange(n, device=device)

    gb_idx = int(torch.argmin(obj).item())
    best_val = float(obj[gb_idx].item())
    best_pos = pos[gb_idx].clone()
    backend_used = "torch_fallback"
    checkpoints: list[dict[str, Any]] = [{"iter": 0, "best": round(best_val, 8)}]
    stride = max(1, iterations // 8)

    for it in range(1, iterations + 1):
        # 1. Employed phase (1 random partner k != i, 1 random dim)
        k1 = (idx_arange + torch.randint(1, max(2, n), (n,), device=device)) % n
        dim1 = torch.randint(0, d, (n,), device=device)
        phi1 = torch.empty((n,), device=device, dtype=pos.dtype).uniform_(-1.0, 1.0)
        cand1 = pos.clone()
        cand1[idx_arange, dim1] = pos[idx_arange, dim1] + phi1 * (
            pos[idx_arange, dim1] - pos[k1, dim1]
        )
        cand1 = torch.clamp(cand1, min=lb, max=ub)
        obj1 = eval_fn(cand1)
        imp1 = obj1 < obj
        pos = torch.where(imp1.unsqueeze(1), cand1, pos)
        obj = torch.where(imp1, obj1, obj)
        trial = torch.where(imp1, torch.zeros_like(trial), trial + 1)

        gb_idx = int(torch.argmin(obj).item())
        sel, backend_used = select_indices(
            obj, method=selection, ts=3, seed=seed + it * 17, gb_idx=gb_idx, rho=rho
        )

        # 2. Onlooker phase (direct warp coupling around pos[sel[i]])
        k2 = (sel + torch.randint(1, max(2, n), (n,), device=device)) % n
        dim2 = torch.randint(0, d, (n,), device=device)
        phi2 = torch.empty((n,), device=device, dtype=pos.dtype).uniform_(-1.0, 1.0)
        cand2 = pos.clone()
        cand2[idx_arange, dim2] = pos[sel, dim2] + phi2 * (pos[sel, dim2] - pos[k2, dim2])
        cand2 = torch.clamp(cand2, min=lb, max=ub)
        obj2 = eval_fn(cand2)
        imp2 = obj2 < obj
        pos = torch.where(imp2.unsqueeze(1), cand2, pos)
        obj = torch.where(imp2, obj2, obj)
        trial = torch.where(imp2, torch.zeros_like(trial), trial + 1)

        # 3. Scout abandonment
        scouts = trial >= limit
        if bool(torch.any(scouts).item()):
            rand_pos = lb + torch.rand((n, d), device=device, dtype=pos.dtype) * (ub - lb)
            pos = torch.where(scouts.unsqueeze(1), rand_pos, pos)
            scout_obj = eval_fn(pos)
            obj = torch.where(scouts, scout_obj, obj)
            trial = torch.where(scouts, torch.zeros_like(trial), trial)

        cur_gb = int(torch.argmin(obj).item())
        cur_val = float(obj[cur_gb].item())
        if cur_val < best_val:
            best_val = cur_val
            best_pos = pos[cur_gb].clone()

        if it % stride == 0 or it == iterations:
            checkpoints.append({"iter": it, "best": round(best_val, 8)})

    return best_val, [float(v) for v in best_pos.detach().cpu().tolist()], checkpoints, backend_used


def _run_woa(
    pos: Any,
    obj: Any,
    eval_fn: Callable[[Any], Any],
    lb: Any,
    ub: Any,
    selection: str,
    iterations: int,
    rho: float,
    seed: int,
) -> tuple[float, list[float], list[dict[str, Any]], str]:
    import torch

    n, d = pos.shape
    device = pos.device
    gb_idx = int(torch.argmin(obj).item())
    best_val = float(obj[gb_idx].item())
    best_pos = pos[gb_idx].clone()
    backend_used = "torch_fallback"
    checkpoints: list[dict[str, Any]] = [{"iter": 0, "best": round(best_val, 8)}]
    stride = max(1, iterations // 8)

    for it in range(1, iterations + 1):
        gb_idx = int(torch.argmin(obj).item())
        sel, backend_used = select_indices(
            obj, method=selection, ts=3, seed=seed + it * 31, gb_idx=gb_idx, rho=rho
        )
        leader = best_pos.unsqueeze(0).expand(n, d) if selection == "naive" else pos[sel]

        t_frac = float(it - 1) / float(max(1, iterations))
        a = 2.0 * (1.0 - t_frac)
        a2 = -1.0 - t_frac

        p = torch.rand((n, 1), device=device, dtype=pos.dtype)
        r1 = torch.rand((n, 1), device=device, dtype=pos.dtype)
        r2 = torch.rand((n, 1), device=device, dtype=pos.dtype)
        A = 2.0 * a * r1 - a
        C = 2.0 * r2
        l = (a2 - 1.0) * torch.rand((n, 1), device=device, dtype=pos.dtype) + 1.0

        rand_idx = torch.randint(0, n, (n,), device=device)
        rand_pos = pos[rand_idx]
        explore_pos = rand_pos - A * torch.abs(C * rand_pos - pos)
        encircle_pos = leader - A * torch.abs(C * leader - pos)
        spiral_pos = torch.abs(leader - pos) * torch.exp(l) * torch.cos(2.0 * math.pi * l) + leader

        enc_mask = (p < 0.5) & (torch.abs(A) < 1.0)
        exp_mask = (p < 0.5) & (torch.abs(A) >= 1.0)
        pos = torch.where(enc_mask, encircle_pos, torch.where(exp_mask, explore_pos, spiral_pos))
        pos = torch.clamp(pos, min=lb, max=ub)

        obj = eval_fn(pos)
        cur_gb = int(torch.argmin(obj).item())
        cur_val = float(obj[cur_gb].item())
        if cur_val < best_val:
            best_val = cur_val
            best_pos = pos[cur_gb].clone()

        if it % stride == 0 or it == iterations:
            checkpoints.append({"iter": it, "best": round(best_val, 8)})

    return best_val, [float(v) for v in best_pos.detach().cpu().tolist()], checkpoints, backend_used


def _run_hho(
    pos: Any,
    obj: Any,
    eval_fn: Callable[[Any], Any],
    lb: Any,
    ub: Any,
    selection: str,
    iterations: int,
    rho: float,
    seed: int,
) -> tuple[float, list[float], list[dict[str, Any]], str]:
    import torch

    n, d = pos.shape
    device = pos.device
    gb_idx = int(torch.argmin(obj).item())
    best_val = float(obj[gb_idx].item())
    best_pos = pos[gb_idx].clone()
    backend_used = "torch_fallback"
    checkpoints: list[dict[str, Any]] = [{"iter": 0, "best": round(best_val, 8)}]
    stride = max(1, iterations // 8)

    for it in range(1, iterations + 1):
        gb_idx = int(torch.argmin(obj).item())
        sel, backend_used = select_indices(
            obj, method=selection, ts=3, seed=seed + it * 47, gb_idx=gb_idx, rho=rho
        )
        rabbit = best_pos.unsqueeze(0).expand(n, d) if selection == "naive" else pos[sel]
        x_mean = torch.mean(pos, dim=0, keepdim=True)

        e0 = 2.0 * torch.rand((n, 1), device=device, dtype=pos.dtype) - 1.0
        E = 2.0 * e0 * (1.0 - float(it - 1) / float(max(1, iterations)))
        abs_E = torch.abs(E)

        q = torch.rand((n, 1), device=device, dtype=pos.dtype)
        r1 = torch.rand((n, 1), device=device, dtype=pos.dtype)
        r2 = torch.rand((n, 1), device=device, dtype=pos.dtype)
        r3 = torch.rand((n, 1), device=device, dtype=pos.dtype)
        r4 = torch.rand((n, 1), device=device, dtype=pos.dtype)
        J = 2.0 * (1.0 - torch.rand((n, 1), device=device, dtype=pos.dtype))

        rand_hawk = pos[torch.randint(0, n, (n,), device=device)]
        exp_a = rand_hawk - r1 * torch.abs(rand_hawk - 2.0 * r2 * pos)
        exp_b = (rabbit - x_mean) - r3 * (lb + r4 * (ub - lb))
        explore_pos = torch.where(q >= 0.5, exp_a, exp_b)

        soft_besiege = (rabbit - pos) - E * torch.abs(J * rabbit - pos)
        hard_besiege = rabbit - E * torch.abs(rabbit - pos)
        exploit_pos = torch.where(abs_E >= 0.5, soft_besiege, hard_besiege)

        pos = torch.where(abs_E >= 1.0, explore_pos, exploit_pos)
        pos = torch.clamp(pos, min=lb, max=ub)

        obj = eval_fn(pos)
        cur_gb = int(torch.argmin(obj).item())
        cur_val = float(obj[cur_gb].item())
        if cur_val < best_val:
            best_val = cur_val
            best_pos = pos[cur_gb].clone()

        if it % stride == 0 or it == iterations:
            checkpoints.append({"iter": it, "best": round(best_val, 8)})

    return best_val, [float(v) for v in best_pos.detach().cpu().tolist()], checkpoints, backend_used


def run_meta_optimization(
    algorithm: str = "woa",
    selection: str = "auto",
    objective: str = "rastrigin",
    dim: int = 30,
    lower: float = -5.12,
    upper: float = 5.12,
    bounds: list[list[float]] | None = None,
    population: int = 1024,
    iterations: int = 300,
    migration_rate: float | None = None,
    objective_file: str | None = None,
    objective_fn: str = "evaluate",
    seed: int = 42,
) -> dict[str, Any]:
    """Run GPU-accelerated ABC, WOA, or HHO using CUDA warp-level selection."""
    import torch

    algo = (algorithm or "woa").strip().lower()
    if algo not in SUPPORTED_ALGORITHMS:
        return {"ok": False, "error": f"Unsupported algorithm '{algorithm}'. Choose {SUPPORTED_ALGORITHMS}."}

    sel_mode = (selection or "auto").strip().lower()
    if sel_mode not in SUPPORTED_SELECTIONS:
        return {"ok": False, "error": f"Unsupported selection '{selection}'. Choose {SUPPORTED_SELECTIONS}."}

    if sel_mode == "auto":
        sel_mode = "tournament" if algo == "abc" else "migration"

    rho = float(migration_rate) if migration_rate is not None else (
        1.0 / 32.0 if sel_mode == "migration" else 0.0
    )

    if bounds is not None:
        if not bounds or any(len(pair) != 2 for pair in bounds):
            return {"ok": False, "error": "bounds must be a non-empty list of [low, high] pairs."}
        dim = len(bounds)
        lb_list = [float(p[0]) for p in bounds]
        ub_list = [float(p[1]) for p in bounds]
    else:
        dim = max(1, int(dim))
        lb_list = [float(lower)] * dim
        ub_list = [float(upper)] * dim

    n = max(2, int(population))
    iters = max(1, int(iterations))
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")

    try:
        torch.manual_seed(int(seed))
        if use_cuda:
            torch.cuda.init()
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.reset_peak_memory_stats(device)

        lb = torch.tensor(lb_list, dtype=torch.float32, device=device).unsqueeze(0)
        ub = torch.tensor(ub_list, dtype=torch.float32, device=device).unsqueeze(0)
        eval_fn = _build_objective_fn(objective, dim, objective_file, objective_fn)

        t0 = time.perf_counter()
        pos = lb + torch.rand((n, dim), dtype=torch.float32, device=device) * (ub - lb)
        obj = eval_fn(pos)

        runners = {"abc": _run_abc, "woa": _run_woa, "hho": _run_hho}
        best_val, best_params, checkpoints, backend_used = runners[algo](
            pos, obj, eval_fn, lb, ub, sel_mode, iters, rho, int(seed)
        )

        if use_cuda:
            torch.cuda.synchronize(device)
            peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        else:
            peak_vram_mb = 0.0
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        total_evals = n * (iters * (2 if algo == "abc" else 1) + 1)

        return {
            "ok": True,
            "algorithm": algo,
            "selection": sel_mode,
            "migration_rate": round(rho, 6),
            "selection_backend": backend_used,
            "device": torch.cuda.get_device_name(0) if use_cuda else "cpu",
            "population": n,
            "dim": dim,
            "iterations": iters,
            "best_value": best_val,
            "best_params": [round(v, 6) for v in best_params],
            "elapsed_ms": elapsed_ms,
            "evals_per_sec": round(total_evals / max(1e-6, elapsed_ms / 1000.0), 1),
            "peak_vram_mb": peak_vram_mb,
            "convergence": checkpoints,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        if use_cuda:
            torch.cuda.empty_cache()


def get_gpu_optimizer_status() -> dict[str, Any]:
    """Fast non-torch status check for the GPU meta-optimizer."""
    return {
        "cuda_source_exists": CUDA_SRC_PATH.exists(),
        "cuda_dll_exists": CUDA_DLL_PATH.exists(),
        "cuda_dll_path": str(CUDA_DLL_PATH),
        "algorithms": list(SUPPORTED_ALGORITHMS),
        "selections": list(SUPPORTED_SELECTIONS),
        "builtin_objectives": list(BUILTIN_OBJECTIVES),
    }
