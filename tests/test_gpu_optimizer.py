"""Unit and live RTX 4050 CUDA tests for the warp-selection GPU meta-optimizer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_ai_mcp import gpu_optimizer


def test_cuda_warp_kernels_bit_exact_against_reference() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for native kernel verification"
    build_res = gpu_optimizer.build_cuda_kernel()
    assert build_res["ok"] is True, build_res

    rng = np.random.default_rng(12345)
    for n in (31, 33, 96, 100, 1000, 1024):
        for with_ties in (False, True):
            vals = rng.uniform(-5.0, 50.0, size=n).astype(np.float32)
            if with_ties and n >= 10:
                vals[1 : n // 2 : 3] = vals[0]
                vals[n - 1] = vals[2]

            t_obj = torch.from_numpy(vals).to("cuda:0")
            gb_idx = int(np.argmin(vals))

            # 1. Pure tournament
            cuda_t, back_t = gpu_optimizer.select_indices(
                t_obj, method="tournament", ts=3, seed=777 + n, use_native_cuda=True
            )
            assert back_t == "cuda_warp_dll"
            ref_t = gpu_optimizer.reference_warp_tournament(vals, ts=3, seed=777 + n)
            np.testing.assert_array_equal(cuda_t.cpu().numpy(), ref_t)

            # 2. Stochastic migration (rho = 1/32)
            cuda_m, back_m = gpu_optimizer.select_indices(
                t_obj,
                method="migration",
                ts=3,
                seed=888 + n,
                gb_idx=gb_idx,
                rho=1.0 / 32.0,
                use_native_cuda=True,
            )
            assert back_m == "cuda_warp_dll"
            ref_m = gpu_optimizer.reference_warp_tournament(
                vals, ts=3, seed=888 + n, gb_idx=gb_idx, rho=1.0 / 32.0
            )
            np.testing.assert_array_equal(cuda_m.cpu().numpy(), ref_m)

            # 3. Register-resident Ballot-Local
            cuda_b, back_b = gpu_optimizer.select_indices(
                t_obj,
                method="ballot_local",
                ts=3,
                alpha=1.2,
                seed=999 + n,
                use_native_cuda=True,
            )
            assert back_b == "cuda_warp_dll"
            ref_b = gpu_optimizer.reference_warp_ballot_local(
                vals, ts=3, alpha=1.2, seed=999 + n
            )
            np.testing.assert_array_equal(cuda_b.cpu().numpy(), ref_b)


def test_gpu_optimizers_live_rtx4050(tmp_path: Path) -> None:
    # 1. ABC (auto -> tournament) on Sphere
    abc_res = gpu_optimizer.run_meta_optimization(
        algorithm="abc",
        selection="auto",
        objective="sphere",
        dim=20,
        lower=-5.12,
        upper=5.12,
        population=512,
        iterations=200,
        seed=42,
    )
    assert abc_res["ok"] is True, abc_res
    assert abc_res["selection_backend"] == "cuda_warp_dll"
    assert abc_res["best_value"] < 1e-2

    # 2. WOA (auto -> migration rho=1/32) on Rastrigin
    woa_res = gpu_optimizer.run_meta_optimization(
        algorithm="woa",
        selection="auto",
        objective="rastrigin",
        dim=20,
        lower=-5.12,
        upper=5.12,
        population=512,
        iterations=200,
        seed=42,
    )
    assert woa_res["ok"] is True, woa_res
    assert woa_res["selection_backend"] == "cuda_warp_dll"
    assert woa_res["best_value"] < 5.0

    # 3. HHO + Ballot-Local on custom math expression with explicit bounds
    hho_res = gpu_optimizer.run_meta_optimization(
        algorithm="hho",
        selection="ballot_local",
        objective="((X[:, 0] - 3.0)**2 + (X[:, 1] + 2.0)**2)",
        bounds=[[-10.0, 10.0], [-10.0, 10.0]],
        population=256,
        iterations=150,
        seed=42,
    )
    assert hho_res["ok"] is True, hho_res
    assert hho_res["selection_backend"] == "cuda_warp_dll"
    assert abs(hho_res["best_params"][0] - 3.0) < 0.1
    assert abs(hho_res["best_params"][1] + 2.0) < 0.1

    # 4. External Python objective_file test
    ext_file = tmp_path / "custom_obj.py"
    ext_file.write_text(
        "def evaluate(X):\n"
        "    return (X[:, 0] + 1.5) ** 2 + (X[:, 1] - 4.25) ** 2 + (X[:, 2] - 0.5) ** 2\n",
        encoding="utf-8",
    )
    ext_res = gpu_optimizer.run_meta_optimization(
        algorithm="woa",
        selection="auto",
        bounds=[[-10.0, 10.0], [-10.0, 10.0], [-10.0, 10.0]],
        population=256,
        iterations=150,
        objective_file=str(ext_file),
        objective_fn="evaluate",
        seed=7,
    )
    assert ext_res["ok"] is True, ext_res
    assert ext_res["best_value"] < 1e-2
    assert abs(ext_res["best_params"][0] + 1.5) < 0.1
    assert abs(ext_res["best_params"][1] - 4.25) < 0.1
    assert abs(ext_res["best_params"][2] - 0.5) < 0.1


def test_gpu_optimizer_blocks_unsafe_ast_expression() -> None:
    unsafe_expr = "().__class__.__bases__[0].__subclasses__()"
    with pytest.raises(ValueError):
        gpu_optimizer._validate_objective_ast(unsafe_expr)

    res = gpu_optimizer.run_meta_optimization(
        algorithm="woa",
        objective=unsafe_expr,
        dim=2,
        population=16,
        iterations=2,
    )
    assert res["ok"] is False
    assert "Disallowed" in (res.get("error") or "")
