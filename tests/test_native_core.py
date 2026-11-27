"""Tests for the C++20/AVX2/OpenMP native engine and zero-PyTorch CUDA surrogate."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_ai_mcp import native_core


def test_native_core_build_and_cosine_topk_exactness() -> None:
    build = native_core.build_native_core()
    assert build["ok"] is True, build
    status = native_core.get_native_core_status()
    assert status["available"] is True
    assert status["avx2"] is True
    assert status["omp_threads"] >= 1

    rng = np.random.default_rng(7)
    for n, d, k in ((128, 63, 5), (2500, 768, 10)):
        mat = rng.normal(size=(n, d)).astype(np.float32)
        mat /= np.linalg.norm(mat, axis=1, keepdims=True)
        q = rng.normal(size=(d,)).astype(np.float32)
        q /= np.linalg.norm(q)

        res_f32 = native_core.cosine_topk_f32(mat, q, k)
        assert res_f32 is not None
        idx_c, sc_c = res_f32

        ref_scores = mat @ q
        ref_idx = np.argsort(ref_scores)[::-1][:k]
        np.testing.assert_array_equal(idx_c, ref_idx)
        np.testing.assert_allclose(sc_c, ref_scores[ref_idx], atol=1e-4)


def test_native_csr_dijkstra_equivalence() -> None:
    # Weighted 6-node graph with cycle and multi-path weights
    adj = {
        0: [(1, 1.0), (2, 4.0)],
        1: [(2, 1.5), (3, 5.0)],
        2: [(3, 1.0), (4, 3.0)],
        3: [(5, 2.0), (0, 0.5)],
        4: [(5, 0.5)],
        5: [],
    }
    n = 6
    row_ptr = [0]
    col_idx = []
    weights = []
    for u in range(n):
        for v, w in adj[u]:
            col_idx.append(v)
            weights.append(w)
        row_ptr.append(len(col_idx))

    rp = np.asarray(row_ptr, dtype=np.int32)
    ci = np.asarray(col_idx, dtype=np.int32)
    wt = np.asarray(weights, dtype=np.float32)

    br = native_core.dijkstra_blast_radius(n, rp, ci, wt, start_node=0, max_depth=4)
    assert br is not None
    nodes, depths, costs, parents = br
    by_node = {int(nd): (int(dp), round(float(ct), 3)) for nd, dp, ct in zip(nodes, depths, costs)}
    # 0 -> 1 (1.0) -> 2 (2.5) -> 3 (3.5) -> 5 (5.5); node 4 via 2 (5.5)
    assert by_node[1] == (1, 1.0)
    assert by_node[2] == (2, 2.5)
    assert by_node[3] == (3, 3.5)
    assert by_node[5] == (4, 5.5)
    assert parents[5] in (3, 4)

    sp = native_core.dijkstra_shortest_path(n, rp, ci, wt, src_node=0, dst_node=5)
    assert sp is not None
    p_nodes, p_edges, p_cost = sp
    assert int(p_nodes[0]) == 0 and int(p_nodes[-1]) == 5
    assert round(p_cost, 3) == 5.5
    assert len(p_nodes) == len(p_edges)

    unreach = native_core.dijkstra_shortest_path(n, rp, ci, wt, src_node=5, dst_node=0)
    assert unreach is not None and len(unreach[0]) == 0


def test_surrogate_is_exact_argmin_without_pytorch() -> None:
    code = """
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r'%s')
from local_ai_mcp import cpp_autotuner
obs_x = [[0.0, 0.0], [2.0, 2.0], [1.0, 0.0]]
obs_y = [120.0, 45.0, 80.0]
unv = [(0, 1), (1, 1), (2, 1), (0, 2), (1, 2)]
cand, backend = cpp_autotuner._surrogate_suggest_next(
    dim=2,
    upper_bounds=[2, 2],
    observed_x=obs_x,
    observed_y=obs_y,
    unvisited=unv,
    seed=42,
)
assert "torch" not in sys.modules, "PyTorch should not be imported by surrogate!"
assert backend == "numpy_idw_ucb", backend
xo = np.asarray(obs_x, dtype=np.float32)
yo = np.asarray(obs_y, dtype=np.float32)
beta = max(0.05, 0.15 * float(np.std(yo)))
best = min(
    unv,
    key=lambda t: float(
        np.sum((1.0 / (np.sum((xo - t) ** 2, axis=1) + 1e-3)) * yo)
        / np.sum(1.0 / (np.sum((xo - t) ** 2, axis=1) + 1e-3))
        - beta * np.sqrt(np.min(np.sum((xo - t) ** 2, axis=1)) + 1e-6)
    ),
)
assert cand == best, (cand, best)
print(cand, backend)
""" % str(SRC_DIR)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30.0,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "numpy_idw_ucb" in proc.stdout
