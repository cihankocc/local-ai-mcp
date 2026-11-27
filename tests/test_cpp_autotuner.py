"""Live closed-loop CUDA surrogate + 2-stage WSL GCC autotuner verification."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_ai_mcp import cpp_autotuner, cpp_sandbox

KERNEL_TEMPLATE = """
#include <cstdint>

void scale_accumulate(const float* __restrict a, float* __restrict out, int n, float k) {
#if SAFE_MODE == 0
    // Deliberately trigger an ASan out-of-bounds write when SAFE_MODE == 0
    out[n + 32] = 1.0f;
#endif
    int i = 0;
#if UNROLL == 4
    for (; i + 4 <= n; i += 4) {
        out[i]     = a[i]     * k + 1.0f;
        out[i + 1] = a[i + 1] * k + 1.0f;
        out[i + 2] = a[i + 2] * k + 1.0f;
        out[i + 3] = a[i + 3] * k + 1.0f;
    }
#elif UNROLL == 2
    for (; i + 2 <= n; i += 2) {
        out[i]     = a[i]     * k + 1.0f;
        out[i + 1] = a[i + 1] * k + 1.0f;
    }
#endif
    for (; i < n; ++i) {
        out[i] = a[i] * k + 1.0f;
    }
}
"""

HARNESS = """
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

void scale_accumulate(const float* a, float* out, int n, float k);

#ifdef MODE_VERIFY
int main() {
    std::vector<float> a(37), out(37, 0.0f);
    for (int i = 0; i < 37; ++i) a[i] = static_cast<float>(i) * 0.5f;
    scale_accumulate(a.data(), out.data(), 37, 2.0f);
    for (int i = 0; i < 37; ++i) {
        float exp = a[i] * 2.0f + 1.0f;
        if (std::fabs(out[i] - exp) > 1e-5f) return 2;
    }
    std::printf("VERIFY_OK\\n");
    return 0;
}
#endif

#ifdef MODE_BENCH
int main() {
    constexpr int N = 131072;
    std::vector<float> a(N, 1.25f), out(N, 0.0f);
    for (int w = 0; w < 3; ++w) {
        scale_accumulate(a.data(), out.data(), N, 1.5f);
        asm volatile("" : : "r"(out.data()) : "memory");
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) {
        scale_accumulate(a.data(), out.data(), N, 1.5f + 0.001f * static_cast<float>(it));
        asm volatile("" : : "r"(out.data()) : "memory");
    }
    auto t1 = std::chrono::steady_clock::now();
    volatile float sink = out[0] + out[N - 1];
    (void)sink;
    double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    std::printf("%.2f\\n", ns / 20.0);
    return 0;
}
#endif
"""


def test_cpp_autotuner_asan_gate_and_cuda_surrogate() -> None:
    st = cpp_sandbox.get_two_stage_sandbox_status()
    if not st.get("available"):
        pytest.skip(f"WSL GCC toolchain unavailable: {st.get('error')}")

    res = cpp_autotuner.autotune_cpp_kernel(
        code=KERNEL_TEMPLATE,
        harness_code=HARNESS,
        param_space={"UNROLL": [1, 2, 4], "SAFE_MODE": [0, 1]},
        lang="cpp",
        max_evals=6,
        bench_repeats=3,
        strict_warnings=False,
        seed=7,
    )
    assert res["ok"] is True, res
    assert res["failed_count"] >= 1, "SAFE_MODE=0 must be rejected by Stage 1 ASan!"
    assert res["passed_count"] >= 2
    assert res["best_params"]["SAFE_MODE"] == 1
    assert res["best_median_us"] > 0
    assert res["surrogate_backend"] == "numpy_idw_ucb"
    assert len(res["leaderboard"]) >= 2
    failed = [t for t in res["trials"] if not t["passed"]]
    assert failed
    assert any("AddressSanitizer" in (t.get("reason") or "") or "Stage 1" in (t.get("reason") or "") for t in failed)
