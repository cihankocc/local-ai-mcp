"""Tests for the permanent two-stage WSL GCC 15.2 verification and benchmarking sandbox."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_ai_mcp import cpp_sandbox, neurograph

HARNESS_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <vector>

void optimize_kernel(const float* a, const float* b, float* out, int n, float alpha);

static void fill_inputs(std::vector<float>& a, std::vector<float>& b, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < a.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        a[i] = (static_cast<float>(s & 0xFFFFu) / 32768.0f) - 1.0f;
        s = s * 1664525u + 1013904223u;
        b[i] = (static_cast<float>(s & 0xFFFFu) / 32768.0f) - 1.0f;
    }
}

#ifdef MODE_VERIFY
static void reference_kernel(const float* a, const float* b, float* out, int n, float alpha) {
    for (int i = 0; i < n; ++i) {
        float v = a[i] * alpha + b[i];
        if (v > 0.0f) {
            out[i] = v * v + 0.5f * b[i];
        } else {
            out[i] = 0.25f * v;
        }
    }
}

static int check_arrays(const float* ref_out, const float* cand_out, int n) {
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(cand_out[i])) {
            std::fprintf(stderr, "NONFINITE n=%d i=%d\n", n, i);
            return 2;
        }
        float diff = std::fabs(ref_out[i] - cand_out[i]);
        float tol = 1e-4f * (1.0f + std::fabs(ref_out[i]));
        if (diff > tol) {
            std::fprintf(stderr, "DIFF_FAIL n=%d i=%d ref=%.6f cand=%.6f\n", n, i, ref_out[i], cand_out[i]);
            return 2;
        }
    }
    return 0;
}

int main() {
    const int sizes[] = {0, 1, 7, 8, 17, 33, 256};
    for (int n : sizes) {
        std::vector<float> a(n), b(n), ref_out(n, -999.0f), cand_out(n, -999.0f);
        fill_inputs(a, b, 1337u + static_cast<uint32_t>(n));
        reference_kernel(a.data(), b.data(), ref_out.data(), n, 2.375f);
        optimize_kernel(a.data(), b.data(), cand_out.data(), n, 2.375f);
        if (check_arrays(ref_out.data(), cand_out.data(), n) != 0) {
            return 2;
        }
    }

    // Unaligned pointer + canary verification
    constexpr int UNALIGNED_N = 37;
    std::vector<float> ua(UNALIGNED_N + 2), ub(UNALIGNED_N + 2);
    std::vector<float> uref(UNALIGNED_N, -999.0f), ucand(UNALIGNED_N + 2, -999.0f);
    fill_inputs(ua, ub, 9999u);
    reference_kernel(ua.data() + 1, ub.data() + 1, uref.data(), UNALIGNED_N, 1.375f);
    optimize_kernel(ua.data() + 1, ub.data() + 1, ucand.data() + 1, UNALIGNED_N, 1.375f);
    if (check_arrays(uref.data(), ucand.data() + 1, UNALIGNED_N) != 0) {
        return 2;
    }
    if (ucand[0] != -999.0f || ucand[UNALIGNED_N + 1] != -999.0f) {
        return 2;
    }

    // Exact-zero threshold verification (> vs >=)
    constexpr int ZN = 17;
    std::vector<float> za(ZN, -2.0f), zb(ZN, 4.0f), zref(ZN), zcand(ZN);
    reference_kernel(za.data(), zb.data(), zref.data(), ZN, 2.0f);
    optimize_kernel(za.data(), zb.data(), zcand.data(), ZN, 2.0f);
    if (check_arrays(zref.data(), zcand.data(), ZN) != 0) {
        return 2;
    }

    std::printf("VERIFY_OK\n");
    return 0;
}
#endif

#ifdef MODE_BENCH
int main() {
    constexpr int N = 262144;
    constexpr int INNER_ITERS = 40;
    std::vector<float> a(N), b(N), out(N, 0.0f);
    fill_inputs(a, b, 42u);

    for (int w = 0; w < 5; ++w) {
        optimize_kernel(a.data(), b.data(), out.data(), N, 1.75f);
        asm volatile("" : : "r"(out.data()) : "memory");
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < INNER_ITERS; ++it) {
        optimize_kernel(a.data(), b.data(), out.data(), N, 1.75f + 0.0001f * static_cast<float>(it));
        asm volatile("" : : "r"(out.data()) : "memory");
    }
    auto t1 = std::chrono::steady_clock::now();
    volatile float sink = out[0] + out[N / 2] + out[N - 1];
    (void)sink;

    double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    std::printf("%.2f\n", total_ns / INNER_ITERS);
    return 0;
}
#endif
"""


@pytest.fixture(scope="module", autouse=True)
def _require_wsl_toolchain() -> None:
    st = cpp_sandbox.get_two_stage_sandbox_status()
    if not st.get("available"):
        pytest.skip(f"WSL GCC toolchain unavailable: {st.get('error')}")


def test_standalone_c_two_stage_pass() -> None:
    c_code = """
    #include <stdio.h>
    int main(void) {
        int acc = 0;
        for (int i = 1; i <= 16; ++i) {
            acc += i * 3;
        }
        printf("%d\\n", acc);
        return 0;
    }
    """
    res = neurograph.verify_c_cpp_code(c_code, lang="c", execute_if_main=True)
    assert res["success"] is True, res
    assert res["pipeline"] == "two_stage_wsl_gcc"
    assert res["compiled"] is True
    assert res["executed"] is True
    assert res["sanitizer_passed"] is True
    assert res["assembly"]["total_instructions"] > 0
    assert res["stage1_safety"]["passed"] is True
    assert res["stage2_perf"] is not None
    assert res["stage2_perf"]["asm_lines"] == res["assembly"]["total_instructions"]
    assert res["stage2_perf"]["text_bytes"] > 0
    assert "stack_spills" in res["stage2_perf"]


def test_stage1_asan_blocks_stage2() -> None:
    oob_c = """
    #include <stdlib.h>
    int main(void) {
        int *arr = (int *)malloc(4 * sizeof(int));
        arr[4] = 99;
        free(arr);
        return 0;
    }
    """
    res = neurograph.verify_c_cpp_code(oob_c, lang="c", execute_if_main=True)
    assert res["success"] is False
    assert res["pipeline"] == "two_stage_wsl_gcc"
    assert res["compiled"] is True
    assert res["sanitizer_passed"] is False
    assert res["stage1_safety"]["passed"] is False
    assert res["stage2_perf"] is None


def test_strict_warnings_werror() -> None:
    warn_c = """
    #include <stdio.h>
    int main(void) {
        int unused_var = 42;
        printf("ok\\n");
        return 0;
    }
    """
    relaxed = neurograph.verify_c_cpp_code(warn_c, lang="c", execute_if_main=True, strict_warnings=False)
    assert relaxed["success"] is True, relaxed
    assert relaxed["compiler_warnings"] >= 1
    assert relaxed["stage2_perf"] is not None

    strict = neurograph.verify_c_cpp_code(warn_c, lang="c", execute_if_main=True, strict_warnings=True)
    assert strict["success"] is False
    assert strict["compiled"] is False
    assert strict["stage1_safety"]["passed"] is False
    assert strict["stage2_perf"] is None


def test_separate_tu_harness_differential_and_speedup() -> None:
    baseline_cpp = """
    void optimize_kernel(const float* a, const float* b, float* out, int n, float alpha) {
        for (int i = 0; i < n; ++i) {
            float v = a[i] * alpha + b[i];
            if (v > 0.0f) {
                out[i] = v * v + 0.5f * b[i];
            } else {
                out[i] = 0.25f * v;
            }
        }
    }
    """

    bad_aligned_avx2 = """
    #include <immintrin.h>
    void optimize_kernel(const float* a, const float* b, float* out, int n, float alpha) {
        int i = 0;
        const __m256 valpha = _mm256_set1_ps(alpha);
        const __m256 vhalf = _mm256_set1_ps(0.5f);
        const __m256 vquarter = _mm256_set1_ps(0.25f);
        const __m256 vzero = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            __m256 va = _mm256_load_ps(a + i);
            __m256 vb = _mm256_load_ps(b + i);
            __m256 v = _mm256_fmadd_ps(va, valpha, vb);
            __m256 pos = _mm256_fmadd_ps(v, v, _mm256_mul_ps(vb, vhalf));
            __m256 neg = _mm256_mul_ps(v, vquarter);
            __m256 mask = _mm256_cmp_ps(v, vzero, _CMP_GT_OQ);
            _mm256_store_ps(out + i, _mm256_blendv_ps(neg, pos, mask));
        }
        for (; i < n; ++i) {
            float v = a[i] * alpha + b[i];
            out[i] = (v > 0.0f) ? (v * v + 0.5f * b[i]) : (0.25f * v);
        }
    }
    """

    vectorized_cpp = """
    void optimize_kernel(const float* __restrict a, const float* __restrict b, float* __restrict out, int n, float alpha) {
    #pragma GCC ivdep
        for (int i = 0; i < n; ++i) {
            float v = a[i] * alpha + b[i];
            float mask = (v > 0.0f) ? 1.0f : 0.0f;
            out[i] = mask * (v * v + 0.5f * b[i]) + (1.0f - mask) * (0.25f * v);
        }
    }
    """

    bad_res = neurograph.verify_c_cpp_code(
        bad_aligned_avx2,
        lang="cpp",
        execute_if_main=True,
        strict_warnings=True,
        baseline_code=baseline_cpp,
        harness_code=HARNESS_CPP,
        bench_repeats=5,
    )
    assert bad_res["success"] is False
    assert bad_res["stage1_safety"]["passed"] is False
    assert bad_res["stage2_perf"] is None

    good_res = neurograph.verify_c_cpp_code(
        vectorized_cpp,
        lang="cpp",
        execute_if_main=True,
        strict_warnings=True,
        benchmark=True,
        bench_repeats=5,
        baseline_code=baseline_cpp,
        harness_code=HARNESS_CPP,
    )
    assert good_res["success"] is True, good_res
    assert good_res["stage1_safety"]["passed"] is True
    assert good_res["stage2_perf"]["vec_loops"] >= 1
    assert good_res["stage2_perf"]["packed_simd_insns"] >= 10
    assert good_res["stage2_perf"]["benchmark"]["timing_source"] == "internal_harness"
    assert good_res["comparison"]["baseline_ok"] is True
    assert good_res["comparison"]["speedup"] >= 3.0
    assert good_res["comparison"]["is_elite"] is True

    # Repeat run reuses cached /tmp/local_ai_hcache objects seamlessly
    cached_res = neurograph.verify_c_cpp_code(
        vectorized_cpp,
        lang="cpp",
        execute_if_main=True,
        strict_warnings=True,
        benchmark=True,
        bench_repeats=5,
        baseline_code=baseline_cpp,
        harness_code=HARNESS_CPP,
    )
    assert cached_res["success"] is True, cached_res
    assert cached_res["comparison"]["baseline_ok"] is True
    assert cached_res["comparison"]["speedup"] >= 3.0


def test_standalone_pinned_benchmark() -> None:
    cpp_code = """
    #include <cstdio>
    #include <vector>
    int main() {
        std::vector<double> xs(8192, 1.25);
        double sum = 0.0;
        for (int it = 0; it < 200; ++it) {
            for (double v : xs) {
                sum += v * 0.5;
            }
        }
        std::printf("%.1f\\n", sum);
        return 0;
    }
    """
    res = neurograph.verify_c_cpp_code(
        cpp_code,
        lang="cpp",
        execute_if_main=True,
        benchmark=True,
        bench_repeats=5,
        pin_cpu_core=2,
    )
    assert res["success"] is True, res
    bench = res["stage2_perf"]["benchmark"]
    assert bench is not None
    assert bench["median_us"] > 0
    assert len(bench["samples_us"]) == 5
    assert bench["timing_source"] == "process_wall"
