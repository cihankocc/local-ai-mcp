"""Tests for RTX 4050 CUDA kernel PTXAS profiling, verification, and closed-loop autotuning."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_ai_mcp import cuda_sandbox, gpu_optimizer

SAMPLE_PTXAS = """
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z20warp_ballot_kernelPKfPfi' for 'sm_89'
ptxas info    : Function properties for _Z20warp_ballot_kernelPKfPfi
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 28 registers, 2048 bytes smem, 384 bytes cmem[0]
"""


def test_parse_ptxas_verbose_metrics() -> None:
    parsed = cuda_sandbox.parse_ptxas_verbose(SAMPLE_PTXAS, compute_cap="8.9", block_size=256)
    assert len(parsed) == 1
    k = parsed[0]
    assert k["registers"] == 28
    assert k["smem_bytes"] == 2048
    assert k["cmem0_bytes"] == 384
    assert k["total_spill_bytes"] == 0
    assert 0.0 < k["theoretical_occupancy_pct"] <= 100.0


CUDA_TEMPLATE = r"""
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 128
#endif
#ifndef SAFE_MODE
#define SAFE_MODE 1
#endif

__global__ void saxpy_kernel(const float* __restrict__ x, float* __restrict__ out, int n, float alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = x[idx] * alpha + 1.0f;
#if SAFE_MODE == 0
        val = val * -1.0f;  // Deliberately corrupt output when SAFE_MODE == 0
#endif
        out[idx] = val;
    }
}
"""

CUDA_BASELINE = r"""
__global__ void saxpy_kernel(const float* __restrict__ x, float* __restrict__ out, int n, float alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float acc = 0.0f;
        for (int k = 0; k < 16; ++k) {
            acc += x[idx] * (alpha * 0.0625f);
        }
        out[idx] = acc + 1.0f;
    }
}
"""

CUDA_HARNESS = r"""
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <vector>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 128
#endif

#define CUDA_OK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err)); \
        return 2; \
    } \
} while (0)

#ifdef MODE_VERIFY
int main() {
    const int N = 4099;
    std::vector<float> hx(N), ho(N, 0.0f);
    for (int i = 0; i < N; ++i) hx[i] = (float)(i % 97) * 0.25f;
    float *dx = nullptr, *dout = nullptr;
    CUDA_OK(cudaMalloc(&dx, N * sizeof(float)));
    CUDA_OK(cudaMalloc(&dout, N * sizeof(float)));
    CUDA_OK(cudaMemcpy(dx, hx.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    saxpy_kernel<<<blocks, BLOCK_SIZE>>>(dx, dout, N, 2.0f);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(ho.data(), dout, N * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(dx);
    cudaFree(dout);
    for (int i = 0; i < N; ++i) {
        float exp = hx[i] * 2.0f + 1.0f;
        if (fabsf(ho[i] - exp) > 1e-3f) {
            fprintf(stderr, "VERIFY_FAIL i=%d got=%.4f exp=%.4f\n", i, ho[i], exp);
            return 3;
        }
    }
    printf("VERIFY_OK\n");
    return 0;
}
#endif

#ifdef MODE_BENCH
int main() {
    const int N = 1 << 20;
    float *dx = nullptr, *dout = nullptr;
    CUDA_OK(cudaMalloc(&dx, N * sizeof(float)));
    CUDA_OK(cudaMalloc(&dout, N * sizeof(float)));
    CUDA_OK(cudaMemset(dx, 0, N * sizeof(float)));
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cudaEvent_t start, stop;
    CUDA_OK(cudaEventCreate(&start));
    CUDA_OK(cudaEventCreate(&stop));
    saxpy_kernel<<<blocks, BLOCK_SIZE>>>(dx, dout, N, 2.0f);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaEventRecord(start));
    for (int it = 0; it < 20; ++it) {
        saxpy_kernel<<<blocks, BLOCK_SIZE>>>(dx, dout, N, 2.0f);
    }
    CUDA_OK(cudaEventRecord(stop));
    CUDA_OK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dx);
    cudaFree(dout);
    printf("CUDA_BENCH_US:%.3f\n", (ms * 1000.0f) / 20.0f);
    return 0;
}
#endif
"""


def test_cuda_verify_and_autotune_live_rtx4050() -> None:
    st = cuda_sandbox.get_cuda_sandbox_status()
    if not st.get("available"):
        pytest.skip(f"CUDA sandbox unavailable: {st.get('error')}")

    msvc_env = gpu_optimizer.get_msvc_env()
    assert msvc_env is not None and "PATH" in msvc_env and "INCLUDE" in msvc_env and "LIB" in msvc_env

    bad = cuda_sandbox.verify_cuda_kernel(
        code=CUDA_TEMPLATE,
        harness_code=CUDA_HARNESS,
        extra_defines={"BLOCK_SIZE": 128, "SAFE_MODE": 0},
        benchmark=False,
    )
    assert bad["success"] is False

    good = cuda_sandbox.verify_cuda_kernel(
        code=CUDA_TEMPLATE,
        harness_code=CUDA_HARNESS,
        baseline_code=CUDA_BASELINE,
        block_size_hint=256,
        extra_defines={"BLOCK_SIZE": 256, "SAFE_MODE": 1},
        benchmark=True,
        bench_repeats=3,
    )
    assert good["success"] is True, good
    assert good["max_registers"] > 0
    assert good["min_occupancy_pct"] > 0.0
    assert good["benchmark"]["timing_source"] == "cuda_event"
    assert good["benchmark"]["median_us"] > 0.0
    assert good["comparison"]["baseline_ok"] is True

    tuned = cuda_sandbox.autotune_cuda_kernel(
        code=CUDA_TEMPLATE,
        harness_code=CUDA_HARNESS,
        param_space={"BLOCK_SIZE": [64, 128, 256], "SAFE_MODE": [0, 1]},
        max_evals=5,
        bench_repeats=3,
        seed=42,
    )
    assert tuned["ok"] is True, tuned
    assert tuned["failed_count"] >= 1
    assert tuned["passed_count"] >= 2
    assert tuned["best_params"]["SAFE_MODE"] == 1
    assert tuned["best_registers"] > 0
    assert tuned["best_median_us"] > 0.0

    # Benchmark compile failure must surface actual compiler error, not a swallowed stub
    bad_bench_harness = CUDA_HARNESS.replace(
        "cudaEvent_t start, stop;",
        "cudaEvent_t start, stop; undeclared_bench_symbol_xyz();",
    )
    bad_bench = cuda_sandbox.verify_cuda_kernel(
        code=CUDA_TEMPLATE,
        harness_code=bad_bench_harness,
        extra_defines={"BLOCK_SIZE": 128, "SAFE_MODE": 1},
        benchmark=True,
        bench_repeats=3,
    )
    bench_errs = " ".join((bad_bench.get("benchmark") or {}).get("errors") or [])
    assert "undeclared_bench_symbol_xyz" in bench_errs
