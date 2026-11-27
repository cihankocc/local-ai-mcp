#include <cuda_runtime.h>
#include <math.h>
#include <math_constants.h>

namespace {

__device__ __forceinline__ unsigned int xorshift32(unsigned int x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

__device__ __forceinline__ unsigned int init_lane_rng(unsigned int seed, int idx) {
    unsigned int s = seed + 54321u * static_cast<unsigned int>(idx);
    if (s == 0u) {
        s = 2463534242u;
    }
    return xorshift32(s);
}

__global__ void warp_tournament_kernel(
    const float* __restrict__ d_obj,
    int n,
    int ts,
    unsigned int seed,
    int gb_idx,
    float rho,
    int* __restrict__ d_sel
) {
    int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    int lane = static_cast<int>(threadIdx.x) & 31;
    bool active = (idx < n);

    unsigned int s = init_lane_rng(seed, idx);
    float my_obj = active ? d_obj[idx] : CUDART_INF_F;
    int winner = idx;
    float best_obj = my_obj;

    for (int r = 0; r < ts; ++r) {
        s = xorshift32(s);
        int delta = static_cast<int>(s & 31u);
        if (delta == 0) {
            delta = 1;
        }
        float n_obj = __shfl_xor_sync(0xFFFFFFFFu, my_obj, delta);
        int j = idx - lane + (lane ^ delta);
        if (j < n && n_obj < best_obj) {
            best_obj = n_obj;
            winner = j;
        }
    }

    if (rho > 0.0f && gb_idx >= 0 && gb_idx < n) {
        unsigned int m_init = (seed ^ 0x9E3779B9u) + 1234567u * static_cast<unsigned int>(idx) + 1u;
        if (m_init == 0u) {
            m_init = 362436069u;
        }
        unsigned int ms = xorshift32(m_init);
        float u = static_cast<float>(ms & 0x00FFFFFFu) / 16777216.0f;
        if (u < rho && d_obj[gb_idx] < best_obj) {
            winner = gb_idx;
        }
    }

    if (active) {
        d_sel[idx] = winner;
    }
}

__global__ void warp_ballot_local_kernel(
    const float* __restrict__ d_obj,
    int n,
    int ts,
    float alpha,
    unsigned int seed,
    int* __restrict__ d_sel
) {
    int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    int lane = static_cast<int>(threadIdx.x) & 31;
    bool active = (idx < n);

    unsigned int s = init_lane_rng(seed, idx);
    float f = -CUDART_INF_F;
    if (active) {
        float raw = d_obj[idx];
        f = (raw >= 0.0f) ? (1.0f / (1.0f + raw)) : (1.0f + fabsf(raw));
    }

    unsigned int active_mask = __ballot_sync(0xFFFFFFFFu, active);
    int active_count = __popc(active_mask);

    float sum_f = active ? f : 0.0f;
    for (int offset = 16; offset >= 1; offset >>= 1) {
        sum_f += __shfl_xor_sync(0xFFFFFFFFu, sum_f, offset);
    }
    float warp_mean = (active_count > 0) ? (sum_f / static_cast<float>(active_count)) : 0.0f;
    float threshold = alpha * warp_mean;

    bool is_elite = active && (f > threshold);
    unsigned int elite_mask = __ballot_sync(0xFFFFFFFFu, is_elite);
    int elite_count = __popc(elite_mask);

    int winner = idx;
    float best_fit = f;

    if (elite_count >= 2) {
        for (int r = 0; r < ts; ++r) {
            s = xorshift32(s);
            int delta = static_cast<int>(s & 31u);
            if (delta == 0) {
                delta = 1;
            }
            float n_fit = __shfl_xor_sync(0xFFFFFFFFu, f, delta);
            int n_el = __shfl_xor_sync(0xFFFFFFFFu, is_elite ? 1 : 0, delta);
            int j = idx - lane + (lane ^ delta);
            if (j < n && n_el != 0 && n_fit > best_fit) {
                best_fit = n_fit;
                winner = j;
            }
        }
        if (winner == idx && !is_elite) {
            winner = idx - lane + (__ffs(static_cast<int>(elite_mask)) - 1);
        }
    } else if (elite_count == 1) {
        winner = idx - lane + (__ffs(static_cast<int>(elite_mask)) - 1);
    } else {
        for (int r = 0; r < ts; ++r) {
            s = xorshift32(s);
            int delta = static_cast<int>(s & 31u);
            if (delta == 0) {
                delta = 1;
            }
            float n_fit = __shfl_xor_sync(0xFFFFFFFFu, f, delta);
            int j = idx - lane + (lane ^ delta);
            if (j < n && n_fit > best_fit) {
                best_fit = n_fit;
                winner = j;
            }
        }
    }

    if (active) {
        d_sel[idx] = winner;
    }
}

}  // namespace

extern "C" {

__declspec(dllexport) int launch_warp_tournament(
    const float* d_obj,
    int n,
    int ts,
    unsigned int seed,
    int gb_idx,
    float rho,
    int* d_sel
) {
    if (n <= 0) {
        return 0;
    }
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    warp_tournament_kernel<<<blocks, threads>>>(d_obj, n, ts, seed, gb_idx, rho, d_sel);
    return static_cast<int>(cudaGetLastError());
}

__declspec(dllexport) int launch_warp_ballot_local(
    const float* d_obj,
    int n,
    int ts,
    float alpha,
    unsigned int seed,
    int* d_sel
) {
    if (n <= 0) {
        return 0;
    }
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    warp_ballot_local_kernel<<<blocks, threads>>>(d_obj, n, ts, alpha, seed, d_sel);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
