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

__device__ __forceinline__ float rand01(unsigned int& s) {
    s = xorshift32(s);
    return static_cast<float>(s & 0x00FFFFFFu) / 16777216.0f;
}

__global__ void init_woa_pop_kernel(
    const int* __restrict__ d_ub,
    int n,
    int dim,
    unsigned int seed,
    float* __restrict__ d_pos
) {
    int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= n) return;
    unsigned int s = init_lane_rng(seed, idx);
    for (int d = 0; d < dim; ++d) {
        float u = rand01(s);
        d_pos[idx * dim + d] = u * static_cast<float>(d_ub[d]);
    }
}

__global__ void eval_idw_ucb_kernel(
    const float* __restrict__ d_points,
    int n_points,
    int dim,
    const float* __restrict__ d_obs_x,
    const float* __restrict__ d_obs_y,
    int n_obs,
    float ucb_beta,
    float* __restrict__ d_out_scores
) {
    int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= n_points) return;

    const float* x = d_points + idx * dim;
    float w_sum = 0.0f;
    float wy_sum = 0.0f;
    float min_d2 = 1e30f;

    for (int o = 0; o < n_obs; ++o) {
        const float* ox = d_obs_x + o * dim;
        float d2 = 0.0f;
        for (int d = 0; d < dim; ++d) {
            float diff = x[d] - ox[d];
            d2 += diff * diff;
        }
        float w = 1.0f / (d2 + 1e-3f);
        w_sum += w;
        wy_sum += w * d_obs_y[o];
        if (d2 < min_d2) {
            min_d2 = d2;
        }
    }

    float pred = (w_sum > 0.0f) ? (wy_sum / w_sum) : 0.0f;
    float min_dist = sqrtf(min_d2 + 1e-6f);
    d_out_scores[idx] = pred - ucb_beta * min_dist;
}

__global__ void woa_update_step_kernel(
    const float* __restrict__ d_pos,
    const int* __restrict__ d_sel,
    const int* __restrict__ d_ub,
    int n,
    int dim,
    int iter,
    int max_iters,
    unsigned int seed,
    float* __restrict__ d_pos_next
) {
    int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= n) return;

    unsigned int s = init_lane_rng(seed, idx + iter * 1009);
    float t_frac = static_cast<float>(iter - 1) / static_cast<float>(max_iters > 1 ? max_iters : 1);
    float a = 2.0f * (1.0f - t_frac);
    float a2 = -1.0f - t_frac;

    float p = rand01(s);
    float r1 = rand01(s);
    float r2 = rand01(s);
    float A = 2.0f * a * r1 - a;
    float C = 2.0f * r2;
    float l = (a2 - 1.0f) * rand01(s) + 1.0f;

    s = xorshift32(s);
    int rand_idx = static_cast<int>(s % static_cast<unsigned int>(n));
    int leader_idx = d_sel[idx];
    if (leader_idx < 0 || leader_idx >= n) leader_idx = 0;

    bool enc = (p < 0.5f) && (fabsf(A) < 1.0f);
    bool exp_m = (p < 0.5f) && (fabsf(A) >= 1.0f);
    float cos_term = expf(l) * cosf(6.28318530718f * l);

    for (int d = 0; d < dim; ++d) {
        float x = d_pos[idx * dim + d];
        float nx;
        if (enc) {
            float ld = d_pos[leader_idx * dim + d];
            nx = ld - A * fabsf(C * ld - x);
        } else if (exp_m) {
            float rx = d_pos[rand_idx * dim + d];
            nx = rx - A * fabsf(C * rx - x);
        } else {
            float ld = d_pos[leader_idx * dim + d];
            nx = fabsf(ld - x) * cos_term + ld;
        }
        float ub_f = static_cast<float>(d_ub[d]);
        if (nx < 0.0f) nx = 0.0f;
        if (nx > ub_f) nx = ub_f;
        d_pos_next[idx * dim + d] = nx;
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

__declspec(dllexport) int launch_surrogate_woa_suggest(
    const float* h_obs_x,
    const float* h_obs_y,
    int n_obs,
    int dim,
    const int* h_upper_bounds,
    const int* h_unvisited,
    int n_unvisited,
    unsigned int seed,
    int iterations,
    int* out_best_unvisited_idx
) {
    if (!h_obs_x || !h_obs_y || !h_upper_bounds || !h_unvisited || !out_best_unvisited_idx ||
        n_obs <= 0 || dim <= 0 || n_unvisited <= 0) {
        return 1;
    }
    *out_best_unvisited_idx = 0;

    double mean_y = 0.0;
    for (int i = 0; i < n_obs; ++i) mean_y += static_cast<double>(h_obs_y[i]);
    mean_y /= static_cast<double>(n_obs);
    double var_y = 0.0;
    for (int i = 0; i < n_obs; ++i) {
        double dv = static_cast<double>(h_obs_y[i]) - mean_y;
        var_y += dv * dv;
    }
    float y_span = (n_obs > 1)
        ? static_cast<float>(sqrt(var_y / static_cast<double>(n_obs - 1)))
        : fmaxf(1.0f, fabsf(h_obs_y[0]) * 0.1f);
    float ucb_beta = fmaxf(0.05f, 0.15f * y_span);

    const int n_pop = 128;
    const int iters = (iterations > 0) ? iterations : 30;

    float *d_obs_x = nullptr, *d_obs_y = nullptr;
    float *d_pos = nullptr, *d_pos_next = nullptr, *d_obj = nullptr;
    float *d_cand_f = nullptr, *d_cand_scores = nullptr;
    int *d_ub = nullptr, *d_sel = nullptr;

    cudaError_t err = cudaMalloc(&d_obs_x, static_cast<size_t>(n_obs) * dim * sizeof(float));
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMalloc(&d_obs_y, static_cast<size_t>(n_obs) * sizeof(float));
    if (err != cudaSuccess) { cudaFree(d_obs_x); return static_cast<int>(err); }
    err = cudaMalloc(&d_ub, static_cast<size_t>(dim) * sizeof(int));
    if (err != cudaSuccess) { cudaFree(d_obs_x); cudaFree(d_obs_y); return static_cast<int>(err); }
    err = cudaMalloc(&d_pos, static_cast<size_t>(n_pop) * dim * sizeof(float));
    if (err != cudaSuccess) { cudaFree(d_obs_x); cudaFree(d_obs_y); cudaFree(d_ub); return static_cast<int>(err); }
    err = cudaMalloc(&d_pos_next, static_cast<size_t>(n_pop) * dim * sizeof(float));
    if (err != cudaSuccess) { cudaFree(d_obs_x); cudaFree(d_obs_y); cudaFree(d_ub); cudaFree(d_pos); return static_cast<int>(err); }
    err = cudaMalloc(&d_obj, static_cast<size_t>(n_pop) * sizeof(float));
    if (err != cudaSuccess) { cudaFree(d_obs_x); cudaFree(d_obs_y); cudaFree(d_ub); cudaFree(d_pos); cudaFree(d_pos_next); return static_cast<int>(err); }
    err = cudaMalloc(&d_sel, static_cast<size_t>(n_pop) * sizeof(int));
    if (err != cudaSuccess) { cudaFree(d_obs_x); cudaFree(d_obs_y); cudaFree(d_ub); cudaFree(d_pos); cudaFree(d_pos_next); cudaFree(d_obj); return static_cast<int>(err); }

    cudaMemcpy(d_obs_x, h_obs_x, static_cast<size_t>(n_obs) * dim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_obs_y, h_obs_y, static_cast<size_t>(n_obs) * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ub, h_upper_bounds, static_cast<size_t>(dim) * sizeof(int), cudaMemcpyHostToDevice);

    init_woa_pop_kernel<<<1, n_pop>>>(d_ub, n_pop, dim, seed, d_pos);
    eval_idw_ucb_kernel<<<1, n_pop>>>(d_pos, n_pop, dim, d_obs_x, d_obs_y, n_obs, ucb_beta, d_obj);

    float h_obj[n_pop];
    float h_pos_row[64];
    float h_best_pos[64];
    float best_val = 1e30f;

    cudaMemcpy(h_obj, d_obj, static_cast<size_t>(n_pop) * sizeof(float), cudaMemcpyDeviceToHost);
    int gb_idx = 0;
    for (int i = 0; i < n_pop; ++i) {
        if (h_obj[i] < h_obj[gb_idx]) gb_idx = i;
    }
    best_val = h_obj[gb_idx];
    const int safe_dim = (dim <= 64) ? dim : 64;
    cudaMemcpy(h_best_pos, d_pos + gb_idx * dim, static_cast<size_t>(safe_dim) * sizeof(float), cudaMemcpyDeviceToHost);

    for (int it = 1; it <= iters; ++it) {
        warp_tournament_kernel<<<1, n_pop>>>(d_obj, n_pop, 3, seed + static_cast<unsigned int>(it) * 31u, gb_idx, 1.0f / 32.0f, d_sel);
        woa_update_step_kernel<<<1, n_pop>>>(d_pos, d_sel, d_ub, n_pop, dim, it, iters, seed + static_cast<unsigned int>(it) * 97u, d_pos_next);
        float* tmp = d_pos; d_pos = d_pos_next; d_pos_next = tmp;
        eval_idw_ucb_kernel<<<1, n_pop>>>(d_pos, n_pop, dim, d_obs_x, d_obs_y, n_obs, ucb_beta, d_obj);
        cudaMemcpy(h_obj, d_obj, static_cast<size_t>(n_pop) * sizeof(float), cudaMemcpyDeviceToHost);
        gb_idx = 0;
        for (int i = 0; i < n_pop; ++i) {
            if (h_obj[i] < h_obj[gb_idx]) gb_idx = i;
        }
        if (h_obj[gb_idx] < best_val) {
            best_val = h_obj[gb_idx];
            cudaMemcpy(h_pos_row, d_pos + gb_idx * dim, static_cast<size_t>(safe_dim) * sizeof(float), cudaMemcpyDeviceToHost);
            for (int d = 0; d < safe_dim; ++d) h_best_pos[d] = h_pos_row[d];
        }
    }

    int matched_unvisited = -1;
    if (dim <= 64) {
        int rounded[64];
        for (int d = 0; d < dim; ++d) {
            int v = static_cast<int>(lroundf(h_best_pos[d]));
            if (v < 0) v = 0;
            if (v > h_upper_bounds[d]) v = h_upper_bounds[d];
            rounded[d] = v;
        }
        for (int u = 0; u < n_unvisited; ++u) {
            bool eq = true;
            for (int d = 0; d < dim; ++d) {
                if (h_unvisited[u * dim + d] != rounded[d]) { eq = false; break; }
            }
            if (eq) { matched_unvisited = u; break; }
        }
    }

    if (matched_unvisited >= 0) {
        *out_best_unvisited_idx = matched_unvisited;
    } else {
        size_t cand_count = static_cast<size_t>(n_unvisited);
        float* h_cand_f = new float[cand_count * dim];
        float* h_cand_scores = new float[cand_count];
        for (size_t i = 0; i < cand_count * static_cast<size_t>(dim); ++i) {
            h_cand_f[i] = static_cast<float>(h_unvisited[i]);
        }
        if (cudaMalloc(&d_cand_f, cand_count * dim * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_cand_scores, cand_count * sizeof(float)) == cudaSuccess) {
            cudaMemcpy(d_cand_f, h_cand_f, cand_count * dim * sizeof(float), cudaMemcpyHostToDevice);
            int thr = 128;
            int blk = (n_unvisited + thr - 1) / thr;
            eval_idw_ucb_kernel<<<blk, thr>>>(d_cand_f, n_unvisited, dim, d_obs_x, d_obs_y, n_obs, ucb_beta, d_cand_scores);
            cudaMemcpy(h_cand_scores, d_cand_scores, cand_count * sizeof(float), cudaMemcpyDeviceToHost);
            int best_u = 0;
            for (int u = 1; u < n_unvisited; ++u) {
                if (h_cand_scores[u] < h_cand_scores[best_u]) best_u = u;
            }
            *out_best_unvisited_idx = best_u;
        }
        if (d_cand_f) cudaFree(d_cand_f);
        if (d_cand_scores) cudaFree(d_cand_scores);
        delete[] h_cand_f;
        delete[] h_cand_scores;
    }

    err = cudaGetLastError();
    cudaFree(d_obs_x);
    cudaFree(d_obs_y);
    cudaFree(d_ub);
    cudaFree(d_pos);
    cudaFree(d_pos_next);
    cudaFree(d_obj);
    cudaFree(d_sel);
    return static_cast<int>(err);
}

}  // extern "C"
