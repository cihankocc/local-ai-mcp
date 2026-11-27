#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(_WIN32)
#define NATIVE_EXPORT __declspec(dllexport)
#else
#define NATIVE_EXPORT __attribute__((visibility("default")))
#endif

namespace {

inline float dot_f32_row(const float* a, const float* b, int dim) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m256 va0 = _mm256_loadu_ps(a + i);
        __m256 vb0 = _mm256_loadu_ps(b + i);
        __m256 va1 = _mm256_loadu_ps(a + i + 8);
        __m256 vb1 = _mm256_loadu_ps(b + i + 8);
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
    }
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 low = _mm256_castps256_ps128(acc0);
    __m128 high = _mm256_extractf128_ps(acc0, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    float total = _mm_cvtss_f32(sum128);
    for (; i < dim; ++i) {
        total += a[i] * b[i];
    }
    return total;
#else
    float total = 0.0f;
    for (int i = 0; i < dim; ++i) {
        total += a[i] * b[i];
    }
    return total;
#endif
}

inline float dot_i8_f32_row(const int8_t* a_q, const float* b, int dim) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m128i q8_0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(a_q + i));
        __m128i q8_1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(a_q + i + 8));
        __m256i q32_0 = _mm256_cvtepi8_epi32(q8_0);
        __m256i q32_1 = _mm256_cvtepi8_epi32(q8_1);
        __m256 f0 = _mm256_cvtepi32_ps(q32_0);
        __m256 f1 = _mm256_cvtepi32_ps(q32_1);
        __m256 vb0 = _mm256_loadu_ps(b + i);
        __m256 vb1 = _mm256_loadu_ps(b + i + 8);
        acc0 = _mm256_fmadd_ps(f0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(f1, vb1, acc1);
    }
    for (; i + 8 <= dim; i += 8) {
        __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(a_q + i));
        __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
        __m256 vb = _mm256_loadu_ps(b + i);
        acc0 = _mm256_fmadd_ps(f, vb, acc0);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 low = _mm256_castps256_ps128(acc0);
    __m128 high = _mm256_extractf128_ps(acc0, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    float total = _mm_cvtss_f32(sum128);
    for (; i < dim; ++i) {
        total += static_cast<float>(a_q[i]) * b[i];
    }
    return total;
#else
    float total = 0.0f;
    for (int i = 0; i < dim; ++i) {
        total += static_cast<float>(a_q[i]) * b[i];
    }
    return total;
#endif
}

struct ScoreIdx {
    float score;
    int idx;
};

struct MinHeapCmp {
    bool operator()(const ScoreIdx& a, const ScoreIdx& b) const {
        return a.score > b.score;
    }
};

}  // namespace

extern "C" {

NATIVE_EXPORT void native_info(int* out_avx2, int* out_omp_threads) {
#if defined(__AVX2__)
    if (out_avx2) *out_avx2 = 1;
#else
    if (out_avx2) *out_avx2 = 0;
#endif
#if defined(_OPENMP)
    if (out_omp_threads) *out_omp_threads = omp_get_max_threads();
#else
    if (out_omp_threads) *out_omp_threads = 1;
#endif
}

NATIVE_EXPORT int native_cosine_topk_f32(
    const float* matrix,
    const float* query,
    int n,
    int dim,
    int k,
    int* out_idx,
    float* out_scores
) {
    if (!matrix || !query || !out_idx || !out_scores || n <= 0 || dim <= 0 || k <= 0) {
        return 0;
    }
    const int top_k = std::min(n, k);

#if defined(_OPENMP)
    const int num_threads = (n >= 1024) ? std::max(1, omp_get_max_threads()) : 1;
#else
    const int num_threads = 1;
#endif

    std::vector<std::vector<ScoreIdx>> thread_heaps(static_cast<size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        thread_heaps[static_cast<size_t>(t)].reserve(static_cast<size_t>(top_k));
    }

#if defined(_OPENMP)
    #pragma omp parallel if(n >= 1024) num_threads(num_threads)
#endif
    {
#if defined(_OPENMP)
        const int tid = (num_threads > 1) ? omp_get_thread_num() : 0;
        #pragma omp for schedule(static) nowait
#else
        const int tid = 0;
#endif
        for (int row = 0; row < n; ++row) {
            const float sc = dot_f32_row(matrix + static_cast<size_t>(row) * dim, query, dim);
            auto& heap = thread_heaps[static_cast<size_t>(tid)];
            if (static_cast<int>(heap.size()) < top_k) {
                heap.push_back({sc, row});
                std::push_heap(heap.begin(), heap.end(), MinHeapCmp{});
            } else if (sc > heap.front().score) {
                std::pop_heap(heap.begin(), heap.end(), MinHeapCmp{});
                heap.back() = {sc, row};
                std::push_heap(heap.begin(), heap.end(), MinHeapCmp{});
            }
        }
    }

    std::vector<ScoreIdx> merged;
    merged.reserve(static_cast<size_t>(top_k) * static_cast<size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        const auto& heap = thread_heaps[static_cast<size_t>(t)];
        merged.insert(merged.end(), heap.begin(), heap.end());
    }

    std::partial_sort(
        merged.begin(),
        merged.begin() + top_k,
        merged.end(),
        [](const ScoreIdx& a, const ScoreIdx& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.idx < b.idx;
        }
    );

    for (int i = 0; i < top_k; ++i) {
        out_idx[i] = merged[static_cast<size_t>(i)].idx;
        out_scores[i] = merged[static_cast<size_t>(i)].score;
    }
    return top_k;
}

NATIVE_EXPORT void native_quantize_int8(
    const float* src,
    int n,
    int dim,
    int8_t* out_q,
    float* out_scales
) {
    if (!src || !out_q || !out_scales || n <= 0 || dim <= 0) {
        return;
    }

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(n >= 512)
#endif
    for (int row = 0; row < n; ++row) {
        const float* in_ptr = src + static_cast<size_t>(row) * dim;
        int8_t* out_ptr = out_q + static_cast<size_t>(row) * dim;
        float max_abs = 0.0f;
        for (int c = 0; c < dim; ++c) {
            const float av = std::fabs(in_ptr[c]);
            if (av > max_abs) max_abs = av;
        }
        const float scale = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 1.0f;
        const float inv_scale = 1.0f / scale;
        out_scales[row] = (max_abs > 1e-12f) ? scale : 0.0f;
        for (int c = 0; c < dim; ++c) {
            const float scaled = std::nearbyint(in_ptr[c] * inv_scale);
            const float clamped = std::max(-127.0f, std::min(127.0f, scaled));
            out_ptr[c] = static_cast<int8_t>(clamped);
        }
    }
}

NATIVE_EXPORT int native_cosine_topk_i8(
    const int8_t* matrix_q,
    const float* scales,
    const float* query,
    int n,
    int dim,
    int k,
    int* out_idx,
    float* out_scores
) {
    if (!matrix_q || !scales || !query || !out_idx || !out_scores || n <= 0 || dim <= 0 || k <= 0) {
        return 0;
    }
    const int top_k = std::min(n, k);

#if defined(_OPENMP)
    const int num_threads = (n >= 1024) ? std::max(1, omp_get_max_threads()) : 1;
#else
    const int num_threads = 1;
#endif

    std::vector<std::vector<ScoreIdx>> thread_heaps(static_cast<size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        thread_heaps[static_cast<size_t>(t)].reserve(static_cast<size_t>(top_k));
    }

#if defined(_OPENMP)
    #pragma omp parallel if(n >= 1024) num_threads(num_threads)
#endif
    {
#if defined(_OPENMP)
        const int tid = (num_threads > 1) ? omp_get_thread_num() : 0;
        #pragma omp for schedule(static) nowait
#else
        const int tid = 0;
#endif
        for (int row = 0; row < n; ++row) {
            const float sc =
                scales[row] * dot_i8_f32_row(matrix_q + static_cast<size_t>(row) * dim, query, dim);
            auto& heap = thread_heaps[static_cast<size_t>(tid)];
            if (static_cast<int>(heap.size()) < top_k) {
                heap.push_back({sc, row});
                std::push_heap(heap.begin(), heap.end(), MinHeapCmp{});
            } else if (sc > heap.front().score) {
                std::pop_heap(heap.begin(), heap.end(), MinHeapCmp{});
                heap.back() = {sc, row};
                std::push_heap(heap.begin(), heap.end(), MinHeapCmp{});
            }
        }
    }

    std::vector<ScoreIdx> merged;
    merged.reserve(static_cast<size_t>(top_k) * static_cast<size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        const auto& heap = thread_heaps[static_cast<size_t>(t)];
        merged.insert(merged.end(), heap.begin(), heap.end());
    }

    std::partial_sort(
        merged.begin(),
        merged.begin() + top_k,
        merged.end(),
        [](const ScoreIdx& a, const ScoreIdx& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.idx < b.idx;
        }
    );

    for (int i = 0; i < top_k; ++i) {
        out_idx[i] = merged[static_cast<size_t>(i)].idx;
        out_scores[i] = merged[static_cast<size_t>(i)].score;
    }
    return top_k;
}

NATIVE_EXPORT int native_dijkstra_blast_radius(
    int num_nodes,
    const int* row_ptr,
    const int* col_idx,
    const float* weights,
    int start_node,
    int max_depth,
    int max_results,
    int* out_nodes,
    int* out_depths,
    float* out_costs,
    int* out_parents
) {
    if (num_nodes <= 0 || !row_ptr || !col_idx || !weights ||
        start_node < 0 || start_node >= num_nodes || max_depth < 1 ||
        !out_nodes || !out_depths || !out_costs || !out_parents) {
        return 0;
    }

    constexpr float INF = std::numeric_limits<float>::infinity();
    std::vector<float> best_cost(static_cast<size_t>(num_nodes), INF);
    std::vector<int> best_depth(static_cast<size_t>(num_nodes), -1);
    for (int i = 0; i < num_nodes; ++i) {
        out_parents[i] = -1;
    }

    struct State {
        float cost;
        int depth;
        int node;
        bool operator>(const State& o) const {
            return cost > o.cost;
        }
    };

    std::priority_queue<State, std::vector<State>, std::greater<State>> pq;
    best_cost[static_cast<size_t>(start_node)] = 0.0f;
    best_depth[static_cast<size_t>(start_node)] = 0;
    pq.push({0.0f, 0, start_node});

    while (!pq.empty()) {
        const State cur = pq.top();
        pq.pop();
        if (cur.cost > best_cost[static_cast<size_t>(cur.node)]) {
            continue;
        }
        if (cur.depth >= max_depth) {
            continue;
        }
        const int begin = row_ptr[cur.node];
        const int end = row_ptr[cur.node + 1];
        for (int e = begin; e < end; ++e) {
            const int nxt = col_idx[e];
            if (nxt < 0 || nxt >= num_nodes || nxt == start_node) {
                continue;
            }
            const float nc = cur.cost + weights[e];
            if (nc < best_cost[static_cast<size_t>(nxt)]) {
                best_cost[static_cast<size_t>(nxt)] = nc;
                best_depth[static_cast<size_t>(nxt)] = cur.depth + 1;
                out_parents[nxt] = cur.node;
                pq.push({nc, cur.depth + 1, nxt});
            }
        }
    }

    struct Hit {
        float cost;
        int depth;
        int node;
    };
    std::vector<Hit> hits;
    for (int i = 0; i < num_nodes; ++i) {
        if (i != start_node && best_depth[static_cast<size_t>(i)] > 0) {
            hits.push_back({best_cost[static_cast<size_t>(i)], best_depth[static_cast<size_t>(i)], i});
        }
    }
    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
        if (a.cost != b.cost) return a.cost < b.cost;
        if (a.depth != b.depth) return a.depth < b.depth;
        return a.node < b.node;
    });

    const int count = (max_results > 0) ? std::min(static_cast<int>(hits.size()), max_results)
                                        : static_cast<int>(hits.size());
    for (int i = 0; i < count; ++i) {
        out_nodes[i] = hits[static_cast<size_t>(i)].node;
        out_depths[i] = hits[static_cast<size_t>(i)].depth;
        out_costs[i] = hits[static_cast<size_t>(i)].cost;
    }
    return count;
}

NATIVE_EXPORT int native_dijkstra_shortest_path(
    int num_nodes,
    const int* row_ptr,
    const int* col_idx,
    const float* weights,
    int src_node,
    int dst_node,
    int* out_path_nodes,
    int* out_path_edge_idx,
    int max_path_len,
    float* out_total_cost
) {
    if (num_nodes <= 0 || !row_ptr || !col_idx || !weights ||
        src_node < 0 || src_node >= num_nodes || dst_node < 0 || dst_node >= num_nodes ||
        !out_path_nodes || !out_path_edge_idx || max_path_len <= 0) {
        return 0;
    }
    if (src_node == dst_node) {
        out_path_nodes[0] = src_node;
        out_path_edge_idx[0] = -1;
        if (out_total_cost) *out_total_cost = 0.0f;
        return 1;
    }

    constexpr float INF = std::numeric_limits<float>::infinity();
    std::vector<float> best(static_cast<size_t>(num_nodes), INF);
    std::vector<int> parent(static_cast<size_t>(num_nodes), -1);
    std::vector<int> parent_edge(static_cast<size_t>(num_nodes), -1);

    struct State {
        float cost;
        int node;
        bool operator>(const State& o) const {
            return cost > o.cost;
        }
    };

    std::priority_queue<State, std::vector<State>, std::greater<State>> pq;
    best[static_cast<size_t>(src_node)] = 0.0f;
    pq.push({0.0f, src_node});

    bool found = false;
    while (!pq.empty()) {
        const State cur = pq.top();
        pq.pop();
        if (cur.node == dst_node) {
            found = true;
            break;
        }
        if (cur.cost > best[static_cast<size_t>(cur.node)]) {
            continue;
        }
        const int begin = row_ptr[cur.node];
        const int end = row_ptr[cur.node + 1];
        for (int e = begin; e < end; ++e) {
            const int nxt = col_idx[e];
            if (nxt < 0 || nxt >= num_nodes) {
                continue;
            }
            const float nc = cur.cost + weights[e];
            if (nc < best[static_cast<size_t>(nxt)]) {
                best[static_cast<size_t>(nxt)] = nc;
                parent[static_cast<size_t>(nxt)] = cur.node;
                parent_edge[static_cast<size_t>(nxt)] = e;
                pq.push({nc, nxt});
            }
        }
    }

    if (!found) {
        return 0;
    }

    std::vector<int> rev_nodes;
    std::vector<int> rev_edges;
    int cur = dst_node;
    while (cur != -1 && static_cast<int>(rev_nodes.size()) < max_path_len) {
        rev_nodes.push_back(cur);
        rev_edges.push_back(parent_edge[static_cast<size_t>(cur)]);
        if (cur == src_node) break;
        cur = parent[static_cast<size_t>(cur)];
    }

    const int plen = static_cast<int>(rev_nodes.size());
    for (int i = 0; i < plen; ++i) {
        const size_t src_idx = static_cast<size_t>(plen - 1 - i);
        out_path_nodes[i] = rev_nodes[src_idx];
        out_path_edge_idx[i] = rev_edges[src_idx];
    }
    if (out_total_cost) *out_total_cost = best[static_cast<size_t>(dst_node)];
    return plen;
}

}  // extern "C"
