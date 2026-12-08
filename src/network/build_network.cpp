#include "network/build_network.hpp"
#include "network/build_network_core.hpp"
#include "_hnsw_imp.hpp"
#include "core/parallel.hpp"
#include "utils_internal/utils_parallel.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <iterator>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------
// Validation sets (file-scope)
// ---------------------------------------------------------------------------
static const std::set<std::string> distance_metrics = {"jsd", "l2", "ip"};
static const std::set<std::string> nn_approaches    = {"k*nn", "knn"};

namespace {

using VertexIndex = actionet::CSRVertexIndex;
using CSROffset = actionet::CSROffset;

// Optional phase timing, gated on ACTIONET_NETWORK_TIMING=1.  Zero overhead
// (a single getenv-cached bool check) when disabled.  Used to attribute
// build_network wall time to the query, merge, sort, and assembly phases.
inline bool network_timing_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("ACTIONET_NETWORK_TIMING");
        return v && v[0] == '1';
    }();
    return on;
}

struct PhaseTimer {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit PhaseTimer(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~PhaseTimer() {
        if (!network_timing_enabled()) return;
        const auto dt = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[network-timing] %-24s %8.3f s\n", name, dt);
        std::fflush(stderr);
    }
};

// Directed edge before symmetrization (reused in intermediate sort).
struct DirectedEdge {
    VertexIndex src;
    VertexIndex dst;
    float value;
};

inline VertexIndex checked_neighbor_label(std::size_t value,
                                          std::size_t n_points,
                                          const char* name) {
    if (value >= n_points) {
        throw std::runtime_error(std::string(name) + " is outside the valid vertex range");
    }
    if (value > static_cast<std::size_t>(std::numeric_limits<VertexIndex>::max())) {
        throw std::runtime_error(std::string(name) + " exceeds the supported HNSW vertex range");
    }
    return static_cast<VertexIndex>(value);
}

inline arma::uword checked_arma_uword(std::uint64_t value, const char* name) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<arma::uword>::max())) {
        throw std::runtime_error(
            std::string("Graph exceeds arma::sp_mat output range for ") + name
        );
    }
    return static_cast<arma::uword>(value);
}

inline int checked_hnsw_dim(std::size_t dim) {
    if (dim > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("Feature dimensionality exceeds supported HNSW range");
    }
    return static_cast<int>(dim);
}

inline std::size_t compute_hnsw_storage_dim(std::size_t dim, std::size_t M) {
    constexpr std::size_t label_align = alignof(hnswlib::labeltype);
    constexpr std::size_t float_align = alignof(float);
    if (label_align <= float_align) {
        return dim;
    }

    const std::size_t hnsw_m = std::min<std::size_t>(M, 10000);
    const std::size_t size_links_level0 =
        (hnsw_m * 2U) * sizeof(hnswlib::tableint) + sizeof(hnswlib::linklistsizeint);
    const std::size_t record_size = size_links_level0 + dim * sizeof(float);
    const std::size_t misalignment = record_size % label_align;
    if (misalignment == 0) {
        return dim;
    }

    // The bundled hnswlib stores labeltype immediately after the raw float data
    // in a byte buffer.  When that offset is not aligned for labeltype, 64-bit
    // builds trip UB in addPoint().  Padding the metric space with trailing
    // zero-valued dimensions preserves l2/ip/jsd distances while restoring the
    // required alignment.
    const std::size_t pad_bytes = label_align - misalignment;
    if ((pad_bytes % sizeof(float)) != 0) {
        throw std::runtime_error("HNSW label alignment cannot be satisfied with float padding");
    }
    return dim + (pad_bytes / sizeof(float));
}

inline int checked_hnsw_threads(std::size_t n_points, int thread_no) {
    const auto capped = static_cast<unsigned int>(
        std::min<std::size_t>(n_points, static_cast<std::size_t>(std::numeric_limits<unsigned int>::max()))
    );
    return static_cast<int>(actionet::get_num_threads(capped, static_cast<unsigned int>(thread_no)));
}

inline std::size_t checked_product(std::size_t lhs, std::size_t rhs, const char* name) {
    if (lhs == 0 || rhs == 0) {
        return 0;
    }
    if (lhs > (std::numeric_limits<std::size_t>::max() / rhs)) {
        throw std::runtime_error(std::string(name) + " exceeds addressable memory on this platform");
    }
    return lhs * rhs;
}

inline actionet::CSRGraph make_empty_graph(std::size_t n) {
    actionet::CSRGraph g;
    g.n = static_cast<CSROffset>(n);
    g.indptr.assign(n + 1, CSROffset{0});
    return g;
}

// ---------------------------------------------------------------------------
// parallel_sort: OpenMP merge sort with a std::sort base case.
//
// The single global std::sort over all directed edges was the dominant serial
// cost of graph finalization (O(nk log nk) on one thread), a hard Amdahl
// ceiling for fixed-knn at multi-million cells.  This splits the range into one
// contiguous block per thread, sorts each block in parallel, then merges the
// sorted blocks pairwise.  It relies only on OpenMP (a hard build requirement),
// not on a parallel STL backend, so it is portable across the supported
// toolchains.
//
// Comp must be a strict weak ordering.  Falls back to std::sort for small
// inputs or single-thread execution.
// ---------------------------------------------------------------------------
template <typename It, typename Comp>
void parallel_sort(It first, It last, Comp comp, int max_threads) {
    const std::size_t count = static_cast<std::size_t>(std::distance(first, last));
    // Small inputs and single-threaded runs: plain std::sort wins outright.
    constexpr std::size_t kSerialCutoff = 1u << 16;  // 65,536 elements
    int threads = max_threads > 1 ? max_threads : 1;
    if (count < kSerialCutoff || threads <= 1) {
        std::sort(first, last, comp);
        return;
    }

    // Cap the block count at a power of two <= threads so the pairwise merge
    // tree is balanced and every level halves the number of runs.
    std::size_t blocks = 1;
    while ((blocks * 2) <= static_cast<std::size_t>(threads) && (blocks * 2) <= count) {
        blocks *= 2;
    }

    std::vector<std::size_t> bounds(blocks + 1);
    for (std::size_t b = 0; b <= blocks; ++b) {
        bounds[b] = (count * b) / blocks;
    }

    // Sort each block independently.
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (long long b = 0; b < static_cast<long long>(blocks); ++b) {
        const std::size_t lo = bounds[static_cast<std::size_t>(b)];
        const std::size_t hi = bounds[static_cast<std::size_t>(b) + 1];
        std::sort(first + lo, first + hi, comp);
    }

    // Merge sorted blocks pairwise, halving the run count each level.  Merges at
    // a given level are independent and run in parallel.
    for (std::size_t width = 1; width < blocks; width *= 2) {
        const std::size_t pair_count = blocks / (width * 2);
        #pragma omp parallel for num_threads(threads) schedule(dynamic)
        for (long long p = 0; p < static_cast<long long>(pair_count); ++p) {
            const std::size_t left  = static_cast<std::size_t>(p) * (width * 2);
            const std::size_t mid   = left + width;
            const std::size_t right = left + (width * 2);
            std::inplace_merge(first + bounds[left],
                               first + bounds[mid],
                               first + bounds[right],
                               comp);
        }
    }
}

inline std::size_t compute_kstar_knn(std::size_t n) {
    if (n < 2) {
        return 0;
    }
    const auto heuristic = static_cast<std::size_t>(5.0 * std::round(std::sqrt(static_cast<double>(n))));
    return std::min(n - 1, heuristic);
}

// ---------------------------------------------------------------------------
// HNSW parameter resolution.  See BuildNetworkParams for the documented rules;
// 0 means "auto" for M, ef_construction, and ef.
// ---------------------------------------------------------------------------
constexpr std::size_t kDefaultHnswM  = 16;
constexpr std::size_t kMinHnswEf     = 200;
constexpr std::size_t kKnnEfcPerK    = 4;
constexpr std::size_t kKnnEfPerK     = 5;

struct ResolvedHnswParams {
    std::size_t M;
    std::size_t ef_construction;
    std::size_t ef;
};

// Returns 0 for "auto"; throws on negative, non-finite, or non-integral input.
inline std::size_t checked_hnsw_param(double value, const char* name) {
    if (!std::isfinite(value) || value < 0.0) {
        throw std::runtime_error(std::string(name) + " must be a non-negative integer (0 = auto)");
    }
    if (std::floor(value) != value) {
        throw std::runtime_error(std::string(name) + " must be an integer");
    }
    if (value > static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::runtime_error(std::string(name) + " exceeds the supported HNSW range");
    }
    return static_cast<std::size_t>(value);
}

inline ResolvedHnswParams resolve_hnsw_params(const actionet::BuildNetworkParams& p, std::size_t n) {
    ResolvedHnswParams r{};
    r.M = checked_hnsw_param(p.M, "M");
    r.ef_construction = checked_hnsw_param(p.ef_construction, "ef_construction");
    r.ef = checked_hnsw_param(p.ef, "ef");

    if (r.M == 0) {
        r.M = kDefaultHnswM;
    } else if (r.M < 2) {
        throw std::runtime_error("M must be at least 2");
    }

    if (p.algorithm == "k*nn") {
        const std::size_t kNN = compute_kstar_knn(n);
        r.ef_construction = std::max(r.ef_construction == 0 ? kMinHnswEf : r.ef_construction, kNN);
        r.ef              = std::max(r.ef == 0 ? kMinHnswEf : r.ef, kNN);
    } else {
        const auto k = static_cast<std::size_t>(std::max(p.k, 0));
        if (r.ef_construction == 0) r.ef_construction = std::max(kMinHnswEf, kKnnEfcPerK * k);
        if (r.ef == 0)              r.ef              = std::max(kMinHnswEf, kKnnEfPerK * k);
    }
    return r;
}

// ---------------------------------------------------------------------------
// ContiguousFloat32Reader: satisfies the PointReader concept for a row-major
// float32 buffer.  For l2/ip, load_row() returns a direct pointer into X with
// no copy.  For jsd, it clamps and normalizes the row into a per-thread scratch
// buffer.  scratch must not be shared between threads.
// ---------------------------------------------------------------------------
class ContiguousFloat32Reader {
    const float* X_;
    std::size_t  n_;
    std::size_t  logical_dim_;
    std::size_t  hnsw_dim_;
    bool         jsd_;
public:
    ContiguousFloat32Reader(const float* X,
                            std::size_t n,
                            std::size_t logical_dim,
                            std::size_t hnsw_dim,
                            bool jsd)
        : X_(X), n_(n), logical_dim_(logical_dim), hnsw_dim_(hnsw_dim), jsd_(jsd) {}

    std::size_t n_points() const { return n_; }
    std::size_t dim()      const { return hnsw_dim_; }

    const float* load_row(std::size_t i, std::vector<float>& scratch) const {
        const float* row = X_ + i * logical_dim_;
        if (!jsd_ && logical_dim_ == hnsw_dim_) {
            return row;
        }

        scratch.resize(hnsw_dim_);
        if (!jsd_) {
            for (std::size_t d = 0; d < logical_dim_; ++d) {
                scratch[d] = row[d];
            }
            for (std::size_t d = logical_dim_; d < hnsw_dim_; ++d) {
                scratch[d] = 0.0f;
            }
            return scratch.data();
        }

        float sum = 0.0f;
        for (std::size_t d = 0; d < logical_dim_; ++d) {
            scratch[d] = std::max(0.0f, std::min(1.0f, row[d]));
            sum += scratch[d];
        }
        if (sum > 0.0f) {
            const float inv = 1.0f / sum;
            for (std::size_t d = 0; d < logical_dim_; ++d) {
                scratch[d] *= inv;
            }
        }
        for (std::size_t d = logical_dim_; d < hnsw_dim_; ++d) {
            scratch[d] = 0.0f;
        }
        return scratch.data();
    }
};

// ---------------------------------------------------------------------------
// AdaptiveScratch: per-thread working memory for the k*nn query loop.
// One instance per thread; must not be shared.
// ---------------------------------------------------------------------------
struct AdaptiveScratch {
    // JSD row normalization scratch (or future backed-reader row buffer).
    // Written by ContiguousFloat32Reader::load_row(); must not be shared.
    std::vector<float> row_buf;
    // Neighbor heap drain buffer: ascending order after drain+reverse.
    std::vector<std::pair<float, hnswlib::labeltype>> knn_result;
    // Per-thread directed edge accumulator — merged after the parallel region.
    std::vector<DirectedEdge> local_edges;
};

// ---------------------------------------------------------------------------
// symmetrize_to_csr: two-pass direct CSR builder.
//
// Given directed edges:
//   Pass 1 – distance→similarity conversion in place, sort by unordered pair
//             key, aggregate duplicate directed edges in place, compute
//             per-pair symmetric weights and row degree counts.
//   Pass 2 – prefix-sum degrees into indptr, walk the aggregated edges again,
//             and write both symmetric directions directly into indices/data
//             via a write_pos cursor.
//
// Row indices within each CSR row are naturally sorted without a post-fill
// sort.  Proof: for a fixed lo, entries written to row lo arrive with hi
// non-decreasing (pairs sorted by (lo,hi)).  For a fixed hi, entries written
// to row hi arrive with lo non-decreasing — also non-decreasing column order.
// ---------------------------------------------------------------------------
static actionet::CSRGraph
symmetrize_to_csr(std::vector<DirectedEdge> edges,
                  std::size_t               n,
                  const std::string&        distance_metric,
                  bool                      mutual_edges_only,
                  int                       threads_use)
{
    const float epsilon = 1e-7f;
    const std::size_t nnz_dir = edges.size();

    if (nnz_dir == 0) {
        return make_empty_graph(n);
    }

    for (const DirectedEdge& e : edges) {
        if (static_cast<std::size_t>(e.src) >= n ||
            static_cast<std::size_t>(e.dst) >= n) {
            throw std::runtime_error("Directed edge vertex index is outside the graph range");
        }
    }

    // -----------------------------------------------------------------------
    // Pass 1a: distance → directed similarity in place.
    // -----------------------------------------------------------------------
    if (distance_metric == "jsd") {
        for (DirectedEdge& e : edges) {
            e.value = std::max(epsilon, 1.0f - e.value);
        }
    } else {
        std::vector<float> max_d(n, 0.0f);
        for (const DirectedEdge& e : edges) {
            const auto dst = static_cast<std::size_t>(e.dst);
            if (e.value > max_d[dst]) max_d[dst] = e.value;
        }
        for (DirectedEdge& e : edges) {
            const auto dst = static_cast<std::size_t>(e.dst);
            e.value = std::max(epsilon, max_d[dst] - e.value);
        }
    }

    // -----------------------------------------------------------------------
    // Pass 1b: sort directed edges by unordered pair key (lo, hi, src).
    //
    // Sorting by (min,max) ensures forward (lo→hi) and reverse (hi→lo) are
    // adjacent so the accumulation loop sees both directions together.  We pack
    // (lo, hi) into a single 64-bit key so each comparison is one integer
    // compare instead of four min/max operations, then tie-break on src so that
    // the src==lo direction sorts before src==hi (matching the original
    // ordering).  The old comparator's final a.dst < b.dst tie-break only
    // ordered exact-duplicate directed edges, whose sum is commutative, so
    // dropping it does not change the aggregated result.  The sort itself runs
    // in parallel via an OpenMP merge sort (see parallel_sort).
    // -----------------------------------------------------------------------
    const auto packed_key = [](const DirectedEdge& e) -> std::uint64_t {
        const VertexIndex lo = std::min(e.src, e.dst);
        const VertexIndex hi = std::max(e.src, e.dst);
        return (static_cast<std::uint64_t>(lo) << 32) | static_cast<std::uint64_t>(hi);
    };
    {
        PhaseTimer _t("symmetrize:sort");
        parallel_sort(edges.begin(), edges.end(),
                      [&](const DirectedEdge& a, const DirectedEdge& b) {
                          const std::uint64_t ka = packed_key(a);
                          const std::uint64_t kb = packed_key(b);
                          if (ka != kb) return ka < kb;
                          return a.src < b.src;
                      },
                      threads_use);
    }

    // -----------------------------------------------------------------------
    // Pass 1c: aggregate consecutive duplicate directed edges in place.
    // -----------------------------------------------------------------------
    std::size_t dedup_size = 0;
    for (const DirectedEdge& e : edges) {
        if (dedup_size > 0 &&
            edges[dedup_size - 1].src == e.src &&
            edges[dedup_size - 1].dst == e.dst) {
            edges[dedup_size - 1].value += e.value;
        } else {
            edges[dedup_size] = e;
            ++dedup_size;
        }
    }
    edges.resize(dedup_size);

    // -----------------------------------------------------------------------
    // Helper: walk unordered pairs in the aggregated directed edge list.
    // -----------------------------------------------------------------------
    std::vector<std::size_t> degree(n, 0);
    const auto for_each_sym_pair = [&](auto&& fn) {
        for (std::size_t i = 0; i < edges.size();) {
            const VertexIndex u0 = edges[i].src;
            const VertexIndex v0 = edges[i].dst;
            if (u0 == v0) { ++i; continue; }

            const VertexIndex lo = std::min(u0, v0);
            const VertexIndex hi = std::max(u0, v0);

            double w_lo_hi = 0.0;
            double w_hi_lo = 0.0;

            while (i < edges.size()) {
                const DirectedEdge& e = edges[i];
                if (std::min(e.src, e.dst) != lo || std::max(e.src, e.dst) != hi) break;
                if (e.src == lo) w_lo_hi += e.value;
                else             w_hi_lo += e.value;
                ++i;
            }

            float w_sym = 0.0f;
            if (mutual_edges_only) {
                if (w_lo_hi <= 0.0 || w_hi_lo <= 0.0) continue;
                w_sym = std::sqrt(static_cast<float>(w_lo_hi * w_hi_lo));
            } else {
                const double combined = w_lo_hi + w_hi_lo;
                if (combined <= 0.0) continue;
                // Arithmetic mean matches the legacy (G + G.t()) / 2 semantics.
                w_sym = static_cast<float>(0.5 * combined);
            }

            fn(lo, hi, w_sym);
        }
    };

    for_each_sym_pair([&](VertexIndex lo, VertexIndex hi, float) {
        degree[static_cast<std::size_t>(lo)] += 1;
        degree[static_cast<std::size_t>(hi)] += 1;
    });

    // -----------------------------------------------------------------------
    // Pass 2a: prefix-sum degrees into indptr.
    // -----------------------------------------------------------------------
    actionet::CSRGraph g;
    g.n = static_cast<CSROffset>(n);
    g.indptr.resize(n + 1, CSROffset{0});
    for (std::size_t v = 0; v < n; ++v) {
        g.indptr[v + 1] = g.indptr[v] + static_cast<CSROffset>(degree[v]);
    }

    const auto total_nnz = static_cast<std::size_t>(g.indptr[n]);
    g.indices.resize(total_nnz);
    g.data.resize(total_nnz);

    // -----------------------------------------------------------------------
    // Pass 2b: write both symmetric directions via a write_pos cursor.
    // write_pos[v] starts at indptr[v] and advances as entries are written.
    // Row indices arrive in sorted column order (see proof in comment above).
    // -----------------------------------------------------------------------
    std::vector<std::size_t> write_pos(n);
    for (std::size_t v = 0; v < n; ++v) {
        write_pos[v] = static_cast<std::size_t>(g.indptr[v]);
    }

    for_each_sym_pair([&](VertexIndex lo_v, VertexIndex hi_v, float w_sym) {
        const std::size_t lo = static_cast<std::size_t>(lo_v);
        const std::size_t hi = static_cast<std::size_t>(hi_v);
        g.indices[write_pos[lo]] = hi_v;
        g.data[write_pos[lo]]    = w_sym;
        ++write_pos[lo];
        g.indices[write_pos[hi]] = lo_v;
        g.data[write_pos[hi]]    = w_sym;
        ++write_pos[hi];
    });

    return g;
}

// ---------------------------------------------------------------------------
// Core builder: k*-Nearest Neighbors (adaptive k, NIPS 2016)
//
// Refactored to use ContiguousFloat32Reader and per-thread AdaptiveScratch:
//   - No global X_norm_buf: JSD normalization happens per row in load_row().
//   - No global idx_flat / dist_flat / lambda_flat: eliminated entirely.
//   - Adaptive cutoff computed incrementally (no lambda array).
//   - Per-thread local edge accumulators; merged after the parallel region.
//   - ef and ef_construction floored at kNN (see BuildNetworkParams docs).
//   - Self filtering is label-based, which fixes duplicate-row / self-slot
//     correctness issues and can intentionally change graphs versus older code.
// ---------------------------------------------------------------------------
static actionet::CSRGraph
buildNetworkCore_KstarNN(const float*                        X,
                         std::size_t                         n,
                         std::size_t                         dim,
                         const actionet::BuildNetworkParams& p,
                         const ResolvedHnswParams&           h)
{
    stdout_printf("Building adaptive network (density = %.2f, M = %zu, ef_construction = %zu, ef = %zu)\n",
                  p.density, h.M, h.ef_construction, h.ef);
    FLUSH;

    if (p.density <= 0.0) {
        throw std::runtime_error("density must be positive for k*nn");
    }
    if (n > static_cast<std::size_t>(std::numeric_limits<VertexIndex>::max())) {
        throw std::runtime_error("Point count exceeds the supported HNSW vertex range");
    }
    // kNN = 0 for n < 2: return an empty graph immediately.
    if (n < 2) {
        return make_empty_graph(n);
    }

    const double LC     = 1.0 / p.density;
    const auto   kNN    = compute_kstar_knn(n);

    const bool   jsd    = (p.distance_metric == "jsd");
    const int    threads_use = checked_hnsw_threads(n, p.thread_no);
    const auto   policy = actionet::policy_from_thread_no(p.thread_no);
    const auto   n_ll   = static_cast<long long>(n);
    const auto   hnsw_dim = compute_hnsw_storage_dim(dim, h.M);

    ContiguousFloat32Reader reader(X, n, dim, hnsw_dim, jsd);

    // -----------------------------------------------------------------------
    // Build HNSW index: rows fed through reader so JSD normalization happens
    // on demand without a full-matrix copy.
    // -----------------------------------------------------------------------
    stdout_printf("\tBuilding index ... ");
    FLUSH;

    auto idx_kstar = actionet::makeHnswIndex(p.distance_metric, n, checked_hnsw_dim(reader.dim()),
                                             h.M, h.ef_construction);
    idx_kstar.hnsw->setEf(h.ef);

    // Each thread uses its own row_buf scratch for load_row().
    actionet::ParallelGuard build_guard(policy);
    #pragma omp parallel num_threads(threads_use)
    {
        actionet::ParallelGuard::Worker w(build_guard);
        std::vector<float> row_buf;
        #pragma omp for nowait schedule(static)
        for (long long j = 0; j < n_ll; ++j) {
            w.run([&] {
                const auto idx = static_cast<std::size_t>(j);
                const float* row = reader.load_row(idx, row_buf);
                idx_kstar.hnsw->addPoint(row, idx);
            });
        }
        w.finish();
    }
    build_guard.rethrow();

    stdout_printf("done\n");
    FLUSH;
    stdout_printf("\tConstructing adaptive-nearest neighbor graph ... ");
    FLUSH;

    // -----------------------------------------------------------------------
    // Query: per-thread AdaptiveScratch, no global neighbor buffers.
    // searchKnn returns a max-heap (farthest first); drain into a local
    // vector and iterate in reverse for ascending-distance order.
    //
    // Self-exclusion: skip by label — do not assume self is at a fixed slot.
    // This fixes duplicated-row and self-slot correctness issues.
    //
    // Adaptive cutoff: computed incrementally without a lambda array.
    // Emit neighbors 1..neighbor_no-1 (exclusive upper bound) after label-
    // based self filtering.  neighbor_no is set to position k at the first
    // failure (lambda < beta), so k itself is not emitted.
    // -----------------------------------------------------------------------
    std::vector<AdaptiveScratch> per_thread(static_cast<std::size_t>(threads_use));
    std::atomic<int> tid_counter{0};

    actionet::ParallelGuard query_guard(policy);
    #pragma omp parallel num_threads(threads_use)
    {
        actionet::ParallelGuard::Worker w(query_guard);
        const int tid = tid_counter.fetch_add(1, std::memory_order_relaxed);
        AdaptiveScratch& sc = per_thread[static_cast<std::size_t>(tid)];

        #pragma omp for nowait schedule(static)
        for (long long v = 0; v < n_ll; ++v) {
            w.run([&] {
                const auto src = static_cast<std::size_t>(v);
                const float* row = reader.load_row(src, sc.row_buf);

                // Drain the max-heap into sc.knn_result (farthest-first order),
                // then iterate in reverse for ascending-distance order.
                auto heap = idx_kstar.hnsw->searchKnn(row, kNN + 1);
                sc.knn_result.clear();
                sc.knn_result.reserve(heap.size());
                while (!heap.empty()) {
                    sc.knn_result.push_back(heap.top());
                    heap.pop();
                }
                // sc.knn_result is now farthest-first; iterate reversed = closest-first.

                // For JSD, clamp returned distances to [0,1] before the cutoff.
                if (jsd) {
                    for (auto& pr : sc.knn_result) {
                        pr.first = std::max(0.0f, std::min(1.0f, pr.first));
                    }
                }

                // Walk in ascending-distance order; skip self by label.
                std::size_t neighbor_no = kNN;  // default: keep all non-self neighbors
                double      beta_sum    = 0.0;
                double      beta_sq_sum = 0.0;
                std::size_t k           = 0;    // count of non-self neighbors seen

                for (auto it = sc.knn_result.rbegin(); it != sc.knn_result.rend(); ++it) {
                    if (static_cast<std::size_t>(it->second) == src) continue;
                    ++k;
                    const double beta = LC * static_cast<double>(it->first);
                    beta_sum    += beta;
                    beta_sq_sum += beta * beta;
                    const double inner  = static_cast<double>(k)
                        + beta_sum * beta_sum
                        - static_cast<double>(k) * beta_sq_sum;
                    const double lambda = (1.0 / static_cast<double>(k))
                        * (beta_sum + std::sqrt(std::max(0.0, inner)));
                    if (lambda < beta) {
                        // First failing neighbor: set cutoff to k (exclusive).
                        // Do not emit this neighbor.
                        neighbor_no = k;
                        break;
                    }
                    if (k >= kNN) break;
                }

                // Emit accepted neighbors (positions 1..neighbor_no-1 in
                // 1-indexed non-self order) into local edge accumulators.
                std::size_t emitted = 0;
                for (auto it = sc.knn_result.rbegin();
                     it != sc.knn_result.rend() && emitted < neighbor_no - 1;
                     ++it) {
                    if (static_cast<std::size_t>(it->second) == src) continue;
                    sc.local_edges.push_back({
                        checked_neighbor_label(static_cast<std::size_t>(it->second),
                                               n,
                                               "k*nn neighbor label"),
                        static_cast<VertexIndex>(src),
                        it->first
                    });
                    ++emitted;
                }
            });
        }
        w.finish();
    }
    query_guard.rethrow();
    // idx_kstar goes out of scope here — HierarchicalNSW and SpaceInterface deleted.

    stdout_printf("done\n");
    FLUSH;
    stdout_printf("\tFinalizing network ... ");
    FLUSH;

    // -----------------------------------------------------------------------
    // Merge per-thread edge accumulators into flat arrays in one pass.
    // -----------------------------------------------------------------------
    std::size_t total_edges = 0;
    for (const auto& sc : per_thread) {
        if (sc.local_edges.size() > (std::numeric_limits<std::size_t>::max() - total_edges)) {
            throw std::runtime_error("k*nn edge count exceeds addressable memory on this platform");
        }
        total_edges += sc.local_edges.size();
    }

    std::vector<DirectedEdge> all_edges;
    all_edges.reserve(total_edges);

    for (auto& sc : per_thread) {
        all_edges.insert(all_edges.end(),
                         std::make_move_iterator(sc.local_edges.begin()),
                         std::make_move_iterator(sc.local_edges.end()));
        // Release per-thread memory immediately.
        sc.local_edges.clear();
        sc.local_edges.shrink_to_fit();
    }

    auto g = [&] {
        PhaseTimer _t("kstar:finalize");
        return symmetrize_to_csr(
            std::move(all_edges),
            n,
            p.distance_metric,
            p.mutual_edges_only,
            threads_use
        );
    }();
    stdout_printf("done\n");
    FLUSH;
    return g;
}

// ---------------------------------------------------------------------------
// Core builder: fixed-k KNN
//
// Also uses ContiguousFloat32Reader for JSD normalization on demand,
// eliminating the X_norm_buf whole-matrix copy.
// ---------------------------------------------------------------------------
static actionet::CSRGraph
buildNetworkCore_KNN(const float*                        X,
                     std::size_t                         n,
                     std::size_t                         dim,
                     const actionet::BuildNetworkParams& p,
                     const ResolvedHnswParams&           h)
{
    stdout_printf("Building fixed-degree network (k = %d, M = %zu, ef_construction = %zu, ef = %zu)\n",
                  p.k, h.M, h.ef_construction, h.ef);
    FLUSH;

    if (p.k < 0) {
        throw std::runtime_error("k must be non-negative");
    }
    if (n > static_cast<std::size_t>(std::numeric_limits<VertexIndex>::max())) {
        throw std::runtime_error("Point count exceeds the supported HNSW vertex range");
    }
    if (n < 2 || p.k == 0) {
        return make_empty_graph(n);
    }

    const bool jsd         = (p.distance_metric == "jsd");
    const int  threads_use = checked_hnsw_threads(n, p.thread_no);
    const auto policy      = actionet::policy_from_thread_no(p.thread_no);
    const auto n_ll        = static_cast<long long>(n);
    const auto hnsw_dim    = compute_hnsw_storage_dim(dim, h.M);

    ContiguousFloat32Reader reader(X, n, dim, hnsw_dim, jsd);

    stdout_printf("\tBuilding index ... ");
    FLUSH;

    auto idx_knn = actionet::makeHnswIndex(p.distance_metric, n, checked_hnsw_dim(reader.dim()),
                                  h.M, h.ef_construction);
    idx_knn.hnsw->setEf(h.ef);

    {
    PhaseTimer _t("knn:index_build");
    actionet::ParallelGuard build_guard(policy);
    #pragma omp parallel num_threads(threads_use)
    {
        actionet::ParallelGuard::Worker w(build_guard);
        std::vector<float> row_buf;
        #pragma omp for nowait schedule(static)
        for (long long j = 0; j < n_ll; ++j) {
            w.run([&] {
                const auto idx = static_cast<std::size_t>(j);
                idx_knn.hnsw->addPoint(reader.load_row(idx, row_buf), idx);
            });
        }
        w.finish();
    }
    build_guard.rethrow();
    }

    stdout_printf("done\n");
    FLUSH;
    stdout_printf("\tConstructing kNN edges ... ");
    FLUSH;

    // Per-thread edge accumulators, merged after the parallel region (matches
    // the k*nn builder).  This replaces the previous `#pragma omp critical`
    // concatenation, which serialized every thread's merge and copied edges
    // under the lock — a growing cost as k and n scale.
    std::vector<AdaptiveScratch> per_thread(static_cast<std::size_t>(threads_use));
    std::atomic<int> tid_counter{0};

    {
    PhaseTimer _t("knn:query");
    actionet::ParallelGuard query_guard(policy);
    #pragma omp parallel num_threads(threads_use)
    {
        actionet::ParallelGuard::Worker w(query_guard);
        const int tid = tid_counter.fetch_add(1, std::memory_order_relaxed);
        AdaptiveScratch& sc = per_thread[static_cast<std::size_t>(tid)];

        #pragma omp for nowait schedule(static)
        for (long long i = 0; i < n_ll; ++i) {
            w.run([&] {
                const auto src     = static_cast<std::size_t>(i);
                const auto query_k = std::min(n, static_cast<std::size_t>(p.k) + 1);
                const float* row   = reader.load_row(src, sc.row_buf);

                auto heap = idx_knn.hnsw->searchKnn(row, query_k);
                sc.knn_result.clear();
                sc.knn_result.reserve(heap.size());
                while (!heap.empty()) {
                    sc.knn_result.push_back(heap.top());
                    heap.pop();
                }
                // sc.knn_result is farthest-first; iterate reversed for closest-first.
                // Self-exclusion by label (not position).
                int added = 0;
                for (auto it = sc.knn_result.rbegin(); it != sc.knn_result.rend() && added < p.k; ++it) {
                    if (static_cast<std::size_t>(it->second) == src) continue;
                    sc.local_edges.push_back({
                        static_cast<VertexIndex>(src),
                        checked_neighbor_label(static_cast<std::size_t>(it->second),
                                               n,
                                               "knn neighbor label"),
                        it->first
                    });
                    ++added;
                }
            });
        }
        w.finish();
    }
    query_guard.rethrow();
    }  // end knn:query PhaseTimer
    // idx_knn goes out of scope below — HierarchicalNSW and SpaceInterface
    // deleted after the accumulators are merged.

    std::size_t total_edges = 0;
    std::vector<DirectedEdge> all_edges;
    {
    PhaseTimer _t("knn:merge");
    for (const auto& sc : per_thread) {
        if (sc.local_edges.size() > (std::numeric_limits<std::size_t>::max() - total_edges)) {
            throw std::runtime_error("knn edge count exceeds addressable memory on this platform");
        }
        total_edges += sc.local_edges.size();
    }

    all_edges.reserve(total_edges);
    for (auto& sc : per_thread) {
        all_edges.insert(all_edges.end(),
                         std::make_move_iterator(sc.local_edges.begin()),
                         std::make_move_iterator(sc.local_edges.end()));
        sc.local_edges.clear();
        sc.local_edges.shrink_to_fit();
    }
    }  // end knn:merge PhaseTimer

    stdout_printf("done\n");
    FLUSH;
    stdout_printf("\tFinalizing network ... ");
    FLUSH;

    auto g = [&] {
        PhaseTimer _t("knn:finalize");
        return symmetrize_to_csr(
            std::move(all_edges),
            n,
            p.distance_metric,
            p.mutual_edges_only,
            threads_use
        );
    }();
    stdout_printf("done\n");
    FLUSH;
    return g;
}

} // namespace

// ---------------------------------------------------------------------------
// namespace actionet: public API
// ---------------------------------------------------------------------------

namespace actionet {

CSRGraph buildNetworkCore(const float*              X,
                          std::size_t               n_points,
                          std::size_t               dim,
                          const BuildNetworkParams& params)
{
    if (distance_metrics.find(params.distance_metric) == distance_metrics.end()) {
        throw std::runtime_error("Invalid distance metric specified for hnswlib; must be one of jsd, l2, ip");
    }
    if (nn_approaches.find(params.algorithm) == nn_approaches.end()) {
        throw std::runtime_error("Invalid nearest neighbors approach specified;  must be one of k*nn or knn");
    }
    if (params.k < 0) {
        throw std::runtime_error("k must be non-negative");
    }
    if (dim == 0 && n_points > 0) {
        throw std::runtime_error("buildNetworkCore requires a positive feature dimension");
    }
    if (X == nullptr && n_points > 0) {
        throw std::runtime_error("buildNetworkCore received a null data pointer");
    }

    const ResolvedHnswParams hnsw = resolve_hnsw_params(params, n_points);

    if (params.algorithm == "k*nn") {
        return buildNetworkCore_KstarNN(X, n_points, dim, params, hnsw);
    }
    return buildNetworkCore_KNN(X, n_points, dim, params, hnsw);
}

arma::sp_mat armaSpMatFromCSR(const CSRGraph& g)
{
    if (g.indptr.size() != static_cast<std::size_t>(g.n) + 1) {
        throw std::runtime_error("CSR indptr length does not match row count");
    }
    if (g.indices.size() != g.data.size()) {
        throw std::runtime_error("CSR indices/data lengths do not match");
    }

    const arma::uword n = checked_arma_uword(g.n, "row count");
    const arma::uword nnz = checked_arma_uword(g.nnz(), "nnz");

    arma::umat locations(2, nnz);
    arma::vec values(nnz);

    arma::uword idx = 0;
    for (std::size_t row = 0; row < static_cast<std::size_t>(g.n); ++row) {
        if (g.indptr[row + 1] < g.indptr[row]) {
            throw std::runtime_error("CSR indptr must be non-decreasing");
        }
        for (auto j = g.indptr[row]; j < g.indptr[row + 1]; ++j) {
            const auto edge_idx = static_cast<std::size_t>(j);
            if (edge_idx >= g.indices.size()) {
                throw std::runtime_error("CSR indptr points past the edge buffer");
            }
            locations(0, idx) = checked_arma_uword(row, "row index");
            locations(1, idx) = checked_arma_uword(g.indices[edge_idx], "column index");
            values(idx) = static_cast<double>(g.data[edge_idx]);
            ++idx;
        }
    }

    return arma::sp_mat(locations, values, n, n);
}

arma::sp_mat
buildNetwork(const arma::mat& H, std::string algorithm, std::string distance_metric,
             double density, int thread_no, double M, double ef_construction,
             double ef, bool mutual_edges_only, int k)
{
    if (distance_metrics.find(distance_metric) == distance_metrics.end()) {
        throw std::runtime_error("Invalid distance metric specified for hnswlib; must be one of jsd, l2, ip");
    }
    if (nn_approaches.find(algorithm) == nn_approaches.end()) {
        throw std::runtime_error("Invalid nearest neighbors approach specified;  must be one of k*nn or knn");
    }

    // H is cells x k (AnnData-native orientation): n_rows = cells, n_cols = k.
    const std::size_t n_points = H.n_rows;
    const std::size_t dim      = H.n_cols;

    std::vector<float> X(checked_product(n_points, dim, "Legacy buildNetwork input"));
    for (std::size_t i = 0; i < n_points; ++i) {
        for (std::size_t j = 0; j < dim; ++j) {
            X[i * dim + j] = static_cast<float>(H(i, j));
        }
    }

    BuildNetworkParams params;
    params.algorithm = std::move(algorithm);
    params.distance_metric = std::move(distance_metric);
    params.density = density;
    params.thread_no = thread_no;
    params.M = M;
    params.ef_construction = ef_construction;
    params.ef = ef;
    params.mutual_edges_only = mutual_edges_only;
    params.k = k;

    const auto g = buildNetworkCore(X.data(), n_points, dim, params);
    return armaSpMatFromCSR(g);
}

} // namespace actionet
