#include "network/build_network.hpp"
#include "network/build_network_core.hpp"
#include "network/neighbor_graph.hpp"
#include "_hnsw_imp.hpp"
#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "core/views_arma.hpp"
#include "utils_internal/utils_parallel.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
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
using actionet::DenseView;
using actionet::DType;
using actionet::ExecutionPolicy;
using actionet::Neighbor;

// Optional phase timing, gated on ACTIONET_NETWORK_TIMING=1.  Zero overhead
// (a single getenv-cached bool check) when disabled.  Used to attribute
// build_network wall time to the index build, query, and assembly phases.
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

inline void say(const ExecutionPolicy& pol, const char* message) {
    if (!pol.verbose) return;
    stdout_printf("%s", message);
    FLUSH;
}

inline arma::uword checked_arma_uword(std::uint64_t value, const char* name) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<arma::uword>::max())) {
        throw std::runtime_error(
            std::string("Graph exceeds arma::sp_mat output range for ") + name
        );
    }
    return static_cast<arma::uword>(value);
}

inline std::size_t checked_hnsw_dim(std::size_t dim) {
    if (dim > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Feature dimensionality exceeds supported HNSW range");
    }
    return dim;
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
    // builds trip UB in addPoint().  Trailing zero-valued dimensions restore the
    // alignment without changing l2 and ip distances, and jsd does not read them.
    const std::size_t pad_bytes = label_align - misalignment;
    if ((pad_bytes % sizeof(float)) != 0) {
        throw std::runtime_error("HNSW label alignment cannot be satisfied with float padding");
    }
    return dim + (pad_bytes / sizeof(float));
}

inline actionet::CSRGraph make_empty_graph(std::size_t n) {
    actionet::CSRGraph g;
    g.n = static_cast<CSROffset>(n);
    g.indptr.assign(n + 1, CSROffset{0});
    return g;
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
        throw std::invalid_argument(std::string(name) + " must be a non-negative integer (0 = auto)");
    }
    if (std::floor(value) != value) {
        throw std::invalid_argument(std::string(name) + " must be an integer");
    }
    if (value > static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument(std::string(name) + " exceeds the supported HNSW range");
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
        throw std::invalid_argument("M must be at least 2");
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
// RowReader: the rows of the input as float32, padded to the dimension HNSW stores.
//
// float32 rows without gaps or padding are used in place.  Anything else is copied
// into the caller's scratch, one row at a time.  For jsd, rows are clamped to [0, 1],
// scaled to sum to 1, and followed by the two values its distance needs.
// ---------------------------------------------------------------------------
class RowReader {
public:
    RowReader(const DenseView& X, std::size_t hnsw_dim, bool jsd)
        : X_(X), dim_(static_cast<std::size_t>(X.cols)), hnsw_dim_(hnsw_dim), jsd_(jsd),
          in_place_(!jsd && hnsw_dim == dim_ && X.dtype == DType::F32 && X.cs == 1) {}

    const float* load_row(std::size_t i, std::vector<float>& scratch) const {
        if (in_place_) return static_cast<const float*>(X_.data) + static_cast<int64_t>(i) * X_.rs;
        scratch.resize(hnsw_dim_);
        copy_row(i, scratch.data());
        std::fill(scratch.begin() + static_cast<std::ptrdiff_t>(dim_), scratch.end(), 0.0f);
        if (jsd_) hnswlib::jsd_finish_row(scratch.data(), dim_, !normalize(scratch.data()));
        return scratch.data();
    }

    // Throws std::invalid_argument if a value is NaN or not finite as float32.
    void check_finite(const ExecutionPolicy& pol) const {
        if (X_.rows == 0) return;
        constexpr int64_t kRowsPerTask = 1024;
        const int64_t n_tasks = (X_.rows + kRowsPerTask - 1) / kRowsPerTask;
        actionet::parallel_for_safe(0, n_tasks, pol, actionet::Schedule::Static(), [&](std::ptrdiff_t t) {
            std::vector<float> row(dim_);
            for (int64_t i = t * kRowsPerTask; i < std::min(X_.rows, (t + 1) * kRowsPerTask); ++i) {
                copy_row(static_cast<std::size_t>(i), row.data());
                const bool finite = std::all_of(row.begin(), row.end(), [](float v) { return std::isfinite(v); });
                actionet::throw_if(!finite, "build_network: the input contains NaN or Inf values (row ", i, ")");
            }
        });
    }

private:
    template <class T>
    void copy_typed(std::size_t i, float* out) const {
        const T* row = static_cast<const T*>(X_.data) + static_cast<int64_t>(i) * X_.rs;
        for (std::size_t d = 0; d < dim_; ++d) out[d] = static_cast<float>(row[static_cast<int64_t>(d) * X_.cs]);
    }

    void copy_row(std::size_t i, float* out) const {
        if (X_.dtype == DType::F32) {
            copy_typed<float>(i, out);
        } else {
            copy_typed<double>(i, out);
        }
    }

    // False for a row without positive values, which becomes all zeros.
    bool normalize(float* row) const {
        float sum = 0.0f;
        for (std::size_t d = 0; d < dim_; ++d) {
            row[d] = std::max(0.0f, std::min(1.0f, row[d]));
            sum += row[d];
        }
        if (sum <= 0.0f) return false;
        const float inv = 1.0f / sum;
        if (std::isfinite(inv)) {
            for (std::size_t d = 0; d < dim_; ++d) row[d] *= inv;
        } else {
            for (std::size_t d = 0; d < dim_; ++d) row[d] /= sum;
        }
        return true;
    }

    DenseView X_;
    std::size_t dim_;
    std::size_t hnsw_dim_;
    bool jsd_;
    bool in_place_;
};

// ---------------------------------------------------------------------------
// k*-Nearest Neighbors (adaptive k, NIPS 2016): how many of the nearest candidates
// to keep, at most max_k - 1.  With LC = 1 / density and beta = LC * distance, the
// k-th candidate and everything after it are dropped at the first k where
// lambda < beta.
// ---------------------------------------------------------------------------
std::size_t kstar_count(const actionet::Candidates& nearest, std::size_t max_k, double LC) {
    double beta_sum = 0.0;
    double beta_sq_sum = 0.0;
    std::size_t neighbor_no = max_k;
    for (std::size_t k = 1; k <= std::min(max_k, nearest.size()); ++k) {
        const double beta = LC * static_cast<double>(nearest[k - 1].first);
        beta_sum += beta;
        beta_sq_sum += beta * beta;
        const double inner = static_cast<double>(k) + beta_sum * beta_sum - static_cast<double>(k) * beta_sq_sum;
        const double lambda = (1.0 / static_cast<double>(k)) * (beta_sum + std::sqrt(std::max(0.0, inner)));
        if (lambda < beta) {
            neighbor_no = k;
            break;
        }
    }
    return std::min(neighbor_no - 1, nearest.size());
}

// ---------------------------------------------------------------------------
// Both builders: index the cells, query each one for query_k neighbors, keep the
// nearest n_keep(candidates) of them, and assemble the graph.
// ---------------------------------------------------------------------------
template <class Keep>
actionet::CSRGraph build_graph(const DenseView& X, const actionet::BuildNetworkParams& p, const ResolvedHnswParams& h,
                               std::size_t query_k, actionet::Similarity similarity, const ExecutionPolicy& pol,
                               Keep&& n_keep) {
    const auto n = static_cast<std::size_t>(X.rows);
    const auto dim = static_cast<std::size_t>(X.cols);
    const bool jsd = p.distance_metric == "jsd";
    const std::size_t hnsw_dim =
        checked_hnsw_dim(compute_hnsw_storage_dim(dim + (jsd ? hnswlib::kJsdExtraDims : 0), h.M));
    const RowReader reader(X, hnsw_dim, jsd);

    const int query_threads = pol.resolved_threads(static_cast<int64_t>(n));
    actionet::NeighborRows rows(n, query_threads);
    {
        say(pol, "\tBuilding index ... ");
        actionet::NeighborSearch search(p.distance_metric, n, dim, hnsw_dim, h.M, h.ef_construction, h.ef);
        {
            PhaseTimer _t("index");
            search.insert(reader, pol);
        }
        say(pol, "done\n");

        say(pol, p.algorithm == "knn" ? "\tConstructing kNN edges ... "
                                      : "\tConstructing adaptive-nearest neighbor graph ... ");
        PhaseTimer _t("query");
        ExecutionPolicy query_pol = pol;
        query_pol.n_threads = query_threads;
        struct alignas(64) ThreadRow {
            std::vector<Neighbor> row;
        };
        std::vector<ThreadRow> row_scratch(static_cast<std::size_t>(query_threads));
        search.for_each_query(reader, query_k, query_pol, [&](std::size_t cell, const actionet::Candidates& nearest,
                                                              int thread) {
            const std::size_t count = n_keep(nearest);
            std::vector<Neighbor>& row = row_scratch[static_cast<std::size_t>(thread)].row;
            row.resize(count);
            for (std::size_t j = 0; j < count; ++j) {
                row[j] = {static_cast<VertexIndex>(nearest[j].second), nearest[j].first};
            }
            rows.set(cell, row, thread);
        });
        say(pol, "done\n");
    }  // frees the index before the graph is assembled

    say(pol, "\tFinalizing network ... ");
    PhaseTimer _t("assemble");
    actionet::CSRGraph g = actionet::assembleGraph(std::move(rows), similarity, p.mutual_edges_only, pol);
    say(pol, "done\n");
    return g;
}

actionet::CSRGraph buildNetworkCore_KstarNN(const DenseView& X, const actionet::BuildNetworkParams& p,
                                            const ResolvedHnswParams& h, const ExecutionPolicy& pol) {
    if (pol.verbose) {
        stdout_printf("Building adaptive network (density = %.2f, M = %zu, ef_construction = %zu, ef = %zu)\n",
                      p.density, h.M, h.ef_construction, h.ef);
        FLUSH;
    }

    const auto n = static_cast<std::size_t>(X.rows);
    if (n < 2) return make_empty_graph(n);
    const std::size_t max_k = compute_kstar_knn(n);
    const double LC = 1.0 / p.density;
    // l2 and ip distances are measured against the farthest neighbor the cell kept.
    const auto similarity = p.distance_metric == "jsd" ? actionet::Similarity::OneMinusDistance
                                                       : actionet::Similarity::CellMax;
    return build_graph(X, p, h, max_k, similarity, pol,
                       [&](const actionet::Candidates& nearest) { return kstar_count(nearest, max_k, LC); });
}

actionet::CSRGraph buildNetworkCore_KNN(const DenseView& X, const actionet::BuildNetworkParams& p,
                                        const ResolvedHnswParams& h, const ExecutionPolicy& pol) {
    if (pol.verbose) {
        stdout_printf("Building fixed-degree network (k = %d, M = %zu, ef_construction = %zu, ef = %zu)\n",
                      p.k, h.M, h.ef_construction, h.ef);
        FLUSH;
    }

    const auto n = static_cast<std::size_t>(X.rows);
    if (n < 2 || p.k == 0) return make_empty_graph(n);
    const auto k = static_cast<std::size_t>(p.k);
    // Unlike k*nn, l2 and ip distances are measured against the farthest cell that has
    // the neighbor among its own.
    const auto similarity = p.distance_metric == "jsd" ? actionet::Similarity::OneMinusDistance
                                                       : actionet::Similarity::NeighborMax;
    return build_graph(X, p, h, k, similarity, pol,
                       [&](const actionet::Candidates& nearest) { return std::min(k, nearest.size()); });
}

} // namespace

// ---------------------------------------------------------------------------
// namespace actionet: public API
// ---------------------------------------------------------------------------

namespace actionet {

const char* jsdSimdLevel() { return hnswlib::jsd_kernel().level; }

CSRGraph buildNetworkCore(const DenseView& X, const BuildNetworkParams& params, const ExecutionPolicy& pol)
{
    if (distance_metrics.find(params.distance_metric) == distance_metrics.end()) {
        throw std::invalid_argument("Invalid distance metric specified for hnswlib; must be one of jsd, l2, ip");
    }
    if (nn_approaches.find(params.algorithm) == nn_approaches.end()) {
        throw std::invalid_argument("Invalid nearest neighbors approach specified; must be one of k*nn or knn");
    }
    if (params.k < 0) {
        throw std::invalid_argument("k must be non-negative");
    }
    if (X.cols == 0 && X.rows > 0) {
        throw std::invalid_argument("buildNetworkCore requires a positive feature dimension");
    }
    if (X.data == nullptr && X.rows > 0) {
        throw std::invalid_argument("buildNetworkCore received a null data pointer");
    }
    validate(X, "buildNetworkCore");
    throw_if(!is_floating(X.dtype), "buildNetworkCore: needs float32 or float64 input, got ", dtype_name(X.dtype));
    if (X.rows > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Point count exceeds the supported HNSW vertex range");
    }

    const ResolvedHnswParams hnsw = resolve_hnsw_params(params, static_cast<std::size_t>(X.rows));
    if (params.algorithm == "k*nn" && !(params.density > 0.0)) {
        throw std::invalid_argument("density must be positive for k*nn");
    }
    RowReader(X, static_cast<std::size_t>(X.cols), false).check_finite(pol);
    return params.algorithm == "k*nn" ? buildNetworkCore_KstarNN(X, params, hnsw, pol)
                                      : buildNetworkCore_KNN(X, params, hnsw, pol);
}

CSRGraph buildNetworkCore(const float*              X,
                          std::size_t               n_points,
                          std::size_t               dim,
                          const BuildNetworkParams& params)
{
    return buildNetworkCore(dense_view_c(X, static_cast<int64_t>(n_points), static_cast<int64_t>(dim)), params,
                            policy_from_thread_no(params.thread_no));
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

    // H is cells x k (AnnData-native orientation).
    return armaSpMatFromCSR(buildNetworkCore(view_of(H), params, policy_from_thread_no(thread_no)));
}

} // namespace actionet
