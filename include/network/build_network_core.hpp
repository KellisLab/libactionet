// Internal core kNN builder: accepts raw row-major float32 input, returns CSRGraph.
// This is the performance-critical path used by the Python binding.
// The legacy actionet::buildNetwork(arma::mat) API is preserved as a shim over this core.
//
// Design constraints:
//   - No Armadillo dense matrix involved in the hot path.
//   - Input: row-major float32 pointer (n_points x dim).  Each row is one point.
//   - Output: CSRGraph — plain CSR buffers, no Armadillo dependency.
//   - Thread safety: thread_no=0 means auto-detect.
//   - The caller owns the input pointer; this function does not free it.
#ifndef ACTIONET_BUILD_NETWORK_CORE_HPP
#define ACTIONET_BUILD_NETWORK_CORE_HPP

#include "libactionet_config.hpp"
#include "core/execution_policy.hpp"
#include "core/views.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace actionet {

    using CSRVertexIndex = std::uint32_t;
    using CSROffset = std::uint64_t;

    /// Compact CSR graph with 64-bit-safe counts/offsets and float32 weights.
    /// Represents a symmetric cells x cells adjacency matrix.
    struct CSRGraph {
        CSROffset                     n = 0;      ///< Number of vertices (rows == cols).
        std::vector<CSROffset>        indptr;     ///< Row pointer array, length n+1.
        std::vector<CSRVertexIndex>   indices;    ///< Column index array, length nnz.
        std::vector<float>            data;       ///< Edge weight array, length nnz.

        CSROffset nnz() const { return static_cast<CSROffset>(data.size()); }
    };

    // Transitional alias for downstream callers still using the old name.
    using CSRGraph32 = CSRGraph;

    /// Parameters for the core kNN graph builder.
    /// Mirrors the public buildNetwork() parameter set exactly.
    ///
    /// HNSW parameters (M, ef_construction, ef) use 0 to mean "auto"; negative
    /// values are rejected.  Resolution, where kNN = min(n-1, 5*round(sqrt(n)))
    /// is the k*nn adaptive query size:
    ///
    ///   M                 auto = 16 (both algorithms); explicit values must be >= 2.
    ///   algorithm="knn"   ef_construction auto = max(200, 4*k)
    ///                     ef              auto = max(200, 5*k)
    ///                     Explicit values are used as given.
    ///   algorithm="k*nn"  ef_construction auto = max(200, kNN)
    ///                     ef              auto = max(200, kNN)
    ///                     Explicit values are floored at kNN: the adaptive search
    ///                     radius grows to O(sqrt(N)) and a lower value would
    ///                     degrade recall at the required query sizes.
    struct BuildNetworkParams {
        std::string algorithm        = "k*nn"; ///< "k*nn" or "knn"
        std::string distance_metric  = "jsd";  ///< "jsd", "l2", or "ip"
        double      density          = 1.0;
        int         thread_no        = 0;
        double      M                = 0;      ///< 0 = auto
        double      ef_construction  = 0;      ///< 0 = auto
        double      ef               = 0;      ///< 0 = auto
        bool        mutual_edges_only = true;
        int         k                = 10;     ///< Used only for algorithm="knn"
    };

    /// @brief Core kNN graph builder on a view.
    ///
    /// @param X Input (n_points x dim), float32 or float64, any strides. Rows are read one at a time,
    ///   so no float32 copy of the matrix is made. Values must be finite as float32
    ///   (std::invalid_argument otherwise).
    /// @param params Algorithm parameters; `params.thread_no` is ignored.
    /// @param pol Threads, cancellation and messages. With more than one thread, the HNSW index and
    ///   hence the graph depend on the timing of the threads. With `pol.deterministic`, cells are
    ///   inserted on one thread, and the graph is the same for every thread count.
    CSRGraph buildNetworkCore(const DenseView& X, const BuildNetworkParams& params, const ExecutionPolicy& pol);

    /// @brief Core kNN graph builder.  Layout-neutral hot path.
    ///
    /// @param X       Row-major float32 input, shape (n_points x dim).
    ///                Each row is one data point.  Caller retains ownership.
    /// @param n_points Number of data points (rows in X).
    /// @param dim      Feature dimensionality (columns in X).
    /// @param params   Algorithm parameters.
    ///
    /// @return CSRGraph symmetric adjacency matrix (cells x cells).
    CSRGraph buildNetworkCore(const float*              X,
                              std::size_t               n_points,
                              std::size_t               dim,
                              const BuildNetworkParams& params);

    /// @brief SIMD version of the `jsd` distance in use on this CPU: "avx512", "avx2", "sse2", "neon"
    /// or "generic". Graphs differ slightly between versions.
    const char* jsdSimdLevel();

    /// @brief Convert a CSRGraph to an arma::sp_mat (CSC, double).
    /// Used by the legacy armadillo shim and the R wrapper.
    arma::sp_mat armaSpMatFromCSR(const CSRGraph& g);

} // namespace actionet

#endif // ACTIONET_BUILD_NETWORK_CORE_HPP
