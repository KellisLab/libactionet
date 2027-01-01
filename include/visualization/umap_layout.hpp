#ifndef ACTIONET_VISUALIZATION_UMAP_LAYOUT_HPP
#define ACTIONET_VISUALIZATION_UMAP_LAYOUT_HPP

// Graph layout by stochastic optimization of the UMAP, t-UMAP or LargeVis objective, written from
// the clean-room specification plans/core_cleanup/PL_umap_layout_spec.md (python repository).
//
// The engine lays out a weighted directed graph G (n x n; every stored entry (i, j) is an edge
// from head i to tail j) in d = n_components dimensions, starting from a caller-supplied initial
// embedding. It neither builds nor symmetrizes the graph, and computes no initialization.
//
// Progress messages go to stderr (stderr_printf), and only when both UmapLayoutParams::verbose and
// ExecutionPolicy::verbose are set. With either switch off, nothing is printed.

#include "libactionet_config.hpp"
#include "core/execution_policy.hpp"
#include "core/views.hpp"

#include <cstdint>

namespace actionet {

enum class UmapMethod : std::uint8_t { Umap = 0, Tumap = 1, LargeVis = 2 };
enum class UmapOptimizer : std::uint8_t { Adam = 0, Sgd = 1 };

/// @brief Default weight of the attractive terms against the repulsive ones in batch mode.
///
/// 2 gives the balance of the in-place mode on a symmetric graph, where every due undirected edge
/// moves each of its endpoints twice.
constexpr double kBatchAttractionScale = 2.0;

/// @brief Parameters of layoutUmap. A plain value type; the defaults are those of the Python
/// `layout_network`.
struct UmapLayoutParams {
    UmapMethod method = UmapMethod::Umap;
    int n_components = 2;             // d >= 1
    double spread = 1.0;              // [1e-3, 1e3]
    double min_dist = 1.0;            // >= 0; <= 2 * spread when a and b are fitted
    double a = 0.0;                   // a = b = 0: fit from spread and min_dist (Umap);
    double b = 0.0;                   //   else both given, a in [1e-30, 1e30], b in [1e-3, 16]
    int n_epochs = 0;                 // 0: 500 if n <= 10,000, else 200; else 1 .. 65,536
    double learning_rate = 1.0;       // (0, 1e6]
    double repulsion_strength = 1.0;  // gamma: 0, or [1e-30, 1e6]
    double negative_sample_rate = 3.0;  // [1e-6, 100]
    bool approx_pow = true;           // Umap: s^(b-1) as exp2f((b-1) log2f(s))
    bool batch = true;                // batch mode (deterministic); false: in place (Hogwild SGD)
    UmapOptimizer optimizer = UmapOptimizer::Adam;  // batch mode only; in place is always SGD
    double alpha = -1.0;              // step size; negative: learning_rate; positive: <= 1e6
    double beta1 = 0.5;               // Adam, [0, 1)
    double beta2 = 0.9;               // Adam, [0, 1)
    double eps = 1e-7;                // Adam, [FLT_MIN, 1]
    double batch_attraction_scale = kBatchAttractionScale;  // batch mode, (0, 1e6]
    std::uint64_t seed = 0;           // the seed of the draws (ExecutionPolicy::seed is not used)
    bool verbose = true;              // ANDed with ExecutionPolicy::verbose
};

/// @brief The values layoutUmap uses for given parameters and vertex count.
struct UmapLayoutResolved {
    double a;      // curve parameter (1 for Tumap; 0 for LargeVis, where it is unused)
    double b;      // curve parameter (1 for Tumap; 0 for LargeVis, where it is unused)
    int n_epochs;  // N, after the n_epochs = 0 rule
    double alpha;  // initial step size alpha_0
};

/// @brief Validate @p params and return the values layoutUmap will use for a graph of
/// @p n_vertices vertices. Throws std::invalid_argument on an invalid parameter. No side effects.
UmapLayoutResolved resolveUmapLayout(const UmapLayoutParams& params, std::int64_t n_vertices);

/// @brief Lay out the graph @p G, starting from @p init, into @p out.
///
/// @param G    Square CSR or CSC graph: int32, int64 or uint64 indices; float32, float64 or
///             implicit-one weights, finite and non-negative. Explicit zeros and self loops are
///             ignored; duplicate entries are separate edges.
/// @param init n x (>= d) float32 or float64 initial coordinates, any strides. Only the first d
///             columns are read; they must be finite and within float range.
/// @param out  Writable n x d float64 view with distinct elements that overlaps no input. It is
///             written only at the end, and left unchanged if anything is thrown.
/// @param params See UmapLayoutParams.
/// @param pol  Threads, cancellation (the token, or the thread's CancellationScope) and verbose.
///             `deterministic` forces the in-place mode onto one thread; batch mode is bitwise
///             identical for every thread count. `seed` is not used: see UmapLayoutParams::seed.
///
/// Throws std::invalid_argument for invalid input, Cancelled when cancelled, and
/// std::runtime_error when the optimization diverged (non-finite coordinates; lower alpha or
/// learning_rate). In batch mode the clip bounds each term and not the summed step, so batch SGD
/// needs a smaller step size than in-place SGD.
void layoutUmap(const SparseView& G, const DenseView& init, DenseView out, const UmapLayoutParams& params,
                const ExecutionPolicy& pol);

/// @brief Armadillo form of layoutUmap: returns the n x d layout.
arma::mat layoutUmap(const arma::sp_mat& G, const arma::mat& init, const UmapLayoutParams& params = {},
                     const ExecutionPolicy& pol = {});

} // namespace actionet

#endif // ACTIONET_VISUALIZATION_UMAP_LAYOUT_HPP
