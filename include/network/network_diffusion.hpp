// Network imputation using PageRank
#ifndef ACTIONET_NETWORK_DIFFUSION_HPP
#define ACTIONET_NETWORK_DIFFUSION_HPP

#include "libactionet_config.hpp"
#include "core/execution_policy.hpp"
#include "core/views.hpp"

// Exported
namespace actionet {
    /// @brief A normalized graph, as scaling vectors around the caller's graph.
    ///
    /// `P X = left % (G (right % X))`, plus `X` on `isolated` nodes. No edge is copied, so the
    /// buffers of `G` must stay alive and unmodified. One prepared graph serves any number of
    /// `diffuse` calls.
    struct PreparedGraph {
        SparseView G;
        arma::vec left;         ///< scale of each row
        arma::vec right;        ///< scale of each column
        arma::uvec isolated;    ///< empty columns (norm 0) or rows (norm 1): P has a 1 on their diagonal
        arma::uvec sinks;       ///< nodes whose column sum is not positive; they teleport with probability 1
    };

    /// @brief Normalize a graph for diffusion, in one pass over its edges.
    ///
    /// @param G Graph adjacency matrix (square; CSR or CSC; canonical unless the product needs no
    ///   transpose, see `kernels/sparse_kernels.hpp`).
    /// @param norm_method 0: columns sum to 1. 1: rows sum to 1. 2: symmetric, each edge divided by the
    ///   square root of its row and column sums. Weights are meant to be non-negative; 0 and 1 use
    ///   absolute values.
    /// @param pol Threads and cancellation.
    PreparedGraph prepareGraph(const SparseView& G, int norm_method, const ExecutionPolicy& pol = {});

    struct DiffusionParams {
        double alpha = 0.85;    ///< damping factor in [0, 1]; 0 returns the scores
        int max_it = 5;
        bool approx = false;    ///< true: Chebyshev acceleration. false: power iteration on scores scaled to sum to 1
        double tol = 1e-8;      ///< Chebyshev only: stop when an iteration changes the scores by less (Frobenius norm)
    };

    /// @brief Diffuse scores over a prepared graph.
    ///
    /// @param P Prepared graph.
    /// @param X0 Scores (cells x features), any dtype and strides. C-contiguous float64 is read in place.
    /// @param pol Threads and cancellation. Results do not depend on the thread count.
    ///
    /// @return features x cells: column i holds the scores of cell i, which is numpy's C order for a
    ///   cells x features array.
    arma::mat diffuse(const PreparedGraph& P, const DenseView& X0, const DiffusionParams& params,
                      const ExecutionPolicy& pol = {});

    /// @brief Diffuse scores over a graph using PageRank-style smoothing.
    ///
    /// `prepareGraph` and `diffuse` on Armadillo matrices.
    ///
    /// @tparam T arma::mat or arma::sp_mat.
    /// @param G Graph adjacency matrix. Not modified or copied.
    /// @param X0 Input scores (cells x features or vector). Not modified.
    /// @param alpha Damping factor (0-1).
    /// @param max_it Maximum iterations.
    /// @param thread_no Number of threads (0 = auto).
    /// @param approx Use approximate diffusion. (true: chebyshev, false = power iteration).
    /// @param norm_method Normalization (0 = pagerank, 2 = sym_pagerank).
    /// @param tol Convergence tolerance.
    ///
    /// @return Diffused scores matrix (cells x features).
    template <typename T>
    arma::mat computeNetworkDiffusion(const arma::sp_mat& G, const T& X0, double alpha = 0.85, int max_it = 5,
                                      int thread_no = 0, bool approx = false, int norm_method = 0, double tol = 1E-8);
} // namespace actionet

#endif //ACTIONET_NETWORK_DIFFUSION_HPP
