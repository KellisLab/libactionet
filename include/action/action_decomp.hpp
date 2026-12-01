// Main ACTION decomposition
#ifndef ACTIONET_ACTION_DECOMP_HPP
#define ACTIONET_ACTION_DECOMP_HPP

#include "libactionet_config.hpp"

#include <vector>

// Exported
namespace actionet {
    // Structs
    /// @brief Stores the output of <code>decompACTION()</code>.
    ///
    /// Contains the following members:
    /// - <b>selected_cols</b>: Selected columns from <code>runSPA()</code> for each k.
    /// - <b>C_stacked</b>: All per-k C matrices column-stacked into a single dense matrix
    ///   (n_cells x T, where T = sum(k_min..k_max)).
    /// - <b>H_stacked</b>: All per-k H matrices row-stacked into a single dense matrix
    ///   (T x n_cells).
    /// - <b>k_min</b>, <b>k_max</b>: The k-range actually decomposed, after clamping the
    ///   requested range to [2, <code>S_r.n_cols</code>].
    /// - <b>col_offset</b>: Size <code>k_max + 1</code>. For k in [k_min, k_max],
    ///   <code>col_offset[k]</code> is the first column of level k's block in
    ///   <b>C_stacked</b> and the first row of its block in <b>H_stacked</b>.
    struct ResACTION {
        arma::field<arma::uvec> selected_cols;
        arma::mat C_stacked; // n_cells × T
        arma::mat H_stacked; // T × n_cells
        int k_min = 0;
        int k_max = 0;
        std::vector<size_t> col_offset;
    };

    /// @brief Run ACTION decomposition across a k-range without post-processing.
    ///
    /// @param S_r Reduced input matrix (<em>k</em> × <em>cells</em>).  This is the internal
    ///            orientation used throughout the ACTION decomposition; Python bindings
    ///            transpose at the boundary (see <code>wp_action.cpp</code>).
    /// @param k_min Minimum number of archetypes. Values below 2 are raised to 2.
    /// @param k_max Maximum number of archetypes. -1 selects <code>S_r.n_cols</code>; larger
    ///              values are lowered to <code>S_r.n_cols</code>.
    /// @param max_it Maximum number of iterations for AA.
    /// @param tol Convergence tolerance for AA.
    /// @param thread_no Number of CPU threads (0 = auto).
    ///
    /// @return <code>ResACTION</code> with SPA selections, pre-stacked C/H matrices, and the
    ///         clamped k-range with its per-k block offsets.
    ResACTION
        decompACTION(const arma::mat& S_r, int k_min, int k_max, int max_it = 100, double tol = 1e-16,
                  int thread_no = 0);
} // namespace actionet

#endif //ACTIONET_ACTION_DECOMP_HPP
