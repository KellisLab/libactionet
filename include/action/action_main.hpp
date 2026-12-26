// Main ACTION decomposition
#ifndef ACTIONET_ACTION_MAIN_HPP
#define ACTIONET_ACTION_MAIN_HPP

#include "libactionet_config.hpp"
#include "core/execution_policy.hpp"
#include "core/views.hpp"

// Exported
namespace actionet {
    /// @brief Parameters of <code>runACTION_internal()</code>.
    struct ACTIONOptions {
        int k_min = 2;                  ///< Minimum number of archetypes; values below 2 are raised to 2.
        int k_max = 30;                 ///< Maximum number of archetypes, or -1. Clamped as in decompACTION().
        int max_it = 100;               ///< Maximum number of iterations for AA, at least 1.
        double tol = 1e-6;              ///< Convergence tolerance for AA; see runAA().
        double spec_th = -3;            ///< Archetypes with a specificity z-score below this are dropped.
        int min_obs = 3;                ///< Minimum observations per archetype.
        bool return_c_matrices = true;  ///< Keep C_stacked and C_merged in the result.
        bool prenormalize = false;      ///< Run on l1NormalizeCells(S_r) instead of S_r.
    };

    /// @brief Result of <code>runACTION_internal()</code>, in the core's orientation.
    ///
    /// The column-major buffer of an archetypes x cells matrix is also the row-major
    /// buffer of its transpose, so a front-end can hand out H as cells x archetypes
    /// without a copy.
    struct ACTIONResult {
        int k_min = 0;                   ///< The k-range that was run, after clamping.
        int k_max = 0;
        arma::mat H_stacked;             ///< Retained archetypes x cells; each cell sums to 1.
        arma::mat C_stacked;             ///< Cells x retained archetypes; empty unless requested.
        arma::mat H_merged;              ///< Merged archetypes x cells.
        arma::mat C_merged;              ///< Cells x merged archetypes; empty unless requested.
        arma::uvec assigned_archetypes;  ///< Merged archetype of each cell, 0-based.
    };

    /// @brief Each cell scaled to an L1 norm of 1, in the core's orientation.
    ///
    /// The norm is summed in component order and the values are divided by it, so the
    /// result does not depend on the platform, the layout of S_r or the thread count.
    /// Cells with norm 0 stay 0.
    ///
    /// @param S_r Reduced matrix, <em>cells</em> x <em>dimensions</em>, any dtype and layout.
    /// @param pol Threads and cancellation.
    ///
    /// @return <em>dimensions</em> x <em>cells</em> matrix, written in one pass over S_r.
    arma::mat l1NormalizeCells(const DenseView& S_r, const ExecutionPolicy& pol = {});

    /// @brief ACTION decomposition with pruning and merging.
    ///
    /// @param S_r Reduced matrix, <em>cells</em> x <em>dimensions</em>, of any dtype and
    ///            layout. Only read. Row-major float64 is used in place unless
    ///            <code>opt.prenormalize</code> is set; anything else is copied once.
    /// @param opt Parameters.
    /// @param pol Threads and cancellation.
    ///
    /// @throws std::invalid_argument if the clamped k-range is empty, every archetype is
    ///         pruned, max_it is below 1 or tol is NaN.
    ACTIONResult runACTION_internal(const DenseView& S_r, const ACTIONOptions& opt, const ExecutionPolicy& pol = {});

    /// @brief ACTION for cells x dimensions input, with field output. Kept for
    /// <code>actionet-r</code>; it transposes the input and both H matrices.
    ///
    /// @param S_r Reduced input matrix (cells x dimensions).
    /// @param k_min Minimum number of archetypes (>= 2).
    /// @param k_max Maximum number of archetypes. Values above <code>S_r.n_cols</code> or
    ///              <code>S_r.n_rows</code> are lowered to the smaller of the two.
    /// @param max_it Maximum number of iterations for AA, at least 1.
    /// @param tol Convergence tolerance for AA; see <code>runAA()</code>.
    /// @param spec_th Archetypes with a specificity z-score below this are dropped.
    /// @param min_obs Minimum observations per archetype.
    /// @param thread_no Number of CPU threads (0 = auto).
    /// @param return_c_matrices Whether to retain and return C_stacked/C_merged
    /// in the output field. If false, slots (1) and (3) are returned as empty
    /// matrices while preserving field indices.
    ///
    /// @return Field(5), every matrix cells x archetypes: (0) H_stacked, (1) C_stacked,
    /// (2) H_merged, (3) C_merged, (4) assigned_archetypes (one column).
    arma::field<arma::mat> runACTION(const arma::mat& S_r, int k_min, int k_max, int max_it = 100, double tol = 1e-6,
                                     double spec_th = -3, int min_obs = 3, int thread_no = 0,
                                     bool return_c_matrices = true);
} // namespace actionet

#endif //ACTIONET_ACTION_MAIN_HPP
