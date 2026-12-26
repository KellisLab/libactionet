// Solves the standard Archetypal Analysis (AA) problem
#ifndef ACTIONET_AA_HPP
#define ACTIONET_AA_HPP

#include "libactionet_config.hpp"
#include "core/execution_policy.hpp"
#include "utils_internal/utils_active_set.hpp"

#include <vector>

// Exported
namespace actionet {
    /// @brief Run archetypal analysis (AA).
    ///
    /// @param A Input matrix (<em>vars</em> x <em>obs</em>).
    /// @param W0 Initial archetype matrix with <em>k</em> columns.
    /// @param max_it Maximum number of iterations, at least 1.
    /// @param tol Stop when the residual norm changes by less than this fraction of |A|.
    ///            Below machine epsilon it never stops early: the result is that of max_it
    ///            iterations.
    ///
    /// @return Field with 2 elements: {C, H}.
    /// - C: <code>arma::mat</code> (<b>A.n_cols</b> x <em>k</em>).
    /// - H: <code>arma::mat</code> (<em>k</em> x <b>A.n_cols</b>).
    /// @throws std::invalid_argument if max_it is below 1 or tol is NaN.
    arma::field<arma::mat> runAA(const arma::mat& A, const arma::mat& W0, int max_it = 100, double tol = 1e-6);

    /// @brief The nonzero entries of one column of C, rows increasing. An archetype is a
    /// mixture of a few cells (at most one more than there are dimensions, about 12 in practice).
    struct SparseColumn {
        std::vector<arma::uword> rows;
        std::vector<double> values;
    };

    /// @brief One AA problem of an ACTION decomposition: k archetypes started from k cells,
    /// with caller-owned output.
    ///
    /// This is the unit a batched or device implementation would replace: jobs share
    /// S_r_dxn, are otherwise independent, and touch their output only through these
    /// pointers. C_out changes until the job returns; H_out is written once, at the end.
    struct AAJob {
        const arma::mat& S_r_dxn;  ///< Reduced matrix, dimensions x cells.
        arma::uvec init_cols;      ///< The k cells whose columns start the archetypes.
        int max_it;                ///< Maximum number of iterations, as in runAA().
        double tol;                ///< Convergence tolerance, as in runAA().
        SparseColumn* C_out;       ///< k columns over the cells.
        double* H_out;             ///< k x cells, column-major.
        arma::uword ldh;           ///< Leading dimension of H_out, at least k.
        bool share = false;        ///< Inside a parallel region: let idle threads help (share_blocks()).
    };

    /// @brief Buffers of an AA run, sized at its start and reused by every iteration.
    ///
    /// They keep their memory between runs with the same shape. Not for concurrent use.
    struct AAWorkspace {
        arma::mat W;                    // dimensions x k: the archetypes
        arma::mat H;                    // k x cells
        arma::mat RHt, HHt;             // R H' (dimensions x k) and H H' (k x k), R = S_r - W H
        arma::cube RHt_blocks, HHt_blocks;  // their partial sums over blocks of cells
        arma::vec RSS_blocks;           // the same for |R|^2
        arma::mat delta;                // dimensions x k: how far each archetype moved this iteration
        arma::vec b, w_new;             // dimensions
        SimplexWorkspace simplex;       // H regression, one solver per thread
        ActiveSetWorkspace c_solver;
        arma::vec c;                    // cells: one column of C
        std::vector<GradientScreen> screens;  // one per archetype
    };

    /// @brief Solve one job.
    ///
    /// @param pol Threads of the H regression (1 inside a parallel region) and cancellation.
    void run_aa_job(const AAJob& job, AAWorkspace& ws, const ExecutionPolicy& pol = {});
} // namespace actionet

#endif //ACTIONET_AA_HPP
