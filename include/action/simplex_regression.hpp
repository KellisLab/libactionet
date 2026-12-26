// Simplex regression algorithm
// Implemented from: Fast and Robust Archetypal Analysis for Representation
#ifndef ACTIONET_SIMPLEX_REGRESSION_HPP
#define ACTIONET_SIMPLEX_REGRESSION_HPP

#include "libactionet_config.hpp"
#include "core/execution_policy.hpp"

// Exported
namespace actionet {
    /// @brief Run simplex regression with an active-set method.
    /// @details Solves min_X ||AX - B|| subject to simplex constraints.
    ///
    /// The columns of B are independent, so the result does not depend on the
    /// thread count. Exceptions and cancellation propagate to the caller at
    /// every thread count, also from inside another guarded parallel loop.
    ///
    /// @param A Input matrix A in AX - B.
    /// @param B Input matrix B in AX - B.
    /// @param computeXtX If true, precompute A^T A once and use activeSetS_arma;
    ///                   otherwise use activeSet_arma column-by-column.
    ///                   Faster when B has many columns.
    /// @param pol Threads (1 inside another parallel region) and cancellation.
    ///
    /// @return Solution matrix X.
    /// @throws std::invalid_argument if A and B have different numbers of rows,
    ///         or if a solver's active set overflows (see utils_active_set.hpp).
    arma::mat runSimplexRegression(const arma::mat& A, const arma::mat& B, bool computeXtX,
                                   const ExecutionPolicy& pol);

    struct SimplexWorkspace;  // utils_internal/utils_active_set.hpp

    /// @brief The same with reused scratch and output.
    ///
    /// @param ws Scratch, grown as needed. Not for concurrent calls.
    /// @param X Solution, resized to A.n_cols x B.n_cols and overwritten. Its memory is
    ///          reused when the size already matches, so it may alias a column block.
    /// @param share Inside a parallel region: let idle threads help (share_blocks()).
    void runSimplexRegression(const arma::mat& A, const arma::mat& B, bool computeXtX, const ExecutionPolicy& pol,
                              SimplexWorkspace& ws, arma::mat& X, bool share = false);

    /// @brief The same with all available threads.
    arma::mat runSimplexRegression(const arma::mat& A, const arma::mat& B, bool computeXtX = false);
} // namespace actionet

#endif //ACTIONET_SIMPLEX_REGRESSION_HPP
