// Simplex regression algorithm
#include "action/simplex_regression.hpp"
#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "utils_internal/utils_active_set.hpp"
#include "utils_internal/utils_action_numeric_policy.hpp"
#include "utils_internal/utils_small_dense.hpp"

namespace actionet {

    namespace numeric_policy = utils_internal::action_numeric_policy;

    namespace {
        // Columns between cancellation checks of the serial loop.
        constexpr int kColumnsPerCancellationCheck = 256;

        // solve(i) for every column i. The serial case is a plain loop, so an
        // exception reaches the guard of an enclosing parallel loop.
        template <class Solve>
        void for_each_column(int ncols, const ExecutionPolicy& pol, Solve&& solve) {
            ExecutionPolicy column_pol = pol;
            column_pol.n_threads = pol.resolved_threads(ncols);
            if (column_pol.n_threads > 1) {
                parallel_for_safe(0, ncols, column_pol, Schedule::Static(),
                                  [&](std::ptrdiff_t i) { solve(static_cast<int>(i)); });
                return;
            }
            const CancellationScope scope(effective_token(pol));
            for (int i = 0; i < ncols; i++) {
                if (i % kColumnsPerCancellationCheck == 0) cancellation_point();
                solve(i);
            }
        }
    } // namespace

    arma::mat runSimplexRegression(const arma::mat &A, const arma::mat &B, bool computeXtX,
                                   const ExecutionPolicy &pol) {
        throw_if(A.n_rows != B.n_rows, "runSimplexRegression: A has ", A.n_rows, " rows and B has ", B.n_rows);
        throw_if(A.n_cols == 0, "runSimplexRegression: A has no columns");

        constexpr double lambda2 = numeric_policy::simplex_l2_regularization;
        constexpr double epsilon = numeric_policy::simplex_optimality_tolerance;

        const int ncols = static_cast<int>(B.n_cols);
        arma::mat X = arma::zeros(A.n_cols, ncols);

        if (computeXtX) {
            double lam2sq = lambda2 * lambda2;
            arma::mat G = utils_internal::small_dense::gram(A, lam2sq);
            for_each_column(ncols, pol, [&](int i) {
                arma::vec b = B.col(i);
                X.col(i) = activeSetS_arma(A, b, G, lambda2, epsilon);
            });
        } else {
            for_each_column(ncols, pol, [&](int i) {
                arma::vec b = B.col(i);
                X.col(i) = activeSet_arma(A, b, lambda2, epsilon);
            });
        }

        utils_internal::small_dense::clamp_and_normalize_columns(X);

        return (X);
    }

    arma::mat runSimplexRegression(const arma::mat &A, const arma::mat &B, bool computeXtX) {
        return runSimplexRegression(A, B, computeXtX, ExecutionPolicy{});
    }

} // namespace actionet
