// Simplex regression algorithm
#include "action/simplex_regression.hpp"
#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "utils_internal/utils_active_set.hpp"
#include "utils_internal/utils_action_numeric_policy.hpp"
#include "utils_internal/utils_small_dense.hpp"

#include <omp.h>

namespace actionet {

    namespace numeric_policy = utils_internal::action_numeric_policy;

    namespace {
        // Columns between cancellation checks of the serial loop.
        constexpr int kColumnsPerCancellationCheck = 256;

        // solve(i, workspace) for every column i. The serial case is a plain loop, so an
        // exception reaches the guard of an enclosing parallel loop.
        template <class Solve>
        void for_each_column(int ncols, const ExecutionPolicy& pol, SimplexWorkspace& ws, Solve&& solve) {
            const int n_threads = pol.resolved_threads(ncols);
            if (ws.solvers.size() < static_cast<std::size_t>(n_threads)) ws.solvers.resize(n_threads);
            if (n_threads == 1) {
                const CancellationScope scope(effective_token(pol));
                for (int i = 0; i < ncols; i++) {
                    if (i % kColumnsPerCancellationCheck == 0) cancellation_point();
                    solve(i, ws.solvers[0]);
                }
                return;
            }
            ParallelGuard guard(pol);
            #pragma omp parallel num_threads(n_threads)
            {
                ParallelGuard::Worker worker(guard);
                ActiveSetWorkspace& solver_ws = ws.solvers[omp_get_thread_num()];
                #pragma omp for nowait schedule(static)
                for (int i = 0; i < ncols; i++) {
                    worker.run([&] { solve(i, solver_ws); });
                }
                worker.finish();
            }
            guard.rethrow();
        }
    } // namespace

    void runSimplexRegression(const arma::mat &A, const arma::mat &B, bool computeXtX, const ExecutionPolicy &pol,
                              SimplexWorkspace &ws, arma::mat &X) {
        throw_if(A.n_rows != B.n_rows, "runSimplexRegression: A has ", A.n_rows, " rows and B has ", B.n_rows);
        throw_if(A.n_cols == 0, "runSimplexRegression: A has no columns");

        constexpr double lambda2 = numeric_policy::simplex_l2_regularization;
        constexpr double epsilon = numeric_policy::simplex_optimality_tolerance;

        const int ncols = static_cast<int>(B.n_cols);
        X.set_size(A.n_cols, B.n_cols);

        if (computeXtX) {
            double lam2sq = lambda2 * lambda2;
            arma::mat G = utils_internal::small_dense::gram(A, lam2sq);
            for_each_column(ncols, pol, ws, [&](int i, ActiveSetWorkspace& solver_ws) {
                activeSetS_arma(A, B.colptr(i), G, lambda2, epsilon, solver_ws, X.colptr(i));
            });
        } else {
            for_each_column(ncols, pol, ws, [&](int i, ActiveSetWorkspace& solver_ws) {
                activeSet_arma(A, B.colptr(i), lambda2, epsilon, solver_ws, X.colptr(i));
            });
        }

        utils_internal::small_dense::clamp_and_normalize_columns(X);
    }

    arma::mat runSimplexRegression(const arma::mat &A, const arma::mat &B, bool computeXtX,
                                   const ExecutionPolicy &pol) {
        SimplexWorkspace ws;
        arma::mat X;
        runSimplexRegression(A, B, computeXtX, pol, ws, X);
        return X;
    }

    arma::mat runSimplexRegression(const arma::mat &A, const arma::mat &B, bool computeXtX) {
        return runSimplexRegression(A, B, computeXtX, ExecutionPolicy{});
    }

} // namespace actionet
