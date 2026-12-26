// Simplex regression algorithm
#include "action/simplex_regression.hpp"
#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "utils_internal/utils_active_set.hpp"
#include "utils_internal/utils_action_numeric_policy.hpp"
#include "utils_internal/utils_small_dense.hpp"

#include <algorithm>
#include <omp.h>

namespace actionet {

    namespace numeric_policy = utils_internal::action_numeric_policy;
    namespace small_dense = utils_internal::small_dense;

    namespace {
        constexpr arma::uword kMaxColumnsPerBlock = 1024;
        // Small problems get smaller blocks, so that every thread has some.
        constexpr arma::uword kBlocksPerThread = 4;
        // Columns between cancellation checks inside a block: a column can take milliseconds.
        constexpr arma::uword kColumnsPerCancellationCheck = 4;
    } // namespace

    void runSimplexRegression(const arma::mat &A, const arma::mat &B, bool computeXtX, const ExecutionPolicy &pol,
                              SimplexWorkspace &ws, arma::mat &X, bool share) {
        throw_if(A.n_rows != B.n_rows, "runSimplexRegression: A has ", A.n_rows, " rows and B has ", B.n_rows);
        throw_if(A.n_cols == 0, "runSimplexRegression: A has no columns");

        constexpr double lambda2 = numeric_policy::simplex_l2_regularization;
        constexpr double epsilon = numeric_policy::simplex_optimality_tolerance;

        const arma::uword p = A.n_cols, n = B.n_cols;
        X.set_size(p, n);
        if (n == 0) return;
        const arma::mat G = computeXtX ? small_dense::gram(A, lambda2 * lambda2) : arma::mat();

        // Blocks run on a new team, or on this thread's team. Both number their threads from 0.
        const int n_threads = pol.resolved_threads(static_cast<int64_t>(n));
        const auto n_solvers = static_cast<std::size_t>(std::max(n_threads, omp_get_num_threads()));
        if (ws.solvers.size() < n_solvers) ws.solvers.resize(n_solvers);

        const arma::uword wanted_blocks = kBlocksPerThread * static_cast<arma::uword>(n_threads);
        const arma::uword block_size = std::min(kMaxColumnsPerBlock, (n + wanted_blocks - 1) / wanted_blocks);
        const bool inline_kernel = small_dense::use_inline_kernel(p, n);
        for_each_block((n + block_size - 1) / block_size, pol, share, [&](std::ptrdiff_t block) {
            ActiveSetWorkspace &solver = ws.solvers[omp_get_thread_num()];
            const arma::uword begin = static_cast<arma::uword>(block) * block_size;
            const arma::uword end = std::min(n, begin + block_size);
            for (arma::uword j = begin; j < end; j++) {
                if ((j - begin) % kColumnsPerCancellationCheck == 0) cancellation_point();
                if (computeXtX) activeSetS_arma(A, B.colptr(j), G, lambda2, epsilon, solver, X.colptr(j));
                else activeSet_arma(A, B.colptr(j), lambda2, epsilon, solver, X.colptr(j));
            }
            small_dense::clamp_and_normalize_columns(X.colptr(begin), p, end - begin, p, inline_kernel);
        });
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
