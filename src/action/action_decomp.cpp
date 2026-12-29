#include "action/action_decomp.hpp"
#include "action/spa.hpp"
#include "action/aa.hpp"
#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "utils_internal/utils_action_numeric_policy.hpp"
#include "utils_internal/utils_parallel.hpp"

#include <optional>

namespace actionet {
    namespace numeric_policy = utils_internal::action_numeric_policy;

    namespace {
        constexpr arma::uword kMinCellsToShare = 4096;

        arma::sp_mat to_sp_mat(const std::vector<SparseColumn>& columns, arma::uword n_rows) {
            arma::uvec col_ptrs(columns.size() + 1, arma::fill::zeros);
            for (std::size_t i = 0; i < columns.size(); i++) col_ptrs[i + 1] = col_ptrs[i] + columns[i].rows.size();
            arma::uvec rows(col_ptrs[columns.size()]);
            arma::vec values(rows.n_elem);
            for (std::size_t i = 0; i < columns.size(); i++) {
                std::copy(columns[i].rows.begin(), columns[i].rows.end(), rows.begin() + col_ptrs[i]);
                std::copy(columns[i].values.begin(), columns[i].values.end(), values.begin() + col_ptrs[i]);
            }
            return arma::sp_mat(rows, col_ptrs, values, n_rows, columns.size());
        }
    } // namespace

    ACTIONLevels
        decomposeLevels(const arma::mat& S_r, int k_min, int k_max, int max_it, double tol, const ExecutionPolicy& pol) {
        // SPA can pick at most rank(S_r) columns. Past that, the residual is rounding noise.
        const int k_limit = static_cast<int>(std::min(S_r.n_rows, S_r.n_cols));
        k_min = std::max(k_min, 2);
        k_max = (k_max == -1) ? k_limit : std::min(k_max, k_limit);
        throw_if(k_max < k_min, "ACTION: no k to run: k_min is ", k_min, " and k_max is at most ", k_max, " for ",
                 S_r.n_cols, " cells with ", S_r.n_rows, " reduced dimensions");

        // SPA is greedy: its picks at k are the first k picks at k_max. runSPA itself stops only
        // at a residual of exactly 0, so the picks past the rank are dropped here.
        const ResSPA spa = runSPA(S_r, k_max);
        const arma::vec& residuals = spa.column_norms; // squared, largest first
        k_max = 0;
        while (k_max < static_cast<int>(residuals.n_elem) &&
               residuals(k_max) > numeric_policy::spa_relative_rank_tolerance * residuals(0)) {
            ++k_max;
        }
        throw_if(k_max < k_min, "ACTION: no k to run: k_min is ", k_min, ", but the reduction has rank ", k_max);

        ACTIONLevels trace;
        trace.k_min = k_min;
        trace.k_max = k_max;
        trace.selected_cols = arma::field<arma::uvec>(k_max + 1);

        int k_tot = k_max - k_min + 1;
        // Threads without a level of their own help with the levels that are running: from the
        // start if there are more threads than levels, and otherwise once the levels run out.
        // Small inputs are not worth it.
        const bool share = S_r.n_cols >= kMinCellsToShare;
        ExecutionPolicy level_pol = pol;
        level_pol.n_threads = pol.resolved_threads(share ? 0 : k_tot);

        // T = sum(k_min..k_max) — known analytically; allocate the stacked H once.
        // Each level writes every element of its slice, so it starts uninitialized.
        size_t T = (size_t)(k_tot) * (k_min + k_max) / 2;
        std::vector<SparseColumn> C_columns(T);
        trace.H_stacked = arma::mat(T, S_r.n_cols, arma::fill::none);

        // Pre-compute per-k column offsets so each OMP thread can write its slice
        // without coordination. col_offset[k] is the first column index in the
        // stacked buffers for level k.
        std::vector<size_t>& col_offset = trace.col_offset;
        col_offset.assign(k_max + 1, 0);
        for (int k = k_min; k <= k_max; k++)
            col_offset[k] = (k == k_min) ? 0 : col_offset[k - 1] + (size_t)(k - 1);

        std::optional<ProgressMonitor> progress;
        if (pol.verbose) {
            stdout_printf("Running ACTION (%d threads):\n", level_pol.n_threads);
            stdout_printf("\tIterating from k = %d ... %d\n", k_min, k_max);
            FLUSH;
            progress.emplace(k_tot);
        }

        // Levels are independent, so the order does not change results. Cost grows
        // with k: hand out the largest levels first so they do not finish last.
        const auto run_level = [&](std::ptrdiff_t kk) {
            const int k = k_max - static_cast<int>(kk);
            OuterParallelRegionScope outer_parallel_scope;
            trace.selected_cols[k] = spa.selected_cols.head(k);
            const size_t off = col_offset[k];
            const AAJob job{S_r, trace.selected_cols[k], max_it, tol, &C_columns[off],
                            trace.H_stacked.memptr() + off, trace.H_stacked.n_rows, share};
            AAWorkspace ws;
            run_aa_job(job, ws, level_pol);

            if (progress) progress->increment();
        };

        ParallelGuard guard(level_pol);
        #pragma omp parallel num_threads(level_pol.n_threads)
        {
            ParallelGuard::Worker worker(guard);
            #pragma omp for nowait schedule(dynamic, 1)
            for (int kk = 0; kk < k_tot; kk++) {
                worker.run([&] { run_level(kk); });
            }
            worker.finish(/*help=*/share);
        }
        guard.rethrow();
        trace.C_stacked = to_sp_mat(C_columns, S_r.n_cols);

        if (progress) {
            progress->stop();
            stdout_printf("\r\tCompleted: %d/%d (100.0%%)  \n", k_tot, k_tot);
            FLUSH;
        }

        return trace;
    }

    ResACTION
        decompACTION(const arma::mat& S_r, int k_min, int k_max, int max_it, double tol, const ExecutionPolicy& pol) {
        ACTIONLevels levels = decomposeLevels(S_r, k_min, k_max, max_it, tol, pol);
        ResACTION trace;
        trace.selected_cols = std::move(levels.selected_cols);
        trace.C_stacked = arma::mat(levels.C_stacked);
        trace.H_stacked = std::move(levels.H_stacked);
        trace.k_min = levels.k_min;
        trace.k_max = levels.k_max;
        trace.col_offset = std::move(levels.col_offset);
        return trace;
    }

    ResACTION
        decompACTION(const arma::mat& S_r, int k_min, int k_max, int max_it, double tol, int thread_no) {
        return decompACTION(S_r, k_min, k_max, max_it, tol, policy_from_thread_no(thread_no));
    }
} // namespace actionet
