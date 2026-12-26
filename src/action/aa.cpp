// Solves the standard Archetypal Analysis (AA) problem
#include "action/aa.hpp"
#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "utils_internal/utils_active_set.hpp"
#include "utils_internal/utils_action_numeric_policy.hpp"
#include "utils_internal/utils_small_dense.hpp"

#include <cmath>
#include <limits>
#include <omp.h>

namespace actionet {

    namespace small_dense = utils_internal::small_dense;
    namespace numeric_policy = utils_internal::action_numeric_policy;

    namespace {
        // Cells per partial sum of the cross products. Fixed, so that the order of the
        // additions, and with it the result, does not depend on who computes the blocks.
        constexpr arma::uword kCellsPerBlock = 4096;
        constexpr arma::uword kCellsPerRegressionBlock = 1024;

        // Blocks on a new team, or inside a parallel region on this thread and, with share,
        // on idle threads of its team.
        template <class Body>
        void for_each_block(arma::uword n_blocks, const ExecutionPolicy& pol, bool share, Body&& body) {
            const auto n = static_cast<std::ptrdiff_t>(n_blocks);
            if (pol.resolved_threads(static_cast<int>(n_blocks)) > 1) {
                ExecutionPolicy block_pol = pol;
                block_pol.n_threads = pol.resolved_threads(static_cast<int>(n_blocks));
                parallel_for_safe(0, n, block_pol, Schedule::Static(), body);
            } else {
                share_blocks(n, share, body);
            }
        }

        // H = argmin |A - W H| over the simplex, one column (cell) at a time.
        // Same as runSimplexRegression(W, A, true, ...).
        void update_H(const arma::mat& A, const arma::mat& W, arma::mat& H, AAWorkspace& ws,
                      const ExecutionPolicy& pol, bool share) {
            constexpr double lambda2 = numeric_policy::simplex_l2_regularization;
            const arma::mat G = small_dense::gram(W, lambda2 * lambda2);
            const arma::uword n = A.n_cols, k = W.n_cols;
            const auto n_threads = static_cast<std::size_t>(std::max(omp_get_num_threads(), pol.resolved_threads()));
            if (ws.simplex.solvers.size() < n_threads) ws.simplex.solvers.resize(n_threads);
            for_each_block((n + kCellsPerRegressionBlock - 1) / kCellsPerRegressionBlock, pol, share, [&](std::ptrdiff_t block) {
                ActiveSetWorkspace& solver = ws.simplex.solvers[omp_get_thread_num()];
                const arma::uword begin = block * kCellsPerRegressionBlock;
                const arma::uword end = std::min(n, begin + kCellsPerRegressionBlock);
                for (arma::uword j = begin; j < end; j++)
                    activeSetS_arma(W, A.colptr(j), G, lambda2, numeric_policy::simplex_optimality_tolerance, solver, H.colptr(j));
                small_dense::clamp_and_normalize_columns(H.colptr(begin), k, end - begin, k);
            });
        }

        // With R = A - W H: ws.RHt = R * H', ws.HHt = H * H', and |R|^2. One pass over the cells;
        // R exists only one column at a time.
        double cross_products(const arma::mat& A, const arma::mat& W, const arma::mat& H, AAWorkspace& ws,
                              const ExecutionPolicy& pol, bool share) {
            const arma::uword n = A.n_cols, k = H.n_rows;
            const int dim = static_cast<int>(A.n_rows);
            const arma::uword n_blocks = (n + kCellsPerBlock - 1) / kCellsPerBlock;
            ws.RHt_blocks.zeros(A.n_rows, k, n_blocks);
            ws.HHt_blocks.zeros(k, k, n_blocks);
            ws.RSS_blocks.zeros(n_blocks);
            for_each_block(n_blocks, pol, share, [&](std::ptrdiff_t block) {
                arma::mat& RHt = ws.RHt_blocks.slice(block);
                arma::mat& HHt = ws.HHt_blocks.slice(block);
                arma::vec r(A.n_rows, arma::fill::none);
                const arma::uword end = std::min(n, (block + 1) * kCellsPerBlock);
                for (arma::uword j = block * kCellsPerBlock; j < end; j++) {
                    // Most of a cell's weights are 0.
                    const double* h = H.colptr(j);
                    std::copy_n(A.colptr(j), A.n_rows, r.memptr());
                    for (arma::uword i = 0; i < k; i++)
                        if (h[i] != 0.0) small_dense::axpy(dim, -h[i], W.colptr(i), 1, r.memptr(), 1, true);
                    for (arma::uword i = 0; i < k; i++) {
                        if (h[i] == 0.0) continue;
                        small_dense::axpy(dim, h[i], r.memptr(), 1, RHt.colptr(i), 1, true);
                        small_dense::axpy(static_cast<int>(i) + 1, h[i], h, 1, HHt.colptr(i), 1, true);
                    }
                    ws.RSS_blocks[block] += small_dense::dot(dim, r.memptr(), 1, r.memptr(), 1, true);
                }
            });
            ws.RHt.zeros(A.n_rows, k);
            ws.HHt.zeros(k, k);
            double RSS_sq = 0.0;
            for (arma::uword block = 0; block < n_blocks; block++) {
                ws.RHt += ws.RHt_blocks.slice(block);
                ws.HHt += ws.HHt_blocks.slice(block);
                RSS_sq += ws.RSS_blocks[block];
            }
            ws.HHt = arma::symmatu(ws.HHt);
            return RSS_sq;
        }

        // The cell with the largest residual |a_j - W h_j|.
        arma::uword worst_cell(const arma::mat& A, const arma::mat& W, const arma::mat& H, arma::vec& r) {
            const int dim = static_cast<int>(A.n_rows);
            arma::uword worst = 0;
            double worst_sq = -1.0;
            for (arma::uword j = 0; j < A.n_cols; j++) {
                std::copy_n(A.colptr(j), A.n_rows, r.memptr());
                for (arma::uword i = 0; i < W.n_cols; i++)
                    small_dense::axpy(dim, -H(i, j), W.colptr(i), 1, r.memptr(), 1, true);
                const double residual_sq = small_dense::dot(dim, r.memptr(), 1, r.memptr(), 1, true);
                if (residual_sq > worst_sq) {
                    worst_sq = residual_sq;
                    worst = j;
                }
            }
            return worst;
        }

        void keep_nonzeros(const arma::vec& dense, SparseColumn& out) {
            out.rows.clear();
            out.values.clear();
            for (arma::uword j = 0; j < dense.n_elem; j++) {
                if (dense[j] == 0.0) continue;
                out.rows.push_back(j);
                out.values.push_back(dense[j]);
            }
        }

        // AA of A from the archetypes in ws.W. Leaves H in ws.H and writes the columns of C
        // to C_out[0], ..., C_out[k - 1].
        void solve_aa(const arma::mat& A, int max_it, double tol, AAWorkspace& ws, SparseColumn* C_out,
                      const ExecutionPolicy& pol, bool share) {
            throw_if(max_it < 1, "Archetypal analysis: the maximum number of iterations must be at least 1, got ", max_it);
            throw_if(std::isnan(tol), "Archetypal analysis: the tolerance is NaN");
            const CancellationScope scope(effective_token(pol));

            const arma::uword n = A.n_cols;
            const arma::uword d = A.n_rows;
            const arma::uword k = ws.W.n_cols; // AA components
            const int dim = static_cast<int>(d);

            arma::mat& W = ws.W;
            arma::mat& H = ws.H;
            ws.b.set_size(d);
            ws.w_new.set_size(d);
            H.zeros(k, n);
            ws.c.set_size(n);
            for (arma::uword i = 0; i < k; i++) C_out[i] = SparseColumn();

            double old_RSS = 0;

            // A never changes inside the outer loop; compute the Frobenius norm once.
            const double A_norm = small_dense::frobenius_norm(A);
            const bool inline_kernel = small_dense::use_inline_kernel(d, n);

            // Each archetype's C problem changes little between iterations.
            double max_cell_norm_sq = 0;
            for (arma::uword j = 0; j < n; j++)
                max_cell_norm_sq = std::max(max_cell_norm_sq, small_dense::dot(dim, A.colptr(j), 1, A.colptr(j), 1, true));
            if (ws.screens.size() < k) ws.screens.resize(k);
            for (arma::uword i = 0; i < k; i++) ws.screens[i].reset(std::sqrt(max_cell_norm_sq));

            for (int it = 0; it < max_it; it++) {
                cancellation_point();
                update_H(A, W, H, ws, pol, share);

                // H is fixed while the archetypes move one by one, by -delta_i. The residual is then
                // R + sum_l delta_l h_l', and is needed only through its products with the rows of H.
                double RSS_sq = cross_products(A, W, H, ws, pol, share);
                ws.delta.zeros(d, k);
                for (arma::uword i = 0; i < k; i++) {
                    double* w = W.colptr(i);

                    const double norm_sq = ws.HHt(i, i);
                    if (norm_sq < numeric_policy::aa_singular_squared_norm) {
                        // singular
                        const arma::uword max_res_idx = worst_cell(A, W, H, ws.w_new);
                        ws.w_new = A.col(max_res_idx);
                        C_out[i].rows.assign(1, max_res_idx);
                        C_out[i].values.assign(1, 1.0);
                    } else {
                        // b = w + (current residual) h_i / |h_i|^2
                        std::copy_n(ws.RHt.colptr(i), d, ws.b.memptr());
                        small_dense::gemv(false, dim, static_cast<int>(i), 1.0, ws.delta.memptr(), dim,
                                          ws.HHt.colptr(i), 1.0, ws.b.memptr(), true);
                        for (arma::uword r = 0; r < d; r++) ws.b[r] = w[r] + ws.b[r] / norm_sq;

                        cancellation_point();
                        activeSet_arma(A, ws.b.memptr(), numeric_policy::simplex_l2_regularization,
                                       numeric_policy::simplex_optimality_tolerance, ws.c_solver, ws.c.memptr(),
                                       &ws.screens[i]);
                        small_dense::clamp_and_normalize_columns(ws.c.memptr(), n, 1, n);
                        keep_nonzeros(ws.c, C_out[i]);

                        // w_new = A * c
                        ws.w_new.zeros();
                        for (std::size_t q = 0; q < C_out[i].rows.size(); q++)
                            small_dense::axpy(dim, C_out[i].values[q], A.colptr(C_out[i].rows[q]), 1, ws.w_new.memptr(), 1,
                                              inline_kernel);
                    }
                    for (arma::uword r = 0; r < d; r++) ws.delta(r, i) = w[r] - ws.w_new[r];
                    std::copy_n(ws.w_new.memptr(), d, w);
                }
                RSS_sq += 2.0 * arma::accu(ws.delta % ws.RHt) + arma::accu((ws.delta.t() * ws.delta) % ws.HHt);
                double RSS = std::sqrt(std::max(0.0, RSS_sq));
                double delta_RSS = std::abs(RSS - old_RSS) / A_norm;
                old_RSS = RSS;

                // Relative changes are resolved to about epsilon. A smaller tolerance could only be
                // met when two rounded norms happen to be equal, so it means "run max_it
                // iterations", which may end early only if they would all repeat this one.
                if (tol < std::numeric_limits<double>::epsilon() ? ws.delta.is_zero() : delta_RSS < tol)
                    break;
            }

            for (arma::uword i = 0; i < k; i++)
                small_dense::clamp_and_normalize_columns(C_out[i].values.data(), C_out[i].values.size(), 1,
                                                         C_out[i].values.size());
            small_dense::clamp_and_normalize_columns(H);
        }
    } // namespace

    void run_aa_job(const AAJob& job, AAWorkspace& ws, const ExecutionPolicy& pol) {
        const arma::mat& A = job.S_r_dxn;
        const arma::uword k = job.init_cols.n_elem;
        throw_if(k == 0, "run_aa_job: no initial columns");
        throw_if(job.ldh < k, "run_aa_job: the leading dimension of H (", job.ldh, ") is smaller than k = ", k);

        ws.W = A.cols(job.init_cols);
        solve_aa(A, job.max_it, job.tol, ws, job.C_out, pol, job.share);
        for (arma::uword j = 0; j < A.n_cols; j++)
            std::copy_n(ws.H.colptr(j), k, job.H_out + j * job.ldh);
    }

    arma::field<arma::mat> runAA(const arma::mat &A, const arma::mat &W0, int max_it, double tol) {
        AAWorkspace ws;
        ws.W = W0;
        std::vector<SparseColumn> columns(W0.n_cols);
        solve_aa(A, max_it, tol, ws, columns.data(), ExecutionPolicy{}, false);
        arma::mat C(A.n_cols, W0.n_cols, arma::fill::zeros);
        for (arma::uword i = 0; i < C.n_cols; i++)
            for (std::size_t q = 0; q < columns[i].rows.size(); q++) C(columns[i].rows[q], i) = columns[i].values[q];

        arma::field<arma::mat> decomposition(2, 1);
        decomposition(0) = std::move(C);
        decomposition(1) = std::move(ws.H);

        return decomposition;
    }

} // namespace actionet
