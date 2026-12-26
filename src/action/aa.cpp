// Solves the standard Archetypal Analysis (AA) problem
#include "action/aa.hpp"
#include "action/simplex_regression.hpp"
#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "utils_internal/utils_active_set.hpp"
#include "utils_internal/utils_action_numeric_policy.hpp"
#include "utils_internal/utils_small_dense.hpp"

namespace actionet {

    namespace small_dense = utils_internal::small_dense;
    namespace numeric_policy = utils_internal::action_numeric_policy;

    namespace {
        // AA of A from the archetypes in ws.W. Leaves H in ws.H and writes C to
        // C_out (A.n_cols x ws.W.n_cols, leading dimension ldc).
        void solve_aa(const arma::mat& A, int max_it, double tol, AAWorkspace& ws, double* C_out, arma::uword ldc,
                      const ExecutionPolicy& pol) {
            const CancellationScope scope(effective_token(pol));

            const arma::uword n = A.n_cols;
            const arma::uword d = A.n_rows;
            const arma::uword k = ws.W.n_cols; // AA components
            const int sample_no = static_cast<int>(n);
            const int dim = static_cast<int>(d);

            arma::mat& W = ws.W;
            arma::mat& H = ws.H;
            arma::mat& R = ws.R;
            arma::vec& h = ws.h;
            ws.h.set_size(n);
            ws.b.set_size(d);
            ws.w_new.set_size(d);
            ws.delta.set_size(d);
            H.zeros(k, n);
            for (arma::uword i = 0; i < k; i++) std::fill_n(C_out + i * ldc, n, 0.0);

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
            if (ws.simplex.solvers.empty()) ws.simplex.solvers.resize(1);

            for (int it = 0; it < max_it; it++) {
                cancellation_point();
                runSimplexRegression(W, A, true, pol, ws.simplex, H);

                small_dense::residual_product(A, W, H, R);
                for (arma::uword i = 0; i < k; i++) {
                    double* w = W.colptr(i);
                    double* c = C_out + i * ldc;

                    // The kernels need row i of H contiguous: a strided sum is vectorized
                    // differently, which changes its rounding.
                    const double* H_values = H.memptr() + i;
                    for (arma::uword j = 0; j < n; j++) h[j] = H_values[j * k];

                    double norm_sq = small_dense::dot(sample_no, h.memptr(), 1, h.memptr(), 1, true);
                    if (norm_sq < numeric_policy::aa_singular_squared_norm) {
                        // singular
                        const arma::uword max_res_idx =
                            arma::index_max(arma::rowvec(arma::sum(arma::square(R), 0)));
                        W.col(i) = A.col(max_res_idx);
                        std::fill_n(c, n, 0.0);
                        c[max_res_idx] = 1;
                    } else {
                        std::copy_n(w, d, ws.b.memptr());
                        small_dense::gemv(
                            false, dim, sample_no, 1.0 / norm_sq, R.memptr(), dim,
                            h.memptr(), 1.0, ws.b.memptr(), inline_kernel);

                        cancellation_point();
                        activeSet_arma(A, ws.b.memptr(), numeric_policy::simplex_l2_regularization,
                                       numeric_policy::simplex_optimality_tolerance, ws.simplex.solvers[0], c,
                                       &ws.screens[i]);
                        small_dense::clamp_and_normalize_columns(c, n, 1, n);

                        // w_new = A * c, where few entries of c are nonzero
                        ws.w_new.zeros();
                        for (arma::uword j = 0; j < n; j++)
                            if (c[j] != 0.0) small_dense::axpy(dim, c[j], A.colptr(j), 1, ws.w_new.memptr(), 1, inline_kernel);
                        for (arma::uword r = 0; r < d; r++) ws.delta[r] = w[r] - ws.w_new[r];

                        // Rank-1 update: R += delta*h
                        small_dense::rank_one_update(
                            dim, sample_no, 1.0, ws.delta.memptr(), h.memptr(),
                            R.memptr(), dim, inline_kernel);

                        std::copy_n(ws.w_new.memptr(), d, w);
                    }
                }
                double RSS = small_dense::frobenius_norm(R);
                double delta_RSS = std::abs(RSS - old_RSS) / A_norm;
                old_RSS = RSS;

                if (delta_RSS < tol)
                    break;
            }

            small_dense::clamp_and_normalize_columns(C_out, n, k, ldc);
            small_dense::clamp_and_normalize_columns(H);
        }
    } // namespace

    void run_aa_job(const AAJob& job, AAWorkspace& ws, const ExecutionPolicy& pol) {
        const arma::mat& A = job.S_r_dxn;
        const arma::uword k = job.init_cols.n_elem;
        throw_if(k == 0, "run_aa_job: no initial columns");
        throw_if(job.ldc < A.n_cols || job.ldh < k, "run_aa_job: leading dimensions (", job.ldc, ", ", job.ldh,
                 ") are smaller than the output (", A.n_cols, " cells, k = ", k, ")");

        ws.W = A.cols(job.init_cols);
        solve_aa(A, job.max_it, job.tol, ws, job.C_out, job.ldc, pol);
        for (arma::uword j = 0; j < A.n_cols; j++)
            std::copy_n(ws.H.colptr(j), k, job.H_out + j * job.ldh);
    }

    arma::field<arma::mat> runAA(const arma::mat &A, const arma::mat &W0, int max_it, double tol) {
        AAWorkspace ws;
        ws.W = W0;
        arma::mat C(A.n_cols, W0.n_cols, arma::fill::none);
        solve_aa(A, max_it, tol, ws, C.memptr(), C.n_rows, ExecutionPolicy{});

        arma::field<arma::mat> decomposition(2, 1);
        decomposition(0) = std::move(C);
        decomposition(1) = std::move(ws.H);

        return decomposition;
    }

} // namespace actionet
