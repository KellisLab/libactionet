// Successive projection algorithm (SPA)
#include "action/spa.hpp"
#include "core/checks.hpp"
#include "utils_internal/utils_action_numeric_policy.hpp"

namespace actionet {
    namespace numeric_policy = utils_internal::action_numeric_policy;

    ResSPA runSPA(const arma::mat& A, int k) {
        throw_if(k < 1, "runSPA: k must be at least 1, got ", k);
        throw_if(A.n_rows == 0 || A.n_cols == 0,
                 "runSPA: input matrix must be non-empty, got ", A.n_rows, " x ", A.n_cols);
        ResSPA res;

        int n = A.n_cols;
        arma::uvec K(k); // selected columns from A
        K.zeros();

        arma::rowvec normM = arma::sum(arma::square(A), 0);
        arma::rowvec normM1 = normM;

        arma::mat U(A.n_rows, k);

        arma::vec norm_trace = arma::zeros(k);
        int selected = 0; // Actual number of columns selected (may be < k on early break).
        for (int i = 1; i <= k; i++) {
            // Find the column with maximum norm. In case of having more than one column
            // with almost very small diff in norm, pick the one that originally had the
            // largest norm
            double a = arma::max(normM);
            norm_trace(i - 1) = a;

            arma::uvec b = arma::find(
                (a * arma::ones(1, n) - normM) / a
                <= numeric_policy::spa_relative_tie_tolerance);
            if (b.n_elem == 0) {
                break;
            }
            if (b.n_elem > 1) {
                arma::uword idx = arma::index_max(normM1(b));
                K(i - 1) = b(idx);
            }
            else {
                K(i - 1) = b(0);
            }

            // Pick column
            U.col(i - 1) = A.col(K(i - 1));

            // Orthogonalize with respect to current basis
            if (i > 1) {
                for (int j = 1; j <= i - 1; j++) {
                    U.col(i - 1) =
                        U.col(i - 1) - sum(U.col(j - 1) % U.col(i - 1)) * U.col(j - 1);
                }
            }
            double nm = arma::norm(U.col(i - 1), 2);
            if (nm > 0)
                U.col(i - 1) /= nm;

            // Update column norms
            arma::vec u = U.col(i - 1);
            if (i > 1) {
                for (int j = i - 1; 1 <= j; j--) {
                    u = u - arma::sum(U.col(j - 1) % u) * U.col(j - 1);
                }
            }
            normM = normM - arma::square(u.t() * A);
            normM.transform([](double val) { return (val < 0 ? 0 : val); });

            selected = i;
        }

        // Shrink outputs to the number of columns actually selected so downstream
        // consumers cannot silently index zero-initialised slots on early break.
        if (selected < k) {
            K.shed_rows(selected, k - 1);
            norm_trace.shed_rows(selected, k - 1);
        }

        res.selected_cols = K;
        res.column_norms = norm_trace;

        return res;
    }
} // namespace actionet
