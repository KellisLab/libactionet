#include "utils_internal/utils_decomp.hpp"
#include "aarand/aarand.hpp"
#include "kernels/dense_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace actionet {

namespace {

// CholeskyQR2 is accurate while cond(Y) stays well below eps^(-1/2) (about 6.7e7).
constexpr double kCholeskyQrMinRcond = 1e-7;

// Pure C++ upper Cholesky R' R = G on a tiny l x l symmetric matrix G (reads upper triangle).
bool cholesky_upper_small(const arma::mat& G, arma::mat& R) {
    const arma::uword l = G.n_rows;
    R.zeros(l, l);
    for (arma::uword j = 0; j < l; ++j) {
        double* rj = R.colptr(j);
        for (arma::uword i = 0; i < j; ++i) {
            const double* ri = R.colptr(i);
            double s = G(i, j);
            for (arma::uword k = 0; k < i; ++k) {
                s -= ri[k] * rj[k];
            }
            rj[i] = s / ri[i];
        }
        double d = G(j, j);
        for (arma::uword k = 0; k < j; ++k) {
            d -= rj[k] * rj[k];
        }
        if (!(d > 0.0) || !std::isfinite(d)) {
            return false;
        }
        rj[j] = std::sqrt(d);
    }
    return true;
}

// Pure C++ 1-norm reciprocal condition number of an l x l upper triangular matrix R.
// Exact 1 / (||R||_1 * ||R^-1||_1), scaled by ||R||_1 to avoid overflow/underflow.
double rcond_upper_small(const arma::mat& R) {
    const arma::uword l = R.n_rows;
    if (l != R.n_cols) {
        throw std::invalid_argument("right_solve_triangular: R must be square");
    }
    if (l == 0) {
        return 1.0;
    }
    double norm1 = 0.0;
    for (arma::uword j = 0; j < l; ++j) {
        double col_sum = 0.0;
        for (arma::uword i = 0; i <= j; ++i) {
            const double v = R(i, j);
            if (!std::isfinite(v)) return 0.0;
            col_sum += std::abs(v);
        }
        norm1 = std::max(norm1, col_sum);
        if (R(j, j) == 0.0) return 0.0;
    }
    if (!(norm1 > 0.0) || !std::isfinite(norm1)) return 0.0;

    std::vector<double> x(l);
    double inv_norm1 = 0.0;
    for (arma::uword j = 0; j < l; ++j) {
        const double djj = R(j, j) / norm1;
        if (djj == 0.0) return 0.0;
        x[j] = 1.0 / djj;
        if (!std::isfinite(x[j])) return 0.0;
        double col_sum = std::abs(x[j]);
        for (arma::uword ii = j; ii > 0; --ii) {
            const arma::uword i = ii - 1;
            double s = 0.0;
            for (arma::uword k = i + 1; k <= j; ++k) {
                s += (R(i, k) / norm1) * x[k];
            }
            const double dii = R(i, i) / norm1;
            if (dii == 0.0) return 0.0;
            x[i] = -s / dii;
            if (!std::isfinite(x[i])) return 0.0;
            col_sum += std::abs(x[i]);
        }
        inv_norm1 = std::max(inv_norm1, col_sum);
        if (!std::isfinite(inv_norm1)) return 0.0;
    }
    return inv_norm1 > 0.0 ? (1.0 / inv_norm1) : 0.0;
}

// Pure C++ product of two small l x l upper triangular matrices A * B (zero BLAS calls).
arma::mat mul_upper_small(const arma::mat& A, const arma::mat& B) {
    const arma::uword l = A.n_rows;
    arma::mat C(l, l, arma::fill::zeros);
    for (arma::uword j = 0; j < l; ++j) {
        for (arma::uword i = 0; i <= j; ++i) {
            double s = 0.0;
            for (arma::uword k = i; k <= j; ++k) {
                s += A(i, k) * B(k, j);
            }
            C(i, j) = s;
        }
    }
    return C;
}

// One CholeskyQR pass on Engine::Blas. False (Y untouched) when Y'Y is not numerically
// positive definite or R is too ill-conditioned for the second pass to repair orthogonality.
bool cholesky_qr_pass_blas(arma::mat& Y, bool check_condition, arma::mat& R_out) {
    if (!arma::chol(R_out, arma::mat(Y.t() * Y))) {
        return false;
    }
    if (check_condition && !(arma::rcond(arma::trimatu(R_out)) >= kCholeskyQrMinRcond)) {
        return false;
    }
    kernels::right_solve_upper(Y, R_out, kernels::Engine::Blas);
    return true;
}

// One CholeskyQR pass on Engine::Team (zero BLAS/LAPACK calls).
bool cholesky_qr_pass_team(arma::mat& Y, bool check_condition, const ExecutionPolicy& pol, arma::mat& R_out) {
    arma::mat G(Y.n_cols, Y.n_cols, arma::fill::none);
    kernels::gram_cross(Y, Y, G.memptr(), kernels::Engine::Team, pol);
    if (!cholesky_upper_small(G, R_out)) {
        return false;
    }
    if (check_condition && !(rcond_upper_small(R_out) >= kCholeskyQrMinRcond)) {
        return false;
    }
    kernels::right_solve_upper(Y, R_out, kernels::Engine::Team, pol);
    return true;
}

// Complete any zeroed dependent columns of Y (identified by R_gs(j, j) == 0) with deterministic
// unit vectors orthogonal to all other columns of Y. Leaves Y * R_gs unchanged since row j of
// R_gs is zero whenever column j of Y was zeroed by gram_schmidt.
void complete_zero_columns_team(arma::mat& Y, const arma::mat& R_gs, const ExecutionPolicy& pol) {
    const arma::uword m = Y.n_rows;
    const arma::uword l = Y.n_cols;
    const auto n_rows = static_cast<std::int64_t>(m);
    arma::vec v(m);
    arma::vec t(l);
    arma::uword row_cursor = 0;

    for (arma::uword j = 0; j < l; ++j) {
        if (R_gs(j, j) != 0.0) continue;

        arma::uword best_row = row_cursor;
        double best_proj = std::numeric_limits<double>::infinity();
        for (arma::uword step = 0; step < m; ++step) {
            const arma::uword r = (row_cursor + step) % m;
            double p = 0.0;
            for (arma::uword c = 0; c < l; ++c) {
                const double yc = Y(r, c);
                p += yc * yc;
            }
            if (p < best_proj) {
                best_proj = p;
                best_row = r;
                if (p <= 0.5) break;
            }
        }
        row_cursor = (best_row + 1) % m;

        v.zeros();
        v(best_row) = 1.0;
        double norm = 1.0;
        for (int pass = 0; pass < 3; ++pass) {
            const double prev = norm;
            norm = kernels::project_out(Y, v.memptr(), t.memptr(), kernels::Engine::Team, pol);
            if (pass >= 1 && norm > 0.5 * prev) break;
        }
        if (!(norm > 0.0)) {
            throw std::runtime_error("orthonormalize: failed to complete orthonormal basis");
        }
        kernels::divided_copy(v.memptr(), n_rows, norm, Y.colptr(j), kernels::Engine::Team, pol);
    }
}

} // namespace

bool right_solve_triangular(arma::mat& Z, const arma::mat& R, kernels::Engine engine, const ExecutionPolicy& pol) {
    if (R.n_rows != R.n_cols) {
        throw std::invalid_argument("right_solve_triangular: R must be square");
    }
    if (Z.n_cols != R.n_rows) {
        throw std::invalid_argument("right_solve_triangular: Z.n_cols must match R.n_rows");
    }
    if (Z.n_cols == 0) {
        return true;
    }
    const double rcond = engine == kernels::Engine::Blas ? arma::rcond(arma::trimatu(R)) : rcond_upper_small(R);
    if (!(rcond >= kCholeskyQrMinRcond)) {
        return false;
    }
    kernels::right_solve_upper(Z, R, engine, pol);
    return true;
}

bool right_solve_triangular(arma::mat& Z, const arma::mat& R) {
    return right_solve_triangular(Z, R, kernels::Engine::Blas, {});
}

bool orthonormalize(arma::mat& Y, kernels::Engine engine, const ExecutionPolicy& pol, arma::mat* R_out) {
    if (Y.n_cols > Y.n_rows) {
        throw std::invalid_argument("orthonormalize: more columns than rows");
    }
    if (!Y.is_finite()) {
        throw std::runtime_error("orthonormalize: input contains NaN or Inf");
    }
    if (Y.n_cols == 0) {
        if (R_out != nullptr) R_out->set_size(0, 0);
        return false;
    }

    if (engine == kernels::Engine::Blas) {
        arma::mat R1, R2;
        const bool pass1_ok = cholesky_qr_pass_blas(Y, true, R1);
        if (pass1_ok && cholesky_qr_pass_blas(Y, false, R2)) {
            if (R_out != nullptr) {
                *R_out = arma::trimatu(R2 * R1);
            }
            return false;
        }

        arma::mat Q, R_qr;
        if (!arma::qr_econ(Q, R_qr, Y)) {
            throw std::runtime_error("orthonormalize: QR factorization failed");
        }
        for (arma::uword i = 0; i < Q.n_cols; ++i) {
            if (R_qr(i, i) < 0.0) {
                Q.col(i) *= -1.0;
                if (R_out != nullptr) {
                    R_qr.row(i) *= -1.0;
                }
            }
        }
        Y = std::move(Q);
        if (R_out != nullptr) {
            *R_out = pass1_ok ? arma::mat(arma::trimatu(R_qr * R1)) : arma::mat(arma::trimatu(R_qr));
        }
        return true;
    }

    arma::mat R1, R2;
    const bool pass1_ok = cholesky_qr_pass_team(Y, true, pol, R1);
    if (pass1_ok && cholesky_qr_pass_team(Y, false, pol, R2)) {
        if (R_out != nullptr) {
            *R_out = mul_upper_small(R2, R1);
        }
        return false;
    }

    arma::mat R_gs = gram_schmidt(Y, pol);
    complete_zero_columns_team(Y, R_gs, pol);
    if (R_out != nullptr) {
        *R_out = pass1_ok ? mul_upper_small(R_gs, R1) : std::move(R_gs);
    }
    return true;
}

bool orthonormalize(arma::mat& Y) {
    return orthonormalize(Y, kernels::Engine::Blas, {}, nullptr);
}

namespace {

// Classical Gram-Schmidt; returns false instead of zeroing when a residual is below the
// absolute threshold 1e-4 or at most `min_norm`.
bool gram_schmidt_checked(arma::mat& A, double min_norm) {
    for (arma::uword i = 0; i < A.n_cols; ++i) {
        for (arma::uword j = 0; j < i; ++j) {
            double r = arma::dot(A.col(i), A.col(j));
            A.col(i) -= r * A.col(j);
        }

        double col_norm = arma::norm(A.col(i), 2);

        if (col_norm < 1E-4 || col_norm <= min_norm) {
            return false;
        }
        A.col(i) /= col_norm;
    }
    return true;
}

arma::uword count_above(const arma::vec& s, double threshold) {
    arma::uword rank = 0;
    while (rank < s.n_elem && s(rank) > threshold) {
        ++rank;
    }
    return rank;
}

void svd_factor(const arma::mat& X, double threshold, arma::mat& Q, arma::mat& R) {
    Q.zeros(X.n_rows, X.n_cols);
    R.zeros(X.n_cols, X.n_cols);

    arma::mat U, V;
    arma::vec s;
    if (!arma::svd_econ(U, s, V, X)) {
        throw std::runtime_error("orthonormal_factor: SVD fallback failed");
    }
    const arma::uword rank = count_above(s, threshold);
    if (rank == 0) {
        return;
    }
    Q.cols(0, rank - 1) = U.cols(0, rank - 1);
    R.rows(0, rank - 1) = arma::diagmat(s.head(rank)) * V.cols(0, rank - 1).t();
}

} // namespace

arma::mat gram_schmidt(arma::mat& Y, const ExecutionPolicy& pol) {
    constexpr double kDependent = 1e-14;
    const arma::uword n = Y.n_cols;
    const auto n_rows = static_cast<std::int64_t>(Y.n_rows);
    arma::mat R(n, n, arma::fill::zeros);
    arma::vec t(n);
    for (arma::uword j = 0; j < n; ++j) {
        double* y = Y.colptr(j);
        double start = kernels::norm2(y, n_rows, kernels::Engine::Team, pol);
        if (start == 0.0) {
            Y.col(j).zeros();
            continue;
        }

        // Pre-scale extreme columns (subnormals or near-overflow) to O(1) so inner products
        // and norms neither lose subnormal precision nor overflow DBL_MAX.
        double col_scale = 1.0;
        if (!(start > 1e-100 && start < 1e100)) {
            double max_abs = 0.0;
            bool finite = true;
            for (arma::uword i = 0; i < Y.n_rows; ++i) {
                if (!std::isfinite(y[i])) {
                    finite = false;
                    break;
                }
                max_abs = std::max(max_abs, std::abs(y[i]));
            }
            if (finite && max_abs > 0.0) {
                col_scale = max_abs;
                for (arma::uword i = 0; i < Y.n_rows; ++i) y[i] /= col_scale;
                start = kernels::norm2(y, n_rows, kernels::Engine::Team, pol);
            }
        }

        double norm = start;
        if (j > 0) {
            const kernels::ColumnMajor before(Y.memptr(), n_rows, static_cast<std::int64_t>(j));
            // Two passes are enough unless the second one still removes much of the column.
            for (int pass = 0; pass < 4 && norm > kDependent * start; ++pass) {
                const double previous = norm;
                norm = kernels::project_out(before, y, t.memptr(), kernels::Engine::Team, pol);
                for (arma::uword i = 0; i < j; ++i) R(i, j) += t(i);
                if (pass > 0 && norm > 0.5 * previous) break;
            }
        }
        if (col_scale != 1.0) {
            for (arma::uword i = 0; i < j; ++i) R(i, j) *= col_scale;
        }
        if (!(norm > kDependent * start)) {
            Y.col(j).zeros();
            continue;
        }
        R(j, j) = col_scale * norm;
        kernels::divided_copy(y, n_rows, norm, y, kernels::Engine::Team, pol);
    }
    return R;
}

double max_column_norm(const arma::mat& X, const ExecutionPolicy& pol) {
    double out = 0.0;
    const auto n_rows = static_cast<std::int64_t>(X.n_rows);
    for (arma::uword j = 0; j < X.n_cols; ++j) {
        out = std::max(out, kernels::norm2(X.colptr(j), n_rows, kernels::Engine::Team, pol));
    }
    return out;
}

arma::mat orthonormal_basis(const arma::mat& X, double ref_norm, double rel_tol, const ExecutionPolicy& pol) {
    if (X.n_rows == 0 || X.n_cols == 0) {
        return arma::mat(X.n_rows, 0);
    }

    if (!X.is_finite()) {
        throw std::runtime_error("orthonormal_basis: input contains NaN or Inf");
    }
    const double scale = arma::abs(X).max();
    if (scale == 0.0) {
        return arma::mat(X.n_rows, 0);
    }
    // X = scale * Q_raw; Q_raw = Q R; R = U diag(s) V', so the left singular vectors of X are Q U.
    arma::mat Q = divide_by_scale(X, scale);
    const double scaled_ref = ref_norm / scale;
    const arma::mat R = gram_schmidt(Q, pol);
    arma::mat U, V;
    arma::vec s;
    if (!svd_small(R, U, s, V, pol)) {
        throw std::runtime_error("orthonormal_basis: small SVD failed");
    }
    const double threshold = (s.is_empty() || rel_tol <= 0.0) ? 0.0 : rel_tol * std::max(scaled_ref, s(0));
    const arma::uword rank = s.is_empty() ? 0 : count_above(s, threshold);
    arma::mat basis(X.n_rows, rank, arma::fill::none);
    if (rank > 0) {
        const kernels::ColumnMajor U_kept(U.memptr(), static_cast<std::int64_t>(U.n_rows),
                                          static_cast<std::int64_t>(rank));
        kernels::gemm_small(Q, U_kept, basis.memptr(), kernels::Engine::Team, pol);
    }
    return basis;
}

void orthonormal_factor(const arma::mat& X, double ref_norm, bool prefer_gram_schmidt,
                        arma::mat& Q, arma::mat& R, double rel_tol) {
    const arma::uword c = X.n_cols;
    if (c == 0) {
        Q.set_size(X.n_rows, 0);
        R.set_size(0, 0);
        return;
    }
    if (ref_norm <= 0.0) {
        ref_norm = max_column_norm(X);
    }
    const double threshold = rel_tol * ref_norm;

    if (prefer_gram_schmidt) {
        Q = X;
        if (gram_schmidt_checked(Q, threshold)) {
            R = Q.t() * X;
            return;
        }
    } else if (arma::qr_econ(Q, R, X) && Q.n_cols == c) {
        bool full_rank = true;
        for (arma::uword i = 0; i < c; ++i) {
            if (std::abs(R(i, i)) <= threshold) {
                full_rank = false;
                break;
            }
        }
        if (full_rank) {
            return;
        }
    }

    svd_factor(X, threshold, Q, R);
}

void fill_standard_normal(double* v, arma::uword n, std::mt19937_64& engine) {
    if (n == 0) {
        return;
    }
    for (arma::uword i = 0; i + 1 < n; i += 2) {
        auto paired = aarand::standard_normal(engine);
        v[i] = paired.first;
        v[i + 1] = paired.second;
    }
    v[n - 1] = aarand::standard_normal(engine).first;
}

arma::mat randNorm(arma::uword l, arma::uword m, std::uint64_t seed) {
    std::mt19937_64 engine(seed);
    arma::mat R(l, m, arma::fill::none);
    fill_standard_normal(R.memptr(), R.n_elem, engine);
    return R;
}

void orient_svd(arma::mat& U, arma::mat& V) {
    const arma::uword dim = std::min(U.n_cols, V.n_cols);
    for (arma::uword i = 0; i < dim; i++) {
        double n_up = 0, n_un = 0, n_vp = 0, n_vn = 0;
        for (arma::uword r = 0; r < U.n_rows; r++) {
            double val = U(r, i);
            if (val > 0) n_up += val * val;
            else         n_un += val * val;
        }
        for (arma::uword r = 0; r < V.n_rows; r++) {
            double val = V(r, i);
            if (val > 0) n_vp += val * val;
            else         n_vn += val * val;
        }
        if (std::sqrt(n_up) * std::sqrt(n_vp) < std::sqrt(n_un) * std::sqrt(n_vn)) {
            U.col(i) *= -1;
            V.col(i) *= -1;
        }
    }
}

void orient_columns(arma::mat& U) {
    for (arma::uword i = 0; i < U.n_cols; ++i) {
        double balance = 0.0;
        for (arma::uword r = 0; r < U.n_rows; ++r) {
            const double val = U(r, i);
            balance += val > 0.0 ? val * val : -val * val;
        }
        if (balance < 0.0) U.col(i) *= -1.0;
    }
}

void check_svd_axis_dimensions(arma::uword rows, arma::uword cols, const char* label) {
    constexpr arma::uword INT_MAX_UW = static_cast<arma::uword>(std::numeric_limits<int>::max());
    if (rows <= INT_MAX_UW && cols <= INT_MAX_UW) {
        return;
    }

    std::ostringstream msg;
    msg << label << ": matrix dimension exceeds INT_MAX "
        << "(rows=" << rows << ", cols=" << cols
        << ", INT_MAX=" << INT_MAX_UW << "). "
        << "Per-axis dimensions above INT_MAX (~2.1B) are not yet supported "
           "by any SVD algorithm.";
    throw std::overflow_error(msg.str());
}

} // namespace actionet
