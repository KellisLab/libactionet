#include "utils_internal/utils_decomp.hpp"
#include "aarand/aarand.hpp"
#include "blas_deps.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace actionet {

namespace {

// CholeskyQR2 is accurate while cond(Y) stays well below eps^(-1/2) (about 6.7e7).
constexpr double kCholeskyQrMinRcond = 1e-7;

// Y <- Y R^-1 with R upper triangular, in place.
void right_solve_upper(arma::mat& Y, const arma::mat& R) {
    constexpr arma::uword int_max = static_cast<arma::uword>(std::numeric_limits<int>::max());
    if (Y.n_rows > int_max) {
        throw std::overflow_error("orthonormalize: more than INT_MAX rows");
    }
    cblas_dtrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                static_cast<int>(Y.n_rows), static_cast<int>(Y.n_cols), 1.0,
                R.memptr(), static_cast<int>(R.n_rows), Y.memptr(), static_cast<int>(Y.n_rows));
}

// One CholeskyQR pass. False (Y untouched) when Y'Y is not numerically positive definite
// or R is too ill-conditioned for the second pass to repair the orthogonality.
bool cholesky_qr_pass(arma::mat& Y, bool check_condition) {
    arma::mat R;
    if (!arma::chol(R, arma::mat(Y.t() * Y))) {
        return false;
    }
    if (check_condition && !(arma::rcond(arma::trimatu(R)) >= kCholeskyQrMinRcond)) {
        return false;
    }
    right_solve_upper(Y, R);
    return true;
}

} // namespace

bool orthonormalize(arma::mat& Y) {
    if (Y.n_cols > Y.n_rows) {
        throw std::invalid_argument("orthonormalize: more columns than rows");
    }
    if (Y.n_cols == 0) {
        return false;
    }
    if (cholesky_qr_pass(Y, true) && cholesky_qr_pass(Y, false)) {
        return false;
    }

    arma::mat Q, R;
    if (!arma::qr_econ(Q, R, Y)) {
        throw std::runtime_error("orthonormalize: QR factorization failed");
    }
    for (arma::uword i = 0; i < Q.n_cols; ++i) {
        if (R(i, i) < 0.0) {
            Q.col(i) *= -1.0;
        }
    }
    Y = std::move(Q);
    return true;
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

double max_column_norm(const arma::mat& X) {
    double out = 0.0;
    for (arma::uword j = 0; j < X.n_cols; ++j) {
        out = std::max(out, arma::norm(X.col(j), 2));
    }
    return out;
}

arma::mat orthonormal_basis(const arma::mat& X, double ref_norm, double rel_tol) {
    if (X.n_rows == 0 || X.n_cols == 0) {
        return arma::mat(X.n_rows, 0);
    }

    arma::mat U, V;
    arma::vec s;
    if (!arma::svd_econ(U, s, V, X, "left")) {
        throw std::runtime_error("orthonormal_basis: SVD failed");
    }
    if (s.n_elem == 0) {
        return arma::mat(X.n_rows, 0);
    }
    const arma::uword rank = count_above(s, rel_tol * std::max(ref_norm, s(0)));
    if (rank == 0) {
        return arma::mat(X.n_rows, 0);
    }
    return U.cols(0, rank - 1);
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

void orient_SVD(arma::field<arma::mat>& SVD_res) {
    orient_svd(SVD_res(0), SVD_res(2));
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

void clamp_halko_dim(arma::uword rows, arma::uword cols, int& dim) {
    const arma::uword mn_min = std::min(rows, cols);
    if (dim < 1) {
        dim = 1;
    }
    if (static_cast<arma::uword>(dim) + 2 > mn_min) {
        dim = static_cast<int>(mn_min) - 2;
    }
    if (dim < 1) {
        dim = 1;
    }
}

} // namespace actionet
