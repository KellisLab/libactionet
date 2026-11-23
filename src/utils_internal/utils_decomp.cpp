#include "utils_internal/utils_decomp.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace actionet {

void gram_schmidt(arma::mat &A) {
    for (arma::uword i = 0; i < A.n_cols; ++i) {
        for (arma::uword j = 0; j < i; ++j) {
            double r = arma::dot(A.col(i), A.col(j));
            A.col(i) -= r * A.col(j);
        }

        double col_norm = arma::norm(A.col(i), 2);

        if (col_norm < 1E-4) {
            for (arma::uword k = i; k < A.n_cols; ++k)
                A.col(k).zeros();

            return;
        }
        A.col(i) /= col_norm;
    }
}

namespace {

// Same arithmetic as gram_schmidt(); returns false instead of zeroing when a residual is
// below the absolute gram_schmidt threshold or at most `min_norm`.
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

arma::mat randNorm(int l, int m, int seed) {
    std::default_random_engine gen(seed);
    std::normal_distribution<double> normDist(0.0, 1.0);

    arma::mat R(l, m);
    for (int j = 0; j < m; j++) {
        for (int i = 0; i < l; i++) {
            R(i, j) = normDist(gen);
        }
    }
    return R;
}

void orient_SVD(arma::field<arma::mat>& SVD_res) {
    arma::mat& U = SVD_res(0);
    arma::mat& V = SVD_res(2);
    int dim = static_cast<int>(arma::vec(SVD_res(1)).n_elem);

    for (int i = 0; i < dim; i++) {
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
