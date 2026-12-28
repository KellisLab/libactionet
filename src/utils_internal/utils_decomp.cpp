#include "utils_internal/utils_decomp.hpp"
#include "aarand/aarand.hpp"
#include "blas_deps.hpp"
#include "kernels/dense_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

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

bool right_solve_triangular(arma::mat& Z, const arma::mat& R) {
    if (!(arma::rcond(arma::trimatu(R)) >= kCholeskyQrMinRcond)) {
        return false;
    }
    right_solve_upper(Z, R);
    return true;
}

bool orthonormalize(arma::mat& Y) {
    if (Y.n_cols > Y.n_rows) {
        throw std::invalid_argument("orthonormalize: more columns than rows");
    }
    if (!Y.is_finite()) {
        throw std::runtime_error("orthonormalize: input contains NaN or Inf");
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

bool svd_small(const arma::mat& A, arma::mat& U, arma::vec& s, arma::mat& V) {
    if (A.n_rows != A.n_cols) {
        throw std::invalid_argument("svd_small: the matrix must be square");
    }
    if (!A.is_finite()) {
        return false;
    }
    const arma::uword n = A.n_cols;
    const double scale = n == 0 ? 0.0 : arma::abs(A).max();
    U = scale > 0.0 ? arma::mat(A / scale) : A;  // so that squares neither over- nor underflow
    V.eye(n, n);
    s.zeros(n);

    // Rotate pairs of columns of U = A V until all are orthogonal.
    const auto dot = [n](const double* x, const double* y) {
        double sum = 0.0;
        #pragma omp simd reduction(+ : sum)
        for (arma::uword i = 0; i < n; ++i) sum += x[i] * y[i];
        return sum;
    };
    const auto rotate = [n](double* x, double* y, double c, double d) {
        #pragma omp simd
        for (arma::uword i = 0; i < n; ++i) {
            const double t = x[i];
            x[i] = c * t - d * y[i];
            y[i] = d * t + c * y[i];
        }
    };
    constexpr double eps = std::numeric_limits<double>::epsilon();
    const double tol = eps * std::sqrt(static_cast<double>(n));
    // A column this short is the rounding error of a zero singular value. Its angle to the other
    // columns is noise, so it is not rotated, and no singular vector is taken from it.
    const double zero = eps * static_cast<double>(n) * std::sqrt(arma::accu(arma::square(U)));
    constexpr int kMaxSweeps = 60;  // about 6 to 10 are needed
    bool converged = false;
    std::vector<double> squares(n);  // squared column norms, updated by the rotations of a sweep
    for (int sweep = 0; sweep < kMaxSweeps && !converged; ++sweep) {
        converged = true;
        for (arma::uword j = 0; j < n; ++j) squares[j] = dot(U.colptr(j), U.colptr(j));
        for (arma::uword p = 0; p + 1 < n; ++p) {
            for (arma::uword q = p + 1; q < n; ++q) {
                double* up = U.colptr(p);
                double* uq = U.colptr(q);
                const double pp = squares[p], qq = squares[q], pq = dot(up, uq);
                if (std::min(pp, qq) <= zero * zero || std::abs(pq) <= tol * std::sqrt(pp * qq)) continue;
                converged = false;
                const double zeta = (qq - pp) / (2.0 * pq);
                const double t = std::copysign(1.0, zeta) / (std::abs(zeta) + std::hypot(1.0, zeta));
                const double c = 1.0 / std::hypot(1.0, t);
                rotate(up, uq, c, c * t);
                rotate(V.colptr(p), V.colptr(q), c, c * t);
                // Cancellation spoils the smaller one if it shrinks a lot: compute it again.
                const double next_p = pp - t * pq, next_q = qq + t * pq;
                squares[p] = next_p > 0.1 * pp ? next_p : dot(up, up);
                squares[q] = next_q > 0.1 * qq ? next_q : dot(uq, uq);
            }
        }
    }
    if (!converged) {
        throw std::runtime_error("svd_small: no convergence");
    }

    arma::vec norms(n);
    for (arma::uword j = 0; j < n; ++j) norms(j) = std::sqrt(dot(U.colptr(j), U.colptr(j)));
    std::vector<arma::uword> order(n);
    std::iota(order.begin(), order.end(), arma::uword{0});
    std::stable_sort(order.begin(), order.end(), [&](arma::uword a, arma::uword b) { return norms(a) > norms(b); });

    const arma::mat columns = U, right = V;
    U.zeros();
    for (arma::uword j = 0; j < n; ++j) {
        const arma::uword from = order[j];
        V.col(j) = right.col(from);
        s(j) = scale * norms(from);
        if (norms(from) > zero) {
            U.col(j) = columns.col(from) / norms(from);
            continue;
        }
        // Complete U with the unit vector that is farthest from its columns.
        const arma::vec residual = 1.0 - arma::sum(arma::square(U), 1);
        arma::vec e(n, arma::fill::zeros);
        e(residual.index_max()) = 1.0;
        for (int pass = 0; pass < 2; ++pass) {
            for (arma::uword i = 0; i < j; ++i) e -= dot(U.colptr(i), e.memptr()) * U.col(i);
        }
        U.col(j) = e / std::sqrt(dot(e.memptr(), e.memptr()));
    }
    return true;
}

namespace {

// c and s with c f + s g = r and c g - s f = 0.
struct Givens {
    double c = 1.0, s = 0.0, r = 0.0;

    Givens(double f, double g) {
        const double squares = f * f + g * g;
        r = squares > 1e-280 ? std::sqrt(squares) : std::hypot(f, g);
        if (r > 0.0) {
            c = f / r;
            s = g / r;
        }
    }
};

// Smaller singular value of [f g; 0 h].
double smallest_singular_value(double f, double g, double h) {
    const double sum = std::hypot(f + h, g), difference = std::hypot(f - h, g);
    const double largest = 0.5 * (sum + difference);
    return largest > 0.0 ? std::abs(f) / largest * std::abs(h) : 0.0;
}

} // namespace

bool svd_lanczos(const arma::mat& B, arma::uword kept, arma::mat& U, arma::vec& s, arma::mat& V) {
    if (B.n_rows != B.n_cols || B.is_empty() || kept >= B.n_cols) {
        throw std::invalid_argument("svd_lanczos: the matrix must be square with more than `kept` columns");
    }
    const auto n = static_cast<std::int64_t>(B.n_cols);
    const auto k = static_cast<std::int64_t>(kept);

    // d: diagonal, e: superdiagonal, z: the entries of column k above the diagonal.
    std::vector<double> d(B.n_cols), e(B.n_cols, 0.0), z(kept);
    double scale = 0.0;
    bool finite = true;
    const auto read = [&](std::int64_t i, std::int64_t j) {
        const double x = B(static_cast<arma::uword>(i), static_cast<arma::uword>(j));
        finite = finite && std::isfinite(x);
        scale = std::max(scale, std::abs(x));
        return x;
    };
    for (std::int64_t j = 0; j < n; ++j) d[j] = read(j, j);
    for (std::int64_t j = 0; j < k; ++j) z[j] = read(j, k);
    for (std::int64_t j = k; j + 1 < n; ++j) e[j] = read(j, j + 1);
    if (!finite) return false;
    if (scale > 0.0) {
        for (auto* values : {&d, &e, &z}) {
            for (double& x : *values) x /= scale;
        }
    }

    // Rotations of rows are collected for U, rotations of columns for V.
    std::vector<kernels::Rotation> left, right;
    const auto expected = static_cast<std::size_t>(2 * n * n);
    left.reserve(expected);
    right.reserve(expected);

    // Move column k's entries down into its last one, z[k - 1] = B(k - 1, k). Each step leaves an
    // entry below the diagonal, which is chased up and out at the top.
    for (std::int64_t i = 0; i + 1 < k; ++i) {
        if (z[i] == 0.0) continue;
        const Givens down(z[i + 1], -z[i]);
        left.push_back({i, down.c, down.s});
        z[i + 1] = down.r;
        double below = -down.s * d[i];
        d[i] *= down.c;
        e[i] = down.s * d[i + 1];
        d[i + 1] *= down.c;
        for (std::int64_t j = i; below != 0.0; --j) {
            const Givens col(d[j + 1], -below);
            right.push_back({j, col.c, col.s});
            d[j + 1] = col.r;
            const double diagonal = col.c * d[j] + col.s * e[j];
            e[j] = col.c * e[j] - col.s * d[j];
            d[j] = diagonal;
            if (j == 0) break;
            const double above = -col.s * e[j - 1];
            e[j - 1] *= col.c;
            const Givens row(e[j], -above);
            left.push_back({j - 1, row.c, row.s});
            e[j] = row.r;
            below = -row.s * d[j - 1];
            d[j - 1] *= row.c;
            const double super = row.c * e[j - 1] + row.s * d[j];
            d[j] = row.c * d[j] - row.s * e[j - 1];
            e[j - 1] = super;
        }
    }
    if (k > 0) e[k - 1] = z[k - 1];

    // Implicit QR steps on the last block without a zero in e, until e is zero. Entries at the
    // rounding level of the matrix count as zero.
    constexpr double eps = std::numeric_limits<double>::epsilon();
    double largest = 0.0;
    for (std::int64_t i = 0; i < n; ++i) largest = std::max({largest, std::abs(d[i]), std::abs(e[i])});
    std::int64_t steps_left = 60 * n;
    for (std::int64_t hi = n - 1; hi > 0;) {
        std::int64_t lo = hi;
        for (; lo > 0; --lo) {
            if (std::abs(e[lo - 1]) <= eps * largest) {
                e[lo - 1] = 0.0;
                break;
            }
        }
        if (lo == hi) {
            --hi;
            continue;
        }
        if (steps_left-- == 0) return false;

        // With a zero on the diagonal, a step without shift splits the block.
        bool singular = false;
        for (std::int64_t i = lo; i <= hi; ++i) singular = singular || std::abs(d[i]) <= eps * largest;
        const double shift = singular ? 0.0 : smallest_singular_value(d[hi - 1], e[hi - 1], d[hi]);
        if (singular || (shift / d[lo]) * (shift / d[lo]) < eps) {
            double c = 1.0, c_old = 1.0, s_old = 0.0;
            for (std::int64_t i = lo; i < hi; ++i) {
                const Givens col(d[i] * c, e[i]);
                if (i > lo) e[i - 1] = s_old * col.r;
                const Givens row(c_old * col.r, d[i + 1] * col.s);
                d[i] = row.r;
                right.push_back({i, col.c, col.s});
                left.push_back({i, row.c, row.s});
                c = col.c;
                c_old = row.c;
                s_old = row.s;
            }
            const double last = d[hi] * c;
            d[hi] = last * c_old;
            e[hi - 1] = last * s_old;
            continue;
        }
        double f = (std::abs(d[lo]) - shift) * (std::copysign(1.0, d[lo]) + shift / d[lo]);
        double g = e[lo];
        for (std::int64_t i = lo; i < hi; ++i) {
            const Givens col(f, g);
            if (i > lo) e[i - 1] = col.r;
            f = col.c * d[i] + col.s * e[i];
            e[i] = col.c * e[i] - col.s * d[i];
            g = col.s * d[i + 1];
            d[i + 1] *= col.c;
            const Givens row(f, g);
            d[i] = row.r;
            f = row.c * e[i] + row.s * d[i + 1];
            d[i + 1] = row.c * d[i + 1] - row.s * e[i];
            if (i + 1 < hi) {
                g = row.s * e[i + 1];
                e[i + 1] *= row.c;
            }
            right.push_back({i, col.c, col.s});
            left.push_back({i, row.c, row.s});
        }
        e[hi - 1] = f;
    }

    arma::mat P(B.n_rows, B.n_cols, arma::fill::eye), Q(B.n_rows, B.n_cols, arma::fill::eye);
    kernels::rotate_columns(left, P);
    kernels::rotate_columns(right, Q);

    std::vector<arma::uword> order(B.n_cols);
    std::iota(order.begin(), order.end(), arma::uword{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](arma::uword a, arma::uword b) { return std::abs(d[a]) > std::abs(d[b]); });
    U.set_size(B.n_rows, B.n_cols);
    V.set_size(B.n_rows, B.n_cols);
    s.set_size(B.n_cols);
    for (arma::uword j = 0; j < B.n_cols; ++j) {
        const arma::uword from = order[j];
        s(j) = scale * std::abs(d[from]);
        U.col(j) = P.col(from);
        V.col(j) = std::signbit(d[from]) ? arma::vec(-Q.col(from)) : arma::vec(Q.col(from));
    }
    return true;
}

arma::mat gram_schmidt(arma::mat& Y) {
    constexpr double kDependent = 1e-14;
    const arma::uword n = Y.n_cols;
    arma::mat R(n, n, arma::fill::zeros);
    arma::vec t(n);
    for (arma::uword j = 0; j < n; ++j) {
        double* y = Y.colptr(j);
        const double start = kernels::norm2(y, static_cast<std::int64_t>(Y.n_rows));
        const kernels::ColumnMajor before(Y.memptr(), static_cast<std::int64_t>(Y.n_rows), static_cast<std::int64_t>(j));
        // Two passes are enough unless the second one still removes much of the column.
        double norm = start;
        for (int pass = 0; pass < 4 && norm > kDependent * start; ++pass) {
            const double previous = norm;
            norm = kernels::project_out(before, y, t.memptr());
            for (arma::uword i = 0; i < j; ++i) R(i, j) += t(i);
            if (pass > 0 && norm > 0.5 * previous) break;
        }
        if (!(norm > kDependent * start)) {
            Y.col(j).zeros();
            continue;
        }
        R(j, j) = norm;
        kernels::scaled_copy(y, static_cast<std::int64_t>(Y.n_rows), 1.0 / norm, y);
    }
    return R;
}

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

    if (!X.is_finite()) {
        throw std::runtime_error("orthonormal_basis: input contains NaN or Inf");
    }
    // X = Q R, and R = U diag(s) V', so the left singular vectors of X are Q U.
    arma::mat Q = X;
    arma::mat U, V;
    arma::vec s;
    svd_small(gram_schmidt(Q), U, s, V);
    const arma::uword rank = count_above(s, rel_tol * std::max(ref_norm, s(0)));
    arma::mat basis(X.n_rows, rank, arma::fill::none);
    if (rank > 0) {
        kernels::gemm_small(Q, U.head_cols(rank), basis.memptr());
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
