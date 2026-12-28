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

// Elementwise division without multiplying by 1.0 / scale (which overflows for subnormal scale).
arma::mat divide_by_scale(const arma::mat& A, double scale) {
    arma::mat out(A.n_rows, A.n_cols, arma::fill::none);
    const double* src = A.memptr();
    double* dst = out.memptr();
    const arma::uword n = A.n_elem;
    for (arma::uword i = 0; i < n; ++i) dst[i] = src[i] / scale;
    return out;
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

// c and s with c f + s g = r and c g - s f = 0.
struct Givens {
    double c = 1.0, s = 0.0, r = 0.0;

    Givens(double f, double g) {
        const double squares = f * f + g * g;
        r = (squares > 1e-280 && squares < 1e280) ? std::sqrt(squares) : std::hypot(f, g);
        if (r > 0.0) {
            c = f / r;
            s = g / r;
        }
    }
};

// Trailing 2x2 Wilkinson shift of B'B for an upper bidiagonal subblock [lo..hi]:
// trailing 2x2 of B'B is [[dm^2 + ep^2, dm * em], [dm * em, dn^2 + em^2]].
double bidiagonal_wilkinson_shift(double dm, double em, double dn, double ep) {
    const double a = dm * dm + ep * ep;
    const double b = dm * em;
    const double c = dn * dn + em * em;
    if (b == 0.0) return c;
    const double delta = 0.5 * (a - c);
    const double denom = delta + std::copysign(std::hypot(delta, b), delta);
    const double mu = c - (b * b) / denom;
    return std::max(0.0, mu);
}

// Implicit QR diagonalization of an n x n upper bidiagonal matrix with diagonal d[0..n-1]
// and superdiagonal e[0..n-2] (already scaled so max(|d|, |e|) <= 1).
// Appends left and right Givens rotations so B_initial = P * diag(d) * Q'.
bool svd_bidiagonal_(std::vector<double>& d, std::vector<double>& e,
                     std::vector<kernels::Rotation>& left,
                     std::vector<kernels::Rotation>& right) {
    const auto n = static_cast<std::int64_t>(d.size());
    if (n <= 1) return true;

    constexpr double eps = std::numeric_limits<double>::epsilon();
    double largest = 0.0;
    for (std::int64_t i = 0; i < n; ++i) largest = std::max(largest, std::abs(d[static_cast<std::size_t>(i)]));
    for (std::int64_t i = 0; i + 1 < n; ++i) largest = std::max(largest, std::abs(e[static_cast<std::size_t>(i)]));
    if (largest == 0.0) return true;

    const double tol = eps * largest;
    std::int64_t steps_left = std::max<std::int64_t>(60 * n, 100);
    std::int64_t prev_hi = -1;
    std::int64_t prev_lo = -1;
    int stuck = 0;

    for (std::int64_t hi = n - 1; hi > 0;) {
        std::int64_t lo = hi;
        for (; lo > 0; --lo) {
            if (std::abs(e[static_cast<std::size_t>(lo - 1)]) <= tol) {
                e[static_cast<std::size_t>(lo - 1)] = 0.0;
                break;
            }
        }
        if (lo == hi) {
            --hi;
            continue;
        }
        if (steps_left-- == 0) return false;

        if (hi != prev_hi || lo != prev_lo) {
            prev_hi = hi;
            prev_lo = lo;
            stuck = 0;
        } else {
            ++stuck;
        }

        // Zero any rounding-level diagonal entry so one zero-shift sweep splits the block immediately.
        bool singular = false;
        for (std::int64_t i = lo; i <= hi; ++i) {
            if (std::abs(d[static_cast<std::size_t>(i)]) <= tol) {
                d[static_cast<std::size_t>(i)] = 0.0;
                singular = true;
            }
        }

        bool use_zero_shift = singular;
        double shift = 0.0;
        if (!use_zero_shift) {
            if (stuck > 0 && stuck % 10 == 0) {
                // Exceptional shift to break any slow-convergence or symmetry cycle.
                if (stuck % 20 == 10) {
                    use_zero_shift = true;
                } else {
                    const double d_lo_abs = std::abs(d[static_cast<std::size_t>(lo)]);
                    const double d_hi_abs = std::abs(d[static_cast<std::size_t>(hi)]);
                    shift = 0.37 * d_hi_abs + 0.13 * d_lo_abs;
                    if (std::abs(shift - d_lo_abs) <= 0.1 * d_lo_abs) {
                        shift *= 0.5;
                    }
                }
            } else {
                const double ep = (hi - lo >= 2) ? e[static_cast<std::size_t>(hi - 2)] : 0.0;
                const double mu = bidiagonal_wilkinson_shift(
                    d[static_cast<std::size_t>(hi - 1)], e[static_cast<std::size_t>(hi - 1)],
                    d[static_cast<std::size_t>(hi)], ep);
                shift = std::sqrt(mu);
                const double ratio = shift / d[static_cast<std::size_t>(lo)];
                if (ratio * ratio < eps) {
                    use_zero_shift = true;
                }
            }
        }

        if (use_zero_shift) {
            double c = 1.0, c_old = 1.0, s_old = 0.0;
            for (std::int64_t i = lo; i < hi; ++i) {
                const auto ui = static_cast<std::size_t>(i);
                const Givens col(d[ui] * c, e[ui]);
                if (i > lo) e[ui - 1] = s_old * col.r;
                const Givens row(c_old * col.r, d[ui + 1] * col.s);
                d[ui] = row.r;
                right.push_back({i, col.c, col.s});
                left.push_back({i, row.c, row.s});
                c = col.c;
                c_old = row.c;
                s_old = row.s;
            }
            const auto uhi = static_cast<std::size_t>(hi);
            const double last = d[uhi] * c;
            d[uhi] = last * c_old;
            e[uhi - 1] = last * s_old;
            continue;
        }

        const auto ulo = static_cast<std::size_t>(lo);
        double f = (std::abs(d[ulo]) - shift) * (std::copysign(1.0, d[ulo]) + shift / d[ulo]);
        double g = e[ulo];
        for (std::int64_t i = lo; i < hi; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            const Givens col(f, g);
            if (i > lo) e[ui - 1] = col.r;
            f = col.c * d[ui] + col.s * e[ui];
            e[ui] = col.c * e[ui] - col.s * d[ui];
            g = col.s * d[ui + 1];
            d[ui + 1] *= col.c;
            const Givens row(f, g);
            d[ui] = row.r;
            f = row.c * e[ui] + row.s * d[ui + 1];
            d[ui + 1] = row.c * d[ui + 1] - row.s * e[ui];
            if (i + 1 < hi) {
                g = row.s * e[ui + 1];
                e[ui + 1] *= row.c;
            }
            right.push_back({i, col.c, col.s});
            left.push_back({i, row.c, row.s});
        }
        e[static_cast<std::size_t>(hi - 1)] = f;
    }
    return true;
}

// Householder reflector H = I - tau * v * v^T with v[0] = 1 (v[1..m-1] written into x[1..m-1])
// such that H * x = [alpha, 0, ..., 0]^T.  x[0] is overwritten with alpha.
void make_householder(double* x, std::int64_t m, double& alpha, double& tau) {
    if (m <= 1) {
        alpha = (m == 1) ? x[0] : 0.0;
        tau = 0.0;
        return;
    }
    double tail_max = 0.0;
    for (std::int64_t i = 1; i < m; ++i) tail_max = std::max(tail_max, std::abs(x[i]));
    if (tail_max == 0.0) {
        alpha = x[0];
        tau = 0.0;
        return;
    }
    double tail_sq = 0.0;
    for (std::int64_t i = 1; i < m; ++i) {
        const double r = x[i] / tail_max;
        tail_sq += r * r;
    }
    const double tail_norm = tail_max * std::sqrt(tail_sq);
    const double x0 = x[0];
    const double beta = -std::copysign(std::hypot(x0, tail_norm), x0);
    const double denom = x0 - beta;
    tau = denom / (-beta);
    for (std::int64_t i = 1; i < m; ++i) x[i] /= denom;
    alpha = beta;
    x[0] = alpha;
}

} // namespace

bool svd_small(const arma::mat& A, arma::mat& U, arma::vec& s, arma::mat& V, const ExecutionPolicy& pol) {
    if (A.n_rows != A.n_cols) {
        throw std::invalid_argument("svd_small: the matrix must be square");
    }
    if (!A.is_finite()) {
        return false;
    }
    const arma::uword n_u = A.n_cols;
    if (n_u == 0) {
        U.set_size(0, 0);
        V.set_size(0, 0);
        s.set_size(0);
        return true;
    }
    const double scale = arma::abs(A).max();
    if (scale == 0.0) {
        U.eye(n_u, n_u);
        V.eye(n_u, n_u);
        s.zeros(n_u);
        return true;
    }

    const auto n = static_cast<std::int64_t>(n_u);
    arma::mat W = divide_by_scale(A, scale);
    std::vector<double> d(n_u, 0.0), e(n_u, 0.0), tau_u(n_u, 0.0), tau_v(n_u, 0.0);
    std::vector<double> row_buf(n_u), p_buf(n_u);

    // Golub-Kahan Householder bidiagonalization: W = U_h * B * V_h^T.
    for (std::int64_t k = 0; k < n; ++k) {
        const auto uk = static_cast<arma::uword>(k);
        const std::int64_t m = n - k;
        double* col_k = W.colptr(uk) + k;
        make_householder(col_k, m, d[static_cast<std::size_t>(k)], tau_u[static_cast<std::size_t>(k)]);

        const double tu = tau_u[static_cast<std::size_t>(k)];
        if (tu != 0.0) {
            for (std::int64_t j = k + 1; j < n; ++j) {
                double* wj = W.colptr(static_cast<arma::uword>(j)) + k;
                double dot = wj[0];
                #pragma omp simd reduction(+ : dot)
                for (std::int64_t i = 1; i < m; ++i) dot += col_k[i] * wj[i];
                const double sc = tu * dot;
                wj[0] -= sc;
                #pragma omp simd
                for (std::int64_t i = 1; i < m; ++i) wj[i] -= sc * col_k[i];
            }
        }

        if (k + 1 < n) {
            const std::int64_t r = n - (k + 1);
            for (std::int64_t j = 0; j < r; ++j) {
                row_buf[static_cast<std::size_t>(j)] = W(uk, static_cast<arma::uword>(k + 1 + j));
            }
            make_householder(row_buf.data(), r, e[static_cast<std::size_t>(k)], tau_v[static_cast<std::size_t>(k)]);
            for (std::int64_t j = 0; j < r; ++j) {
                W(uk, static_cast<arma::uword>(k + 1 + j)) = row_buf[static_cast<std::size_t>(j)];
            }

            const double tv = tau_v[static_cast<std::size_t>(k)];
            if (tv != 0.0) {
                const double* w0 = W.colptr(uk + 1) + (k + 1);
                std::copy_n(w0, r, p_buf.data());
                for (std::int64_t j = 1; j < r; ++j) {
                    const double vj = row_buf[static_cast<std::size_t>(j)];
                    const double* wj = W.colptr(static_cast<arma::uword>(k + 1 + j)) + (k + 1);
                    #pragma omp simd
                    for (std::int64_t i = 0; i < r; ++i) p_buf[static_cast<std::size_t>(i)] += vj * wj[i];
                }
                double* w0_mut = W.colptr(uk + 1) + (k + 1);
                #pragma omp simd
                for (std::int64_t i = 0; i < r; ++i) w0_mut[i] -= tv * p_buf[static_cast<std::size_t>(i)];
                for (std::int64_t j = 1; j < r; ++j) {
                    const double tv_vj = tv * row_buf[static_cast<std::size_t>(j)];
                    double* wj = W.colptr(static_cast<arma::uword>(k + 1 + j)) + (k + 1);
                    #pragma omp simd
                    for (std::int64_t i = 0; i < r; ++i) wj[i] -= tv_vj * p_buf[static_cast<std::size_t>(i)];
                }
            }
        }
    }

    // Accumulate U_h and V_h backwards.
    arma::mat P(n_u, n_u, arma::fill::eye);
    for (std::int64_t k = n - 1; k >= 0; --k) {
        const double tu = tau_u[static_cast<std::size_t>(k)];
        if (tu == 0.0) continue;
        const std::int64_t m = n - k;
        const double* vu = W.colptr(static_cast<arma::uword>(k)) + k;
        for (std::int64_t j = k; j < n; ++j) {
            double* pj = P.colptr(static_cast<arma::uword>(j)) + k;
            double dot = pj[0];
            #pragma omp simd reduction(+ : dot)
            for (std::int64_t i = 1; i < m; ++i) dot += vu[i] * pj[i];
            const double sc = tu * dot;
            pj[0] -= sc;
            #pragma omp simd
            for (std::int64_t i = 1; i < m; ++i) pj[i] -= sc * vu[i];
        }
    }

    arma::mat Q(n_u, n_u, arma::fill::eye);
    for (std::int64_t k = n - 2; k >= 0; --k) {
        const double tv = tau_v[static_cast<std::size_t>(k)];
        if (tv == 0.0) continue;
        const auto uk = static_cast<arma::uword>(k);
        const std::int64_t r = n - (k + 1);
        for (std::int64_t i = 1; i < r; ++i) {
            row_buf[static_cast<std::size_t>(i)] = W(uk, static_cast<arma::uword>(k + 1 + i));
        }
        for (std::int64_t j = k + 1; j < n; ++j) {
            double* qj = Q.colptr(static_cast<arma::uword>(j)) + (k + 1);
            double dot = qj[0];
            #pragma omp simd reduction(+ : dot)
            for (std::int64_t i = 1; i < r; ++i) dot += row_buf[static_cast<std::size_t>(i)] * qj[i];
            const double sc = tv * dot;
            qj[0] -= sc;
            #pragma omp simd
            for (std::int64_t i = 1; i < r; ++i) qj[i] -= sc * row_buf[static_cast<std::size_t>(i)];
        }
    }

    std::vector<kernels::Rotation> left, right;
    const auto expected = static_cast<std::size_t>(2 * n * n);
    left.reserve(expected);
    right.reserve(expected);
    if (!svd_bidiagonal_(d, e, left, right)) {
        return false;
    }

    kernels::rotate_columns(left, P, pol);
    kernels::rotate_columns(right, Q, pol);

    std::vector<arma::uword> order(n_u);
    std::iota(order.begin(), order.end(), arma::uword{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](arma::uword a, arma::uword b) { return std::abs(d[a]) > std::abs(d[b]); });
    U.set_size(n_u, n_u);
    V.set_size(n_u, n_u);
    s.set_size(n_u);
    for (arma::uword j = 0; j < n_u; ++j) {
        const arma::uword from = order[j];
        s(j) = scale * std::abs(d[from]);
        U.col(j) = P.col(from);
        if (d[from] < 0.0) {
            V.col(j) = -Q.col(from);
        } else {
            V.col(j) = Q.col(from);
        }
    }
    return true;
}

bool svd_lanczos(const arma::mat& B, arma::uword kept, arma::mat& U, arma::vec& s, arma::mat& V,
                 const ExecutionPolicy& pol) {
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
    for (std::int64_t j = 0; j < n; ++j) d[static_cast<std::size_t>(j)] = read(j, j);
    for (std::int64_t j = 0; j < k; ++j) z[static_cast<std::size_t>(j)] = read(j, k);
    for (std::int64_t j = k; j + 1 < n; ++j) e[static_cast<std::size_t>(j)] = read(j, j + 1);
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
        const auto ui = static_cast<std::size_t>(i);
        if (z[ui] == 0.0) continue;
        const Givens down(z[ui + 1], -z[ui]);
        left.push_back({i, down.c, down.s});
        z[ui + 1] = down.r;
        double below = -down.s * d[ui];
        d[ui] *= down.c;
        e[ui] = down.s * d[ui + 1];
        d[ui + 1] *= down.c;
        for (std::int64_t j = i; below != 0.0; --j) {
            const auto uj = static_cast<std::size_t>(j);
            const Givens col(d[uj + 1], -below);
            right.push_back({j, col.c, col.s});
            d[uj + 1] = col.r;
            const double diagonal = col.c * d[uj] + col.s * e[uj];
            e[uj] = col.c * e[uj] - col.s * d[uj];
            d[uj] = diagonal;
            if (j == 0) break;
            const double above = -col.s * e[uj - 1];
            e[uj - 1] *= col.c;
            const Givens row(e[uj], -above);
            left.push_back({j - 1, row.c, row.s});
            e[uj] = row.r;
            below = -row.s * d[uj - 1];
            d[uj - 1] *= row.c;
            const double super = row.c * e[uj - 1] + row.s * d[uj];
            d[uj] = row.c * d[uj] - row.s * e[uj - 1];
            e[uj - 1] = super;
        }
    }
    if (k > 0) e[static_cast<std::size_t>(k - 1)] = z[static_cast<std::size_t>(k - 1)];

    if (!svd_bidiagonal_(d, e, left, right)) {
        return false;
    }

    arma::mat P(B.n_rows, B.n_cols, arma::fill::eye), Q(B.n_rows, B.n_cols, arma::fill::eye);
    kernels::rotate_columns(left, P, pol);
    kernels::rotate_columns(right, Q, pol);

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
        if (d[from] < 0.0) {
            V.col(j) = -Q.col(from);
        } else {
            V.col(j) = Q.col(from);
        }
    }
    return true;
}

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
                norm = kernels::project_out(before, y, t.memptr(), 0.0, nullptr, kernels::Engine::Team, pol);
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
        const double inv_norm = 1.0 / norm;
        if (std::isfinite(inv_norm)) {
            kernels::scaled_copy(y, n_rows, inv_norm, y, kernels::Engine::Team, pol);
        } else {
            for (arma::uword i = 0; i < Y.n_rows; ++i) y[i] /= norm;
        }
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
