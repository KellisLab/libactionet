#include "utils_internal/svd_small.hpp"

#include "kernels/dense_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace actionet {

namespace {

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

arma::mat divide_by_scale(const arma::mat& A, double scale) {
    arma::mat out(A.n_rows, A.n_cols, arma::fill::none);
    const double* src = A.memptr();
    double* dst = out.memptr();
    const arma::uword n = A.n_elem;
    for (arma::uword i = 0; i < n; ++i) dst[i] = src[i] / scale;
    return out;
}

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

} // namespace actionet
