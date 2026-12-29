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

#include <omp.h>

namespace actionet {

namespace {

// CholeskyQR2 is accurate while cond(Y) stays well below eps^(-1/2) (about 6.7e7).
constexpr double kCholeskyQrMinRcond = 1e-7;

// Row tile size and parallel threshold for Engine::Team triangular solves.
constexpr std::int64_t kSolveTileRows = 64;
constexpr std::int64_t kMinParallelSolveWork = 131072;

// Y <- Y R^-1 with R upper triangular, in place (BLAS path).
void right_solve_upper_blas(arma::mat& Y, const arma::mat& R) {
    constexpr arma::uword int_max = static_cast<arma::uword>(std::numeric_limits<int>::max());
    if (Y.n_rows > int_max) {
        throw std::overflow_error("orthonormalize: more than INT_MAX rows");
    }
    if (Y.n_rows == 0 || Y.n_cols == 0) {
        return;
    }
    cblas_dtrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                static_cast<int>(Y.n_rows), static_cast<int>(Y.n_cols), 1.0,
                R.memptr(), static_cast<int>(R.n_rows), Y.memptr(), static_cast<int>(Y.n_rows));
}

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

std::int64_t work_product(std::int64_t a, std::int64_t b) {
    if (a <= 0 || b <= 0) return 0;
    constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
    return a > kMax / b ? kMax : a * b;
}

int resolve_solve_team(std::int64_t n_blocks, std::int64_t work, const ExecutionPolicy& pol) {
    const std::int64_t min_work = pol.min_parallel_work > 0 ? pol.min_parallel_work : kMinParallelSolveWork;
    if (work < min_work || n_blocks < 2) return 1;
    const int resolved = pol.resolved_threads();
    if (resolved <= 1) return 1;
#if defined(ACTIONET_OPENMP_RUNTIME_LLVM) || defined(ACTIONET_OPENMP_RUNTIME_INTEL)
    return static_cast<int>(std::min<std::int64_t>(resolved, n_blocks));
#else
    return resolved;
#endif
}

// Y <- Y R^-1 in place on the OpenMP team in row tiles, without calling BLAS.
void right_solve_upper_team(arma::mat& Y, const arma::mat& R, const ExecutionPolicy& pol) {
    const auto rows = static_cast<std::int64_t>(Y.n_rows);
    const auto l = static_cast<std::int64_t>(Y.n_cols);
    if (rows == 0 || l == 0) return;

    const std::int64_t n_blocks = (rows - 1) / kSolveTileRows + 1;
    const std::int64_t tri = (l % 2 == 0) ? work_product(l / 2, l + 1) : work_product(l, (l / 2) + 1);
    const std::int64_t work = work_product(rows, tri);
    const int team = resolve_solve_team(n_blocks, work, pol);
    double* y_data = Y.memptr();

    const auto solve_tile = [&](std::int64_t row0, std::int64_t mr, double* tile) {
        for (std::int64_t j = 0; j < l; ++j) {
            std::copy_n(y_data + row0 + j * rows, mr, tile + j * kSolveTileRows);
        }
        for (std::int64_t j = 0; j < l; ++j) {
            double* bj = tile + j * kSolveTileRows;
            std::int64_t k = 0;
            for (; k + 4 <= j; k += 4) {
                const double* b0 = tile + k * kSolveTileRows;
                const double* b1 = b0 + kSolveTileRows;
                const double* b2 = b1 + kSolveTileRows;
                const double* b3 = b2 + kSolveTileRows;
                const double r0 = R(static_cast<arma::uword>(k), static_cast<arma::uword>(j));
                const double r1 = R(static_cast<arma::uword>(k + 1), static_cast<arma::uword>(j));
                const double r2 = R(static_cast<arma::uword>(k + 2), static_cast<arma::uword>(j));
                const double r3 = R(static_cast<arma::uword>(k + 3), static_cast<arma::uword>(j));
                #pragma omp simd
                for (std::int64_t i = 0; i < mr; ++i) {
                    bj[i] -= b0[i] * r0 + b1[i] * r1 + b2[i] * r2 + b3[i] * r3;
                }
            }
            for (; k < j; ++k) {
                const double* bk = tile + k * kSolveTileRows;
                const double rk = R(static_cast<arma::uword>(k), static_cast<arma::uword>(j));
                #pragma omp simd
                for (std::int64_t i = 0; i < mr; ++i) {
                    bj[i] -= bk[i] * rk;
                }
            }
            const double diag = R(static_cast<arma::uword>(j), static_cast<arma::uword>(j));
            const double inv = 1.0 / diag;
            if (std::isfinite(inv)) {
                #pragma omp simd
                for (std::int64_t i = 0; i < mr; ++i) bj[i] *= inv;
            } else {
                #pragma omp simd
                for (std::int64_t i = 0; i < mr; ++i) bj[i] /= diag;
            }
        }
        for (std::int64_t j = 0; j < l; ++j) {
            std::copy_n(tile + j * kSolveTileRows, mr, y_data + row0 + j * rows);
        }
    };

    const std::size_t tile_stride = static_cast<std::size_t>(kSolveTileRows * l);
    if (team == 1) {
        std::vector<double> tile(tile_stride);
        for (std::int64_t b = 0; b < n_blocks; ++b) {
            const std::int64_t row0 = b * kSolveTileRows;
            const std::int64_t mr = std::min(kSolveTileRows, rows - row0);
            solve_tile(row0, mr, tile.data());
        }
        return;
    }

    std::vector<double> tiles(static_cast<std::size_t>(team) * tile_stride);
    #pragma omp parallel num_threads(team)
    {
        double* tile = tiles.data() + static_cast<std::size_t>(omp_get_thread_num()) * tile_stride;
        #pragma omp for schedule(static)
        for (std::int64_t b = 0; b < n_blocks; ++b) {
            const std::int64_t row0 = b * kSolveTileRows;
            const std::int64_t mr = std::min(kSolveTileRows, rows - row0);
            solve_tile(row0, mr, tile);
        }
    }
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
    right_solve_upper_blas(Y, R_out);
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
    right_solve_upper_team(Y, R_out, pol);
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
            norm = kernels::project_out(Y, v.memptr(), t.memptr(), 0.0, nullptr, kernels::Engine::Team, pol);
            if (pass >= 1 && norm > 0.5 * prev) break;
        }
        if (!(norm > 0.0)) {
            throw std::runtime_error("orthonormalize: failed to complete orthonormal basis");
        }
        const double inv_norm = 1.0 / norm;
        if (std::isfinite(inv_norm)) {
            kernels::scaled_copy(v.memptr(), n_rows, inv_norm, Y.colptr(j), kernels::Engine::Team, pol);
        } else {
            for (arma::uword i = 0; i < m; ++i) Y(i, j) = v(i) / norm;
        }
    }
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
    if (engine == kernels::Engine::Blas) {
        if (!(arma::rcond(arma::trimatu(R)) >= kCholeskyQrMinRcond)) {
            return false;
        }
        right_solve_upper_blas(Z, R);
        return true;
    }
    if (!(rcond_upper_small(R) >= kCholeskyQrMinRcond)) {
        return false;
    }
    right_solve_upper_team(Z, R, pol);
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
