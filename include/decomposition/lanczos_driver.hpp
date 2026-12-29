// Thick-Restart Block Golub-Kahan-Lanczos truncated SVD over a product backend.
//
// Computes the k largest singular triplets (U, sigma, V) of a real m x n linear operator A
// (A ≈ U * diag(sigma) * V') via thick-restarted block Golub-Kahan-Lanczos bidiagonalization
// with full two-sided per-column DGKS reorthogonalization and rank-revealing breakdown recovery.
//
// References:
//   - G. H. Golub and W. Kahan (1965), SIAM J. Numer. Anal. 2(2):205-224.
//   - G. H. Golub, F. T. Luk, and M. L. Overton (1981), ACM Trans. Math. Softw. 7(2):149-161.
//   - J. W. Daniel, W. B. Gragg, L. Kaufman, and G. W. Stewart (1976), Math. Comp. 30(136):772-795.
//   - K. Wu and H. Simon (2000), SIAM J. Matrix Anal. Appl. 22(2):602-616.
//   - J. Baglama and L. Reichel (2005), SIAM J. Sci. Comput. 27(1):19-42.
//   - V. Hernandez, J. E. Roman, and A. Tomas (2008), Electron. Trans. Numer. Anal. 31:68-85.
//
// Thread-pool discipline:
//   On kernels::Engine::Team (sparse and backed-sparse operators), every tall-block operation,
//   norm, scaling, and small projected matrix product runs on the OpenMP team or in pure C++
//   with zero BLAS or LAPACK calls, guaranteeing bitwise thread-count determinism.
#ifndef ACTIONET_LANCZOS_DRIVER_HPP
#define ACTIONET_LANCZOS_DRIVER_HPP

#include "core/parallel.hpp"
#include "decomposition/svd_backend.hpp"
#include "decomposition/svd_main.hpp"
#include "kernels/dense_kernels.hpp"
#include "utils_internal/utils_decomp.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace actionet {

struct LanczosOptions {
    int k = 30;
    int block_size = 8;
    int work = 0;
    int max_restarts = 1000;
    double tol = kLanczosTol;
    std::uint64_t seed = 0;
    bool verbose = false;
};

namespace detail {

// Scale-invariant breakdown threshold for a vector space of dimension d:
//   tau_bd(d, sigma_scale) = max(eps^(3/4), 10 * sqrt(d) * eps) * sigma_scale.
inline double lanczos_breakdown_threshold(arma::uword d, double sigma_scale) {
    constexpr double eps = std::numeric_limits<double>::epsilon();
    const double sqrt_eps = std::sqrt(eps);
    const double eps_3_4 = sqrt_eps * std::sqrt(sqrt_eps);
    const double factor = std::max(eps_3_4, 10.0 * std::sqrt(static_cast<double>(d)) * eps);
    return factor * sigma_scale;
}

// Maximum Euclidean column norm of M; throws std::runtime_error if any entry is non-finite.
inline double lanczos_max_col_norm2(const arma::mat& M, kernels::Engine eng, const ExecutionPolicy& pol) {
    const auto n_rows = static_cast<std::int64_t>(M.n_rows);
    double out = 0.0;
    for (arma::uword c = 0; c < M.n_cols; ++c) {
        const double nc = kernels::norm2(M.colptr(c), n_rows, eng, pol);
        if (!std::isfinite(nc)) {
            throw std::runtime_error("Lanczos SVD: non-finite values encountered");
        }
        if (nc > out) out = nc;
    }
    return out;
}

// dst = src / scale for a length-n vector (dst == src allowed), safe for subnormal scale.
inline void lanczos_divide_vec(const double* src, std::int64_t n, double scale, double* dst,
                               kernels::Engine eng, const ExecutionPolicy& pol) {
    const double inv = 1.0 / scale;
    if (std::isfinite(inv)) {
        kernels::scaled_copy(src, n, inv, dst, eng, pol);
    } else {
        for (std::int64_t i = 0; i < n; ++i) {
            dst[i] = src[i] / scale;
        }
    }
}

// dst = src / scale column-by-column so every scaled_copy length is <= d <= INT_MAX.
inline void lanczos_divide_mat(const arma::mat& src, double scale, arma::mat& dst,
                               kernels::Engine eng, const ExecutionPolicy& pol) {
    dst.set_size(src.n_rows, src.n_cols);
    const auto n_rows = static_cast<std::int64_t>(src.n_rows);
    for (arma::uword c = 0; c < src.n_cols; ++c) {
        lanczos_divide_vec(src.colptr(c), n_rows, scale, dst.colptr(c), eng, pol);
    }
}

// Orthogonalize single vector w (length d) against [Q1(:, 0:q1_cols-1), Q2(:, 0:q2_cols-1)]
// using two unconditional coupled CGS passes (plus a third pass if ||w^(2)||_2 < 0.71 ||w^(1)||_2).
// Accumulates projection coefficients into h1 (length q1_cols) and h2 (length q2_cols) when non-null.
// Returns the resulting Euclidean norm ||w||_2.
inline double lanczos_project_vec_coupled(const arma::mat& Q1, arma::uword q1_cols,
                                          const arma::mat& Q2, arma::uword q2_cols,
                                          double* w, arma::uword d,
                                          double* h1, double* h2,
                                          kernels::Engine eng, const ExecutionPolicy& pol) {
    const auto d_i64 = static_cast<std::int64_t>(d);
    if (q1_cols == 0 && q2_cols == 0) {
        return kernels::norm2(w, d_i64, eng, pol);
    }

    if (q2_cols == 0) {
        const kernels::ColumnMajor Q1_view(Q1.memptr(), d_i64, static_cast<std::int64_t>(q1_cols));
        std::vector<double> t1(q1_cols);
        const auto pass = [&]() -> double {
            const double norm = kernels::project_out(Q1_view, w, t1.data(), 0.0, nullptr, eng, pol);
            if (h1 != nullptr) {
                for (arma::uword i = 0; i < q1_cols; ++i) h1[i] += t1[i];
            }
            return norm;
        };
        const double n1 = pass();
        double n2 = pass();
        if (!std::isfinite(n1) || !std::isfinite(n2) || (n1 > 0.0 && n2 < 0.71 * n1)) {
            n2 = pass();
        }
        return n2;
    }

    if (q1_cols == 0) {
        const kernels::ColumnMajor Q2_view(Q2.memptr(), d_i64, static_cast<std::int64_t>(q2_cols));
        std::vector<double> t2(q2_cols);
        const auto pass = [&]() -> double {
            const double norm = kernels::project_out(Q2_view, w, t2.data(), 0.0, nullptr, eng, pol);
            if (h2 != nullptr) {
                for (arma::uword i = 0; i < q2_cols; ++i) h2[i] += t2[i];
            }
            return norm;
        };
        const double n1 = pass();
        double n2 = pass();
        if (!std::isfinite(n1) || !std::isfinite(n2) || (n1 > 0.0 && n2 < 0.71 * n1)) {
            n2 = pass();
        }
        return n2;
    }

    const kernels::ColumnMajor Q1_view(Q1.memptr(), d_i64, static_cast<std::int64_t>(q1_cols));
    const kernels::ColumnMajor Q2_view(Q2.memptr(), d_i64, static_cast<std::int64_t>(q2_cols));
    std::vector<double> t1(q1_cols);
    std::vector<double> t2(q2_cols);
    const auto coupled_pass = [&]() -> double {
        const kernels::ColumnMajor w_view(w, d_i64, 1);
        kernels::gram_cross(Q1_view, w_view, t1.data(), eng, pol);
        kernels::gram_cross(Q2_view, w_view, t2.data(), eng, pol);
        const kernels::ColumnMajor t1_view(t1.data(), static_cast<std::int64_t>(q1_cols), 1);
        const kernels::ColumnMajor t2_view(t2.data(), static_cast<std::int64_t>(q2_cols), 1);
        kernels::gemm_small(Q1_view, t1_view, w, -1.0, 1.0, eng, pol);
        kernels::gemm_small(Q2_view, t2_view, w, -1.0, 1.0, eng, pol);
        if (h1 != nullptr) {
            for (arma::uword i = 0; i < q1_cols; ++i) h1[i] += t1[i];
        }
        if (h2 != nullptr) {
            for (arma::uword i = 0; i < q2_cols; ++i) h2[i] += t2[i];
        }
        return kernels::norm2(w, d_i64, eng, pol);
    };

    const double n1 = coupled_pass();
    double n2 = coupled_pass();
    if (!std::isfinite(n1) || !std::isfinite(n2) || (n1 > 0.0 && n2 < 0.71 * n1)) {
        n2 = coupled_pass();
    }
    return n2;
}

// Generate a unit vector strictly orthogonal to S = [Q1(:, 0:q1_cols-1), Q2(:, 0:q2_cols-1)]
// (requires q1_cols + q2_cols < d): tries up to 4 standard-normal probes, then falls back to
// canonical basis vectors e_p (guaranteed to succeed since tr(I_d - S S') = d - dim(S) >= 1).
inline void lanczos_generate_breakdown_vec(const arma::mat& Q1, arma::uword q1_cols,
                                           const arma::mat& Q2, arma::uword q2_cols,
                                           arma::uword d, std::mt19937_64& rng, double* dst,
                                           kernels::Engine eng, const ExecutionPolicy& pol) {
    const auto d_i64 = static_cast<std::int64_t>(d);
    const double sqrt_eps = std::sqrt(std::numeric_limits<double>::epsilon());
    arma::vec z(d, arma::fill::none);

    for (int attempt = 0; attempt < 4; ++attempt) {
        fill_standard_normal(z.memptr(), d, rng);
        const double z_raw = kernels::norm2(z.memptr(), d_i64, eng, pol);
        const double z_norm = lanczos_project_vec_coupled(Q1, q1_cols, Q2, q2_cols,
                                                          z.memptr(), d, nullptr, nullptr, eng, pol);
        if (z_raw > 0.0 && z_norm > sqrt_eps * z_raw) {
            lanczos_divide_vec(z.memptr(), d_i64, z_norm, dst, eng, pol);
            return;
        }
    }

    const double canon_thresh = 0.5 / std::sqrt(static_cast<double>(d));
    for (arma::uword p = 0; p < d; ++p) {
        z.zeros();
        z(p) = 1.0;
        const double z_norm = lanczos_project_vec_coupled(Q1, q1_cols, Q2, q2_cols,
                                                          z.memptr(), d, nullptr, nullptr, eng, pol);
        if (z_norm > canon_thresh) {
            lanczos_divide_vec(z.memptr(), d_i64, z_norm, dst, eng, pol);
            return;
        }
    }

    throw std::runtime_error("Lanczos SVD: failed to generate orthogonal breakdown replacement vector");
}

// Rank-safe, scale-invariant block orthonormalization of W (d x b_w) against Q(:, 0 : j - 1).
//
// Produces orthonormal Q_new (d x b_w), upper-triangular R_new (b_w x b_w, diag >= 0), and
// optionally H (j x b_w) satisfying W_in = Q(:, 0 : j - 1) * H + Q_new * R_new (+ O(tau_bd)
// on breakdown columns, whose diagonal entries in R_new are zeroed).
//
// When in_place == true, writes Q_new directly into Q(:, j : j + b_w - 1) (Q_out unused).
// When in_place == false, writes Q_new into *Q_out (must not alias W).
template <class Backend>
void lanczos_orthonormalize_block(Backend& be, arma::mat& Q, arma::uword j, arma::mat& W,
                                  bool in_place, arma::mat* Q_out,
                                  arma::mat* H_out, arma::mat* R_out,
                                  double sigma_scale, std::mt19937_64& rng) {
    const arma::uword d = W.n_rows;
    const arma::uword b_w = W.n_cols;
    const auto d_i64 = static_cast<std::int64_t>(d);
    const kernels::Engine eng = be.engine();
    const ExecutionPolicy pol = be.execution_policy();

    // Step A: Inter-block per-column DGKS projection against Q(:, 0 : j - 1).
    arma::mat H;
    if (j > 0) {
        be.project_out_block(Q, j, W, H_out != nullptr ? &H : nullptr);
    } else if (H_out != nullptr) {
        H.zeros(0, b_w);
    }

    std::vector<double> col_norms(b_w, 0.0);
    double s_max = 0.0;
    double s_min = std::numeric_limits<double>::infinity();
    for (arma::uword c = 0; c < b_w; ++c) {
        const double nc = kernels::norm2(W.colptr(c), d_i64, eng, pol);
        if (!std::isfinite(nc)) {
            throw std::runtime_error("Lanczos SVD: non-finite residual norm");
        }
        col_norms[c] = nc;
        if (nc > s_max) s_max = nc;
        if (nc < s_min) s_min = nc;
    }

    const double tau_bd = lanczos_breakdown_threshold(d, sigma_scale);

    // Step B: Pre-scaled CholeskyQR2 fast path for well-conditioned full-rank blocks.
    if (s_max > 0.0 && s_min > tau_bd) {
        arma::mat W_cand;
        lanczos_divide_mat(W, s_max, W_cand, eng, pol);
        arma::mat R_cand;
        const bool used_qr = be.orthonormalize(W_cand, &R_cand);

        double r_min = std::numeric_limits<double>::infinity();
        double r_max = 0.0;
        for (arma::uword c = 0; c < b_w; ++c) {
            const double rcc = R_cand(c, c);
            if (rcc < r_min) r_min = rcc;
            if (rcc > r_max) r_max = rcc;
        }

        bool fast_ok = !used_qr && std::isfinite(r_min) && (s_max * r_min > tau_bd);
        if (fast_ok && j > 0) {
            bool need_reorth = (r_min < 0.1 * r_max);
            if (!need_reorth) {
                for (arma::uword c = 0; c < b_w; ++c) {
                    if (s_max * R_cand(c, c) < 0.5 * col_norms[c]) {
                        need_reorth = true;
                        break;
                    }
                }
            }
            if (need_reorth) {
                arma::mat E;
                be.project_out_block(Q, j, W_cand, H_out != nullptr ? &E : nullptr);
                arma::mat R_2;
                const bool used_qr2 = be.orthonormalize(W_cand, &R_2);
                double r2_min = std::numeric_limits<double>::infinity();
                for (arma::uword c = 0; c < b_w; ++c) {
                    if (R_2(c, c) < r2_min) r2_min = R_2(c, c);
                }
                if (used_qr2 || !std::isfinite(r2_min) || r2_min < 0.5) {
                    fast_ok = false;
                } else {
                    if (H_out != nullptr) {
                        kernels::gemm_small(E, R_cand, H.memptr(), s_max, 1.0, eng, pol);
                    }
                    arma::mat R_prod(b_w, b_w, arma::fill::none);
                    kernels::gemm_small(R_2, R_cand, R_prod.memptr(), 1.0, 0.0, eng, pol);
                    for (arma::uword col = 0; col < b_w; ++col) {
                        for (arma::uword row = col + 1; row < b_w; ++row) {
                            R_prod(row, col) = 0.0;
                        }
                    }
                    R_cand = std::move(R_prod);
                }
            }
        }

        if (fast_ok) {
            if (in_place) {
                std::copy_n(W_cand.memptr(), static_cast<std::size_t>(d) * b_w, Q.colptr(j));
            } else {
                *Q_out = std::move(W_cand);
            }
            if (H_out != nullptr) {
                *H_out = std::move(H);
            }
            if (R_out != nullptr) {
                double* rp = R_cand.memptr();
                for (arma::uword idx = 0; idx < R_cand.n_elem; ++idx) {
                    rp[idx] *= s_max;
                }
                *R_out = std::move(R_cand);
            }
            return;
        }
    }

    // Step C: Column-wise DGKS fallback with rank-revealing breakdown recovery.
    if (!in_place) {
        Q_out->set_size(d, b_w);
    }
    arma::mat R_new(b_w, b_w, arma::fill::zeros);
    arma::mat w_col(d, 1, arma::fill::none);

    for (arma::uword c = 0; c < b_w; ++c) {
        std::copy_n(W.colptr(c), d, w_col.memptr());
        double rho = 0.0;

        if (in_place) {
            const arma::uword active = j + c;
            if (active > 0) {
                arma::mat h_col;
                be.project_out_block(Q, active, w_col, &h_col);
                if (j > 0 && H_out != nullptr) {
                    double* hc = H.colptr(c);
                    for (arma::uword r = 0; r < j; ++r) {
                        hc[r] += h_col(r, 0);
                    }
                }
                double* rc = R_new.colptr(c);
                for (arma::uword r = 0; r < c; ++r) {
                    rc[r] = h_col(j + r, 0);
                }
            }
            rho = kernels::norm2(w_col.memptr(), d_i64, eng, pol);
        } else {
            double* h_old_ptr = (j > 0 && H_out != nullptr) ? H.colptr(c) : nullptr;
            double* h_new_ptr = (c > 0) ? R_new.colptr(c) : nullptr;
            rho = lanczos_project_vec_coupled(Q, j, *Q_out, c,
                                              w_col.memptr(), d, h_old_ptr, h_new_ptr, eng, pol);
        }

        if (!std::isfinite(rho)) {
            throw std::runtime_error("Lanczos SVD: non-finite column norm in breakdown fallback");
        }

        double* dst_col = in_place ? Q.colptr(j + c) : Q_out->colptr(c);
        if (rho > tau_bd) {
            R_new(c, c) = rho;
            lanczos_divide_vec(w_col.memptr(), d_i64, rho, dst_col, eng, pol);
        } else {
            R_new(c, c) = 0.0;
            if (in_place) {
                lanczos_generate_breakdown_vec(Q, j + c, Q, 0, d, rng, dst_col, eng, pol);
            } else {
                lanczos_generate_breakdown_vec(Q, j, *Q_out, c, d, rng, dst_col, eng, pol);
            }
        }
    }

    if (H_out != nullptr) {
        *H_out = std::move(H);
    }
    if (R_out != nullptr) {
        *R_out = std::move(R_new);
    }
}

// Rectangular adjoint residual factorization for 0 < b_out = d_small - w_cur < b_cur.
// Projects F (d_small x b_cur) off V(:, 0 : w_cur - 1) and computes orthonormal
// V_next (d_small x b_out) and R_next (b_out x b_cur) such that F_perp ≈ V_next * R_next.
template <class Backend>
void lanczos_factor_rectangular_residual(Backend& be, const arma::mat& V, arma::uword w_cur,
                                         arma::mat& F, arma::uword b_out, double sigma_scale,
                                         std::mt19937_64& rng, arma::mat& V_next, arma::mat& R_next) {
    const arma::uword d = F.n_rows;
    const arma::uword b_w = F.n_cols;
    const auto d_i64 = static_cast<std::int64_t>(d);
    const kernels::Engine eng = be.engine();
    const ExecutionPolicy pol = be.execution_policy();

    // Step A: Inter-block projection against V(:, 0 : w_cur - 1).
    if (w_cur > 0) {
        be.project_out_block(V, w_cur, F, nullptr);
    }

    const double f_max = lanczos_max_col_norm2(F, eng, pol);
    const double tau_bd = lanczos_breakdown_threshold(d, sigma_scale);

    arma::mat U_F;
    arma::uword r_F = 0;
    if (f_max > tau_bd) {
        arma::mat F_hat;
        lanczos_divide_mat(F, f_max, F_hat, eng, pol);
        arma::vec s_F;
        arma::mat V_F;
        if (!be.svd_projected(F_hat, U_F, s_F, V_F)) {
            throw std::runtime_error("Lanczos SVD: SVD of the projected matrix failed");
        }
        const double scaled_tau = tau_bd / f_max;
        for (arma::uword i = 0; i < s_F.n_elem && r_F < b_out; ++i) {
            if (s_F(i) > scaled_tau) {
                ++r_F;
            } else {
                break;
            }
        }
    }

    V_next.set_size(d, b_out);
    std::vector<bool> is_signal(b_out, false);
    const double tau_unit = std::sqrt(std::numeric_limits<double>::epsilon());
    arma::vec u_col(d, arma::fill::none);

    for (arma::uword c = 0; c < r_F; ++c) {
        std::copy_n(U_F.colptr(c), d, u_col.memptr());
        const double u_norm = lanczos_project_vec_coupled(V, w_cur, V_next, c,
                                                          u_col.memptr(), d, nullptr, nullptr, eng, pol);
        if (u_norm > tau_unit) {
            lanczos_divide_vec(u_col.memptr(), d_i64, u_norm, V_next.colptr(c), eng, pol);
            is_signal[c] = true;
        } else {
            lanczos_generate_breakdown_vec(V, w_cur, V_next, c, d, rng, V_next.colptr(c), eng, pol);
            is_signal[c] = false;
        }
    }
    for (arma::uword c = r_F; c < b_out; ++c) {
        lanczos_generate_breakdown_vec(V, w_cur, V_next, c, d, rng, V_next.colptr(c), eng, pol);
        is_signal[c] = false;
    }

    R_next.set_size(b_out, b_w);
    kernels::gram_cross(V_next, F, R_next.memptr(), eng, pol);
    for (arma::uword c = 0; c < b_out; ++c) {
        if (!is_signal[c]) {
            for (arma::uword col = 0; col < b_w; ++col) {
                R_next(c, col) = 0.0;
            }
        }
    }
}

// Guarded retained Ritz dimension r in [k, min(w_cur - 1, w - b_next)] with cluster protection.
inline arma::uword lanczos_choose_retained_dim(arma::uword k, arma::uword b, arma::uword w,
                                               arma::uword w_cur, arma::uword b_next,
                                               const arma::vec& s_B) {
    const arma::uword r_max = std::min(w_cur - 1, w - b_next);
    const arma::uword g_min = std::max<arma::uword>(8, b);
    const arma::uword r_want = ((k + g_min + b - 1) / b) * b;
    const arma::uword r_two_blk = (w >= k + 2 * b_next) ? (w - 2 * b_next) : k;
    const arma::uword r_base = std::min(r_max, std::max(k, std::min(r_want, r_two_blk)));

    const arma::uword r_cluster_cap = std::min(r_max, r_two_blk);
    arma::uword r = r_base;
    while (r < r_cluster_cap &&
           s_B(k - 1) > 0.0 &&
           s_B(r - 1) > 0.0 &&
           s_B(r) > 0.999 * s_B(r - 1) &&
           s_B(r) > 0.99 * s_B(k - 1)) {
        ++r;
    }
    return r;
}

} // namespace detail

/// @brief Compute truncated SVD via Thick-Restart Block Golub-Kahan-Lanczos.
///
/// @tparam Backend Product/block backend matching the CpuOperatorBackend concept.
/// @param be  Backend holding the m x n operator and execution policy/engine.
/// @param opt Solver options (rank, block size, workspace, restarts, tolerance, seed, verbosity).
/// @return Structured SVDResult {U, sigma, V, diagnostics}, oriented with orient_svd.
template <class Backend>
SVDResult lanczos(Backend& be, const LanczosOptions& opt) {
    const arma::uword m = be.rows();
    const arma::uword n = be.cols();

    // 1. Input validation and cancellation scope.
    check_svd_request(m, n, opt.k, "Lanczos SVD");
    check_svd_axis_dimensions(m, n, "Lanczos SVD");
    if (opt.block_size < 1) {
        throw std::invalid_argument("Lanczos SVD: block_size must be at least 1");
    }
    if (opt.work < 0) {
        throw std::invalid_argument("Lanczos SVD: work must be non-negative");
    }
    if (!std::isfinite(opt.tol) || opt.tol < 0.0) {
        throw std::invalid_argument("Lanczos SVD: tol must be finite and non-negative");
    }
    const int max_restarts = (opt.max_restarts <= 0) ? 1000 : opt.max_restarts;
    const CancellationScope cancel_scope(effective_token(be.execution_policy()));
    cancellation_point();

    // 2. Orientation normalization and 64-bit subspace sizing.
    const bool transposed = (m < n);
    const arma::uword d_small = std::min(m, n);
    const arma::uword d_large = std::max(m, n);
    const arma::uword k = std::max<arma::uword>(
        1, std::min<arma::uword>(static_cast<arma::uword>(opt.k), d_small - 1));
    const arma::uword b0 = static_cast<arma::uword>(opt.block_size);

    const arma::uword g_min = std::max<arma::uword>(8, b0);
    const arma::uword r_align = ((k + g_min + b0 - 1) / b0) * b0;
    const arma::uword n_exp = std::max<arma::uword>(3, (16 + b0 - 1) / b0);
    const arma::uword w_raw = (opt.work == 0)
                                  ? (r_align + n_exp * b0)
                                  : std::max<arma::uword>(static_cast<arma::uword>(opt.work), k + 1);
    const arma::uword w = std::min(w_raw, d_small);
    const arma::uword b = (w == d_small) ? std::min(b0, w) : std::min(b0, w - k);

    // Pre-allocation workspace addressability guard.
    constexpr arma::uword kMaxDoubles =
        static_cast<arma::uword>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(double);
    if (d_large > kMaxDoubles / w) {
        throw std::length_error("Lanczos SVD: workspace exceeds addressable memory");
    }

    if (opt.verbose) {
        stdout_printf("Lanczos -- A: %llu x %llu, k=%llu, b=%llu, w=%llu\n",
                      static_cast<unsigned long long>(m),
                      static_cast<unsigned long long>(n),
                      static_cast<unsigned long long>(k),
                      static_cast<unsigned long long>(b),
                      static_cast<unsigned long long>(w));
        FLUSH;
    }

    const kernels::Engine eng = be.engine();
    const ExecutionPolicy pol = be.execution_policy();

    const auto forward_op = [&](const arma::mat& X, arma::mat& Y) {
        cancellation_point();
        if (transposed) {
            be.At(X, Y);
        } else {
            be.A(X, Y);
        }
    };
    const auto adjoint_op = [&](const arma::mat& Y, arma::mat& Z) {
        cancellation_point();
        if (transposed) {
            be.A(Y, Z);
        } else {
            be.At(Y, Z);
        }
    };

    // 3. Allocate workspace and initialize Cycle 0.
    arma::mat U(d_large, w, arma::fill::zeros);
    arma::mat V(d_small, w, arma::fill::zeros);
    arma::mat B(w, w, arma::fill::zeros);

    std::mt19937_64 rng(opt.seed);
    arma::mat V_init(d_small, b, arma::fill::none);
    fill_standard_normal(V_init.memptr(), V_init.n_elem, rng);
    arma::mat V_next;
    detail::lanczos_orthonormalize_block(be, V, 0, V_init, /*in_place=*/false, &V_next,
                                         nullptr, nullptr, 0.0, rng);

    arma::uword w_cur = 0;
    arma::uword b_next = b;
    double sigma_scale = 0.0;
    int n_restarts = 0;
    std::int64_t n_matvec = 0;

    arma::mat W;
    arma::mat F;
    arma::mat H;
    arma::mat R_cur;
    arma::mat R_next;
    arma::mat U_B, V_B;
    arma::vec s_B;
    arma::uword n_conv = 0;
    double max_res = 0.0;

    const auto finalize_output = [&](bool converged) -> SVDResult {
        const arma::mat U_B_k = U_B.head_cols(k);
        const arma::mat V_B_k = V_B.head_cols(k);
        arma::mat U_tilde = be.expand(std::move(U), w_cur, U_B_k);
        arma::mat V_tilde = be.expand(std::move(V), w_cur, V_B_k);

        SVDResult out;
        out.sigma = s_B.head(k);
        if (transposed) {
            out.U = std::move(V_tilde);
            out.V = std::move(U_tilde);
        } else {
            out.U = std::move(U_tilde);
            out.V = std::move(V_tilde);
        }
        orient_svd(out.U, out.V);
        out.diagnostics.converged = converged;
        out.diagnostics.n_restarts = n_restarts;
        out.diagnostics.n_matvec = n_matvec;
        return out;
    };

    // 4. Main thick-restart loop.
    for (;;) {
        // 4a. Inner block expansion loop.
        while (w_cur + b_next <= w) {
            const arma::uword j = w_cur;
            const arma::uword b_cur = b_next;

            // Place queued orthonormal block into V(:, j : j + b_cur - 1).
            std::copy_n(V_next.memptr(), static_cast<std::size_t>(d_small) * b_cur, V.colptr(j));
            const arma::mat V_cur(V.colptr(j), d_small, b_cur, /*copy_aux_mem=*/false, /*strict=*/true);

            // Forward step: W = A_eff * V_cur.
            forward_op(V_cur, W);
            n_matvec += static_cast<std::int64_t>(b_cur);
            sigma_scale = std::max(sigma_scale, detail::lanczos_max_col_norm2(W, eng, pol));

            detail::lanczos_orthonormalize_block(be, U, j, W, /*in_place=*/true, nullptr,
                                                 j > 0 ? &H : nullptr, &R_cur, sigma_scale, rng);

            const arma::uword j_new = j + b_cur;
            if (j > 0) {
                for (arma::uword col = 0; col < b_cur; ++col) {
                    std::copy_n(H.colptr(col), j, B.colptr(j + col));
                }
                for (arma::uword col = 0; col < j; ++col) {
                    std::fill_n(B.colptr(col) + j, b_cur, 0.0);
                }
            }
            for (arma::uword col = 0; col < b_cur; ++col) {
                std::copy_n(R_cur.colptr(col), b_cur, B.colptr(j + col) + j);
            }
            w_cur = j_new;

            // Adjoint step: F = A_eff' * U_cur.
            const arma::uword b_rem = d_small - w_cur;
            if (b_rem == 0) {
                b_next = 0;
                R_next.set_size(0, b_cur);
            } else {
                b_next = std::min(b_cur, b_rem);
                const arma::mat U_cur(U.colptr(j), d_large, b_cur, /*copy_aux_mem=*/false, /*strict=*/true);
                adjoint_op(U_cur, F);
                n_matvec += static_cast<std::int64_t>(b_cur);
                sigma_scale = std::max(sigma_scale, detail::lanczos_max_col_norm2(F, eng, pol));

                if (b_next == b_cur) {
                    detail::lanczos_orthonormalize_block(be, V, w_cur, F, /*in_place=*/false, &V_next,
                                                         nullptr, &R_next, sigma_scale, rng);
                } else {
                    detail::lanczos_factor_rectangular_residual(be, V, w_cur, F, b_next,
                                                                sigma_scale, rng, V_next, R_next);
                }
            }

            // Projected SVD and convergence check.
            const bool at_cycle_end = (w_cur == d_small) || (w_cur + b_next > w);
            const bool check_now = at_cycle_end || (w_cur >= k + b) || (n_restarts > 0 && w_cur >= k);
            if (check_now) {
                arma::mat B_cur(w_cur, w_cur, arma::fill::none);
                for (arma::uword col = 0; col < w_cur; ++col) {
                    std::copy_n(B.colptr(col), w_cur, B_cur.colptr(col));
                }

                double b_max = 0.0;
                const double* b_ptr = B_cur.memptr();
                for (arma::uword idx = 0; idx < B_cur.n_elem; ++idx) {
                    const double val = b_ptr[idx];
                    if (!std::isfinite(val)) {
                        throw std::runtime_error("Lanczos SVD: SVD of the projected matrix failed");
                    }
                    const double aval = std::abs(val);
                    if (aval > b_max) b_max = aval;
                }

                if (b_max == 0.0) {
                    U_B.eye(w_cur, w_cur);
                    s_B.zeros(w_cur);
                    V_B.eye(w_cur, w_cur);
                } else {
                    arma::mat B_scaled(w_cur, w_cur, arma::fill::none);
                    double* bs = B_scaled.memptr();
                    for (arma::uword idx = 0; idx < B_cur.n_elem; ++idx) {
                        bs[idx] = b_ptr[idx] / b_max;
                    }
                    if (!be.svd_projected(B_scaled, U_B, s_B, V_B)) {
                        throw std::runtime_error("Lanczos SVD: SVD of the projected matrix failed");
                    }
                    for (arma::uword idx = 0; idx < s_B.n_elem; ++idx) {
                        s_B(idx) *= b_max;
                        if (!std::isfinite(s_B(idx))) {
                            throw std::runtime_error("Lanczos SVD: singular value overflow");
                        }
                    }
                }
                if (!s_B.is_empty() && s_B(0) > sigma_scale) {
                    sigma_scale = s_B(0);
                }

                n_conv = 0;
                max_res = 0.0;
                if (w_cur >= k) {
                    if (b_next == 0) {
                        n_conv = k;
                        max_res = 0.0;
                    } else {
                        // Exact adjoint residual norm: ||R_next * U_B(w_cur - b_cur : w_cur - 1, i)||_2.
                        arma::mat U_B_tail(b_cur, k, arma::fill::none);
                        const arma::uword row0 = w_cur - b_cur;
                        for (arma::uword col = 0; col < k; ++col) {
                            std::copy_n(U_B.colptr(col) + row0, b_cur, U_B_tail.colptr(col));
                        }
                        arma::mat Res(b_next, k, arma::fill::none);
                        kernels::gemm_small(R_next, U_B_tail, Res.memptr(), 1.0, 0.0, eng, pol);

                        const double res_thresh = opt.tol * s_B(0);
                        const auto b_next_i64 = static_cast<std::int64_t>(b_next);
                        for (arma::uword col = 0; col < k; ++col) {
                            const double rn = kernels::norm2(Res.colptr(col), b_next_i64, eng, pol);
                            if (!std::isfinite(rn)) {
                                throw std::runtime_error("Lanczos SVD: non-finite residual norm");
                            }
                            if (rn > max_res) max_res = rn;
                            if (rn <= res_thresh) ++n_conv;
                        }
                    }

                    if (n_conv == k) {
                        if (opt.verbose && n_restarts > 0) {
                            stderr_printf("\n");
                            FLUSH;
                        }
                        return finalize_output(true);
                    }
                }
            }

            if (at_cycle_end) {
                break;
            }
        }

        // 4b. Pre-restart iteration-limit check: return valid partial SVD from live basis.
        if (n_restarts >= max_restarts) {
            if (opt.verbose) {
                const double rel_res = (!s_B.is_empty() && s_B(0) > 0.0) ? (max_res / s_B(0)) : max_res;
                stderr_printf("\nLanczos SVD did not converge after %d/%d restarts "
                              "(%llu/%llu converged, max_rel_res=%.2e)\n",
                              n_restarts, max_restarts,
                              static_cast<unsigned long long>(n_conv),
                              static_cast<unsigned long long>(k),
                              rel_res);
                FLUSH;
            }
            return finalize_output(false);
        }

        if (opt.verbose) {
            const double rel_res = (!s_B.is_empty() && s_B(0) > 0.0) ? (max_res / s_B(0)) : max_res;
            stderr_printf("\r\tRestart %d/%d: converged %llu/%llu (max_rel_res=%.2e)",
                          n_restarts + 1, max_restarts,
                          static_cast<unsigned long long>(n_conv),
                          static_cast<unsigned long long>(k),
                          rel_res);
            FLUSH;
        }

        // 4c. Guarded thick restart: compact U and V in place and reset B = diag(s_B(0 : r - 1)).
        const arma::uword r = detail::lanczos_choose_retained_dim(k, b, w, w_cur, b_next, s_B);
        be.compact_basis(U, w_cur, U_B.head_cols(r));
        be.compact_basis(V, w_cur, V_B.head_cols(r));
        B.zeros();
        for (arma::uword i = 0; i < r; ++i) {
            B(i, i) = s_B(i);
        }
        w_cur = r;
        ++n_restarts;
    }
}

} // namespace actionet

#endif // ACTIONET_LANCZOS_DRIVER_HPP
