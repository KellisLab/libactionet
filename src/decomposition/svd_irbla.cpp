// Singular value decomposition (SVD) algorithms
// IRLB implementation.
#include "decomposition/svd_irbla.hpp"
#include "core/parallel.hpp"
#include "kernels/dense_kernels.hpp"
#include "utils_internal/utils_decomp.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace actionet {
namespace {

// Convergence test for the IRLB outer iteration.
void irlb_convtests(int Bsz, int n, double tol, double svtol, double Smax,
                    double *svratio, double *residuals, int *k, int *converged, double S) {
    int Len_res = 0;
    for (int j = 0; j < Bsz; j++) {
        if ((std::fabs(residuals[j]) < tol * Smax) && (svratio[j] < svtol))
            Len_res++;
    }

    if (Len_res >= n || S == 0) {
        *converged = 1;
        return;
    }
    if (*k < n + Len_res)
        *k = n + Len_res;

    const int max_k = std::max(n, Bsz - 3);
    if (*k > max_k)
        *k = max_k;

    if (*k < 1)
        *k = 1;

    *converged = 0;
}

// y = A x ('n') or A' x ('t') on raw buffers.
void operator_matvec(char transpose, const MatrixOperator& A,
                     const double* x, double* out) {
    if (transpose == 'n') {
        arma::vec x_vec(const_cast<double*>(x), A.cols(), false, true);
        arma::vec out_vec(out, A.rows(), false, true);
        A.matvec(x_vec, out_vec);
    } else {
        arma::vec x_vec(const_cast<double*>(x), A.rows(), false, true);
        arma::vec out_vec(out, A.cols(), false, true);
        A.rmatvec(x_vec, out_vec);
    }
}

// dst = src / norm, avoiding 1.0 / norm overflow when norm is subnormal.
void scale_inverse(const double* src, std::int64_t len, double norm, double* dst,
                   kernels::Engine engine, const ExecutionPolicy& pol) {
    const double inv = 1.0 / norm;
    if (std::isfinite(inv)) {
        kernels::scaled_copy(src, len, inv, dst, engine, pol);
    } else {
        for (std::int64_t i = 0; i < len; ++i) dst[i] = src[i] / norm;
    }
}

// The Lanczos bases are (axis length) x work buffers; their element counts must be
// addressable.
void check_irlb_workspace(int m, int n, int work) {
    constexpr size_t max_elements = static_cast<size_t>(PTRDIFF_MAX) / sizeof(double);
    const size_t rows = static_cast<size_t>(std::max(m, n));
    if (work > 0 && rows > max_elements / static_cast<size_t>(work)) {
        throw std::length_error(
            "svdIRLB: a " + std::to_string(rows) + " x " + std::to_string(work) +
            " workspace is not addressable");
    }
}

// A restart residual at most this fraction of the largest Ritz value means the Lanczos basis
// spans an invariant subspace, so the Ritz values are exact.
constexpr double kInvariantResidualRelTol = 1e-12;

// Unified IRLB core: Lanczos bidiagonalization with implicit restarts.
//
// 64-bit contract:
//   - Row/column dimensions are passed in as `int`. Callers MUST guard their
//     inputs so both dimensions fit in `INT_MAX`; this is enforced by the
//     public overload below via `check_svd_axis_dimensions`.
//   - Sparse `nnz > INT32_MAX` is fully supported: the sparse products run on the
//     64-bit-clean kernels of `kernels/sparse_kernels.hpp`. Basis buffer sizes
//     (`m * work`, `n * work`) and column offsets are computed in 64-bit.
//
// Threads: the vector operations run where the products of A run (`kernels/dense_kernels.hpp`).
// With an operator on the OpenMP team, nothing here wakes the threads of a BLAS library, and the
// result does not depend on the thread count.
SVDResult svdIRLB_core(int m, int n, int dim, int iters,
                       int seed, bool verbose,
                       const MatrixOperator& A) {
    dim = std::min(dim, std::min(m, n) - 1);
    iters = std::max(iters, 1);

    if (verbose) {
        stdout_printf("IRLB -- A: %d x %d\n", m, n);
        FLUSH;
    }

    double tol = 1e-05, svtol = 1e-5;

    // A new Lanczos vector shorter than this is a breakdown: only rounding error is left of it.
    // The bound follows the largest entry of B, a lower bound of the largest singular value, so
    // small-scale input doesn't break down at every step. It stays at 3e-13 for larger input.
    double b_max = 0;
    const auto is_breakdown = [&b_max](double norm) {
        return norm == 0.0 || norm < 3e-13 * std::min(1.0, b_max);
    };

    // The basis cannot be wider than the smaller dimension.
    const int work = static_cast<int>(
        std::min<long long>(static_cast<long long>(dim) + 7, std::min(m, n)));
    check_irlb_workspace(m, n, work);

    std::int64_t n_matvec = 0;
    const ExecutionPolicy pol = A.execution_policy();
    const auto engine = A.products_use_blas() ? kernels::Engine::Blas : kernels::Engine::Team;
    const auto apply = [&](char transpose, const double* x, double* out) {
        cancellation_point();
        ++n_matvec;
        operator_matvec(transpose, A, x, out);
    };

    const auto mu = static_cast<arma::uword>(m);
    const auto nu = static_cast<arma::uword>(n);
    const auto wu = static_cast<arma::uword>(work);

    arma::mat V_mat(nu, wu, arma::fill::none);
    arma::mat V1_mat(nu, wu, arma::fill::none);
    arma::mat U1_mat(mu, wu, arma::fill::none);
    arma::mat W_mat(mu, wu, arma::fill::none);
    arma::vec F_vec(nu, arma::fill::none);
    arma::mat B_mat(wu, wu, arma::fill::zeros);
    arma::mat BU_mat(wu, wu, arma::fill::none);
    arma::mat BV_mat(wu, wu, arma::fill::none);
    arma::vec BS_vec(wu, arma::fill::none);
    arma::vec res_vec(wu, arma::fill::none);
    arma::vec T_vec(wu, arma::fill::none);
    arma::vec svratio_vec(wu, arma::fill::zeros);

    double S = 0, R_F = 0;
    // Norm of F, the residual of the last step.
    double F_norm = 0;
    int converged = 0;
    int j, k = 0;
    int iter = 0;
    double Smax = 0;

    // Column c of a basis, and its first c columns.
    const auto V_col = [&](int c) { return V_mat.colptr(static_cast<arma::uword>(c)); };
    const auto W_col = [&](int c) { return W_mat.colptr(static_cast<arma::uword>(c)); };
    const auto V_first = [&](int c) { return kernels::ColumnMajor(V_mat.memptr(), n, c); };
    const auto W_first = [&](int c) { return kernels::ColumnMajor(W_mat.memptr(), m, c); };

    std::mt19937_64 rng(seed);
    fill_standard_normal(V_mat.memptr(), nu, rng);

    /* Main iteration */
    while (iter < iters) {
        j = 0;

        if (iter == 0)
            scale_inverse(V_mat.memptr(), n, kernels::norm2(V_mat.memptr(), n, engine, pol),
                          V_mat.memptr(), engine, pol);
        else
            j = k;

        apply('n', V_col(j), W_col(j));
        S = kernels::project_out(W_first(j), W_col(j), T_vec.memptr(), 0.0, nullptr, engine, pol);
        b_max = std::max(b_max, S);
        if (is_breakdown(S)) {
            fill_standard_normal(W_col(j), mu, rng);
            const double norm = kernels::project_out(W_first(j), W_col(j), T_vec.memptr(), 0.0, nullptr, engine, pol);
            scale_inverse(W_col(j), m, norm, W_col(j), engine, pol);
            S = 0;
        } else {
            scale_inverse(W_col(j), m, S, W_col(j), engine, pol);
        }

        /* The Lanczos process */
        while (j < work) {
            apply('t', W_col(j), F_vec.memptr());
            F_norm = kernels::project_out(V_first(j + 1), F_vec.memptr(), T_vec.memptr(), -S, V_col(j), engine, pol);
            B_mat(static_cast<arma::uword>(j), static_cast<arma::uword>(j)) = S;

            if (j + 1 < work) {
                R_F = F_norm;
                b_max = std::max(b_max, R_F);

                double norm = R_F;
                if (is_breakdown(R_F)) {
                    fill_standard_normal(F_vec.memptr(), nu, rng);
                    norm = kernels::project_out(V_first(j + 1), F_vec.memptr(), T_vec.memptr(), 0.0, nullptr, engine, pol);
                    R_F = 0;
                }

                scale_inverse(F_vec.memptr(), n, norm, V_col(j + 1), engine, pol);
                B_mat(static_cast<arma::uword>(j), static_cast<arma::uword>(j + 1)) = R_F;

                apply('n', V_col(j + 1), W_col(j + 1));
                S = kernels::project_out(W_first(j + 1), W_col(j + 1), T_vec.memptr(), -R_F, W_col(j), engine, pol);
                b_max = std::max(b_max, S);

                norm = S;
                if (is_breakdown(S)) {
                    fill_standard_normal(W_col(j + 1), mu, rng);
                    norm = kernels::project_out(W_first(j + 1), W_col(j + 1), T_vec.memptr(), 0.0, nullptr, engine, pol);
                    S = 0;
                }
                scale_inverse(W_col(j + 1), m, norm, W_col(j + 1), engine, pol);
            }

            j++;
        }

        const bool ok = engine == kernels::Engine::Blas
                            ? (arma::svd(BU_mat, BS_vec, BV_mat, B_mat, "dc") ||
                               arma::svd(BU_mat, BS_vec, BV_mat, B_mat, "std"))
                            : svd_lanczos(B_mat, iter == 0 ? 0 : static_cast<arma::uword>(k), BU_mat, BS_vec, BV_mat, pol);
        if (!ok) {
            throw std::runtime_error("IRLB: small SVD failed at restart " + std::to_string(iter));
        }

        R_F = is_breakdown(F_norm) ? 0.0 : F_norm;
        if (R_F != 0.0)
            scale_inverse(F_vec.memptr(), n, R_F, F_vec.memptr(), engine, pol);

        for (int jj = 0; jj < j; ++jj) {
            const auto ujj = static_cast<arma::uword>(jj);
            if (BS_vec(ujj) > Smax)
                Smax = BS_vec(ujj);
            svratio_vec(ujj) = BS_vec(ujj) > 0.0 ? std::fabs(svratio_vec(ujj) - BS_vec(ujj)) / BS_vec(ujj) : 0.0;
        }

        for (int kk = 0; kk < j; ++kk) {
            const auto ukk = static_cast<arma::uword>(kk);
            res_vec(ukk) = R_F * BU_mat(static_cast<arma::uword>(j - 1), ukk);
        }

        irlb_convtests(j, dim, tol, svtol, Smax, svratio_vec.memptr(), res_vec.memptr(), &k, &converged, S);
        if (k >= work)
            k = work - 1;
        // Not needed for memory safety (convtests caps k at j - 3): restarting with more than
        // dim Ritz vectors costs accuracy on real data and time on flat spectra.
        if (k > dim)
            k = dim;
        if (F_norm <= kInvariantResidualRelTol * Smax)
            converged = 1;
        // The results are assembled from the live basis, so the last permitted iteration
        // must not restart.
        if (converged == 1 || iter + 1 >= iters) {
            break;
        }

        for (int jj = 0; jj < j; ++jj) {
            const auto ujj = static_cast<arma::uword>(jj);
            svratio_vec(ujj) = BS_vec(ujj);
        }

        // The leading k Ritz vectors replace the basis; the columns after them are refilled.
        kernels::gemm_small(V_first(work), kernels::ColumnMajor(BV_mat.memptr(), work, k),
                            V1_mat.memptr(), engine, pol);
        std::swap(V_mat, V1_mat);
        std::copy_n(F_vec.memptr(), nu, V_col(k));

        B_mat.zeros();
        for (int jj = 0; jj < k; ++jj) {
            const auto ujj = static_cast<arma::uword>(jj);
            B_mat(ujj, ujj) = BS_vec(ujj);
            B_mat(ujj, static_cast<arma::uword>(k)) = res_vec(ujj);
        }

        kernels::gemm_small(W_first(work), kernels::ColumnMajor(BU_mat.memptr(), work, k),
                            U1_mat.memptr(), engine, pol);
        std::swap(W_mat, U1_mat);
        iter++;
    }

    /* Results */
    SVDResult out;
    out.sigma = BS_vec.head(static_cast<arma::uword>(dim));
    out.U.set_size(mu, static_cast<arma::uword>(dim));
    out.V.set_size(nu, static_cast<arma::uword>(dim));
    kernels::gemm_small(W_first(work), kernels::ColumnMajor(BU_mat.memptr(), work, dim),
                        out.U.memptr(), engine, pol);
    kernels::gemm_small(V_first(work), kernels::ColumnMajor(BV_mat.memptr(), work, dim),
                        out.V.memptr(), engine, pol);

    out.diagnostics.converged = (converged == 1);
    out.diagnostics.n_restarts = iter;
    out.diagnostics.n_matvec = n_matvec;

    if (converged != 1 && verbose) {
        stderr_printf("IRLB did NOT converge in %d iterations; increase max_it\n", iters);
        FLUSH;
    }

    actionet::orient_svd(out.U, out.V);
    return out;
}

} // anonymous namespace

SVDResult svdIRLB(const MatrixOperator& A, int dim, int iters, int seed, bool verbose) {
    check_svd_axis_dimensions(A.rows(), A.cols(), "svdIRLB");
    return svdIRLB_core(static_cast<int>(A.rows()), static_cast<int>(A.cols()), dim, iters, seed, verbose, A);
}

SVDResult svdIRLB(const arma::mat& A, int dim, int iters, int seed, bool verbose) {
    return svdIRLB(as_operator(A), dim, iters, seed, verbose);
}

SVDResult svdIRLB(const arma::sp_mat& A, int dim, int iters, int seed, bool verbose) {
    SparseMatrixOperator op(A);
    op.cache_transpose();
    return svdIRLB(op, dim, iters, seed, verbose);
}

} // namespace actionet
