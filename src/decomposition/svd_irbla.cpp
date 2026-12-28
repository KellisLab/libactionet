// Singular value decomposition (SVD) algorithms
// IRLB implementation.
#include "decomposition/svd_irbla.hpp"
#include "core/parallel.hpp"
#include "kernels/dense_kernels.hpp"
#include "utils_internal/utils_decomp.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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
    const auto engine = A.products_use_blas() ? kernels::Engine::Blas : kernels::Engine::Team;
    const auto apply = [&](char transpose, const double* x, double* out) {
        cancellation_point();
        ++n_matvec;
        operator_matvec(transpose, A, x, out);
    };

    // Column strides of the m x work, n x work and work x work buffers.
    const std::ptrdiff_t m_stride = m;
    const std::ptrdiff_t n_stride = n;
    const std::ptrdiff_t work_stride = work;
    const size_t m_work = static_cast<size_t>(m) * work;
    const size_t n_work = static_cast<size_t>(n) * work;
    const size_t work_sq = static_cast<size_t>(work) * work;
    // project_out's scratch: one entry per basis column.
    const size_t lwork = static_cast<size_t>(work);

    std::vector<double> V_buf(n_work);
    std::vector<double> V1_buf(n_work);
    std::vector<double> U1_buf(m_work);
    std::vector<double> W_buf(m_work);
    std::vector<double> F_buf(n);
    std::vector<double> B_buf(work_sq);
    std::vector<double> BU_buf(work_sq);
    std::vector<double> BV_buf(work_sq);
    std::vector<double> BS_buf(work);
    std::vector<double> res_buf(work);
    std::vector<double> T_buf(lwork);
    std::vector<double> svratio_buf(work);

    double* V = V_buf.data();
    double* V1 = V1_buf.data();
    double* U1 = U1_buf.data();
    double* W = W_buf.data();
    double* F = F_buf.data();
    double* B = B_buf.data();
    double* BU = BU_buf.data();
    double* BV = BV_buf.data();
    double* BS = BS_buf.data();
    double* res = res_buf.data();
    double* T = T_buf.data();
    double* svratio = svratio_buf.data();

    arma::mat tmp(B, work, work, false);
    arma::mat BUmat(BU, work, work, false);
    arma::vec BSvec(BS, work, false);
    arma::mat BVmat(BV, work, work, false);

    double S = 0, R_F = 0;
    // Norm of F, the residual of the last step.
    double F_norm = 0;
    int jj, kk;
    int converged = 0;
    int j, k = 0;
    int iter = 0;
    double Smax = 0;

    // Column c of a basis, and its first c columns.
    const auto V_col = [&](int c) { return V + c * n_stride; };
    const auto W_col = [&](int c) { return W + c * m_stride; };
    const auto V_first = [&](int c) { return kernels::ColumnMajor(V, n, c); };
    const auto W_first = [&](int c) { return kernels::ColumnMajor(W, m, c); };

    std::memset(B, 0, work_sq * sizeof(double));
    std::memset(svratio, 0, work * sizeof(double));

    std::mt19937_64 rng(seed);
    fill_standard_normal(V, n, rng);

    /* Main iteration */
    while (iter < iters) {
        j = 0;

        if (iter == 0)
            kernels::scaled_copy(V, n, 1.0 / kernels::norm2(V, n, engine), V, engine);
        else
            j = k;

        apply('n', V_col(j), W_col(j));
        S = kernels::project_out(W_first(j), W_col(j), T, 0.0, nullptr, engine);
        b_max = std::max(b_max, S);
        if (is_breakdown(S)) {
            fill_standard_normal(W_col(j), m, rng);
            const double norm = kernels::project_out(W_first(j), W_col(j), T, 0.0, nullptr, engine);
            kernels::scaled_copy(W_col(j), m, 1.0 / norm, W_col(j), engine);
            S = 0;
        } else {
            kernels::scaled_copy(W_col(j), m, 1.0 / S, W_col(j), engine);
        }

        /* The Lanczos process */
        while (j < work) {
            apply('t', W_col(j), F);
            F_norm = kernels::project_out(V_first(j + 1), F, T, -S, V_col(j), engine);
            B[j * work_stride + j] = S;

            if (j + 1 < work) {
                R_F = F_norm;
                b_max = std::max(b_max, R_F);

                double norm = R_F;
                if (is_breakdown(R_F)) {
                    fill_standard_normal(F, n, rng);
                    norm = kernels::project_out(V_first(j + 1), F, T, 0.0, nullptr, engine);
                    R_F = 0;
                }

                kernels::scaled_copy(F, n, 1.0 / norm, V_col(j + 1), engine);
                B[(j + 1) * work_stride + j] = R_F;

                apply('n', V_col(j + 1), W_col(j + 1));
                S = kernels::project_out(W_first(j + 1), W_col(j + 1), T, -R_F, W_col(j), engine);
                b_max = std::max(b_max, S);

                norm = S;
                if (is_breakdown(S)) {
                    fill_standard_normal(W_col(j + 1), m, rng);
                    norm = kernels::project_out(W_first(j + 1), W_col(j + 1), T, 0.0, nullptr, engine);
                    S = 0;
                }
                kernels::scaled_copy(W_col(j + 1), m, 1.0 / norm, W_col(j + 1), engine);
            }

            j++;
        }

        const bool ok = engine == kernels::Engine::Blas ? arma::svd(BUmat, BSvec, BVmat, tmp, "dc")
                                                        : svd_lanczos(tmp, iter == 0 ? 0 : k, BUmat, BSvec, BVmat);
        if (!ok) {
            throw std::runtime_error("IRLB: small SVD failed at restart " + std::to_string(iter));
        }

        R_F = is_breakdown(F_norm) ? 0.0 : F_norm;
        if (R_F != 0.0)
            kernels::scaled_copy(F, n, 1.0 / R_F, F, engine);

        for (jj = 0; jj < j; ++jj) {
            if (BS[jj] > Smax)
                Smax = BS[jj];
            svratio[jj] = BS[jj] > 0.0 ? std::fabs(svratio[jj] - BS[jj]) / BS[jj] : 0.0;
        }

        for (kk = 0; kk < j; ++kk)
            res[kk] = R_F * BU[kk * work_stride + (j - 1)];

        irlb_convtests(j, dim, tol, svtol, Smax, svratio, res, &k, &converged, S);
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

        for (jj = 0; jj < j; ++jj)
            svratio[jj] = BS[jj];

        // The leading k Ritz vectors replace the basis; the columns after them are refilled.
        kernels::gemm_small(V_first(work), BVmat.head_cols(k), V1, engine);
        std::swap(V, V1);
        std::copy_n(F, n, V_col(k));

        std::memset(B, 0, work_sq * sizeof(double));
        for (jj = 0; jj < k; ++jj) {
            B[jj * work_stride + jj] = BS[jj];
            B[k * work_stride + jj] = res[jj];
        }

        kernels::gemm_small(W_first(work), BUmat.head_cols(k), U1, engine);
        std::swap(W, U1);
        iter++;
    }

    /* Results */
    SVDResult out;
    out.sigma = arma::vec(BS, dim);
    out.U.set_size(m, dim);
    out.V.set_size(n, dim);
    kernels::gemm_small(W_first(work), BUmat.head_cols(dim), out.U.memptr(), engine);
    kernels::gemm_small(V_first(work), BVmat.head_cols(dim), out.V.memptr(), engine);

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
