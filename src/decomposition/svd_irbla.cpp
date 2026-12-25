// Singular value decomposition (SVD) algorithms
// IRLB implementation.
#include "decomposition/svd_irbla.hpp"
#include "core/parallel.hpp"
#include "utils_internal/utils_decomp.hpp"
#include "blas_deps.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace actionet {
namespace {

// BLAS-based orthogonalization: Y -= X * (X' * Y), using scratch buffer T of size xn*yn.
void irlb_orthog(double *X, double *Y, double *T, int xm, int xn, int yn) {
    double a = 1, b = 1;
    int inc = 1;
    std::memset(T, 0, static_cast<size_t>(xn) * yn * sizeof(double));
    cblas_dgemv(CblasColMajor, CblasTrans, xm, xn, a, X, xm, Y, inc, b, T, inc);
    a = -1.0;
    b = 1.0;
    cblas_dgemv(CblasColMajor, CblasNoTrans, xm, xn, a, X, xm, T, inc, b, Y, inc);
}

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

    if (*k > Bsz - 3)
        *k = Bsz - 3;

    if (*k < 1)
        *k = 1;

    *converged = 0;
}

using MatvecFn = std::function<void(char transpose, const double* x, double* out)>;

// Helper: sparse matrix-vector multiplication into raw buffer
void sparse_matvec(char transpose, const arma::sp_mat& A, const double* x, double* out) {
    if (transpose == 'n') {
        arma::vec x_vec(const_cast<double*>(x), A.n_cols, false, true);
        arma::vec out_vec(out, A.n_rows, false, true);
        out_vec = A * x_vec;
    } else {
        arma::vec x_vec(const_cast<double*>(x), A.n_rows, false, true);
        arma::vec out_vec(out, A.n_cols, false, true);
        out_vec = A.t() * x_vec;
    }
}

// Helper: dense matrix-vector multiplication into raw buffer
void dense_matvec(char transpose, const arma::mat& A, const double* x, double* out) {
    if (transpose == 'n') {
        arma::vec x_vec(const_cast<double*>(x), A.n_cols, false, true);
        arma::vec out_vec(out, A.n_rows, false, true);
        out_vec = A * x_vec;
    } else {
        arma::vec x_vec(const_cast<double*>(x), A.n_rows, false, true);
        arma::vec out_vec(out, A.n_cols, false, true);
        out_vec = A.t() * x_vec;
    }
}

// Helper: operator-backed matrix-vector multiplication into raw buffer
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

// Guard: IRLB narrows the row/col dimensions to `int` for the CBLAS calls on
// the (dim+7)-column sketch buffers. Sparse `nnz` is 64-bit clean via arma
// (see the header comment on `svdIRLB_core`), but a per-axis dimension larger
// than `INT_MAX` would silently overflow the BLAS ldm/ldn arguments.
//
// Delegates to the shared `check_svd_axis_dimensions` helper so IRLB and Halko
// throw the same exception type with the same message shape.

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
// The matvec callback abstracts over sparse, dense, and operator-backed matrices.
//
// 64-bit contract:
//   - Row/column dimensions are passed in as `int`. Callers MUST guard their
//     inputs so both dimensions fit in `INT_MAX`; this is enforced by the
//     public overloads below via `check_svd_axis_dimensions`.
//   - Sparse `nnz > INT32_MAX` is fully supported: `arma::sp_mat` uses 64-bit
//     indices under `ARMA_64BIT_WORD` (force-defined for libactionet builds in
//     `libactionet_config.hpp`), and the sparse matvec path routes through
//     `arma::sp_mat::operator*(vec)`, which is 64-bit clean. The CBLAS calls
//     inside this routine operate on the (dim+7)-column sketches and take
//     only per-axis sizes and leading dimensions, so they stay inside the
//     32-bit BLAS API. Sketch buffer sizes (`m * work`, `n * work`) and column
//     offsets are computed in 64-bit.
SVDResult svdIRLB_core(int m, int n, int dim, int iters,
                       int seed, bool verbose,
                       const char* label,
                       const MatvecFn& matvec) {
    dim = std::min(dim, std::min(m, n) - 1);
    iters = std::max(iters, 1);

    if (verbose) {
        stdout_printf("IRLB (%s) -- A: %d x %d\n", label, m, n);
        FLUSH;
    }

    double tol = 1e-05, svtol = 1e-5;

    // A new Lanczos vector shorter than this is a breakdown: only rounding error is left of it.
    // The bound follows the largest entry of B, a lower bound of the largest singular value, so
    // small-scale input doesn't break down at every step. It stays at 3e-13 for larger input.
    double b_max = 0;
    const auto is_breakdown = [&b_max](double norm) { return norm < 3e-13 * std::min(1.0, b_max); };

    // The basis cannot be wider than the smaller dimension.
    const int work = static_cast<int>(
        std::min<long long>(static_cast<long long>(dim) + 7, std::min(m, n)));
    check_irlb_workspace(m, n, work);

    std::int64_t n_matvec = 0;
    const auto apply = [&](char transpose, const double* x, double* out) {
        cancellation_point();
        ++n_matvec;
        matvec(transpose, x, out);
    };

    // Column strides of the m x work, n x work and work x work buffers.
    const std::ptrdiff_t m_stride = m;
    const std::ptrdiff_t n_stride = n;
    const std::ptrdiff_t work_stride = work;
    const size_t m_work = static_cast<size_t>(m) * work;
    const size_t n_work = static_cast<size_t>(n) * work;
    const size_t work_sq = static_cast<size_t>(work) * work;
    // irlb_orthog's scratch: one entry per basis column.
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

    double d, S, R, R_F, SS;
    double* x;
    int jj, kk;
    int converged = 0;
    int j, k = 0;
    int iter = 0;
    double Smax = 0;

    std::memset(B, 0, work_sq * sizeof(double));
    std::memset(svratio, 0, work * sizeof(double));

    double alpha = 1, beta = 0;
    int inc = 1;

    std::mt19937_64 engine(seed);
    fill_standard_normal(V, n, engine);

    /* Main iteration */
    while (iter < iters) {
        j = 0;

        if (iter == 0) {
            d = cblas_dnrm2(n, V, inc);
            d = 1 / d;
            cblas_dscal(n, d, V, inc);
        }
        else
            j = k;

        x = V + j * n_stride;
        apply('n', x, W + j * m_stride);

        if (iter > 0)
            irlb_orthog(W, W + j * m_stride, T, m, j, 1);

        S = cblas_dnrm2(m, W + j * m_stride, inc);
        SS = 1.0 / S;
        cblas_dscal(m, SS, W + j * m_stride, inc);
        b_max = std::max(b_max, S);

        /* The Lanczos process */
        while (j < work) {
            apply('t', W + j * m_stride, F);

            SS = -S;
            cblas_daxpy(n, SS, V + j * n_stride, inc, F, inc);
            irlb_orthog(V, F, T, n, j + 1, 1);

            if (j + 1 < work) {
                R_F = cblas_dnrm2(n, F, inc);
                R = 1.0 / R_F;
                b_max = std::max(b_max, R_F);

                if (is_breakdown(R_F)) {
                    fill_standard_normal(F, n, engine);

                    irlb_orthog(V, F, T, n, j + 1, 1);
                    R_F = cblas_dnrm2(n, F, inc);
                    R = 1.0 / R_F;
                    R_F = 0;
                }

                std::memmove(V + (j + 1) * n_stride, F, n * sizeof(double));
                cblas_dscal(n, R, V + (j + 1) * n_stride, inc);
                B[j * work_stride + j] = S;
                B[(j + 1) * work_stride + j] = R_F;

                x = V + (j + 1) * n_stride;
                apply('n', x, W + (j + 1) * m_stride);

                R = -R_F;
                cblas_daxpy(m, R, W + j * m_stride, inc, W + (j + 1) * m_stride, inc);

                irlb_orthog(W, W + (j + 1) * m_stride, T, m, j + 1, 1);
                S = cblas_dnrm2(m, W + (j + 1) * m_stride, inc);
                SS = 1.0 / S;
                b_max = std::max(b_max, S);

                if (is_breakdown(S)) {
                    fill_standard_normal(W + (j + 1) * m_stride, m, engine);

                    irlb_orthog(W, W + (j + 1) * m_stride, T, m, j + 1, 1);
                    S = cblas_dnrm2(m, W + (j + 1) * m_stride, inc);
                    SS = 1.0 / S;
                    cblas_dscal(m, SS, W + (j + 1) * m_stride, inc);
                    S = 0;
                }
                else
                    cblas_dscal(m, SS, W + (j + 1) * m_stride, inc);
            }
            else {
                B[j * work_stride + j] = S;
            }

            j++;
        }

        if (!arma::svd(BUmat, BSvec, BVmat, tmp, "dc")) {
            throw std::runtime_error("IRLB: small SVD failed at restart " + std::to_string(iter));
        }
        BVmat = arma::trans(BVmat);

        R_F = cblas_dnrm2(n, F, inc);
        const double residual_norm = R_F;
        R = 1.0 / R_F;
        cblas_dscal(n, R, F, inc);

        if (is_breakdown(R_F))
            R_F = 0;

        for (jj = 0; jj < j; ++jj) {
            if (BS[jj] > Smax)
                Smax = BS[jj];
            svratio[jj] = std::fabs(svratio[jj] - BS[jj]) / BS[jj];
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
        if (residual_norm <= kInvariantResidualRelTol * Smax)
            converged = 1;
        // The results are assembled from the live basis, so the last permitted iteration
        // must not restart.
        if (converged == 1 || iter + 1 >= iters) {
            break;
        }

        for (jj = 0; jj < j; ++jj)
            svratio[jj] = BS[jj];

        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, n, k, j, alpha, V, n,
                    BV, work, beta, V1, n);

        std::memmove(V, V1, static_cast<size_t>(n) * k * sizeof(double));
        std::memmove(V + k * n_stride, F, n * sizeof(double));

        std::memset(B, 0, work_sq * sizeof(double));
        for (jj = 0; jj < k; ++jj) {
            B[jj * work_stride + jj] = BS[jj];
            B[k * work_stride + jj] = res[jj];
        }

        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, k, j, alpha, W, m,
                    BU, work, beta, U1, m);

        std::memmove(W, U1, static_cast<size_t>(m) * k * sizeof(double));
        iter++;
    }

    /* Results */
    SVDResult out;
    out.sigma = arma::vec(BS, dim);
    out.U.set_size(m, dim);
    out.V.set_size(n, dim);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, dim, work, alpha, W,
                m, BU, work, beta, out.U.memptr(), m);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, n, dim, work, alpha, V,
                n, BV, work, beta, out.V.memptr(), n);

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

// --- Public overloads: thin wrappers that construct the appropriate matvec ---

SVDResult svdIRLB(const arma::sp_mat& A, int dim, int iters, int seed, bool verbose) {
    check_svd_axis_dimensions(A.n_rows, A.n_cols, "svdIRLB (sparse)");
    MatvecFn mv = [&A](char t, const double* x, double* out) {
        sparse_matvec(t, A, x, out);
    };
    return svdIRLB_core(static_cast<int>(A.n_rows), static_cast<int>(A.n_cols),
                        dim, iters, seed, verbose, "sparse", mv);
}

SVDResult svdIRLB(const arma::mat& A, int dim, int iters, int seed, bool verbose) {
    check_svd_axis_dimensions(A.n_rows, A.n_cols, "svdIRLB (dense)");
    MatvecFn mv = [&A](char t, const double* x, double* out) {
        dense_matvec(t, A, x, out);
    };
    return svdIRLB_core(static_cast<int>(A.n_rows), static_cast<int>(A.n_cols),
                        dim, iters, seed, verbose, "dense", mv);
}

SVDResult svdIRLB(const MatrixOperator& A, int dim, int iters, int seed, bool verbose) {
    check_svd_axis_dimensions(A.rows(), A.cols(), "svdIRLB (operator)");
    MatvecFn mv = [&A](char t, const double* x, double* out) {
        operator_matvec(t, A, x, out);
    };
    return svdIRLB_core(static_cast<int>(A.rows()), static_cast<int>(A.cols()),
                        dim, iters, seed, verbose, "operator", mv);
}

} // namespace actionet
