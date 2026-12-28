#ifndef ACTIONET_KERNELS_SPARSE_KERNELS_HPP
#define ACTIONET_KERNELS_SPARSE_KERNELS_HPP

// Parallel sparse-dense products and reductions over SparseView: the CPU
// product backend.
//
// Every output element is owned by one thread and accumulated in float64 in
// increasing inner index, the order of Armadillo's serial sparse-dense products
// (15.8.1, glue_times_sparse_dense).  Results are therefore identical for every
// thread count, and bitwise equal to Armadillo's sp_mat * mat, sp_mat * vec and
// sp_mat.t() * mat/vec for float64 data, except where Armadillo calls BLAS gemv:
// k >= 2 with k == (inner dimension of the product) / 100, outside an OpenMP
// region.
//
// Products below ExecutionPolicy::min_parallel_work multiply-adds (default 32768) run on the
// calling thread, larger ones on the whole team.  Sizes in between would cost more than they
// save: libgomp ends and restarts threads when the team size changes between regions (2 ms from
// 48 to 24 threads).
//
// Strategies:
//   - same format (CSR A X, CSC A^T X): gather over the outer slices;
//   - cross format (CSC A X, CSR A^T X): contiguous tiles of output rows; each
//     tile walks the outer slices in increasing order from per-slice cursors.
//     These need canonical input (sorted indices).
//
// Inputs: indptr and indices of one dtype in {int32, int64, uint64}; values
// float32, float64 or implicit ones; CSR or CSC.  Shapes and dtypes are checked
// (std::invalid_argument).  Buffer contents are not: indices must lie in range
// and indptr must be non-decreasing from 0 to nnz.

#include "libactionet_config.hpp"
#include "core/execution_policy.hpp"
#include "core/views.hpp"

#include <memory>

namespace actionet::kernels {

// Structural and dtype checks applied by every kernel.
void check_sparse_input(const SparseView& A, const char* who);

// A compressed matrix that owns its arrays (shared between copies).
struct OwnedSparse {
    SparseView view;
    std::shared_ptr<void> indptr, indices, values;
};

// Copy of A in the other format (CSR for CSC input and the reverse), in one
// parallel pass.  It keeps A's value type and implicit ones, and uses int32
// indices when nnz and both dimensions fit, so it takes 8 (float32) or 12
// (float64) bytes per nonzero.  Products with it are bitwise equal to those with A.
OwnedSparse other_format(const SparseView& A, const ExecutionPolicy& pol = {});

// Y = A X.  X: A.cols x k (any dtype and strides; C-contiguous float64 is used
// in place).  Y: A.rows x k.  Y may be X.
void spmm(const SparseView& A, const arma::mat& X, arma::mat& Y, const ExecutionPolicy& pol = {});
void spmm(const SparseView& A, const DenseView& X, arma::mat& Y, const ExecutionPolicy& pol = {});

// spmm with X and Y stored by row: Xt is k x A.cols and Yt becomes k x A.rows, so
// numpy's C-order buffers need no transpose.  Same values as spmm.  Yt must not
// overlap Xt.
void spmm_rows(const SparseView& A, const arma::mat& Xt, arma::mat& Yt, const ExecutionPolicy& pol = {});

// Y = A^T X.  X: A.rows x k.  Y: A.cols x k.
void spmm_t(const SparseView& A, const arma::mat& X, arma::mat& Y, const ExecutionPolicy& pol = {});
void spmm_t(const SparseView& A, const DenseView& X, arma::mat& Y, const ExecutionPolicy& pol = {});

void spmv(const SparseView& A, const arma::vec& x, arma::vec& y, const ExecutionPolicy& pol = {});
void spmv_t(const SparseView& A, const arma::vec& x, arma::vec& y, const ExecutionPolicy& pol = {});

// Per-group sums; negative labels are skipped, labels >= n_levels throw.
//   axis 0: labels index rows;    G(j, g) = sum of A(i, j) over i with labels(i) == g; G is cols x n_levels.
//   axis 1: labels index columns; G(i, g) = sum of A(i, j) over j with labels(j) == g; G is rows x n_levels.
// G equals A^T D (axis 0) or A D (axis 1) for the one-hot indicator D of labels.
arma::mat group_sum(const SparseView& A, const arma::Col<arma::sword>& labels, arma::uword n_levels, int axis,
                    const ExecutionPolicy& pol = {});

// Sums of the stored values (of their squares) per row or column, in increasing
// inner index.  row_sums and row_sum_sq match Armadillo's sum(S, 1) and
// sum(square(S), 1) bitwise.  col_sums equals spmv_t with a vector of ones;
// Armadillo's sum(S, 0) uses two interleaved accumulators instead.
arma::vec row_sums(const SparseView& A, const ExecutionPolicy& pol = {});
arma::vec col_sums(const SparseView& A, const ExecutionPolicy& pol = {});
arma::vec row_sum_sq(const SparseView& A, const ExecutionPolicy& pol = {});
arma::vec col_sum_sq(const SparseView& A, const ExecutionPolicy& pol = {});

} // namespace actionet::kernels

#endif //ACTIONET_KERNELS_SPARSE_KERNELS_HPP
