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
// (std::invalid_argument), and so are indptr (non-decreasing from 0 to nnz) and
// the range of the indices that a kernel uses to address the dense operand.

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

// Per-group sums; negative labels are skipped, labels >= n_levels throw.
//   axis 0: labels index rows;    G(j, g) = sum of A(i, j) over i with labels(i) == g; G is cols x n_levels.
//   axis 1: labels index columns; G(i, g) = sum of A(i, j) over j with labels(j) == g; G is rows x n_levels.
// G equals A^T D (axis 0) or A D (axis 1) for the one-hot indicator D of labels.
arma::mat group_sum(const SparseView& A, const arma::Col<arma::sword>& labels, arma::uword n_levels, int axis,
                    const ExecutionPolicy& pol = {});

// Sums of the stored values (of their squares) per row or column, in increasing
// inner index.  row_sums and row_sum_sq match Armadillo's sum(S, 1) and
// sum(square(S), 1) bitwise.  col_sums equals spmm_t with a column of ones;
// Armadillo's sum(S, 0) uses two interleaved accumulators instead.
arma::vec row_sums(const SparseView& A, const ExecutionPolicy& pol = {});
arma::vec col_sums(const SparseView& A, const ExecutionPolicy& pol = {});
arma::vec row_sum_sq(const SparseView& A, const ExecutionPolicy& pol = {});
arma::vec col_sum_sq(const SparseView& A, const ExecutionPolicy& pol = {});

// ---- Blocks ------------------------------------------------------------------
//
// The kernels above on a matrix that is processed in consecutive blocks of its outer slices
// (rows of a CSR matrix, columns of a CSC matrix), as the backed operators read it.  A block is a
// SparseView of those slices: A.outer() slices, indptr from 0 to the block's nnz, and the full
// inner dimension.
//
//   - same format (CSR: A X, row sums, group_sum axis 1; CSC: A^T X, column sums, group_sum axis 0):
//     a block writes its own output rows.  The output pointer addresses the block's first output
//     row, and X or the labels, which the block's indices select, address source index 0.
//   - cross format (CSR: A^T X, column sums, group_sum axis 0; CSC: A X, row sums, group_sum axis 1):
//     a block adds its terms to the output.  The output pointer addresses output row 0 of the whole
//     output, which holds the sum over the earlier blocks: the caller zeroes it before the first
//     block.  X or the labels address the entry of the block's first slice.  Needs canonical A.
//
// Every output element receives the additions of the whole-matrix kernel in the same order, so
// blocks processed in order, one call after the other, give the bits of spmm, spmm_t, group_sum
// and the sums on the whole matrix, for every partition into blocks, thread count and output
// layout.
//
// A cross-format block adds straight into an output stored by row (rs == width, and cs == 1 or
// width == 1): the call costs the block's nonzeros, not the size of the output.  Other layouts
// are read and written back once per block.
//
// The block is checked as in the kernels above.  Pointers are not: they must cover the rows
// described here, and labels must be below n_levels (group_sum checks that; a caller of
// group_sum_block checks its labels once per product).

// Element c of output row r is y[r * rs + c * cs]: {Y.memptr() + r0, 1, n} addresses a
// column-major n x w output from row r0, {Yt.memptr() + r0 * w, w, 1} a row-major one (the
// w x n matrix Yt).
struct BlockOutput {
    double* y;
    int64_t rs;
    int64_t cs;
};

// X as rows of k contiguous doubles, the layout the kernels read: X itself when it already is
// (C-contiguous float64, or a float64 vector with unit stride), else a packed copy.  Row r
// starts at data() + r * k.  Build it once per product.
//
// A copy starts on a cache line boundary (Armadillo aligns to 32 bytes), so that a row of 8
// columns is one line: the same-format gather with rows across two lines is 1.5x slower.
struct PackedRows {
    arma::mat owned;                   // storage of the copy; empty when X is used in place
    int64_t offset = 0;                // the copy starts at owned.memptr() + offset
    const double* borrowed = nullptr;  // X's buffer when it is used in place, valid while X is
    int64_t k = 0;

    const double* data() const noexcept { return borrowed != nullptr ? borrowed : owned.memptr() + offset; }
};
PackedRows pack_rows(const DenseView& X, const ExecutionPolicy& pol = {});

// One block of spmm (transpose = false) or spmm_t (transpose = true) with a k-column X; the
// output is (output rows) x k.  xt: rows of X packed as in PackedRows, from row 0 (same format)
// or from the row of the block's first slice (cross format).
void spmm_block(const SparseView& A, const double* xt, int64_t k, bool transpose, const BlockOutput& out,
                const ExecutionPolicy& pol = {});

// One block of group_sum; the output is (output rows) x n_levels.  labels: from source index 0
// (same format) or from the block's first slice (cross format); negative labels are skipped.
void group_sum_block(const SparseView& A, const arma::sword* labels, int64_t n_levels, int axis,
                     const BlockOutput& out, const ExecutionPolicy& pol = {});

// One block of col_sums (over_cols) or row_sums, or with square of col_sum_sq or row_sum_sq.
// y: the block's first output element (same format) or element 0 of the whole output (cross
// format).
void sums_block(const SparseView& A, bool over_cols, bool square, double* y, const ExecutionPolicy& pol = {});

} // namespace actionet::kernels

#endif //ACTIONET_KERNELS_SPARSE_KERNELS_HPP
