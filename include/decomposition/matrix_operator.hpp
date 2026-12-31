// Matrix operator abstraction for out-of-memory (OOM) SVD and kernel reduction.
//
// This header defines a lightweight abstract interface for matrix-block products
// without requiring the full matrix to be materialised in memory. The primary
// consumers are the operator overloads of the randomized/Lanczos SVD algorithms
// (svd_halko.cpp, svd_lanczos.cpp), which call matmat/rmatmat repeatedly during
// iterative solves.
//
// Design notes:
//   - Calls on one operator object are not synchronized: make them from one
//     thread at a time. Implementations may parallelize inside a call with
//     OpenMP. SparseMatrixOperator runs the kernels of kernels/sparse_kernels.hpp,
//     which the bindings call with the GIL released, on views whose owners they
//     hold for the duration of the call (core/views.hpp).
//   - pybind11 consumers (actionet-python) pass concrete backed subclasses
//     (BackedSparseMatrixOperator, BackedDenseMatrixOperator) as
//     std::shared_ptr<MatrixOperator> and downcast via dispatch_backed_op()
//     in wp_utils.h; no Python-side subclass of this interface exists.
//   - Dense and sparse adapters are provided for when the matrix *is* in
//     memory but a uniform operator interface is desired (orthogonalization,
//     testing).
//   - matmat / rmatmat are pure-virtual: every subclass must provide an
//     efficient blocked implementation. The base class does not fall back to
//     looping matvec because that fallback silently penalised subclasses that
//     forgot to override. Future GPU SVD work should introduce an explicit
//     product/chunk backend instead of treating this CPU host interface as the
//     device-memory boundary.

#ifndef ACTIONET_MATRIX_OPERATOR_HPP
#define ACTIONET_MATRIX_OPERATOR_HPP

#include "libactionet_config.hpp"
#include "core/checks.hpp"
#include "core/execution_policy.hpp"
#include "core/views.hpp"
#include "core/views_arma.hpp"
#include "kernels/sparse_kernels.hpp"


namespace actionet {

    /// @brief Abstract matrix operator with forward and transpose block products.
    ///
    /// Represents a logical m × n matrix via its action on dense blocks.
    /// Subclasses must implement matmat (Y = A*X) and rmatmat (Y = A'*X).
    /// matvec and rmatvec are non-virtual 1-column wrappers over matmat and rmatmat.
    class MatrixOperator {
    public:
        virtual ~MatrixOperator() = default;

        /// @return Number of rows (m) in the logical matrix.
        virtual arma::uword rows() const = 0;

        /// @return Number of columns (n) in the logical matrix.
        virtual arma::uword cols() const = 0;

        /// @brief Compute y = A * x (1-column wrapper over matmat).
        /// @param x Input vector of length n (cols).
        /// @param y Output vector of length m (rows); will be resized if necessary.
        void matvec(const arma::vec& x, arma::vec& y) const {
            arma::mat Y;
            matmat(x, Y);
            y = std::move(Y);
        }

        /// @brief Compute y = A' * x  (1-column wrapper over rmatmat).
        /// @param x Input vector of length m (rows).
        /// @param y Output vector of length n (cols); will be resized if necessary.
        void rmatvec(const arma::vec& x, arma::vec& y) const {
            arma::mat Y;
            rmatmat(x, Y);
            y = std::move(Y);
        }

        /// @brief Compute Y = A * X for a dense block of vectors.
        ///
        /// Implementations MUST provide an efficient blocked kernel. The base
        /// class does not fall back to looping over matvec: any perf-sensitive
        /// subclass that forgot to override would silently pay O(k) matvec
        /// overhead. This remains a CPU host-matrix contract; GPU SVD work
        /// should use a separate device-aware product backend.
        virtual void matmat(const arma::mat& X, arma::mat& Y) const = 0;

        /// @brief Compute Y = A' * X for a dense block of vectors.
        ///
        /// Same contract as matmat: implementations MUST provide an efficient
        /// blocked kernel.
        virtual void rmatmat(const arma::mat& X, arma::mat& Y) const = 0;

        /// @brief Compute Y = A * P and Z = A' * Y.
        ///
        /// The default calls matmat then rmatmat. Backed operators can override
        /// it with one fused pass over the data; an override must return the
        /// bits of the two calls.
        virtual void normal_matmat(const arma::mat& P, arma::mat& Y, arma::mat& Z) const {
            matmat(P, Y);
            rmatmat(Y, Z);
        }

        /// @brief Whether normal_matmat is a single pass over the data.
        ///
        /// False for the default, which makes two.  svdHalko runs its fused variant on an
        /// operator that reports true (halko_driver.hpp, HalkoOptions::fused_power).  That
        /// variant sketches the columns for every shape: for rows() >= cols() it equals
        /// the separate products up to rounding, for fewer rows it is another
        /// approximation.  An operator therefore
        ///   - decides this from what it is (its storage format and its shape), never
        ///     from what it holds in memory at the moment, so that results do not depend
        ///     on the machine;
        ///   - should report true only where rows() >= cols(), as the backed sparse
        ///     operator does, unless it wants the other approximation.
        /// Wrappers forward it.
        virtual bool normal_matmat_is_fused() const { return false; }

        /// @brief Whether every product is a pass over storage outside memory.
        ///
        /// True for operators that read a file per product.  A caller that needs S R
        /// next to a solve then saves a pass by multiplying R along with the first block
        /// of the solve (side_product_operator.hpp).  It may do so only if the columns of
        /// a product do not depend on the other columns of the block, bit for bit, which
        /// holds for the sparse kernels and not for BLAS: ask
        /// SideProductOperator::applies_to().
        /// Wrappers forward it.
        virtual bool reads_storage_per_pass() const { return false; }

        /// @brief Whether products run in BLAS, on its threads, rather than on the OpenMP team.
        ///
        /// A solver runs its own block operations in the same place, because two thread pools
        /// that take turns slow each other down (kernels/dense_kernels.hpp).
        virtual bool products_use_blas() const { return false; }

        /// @brief Execution policy used by this operator's products and solvers running on it.
        virtual ExecutionPolicy execution_policy() const { return {}; }

        /// @brief Compute Y = A' * D for one-hot designs D given as labels.
        ///
        /// Each column f of @p labels (m x F) is one factor: entry i is the level of row i, in
        /// [0, n_levels(f)), or negative for a row that has none.  Y is n x sum(n_levels), the
        /// factors side by side; each of its columns is the sum of the rows of A at one level.
        ///
        /// The default forms D.  Sparse operators add their entries up without it.
        virtual void rmatmat_indicator(const arma::imat& labels, const arma::uvec& n_levels, arma::mat& Y) const {
            const arma::uword n_out = check_indicator_(labels, n_levels);
            if (n_out == 0) {
                Y.zeros(cols(), 0);
                return;
            }
            arma::mat D(rows(), n_out, arma::fill::zeros);
            arma::uword first = 0;
            for (arma::uword f = 0; f < labels.n_cols; ++f) {
                for (arma::uword i = 0; i < labels.n_rows; ++i) {
                    if (labels(i, f) >= 0) D(i, first + static_cast<arma::uword>(labels(i, f))) = 1.0;
                }
                first += n_levels(f);
            }
            rmatmat(D, Y);
        }

    protected:
        /// sum(n_levels), after checking the arguments of rmatmat_indicator.
        arma::uword check_indicator_(const arma::imat& labels, const arma::uvec& n_levels) const {
            throw_if(labels.n_rows != rows(), "rmatmat_indicator: ", labels.n_rows, " labels for ", rows(), " rows");
            throw_if(labels.n_cols != n_levels.n_elem, "rmatmat_indicator: ", labels.n_cols, " factors, but ",
                     n_levels.n_elem, " level counts");
            for (arma::uword f = 0; f < labels.n_cols; ++f) {
                const arma::sword top = labels.n_rows == 0 ? -1 : labels.col(f).max();
                throw_if(top >= 0 && static_cast<arma::uword>(top) >= n_levels(f), "rmatmat_indicator: label ", top,
                         " of factor ", f, " is not below its ", n_levels(f), " levels");
            }
            return arma::accu(n_levels);
        }
    };

    /// @brief MatrixOperator adapter for dense Armadillo matrices.
    ///
    /// Holds a non-owning pointer; the underlying matrix must outlive this object.
    class DenseMatrixOperator final : public MatrixOperator {
    public:
        explicit DenseMatrixOperator(const arma::mat& matrix) : matrix_(&matrix) {}
        explicit DenseMatrixOperator(const arma::mat&&) = delete;

        /// Represents oriented.m, or oriented.m' when oriented.transposed is set
        /// (a C-order buffer), through BLAS transpose flags: no copy. oriented
        /// and the buffer it aliases must outlive this object.
        explicit DenseMatrixOperator(const OrientedDense& oriented)
            : matrix_(&oriented.m), transposed_(oriented.transposed) {}
        explicit DenseMatrixOperator(const OrientedDense&&) = delete;

        arma::uword rows() const override { return transposed_ ? matrix_->n_cols : matrix_->n_rows; }
        arma::uword cols() const override { return transposed_ ? matrix_->n_rows : matrix_->n_cols; }
        bool products_use_blas() const override { return true; }

        void matmat(const arma::mat& X, arma::mat& Y) const override {
            if (transposed_) {
                Y = matrix_->t() * X;
            } else {
                Y = (*matrix_) * X;
            }
        }
        void rmatmat(const arma::mat& X, arma::mat& Y) const override {
            if (transposed_) {
                Y = (*matrix_) * X;
            } else {
                Y = matrix_->t() * X;
            }
        }

    private:
        const arma::mat* matrix_;
        bool transposed_ = false;
    };

    /// @brief MatrixOperator for in-memory sparse matrices, on the parallel
    /// kernels of kernels/sparse_kernels.hpp.
    ///
    /// Non-owning: the matrix (or the buffers of the view) must outlive this
    /// object and stay unmodified.
    class SparseMatrixOperator final : public MatrixOperator {
    public:
        /// Aliases the CSC arrays of matrix (synced here).
        explicit SparseMatrixOperator(const arma::sp_mat& matrix, const ExecutionPolicy& policy = {})
            : view_(view_of(matrix)), policy_(policy) {}
        explicit SparseMatrixOperator(const arma::sp_mat&&, const ExecutionPolicy& = {}) = delete;

        /// CSR or CSC, used as given (no conversion).
        explicit SparseMatrixOperator(const SparseView& view, const ExecutionPolicy& policy = {})
            : view_(view), policy_(policy) {
            kernels::check_sparse_input(view_, "SparseMatrixOperator");
        }

        arma::uword rows() const override { return static_cast<arma::uword>(view_.rows); }
        arma::uword cols() const override { return static_cast<arma::uword>(view_.cols); }
        ExecutionPolicy execution_policy() const override { return policy_; }

        void matmat(const arma::mat& X, arma::mat& Y) const override {
            kernels::spmm(view_, X, Y, policy_);
        }
        void rmatmat(const arma::mat& X, arma::mat& Y) const override {
            kernels::spmm_t(view_, X, Y, policy_);
        }
        void rmatmat_indicator(const arma::imat& labels, const arma::uvec& n_levels, arma::mat& Y) const override {
            Y.set_size(cols(), check_indicator_(labels, n_levels));
            arma::uword first = 0;
            for (arma::uword f = 0; f < labels.n_cols; ++f) {
                if (n_levels(f) == 0) continue;
                Y.cols(first, first + n_levels(f) - 1) =
                    kernels::group_sum(view_, labels.col(f), n_levels(f), 0, policy_);
                first += n_levels(f);
            }
        }

        const SparseView& view() const noexcept { return view_; }

    private:
        SparseView view_;
        ExecutionPolicy policy_;
    };

    /// @brief Operator over an in-memory matrix. Non-owning: @p A must outlive the operator.
    inline DenseMatrixOperator as_operator(const arma::mat& A) { return DenseMatrixOperator(A); }
    inline SparseMatrixOperator as_operator(const arma::sp_mat& A) { return SparseMatrixOperator(A); }
    DenseMatrixOperator as_operator(const arma::mat&&) = delete;
    SparseMatrixOperator as_operator(const arma::sp_mat&&) = delete;

} // namespace actionet

#endif // ACTIONET_MATRIX_OPERATOR_HPP
