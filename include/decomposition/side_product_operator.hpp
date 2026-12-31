// Extra columns on the first forward product of a solve.
#ifndef ACTIONET_SIDE_PRODUCT_OPERATOR_HPP
#define ACTIONET_SIDE_PRODUCT_OPERATOR_HPP

#include "core/checks.hpp"
#include "decomposition/matrix_operator.hpp"

#include <functional>
#include <utility>

namespace actionet {

    /// @brief S, with the product S R made along with the first forward product.
    ///
    /// A kernel reduction and a correction need S R for a few columns R next to a solve
    /// with S (the cell-side history of the reduction, the check of a stored history).
    /// Where every product is a pass over a file, a product of its own for R costs a
    /// pass.  This wrapper appends R to the first block that is multiplied by S:
    ///
    ///   - the first call of matmat(X, Y) computes S [X, R] in one call of S, returns its
    ///     first columns as Y and keeps the others as side();
    ///   - the first call of normal_matmat(P, Y, Z), if it comes before any matmat, does
    ///     the same with [P, R].  When S has a fused normal_matmat, that is one call
    ///     S.normal_matmat([P, R]) whose Z loses the side columns; otherwise it is the
    ///     default, matmat of this wrapper and then S.rmatmat(Y, Z);
    ///   - every later call, and every rmatmat and rmatmat_indicator, is the call of S.
    ///
    /// The solvers are not involved: they see an operator with the products of S.
    ///
    /// @par Bits
    /// The results are those of S.matmat(X), S.normal_matmat(P) and S.matmat(R) only if
    /// S computes each column of a product on its own, whatever the width of the block.
    /// The sparse kernels do (kernels/sparse_kernels.hpp); BLAS does not promise it.  So
    /// use the wrapper where applies_to(S), and keep the separate product elsewhere.
    ///
    /// @par Callback
    /// @p on_side, if given, is called once with S R, right after the product that made
    /// it and before that product returns to the solver.  It may throw: the exception
    /// leaves the solve.  side() stays valid afterwards.
    ///
    /// @par Without a forward product
    /// A solve always multiplies by S.  If none did, side() makes the product S R itself
    /// (and calls the callback).
    ///
    /// Holds a non-owning reference to S, which must outlive this object, and owns R
    /// until the product is made.  Like every operator, one object is used from one
    /// thread at a time.
    class SideProductOperator final : public MatrixOperator {
    public:
        using Callback = std::function<void(const arma::mat&)>;

        /// @brief Whether side columns save a pass over S and have the bits of a separate
        ///        product: S reads its storage for every product, and not in BLAS.
        static bool applies_to(const MatrixOperator& S) {
            return S.reads_storage_per_pass() && !S.products_use_blas();
        }

        /// @param S The operator (m x n).
        /// @param R The side columns (n x s); s may be 0.
        /// @param on_side Called once with S R (m x s); may be empty.
        /// @throws std::invalid_argument if R does not have one row per column of S.
        SideProductOperator(const MatrixOperator& S, arma::mat R, Callback on_side = {})
            : S_(&S), R_(std::move(R)), on_side_(std::move(on_side)) {
            throw_if(R_.n_rows != S.cols(), "SideProductOperator: R has ", R_.n_rows, " rows for ", S.cols(),
                     " columns of S");
        }

        arma::uword rows() const override { return S_->rows(); }
        arma::uword cols() const override { return S_->cols(); }
        bool products_use_blas() const override { return S_->products_use_blas(); }
        ExecutionPolicy execution_policy() const override { return S_->execution_policy(); }
        bool normal_matmat_is_fused() const override { return S_->normal_matmat_is_fused(); }
        bool reads_storage_per_pass() const override { return S_->reads_storage_per_pass(); }

        void matmat(const arma::mat& X, arma::mat& Y) const override {
            if (done_) {
                S_->matmat(X, Y);
                return;
            }
            throw_if(X.n_rows != cols(), "SideProductOperator::matmat: X has ", X.n_rows, " rows, expected ", cols());
            if (R_.n_cols == 0) {
                S_->matmat(X, Y);
                side_.set_size(rows(), 0);
            } else {
                arma::mat wide;
                S_->matmat(arma::join_rows(X, R_), wide);
                split_(wide, X.n_cols, Y, side_);
            }
            finish_();
        }

        void rmatmat(const arma::mat& X, arma::mat& Y) const override { S_->rmatmat(X, Y); }

        void rmatmat_indicator(const arma::imat& labels, const arma::uvec& n_levels, arma::mat& Y) const override {
            S_->rmatmat_indicator(labels, n_levels, Y);
        }

        void normal_matmat(const arma::mat& P, arma::mat& Y, arma::mat& Z) const override {
            if (done_) {
                S_->normal_matmat(P, Y, Z);
                return;
            }
            if (!S_->normal_matmat_is_fused()) {
                // The default of S: two products.  Only the forward one carries R.
                matmat(P, Y);
                S_->rmatmat(Y, Z);
                return;
            }
            throw_if(P.n_rows != cols(), "SideProductOperator::normal_matmat: P has ", P.n_rows, " rows, expected ",
                     cols());
            if (R_.n_cols == 0) {
                S_->normal_matmat(P, Y, Z);
                side_.set_size(rows(), 0);
            } else {
                arma::mat wide_y, wide_z;
                S_->normal_matmat(arma::join_rows(P, R_), wide_y, wide_z);
                arma::mat z_side;
                split_(wide_z, P.n_cols, Z, z_side);
                split_(wide_y, P.n_cols, Y, side_);
            }
            finish_();
        }

        /// @brief True once S R has been computed.
        bool has_side() const noexcept { return done_; }

        /// @brief S R (m x s).  Computed here if no forward product was made.
        const arma::mat& side() const {
            if (!done_) {
                if (R_.n_cols == 0) {
                    side_.set_size(rows(), 0);
                } else {
                    S_->matmat(R_, side_);
                }
                finish_();
            }
            return side_;
        }

        /// @brief side(), moved out.  Call it once, after the solve.
        arma::mat take_side() {
            side();
            return std::move(side_);
        }

    private:
        // head <- the first k columns of wide, tail <- the others (at least one).
        static void split_(const arma::mat& wide, arma::uword k, arma::mat& head, arma::mat& tail) {
            tail = wide.cols(k, wide.n_cols - 1);
            if (k == 0) {
                head.set_size(wide.n_rows, 0);
            } else {
                head = wide.cols(0, k - 1);
            }
        }

        // The product is made: R is no longer needed, and the callback runs.
        void finish_() const {
            done_ = true;
            R_.reset();
            if (on_side_) on_side_(side_);
        }

        const MatrixOperator* S_;
        mutable arma::mat R_;
        mutable arma::mat side_;
        mutable bool done_ = false;
        Callback on_side_;
    };

} // namespace actionet

#endif // ACTIONET_SIDE_PRODUCT_OPERATOR_HPP
