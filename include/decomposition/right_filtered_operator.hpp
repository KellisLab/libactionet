// Implicit product of a matrix operator with an identity-plus-low-rank filter.
#ifndef ACTIONET_RIGHT_FILTERED_OPERATOR_HPP
#define ACTIONET_RIGHT_FILTERED_OPERATOR_HPP

#include "decomposition/matrix_operator.hpp"
#include "kernels/dense_kernels.hpp"

#include <stdexcept>
#include <utility>

namespace actionet {

    /// @brief T = S (I + C A') for an m x n operator S and n x p matrices C and A.
    ///
    /// Equal to S + B A' with B = S C, but needs no B: every product costs one product with S
    /// plus O((m + n) p) work per vector.  Column centering, row centering and the removal of
    /// a column-space subspace (C = -Z, A = Z) are all of this form.  With p = 0, T = S.
    ///
    /// Works over any MatrixOperator, itself included, and forwards normal_matmat, so an
    /// operator with a fused pass keeps it.  Holds a non-owning reference to S, which must
    /// outlive this object, and owns A and C.
    class RightFilteredOperator final : public MatrixOperator {
    public:
        RightFilteredOperator(const MatrixOperator& S, arma::mat A, arma::mat C)
            : S_(&S), A_(std::move(A)), C_(std::move(C)) {
            if (A_.n_cols != C_.n_cols) {
                throw std::invalid_argument("RightFilteredOperator: A and C must have the same number of columns");
            }
            if (A_.n_cols != 0 && (A_.n_rows != S.cols() || C_.n_rows != S.cols())) {
                throw std::invalid_argument("RightFilteredOperator: A and C must have one row per column of S");
            }
        }

        arma::uword rows() const override { return S_->rows(); }
        arma::uword cols() const override { return S_->cols(); }
        bool products_use_blas() const override { return S_->products_use_blas(); }
        ExecutionPolicy execution_policy() const override { return S_->execution_policy(); }

        void matvec(const arma::vec& x, arma::vec& y) const override {
            if (A_.n_cols == 0) {
                S_->matvec(x, y);
                return;
            }
            if (products_use_blas()) {
                const arma::vec coef = A_.t() * x;
                const arma::vec filtered = x + C_ * coef;
                S_->matvec(filtered, y);
                return;
            }
            throw_if(x.n_elem != cols(), "RightFilteredOperator::matvec: x length mismatch");
            const ExecutionPolicy pol = execution_policy();
            arma::vec coef(A_.n_cols, arma::fill::none);
            kernels::gemv_t(A_, x.memptr(), coef.memptr(), pol);
            arma::vec filtered = x;
            kernels::gemv_add(C_, coef.memptr(), filtered.memptr(), pol);
            S_->matvec(filtered, y);
        }

        void rmatvec(const arma::vec& x, arma::vec& y) const override {
            S_->rmatvec(x, y);
            if (A_.n_cols == 0) {
                return;
            }
            if (products_use_blas()) {
                const arma::vec coef = C_.t() * y;
                y += A_ * coef;
                return;
            }
            const ExecutionPolicy pol = execution_policy();
            arma::vec coef(C_.n_cols, arma::fill::none);
            kernels::gemv_t(C_, y.memptr(), coef.memptr(), pol);
            kernels::gemv_add(A_, coef.memptr(), y.memptr(), pol);
        }

        void matmat(const arma::mat& X, arma::mat& Y) const override {
            if (A_.n_cols == 0) {
                S_->matmat(X, Y);
            } else {
                S_->matmat(filter(X), Y);
            }
        }

        void rmatmat(const arma::mat& X, arma::mat& Y) const override {
            S_->rmatmat(X, Y);
            filter_transposed(Y);
        }

        void normal_matmat(const arma::mat& P, arma::mat& Y, arma::mat& Z) const override {
            if (A_.n_cols == 0) {
                S_->normal_matmat(P, Y, Z);
                return;
            }
            S_->normal_matmat(filter(P), Y, Z);
            filter_transposed(Z);
        }

    private:
        // (I + C A') X
        arma::mat filter(const arma::mat& X) const {
            const arma::mat coef = A_.t() * X;
            return X + C_ * coef;
        }

        // W <- (I + A C') W
        void filter_transposed(arma::mat& W) const {
            if (A_.n_cols != 0) {
                const arma::mat coef = C_.t() * W;
                W += A_ * coef;
            }
        }

        const MatrixOperator* S_;
        arma::mat A_;
        arma::mat C_;
    };

} // namespace actionet

#endif // ACTIONET_RIGHT_FILTERED_OPERATOR_HPP
