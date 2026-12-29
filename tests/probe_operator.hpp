// An in-memory sparse operator that counts its products and can claim the two properties of
// a backed sparse operator, for tests of the code that acts on them:
//   - normal_matmat_is_fused(): svdHalko then runs its fused variant;
//   - reads_storage_per_pass(): kernel reductions and corrections then let their setup
//     products ride on the first forward product of the solve (side_product_operator.hpp).
// Its normal product is made of the two products, so it has their bits, as a fused override
// must have.
#ifndef ACTIONET_TESTS_PROBE_OPERATOR_HPP
#define ACTIONET_TESTS_PROBE_OPERATOR_HPP

#include "decomposition/matrix_operator.hpp"

#include <vector>

class ProbeOperator final : public actionet::MatrixOperator {
public:
    ProbeOperator(const arma::sp_mat& A, bool fused, bool storage) : op_(A), fused_(fused), storage_(storage) {}

    arma::uword rows() const override { return op_.rows(); }
    arma::uword cols() const override { return op_.cols(); }
    bool normal_matmat_is_fused() const override { return fused_; }
    bool reads_storage_per_pass() const override { return storage_; }

    void matmat(const arma::mat& X, arma::mat& Y) const override {
        ++forward;
        forward_widths.push_back(X.n_cols);
        op_.matmat(X, Y);
    }
    void rmatmat(const arma::mat& X, arma::mat& Y) const override {
        ++transpose;
        op_.rmatmat(X, Y);
    }
    void normal_matmat(const arma::mat& P, arma::mat& Y, arma::mat& Z) const override {
        if (!fused_) {
            actionet::MatrixOperator::normal_matmat(P, Y, Z);
            return;
        }
        ++normal;
        normal_widths.push_back(P.n_cols);
        op_.matmat(P, Y);
        op_.rmatmat(Y, Z);
    }
    void rmatmat_indicator(const arma::imat& labels, const arma::uvec& n_levels, arma::mat& Y) const override {
        ++indicator;
        op_.rmatmat_indicator(labels, n_levels, Y);
    }

    /// Passes over the matrix since the last reset().
    int passes() const { return forward + transpose + normal + indicator; }
    void reset() const {
        forward = transpose = normal = indicator = 0;
        forward_widths.clear();
        normal_widths.clear();
    }

    mutable int forward = 0;
    mutable int transpose = 0;
    mutable int normal = 0;
    mutable int indicator = 0;
    /// Columns of every forward and of every fused normal product, in call order.
    mutable std::vector<arma::uword> forward_widths;
    mutable std::vector<arma::uword> normal_widths;

private:
    actionet::SparseMatrixOperator op_;
    bool fused_;
    bool storage_;
};

#endif // ACTIONET_TESTS_PROBE_OPERATOR_HPP
