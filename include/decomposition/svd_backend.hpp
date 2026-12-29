// Shared CPU product/block backend for truncated SVD drivers (Halko and Block Lanczos).
//
// CpuOperatorBackend adapts any MatrixOperator (dense, sparse, backed, or composed via
// RightFilteredOperator) to the backend concept shared by halko_driver.hpp and
// lanczos_driver.hpp:
//   - Dense operators (op.products_use_blas() == true) run tall-skinny block operations on
//     kernels::Engine::Blas (preserving bitwise T0 parity on dense Halko).
//   - Sparse and backed-sparse operators (op.products_use_blas() == false) run every
//     between-product block operation on kernels::Engine::Team (OpenMP team, zero BLAS/LAPACK
//     calls), so there is no BLAS/OpenMP thread-pool contention and results are bitwise
//     identical across thread counts.
#ifndef ACTIONET_SVD_BACKEND_HPP
#define ACTIONET_SVD_BACKEND_HPP

#include "core/checks.hpp"
#include "decomposition/matrix_operator.hpp"
#include "kernels/dense_kernels.hpp"
#include "utils_internal/utils_decomp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace actionet {

    /// @brief Host backend over a MatrixOperator (dense, sparse, backed, or composed).
    class CpuOperatorBackend {
    public:
        using Block = arma::mat;

        explicit CpuOperatorBackend(const MatrixOperator& op) : op_(&op) {}

        arma::uword rows() const { return op_->rows(); }
        arma::uword cols() const { return op_->cols(); }

        kernels::Engine engine() const {
            return op_->products_use_blas() ? kernels::Engine::Blas : kernels::Engine::Team;
        }
        ExecutionPolicy execution_policy() const { return op_->execution_policy(); }

        Block upload(arma::mat&& host) { return std::move(host); }
        arma::mat download(Block&& block) { return std::move(block); }

        void A(const Block& X, Block& Y) { op_->matmat(X, Y); }
        void At(const Block& X, Block& Y) { op_->rmatmat(X, Y); }
        void AtA(const Block& P, Block& Y, Block& Z) { op_->normal_matmat(P, Y, Z); }

        bool orthonormalize(Block& Y, arma::mat* R_out = nullptr) {
            return actionet::orthonormalize(Y, engine(), execution_policy(), R_out);
        }

        bool unscale(const Block& Q, const Block& Y, Block& Z) {
            if (engine() == kernels::Engine::Blas) {
                return right_solve_triangular(Z, arma::trimatu(Q.t() * Y));
            }
            arma::mat G(Q.n_cols, Y.n_cols, arma::fill::none);
            kernels::gram_cross(Q, Y, G.memptr(), kernels::Engine::Team, execution_policy());
            return right_solve_triangular(Z, arma::trimatu(G), kernels::Engine::Team, execution_policy());
        }

        /// @brief Two-pass DGKS block Gram-Schmidt: orthogonalize W against Q(:, 0 : q_cols - 1).
        ///
        /// Triggers the second projection pass whenever any column of @p W drops below 0.71 of
        /// its pre-projection Euclidean norm (Daniel, Gragg, Kaufman & Stewart 1976).
        /// If @p H_out is non-null, populates `*H_out` (q_cols x W.n_cols) with the accumulated
        /// projection coefficients `Q_active' * W_in` so `W_in = Q_active * (*H_out) + W_out`.
        void project_out_block(const Block& Q, arma::uword q_cols, Block& W, arma::mat* H_out = nullptr) {
            throw_if(q_cols > Q.n_cols,
                     "CpuOperatorBackend::project_out_block: q_cols (", q_cols,
                     ") exceeds Q.n_cols (", Q.n_cols, ")");
            if (q_cols == 0 || W.n_cols == 0) {
                if (H_out != nullptr) {
                    H_out->zeros(q_cols, W.n_cols);
                }
                return;
            }
            throw_if(Q.n_rows != W.n_rows,
                     "CpuOperatorBackend::project_out_block: row mismatch (", Q.n_rows, " vs ", W.n_rows, ")");

            const kernels::Engine eng = engine();
            const ExecutionPolicy pol = execution_policy();
            const kernels::ColumnMajor Q_active(Q.memptr(), static_cast<std::int64_t>(Q.n_rows),
                                                static_cast<std::int64_t>(q_cols));

            const std::vector<double> norms_before = col_norms_(W, eng, pol);
            arma::mat G1(q_cols, W.n_cols, arma::fill::none);
            kernels::gram_cross(Q_active, W, G1.memptr(), eng, pol);
            kernels::gemm_small(Q_active, G1, W.memptr(), -1.0, 1.0, eng, pol);

            bool need_reorth = false;
            const auto n_rows = static_cast<std::int64_t>(W.n_rows);
            for (arma::uword j = 0; j < W.n_cols; ++j) {
                const double nb = norms_before[j];
                const double na = kernels::norm2(W.colptr(j), n_rows, eng, pol);
                if (!std::isfinite(nb) || !std::isfinite(na) || (nb > 0.0 && na < 0.71 * nb)) {
                    need_reorth = true;
                    break;
                }
            }
            if (need_reorth) {
                arma::mat G2(q_cols, W.n_cols, arma::fill::none);
                kernels::gram_cross(Q_active, W, G2.memptr(), eng, pol);
                kernels::gemm_small(Q_active, G2, W.memptr(), -1.0, 1.0, eng, pol);
                G1 += G2;
            }
            if (H_out != nullptr) {
                *H_out = std::move(G1);
            }
        }

        void compact_basis(Block& Q, arma::uword active_cols, const arma::mat& transform) {
            kernels::compact_columns(Q, active_cols, transform, engine(), execution_policy());
        }

        arma::mat expand(Block&& Q, arma::uword active_cols, const arma::mat& small) {
            throw_if(active_cols > Q.n_cols,
                     "CpuOperatorBackend::expand: active_cols (", active_cols,
                     ") exceeds Q.n_cols (", Q.n_cols, ")");
            if (engine() == kernels::Engine::Blas && active_cols == Q.n_cols) {
                return Q * small;
            }
            arma::mat out(Q.n_rows, small.n_cols, arma::fill::none);
            kernels::gemm_small(
                kernels::ColumnMajor(Q.memptr(), static_cast<std::int64_t>(Q.n_rows),
                                     static_cast<std::int64_t>(active_cols)),
                small, out.memptr(), 1.0, 0.0, engine(), execution_policy());
            return out;
        }

        arma::mat expand(Block&& Q, const arma::mat& small) {
            return expand(std::move(Q), Q.n_cols, small);
        }

        /// @brief Thin SVD `M = U * diag(s) * V'` on the backend's engine.
        ///
        /// On `Engine::Blas` calls `arma::svd_econ`. On `Engine::Team` reduces rectangular inputs
        /// via `Engine::Team` orthonormalization + `svd_small` + `expand`, never waking BLAS/LAPACK.
        bool svd_projected(const arma::mat& M, arma::mat& U, arma::vec& s, arma::mat& V) {
            if (engine() == kernels::Engine::Blas) {
                return arma::svd_econ(U, s, V, M);
            }
            const ExecutionPolicy pol = execution_policy();
            if (M.n_rows == M.n_cols) {
                return svd_small(M, U, s, V, pol);
            }
            if (!M.is_finite()) {
                return false;
            }
            if (M.n_rows > M.n_cols) {
                arma::mat Q_M = M;
                arma::mat R_M;
                actionet::orthonormalize(Q_M, kernels::Engine::Team, pol, &R_M);
                arma::mat U_R;
                if (!svd_small(R_M, U_R, s, V, pol)) {
                    return false;
                }
                U = expand(std::move(Q_M), U_R);
                return true;
            }
            arma::mat Q_Mt = M.t();
            arma::mat R_Mt;
            actionet::orthonormalize(Q_Mt, kernels::Engine::Team, pol, &R_Mt);
            arma::mat U_R, V_R;
            if (!svd_small(R_Mt, U_R, s, V_R, pol)) {
                return false;
            }
            U = std::move(V_R);
            V = expand(std::move(Q_Mt), U_R);
            return true;
        }

    private:
        static std::vector<double> col_norms_(const Block& M, kernels::Engine eng, const ExecutionPolicy& pol) {
            const auto n_rows = static_cast<std::int64_t>(M.n_rows);
            std::vector<double> norms(M.n_cols, 0.0);
            if (n_rows == 0) return norms;
            for (arma::uword j = 0; j < M.n_cols; ++j) {
                norms[j] = kernels::norm2(M.colptr(j), n_rows, eng, pol);
            }
            return norms;
        }

        const MatrixOperator* op_;
    };

} // namespace actionet

#endif // ACTIONET_SVD_BACKEND_HPP
