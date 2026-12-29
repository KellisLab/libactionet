#include "decomposition/orthogonalization.hpp"
#include "core/parallel.hpp"
#include "decomposition/matrix_operator.hpp"
#include "decomposition/right_filtered_operator.hpp"
#include "decomposition/side_product_operator.hpp"
#include "decomposition/svd_main.hpp"
#include "kernels/dense_kernels.hpp"
#include "utils_internal/utils_decomp.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {
    void check_reduction_(const actionet::KernelReductionResult& reduction) {
        if (reduction.S_r.n_cols != reduction.sigma.n_elem) {
            throw std::runtime_error("orthogonalization: S_r.n_cols != sigma.n_elem");
        }
        if (reduction.U.n_cols != reduction.sigma.n_elem) {
            throw std::runtime_error("orthogonalization: U.n_cols != sigma.n_elem");
        }
        if (reduction.A.n_elem != 0 && reduction.A.n_rows != reduction.U.n_rows) {
            throw std::runtime_error("orthogonalization: A.n_rows != U.n_rows (genes)");
        }
        if (reduction.B.n_elem != 0 && reduction.B.n_rows != reduction.S_r.n_rows) {
            throw std::runtime_error("orthogonalization: B.n_rows != S_r.n_rows (cells)");
        }
        if ((reduction.A.n_elem == 0) != (reduction.B.n_elem == 0)) {
            throw std::runtime_error("orthogonalization: A/B perturbation history must both be empty or both be present");
        }
        if (reduction.A.n_cols != reduction.B.n_cols) {
            throw std::runtime_error("orthogonalization: A.n_cols != B.n_cols");
        }
    }

    actionet::SVDResult svd_from_reduction_(const actionet::KernelReductionResult& reduction) {
        actionet::SVDResult svd;
        svd.U = reduction.S_r;
        svd.sigma = reduction.sigma;
        svd.V = reduction.U;

        const double zero_tol = std::numeric_limits<double>::epsilon();
        for (arma::uword i = 0; i < svd.sigma.n_elem; ++i) {
            const double sigma = svd.sigma(i);
            if (std::abs(sigma) <= zero_tol) {
                svd.U.col(i).zeros();
            } else {
                svd.U.col(i) /= sigma;
            }
        }

        return svd;
    }

    bool has_prior_history_(const actionet::KernelReductionResult& reduction) {
        return reduction.A.n_elem != 0 && reduction.B.n_elem != 0;
    }

    actionet::PerturbedSVDResult prior_from_reduction_(const actionet::KernelReductionResult& reduction) {
        actionet::PerturbedSVDResult prior;
        prior.A = reduction.B;  // row-space / cells
        prior.B = reduction.A;  // col-space / genes
        return prior;
    }

    actionet::KernelReductionResult reduction_from_perturbed_(const actionet::PerturbedSVDResult& perturbed) {
        actionet::KernelReductionResult out;
        out.sigma = perturbed.sigma;
        out.S_r = perturbed.U;
        for (arma::uword i = 0; i < out.S_r.n_cols; ++i) {
            out.S_r.col(i) *= out.sigma(i);
        }
        out.U = perturbed.V;
        out.A = perturbed.B;  // genes
        out.B = perturbed.A;  // cells
        return out;
    }

    // Orthonormal basis of the gene-space directions the kernel no longer carries: every
    // column of the accumulated history A (for reduce_kernel output, the gene-mean
    // direction and the all-ones vector) plus the all-ones vector removed by row-centering.
    arma::mat prior_gene_basis_(const actionet::KernelReductionResult& reduction,
                                const actionet::ExecutionPolicy& pol) {
        const arma::uword n_genes = reduction.U.n_rows;
        arma::mat prior = arma::ones<arma::mat>(n_genes, 1);
        if (reduction.A.n_elem != 0) {
            prior = arma::join_rows(reduction.A, prior);
        }
        return actionet::orthonormal_basis(prior, 0.0, actionet::kRankRelTol, pol);
    }

    // Negate the columns whose negative entries carry more of the norm (the rule of orient_svd).
    void orient_columns_(arma::mat& Z) {
        for (arma::uword i = 0; i < Z.n_cols; ++i) {
            double balance = 0.0;
            for (arma::uword r = 0; r < Z.n_rows; ++r) {
                balance += Z(r, i) > 0.0 ? Z(r, i) * Z(r, i) : -Z(r, i) * Z(r, i);
            }
            if (balance < 0.0) Z.col(i) *= -1.0;
        }
    }

    // Orthonormal basis for span(Z_raw) after projecting out the prior gene-space
    // directions. Projecting first guarantees K * Z == S * Z for the current kernel K, so
    // the deflation never re-removes a direction (re-removing the gene-mean direction
    // reflects it back into the embedding) and never breaks row-centering, which makes
    // the former intercept augmentation identically zero.
    //
    // The columns are the left singular vectors of the projected Z_raw, in decreasing order, so
    // they are the same up to rounding for every platform and storage of the data.
    arma::mat correction_basis_(const arma::mat& Z_raw, const arma::mat& prior,
                                actionet::kernels::Engine engine,
                                const actionet::ExecutionPolicy& pol) {
        const double ref_norm = actionet::max_column_norm(Z_raw, pol);
        arma::vec t(prior.n_cols);
        const auto remove_prior = [&](arma::mat& Z) {
            for (arma::uword j = 0; j < Z.n_cols; ++j) {
                actionet::kernels::project_out(prior, Z.colptr(j), t.memptr(), engine, pol);
            }
        };
        arma::mat Z = Z_raw;
        remove_prior(Z);
        remove_prior(Z);
        Z = actionet::orthonormal_basis(Z, ref_norm, actionet::kRankRelTol, pol);
        remove_prior(Z);
        // Z is orthonormal up to rounding. Gram-Schmidt stays next to it, while an SVD, whose
        // singular values would all be 1, returns an arbitrary rotation.
        actionet::gram_schmidt(Z, pol);
        orient_columns_(Z);
        return Z;
    }

    // Orthonormal gene-space directions to remove (genes x q), from the raw subspace callers
    // supply (S' * design for batch correction, the basal profile for basal correction).
    // Empty when the kernel already excludes all of them.
    arma::mat directions_to_remove_(const actionet::MatrixOperator& S,
                                    const actionet::KernelReductionResult& reduction,
                                    const arma::mat& Z_raw,
                                    const char* label) {
        stdout_printf("Orthogonalizing %s:\n", label);
        FLUSH;

        check_reduction_(reduction);
        if (Z_raw.n_rows != reduction.U.n_rows || Z_raw.n_rows != S.cols()) {
            throw std::runtime_error("orthogonalization: correction subspace rows must match the number of genes");
        }
        if (reduction.S_r.n_rows != S.rows()) {
            throw std::runtime_error("orthogonalization: S_r rows must match the number of cells");
        }

        const actionet::ExecutionPolicy pol = S.execution_policy();
        const auto engine = S.products_use_blas() ? actionet::kernels::Engine::Blas : actionet::kernels::Engine::Team;
        arma::mat Z = correction_basis_(Z_raw, prior_gene_basis_(reduction, pol), engine, pol);
        stdout_printf("\tCorrection rank: %llu of %llu requested directions\n",
                      static_cast<unsigned long long>(Z.n_cols),
                      static_cast<unsigned long long>(Z_raw.n_cols));
        if (Z.n_cols == 0) {
            stdout_printf("\tNo directions remain outside the prior perturbation terms; reduction unchanged.\n");
        }
        FLUSH;
        return Z;
    }

    // A x, on the operator's engine so sparse solves do not wake BLAS before Lanczos.
    arma::vec times_(const arma::mat& A, const arma::vec& x,
                     actionet::kernels::Engine engine,
                     const actionet::ExecutionPolicy& pol) {
        if (engine == actionet::kernels::Engine::Blas) {
            return A * x;
        }
        arma::vec y(A.n_rows, arma::fill::zeros);
        actionet::kernels::gemv_add(A, x.memptr(), y.memptr(), pol);
        return y;
    }

    // The stored B must equal S * historyFilter(A); otherwise the reduction was computed from
    // other data and its history does not describe a matrix that can be solved here.  One
    // weighted sum of the columns is compared, relative to their norms.  On 25k cells the same
    // data differ by 1e-13, float32 storage by 4e-8 and a lazy log transform by 1.2e-4; one
    // zeroed cell gives 5e-3, and another log base, target sum or raw counts at least 0.15.
    constexpr double kHistoryRelTol = 1e-3;

    arma::vec history_weights_(const arma::mat& B, const arma::mat& C_prior, const arma::vec& sigma,
                               actionet::kernels::Engine engine,
                               const actionet::ExecutionPolicy& pol) {
        const auto b_rows = static_cast<std::int64_t>(B.n_rows);
        const auto c_rows = static_cast<std::int64_t>(C_prior.n_rows);
        arma::vec b_norms(B.n_cols, arma::fill::zeros);
        arma::vec c_norms(B.n_cols, arma::fill::zeros);
        double ref_scale = sigma.is_empty() ? 0.0 : sigma.max();
        for (arma::uword j = 0; j < B.n_cols; ++j) {
            const double c_norm = actionet::kernels::norm2(C_prior.colptr(j), c_rows, engine, pol);
            c_norms(j) = c_norm;
            if (c_norm > 0.0) {
                const double b_norm = actionet::kernels::norm2(B.colptr(j), b_rows, engine, pol);
                b_norms(j) = b_norm;
                ref_scale = std::max(ref_scale, b_norm / c_norm);
            }
        }
        arma::vec w(B.n_cols, arma::fill::zeros);
        for (arma::uword j = 0; j < B.n_cols; ++j) {
            const double c_norm = c_norms(j);
            if (c_norm <= 0.0) continue;
            // Floor near-zero columns of B (e.g. row- or doubly-centered input) against the
            // operator scale so 1e-16 roundoff is not amplified by 1e15, and exact-zero B
            // columns still probe C_prior.  Unequal weights keep parallel errors from cancelling.
            const double denom = std::max(b_norms(j), 1e-2 * ref_scale * c_norm);
            w(j) = denom > 0.0 ? 1.0 / (denom * static_cast<double>(j + 1)) : 0.0;
        }
        return w;
    }

    void check_history_(const arma::vec& expected, const arma::vec& stored,
                        actionet::kernels::Engine engine,
                        const actionet::ExecutionPolicy& pol) {
        const auto n = static_cast<std::int64_t>(stored.n_elem);
        const double denom = std::max(1.0, actionet::kernels::norm2(stored.memptr(), n, engine, pol));
        const arma::vec diff = expected - stored;
        const double error = actionet::kernels::norm2(diff.memptr(), n, engine, pol) / denom;
        if (error <= kHistoryRelTol) {
            return;
        }
        std::ostringstream msg;
        msg << "orthogonalization: the stored reduction does not match this matrix (relative difference " << error
            << "). Correct the same data, layer and transform the reduction was computed from, or recompute it.";
        throw std::invalid_argument(msg.str());
    }

    // Brand update of the truncated reduction, for the field-returning entry points (R).
    actionet::KernelReductionResult orthogonalize_update_(const actionet::MatrixOperator& S,
                                                          const actionet::KernelReductionResult& reduction,
                                                          const arma::mat& Z_raw,
                                                          const char* label) {
        const arma::mat Z = directions_to_remove_(S, reduction, Z_raw, label);
        if (Z.n_cols == 0) {
            return reduction;
        }

        const actionet::SVDResult svd = svd_from_reduction_(reduction);
        actionet::PerturbedSVDResult prior_buf;
        const actionet::PerturbedSVDResult* prior_ptr = nullptr;
        if (has_prior_history_(reduction)) {
            prior_buf = prior_from_reduction_(reduction);
            prior_ptr = &prior_buf;
        }

        // B = -(S * Z): cells x q
        arma::mat B;
        S.matmat(Z, B);
        B *= -1.0;

        stdout_printf("\tDeflating reduction ... ");
        FLUSH;
        // perturbedSVD expects (left / row-space = cells, right / col-space = genes).
        actionet::PerturbedSVDResult result = actionet::perturbedSVD(svd, B, Z, prior_ptr);
        stdout_printf("done\n");
        FLUSH;

        return reduction_from_perturbed_(result);
    }

    arma::field<arma::mat> orthogonalize_field_(const actionet::MatrixOperator& S,
                                                const arma::field<arma::mat>& reduction_results,
                                                const arma::mat& Z_raw,
                                                const char* label) {
        if (reduction_results.n_elem != 5) {
            throw std::runtime_error("orthogonalization: expected reduction field layout {S_r, sigma, U, A, B}");
        }
        actionet::KernelReductionResult reduction = actionet::kernelResultFromField(reduction_results);
        return actionet::kernelFieldFromResult(orthogonalize_update_(S, reduction, Z_raw, label));
    }

} // namespace

namespace actionet {

    // The corrected reduction is the truncated SVD of S (I + C A') with the removed directions
    // appended to the history, solved from scratch: an update of the current truncated
    // reduction would put the removed directions back through the part it discarded.
    KernelReductionResult orthogonalize(const MatrixOperator& S, const KernelReductionResult& reduction,
                                        const arma::mat& Z_raw, int svd_alg, int max_it, int seed, double tol) {
        const arma::mat Z = directions_to_remove_(S, reduction, Z_raw, "reduction");
        const arma::mat C_prior = historyFilter(reduction.A);
        const arma::uword p = C_prior.n_cols;
        const arma::uword q = Z.n_cols;
        const ExecutionPolicy pol = S.execution_policy();
        const auto engine = S.products_use_blas() ? kernels::Engine::Blas : kernels::Engine::Team;

        cancellation_point();
        const arma::vec w = history_weights_(reduction.B, C_prior, reduction.sigma, engine, pol);
        if (q == 0) {
            if (p > 0) {
                arma::vec expected(S.rows());
                S.matvec(times_(C_prior, w, engine, pol), expected);
                check_history_(expected, times_(reduction.B, w, engine, pol), engine, pol);
            }
            KernelReductionResult unchanged = reduction;
            unchanged.svd_diagnostics = {};
            return unchanged;
        }

        // S Z, plus S times a combination of the stored history to check it: one product.
        // The solve needs neither (its operator is S (I + C A'), from gene-side matrices
        // only), so where every product reads a file the columns ride on the first forward
        // product of the solve (side_product_operator.hpp), with the bits of a product of
        // their own, and the history is checked when that product returns.  Elsewhere the
        // product comes first, as a pass of its own.
        const bool side_products = S.reads_storage_per_pass() && !S.products_use_blas();
        const arma::mat side_columns = p > 0 ? arma::mat(arma::join_rows(Z, times_(C_prior, w, engine, pol))) : Z;
        const auto check_projected = [&](const arma::mat& projected) {
            if (p > 0) {
                check_history_(projected.col(q), times_(reduction.B, w, engine, pol), engine, pol);
            }
        };
        // -S Z from the product S [Z, C_prior w].
        const auto new_history = [&](arma::mat&& projected) {
            if (p > 0) {
                projected.shed_col(q);
                return arma::mat(-projected);
            }
            projected *= -1.0;
            return std::move(projected);
        };

        arma::mat projected;
        if (!side_products) {
            S.matmat(side_columns, projected);
            check_projected(projected);
        }

        KernelReductionResult out;
        out.A = p > 0 ? arma::mat(arma::join_rows(reduction.A, Z)) : Z;
        const arma::mat C = p > 0 ? arma::mat(arma::join_rows(C_prior, -Z)) : arma::mat(-Z);

        stdout_printf("\tSolving for the corrected reduction ... ");
        FLUSH;
        const arma::uword k = reduction.sigma.n_elem;
        SVDResult svd;
        if (side_products) {
            SideProductOperator with_side(S, side_columns, check_projected);
            const RightFilteredOperator corrected(with_side, out.A, C);
            try {
                svd = runSVD_Operator(corrected, static_cast<int>(k), max_it, seed, svd_alg, false, tol);
            } catch (...) {
                // The history check runs inside the solve here, after the message above, where
                // the separate product makes it before.  End that line before the error leaves.
                stdout_printf("\n");
                FLUSH;
                throw;
            }
            projected = with_side.take_side();
        } else {
            const RightFilteredOperator corrected(S, out.A, C);
            svd = runSVD_Operator(corrected, static_cast<int>(k), max_it, seed, svd_alg, false, tol);
        }
        stdout_printf("done\n");
        FLUSH;
        arma::mat B_new = new_history(std::move(projected));
        out.B = p > 0 ? arma::mat(arma::join_rows(reduction.B, B_new)) : std::move(B_new);

        const arma::uword keep = std::min(k, svd.sigma.n_elem);
        out.sigma = svd.sigma.head(keep);
        out.S_r = svd.U.head_cols(keep);
        for (arma::uword i = 0; i < keep; ++i) {
            out.S_r.col(i) *= out.sigma(i);
        }
        out.U = svd.V.head_cols(keep);
        out.svd_diagnostics = svd.diagnostics;
        return out;
    }

    // ---- Field-returning entry points (R) -------------------------------------------------

    template <typename T>
    arma::field<arma::mat> orthogonalizeBatchEffect(const T& S, const arma::field<arma::mat>& reduction_results,
                                                    const arma::mat& design) {
        if (design.n_rows != S.n_rows) {
            throw std::runtime_error("orthogonalizeBatchEffect: design rows must match the number of cells");
        }
        const auto op = as_operator(S);
        arma::mat Z_raw;
        op.rmatmat(design, Z_raw);
        return orthogonalize_field_(op, reduction_results, Z_raw, "batch effect");
    }

    template arma::field<arma::mat>
        orthogonalizeBatchEffect<arma::mat>(const arma::mat& S, const arma::field<arma::mat>& SVD_results,
                                            const arma::mat& design);

    template arma::field<arma::mat>
        orthogonalizeBatchEffect<arma::sp_mat>(const arma::sp_mat& S, const arma::field<arma::mat>& SVD_results,
                                               const arma::mat& design);

    template <typename T>
    arma::field<arma::mat> orthogonalizeBasal(const T& S, const arma::field<arma::mat>& reduction_results,
                                              const arma::mat& basal_state) {
        return orthogonalize_field_(as_operator(S), reduction_results, basal_state, "basal");
    }

    template arma::field<arma::mat>
        orthogonalizeBasal<arma::mat>(const arma::mat& S, const arma::field<arma::mat>& SVD_results,
                                      const arma::mat& basal_state);

    template arma::field<arma::mat>
        orthogonalizeBasal<arma::sp_mat>(const arma::sp_mat& S, const arma::field<arma::mat>& SVD_results,
                                         const arma::mat& basal_state);

    arma::field<arma::mat> orthogonalizeBatchEffect_sparse_labels(
        const arma::sp_mat& S,
        const arma::field<arma::mat>& reduction_results,
        const arma::Col<arma::sword>& batch_labels,
        arma::uword n_batches) {

        if (n_batches == 0) {
            throw std::runtime_error("orthogonalizeBatchEffect: n_batches must be positive");
        }
        const SparseMatrixOperator op(S);
        arma::mat Z_raw;
        op.rmatmat_indicator(batch_labels, arma::uvec{n_batches}, Z_raw);
        return orthogonalize_field_(op, reduction_results, Z_raw, "batch effect (labels)");
    }

} // namespace actionet
