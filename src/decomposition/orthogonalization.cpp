#include "decomposition/orthogonalization.hpp"
#include "decomposition/matrix_operator.hpp"
#include "decomposition/svd_main.hpp"
#include "utils_internal/utils_decomp.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
    actionet::SVDResult svd_from_reduction_(const actionet::KernelReductionResult& reduction) {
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
    arma::mat prior_gene_basis_(const actionet::KernelReductionResult& reduction) {
        const arma::uword n_genes = reduction.U.n_rows;
        arma::mat prior = arma::ones<arma::mat>(n_genes, 1);
        if (reduction.A.n_elem != 0) {
            prior = arma::join_rows(reduction.A, prior);
        }
        return actionet::orthonormal_basis(prior);
    }

    // Orthonormal basis for span(Z_raw) after projecting out the prior gene-space
    // directions. Projecting first guarantees K * Z == S * Z for the current kernel K, so
    // the deflation never re-removes a direction (re-removing the gene-mean direction
    // reflects it back into the embedding) and never breaks row-centering, which makes
    // the former intercept augmentation identically zero.
    arma::mat correction_basis_(const arma::mat& Z_raw, const arma::mat& prior) {
        const double ref_norm = actionet::max_column_norm(Z_raw);
        arma::mat Z = Z_raw;
        for (int pass = 0; pass < 2; ++pass) {
            Z -= prior * (prior.t() * Z);
        }
        Z = actionet::orthonormal_basis(Z, ref_norm);
        Z -= prior * (prior.t() * Z);
        return actionet::orthonormal_basis(Z);
    }

    // Shared body for every orthogonalize* entry point. Callers supply the raw gene-space
    // subspace (S' * design for batch correction, the basal profile for basal correction);
    // the deflation adds the rank-q update -(S Z) Z' to the reduction.
    actionet::KernelReductionResult orthogonalize_core_(const actionet::MatrixOperator& S,
                                                        const actionet::KernelReductionResult& reduction,
                                                        const arma::mat& Z_raw,
                                                        const char* label) {
        stdout_printf("Orthogonalizing %s:\n", label);
        FLUSH;

        if (Z_raw.n_rows != reduction.U.n_rows || Z_raw.n_rows != S.cols()) {
            throw std::runtime_error("orthogonalization: correction subspace rows must match the number of genes");
        }
        if (reduction.S_r.n_rows != S.rows()) {
            throw std::runtime_error("orthogonalization: S_r rows must match the number of cells");
        }

        actionet::SVDResult svd = svd_from_reduction_(reduction);
        actionet::PerturbedSVDResult prior_buf;
        const actionet::PerturbedSVDResult* prior_ptr = nullptr;
        if (has_prior_history_(reduction)) {
            prior_buf = prior_from_reduction_(reduction);
            prior_ptr = &prior_buf;
        }

        arma::mat Z = correction_basis_(Z_raw, prior_gene_basis_(reduction));
        stdout_printf("\tCorrection rank: %llu of %llu requested directions\n",
                      static_cast<unsigned long long>(Z.n_cols),
                      static_cast<unsigned long long>(Z_raw.n_cols));
        if (Z.n_cols == 0) {
            stdout_printf("\tNo directions remain outside the prior perturbation terms; reduction unchanged.\n");
            FLUSH;
            return reduction;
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
        return actionet::kernelFieldFromResult(orthogonalize_core_(S, reduction, Z_raw, label));
    }

    void check_design_rows_(arma::uword design_rows, arma::uword n_cells) {
        if (design_rows != n_cells) {
            throw std::runtime_error("orthogonalizeBatchEffect: design rows must match the number of cells");
        }
    }

    actionet::DenseMatrixOperator as_operator_(const arma::mat& S) { return actionet::DenseMatrixOperator(S); }
    actionet::SparseMatrixOperator as_operator_(const arma::sp_mat& S) { return actionet::SparseMatrixOperator(S); }
} // namespace

namespace actionet {

    template <typename T>
    arma::field<arma::mat> orthogonalizeBatchEffect(const T& S, const arma::field<arma::mat>& reduction_results,
                                                    const arma::mat& design) {
        check_design_rows_(design.n_rows, S.n_rows);
        // Z = S.t() * design: (cells x genes)' * (cells x q) = genes x q
        arma::mat Z_raw = arma::mat(S.t() * design);
        return orthogonalize_field_(as_operator_(S), reduction_results, Z_raw, "batch effect");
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
        return orthogonalize_field_(as_operator_(S), reduction_results, basal_state, "basal");
    }

    template arma::field<arma::mat>
        orthogonalizeBasal<arma::mat>(const arma::mat& S, const arma::field<arma::mat>& SVD_results,
                                      const arma::mat& basal_state);

    template arma::field<arma::mat>
        orthogonalizeBasal<arma::sp_mat>(const arma::sp_mat& S, const arma::field<arma::mat>& SVD_results,
                                         const arma::mat& basal_state);

    // ---- Sparse one-hot fast path for batch correction ------------------------------------

    arma::field<arma::mat> orthogonalizeBatchEffect_sparse_labels(
        const arma::sp_mat& S,
        const arma::field<arma::mat>& reduction_results,
        const arma::Col<arma::sword>& batch_labels,
        arma::uword n_batches) {

        const arma::uword n_cells = S.n_rows;
        const arma::uword n_genes = S.n_cols;
        if (batch_labels.n_elem != n_cells) {
            throw std::runtime_error(
                "orthogonalizeBatchEffect_sparse_labels: batch_labels length must equal n_cells");
        }
        if (n_batches == 0) {
            throw std::runtime_error(
                "orthogonalizeBatchEffect_sparse_labels: n_batches must be positive");
        }

        // Z = S' * D (genes × n_batches) from one pass over the CSC nonzeros of S
        // (column = gene, row = cell). Cells with negative labels are skipped.
        arma::mat Z(n_genes, n_batches, arma::fill::zeros);
        for (auto it = S.begin(); it != S.end(); ++it) {
            const arma::sword lbl = batch_labels(it.row());
            if (lbl < 0) continue;
            const arma::uword col = static_cast<arma::uword>(lbl);
            if (col >= n_batches) {
                throw std::runtime_error(
                    "orthogonalizeBatchEffect_sparse_labels: batch label out of range");
            }
            Z(it.col(), col) += (*it);
        }

        return orthogonalize_field_(SparseMatrixOperator(S), reduction_results, Z,
                                    "batch effect (sparse one-hot fast path)");
    }

    // ---- Operator-backed orthogonalization ------------------------------------------------

    KernelReductionResult orthogonalizeBatchEffect_Operator(
        const MatrixOperator& S,
        const KernelReductionResult& reduction,
        const arma::mat& design) {

        check_design_rows_(design.n_rows, S.rows());
        // Z = S.t() * design: rmatmat computes S' * X where X is (n_obs x q) -> (n_var x q)
        arma::mat Z_raw;
        S.rmatmat(design, Z_raw);
        return orthogonalize_core_(S, reduction, Z_raw, "batch effect (operator)");
    }

    KernelReductionResult orthogonalizeBasal_Operator(
        const MatrixOperator& S,
        const KernelReductionResult& reduction,
        const arma::mat& basal_state) {

        return orthogonalize_core_(S, reduction, basal_state, "basal (operator)");
    }

} // namespace actionet
