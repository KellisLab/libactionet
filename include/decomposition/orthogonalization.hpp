// Orthogonalization method for batch correction
#ifndef ACTIONET_ORTHOGONALIZATION_HPP
#define ACTIONET_ORTHOGONALIZATION_HPP

#include "libactionet_config.hpp"
#include "action/reduce_kernel.hpp"

// Every entry point below builds a raw gene-space subspace Z_raw (genes × q) and then:
//   1. projects Z_raw off span([A, 1]): the accumulated gene-space history A of the
//      reduction (for reduce_kernel output, the gene-mean direction and the all-ones
//      vector) plus the all-ones vector removed by row-centering;
//   2. orthonormalizes the remainder, dropping numerically dependent directions
//      (rank-deficient designs such as within-group centered one-hots are allowed);
//   3. removes those directions and appends Z (genes) and -S Z (cells) to the history A / B.
// Step 1 makes S Z equal to K Z for the current kernel K, so a correction never removes
// a direction the kernel already excludes. If nothing remains after step 1 the reduction
// is returned unchanged.
//
// Step 3 differs between the two families:
//   - The typed entry points (_Operator, _Labels) compute the truncated SVD of the corrected
//     matrix S + B A' itself, at the width of the input reduction. This costs a full SVD.
//   - The field-returning entry points (R) update the truncated reduction with perturbedSVD.
//     The part of S that the reduction discarded still has the removed directions, so they
//     reappear in the trailing components, about one per direction removed.

namespace actionet {

    /// @brief Orthogonalize a reduced representation against a batch design matrix.
    ///
    /// AnnData-native orientation (Plan 02): S is cells × genes and Z_raw = S.t() * design.
    ///
    /// @tparam T Dense or sparse matrix type.
    /// @param S Original input matrix (cells × genes).
    /// @param reduction_results Reduction field from reduceKernel(), in public
    ///                          Plan 02 layout {S_r, sigma, U, A, B}.
    /// @param design Batch design matrix (cells × covariates). May be rank deficient.
    ///
    /// @return Corrected reduction field in the same public layout.
    template <typename T>
    arma::field<arma::mat> orthogonalizeBatchEffect(const T& S, const arma::field<arma::mat>& reduction_results,
                                                    const arma::mat& design);

    /// @brief Orthogonalize a reduced representation against a basal expression profile.
    ///
    /// @tparam T Dense or sparse matrix type.
    /// @param S Original input matrix (cells × genes).
    /// @param reduction_results Reduction field from reduceKernel(), in public
    ///                          Plan 02 layout {S_r, sigma, U, A, B}.
    /// @param basal_state Basal expression vector/matrix (genes × q), used as Z_raw.
    ///
    /// @return Corrected reduction field in the same public layout.
    template <typename T>
    arma::field<arma::mat> orthogonalizeBasal(const T& S, const arma::field<arma::mat>& reduction_results,
                                              const arma::mat& basal_state);

    /// @brief Sparse-matrix fast path for batch correction with one-hot batch labels.
    ///
    /// When the design matrix is one-hot (each cell belongs to exactly one batch),
    /// `Z_raw = S' * D` can be computed by a single linear pass over the sparse
    /// nonzeros: each (cell i, gene j, value v) contributes v to Z_raw(j, label(i)).
    /// Cost is O(nnz + g*b), independent of the number of batches `b`,
    /// versus O(nnz * b) for the generic sparse-dense product.
    ///
    /// @param S            Sparse cell × gene matrix.
    /// @param reduction_results Reduction field (Plan 02 layout).
    /// @param batch_labels Integer batch index per cell, values in [0, n_batches).
    ///                     Negative values mean "no batch" and are skipped.
    /// @param n_batches    Number of distinct batch indices.
    ///
    /// @return Corrected reduction field in the same public layout.
    arma::field<arma::mat> orthogonalizeBatchEffect_sparse_labels(
        const arma::sp_mat& S,
        const arma::field<arma::mat>& reduction_results,
        const arma::Col<arma::sword>& batch_labels,
        arma::uword n_batches);

    // ---- Typed entry points: SVD of the corrected matrix ----------------------------------

    /// @brief Remove the batch effect of a design matrix from a reduction.
    ///
    /// Z_raw = S' * design. S must be the matrix @p reduction was computed from: its stored
    /// history is checked against S during the S Z pass.
    ///
    /// @param S         Matrix operator (cells × genes, obs × var).
    /// @param reduction Current reduction from reduceKernel_Operator() or a previous
    ///                  correction, in public Plan 02 layout {S_r, sigma, U, A, B}.
    /// @param design    Batch design matrix (cells × covariates). May be rank deficient.
    /// @param svd_alg   ALG_IRLB or ALG_HALKO.
    /// @param max_it    Maximum SVD iterations (0 = solver default).
    /// @param seed      Random seed.
    ///
    /// @return Corrected reduction in the same layout, with the SVD diagnostics.
    /// @throws std::invalid_argument if the stored history does not match S.
    KernelReductionResult orthogonalizeBatchEffect_Operator(
        const MatrixOperator& S,
        const KernelReductionResult& reduction,
        const arma::mat& design,
        int svd_alg = ALG_HALKO, int max_it = 0, int seed = 0);

    /// @brief orthogonalizeBatchEffect_Operator for a one-hot design given as labels.
    ///
    /// Z_raw is summed in one pass over the nonzeros, whatever the number of batches.
    ///
    /// @param batch_labels Batch index per cell in [0, n_batches); negative values are skipped.
    /// @param n_batches    Number of distinct batch indices.
    KernelReductionResult orthogonalizeBatchEffect_Labels(
        const SparseMatrixOperator& S,
        const KernelReductionResult& reduction,
        const arma::Col<arma::sword>& batch_labels,
        arma::uword n_batches,
        int svd_alg = ALG_IRLB, int max_it = 0, int seed = 0);

    /// @brief Remove basal expression profiles from a reduction.
    ///
    /// @param basal_state Basal expression vector/matrix (genes × q), used as Z_raw.
    ///                    Other parameters as in orthogonalizeBatchEffect_Operator.
    KernelReductionResult orthogonalizeBasal_Operator(
        const MatrixOperator& S,
        const KernelReductionResult& reduction,
        const arma::mat& basal_state,
        int svd_alg = ALG_HALKO, int max_it = 0, int seed = 0);

} // namespace actionet

#endif //ACTIONET_ORTHOGONALIZATION_HPP
