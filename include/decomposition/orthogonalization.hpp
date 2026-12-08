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
//   3. deflates the reduction by the rank-q update -(S Z) Z' through perturbedSVD and
//      appends Z (genes) and -S Z (cells) to the history A / B.
// Step 1 makes S Z equal to K Z for the current kernel K, so a correction never removes
// a direction the kernel already excludes. If nothing remains after step 1 the reduction
// is returned unchanged.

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

    // ---- Operator-backed orthogonalization ------------------------------------------------

    /// @brief Orthogonalize a reduced representation against a batch design matrix
    ///        using a MatrixOperator for the backed matrix products.
    ///
    /// AnnData-native orientation (Plan 02): S operator is cells × genes.
    ///   Z_raw = S.rmatmat(design)  (genes × q via S' * design)
    ///   B     = -(S.matmat(Z))     (cells × q via S * Z)
    ///
    /// @param S       Matrix operator (cells × genes, obs × var).
    /// @param reduction Current reduction state from reduceKernel(), in public
    ///                  Plan 02 layout {S_r, sigma, U, A, B}.
    /// @param design  Batch design matrix (cells × covariates). May be rank deficient.
    ///
    /// @return Updated reduction state in the same public layout.
    KernelReductionResult orthogonalizeBatchEffect_Operator(
        const MatrixOperator& S,
        const KernelReductionResult& reduction,
        const arma::mat& design);

    /// @brief Orthogonalize a reduced representation against a basal expression
    ///        profile using a MatrixOperator for the backed matrix products.
    ///
    /// AnnData-native orientation (Plan 02): S operator is cells × genes.
    ///   Z_raw = basal_state        (genes × q)
    ///   B     = -(S.matmat(Z))     (cells × q via S * Z)
    ///
    /// @param S           Matrix operator (cells × genes, obs × var).
    /// @param reduction   Current reduction state from reduceKernel(), in public
    ///                    Plan 02 layout {S_r, sigma, U, A, B}.
    /// @param basal_state Basal expression vector/matrix (genes × q).
    ///
    /// @return Updated reduction state in the same public layout.
    KernelReductionResult orthogonalizeBasal_Operator(
        const MatrixOperator& S,
        const KernelReductionResult& reduction,
        const arma::mat& basal_state);

} // namespace actionet

#endif //ACTIONET_ORTHOGONALIZATION_HPP
