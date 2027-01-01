// Orthogonalization method for batch correction
#ifndef ACTIONET_ORTHOGONALIZATION_HPP
#define ACTIONET_ORTHOGONALIZATION_HPP

#include "libactionet_config.hpp"
#include "action/reduce_kernel.hpp"

// A correction removes gene-space directions from a reduction.  Every entry point builds or
// takes a raw subspace Z_raw (genes x q), then:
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
// Step 3 differs:
//   - orthogonalize() computes the truncated SVD of the corrected matrix S + B A' itself, at
//     the width of the input reduction. This costs a full SVD.
//   - The field-returning entry points (R) update the truncated reduction with perturbedSVD.
//     The part of S that the reduction discarded still has the removed directions, so they
//     reappear in the trailing components, about one per direction removed.

namespace actionet {

    /// @brief Remove the gene-space directions span(Z_raw) from a reduction.
    ///
    /// Batch correction with a design D (cells x q) has Z_raw = S' D: MatrixOperator::rmatmat,
    /// or MatrixOperator::rmatmat_indicator for batch labels.  Basal correction has the basal
    /// expression profile itself.
    ///
    /// S must be the matrix @p reduction was computed from: the stored history is checked
    /// against S during the S Z pass.
    ///
    /// @param S         Matrix operator (cells x genes, obs x var).
    /// @param reduction Reduction from reduceKernel_Operator() or a previous correction, in
    ///                  public Plan 02 layout {S_r, sigma, U, A, B}.
    /// @param Z_raw     Directions to remove (genes x q). May be rank deficient.
    /// @param svd_alg   ALG_LANCZOS or ALG_HALKO.
    /// @param max_it    Maximum SVD iterations (0 = solver default).
    /// @param seed      Random seed.
    /// @param tol       Convergence tolerance of Lanczos (see kLanczosTol). Halko ignores it.
    /// @param verbose   Print the correction rank and the progress of the solve.
    ///
    /// @return Corrected reduction in the same layout, with the SVD diagnostics.
    /// @throws std::invalid_argument if the stored history does not match S.
    KernelReductionResult orthogonalize(const MatrixOperator& S, const KernelReductionResult& reduction,
                                        const arma::mat& Z_raw, int svd_alg, int max_it = 0, int seed = 0,
                                        double tol = kLanczosTol, bool verbose = true);

    // ---- Field-returning entry points (R): update of the truncated reduction --------------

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
    /// Z_raw = S' * D is summed over the nonzeros (kernels::group_sum), at a cost that does
    /// not depend on the number of batches.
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

} // namespace actionet

#endif //ACTIONET_ORTHOGONALIZATION_HPP
