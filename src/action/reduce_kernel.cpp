// Kernel reduction for the ACTION algorithm.
//
// Implements the reduction pipeline described in reduce_kernel.hpp:
//   centering terms A, B → SVD of S + B A' (cells x genes) → rounding/scaling → S_r (cells x k)
// The precomputed-SVD and field-returning entry points instead update a truncated SVD of S
// with perturbedSVD, which cannot recover what that SVD discarded.
//
// AnnData-native orientation (Plan 02):
//   S is cells x genes.  Gene-space (col-space) perturbation → A (genes x p).
//   Cell-space (row-space) perturbation → B (cells x p).
//   S_r is assembled from the left singular vectors U (cells x k), not V.

#include "action/reduce_kernel.hpp"
#include "core/parallel.hpp"
#include "decomposition/right_filtered_operator.hpp"
#include "decomposition/side_product_operator.hpp"
#include "decomposition/svd_main.hpp"
#include "kernels/dense_kernels.hpp"
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace actionet {

    // ---- Internal helpers (in-memory perturbation computation) ----------------------------

    namespace {
        /// @brief Assemble (A, B) from the gene-mean direction and the two-column projection.
        ///
        /// Given the normalised gene-mean direction @p a1 (length n_genes) and the
        /// caller-materialised projection @p projected (cells x 2), whose columns are
        /// respectively @c S*a1 and @c S*ones (or their operator-backed equivalents),
        /// this helper produces the rank-2 centering perturbation:
        ///   b1 = -projected.col(0)
        ///   b2 = -(mean(a1) * b1 + projected.col(1) / n_genes)
        ///   a2 = ones(n_genes)
        ///   A  = [a1, a2] (genes x 2)
        ///   B  = [b1, b2] (cells x 2)
        void assemblePerturbationFromMeansAndProjection(const arma::vec& a1,
                                                        const arma::mat& projected,
                                                        arma::uword n_genes,
                                                        arma::mat& A,
                                                        arma::mat& B) {
            arma::vec b1 = -projected.col(0);
            arma::vec c = projected.col(1) / static_cast<double>(n_genes);
            double a1_mean = arma::mean(a1);
            arma::vec a2 = arma::ones<arma::vec>(n_genes);
            arma::vec b2 = -(a1_mean * b1 + c);
            A = arma::join_rows(a1, a2);
            B = arma::join_rows(b1, b2);
        }

        /// @brief Validate that SVD dimensions are self-consistent and compatible with
        ///        perturbation matrices A and B.
        ///
        /// With the AnnData-native orientation (S is cells × genes):
        ///   svd.U is (cells × k), svd.V is (genes × k).
        ///   A (genes × p) corresponds to the col-space (V side).
        ///   B (cells × p) corresponds to the row-space (U side).
        void validateSVDAndPerturbation(const SVDResult& svd, const arma::mat& A, const arma::mat& B) {
            if (svd.U.n_cols != svd.sigma.n_elem) {
                throw std::runtime_error("applyKernelPostSVD: U.n_cols != sigma.n_elem");
            }
            if (svd.V.n_cols != svd.sigma.n_elem) {
                throw std::runtime_error("applyKernelPostSVD: V.n_cols != sigma.n_elem");
            }
            // A is genes × p → must match V.n_rows (genes)
            if (A.n_rows != svd.V.n_rows) {
                throw std::runtime_error("applyKernelPostSVD: A.n_rows != V.n_rows (genes)");
            }
            // B is cells × p → must match U.n_rows (cells)
            if (B.n_rows != svd.U.n_rows) {
                throw std::runtime_error("applyKernelPostSVD: B.n_rows != U.n_rows (cells)");
            }
            if (A.n_cols != B.n_cols) {
                throw std::runtime_error("applyKernelPostSVD: A.n_cols != B.n_cols");
            }
        }

        /// @brief The normalised gene-mean direction a1 = mu / ||mu|| of S (cells × genes),
        ///        from one pass (S' * ones).
        arma::vec geneMeanDirection(const MatrixOperator& S) {
            arma::uword m = S.rows();  // cells (obs)
            arma::uword n = S.cols();  // genes (var)
            if (m == 0 || n == 0) {
                throw std::runtime_error("computeKernelPerturbationTerms: empty matrix");
            }

            // Gene means (column means of cells × genes) via rmatvec with all-ones over cells.
            // rmatvec: S' * ones_m = (cells × genes)' * (cells × 1) → genes-length
            arma::vec ones_m = arma::ones<arma::vec>(m);
            arma::vec mu_sum(n);
            S.rmatvec(ones_m, mu_sum);
            arma::vec mu = mu_sum / static_cast<double>(m);   // gene means, length = n

            const auto engine = S.products_use_blas() ? kernels::Engine::Blas : kernels::Engine::Team;
            const double mu_norm = kernels::norm2(mu.memptr(), static_cast<std::int64_t>(mu.n_elem), engine,
                                                  S.execution_policy());
            if (mu_norm <= std::numeric_limits<double>::epsilon()) {
                throw std::runtime_error("computeKernelPerturbationTerms: mean vector has zero norm");
            }

            return mu / mu_norm;                               // genes-length
        }

        /// @brief The gene-side centering terms A = [a1, ones] (genes × 2).  They are also the
        ///        columns whose products with S give the cell-side terms.
        arma::mat centeringDirections(const arma::vec& a1) {
            arma::mat rhs(a1.n_elem, 2);                       // genes x 2
            rhs.col(0) = a1;
            rhs.col(1).ones();
            return rhs;
        }

        /// @brief Centering perturbation terms of S (cells × genes), from two passes.
        ///
        ///   a1 = mu / ||mu||    (normalised gene-mean direction, genes-length)
        ///   b1 = -(S * a1)      (cell-length projection)
        ///   a2 = ones           (gene-length all-ones vector)
        ///   b2 = -(mean(a1) * b1 + row_means_of_S)
        ///
        /// A = [a1, a2] (genes × 2), B = [b1, b2] (cells × 2).
        void computeKernelPerturbationTerms(const MatrixOperator& S, arma::mat& A, arma::mat& B) {
            const arma::vec a1 = geneMeanDirection(S);
            arma::mat projected;
            cancellation_point();
            S.matmat(centeringDirections(a1), projected);      // cells x 2
            assemblePerturbationFromMeansAndProjection(a1, projected, S.cols(), A, B);
        }

        // Build the reduction from an oriented SVD of the centered matrix and its history.
        KernelReductionResult assemble_reduction(SVDResult&& svd, arma::mat&& A, arma::mat&& B) {
            // Discretisation step: round the LEFT singular vectors (cells × k) to a grid
            // determined by epsilon = 0.01 / sqrt(n_cells).  This suppresses small numerical
            // noise in the cell coordinates before scaling by the singular values to form S_r.
            // The constant 0.01 was empirically chosen to balance noise suppression against
            // loss of discriminating detail in downstream archetypal analysis.
            const double epsilon = 0.01 / std::sqrt(static_cast<double>(svd.U.n_rows));
            for (arma::uword i = 0; i < svd.U.n_cols; ++i) {
                const double sigma = svd.sigma(i);
                double* col = svd.U.colptr(i);
                for (arma::uword j = 0; j < svd.U.n_rows; ++j) {
                    col[j] = std::round(col[j] / epsilon) * epsilon * sigma;
                }
            }

            KernelReductionResult out;
            out.S_r   = std::move(svd.U);  // cells × k
            out.sigma = std::move(svd.sigma);
            out.U     = std::move(svd.V);  // genes × k  (right singular vectors = gene loadings)
            out.A     = std::move(A);      // genes × p
            out.B     = std::move(B);      // cells × p
            out.svd_diagnostics = svd.diagnostics;
            return out;
        }
    } // namespace

    // ---- Core post-SVD kernel assembly ---------------------------------------------------

    KernelReductionResult applyKernelPostSVD(const SVDResult& svd, const arma::mat& A, const arma::mat& B) {
        validateSVDAndPerturbation(svd, A, B);

        // S (cells × genes): row-space = cells (B), col-space = genes (A).
        // perturbedSVD(svd, Apert, Bpert) expects:
        //   Apert for the row-space side (left/U side) → B (cells × p)
        //   Bpert for the col-space side (right/V side) → A (genes × p)
        PerturbedSVDResult perturbed = perturbedSVD(svd, B, A);

        SVDResult updated;
        updated.U = std::move(perturbed.U);
        updated.sigma = std::move(perturbed.sigma);
        updated.V = std::move(perturbed.V);
        updated.diagnostics = svd.diagnostics;
        return assemble_reduction(std::move(updated), std::move(perturbed.B), std::move(perturbed.A));
    }

    arma::mat historyFilter(const arma::mat& A) {
        if (A.n_cols == 0) {
            return arma::mat(A.n_rows, 0);
        }
        if (A.n_cols < 2 || !arma::all(A.col(1) == 1.0)) {
            throw std::invalid_argument(
                "historyFilter: the gene-side history must start with the gene-mean direction and a column of ones");
        }
        arma::mat C = -A;
        C.col(1) = arma::mean(A.col(0)) * A.col(0) - 1.0 / static_cast<double>(A.n_rows);
        return C;
    }

    // ---- Operator-backed entry points ----------------------------------------------------

    KernelReductionResult reduceKernelFromSVD_Operator(const MatrixOperator& S, const SVDResult& svd, bool verbose) {
        if (verbose) {
            stdout_printf("Computing reduced ACTION kernel from precomputed SVD (operator):\n");
            FLUSH;
        }

        arma::mat A, B;
        computeKernelPerturbationTerms(S, A, B);
        KernelReductionResult out = applyKernelPostSVD(svd, A, B);

        if (verbose) {
            stdout_printf("Kernel computed successfully.\n");
            FLUSH;
        }
        return out;
    }

    KernelReductionResult reduceKernel_Operator(const MatrixOperator& S, int k, int svd_alg, int max_it,
                                                int seed, bool verbose, double tol) {
        if (verbose) {
            stdout_printf("Computing reduced ACTION kernel (operator):\n");
            FLUSH;
        }
        check_svd_request(S.rows(), S.cols(), k, "reduceKernel_Operator");

        arma::mat A, B;
        SVDResult svd;
        if (S.reads_storage_per_pass() && !S.products_use_blas()) {
            // Every product reads the file.  The solve needs only the gene-side terms A; the
            // cell-side terms B = -S [a1, ones] (up to the mean shift) are needed after it.
            // They ride on the first forward product of the solve as two more columns, which
            // the kernels compute with the bits of a product of their own
            // (side_product_operator.hpp): one pass for the gene means, then the solve.
            const arma::vec a1 = geneMeanDirection(S);
            A = centeringDirections(a1);
            cancellation_point();
            const SideProductOperator with_side(S, A);
            const RightFilteredOperator centered(with_side, A, historyFilter(A));
            svd = runSVD_Operator(centered, k, max_it, seed, svd_alg, verbose, tol);
            arma::mat A_again;
            assemblePerturbationFromMeansAndProjection(a1, with_side.side(), S.cols(), A_again, B);
        } else {
            computeKernelPerturbationTerms(S, A, B);
            const RightFilteredOperator centered(S, A, historyFilter(A));
            svd = runSVD_Operator(centered, k, max_it, seed, svd_alg, verbose, tol);
        }
        KernelReductionResult out = assemble_reduction(std::move(svd), std::move(A), std::move(B));

        if (verbose) {
            stdout_printf("Kernel computed successfully.\n");
            FLUSH;
        }
        return out;
    }

    // ---- Field-returning entry points (R) ------------------------------------------------

    template <typename T>
    arma::field<arma::mat> reduceKernel(const T& S, int k, int svd_alg, int max_it, int seed, bool verbose) {
        // R keeps the truncated update until it opts in (see TODO.md).
        const SVDResult svd = runSVD_InMemory(S, k, max_it, seed, svd_alg, verbose);
        return kernelFieldFromResult(reduceKernelFromSVD_Operator(as_operator(S), svd, verbose));
    }

    template arma::field<arma::mat> reduceKernel<arma::mat>(const arma::mat& S, int k, int svd_alg,
                                                            int iter, int seed, bool verbose);

    template arma::field<arma::mat> reduceKernel<arma::sp_mat>(const arma::sp_mat& S, int k, int svd_alg,
                                                               int iter, int seed, bool verbose);
} // namespace actionet
