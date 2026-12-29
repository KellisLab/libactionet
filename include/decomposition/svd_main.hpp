// Interface for singular value decomposition (SVD) algorithms
//
// This header defines SVD result types, algorithm selection constants, and
// the primary decomposition entry points consumed by language bindings and
// downstream modules (kernel reduction, orthogonalization, etc.).

#ifndef ACTIONET_SVD_MAIN_HPP
#define ACTIONET_SVD_MAIN_HPP

#include "libactionet_config.hpp"
#include "decomposition/matrix_operator.hpp"

#include <cstdint>

// SVD algorithm options.
namespace actionet {
    constexpr int ALG_LANCZOS = 0;
    constexpr int ALG_HALKO   = 1;

    /// Default limit on Lanczos restarts.
    constexpr int kLanczosMaxRestarts = 1000;

    /// Default convergence tolerance of Lanczos.  A component i has converged when the norm of its
    /// residual A' u_i - sigma_i v_i is at most tol * sigma_1.
    ///
    /// The bound is relative to the largest singular value.  Singular values are accurate to about
    /// the square of the relative residual, but singular vectors only to the residual divided by the
    /// gap to the next singular value.  When sigma_1 is far above sigma_k, the trailing vectors are
    /// therefore less accurate: with sigma_1 / sigma_k near 1000 and a flat tail (6000 x 2000,
    /// k = 30), the subspace error is 0.18 at 1e-5, 1e-4 at 1e-8 and 1e-6 at 1e-10, for 1, 2 and 2.6
    /// times the products.
    constexpr double kLanczosTol = 1e-5;
}

// Exported
namespace actionet {

    /// @brief Solver diagnostics of a truncated SVD.
    struct SVDDiagnostics {
        bool converged = true;      ///< False when Lanczos stopped at its iteration limit.
        int n_restarts = 0;         ///< Lanczos restarts (0 for Halko).
        std::int64_t n_matvec = 0;  ///< Products with A or A', counted per vector.
    };

    /// @brief Structured result of a truncated SVD: A ≈ U * diag(sigma) * V'.
    struct SVDResult {
        arma::mat U;      ///< Left singular vectors  (m × k)
        arma::vec sigma;  ///< Singular values         (k)
        arma::mat V;      ///< Right singular vectors  (n × k)
        SVDDiagnostics diagnostics;  ///< Not carried by the {U, sigma, V} field shims.
    };

    /// @brief Result of perturbedSVD: corrected SVD plus accumulated perturbation terms.
    struct PerturbedSVDResult {
        arma::mat U;      ///< Updated left singular vectors  (m × k)
        arma::vec sigma;  ///< Updated singular values         (k)
        arma::mat V;      ///< Updated right singular vectors  (n × k)
        arma::mat A;      ///< Accumulated left perturbation  (m × p)
        arma::mat B;      ///< Accumulated right perturbation (n × p)
    };

    /// @brief Pack an SVDResult into the legacy 3-element field {U, sigma, V} (moves the matrices).
    inline arma::field<arma::mat> svdFieldFromResult(SVDResult&& svd) {
        arma::field<arma::mat> out(3);
        out(0) = std::move(svd.U);
        out(1) = std::move(svd.sigma);
        out(2) = std::move(svd.V);
        return out;
    }

    /// @brief Reject a truncated SVD request that has no result.
    ///
    /// @throws std::invalid_argument if @p k is below 1 or either dimension is below 2.
    void check_svd_request(arma::uword rows, arma::uword cols, int k, const char* label);

    /// @brief Compute truncated SVD of an in-memory matrix using the selected algorithm.
    ///
    /// @tparam T Dense or sparse matrix type.
    /// @param A Input matrix.
    /// @param k Number of singular vectors/values, at least 1; clamped to what the matrix allows.
    /// @param max_it Maximum iterations (0 = auto).
    /// @param seed Random seed.
    /// @param algorithm SVD algorithm code. Must be ALG_LANCZOS or ALG_HALKO.
    /// @param verbose Print progress messages.
    /// @param tol Convergence tolerance of Lanczos (see kLanczosTol). Halko ignores it.
    ///
    /// @return Structured SVD result {U (m×k), sigma (k), V (n×k)} with solver diagnostics.
    /// @throws std::invalid_argument for an invalid request (check_svd_request), or if Lanczos gets a
    ///         negative or non-finite @p tol.
    template <typename T>
    SVDResult runSVD_InMemory(const T& A, int k, int max_it = 0, int seed = 0, int algorithm = ALG_LANCZOS,
                              bool verbose = true, double tol = kLanczosTol);

    /// @brief Field-returning form of runSVD_InMemory, kept for the R wrappers.
    ///
    /// @return Field containing {U, sigma, V}.
    template <typename T>
    arma::field<arma::mat> runSVD(const T& A, int k, int max_it = 0, int seed = 0, int algorithm = ALG_LANCZOS, bool verbose = true);

    /// @brief Compute truncated SVD with a matrix operator and explicit algorithm.
    ///
    /// Dispatches to the selected operator overload. Backed operators do not
    /// have a hidden fast path: ALG_LANCZOS calls the MatrixOperator Lanczos
    /// implementation directly, and ALG_HALKO calls Halko.
    ///
    /// @note Default is @c ALG_HALKO — this differs from the in-memory
    /// @c runSVD default (@c ALG_LANCZOS).  Halko is preferred for backed
    /// operators because its number of passes is fixed: @c 2*(iters+1)
    /// products, or @c iters+1 normal products on an operator that reports
    /// @c normal_matmat_is_fused() (svd_halko.hpp), giving a predictable
    /// NNZ-proportional I/O cost model.  See @c context/DECISIONS.md.
    ///
    /// @param op        Matrix operator representing an m × n matrix.
    /// @param k         Number of singular vectors/values to compute, at least 1; clamped to what
    ///                  the matrix allows.
    /// @param max_it    Maximum iterations (0 = auto).
    /// @param seed      Random seed.
    /// @param algorithm SVD algorithm code. Must be ALG_LANCZOS or ALG_HALKO.
    /// @param verbose   Print progress messages if true.
    /// @param tol       Convergence tolerance of Lanczos (see kLanczosTol). Halko ignores it.
    ///
    /// @return Structured SVD result {U (m×k), sigma (k), V (n×k)}.
    /// @throws std::invalid_argument for an invalid request (check_svd_request), or if Lanczos gets a
    ///         negative or non-finite @p tol.
    SVDResult runSVD_Operator(const MatrixOperator& op, int k, int max_it = 0, int seed = 0,
                              int algorithm = ALG_HALKO, bool verbose = true, double tol = kLanczosTol);

    /// @brief Apply perturbation correction to an SVD decomposition (struct API).
    ///
    /// Implements the Brand (2006) perturbation update:  given A ≈ U Σ V' and low-rank
    /// perturbation terms (Apert, Bpert) such that the corrected matrix is
    /// A + Apert * Bpert', compute an updated truncated SVD of the corrected matrix.
    ///
    /// If @p prior contains previously accumulated perturbation terms (non-empty A/B),
    /// the new terms are horizontally concatenated onto them.
    ///
    /// The output columns are oriented with `orient_svd` (utils_decomp.hpp), so their signs
    /// do not depend on the LAPACK implementation or BLAS threading.
    ///
    /// @param svd        Input truncated SVD.
    /// @param Apert      Left perturbation matrix  (m × p).
    /// @param Bpert      Right perturbation matrix (n × p).
    /// @param prior      Optional previously accumulated perturbation (may be nullptr).
    ///
    /// @return Updated SVD with accumulated perturbation terms.
    PerturbedSVDResult perturbedSVD(const SVDResult& svd,
                                    const arma::mat& Apert,
                                    const arma::mat& Bpert,
                                    const PerturbedSVDResult* prior = nullptr);

    /// @brief Legacy overload: perturbedSVD operating on arma::field containers.
    ///
    /// Provided for backward compatibility with orthogonalization and R wrapper code.
    /// New callers should prefer the struct-based overload above.
    ///
    /// @param SVD_results Field containing SVD outputs (3 or 5 elements).
    /// @param A Perturbation matrix A.
    /// @param B Perturbation matrix B.
    ///
    /// @return Field containing corrected SVD outputs {U', sigma', V', A, B}.
    arma::field<arma::mat> perturbedSVD(const arma::field<arma::mat>& SVD_results,
                                        const arma::mat& A, const arma::mat& B);

} // namespace actionet

#endif //ACTIONET_SVD_MAIN_HPP
