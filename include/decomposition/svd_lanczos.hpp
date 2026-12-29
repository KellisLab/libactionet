// Truncated SVD via thick-restarted block Golub-Kahan-Lanczos bidiagonalization.
#ifndef ACTIONET_SVD_LANCZOS_HPP
#define ACTIONET_SVD_LANCZOS_HPP

#include "libactionet_config.hpp"
#include "decomposition/lanczos_driver.hpp"
#include "decomposition/matrix_operator.hpp"
#include "decomposition/svd_main.hpp"

namespace actionet {

/// @brief Compute truncated SVD of a MatrixOperator with explicit Lanczos options.
SVDResult svdLanczos(const MatrixOperator& A, const LanczosOptions& opt);

/// @brief Compute truncated SVD of a MatrixOperator using Thick-Restart Block Lanczos.
///
/// @p tol is the convergence tolerance, relative to the largest singular value (see kLanczosTol).
SVDResult svdLanczos(const MatrixOperator& A, int dim = 30, int max_it = kLanczosMaxRestarts, int seed = 0,
                     bool verbose = true, double tol = kLanczosTol);

/// @brief The same solve for a dense in-memory matrix.
SVDResult svdLanczos(const arma::mat& A, int dim = 30, int max_it = kLanczosMaxRestarts, int seed = 0,
                     bool verbose = true, double tol = kLanczosTol);

/// @brief The same solve for a sparse in-memory matrix, on the parallel sparse kernels.
SVDResult svdLanczos(const arma::sp_mat& A, int dim = 30, int max_it = kLanczosMaxRestarts, int seed = 0,
                     bool verbose = true, double tol = kLanczosTol);

} // namespace actionet

#endif // ACTIONET_SVD_LANCZOS_HPP
