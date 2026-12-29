// SVD of small square matrices, without LAPACK.
#ifndef ACTIONET_SVD_SMALL_HPP
#define ACTIONET_SVD_SMALL_HPP

#include "libactionet_config.hpp"
#include "core/execution_policy.hpp"

namespace actionet {

/// @brief SVD of a small square matrix: `A = U diag(s) V'`, `s` decreasing, U and V orthogonal.
///
/// Householder bidiagonalization and implicit QR diagonalization, with rotations applied by rows
/// on the OpenMP team (kernels/dense_kernels.hpp) so LAPACK's BLAS thread pool is never woken
/// and results do not depend on the thread count.
///
/// @return False if @p A has a NaN or infinite entry, or if the QR iteration does not converge.
bool svd_small(const arma::mat& A, arma::mat& U, arma::vec& s, arma::mat& V,
               const ExecutionPolicy& pol = {});

/// @brief `A / scale`, dividing every entry: `1 / scale` overflows when @p scale is subnormal.
arma::mat divide_by_scale(const arma::mat& A, double scale);

} // namespace actionet

#endif // ACTIONET_SVD_SMALL_HPP
