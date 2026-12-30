// Singular value decomposition (SVD) with Halko method
// Implemented from: N Halko, P. G Martinsson, and J. A Tropp. Finding structure with
// randomness: Probabilistic algorithms for constructing approximate matrix
// decompositions. Siam Review, 53(2):217-288, 2011.
#ifndef ACTIONET_SVD_HALKO_HPP
#define ACTIONET_SVD_HALKO_HPP

#include "libactionet_config.hpp"
#include "decomposition/matrix_operator.hpp"
#include "decomposition/svd_main.hpp"

namespace actionet {

/// @brief Randomized SVD using the Halko method (driver: halko_driver.hpp).
///
/// Computes a rank-@p dim approximation of @p A from a sketch of `dim + 10` columns (at
/// most `min(m, n)`), refined by power iterations, followed by an exact SVD of the projected matrix.
///
/// Passes over @p A: `2 * (iters + 1)` products, one of A or A' each.  Where
/// `A.normal_matmat_is_fused()` (a backed sparse operator on a CSR file with m >= n, unless its
/// `fuse_normal` option is off; in-memory operators never), the fused variant of the driver runs
/// instead (`HalkoOptions::fused_power`): `iters + 1` normal products, each one pass, plus one
/// product with A' only if the last block is too ill-conditioned to recover A' Q without it.  The
/// fused variant always sketches the columns (A * Omega), the other one the smaller side, so the
/// two agree up to rounding for m >= n and give different approximations for m < n.  The backed
/// operators report a fused pass only for m >= n, so on them the choice changes the last digits
/// of a result and nothing else; an operator of another kind that reports it for m < n gets the
/// fused variant there too.
///
/// @param A       Operator for an m × n matrix, m and n at least 2 (throws otherwise).
/// @param dim     Number of singular triplets, clamped to `min(m, n) - 2` (at least 1).
/// @param iters   Number of power iterations (default 5; higher = more accurate, slower).
/// @param seed    Seed of the Gaussian sketch (`randNorm`); the result is deterministic.
/// @param verbose Print progress messages if true.
///
/// @return {U (m×dim), sigma (dim), V (n×dim)}; `diagnostics.n_matvec` counts the sketch columns
///         multiplied by A or A'.
SVDResult svdHalko(const MatrixOperator& A, int dim, int iters = 5, int seed = 0, bool verbose = true);

/// @brief The same solve for a dense in-memory matrix.
SVDResult svdHalko(const arma::mat& A, int dim, int iters = 5, int seed = 0, bool verbose = true);

/// @brief The same solve for a sparse in-memory matrix, on the parallel sparse kernels.
SVDResult svdHalko(const arma::sp_mat& A, int dim, int iters = 5, int seed = 0, bool verbose = true);

} // namespace actionet

#endif //ACTIONET_SVD_HALKO_HPP
