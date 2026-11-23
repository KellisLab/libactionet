#ifndef ACTIONET_UTILS_DECOMP_HPP
#define ACTIONET_UTILS_DECOMP_HPP

#include "libactionet_config.hpp"

namespace actionet {

/// @brief Gram-Schmidt orthogonalization.
///
/// Stops at the first column whose residual norm is below the absolute
/// threshold `1e-4` and zeroes it together with every later column. Callers
/// that need rank detection should use `orthonormal_basis` or
/// `orthonormal_factor` instead.
void gram_schmidt(arma::mat &A);

/// Default relative tolerance below which a direction is treated as numerically dependent.
constexpr double kRankRelTol = 1e-10;

/// @brief Orthonormal basis for the column space of @p X, dropping dependent directions.
///
/// Directions whose singular value is at most `rel_tol * max(ref_norm, sigma_max(X))`
/// are discarded. Pass the norm of the matrix @p X was derived from as @p ref_norm when
/// @p X is a residual, so roundoff left after a projection is not mistaken for signal.
///
/// @return Matrix with `X.n_rows` rows and one column per retained direction.
arma::mat orthonormal_basis(const arma::mat& X, double ref_norm = 0.0, double rel_tol = kRankRelTol);

/// @brief Rank-revealing thin factorization `X ≈ Q * R` with `Q` orthonormal or zero by column.
///
/// Well-conditioned inputs reproduce the existing kernels bit for bit: classical
/// Gram-Schmidt with `R = Q' * X` when @p prefer_gram_schmidt is true, Householder
/// `qr_econ` otherwise. If a column's residual falls below `rel_tol * ref_norm` (or below
/// the absolute `gram_schmidt` threshold on that path), the factorization falls back to an
/// SVD that keeps only independent directions; `Q` then carries zero columns and `R` zero
/// rows for the dropped directions, so both stay `n_rows × c` and `c × c`.
///
/// @param X        Input matrix (n_rows × c).
/// @param ref_norm Scale used for the relative test, typically the largest column norm of
///                 the matrix @p X was projected from. Non-positive uses the largest column
///                 norm of @p X.
void orthonormal_factor(const arma::mat& X, double ref_norm, bool prefer_gram_schmidt,
                        arma::mat& Q, arma::mat& R, double rel_tol = kRankRelTol);

/// @brief Largest Euclidean column norm of @p X (0 for empty input).
double max_column_norm(const arma::mat& X);

/// @brief Generate standard normal random matrix.
arma::mat randNorm(int l, int m, int seed);

/// @brief Orient SVD components for sign consistency (modifies in-place).
void orient_SVD(arma::field<arma::mat>& SVD_res);

/// @brief Guard that both per-axis dimensions fit in `INT_MAX`.
///
/// All SVD algorithms in libactionet (IRLB, Halko) narrow the row/col
/// dimensions to `int` for the CBLAS calls on their sketch buffers. Sparse
/// `nnz > INT_MAX` is supported (arma is 64-bit clean under
/// `ARMA_64BIT_WORD`), but per-axis dimensions above `INT_MAX` (~2.1B)
/// would silently overflow the 32-bit BLAS ldm/ldn arguments.
///
/// Throws `std::overflow_error` with a unified message shape:
///   "<label>: matrix dimension exceeds INT_MAX (rows=..., cols=..., INT_MAX=...).
///    Per-axis dimensions above INT_MAX (~2.1B) are not yet supported by any SVD algorithm."
///
/// @param rows  Number of rows.
/// @param cols  Number of columns.
/// @param label Caller identifier (e.g. "svdIRLB (sparse)", "Halko operator").
void check_svd_axis_dimensions(arma::uword rows, arma::uword cols, const char* label);

/// @brief Clamp Halko's target rank `dim` to a legal value given axis dimensions.
///
/// Halko forms a sketch of width `dim + 2` and later trims the trailing two
/// columns, so `dim + 2 <= min(rows, cols)` is required. This helper also
/// enforces `dim >= 1`. Callers must have already invoked
/// `check_svd_axis_dimensions` so that `rows`/`cols` fit in `int`.
///
/// @param rows Number of rows in the input.
/// @param cols Number of columns in the input.
/// @param dim  Requested rank (mutated in place).
void clamp_halko_dim(arma::uword rows, arma::uword cols, int& dim);

} // namespace actionet

#endif //ACTIONET_UTILS_DECOMP_HPP
