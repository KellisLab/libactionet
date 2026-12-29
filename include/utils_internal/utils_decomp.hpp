#ifndef ACTIONET_UTILS_DECOMP_HPP
#define ACTIONET_UTILS_DECOMP_HPP

#include "libactionet_config.hpp"
#include "core/execution_policy.hpp"
#include "kernels/dense_kernels.hpp"

#include <cstdint>
#include <random>

namespace actionet {

/// @brief Orthonormalize the columns of @p Y in place: `Y <- Q` with `Y = Q R`, `diag(R) >= 0`.
///
/// CholeskyQR2: two passes of `R = chol(Y' Y)`, `Y = Y R^-1`. Falls back when the Cholesky
/// factorization fails or the first factor's reciprocal condition number is below `1e-7`.
/// Rank-deficient input then still gives an orthonormal Q, completed with deterministic
/// orthogonal directions. There is no absolute threshold, so the result does not depend on
/// the scale of @p Y.
///
/// On `kernels::Engine::Blas` the fallback is sign-fixed Householder `qr_econ`.
/// On `kernels::Engine::Team` every operation runs on the OpenMP team with zero BLAS/LAPACK
/// calls, falling back to reorthogonalized `gram_schmidt` plus orthogonal basis completion,
/// so results are bitwise identical across thread counts.
///
/// @param Y      Matrix with at least as many rows as columns.
/// @param engine Execution engine (`Team` or `Blas`).
/// @param pol    Execution policy used on `Engine::Team`.
/// @param R_out  Optional output pointer populated with upper-triangular `R` (`diag(R) >= 0`)
///               such that `Y_in = Q * R`.
/// @return True when the fallback was used.
bool orthonormalize(arma::mat& Y, kernels::Engine engine, const ExecutionPolicy& pol = {},
                    arma::mat* R_out = nullptr);

/// @brief Convenience overload forwarding to `orthonormalize(Y, kernels::Engine::Blas, {}, nullptr)`.
bool orthonormalize(arma::mat& Y);

/// @brief `Z <- Z R^-1` in place for an upper triangular @p R.
///
/// On `kernels::Engine::Team` runs in pure C++ row tiles on the OpenMP team without BLAS/LAPACK.
///
/// @return False, with @p Z untouched, when the reciprocal condition number of @p R is below
///         `1e-7` (or not finite).
bool right_solve_triangular(arma::mat& Z, const arma::mat& R,
                            kernels::Engine engine, const ExecutionPolicy& pol = {});

/// @brief Convenience overload forwarding to `right_solve_triangular(Z, R, kernels::Engine::Blas, {})`.
bool right_solve_triangular(arma::mat& Z, const arma::mat& R);

/// Default relative tolerance below which a direction is treated as numerically dependent.
constexpr double kRankRelTol = 1e-10;

/// @brief SVD of a small square matrix: `A = U diag(s) V'`, `s` decreasing, U and V orthogonal.
///
/// Householder bidiagonalization and implicit QR diagonalization, with rotations applied by rows
/// on the OpenMP team (kernels/dense_kernels.hpp) so LAPACK's BLAS thread pool is never woken
/// and results do not depend on the thread count.
///
/// @return False if @p A has a NaN or infinite entry, or if the QR iteration does not converge.
bool svd_small(const arma::mat& A, arma::mat& U, arma::vec& s, arma::mat& V,
               const ExecutionPolicy& pol = {});

/// @brief Replace the columns of @p Y by an orthonormal basis: `Y <- Q` with `Y = Q R` and
/// `diag(R) >= 0`, by repeated Gram-Schmidt on the kernels of kernels/dense_kernels.hpp.
///
/// The basis stays next to a @p Y that is almost orthonormal. A column that depends on the ones
/// before it (relative residual at most 1e-14) becomes zero.
///
/// @return R (upper triangular).
arma::mat gram_schmidt(arma::mat& Y, const ExecutionPolicy& pol = {});

/// @brief Orthonormal basis for the column space of @p X, dropping dependent directions.
///
/// The columns are the left singular vectors of @p X, in decreasing order of the singular values.
///
/// Directions whose singular value is at most `rel_tol * max(ref_norm, sigma_max(X))`
/// are discarded. Pass the norm of the matrix @p X was derived from as @p ref_norm when
/// @p X is a residual, so roundoff left after a projection is not mistaken for signal.
///
/// @return Matrix with `X.n_rows` rows and one column per retained direction.
arma::mat orthonormal_basis(const arma::mat& X, double ref_norm = 0.0, double rel_tol = kRankRelTol,
                            const ExecutionPolicy& pol = {});

/// @brief Rank-revealing thin factorization `X ≈ Q * R` with `Q` orthonormal or zero by column.
///
/// Well-conditioned inputs reproduce the existing kernels bit for bit: classical
/// Gram-Schmidt with `R = Q' * X` when @p prefer_gram_schmidt is true, Householder
/// `qr_econ` otherwise. If a column's residual falls below `rel_tol * ref_norm` (or below
/// the absolute threshold 1e-4 on the Gram-Schmidt path), the factorization falls back to an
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
double max_column_norm(const arma::mat& X, const ExecutionPolicy& pol = {});

/// @brief Fill `v[0, n)` with standard normal draws: aarand Box-Muller pairs from @p engine.
///
/// For even @p n the loop fills every slot and one more pair then replaces `v[n - 1]`.
/// Lanczos's outputs depend on this exact stream, so it must not change.
void fill_standard_normal(double* v, arma::uword n, std::mt19937_64& engine);

/// @brief @p l x @p m matrix of standard normal draws, filled in column-major order.
///
/// `std::mt19937_64(seed)` with `fill_standard_normal`, the generator Lanczos uses. Neither
/// depends on the C++ standard library implementation, so the matrix is the same on every
/// platform up to libm rounding in Box-Muller. Accelerator backends upload this host
/// matrix rather than generating their own, so that their sketches match the CPU's.
arma::mat randNorm(arma::uword l, arma::uword m, std::uint64_t seed);

/// @brief Flip column pairs of @p U and @p V so that each pair's positive mass is the larger part.
///
/// Column i is negated in both when `||U_i^+|| ||V_i^+|| < ||U_i^-|| ||V_i^-||`, where
/// `X^+` / `X^-` are the positive / negative entries. `U diag(s) V'` is unchanged.
void orient_svd(arma::mat& U, arma::mat& V);

/// @brief Guard that both per-axis dimensions fit in `INT_MAX`.
///
/// All SVD algorithms in libactionet (Lanczos, Halko) narrow the row/col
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
/// @param label Caller identifier (e.g. "svdLanczos").
void check_svd_axis_dimensions(arma::uword rows, arma::uword cols, const char* label);

} // namespace actionet

#endif //ACTIONET_UTILS_DECOMP_HPP
