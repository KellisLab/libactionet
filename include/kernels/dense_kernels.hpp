#ifndef ACTIONET_KERNELS_DENSE_KERNELS_HPP
#define ACTIONET_KERNELS_DENSE_KERNELS_HPP

// Operations on tall, narrow matrices and long vectors for the iterative solvers.
//
// A solver alternates these with products of its matrix.  On the CPU backend, sparse products run
// on the OpenMP team (sparse_kernels.hpp).  If the operations in between go to a BLAS with its own
// thread pool (OpenBLAS with pthreads), both pools wait actively on the same cores, and OpenBLAS's
// threads keep polling for about 0.2 s after any threaded call.  On 48 hardware threads a small
// solve then takes 100 times longer.  So everything between two products runs in one place:
//   - Engine::Team (default): here, on the calling thread or on the OpenMP team, with pure C++
//     SIMD loops (no BLAS calls);
//   - Engine::Blas: in BLAS, for matrices whose products run there (dense ones).
//
// Engine::Team splits rows into fixed blocks and adds sums over rows in block order, so its results
// do not depend on the thread count.  They differ from BLAS in the last digits.  Operations below
// ExecutionPolicy::min_parallel_work multiply-adds (default 131072) stay on the calling thread.
//
// Matrices are column-major.  Outputs must not overlap inputs, except where noted.

#include "libactionet_config.hpp"
#include "core/execution_policy.hpp"

#include <cstdint>
#include <vector>

namespace actionet::kernels {

enum class Engine : std::uint8_t { Team, Blas };

// A read-only column-major matrix with contiguous columns.
struct ColumnMajor {
    const double* data;
    std::int64_t rows;
    std::int64_t cols;

    ColumnMajor(const double* values, std::int64_t n_rows, std::int64_t n_cols)
        : data(values), rows(n_rows), cols(n_cols) {}
    ColumnMajor(const arma::mat& M)  // NOLINT(google-explicit-constructor)
        : ColumnMajor(M.memptr(), static_cast<std::int64_t>(M.n_rows), static_cast<std::int64_t>(M.n_cols)) {}
};

// y += A x
void gemv_add(const ColumnMajor& A, const double* x, double* y, const ExecutionPolicy& pol = {});

// G = X' * Y (X.cols x Y.cols, column-major with leading dimension X.cols). Requires X.rows == Y.rows.
void gram_cross(const ColumnMajor& X, const ColumnMajor& Y, double* G, Engine engine = Engine::Team,
                const ExecutionPolicy& pol = {});

// Y = beta * Y + alpha * A * W for a small A.cols x W.cols matrix W.  Y is A.rows x W.cols.
// When beta == 0.0, Y is overwritten without reading its prior values (NaN-safe).
void gemm_small(const ColumnMajor& A, const ColumnMajor& W, double* Y, double alpha, double beta,
                Engine engine = Engine::Team, const ExecutionPolicy& pol = {});

// Y = A * W for a small A.cols x W.cols matrix W.  Y is A.rows x W.cols.
void gemm_small(const ColumnMajor& A, const ColumnMajor& W, double* Y, Engine engine = Engine::Team,
                const ExecutionPolicy& pol = {});

// Overwrite Q(:, 0 : transform.n_cols - 1) in place with Q(:, 0 : active_cols - 1) * transform
// without allocating a full Q.n_rows x transform.n_cols copy.
// Requires transform.n_rows == active_cols and transform.n_cols <= active_cols <= Q.n_cols.
void compact_columns(arma::mat& Q, arma::uword active_cols, const arma::mat& transform,
                     Engine engine = Engine::Team, const ExecutionPolicy& pol = {});

// Euclidean norm of the n values of x.
double norm2(const double* x, std::int64_t n, Engine engine = Engine::Team, const ExecutionPolicy& pol = {});

// y = a x.  y may be x.
void scaled_copy(const double* x, std::int64_t n, double a, double* y, Engine engine = Engine::Team,
                 const ExecutionPolicy& pol = {});

// y = x / s, also where 1 / s overflows (s subnormal).  y may be x.
void divided_copy(const double* x, std::int64_t n, double s, double* y, Engine engine = Engine::Team,
                  const ExecutionPolicy& pol = {});

// Y = Y R^-1 in place, for an upper triangular R with a nonzero diagonal (its lower part is not read).
void right_solve_upper(arma::mat& Y, const arma::mat& R, Engine engine = Engine::Team,
                       const ExecutionPolicy& pol = {});

// One step of Gram-Schmidt: t = X' y and y -= X t.  Returns the norm of the new y.  t needs X.cols
// entries.
double project_out(const ColumnMajor& X, double* y, double* t, Engine engine = Engine::Team,
                   const ExecutionPolicy& pol = {});

// A plane rotation of columns p = col and q = col + 1: (p, q) <- (c p + s q, c q - s p).
struct Rotation {
    std::int64_t col;
    double c;
    double s;
};

// Apply the rotations, in order, to the columns of M.
void rotate_columns(const std::vector<Rotation>& rotations, arma::mat& M, const ExecutionPolicy& pol = {});

} // namespace actionet::kernels

#endif // ACTIONET_KERNELS_DENSE_KERNELS_HPP
