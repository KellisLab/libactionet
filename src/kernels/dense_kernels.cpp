#include "kernels/dense_kernels.hpp"

#include "core/checks.hpp"
#include "blas_deps.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <omp.h>

namespace actionet::kernels {

namespace {

// Rows per block: four columns of a block fit in the L1 cache, and a few thousand rows give enough
// blocks for a team.  Changing it changes the last digits of every result.
constexpr std::int64_t kBlockRows = 1024;

// Multiply-adds below which waking the team costs more than it saves.
constexpr std::int64_t kMinParallelWork = 131072;

// Rows per SIMD register-blocked tile in gemm_small (4 x 64 doubles = 2 KiB, fits in L1d).
constexpr std::int64_t kTileRows = 64;

// Rows per block of rotate_columns, whose matrices have one row per Lanczos vector.
constexpr std::int64_t kRotationRows = 16;

struct Blocks {
    std::int64_t rows;
    std::int64_t size = kBlockRows;

    std::int64_t count() const { return (rows + size - 1) / size; }
    std::int64_t begin(std::int64_t b) const { return b * size; }
    std::int64_t length(std::int64_t b) const { return std::min(size, rows - b * size); }
};

std::int64_t work_product(std::int64_t a, std::int64_t b) {
    if (a <= 0 || b <= 0) return 0;
    constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
    return a > kMax / b ? kMax : a * b;
}

std::int64_t work_product(std::int64_t a, std::int64_t b, std::int64_t c) {
    return work_product(work_product(a, b), c);
}

int resolve_team(std::int64_t n_blocks, std::int64_t work, const ExecutionPolicy& pol) {
    const std::int64_t min_work = pol.min_parallel_work > 0 ? pol.min_parallel_work : kMinParallelWork;
    if (work < min_work || n_blocks < 2) return 1;
    const int resolved = pol.resolved_threads();
    if (resolved <= 1) return 1;
#if defined(ACTIONET_OPENMP_RUNTIME_LLVM) || defined(ACTIONET_OPENMP_RUNTIME_INTEL)
    return static_cast<int>(std::min<std::int64_t>(resolved, n_blocks));
#else
    return resolved;
#endif
}

// body(first row, rows, block) for each block, on this thread or on the team.  body must not throw.
template <class Body>
void for_blocks(const Blocks& blocks, std::int64_t work, const ExecutionPolicy& pol, Body&& body) {
    const std::int64_t n = blocks.count();
    const int team = resolve_team(n, work, pol);
    if (team == 1) {
        for (std::int64_t b = 0; b < n; ++b) body(blocks.begin(b), blocks.length(b), b);
        return;
    }
    #pragma omp parallel for schedule(static) num_threads(team)
    for (std::int64_t b = 0; b < n; ++b) body(blocks.begin(b), blocks.length(b), b);
}

// body(first row, rows, tile) for each block, with a scratch tile of tile_size doubles per thread.
// body must not throw.
template <class Body>
void for_tiles(const Blocks& blocks, std::int64_t tile_size, std::int64_t work, const ExecutionPolicy& pol, Body&& body) {
    const std::int64_t n = blocks.count();
    const int team = resolve_team(n, work, pol);
    std::vector<double> tiles(static_cast<std::size_t>(team * tile_size));
    if (team == 1) {
        for (std::int64_t b = 0; b < n; ++b) body(blocks.begin(b), blocks.length(b), tiles.data());
        return;
    }
    #pragma omp parallel num_threads(team)
    {
        double* tile = tiles.data() + omp_get_thread_num() * tile_size;
        #pragma omp for schedule(static)
        for (std::int64_t b = 0; b < n; ++b) body(blocks.begin(b), blocks.length(b), tile);
    }
}

// out[c] = sum over n rows of A(i, c) x[i]
void dot_columns(const double* A, std::int64_t ld, std::int64_t cols, const double* x, std::int64_t n, double* out) {
    std::int64_t c = 0;
    for (; c + 4 <= cols; c += 4) {
        const double* a0 = A + c * ld;
        const double* a1 = a0 + ld;
        const double* a2 = a1 + ld;
        const double* a3 = a2 + ld;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        #pragma omp simd reduction(+ : s0, s1, s2, s3)
        for (std::int64_t i = 0; i < n; ++i) {
            s0 += a0[i] * x[i];
            s1 += a1[i] * x[i];
            s2 += a2[i] * x[i];
            s3 += a3[i] * x[i];
        }
        out[c] = s0;
        out[c + 1] = s1;
        out[c + 2] = s2;
        out[c + 3] = s3;
    }
    for (; c < cols; ++c) {
        const double* a = A + c * ld;
        double s = 0.0;
        #pragma omp simd reduction(+ : s)
        for (std::int64_t i = 0; i < n; ++i) s += a[i] * x[i];
        out[c] = s;
    }
}

// y[i] += sign * sum over columns of A(i, c) x[c], for n rows
void add_columns(const double* A, std::int64_t ld, std::int64_t cols, const double* x, double sign, std::int64_t n,
                 double* y) {
    std::int64_t c = 0;
    for (; c + 4 <= cols; c += 4) {
        const double* a0 = A + c * ld;
        const double* a1 = a0 + ld;
        const double* a2 = a1 + ld;
        const double* a3 = a2 + ld;
        const double x0 = sign * x[c], x1 = sign * x[c + 1], x2 = sign * x[c + 2], x3 = sign * x[c + 3];
        #pragma omp simd
        for (std::int64_t i = 0; i < n; ++i) y[i] += a0[i] * x0 + a1[i] * x1 + a2[i] * x2 + a3[i] * x3;
    }
    for (; c < cols; ++c) {
        const double* a = A + c * ld;
        const double xc = sign * x[c];
        #pragma omp simd
        for (std::int64_t i = 0; i < n; ++i) y[i] += a[i] * xc;
    }
}

// G_blk(0..p-1, 0..q-1) = X_blk' * Y_blk for m rows, column-major with leading dimension p.
// When symmetric is true (X.data == Y.data && p == q), computes only the upper triangle (i <= j).
void gram_cross_block(const double* X, std::int64_t ldx, std::int64_t p,
                      const double* Y, std::int64_t ldy, std::int64_t q,
                      std::int64_t m, double* out, bool symmetric) {
    std::int64_t j = 0;
    for (; j + 2 <= q; j += 2) {
        const double* y0 = Y + j * ldy;
        const double* y1 = y0 + ldy;
        double* g0 = out + j * p;
        double* g1 = g0 + p;
        const std::int64_t i_limit = symmetric ? std::min(p, j + 2) : p;
        std::int64_t i = 0;
        for (; i + 4 <= i_limit; i += 4) {
            const double* x0 = X + i * ldx;
            const double* x1 = x0 + ldx;
            const double* x2 = x1 + ldx;
            const double* x3 = x2 + ldx;
            double s00 = 0.0, s10 = 0.0, s20 = 0.0, s30 = 0.0;
            double s01 = 0.0, s11 = 0.0, s21 = 0.0, s31 = 0.0;
            #pragma omp simd reduction(+ : s00, s10, s20, s30, s01, s11, s21, s31)
            for (std::int64_t t = 0; t < m; ++t) {
                const double yt0 = y0[t];
                const double yt1 = y1[t];
                const double xt0 = x0[t], xt1 = x1[t], xt2 = x2[t], xt3 = x3[t];
                s00 += xt0 * yt0;
                s10 += xt1 * yt0;
                s20 += xt2 * yt0;
                s30 += xt3 * yt0;
                s01 += xt0 * yt1;
                s11 += xt1 * yt1;
                s21 += xt2 * yt1;
                s31 += xt3 * yt1;
            }
            g0[i] = s00;
            g0[i + 1] = s10;
            g0[i + 2] = s20;
            g0[i + 3] = s30;
            g1[i] = s01;
            g1[i + 1] = s11;
            g1[i + 2] = s21;
            g1[i + 3] = s31;
        }
        for (; i < i_limit; ++i) {
            const double* xi = X + i * ldx;
            double s0 = 0.0, s1 = 0.0;
            #pragma omp simd reduction(+ : s0, s1)
            for (std::int64_t t = 0; t < m; ++t) {
                const double xit = xi[t];
                s0 += xit * y0[t];
                s1 += xit * y1[t];
            }
            g0[i] = s0;
            g1[i] = s1;
        }
    }
    if (j < q) {
        const std::int64_t i_limit = symmetric ? std::min(p, j + 1) : p;
        dot_columns(X, ldx, i_limit, Y + j * ldy, m, out + j * p);
    }
}

inline void store_tile_col(double* dst, const double* acc, std::int64_t m, double alpha, double beta) {
    if (beta == 0.0) {
        if (alpha == 1.0) {
            std::copy_n(acc, m, dst);
        } else {
            #pragma omp simd
            for (std::int64_t i = 0; i < m; ++i) dst[i] = alpha * acc[i];
        }
    } else if (beta == 1.0) {
        if (alpha == 1.0) {
            #pragma omp simd
            for (std::int64_t i = 0; i < m; ++i) dst[i] += acc[i];
        } else if (alpha == -1.0) {
            #pragma omp simd
            for (std::int64_t i = 0; i < m; ++i) dst[i] -= acc[i];
        } else {
            #pragma omp simd
            for (std::int64_t i = 0; i < m; ++i) dst[i] += alpha * acc[i];
        }
    } else {
        #pragma omp simd
        for (std::int64_t i = 0; i < m; ++i) dst[i] = beta * dst[i] + alpha * acc[i];
    }
}

// Register-blocked SIMD microkernels for Y(0..m-1, 0..Cols-1) = beta * Y + alpha * A * W.
void gemm_tile_4(const double* A, std::int64_t lda, std::int64_t m, std::int64_t k,
                 const double* W, std::int64_t ldw, double* Y, std::int64_t ldy,
                 double alpha, double beta) {
    alignas(64) double y0[static_cast<std::size_t>(kTileRows)] = {};
    alignas(64) double y1[static_cast<std::size_t>(kTileRows)] = {};
    alignas(64) double y2[static_cast<std::size_t>(kTileRows)] = {};
    alignas(64) double y3[static_cast<std::size_t>(kTileRows)] = {};
    const double* w0 = W;
    const double* w1 = w0 + ldw;
    const double* w2 = w1 + ldw;
    const double* w3 = w2 + ldw;
    for (std::int64_t c = 0; c < k; ++c) {
        const double* a = A + c * lda;
        const double v0 = w0[c], v1 = w1[c], v2 = w2[c], v3 = w3[c];
        #pragma omp simd
        for (std::int64_t i = 0; i < m; ++i) {
            const double ai = a[i];
            y0[i] += ai * v0;
            y1[i] += ai * v1;
            y2[i] += ai * v2;
            y3[i] += ai * v3;
        }
    }
    store_tile_col(Y, y0, m, alpha, beta);
    store_tile_col(Y + ldy, y1, m, alpha, beta);
    store_tile_col(Y + 2 * ldy, y2, m, alpha, beta);
    store_tile_col(Y + 3 * ldy, y3, m, alpha, beta);
}

void gemm_tile_2(const double* A, std::int64_t lda, std::int64_t m, std::int64_t k,
                 const double* W, std::int64_t ldw, double* Y, std::int64_t ldy,
                 double alpha, double beta) {
    alignas(64) double y0[static_cast<std::size_t>(kTileRows)] = {};
    alignas(64) double y1[static_cast<std::size_t>(kTileRows)] = {};
    const double* w0 = W;
    const double* w1 = w0 + ldw;
    for (std::int64_t c = 0; c < k; ++c) {
        const double* a = A + c * lda;
        const double v0 = w0[c], v1 = w1[c];
        #pragma omp simd
        for (std::int64_t i = 0; i < m; ++i) {
            const double ai = a[i];
            y0[i] += ai * v0;
            y1[i] += ai * v1;
        }
    }
    store_tile_col(Y, y0, m, alpha, beta);
    store_tile_col(Y + ldy, y1, m, alpha, beta);
}

void gemm_tile_1(const double* A, std::int64_t lda, std::int64_t m, std::int64_t k,
                 const double* W, double* Y, double alpha, double beta) {
    alignas(64) double y0[static_cast<std::size_t>(kTileRows)] = {};
    for (std::int64_t c = 0; c < k; ++c) {
        const double* a = A + c * lda;
        const double v0 = W[c];
        #pragma omp simd
        for (std::int64_t i = 0; i < m; ++i) {
            y0[i] += a[i] * v0;
        }
    }
    store_tile_col(Y, y0, m, alpha, beta);
}

double sum_squares(const double* x, std::int64_t n) {
    double s = 0.0;
    #pragma omp simd reduction(+ : s)
    for (std::int64_t i = 0; i < n; ++i) s += x[i] * x[i];
    return s;
}

// out[c] = sum over the blocks of partial[b * cols + c], in block order
void sum_blocks(const std::vector<double>& partial, std::int64_t cols, double* out) {
    if (cols <= 0) return;
    std::fill_n(out, cols, 0.0);
    for (std::size_t p = 0; p < partial.size(); p += static_cast<std::size_t>(cols)) {
        for (std::int64_t c = 0; c < cols; ++c) out[c] += partial[p + static_cast<std::size_t>(c)];
    }
}

// The norm from the sums of squares of the blocks, or a scaled one where squares over- or underflow.
double norm_from_squares(const std::vector<double>& squares, const double* x, std::int64_t n) {
    double total = 0.0;
    for (const double s : squares) total += s;
    if (total > 1e-280 && total < 1e280) return std::sqrt(total);

    double largest = 0.0;
    bool has_inf = false;
    for (std::int64_t i = 0; i < n; ++i) {
        const double xi = x[i];
        if (std::isnan(xi)) return std::numeric_limits<double>::quiet_NaN();
        if (std::isinf(xi)) {
            has_inf = true;
            continue;
        }
        largest = std::max(largest, std::abs(xi));
    }
    if (has_inf) return std::numeric_limits<double>::infinity();
    if (largest == 0.0) return 0.0;
    double scaled = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        const double ratio = x[i] / largest;
        scaled += ratio * ratio;
    }
    return largest * std::sqrt(scaled);
}

int blas_int(std::int64_t n) {
    throw_if(n < 0 || n > std::numeric_limits<int>::max(),
             "dense kernels: dimension ", n, " does not fit a non-negative BLAS index");
    return static_cast<int>(n);
}

} // namespace

void gemv_add(const ColumnMajor& A, const double* x, double* y, const ExecutionPolicy& pol) {
    throw_if(A.rows < 0 || A.cols < 0, "dense kernels: negative matrix dimensions");
    if (A.rows == 0 || A.cols == 0) return;
    for_blocks({A.rows}, work_product(A.rows, A.cols), pol, [&](std::int64_t r, std::int64_t m, std::int64_t) {
        add_columns(A.data + r, A.rows, A.cols, x, 1.0, m, y + r);
    });
}

void gram_cross(const ColumnMajor& X, const ColumnMajor& Y, double* G, Engine engine, const ExecutionPolicy& pol) {
    throw_if(X.rows < 0 || X.cols < 0 || Y.rows < 0 || Y.cols < 0,
             "dense kernels: negative matrix dimensions");
    throw_if(X.rows != Y.rows, "dense kernels: gram_cross row mismatch (",
             X.rows, " vs ", Y.rows, ")");
    const std::int64_t p = X.cols;
    const std::int64_t q = Y.cols;
    if (p == 0 || q == 0) return;
    if (X.rows == 0) {
        std::fill_n(G, p * q, 0.0);
        return;
    }
    if (engine == Engine::Blas) {
        const int mb = blas_int(p);
        const int nb = blas_int(q);
        const int kb = blas_int(X.rows);
        cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, mb, nb, kb, 1.0,
                    X.data, kb, Y.data, kb, 0.0, G, mb);
        return;
    }
    const bool symmetric = (X.data == Y.data && p == q);
    const Blocks blocks{X.rows};
    const std::int64_t n_blocks = blocks.count();
    const std::int64_t block_elems = p * q;
    const std::int64_t work = symmetric ? work_product(X.rows, p, (q + 1) / 2) : work_product(X.rows, p, q);

    if (n_blocks == 1) {
        gram_cross_block(X.data, X.rows, p, Y.data, Y.rows, q, X.rows, G, symmetric);
    } else {
        std::vector<double> partial(static_cast<std::size_t>(n_blocks) * static_cast<std::size_t>(block_elems), 0.0);
        for_blocks(blocks, work, pol, [&](std::int64_t r, std::int64_t m, std::int64_t b) {
            gram_cross_block(X.data + r, X.rows, p, Y.data + r, Y.rows, q, m,
                             partial.data() + b * block_elems, symmetric);
        });
        if (symmetric) {
            for (std::int64_t j = 0; j < q; ++j) {
                for (std::int64_t i = 0; i <= j; ++i) {
                    const std::int64_t idx = j * p + i;
                    double acc = 0.0;
                    for (std::int64_t b = 0; b < n_blocks; ++b) {
                        acc += partial[static_cast<std::size_t>(b * block_elems + idx)];
                    }
                    G[idx] = acc;
                }
            }
        } else {
            sum_blocks(partial, block_elems, G);
        }
    }
    if (symmetric) {
        for (std::int64_t j = 0; j < p; ++j) {
            for (std::int64_t i = 0; i < j; ++i) {
                G[i * p + j] = G[j * p + i];
            }
        }
    }
}

void gemm_small(const ColumnMajor& A, const ColumnMajor& W, double* Y, double alpha, double beta,
                Engine engine, const ExecutionPolicy& pol) {
    throw_if(A.rows < 0 || A.cols < 0 || W.rows < 0 || W.cols < 0,
             "dense kernels: negative matrix dimensions");
    throw_if(W.rows != A.cols, "dense kernels: gemm_small inner dimension mismatch (",
             A.cols, " vs ", W.rows, ")");
    const std::int64_t n = W.cols;
    if (A.rows == 0 || n == 0) return;
    if (A.cols == 0 || alpha == 0.0) {
        if (beta == 0.0) {
            std::fill_n(Y, A.rows * n, 0.0);
        } else if (beta != 1.0) {
            for (std::int64_t j = 0; j < n; ++j) {
                scaled_copy(Y + j * A.rows, A.rows, beta, Y + j * A.rows, engine, pol);
            }
        }
        return;
    }
    if (engine == Engine::Blas) {
        const int m = blas_int(A.rows);
        const int nb = blas_int(n);
        const int k = blas_int(A.cols);
        const int ldw = blas_int(W.rows);
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, nb, k, alpha,
                    A.data, m, W.data, ldw, beta, Y, m);
        return;
    }
    const std::int64_t k = A.cols;
    for_blocks({A.rows, kTileRows}, work_product(A.rows, k, n), pol,
               [&](std::int64_t r, std::int64_t m, std::int64_t) {
                   std::int64_t j = 0;
                   for (; j + 4 <= n; j += 4) {
                       gemm_tile_4(A.data + r, A.rows, m, k, W.data + j * W.rows, W.rows,
                                   Y + r + j * A.rows, A.rows, alpha, beta);
                   }
                   for (; j + 2 <= n; j += 2) {
                       gemm_tile_2(A.data + r, A.rows, m, k, W.data + j * W.rows, W.rows,
                                   Y + r + j * A.rows, A.rows, alpha, beta);
                   }
                   if (j < n) {
                       gemm_tile_1(A.data + r, A.rows, m, k, W.data + j * W.rows,
                                   Y + r + j * A.rows, alpha, beta);
                   }
               });
}

void gemm_small(const ColumnMajor& A, const ColumnMajor& W, double* Y, Engine engine, const ExecutionPolicy& pol) {
    gemm_small(A, W, Y, 1.0, 0.0, engine, pol);
}

void compact_columns(arma::mat& Q, arma::uword active_cols, const arma::mat& transform,
                     Engine engine, const ExecutionPolicy& pol) {
    throw_if(active_cols > Q.n_cols,
             "dense kernels: compact_columns active_cols (", active_cols,
             ") exceeds Q.n_cols (", Q.n_cols, ")");
    throw_if(transform.n_rows != active_cols,
             "dense kernels: compact_columns transform rows (", transform.n_rows,
             ") != active_cols (", active_cols, ")");
    throw_if(transform.n_cols > active_cols,
             "dense kernels: compact_columns transform cols (", transform.n_cols,
             ") exceeds active_cols (", active_cols, ")");

    const auto rows = static_cast<std::int64_t>(Q.n_rows);
    const auto k = static_cast<std::int64_t>(active_cols);
    const auto r = static_cast<std::int64_t>(transform.n_cols);
    if (rows == 0 || r == 0) return;

    double* q_data = Q.memptr();
    const double* w_data = transform.memptr();

    if (engine == Engine::Blas) {
        constexpr std::int64_t kBlasTileRows = 256;
        std::vector<double> buf(static_cast<std::size_t>(std::min(rows, kBlasTileRows) * r));
        const int ldq = blas_int(rows);
        const int kb = blas_int(k);
        const int rb = blas_int(r);
        for (std::int64_t row0 = 0; row0 < rows; row0 += kBlasTileRows) {
            const std::int64_t m = std::min(kBlasTileRows, rows - row0);
            const int mb = blas_int(m);
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, mb, rb, kb, 1.0,
                        q_data + row0, ldq, w_data, kb, 0.0, buf.data(), mb);
            for (std::int64_t j = 0; j < r; ++j) {
                std::copy_n(buf.data() + j * m, m, q_data + row0 + j * rows);
            }
        }
        return;
    }

    for_tiles({rows, kTileRows}, kTileRows * r, work_product(rows, k, r), pol,
              [&](std::int64_t row0, std::int64_t m, double* tile) {
                  std::int64_t j = 0;
                  for (; j + 4 <= r; j += 4) {
                      gemm_tile_4(q_data + row0, rows, m, k, w_data + j * k, k, tile + j * m, m, 1.0, 0.0);
                  }
                  for (; j + 2 <= r; j += 2) {
                      gemm_tile_2(q_data + row0, rows, m, k, w_data + j * k, k, tile + j * m, m, 1.0, 0.0);
                  }
                  if (j < r) gemm_tile_1(q_data + row0, rows, m, k, w_data + j * k, tile + j * m, 1.0, 0.0);
                  for (std::int64_t col = 0; col < r; ++col) {
                      std::copy_n(tile + col * m, m, q_data + row0 + col * rows);
                  }
              });
}

double norm2(const double* x, std::int64_t n, Engine engine, const ExecutionPolicy& pol) {
    if (n <= 0) return 0.0;
    if (engine == Engine::Blas) return cblas_dnrm2(blas_int(n), x, 1);
    const Blocks blocks{n};
    std::vector<double> squares(static_cast<std::size_t>(blocks.count()));
    for_blocks(blocks, n, pol, [&](std::int64_t r, std::int64_t m, std::int64_t b) {
        squares[static_cast<std::size_t>(b)] = sum_squares(x + r, m);
    });
    return norm_from_squares(squares, x, n);
}

void scaled_copy(const double* x, std::int64_t n, double a, double* y, Engine engine, const ExecutionPolicy& pol) {
    if (n <= 0) return;
    if (engine == Engine::Blas) {
        const int len = blas_int(n);
        if (y != x) std::copy_n(x, n, y);
        cblas_dscal(len, a, y, 1);
        return;
    }
    for_blocks({n}, n, pol, [&](std::int64_t r, std::int64_t m, std::int64_t) {
        const double* from = x + r;
        double* to = y + r;
        #pragma omp simd
        for (std::int64_t i = 0; i < m; ++i) to[i] = a * from[i];
    });
}

void divided_copy(const double* x, std::int64_t n, double s, double* y, Engine engine, const ExecutionPolicy& pol) {
    const double inverse = 1.0 / s;
    if (std::isfinite(inverse)) {
        scaled_copy(x, n, inverse, y, engine, pol);
    } else {
        for (std::int64_t i = 0; i < n; ++i) y[i] = x[i] / s;
    }
}

void right_solve_upper(arma::mat& Y, const arma::mat& R, Engine engine, const ExecutionPolicy& pol) {
    throw_if(R.n_rows != R.n_cols || Y.n_cols != R.n_rows, "dense kernels: right_solve_upper needs a square R with one row "
             "per column of Y (", R.n_rows, " x ", R.n_cols, " for ", Y.n_cols, " columns)");
    const auto rows = static_cast<std::int64_t>(Y.n_rows);
    const auto l = static_cast<std::int64_t>(Y.n_cols);
    if (rows == 0 || l == 0) return;
    double* y_data = Y.memptr();
    if (engine == Engine::Blas) {
        const int m = blas_int(rows), n = blas_int(l);
        cblas_dtrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, m, n, 1.0, R.memptr(), n, y_data, m);
        return;
    }
    const auto r = [&](std::int64_t i, std::int64_t j) { return R(static_cast<arma::uword>(i), static_cast<arma::uword>(j)); };
    const std::int64_t entries = (l % 2 == 0) ? work_product(l / 2, l + 1) : work_product(l, (l / 2) + 1);
    for_tiles({rows, kTileRows}, kTileRows * l, work_product(rows, entries), pol,
              [&](std::int64_t row0, std::int64_t m, double* tile) {
        for (std::int64_t j = 0; j < l; ++j) std::copy_n(y_data + row0 + j * rows, m, tile + j * kTileRows);
        for (std::int64_t j = 0; j < l; ++j) {
            double* bj = tile + j * kTileRows;
            std::int64_t k = 0;
            for (; k + 4 <= j; k += 4) {
                const double* b0 = tile + k * kTileRows;
                const double* b1 = b0 + kTileRows;
                const double* b2 = b1 + kTileRows;
                const double* b3 = b2 + kTileRows;
                const double r0 = r(k, j), r1 = r(k + 1, j), r2 = r(k + 2, j), r3 = r(k + 3, j);
                #pragma omp simd
                for (std::int64_t i = 0; i < m; ++i) {
                    bj[i] -= b0[i] * r0 + b1[i] * r1 + b2[i] * r2 + b3[i] * r3;
                }
            }
            for (; k < j; ++k) {
                const double* bk = tile + k * kTileRows;
                const double rk = r(k, j);
                #pragma omp simd
                for (std::int64_t i = 0; i < m; ++i) bj[i] -= bk[i] * rk;
            }
            const double diag = r(j, j), inverse = 1.0 / diag;
            if (std::isfinite(inverse)) {
                #pragma omp simd
                for (std::int64_t i = 0; i < m; ++i) bj[i] *= inverse;
            } else {
                #pragma omp simd
                for (std::int64_t i = 0; i < m; ++i) bj[i] /= diag;
            }
        }
        for (std::int64_t j = 0; j < l; ++j) std::copy_n(tile + j * kTileRows, m, y_data + row0 + j * rows);
    });
}

double project_out(const ColumnMajor& X, double* y, double* t, Engine engine, const ExecutionPolicy& pol) {
    throw_if(X.rows < 0 || X.cols < 0, "dense kernels: negative matrix dimensions");
    if (X.rows == 0) {
        if (X.cols > 0) std::fill_n(t, X.cols, 0.0);
        return 0.0;
    }
    if (X.cols == 0) return norm2(y, X.rows, engine, pol);
    if (engine == Engine::Blas) {
        const int m = blas_int(X.rows);
        const int k = blas_int(X.cols);
        cblas_dgemv(CblasColMajor, CblasTrans, m, k, 1.0, X.data, m, y, 1, 0.0, t, 1);
        cblas_dgemv(CblasColMajor, CblasNoTrans, m, k, -1.0, X.data, m, t, 1, 1.0, y, 1);
        return cblas_dnrm2(m, y, 1);
    }
    const Blocks blocks{X.rows};
    const std::int64_t n_blocks = blocks.count();
    std::vector<double> squares(static_cast<std::size_t>(n_blocks));
    std::vector<double> partial(static_cast<std::size_t>(n_blocks * X.cols));
    const auto project = [&](std::int64_t b) {
        const std::int64_t r = blocks.begin(b);
        dot_columns(X.data + r, X.rows, X.cols, y + r, blocks.length(b), partial.data() + b * X.cols);
    };
    const auto subtract = [&](std::int64_t b) {
        const std::int64_t r = blocks.begin(b), m = blocks.length(b);
        add_columns(X.data + r, X.rows, X.cols, t, -1.0, m, y + r);
        squares[static_cast<std::size_t>(b)] = sum_squares(y + r, m);
    };
    const int team = resolve_team(n_blocks, work_product(X.rows, X.cols + 1), pol);
    if (team == 1) {
        for (std::int64_t b = 0; b < n_blocks; ++b) project(b);
        sum_blocks(partial, X.cols, t);
        for (std::int64_t b = 0; b < n_blocks; ++b) subtract(b);
        return norm_from_squares(squares, y, X.rows);
    }

    #pragma omp parallel num_threads(team)
    {
        #pragma omp for schedule(static)
        for (std::int64_t b = 0; b < n_blocks; ++b) project(b);
        #pragma omp single
        sum_blocks(partial, X.cols, t);
        #pragma omp for schedule(static)
        for (std::int64_t b = 0; b < n_blocks; ++b) subtract(b);
    }
    return norm_from_squares(squares, y, X.rows);
}

void rotate_columns(const std::vector<Rotation>& rotations, arma::mat& M, const ExecutionPolicy& pol) {
    const auto rows = static_cast<std::int64_t>(M.n_rows), cols = static_cast<std::int64_t>(M.n_cols);
    if (rotations.empty() || rows == 0 || cols == 0) return;
    for (const Rotation& rotation : rotations) {
        throw_if(rotation.col < 0 || rotation.col + 1 >= cols,
                 "dense kernels: rotation column ", rotation.col, " out of range for ", cols, " columns");
    }
    const Blocks blocks{rows, kRotationRows};
    const std::int64_t work = work_product(4, rows, static_cast<std::int64_t>(rotations.size()));
    // Each block is copied to its own memory: in M, the threads would share cache lines.
    std::vector<double> packed(static_cast<std::size_t>(blocks.count() * kRotationRows * cols));
    for_blocks(blocks, work, pol, [&](std::int64_t r, std::int64_t m, std::int64_t b) {
        double* block = packed.data() + b * kRotationRows * cols;
        for (std::int64_t j = 0; j < cols; ++j) std::copy_n(M.memptr() + r + j * rows, m, block + j * kRotationRows);
        for (const Rotation& rotation : rotations) {
            double* p = block + rotation.col * kRotationRows;
            double* q = p + kRotationRows;
            const double c = rotation.c, s = rotation.s;
            #pragma omp simd
            for (std::int64_t i = 0; i < kRotationRows; ++i) {
                const double t = p[i];
                p[i] = c * t + s * q[i];
                q[i] = c * q[i] - s * t;
            }
        }
    });
    for (std::int64_t b = 0; b < blocks.count(); ++b) {
        const double* block = packed.data() + b * kRotationRows * cols;
        for (std::int64_t j = 0; j < cols; ++j) {
            std::copy_n(block + j * kRotationRows, blocks.length(b), M.memptr() + blocks.begin(b) + j * rows);
        }
    }
}

} // namespace actionet::kernels
