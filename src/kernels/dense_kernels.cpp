#include "kernels/dense_kernels.hpp"

#include "core/checks.hpp"
#include "blas_deps.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace actionet::kernels {

namespace {

// Rows per block: four columns of a block fit in the L1 cache, and a few thousand rows give enough
// blocks for a team.  Changing it changes the last digits of every result.
constexpr std::int64_t kBlockRows = 1024;

// Multiply-adds below which waking the team costs more than it saves.
constexpr std::int64_t kMinParallelWork = 131072;

// gemm_small calls BLAS for products of kTileRows x kTileInner x kTileCols.  They are below
// 2^18 multiply-adds, up to which OpenBLAS stays on the calling thread.
constexpr std::int64_t kTileRows = 64;
constexpr std::int64_t kTileInner = 48;
constexpr std::int64_t kTileCols = 64;

// Rows per block of rotate_columns, whose matrices have one row per Lanczos vector.
constexpr std::int64_t kRotationRows = 16;

struct Blocks {
    std::int64_t rows;
    std::int64_t size = kBlockRows;

    std::int64_t count() const { return (rows + size - 1) / size; }
    std::int64_t begin(std::int64_t b) const { return b * size; }
    std::int64_t length(std::int64_t b) const { return std::min(size, rows - b * size); }
};

// body(first row, rows, block) for each block, on this thread or on the team.  body must not throw.
template <class Body>
void for_blocks(const Blocks& blocks, std::int64_t work, const ExecutionPolicy& pol, Body&& body) {
    const std::int64_t n = blocks.count();
    const std::int64_t min_work = pol.min_parallel_work > 0 ? pol.min_parallel_work : kMinParallelWork;
    const int team = work < min_work || n < 2 ? 1 : pol.resolved_threads();
    if (team == 1) {
        for (std::int64_t b = 0; b < n; ++b) body(blocks.begin(b), blocks.length(b), b);
        return;
    }
    #pragma omp parallel for schedule(static) num_threads(team)
    for (std::int64_t b = 0; b < n; ++b) body(blocks.begin(b), blocks.length(b), b);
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

double sum_squares(const double* x, std::int64_t n) {
    double s = 0.0;
    #pragma omp simd reduction(+ : s)
    for (std::int64_t i = 0; i < n; ++i) s += x[i] * x[i];
    return s;
}

// out[c] = sum over the blocks of partial[b * cols + c], in block order
void sum_blocks(const std::vector<double>& partial, std::int64_t cols, double* out) {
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
    for (std::int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) return std::numeric_limits<double>::quiet_NaN();
        largest = std::max(largest, std::abs(x[i]));
    }
    if (largest == 0.0) return 0.0;
    double scaled = 0.0;
    for (std::int64_t i = 0; i < n; ++i) scaled += (x[i] / largest) * (x[i] / largest);
    return largest * std::sqrt(scaled);
}

int blas_int(std::int64_t n) {
    throw_if(n > std::numeric_limits<int>::max(), "dense kernels: ", n, " rows do not fit a BLAS index");
    return static_cast<int>(n);
}

} // namespace

void gemv_add(const ColumnMajor& A, const double* x, double* y, const ExecutionPolicy& pol) {
    for_blocks({A.rows}, A.rows * A.cols, pol, [&](std::int64_t r, std::int64_t m, std::int64_t) {
        add_columns(A.data + r, A.rows, A.cols, x, 1.0, m, y + r);
    });
}

void gemv_t(const ColumnMajor& A, const double* x, double* y, const ExecutionPolicy& pol) {
    if (A.cols == 0) return;
    const Blocks blocks{A.rows};
    std::vector<double> partial(static_cast<std::size_t>(blocks.count() * A.cols));
    for_blocks(blocks, A.rows * A.cols, pol, [&](std::int64_t r, std::int64_t m, std::int64_t b) {
        dot_columns(A.data + r, A.rows, A.cols, x + r, m, partial.data() + b * A.cols);
    });
    sum_blocks(partial, A.cols, y);
}

void gemm_small(const ColumnMajor& A, const arma::mat& W, double* Y, Engine engine, const ExecutionPolicy& pol) {
    const auto k = static_cast<std::int64_t>(W.n_cols);
    if (A.rows == 0 || k == 0) return;
    if (engine == Engine::Blas) {
        const int m = blas_int(A.rows);
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, static_cast<int>(k), static_cast<int>(A.cols), 1.0,
                    A.data, m, W.memptr(), static_cast<int>(W.n_rows), 0.0, Y, m);
        return;
    }
    if (A.cols == 0) {
        std::fill_n(Y, A.rows * k, 0.0);
        return;
    }
    const int lda = blas_int(A.rows), ldw = static_cast<int>(W.n_rows);
    for_blocks({A.rows, kTileRows}, A.rows * A.cols * k, pol, [&](std::int64_t r, std::int64_t m, std::int64_t) {
        for (std::int64_t j = 0; j < k; j += kTileCols) {
            const auto cols = static_cast<int>(std::min(kTileCols, k - j));
            const double* w = W.colptr(static_cast<arma::uword>(j));
            for (std::int64_t c = 0; c < A.cols; c += kTileInner) {
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(m), cols,
                            static_cast<int>(std::min(kTileInner, A.cols - c)), 1.0, A.data + r + c * A.rows, lda,
                            w + c, ldw, c == 0 ? 0.0 : 1.0, Y + r + j * A.rows, lda);
            }
        }
    });
}

double norm2(const double* x, std::int64_t n, Engine engine, const ExecutionPolicy& pol) {
    if (engine == Engine::Blas) return cblas_dnrm2(blas_int(n), x, 1);
    const Blocks blocks{n};
    std::vector<double> squares(static_cast<std::size_t>(blocks.count()));
    for_blocks(blocks, n, pol, [&](std::int64_t r, std::int64_t m, std::int64_t b) {
        squares[static_cast<std::size_t>(b)] = sum_squares(x + r, m);
    });
    return norm_from_squares(squares, x, n);
}

void scaled_copy(const double* x, std::int64_t n, double a, double* y, Engine engine, const ExecutionPolicy& pol) {
    if (engine == Engine::Blas) {
        if (y != x) std::copy_n(x, n, y);
        cblas_dscal(blas_int(n), a, y, 1);
        return;
    }
    for_blocks({n}, n, pol, [&](std::int64_t r, std::int64_t m, std::int64_t) {
        const double* from = x + r;
        double* to = y + r;
        #pragma omp simd
        for (std::int64_t i = 0; i < m; ++i) to[i] = a * from[i];
    });
}

double project_out(const ColumnMajor& X, double* y, double* t, double a, const double* v, Engine engine,
                   const ExecutionPolicy& pol) {
    if (engine == Engine::Blas) {
        const int m = blas_int(X.rows);
        const int k = static_cast<int>(X.cols);
        if (v != nullptr) cblas_daxpy(m, a, v, 1, y, 1);
        if (k > 0) {
            cblas_dgemv(CblasColMajor, CblasTrans, m, k, 1.0, X.data, m, y, 1, 0.0, t, 1);
            cblas_dgemv(CblasColMajor, CblasNoTrans, m, k, -1.0, X.data, m, t, 1, 1.0, y, 1);
        }
        return cblas_dnrm2(m, y, 1);
    }
    const Blocks blocks{X.rows};
    const std::int64_t work = X.rows * (X.cols + 1);
    std::vector<double> partial(static_cast<std::size_t>(blocks.count() * X.cols));
    if (v != nullptr || X.cols > 0) {
        for_blocks(blocks, work, pol, [&](std::int64_t r, std::int64_t m, std::int64_t b) {
            if (v != nullptr) add_columns(v + r, X.rows, 1, &a, 1.0, m, y + r);
            dot_columns(X.data + r, X.rows, X.cols, y + r, m, partial.data() + b * X.cols);
        });
    }
    if (X.cols > 0) sum_blocks(partial, X.cols, t);
    std::vector<double> squares(static_cast<std::size_t>(blocks.count()));
    for_blocks(blocks, work, pol, [&](std::int64_t r, std::int64_t m, std::int64_t b) {
        add_columns(X.data + r, X.rows, X.cols, t, -1.0, m, y + r);
        squares[static_cast<std::size_t>(b)] = sum_squares(y + r, m);
    });
    return norm_from_squares(squares, y, X.rows);
}

void rotate_columns(const std::vector<Rotation>& rotations, arma::mat& M, const ExecutionPolicy& pol) {
    const auto rows = static_cast<std::int64_t>(M.n_rows), cols = static_cast<std::int64_t>(M.n_cols);
    const Blocks blocks{rows, kRotationRows};
    const std::int64_t work = 4 * rows * static_cast<std::int64_t>(rotations.size());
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
