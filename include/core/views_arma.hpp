#ifndef ACTIONET_CORE_VIEWS_ARMA_HPP
#define ACTIONET_CORE_VIEWS_ARMA_HPP

// Armadillo aliases of views, and views of Armadillo objects.  The lifetime rule
// of core/views.hpp applies:
//   - an alias (alias_const, alias_oriented) is valid while the viewed buffer is,
//     which for numpy input means while the binding holds its owner;
//   - a view_of() result is valid while the Armadillo object is alive and
//     unmodified (for an sp_mat: no element writes, no resize).

#include "libactionet_config.hpp"
#include "core/checks.hpp"
#include "core/execution_policy.hpp"
#include "core/parallel.hpp"
#include "core/views.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <vector>

namespace actionet {

static_assert(sizeof(arma::uword) == 8 && std::is_unsigned<arma::uword>::value,
              "views of Armadillo objects assume ARMA_64BIT_WORD");

// Strict alias of an F-contiguous float64 view: no copy, and any resize throws.
// Other dtypes or layouts throw std::invalid_argument; use materialize().
inline const arma::mat alias_const(const DenseView& v) {
    validate(v, "alias_const");
    throw_if(v.dtype != DType::F64 || !v.f_contiguous(), "alias_const: needs an F-contiguous float64 view, got ",
             dtype_name(v.dtype), " with strides (", v.rs, ", ", v.cs, ")");
    const auto rows = static_cast<arma::uword>(v.rows);
    const auto cols = static_cast<arma::uword>(v.cols);
    if (v.size() == 0) return arma::mat(rows, cols);
    return arma::mat(static_cast<double*>(v.data), rows, cols, /*copy_aux_mem=*/false, /*strict=*/true);
}

// A dense matrix held as a strict alias m: the viewed matrix is m, or m.t() when
// transposed is true.
struct OrientedDense {
    arma::mat m;
    bool transposed = false;
};

// F-contiguous float64: m aliases the view.  C-contiguous float64: m aliases its
// transpose (cols x rows) and transposed is true.  Anything else throws
// std::invalid_argument.
inline OrientedDense alias_oriented(const DenseView& v) {
    validate(v, "alias_oriented");
    throw_if(v.dtype != DType::F64 || !(v.f_contiguous() || v.c_contiguous()),
             "alias_oriented: needs an F- or C-contiguous float64 view, got ", dtype_name(v.dtype),
             " with strides (", v.rs, ", ", v.cs, ")");
    if (v.f_contiguous()) return OrientedDense{alias_const(v), false};
    return OrientedDense{arma::mat(static_cast<double*>(v.data), static_cast<arma::uword>(v.cols),
                                   static_cast<arma::uword>(v.rows), /*copy_aux_mem=*/false, /*strict=*/true),
                         true};
}

namespace detail {
// Policy for a loop of `tasks` tasks: the calling thread for one task.  For more, at most
// `tasks` threads, but with libgomp the whole team: it ends the surplus threads of a team
// that shrinks, and creates them again for the next full one (same rule as in src/kernels).
inline ExecutionPolicy capped_policy_(const ExecutionPolicy& pol, int64_t tasks) {
    ExecutionPolicy capped = pol;
    if (tasks <= 1) {
        capped.n_threads = 1;
        return capped;
    }
#if defined(ACTIONET_OPENMP_RUNTIME_LLVM) || defined(ACTIONET_OPENMP_RUNTIME_INTEL)
    capped.n_threads = pol.resolved_threads(std::min<int64_t>(tasks, 1 << 20));
#endif
    return capped;
}

template <class T>
void materialize_into_(const DenseView& v, double* dst, const ExecutionPolicy& pol) {
    const T* src = static_cast<const T*>(v.data);
    const int64_t rows = v.rows;
    const int64_t cols = v.cols;
    const int64_t rs = v.rs;
    const int64_t cs = v.cs;

    if (rows == 1 || (cols > 1 && std::llabs(rs) <= std::llabs(cs))) {
        const int64_t cols_per_block = std::max<int64_t>(1, 16384 / rows);
        const int64_t n_blocks = (cols + cols_per_block - 1) / cols_per_block;
        parallel_for_safe(0, n_blocks, capped_policy_(pol, n_blocks), Schedule::Static(), [&](std::ptrdiff_t b) {
            const int64_t j_end = std::min(cols, (b + 1) * cols_per_block);
            for (int64_t j = b * cols_per_block; j < j_end; ++j) {
                const T* s = src + j * cs;
                double* d = dst + j * rows;
                for (int64_t i = 0; i < rows; ++i) d[i] = static_cast<double>(s[i * rs]);
            }
        });
        return;
    }

    // Row-major-like input: square tiles, so reads and writes both stay in cache.
    constexpr int64_t kTile = 64;
    const int64_t n_row_tiles = (rows + kTile - 1) / kTile;
    const int64_t n_col_tiles = (cols + kTile - 1) / kTile;
    // One task per four tiles (up to 16384 elements).
    const ExecutionPolicy task_pol = capped_policy_(pol, (n_row_tiles * n_col_tiles + 3) / 4);
    parallel_for_safe(0, n_row_tiles * n_col_tiles, task_pol, Schedule::Static(), [&](std::ptrdiff_t t) {
        const int64_t i0 = (t % n_row_tiles) * kTile;
        const int64_t j0 = (t / n_row_tiles) * kTile;
        const int64_t i1 = std::min(rows, i0 + kTile);
        const int64_t j1 = std::min(cols, j0 + kTile);
        for (int64_t i = i0; i < i1; ++i) {
            const T* s = src + i * rs;
            for (int64_t j = j0; j < j1; ++j) dst[i + j * rows] = static_cast<double>(s[j * cs]);
        }
    });
}
} // namespace detail

// float64 copy of any view (any dtype and strides) into out, v.rows x v.cols in column-major
// order, in one parallel pass.
inline void materialize_into(const DenseView& v, double* out, const ExecutionPolicy& pol = {}) {
    validate(v, "materialize");
    if (v.size() == 0) return;
    switch (v.dtype) {
        case DType::F32: detail::materialize_into_<float>(v, out, pol); break;
        case DType::F64: detail::materialize_into_<double>(v, out, pol); break;
        case DType::I32: detail::materialize_into_<int32_t>(v, out, pol); break;
        case DType::I64: detail::materialize_into_<int64_t>(v, out, pol); break;
        case DType::U32: detail::materialize_into_<uint32_t>(v, out, pol); break;
        case DType::U64: detail::materialize_into_<uint64_t>(v, out, pol); break;
    }
}

// Owned float64 copy of any view.
inline arma::mat materialize(const DenseView& v, const ExecutionPolicy& pol = {}) {
    validate(v, "materialize");
    arma::mat out(static_cast<arma::uword>(v.rows), static_cast<arma::uword>(v.cols), arma::fill::none);
    materialize_into(v, out.memptr(), pol);
    return out;
}

inline DenseView view_of(const arma::mat& m) noexcept {
    return dense_view_f(m.memptr(), static_cast<int64_t>(m.n_rows), static_cast<int64_t>(m.n_cols));
}

// Syncs m's CSC arrays first (element writes leave them stale until then), then
// aliases col_ptrs, row_indices and values as a canonical CSC view with uint64
// indices.  m must stay alive and unmodified while the view is in use.
inline SparseView view_of(const arma::sp_mat& m) {
    m.sync();
    return sparse_view<arma::uword, double>(SparseFormat::CSC, static_cast<int64_t>(m.n_rows),
                                            static_cast<int64_t>(m.n_cols), static_cast<int64_t>(m.n_nonzero),
                                            m.col_ptrs, m.row_indices, m.values, /*canonical=*/true);
}

namespace detail {
// Entries per task of the element-wise copies.
constexpr int64_t kSpCopyChunk = int64_t(1) << 16;

template <class T>
struct StoredValues_ {
    const T* v;
    double operator()(int64_t p) const { return static_cast<double>(v[p]); }
};

struct ImplicitOnes_ {
    double operator()(int64_t) const { return 1.0; }
};

template <class I>
void check_indptr_ends_(const SparseView& v) {
    const I* indptr = static_cast<const I*>(v.indptr);
    const auto first = static_cast<int64_t>(indptr[0]);
    const auto last = static_cast<int64_t>(indptr[v.outer()]);
    throw_if(first != 0 || last != v.nnz, "to_sp_mat: indptr must run from 0 to nnz = ", v.nnz, ", got ", first,
             " to ", last);
}

template <class I, class Val>
void csc_into_sp_mat_(const SparseView& v, Val val, arma::sp_mat& out, const ExecutionPolicy& pol) {
    const I* indptr = static_cast<const I*>(v.indptr);
    const I* indices = static_cast<const I*>(v.indices);
    arma::uword* col_ptrs = arma::access::rwp(out.col_ptrs);
    arma::uword* row_indices = arma::access::rwp(out.row_indices);
    double* values = arma::access::rwp(out.values);
    const int64_t n_cols = v.cols;
    const int64_t nnz = v.nnz;
    const auto n_rows = static_cast<uint64_t>(v.rows);

    const int64_t n_ptr_tasks = (n_cols + kSpCopyChunk - 1) / kSpCopyChunk;
    parallel_for_safe(0, n_ptr_tasks, capped_policy_(pol, n_ptr_tasks), Schedule::Static(), [&](std::ptrdiff_t t) {
        const int64_t j0 = t * kSpCopyChunk;
        const int64_t j1 = std::min(n_cols, j0 + kSpCopyChunk);
        bool decreasing = false;
        for (int64_t j = j0; j < j1; ++j) {
            col_ptrs[j + 1] = static_cast<arma::uword>(indptr[j + 1]);
            decreasing |= indptr[j + 1] < indptr[j];
        }
        throw_if(decreasing, "to_sp_mat: indptr must be non-decreasing");
    });
    col_ptrs[0] = 0;

    const int64_t n_tasks = (nnz + kSpCopyChunk - 1) / kSpCopyChunk;
    parallel_for_safe(0, n_tasks, capped_policy_(pol, n_tasks), Schedule::Static(), [&](std::ptrdiff_t t) {
        const int64_t p0 = t * kSpCopyChunk;
        const int64_t p1 = std::min(nnz, p0 + kSpCopyChunk);
        bool out_of_range = false;
        for (int64_t p = p0; p < p1; ++p) {
            const auto r = static_cast<uint64_t>(indices[p]);
            row_indices[p] = static_cast<arma::uword>(r);
            values[p] = val(p);
            out_of_range |= r >= n_rows;
        }
        throw_if(out_of_range, "to_sp_mat: row index out of range [0, ", n_rows, ")");
    });
}

// Counting transpose: per-task column histograms over contiguous row ranges,
// a prefix sum, then a scatter in increasing row order, so row indices come
// out increasing within each column.  Count holds offsets up to nnz.  Writes
// v.cols + 1 pointers, and v.nnz indices and values (none if values is nullptr).
template <class Count, class I, class Val, class IndexOut, class ValueOut>
void counting_transpose_(const SparseView& v, Val val, IndexOut* col_ptrs, IndexOut* row_indices, ValueOut* values,
                         const ExecutionPolicy& pol) {
    const I* indptr = static_cast<const I*>(v.indptr);
    const I* indices = static_cast<const I*>(v.indices);
    const int64_t n_rows = v.rows;
    const int64_t n_cols = v.cols;
    const int64_t nnz = v.nnz;

    // At most nnz / n_cols tasks, so the histograms never outweigh the entries.
    const int64_t max_tasks = std::max<int64_t>(1, std::min<int64_t>(n_rows, nnz / std::max<int64_t>(n_cols, 1)));
    const int64_t n_tasks = std::min<int64_t>(max_tasks, pol.resolved_threads());
    const ExecutionPolicy task_pol = capped_policy_(pol, n_tasks);

    std::vector<int64_t> row_begin(static_cast<size_t>(n_tasks) + 1, n_rows);
    row_begin[0] = 0;
    for (int64_t t = 1; t < n_tasks; ++t) {
        const auto target = static_cast<int64_t>(static_cast<double>(nnz) * static_cast<double>(t) / n_tasks);
        const I* it = std::lower_bound(indptr, indptr + n_rows + 1, static_cast<I>(target));
        row_begin[t] = std::max(row_begin[t - 1], std::min<int64_t>(it - indptr, n_rows));
    }

    std::vector<Count> offsets(static_cast<size_t>(n_tasks * n_cols));
    parallel_for_safe(0, n_tasks, task_pol, Schedule::Static(), [&](std::ptrdiff_t t) {
        Count* hist = offsets.data() + t * n_cols;
        std::fill(hist, hist + n_cols, Count{0});
        for (int64_t r = row_begin[t]; r < row_begin[t + 1]; ++r) {
            const auto p0 = static_cast<int64_t>(indptr[r]);
            const auto p1 = static_cast<int64_t>(indptr[r + 1]);
            throw_if(p0 < 0 || p1 < p0 || p1 > nnz, "sparse transpose: indptr must be non-decreasing within [0, nnz]");
            for (int64_t p = p0; p < p1; ++p) {
                const auto c = static_cast<uint64_t>(indices[p]);
                throw_if(c >= static_cast<uint64_t>(n_cols), "sparse transpose: column index ", indices[p],
                         " out of range [0, ", n_cols, ")");
                ++hist[c];
            }
        }
    });

    const int64_t n_col_tasks = (n_cols + kSpCopyChunk - 1) / kSpCopyChunk;
    const ExecutionPolicy col_pol = capped_policy_(pol, n_col_tasks);
    parallel_for_safe(0, n_col_tasks, col_pol, Schedule::Static(), [&](std::ptrdiff_t b) {
        const int64_t j1 = std::min(n_cols, (b + 1) * kSpCopyChunk);
        for (int64_t j = b * kSpCopyChunk; j < j1; ++j) {
            IndexOut total = 0;
            for (int64_t t = 0; t < n_tasks; ++t) total += static_cast<IndexOut>(offsets[static_cast<size_t>(t * n_cols + j)]);
            col_ptrs[j + 1] = total;
        }
    });
    col_ptrs[0] = 0;
    for (int64_t j = 0; j < n_cols; ++j) col_ptrs[j + 1] += col_ptrs[j];
    parallel_for_safe(0, n_col_tasks, col_pol, Schedule::Static(), [&](std::ptrdiff_t b) {
        const int64_t j1 = std::min(n_cols, (b + 1) * kSpCopyChunk);
        for (int64_t j = b * kSpCopyChunk; j < j1; ++j) {
            Count next = static_cast<Count>(col_ptrs[j]);
            for (int64_t t = 0; t < n_tasks; ++t) {
                Count& slot = offsets[static_cast<size_t>(t * n_cols + j)];
                const Count count = slot;
                slot = next;
                next += count;
            }
        }
    });

    parallel_for_safe(0, n_tasks, task_pol, Schedule::Static(), [&](std::ptrdiff_t t) {
        Count* next = offsets.data() + t * n_cols;
        for (int64_t r = row_begin[t]; r < row_begin[t + 1]; ++r) {
            const auto p1 = static_cast<int64_t>(indptr[r + 1]);
            for (auto p = static_cast<int64_t>(indptr[r]); p < p1; ++p) {
                const Count dst = next[indices[p]]++;
                row_indices[dst] = static_cast<IndexOut>(r);
                if (values != nullptr) values[dst] = static_cast<ValueOut>(val(p));
            }
        }
    });
}

template <class Count, class I, class Val>
void csr_into_sp_mat_(const SparseView& v, Val val, arma::sp_mat& out, const ExecutionPolicy& pol) {
    counting_transpose_<Count, I>(v, val, arma::access::rwp(out.col_ptrs), arma::access::rwp(out.row_indices),
                                  arma::access::rwp(out.values), pol);
}

template <class I, class Val>
void into_sp_mat_(const SparseView& v, Val val, arma::sp_mat& out, const ExecutionPolicy& pol) {
    check_indptr_ends_<I>(v);
    if (v.fmt == SparseFormat::CSC) {
        csc_into_sp_mat_<I>(v, val, out, pol);
    } else if (static_cast<uint64_t>(v.nnz) <= std::numeric_limits<uint32_t>::max()) {
        csr_into_sp_mat_<uint32_t, I>(v, val, out, pol);
    } else {
        csr_into_sp_mat_<uint64_t, I>(v, val, out, pol);
    }
}

template <class I>
void into_sp_mat_(const SparseView& v, arma::sp_mat& out, const ExecutionPolicy& pol) {
    if (v.implicit_ones()) {
        into_sp_mat_<I>(v, ImplicitOnes_{}, out, pol);
    } else if (v.value_t == DType::F32) {
        into_sp_mat_<I>(v, StoredValues_<float>{static_cast<const float*>(v.values)}, out, pol);
    } else {
        into_sp_mat_<I>(v, StoredValues_<double>{static_cast<const double*>(v.values)}, out, pol);
    }
}
} // namespace detail

// CSC float64 copy of a CSR or CSC view in one parallel pass (CSR by counting
// transpose), written straight into the sp_mat's storage.  Index dtypes int32,
// int64 or uint64 (indptr and indices alike); values float32, float64 or
// implicit ones.  Explicit zeros and the stored order are kept, so the result is
// canonical when the input is; CSR input also comes out with sorted row
// indices.  Shapes, dtypes and index ranges are checked (std::invalid_argument).
//
// Storage contract (Armadillo 15.8.1, SpMat_meat.hpp init_cold): the reserve
// constructor allocates col_ptrs with n_cols + 2 entries, the last being the
// iterator sentinel it sets, and values and row_indices with nnz + 1 entries
// whose last one it zeroes; a new matrix has no element cache to invalidate.
// test_views checks the result against the batch constructor.
inline arma::sp_mat to_sp_mat(const SparseView& v, const ExecutionPolicy& pol = {}) {
    validate(v, "to_sp_mat");
    throw_if(v.indptr_t != v.index_t, "to_sp_mat: indptr (", dtype_name(v.indptr_t), ") and indices (",
             dtype_name(v.index_t), ") must share one dtype");
    arma::sp_mat out(arma::arma_reserve_indicator(), static_cast<arma::uword>(v.rows),
                     static_cast<arma::uword>(v.cols), static_cast<arma::uword>(v.nnz));
    switch (v.index_t) {
        case DType::I32: detail::into_sp_mat_<int32_t>(v, out, pol); break;
        case DType::I64: detail::into_sp_mat_<int64_t>(v, out, pol); break;
        case DType::U64: detail::into_sp_mat_<arma::uword>(v, out, pol); break;
        default: throw_if(true, "to_sp_mat: index dtype must be int32, int64 or uint64, got ", dtype_name(v.index_t));
    }
    return out;
}

} // namespace actionet

#endif //ACTIONET_CORE_VIEWS_ARMA_HPP
