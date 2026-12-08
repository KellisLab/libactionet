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
#include <type_traits>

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
template <class T>
void materialize_into_(const DenseView& v, arma::mat& out, const ExecutionPolicy& pol) {
    const T* src = static_cast<const T*>(v.data);
    double* dst = out.memptr();
    const int64_t rows = v.rows;
    const int64_t cols = v.cols;
    const int64_t rs = v.rs;
    const int64_t cs = v.cs;

    if (rows == 1 || (cols > 1 && std::llabs(rs) <= std::llabs(cs))) {
        const int64_t cols_per_block = std::max<int64_t>(1, 16384 / rows);
        const int64_t n_blocks = (cols + cols_per_block - 1) / cols_per_block;
        parallel_for_safe(0, n_blocks, pol, Schedule::Static(), [&](std::ptrdiff_t b) {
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
    parallel_for_safe(0, n_row_tiles * n_col_tiles, pol, Schedule::Static(), [&](std::ptrdiff_t t) {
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

// Owned float64 copy of any view (any dtype and strides) in one parallel pass.
inline arma::mat materialize(const DenseView& v, const ExecutionPolicy& pol = {}) {
    validate(v, "materialize");
    arma::mat out(static_cast<arma::uword>(v.rows), static_cast<arma::uword>(v.cols), arma::fill::none);
    if (v.size() == 0) return out;
    switch (v.dtype) {
        case DType::F32: detail::materialize_into_<float>(v, out, pol); break;
        case DType::F64: detail::materialize_into_<double>(v, out, pol); break;
        case DType::I32: detail::materialize_into_<int32_t>(v, out, pol); break;
        case DType::I64: detail::materialize_into_<int64_t>(v, out, pol); break;
        case DType::U32: detail::materialize_into_<uint32_t>(v, out, pol); break;
        case DType::U64: detail::materialize_into_<uint64_t>(v, out, pol); break;
    }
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

} // namespace actionet

#endif //ACTIONET_CORE_VIEWS_ARMA_HPP
