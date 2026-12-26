#ifndef ACTIONET_CORE_VIEWS_HPP
#define ACTIONET_CORE_VIEWS_HPP

// Non-owning, type-erased views of dense and compressed sparse buffers (numpy,
// scipy, Armadillo).  Dependency-free (no Armadillo) so CUDA translation units
// can include it.
//
// Lifetime rule: a view never owns or copies its buffers.
//   - A binding creates its views before releasing the GIL and holds the
//     py::object owners (Held<View>, wp_utils.h) until the call returns.
//   - Inputs must not be mutated concurrently from other threads while a view
//     of them is in use (the same rule as the numpy and scipy C APIs).
//   - A view of an Armadillo object (core/views_arma.hpp) is valid while that
//     object is alive and unmodified.

#include "core/checks.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace actionet {

enum class DType : uint8_t { F32, F64, I32, I64, U32, U64 };

constexpr std::size_t dtype_size(DType t) noexcept {
    return (t == DType::F32 || t == DType::I32 || t == DType::U32) ? 4 : 8;
}

constexpr bool is_floating(DType t) noexcept { return t == DType::F32 || t == DType::F64; }

constexpr const char* dtype_name(DType t) noexcept {
    switch (t) {
        case DType::F32: return "float32";
        case DType::F64: return "float64";
        case DType::I32: return "int32";
        case DType::I64: return "int64";
        case DType::U32: return "uint32";
        case DType::U64: return "uint64";
    }
    return "unknown";
}

// By size and signedness, so long and long long (and their unsigned forms) both
// map to the 64-bit dtypes.
template <class T>
constexpr DType dtype_of() noexcept {
    using U = std::remove_cv_t<T>;
    if constexpr (std::is_same_v<U, float>) {
        return DType::F32;
    } else if constexpr (std::is_same_v<U, double>) {
        return DType::F64;
    } else {
        static_assert(std::is_integral_v<U> && !std::is_same_v<U, bool> && (sizeof(U) == 4 || sizeof(U) == 8),
                      "views hold float, double, or 32/64-bit integers");
        if constexpr (std::is_signed_v<U>) {
            return sizeof(U) == 4 ? DType::I32 : DType::I64;
        } else {
            return sizeof(U) == 4 ? DType::U32 : DType::U64;
        }
    }
}

// Element (i, j) is static_cast<T*>(data)[i * rs + j * cs], with T the C++ type
// of dtype.  Strides are in elements and may be negative.
struct DenseView {
    void* data = nullptr;
    DType dtype = DType::F64;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t rs = 1;
    int64_t cs = 0;
    bool writable = false;

    int64_t size() const noexcept { return rows * cols; }

    // Column-major without gaps; strides of length-1 axes are ignored, as numpy does.
    bool f_contiguous() const noexcept {
        return size() == 0 || ((rows == 1 || rs == 1) && (cols == 1 || cs == rows));
    }

    bool c_contiguous() const noexcept {
        return size() == 0 || ((cols == 1 || cs == 1) && (rows == 1 || rs == cols));
    }

    // The transpose, over the same buffer.
    DenseView t() const noexcept {
        DenseView v = *this;
        v.rows = cols;
        v.cols = rows;
        v.rs = cs;
        v.cs = rs;
        return v;
    }
};

template <class T>
DenseView dense_view(T* data, int64_t rows, int64_t cols, int64_t rs, int64_t cs) noexcept {
    DenseView v;
    v.data = const_cast<void*>(static_cast<const void*>(data));
    v.dtype = dtype_of<T>();
    v.rows = rows;
    v.cols = cols;
    v.rs = rs;
    v.cs = cs;
    v.writable = !std::is_const_v<T>;
    return v;
}

template <class T>
DenseView dense_view_f(T* data, int64_t rows, int64_t cols) noexcept {
    return dense_view(data, rows, cols, 1, rows);
}

template <class T>
DenseView dense_view_c(T* data, int64_t rows, int64_t cols) noexcept {
    return dense_view(data, rows, cols, cols, 1);
}

enum class SparseFormat : uint8_t { CSR, CSC };

// Compressed sparse rows or columns.  The outer dimension is rows for CSR and
// columns for CSC: indptr has outer() + 1 entries, indices and values have nnz.
struct SparseView {
    SparseFormat fmt = SparseFormat::CSC;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t nnz = 0;
    const void* indptr = nullptr;
    DType indptr_t = DType::I64;
    const void* indices = nullptr;
    DType index_t = DType::I64;
    const void* values = nullptr;  // nullptr => implicit ones (index-only)
    DType value_t = DType::F64;
    bool canonical = false;  // indices sorted within each outer slice, no duplicates

    int64_t outer() const noexcept { return fmt == SparseFormat::CSR ? rows : cols; }
    int64_t inner() const noexcept { return fmt == SparseFormat::CSR ? cols : rows; }
    bool implicit_ones() const noexcept { return values == nullptr; }
};

// Pass values = nullptr (with Value given explicitly) for an index-only view.
template <class Index, class Value>
SparseView sparse_view(SparseFormat fmt, int64_t rows, int64_t cols, int64_t nnz, const Index* indptr,
                       const Index* indices, const Value* values, bool canonical) noexcept {
    SparseView v;
    v.fmt = fmt;
    v.rows = rows;
    v.cols = cols;
    v.nnz = nnz;
    v.indptr = indptr;
    v.indptr_t = dtype_of<Index>();
    v.indices = indices;
    v.index_t = dtype_of<Index>();
    v.values = values;
    v.value_t = dtype_of<Value>();
    v.canonical = canonical;
    return v;
}

// Structural checks only: buffer contents (index ranges, monotone indptr) are
// the producer's responsibility.
inline void validate(const DenseView& v, const char* name) {
    throw_if(v.rows < 0 || v.cols < 0, name, ": negative shape (", v.rows, ", ", v.cols, ")");
    throw_if(v.size() > 0 && v.data == nullptr, name, ": null data for a non-empty view");
}

inline void validate(const SparseView& v, const char* name) {
    throw_if(v.rows < 0 || v.cols < 0 || v.nnz < 0, name, ": negative shape (", v.rows, ", ", v.cols,
             ") or nnz ", v.nnz);
    throw_if(v.indptr == nullptr, name, ": null indptr");
    throw_if(v.nnz > 0 && v.indices == nullptr, name, ": null indices with nnz ", v.nnz);
    throw_if(is_floating(v.indptr_t) || is_floating(v.index_t), name, ": indptr and indices must be integers, got ",
             dtype_name(v.indptr_t), " and ", dtype_name(v.index_t));
    throw_if(v.values != nullptr && !is_floating(v.value_t), name, ": values must be float32 or float64, got ",
             dtype_name(v.value_t));
}

// f(indptr, indices), typed by the view's index dtype (int32, int64 or uint64, the
// same for both arrays).
template <class F>
decltype(auto) with_indices(const SparseView& v, const char* who, F&& f) {
    throw_if(v.indptr_t != v.index_t, who, ": indptr (", dtype_name(v.indptr_t), ") and indices (",
             dtype_name(v.index_t), ") must share one dtype");
    switch (v.index_t) {
        case DType::I32: return f(static_cast<const int32_t*>(v.indptr), static_cast<const int32_t*>(v.indices));
        case DType::I64: return f(static_cast<const int64_t*>(v.indptr), static_cast<const int64_t*>(v.indices));
        case DType::U64: break;
        default: throw_if(true, who, ": index dtype must be int32, int64 or uint64, got ", dtype_name(v.index_t));
    }
    // Armadillo's 64-bit index type, which is a different type from uint64_t on Linux.
    using U64 = unsigned long long;
    return f(static_cast<const U64*>(v.indptr), static_cast<const U64*>(v.indices));
}

} // namespace actionet

#endif //ACTIONET_CORE_VIEWS_HPP
