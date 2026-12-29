#ifndef ACTIONET_IO_BACKED_H5AD_DECODED_BLOCK_HPP
#define ACTIONET_IO_BACKED_H5AD_DECODED_BLOCK_HPP

// One block of a backed sparse matrix, decoded and ready for the kernels: what
// BackedSparseMatrixOperator::for_each_block hands to its visitor.
//
// A block is a run of consecutive outer slices of the file (rows of a CSR
// file, columns of a CSC file; io/backed_h5ad/block_planner.hpp).  Decoded, it
// is a SparseView of those slices with
//   - a block-local indptr that starts at 0,
//   - the full inner dimension of the matrix,
//   - indptr and indices of one type: int32 when the inner dimension and the
//     block's nonzeros fit, else int64,
//   - values as float64, with the operator's lazy transform applied; or as
//     float32 for a float32 file without a transform, which the kernels widen
//     value by value exactly as a conversion on read would,
//   - canonical structure: indices sorted within each slice, no duplicates.
//     A stored block that is not canonical is canonicalized while it is
//     decoded (duplicates summed in stored order, before the transform;
//     explicit zeros kept), so its nnz can be smaller than its range in the
//     file.
//
// A DecodedBlock owns its buffers.  Streaming reuses one block object for the
// whole file; a store of decoded blocks keeps one object per block.
//
// No HDF5 and no Armadillo.  Header-only.

#include "core/checks.hpp"
#include "core/views.hpp"
#include "io/backed_h5ad/block_planner.hpp"

#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>

namespace actionet::backed {

// What a consumer needs of a block.
//   Values:  indices and values.
//   Indices: the pattern only.  The `data` dataset is not read for it; use DecodedBlock::pattern().
enum class BlockContent : std::uint8_t { Values, Indices };

// Bytes that are not initialized and keep their capacity: reserve() grows, nothing shrinks
// until release().  Aligned to a cache line.
class BlockBuffer {
public:
    BlockBuffer() noexcept = default;
    ~BlockBuffer() { release(); }

    BlockBuffer(const BlockBuffer&) = delete;
    BlockBuffer& operator=(const BlockBuffer&) = delete;
    BlockBuffer(BlockBuffer&& other) noexcept : data_(other.data_), capacity_(other.capacity_) {
        other.data_ = nullptr;
        other.capacity_ = 0;
    }
    BlockBuffer& operator=(BlockBuffer&& other) noexcept {
        if (this != &other) {
            release();
            swap(other);
        }
        return *this;
    }

    // Room for at least `bytes` bytes.  Growing discards the contents.
    void* reserve(std::size_t bytes) {
        if (bytes > capacity_) {
            release();
            data_ = ::operator new(bytes, std::align_val_t{kAlignment});
            capacity_ = bytes;
        }
        return data_;
    }

    void release() noexcept {
        if (data_ != nullptr) ::operator delete(data_, std::align_val_t{kAlignment});
        data_ = nullptr;
        capacity_ = 0;
    }

    void swap(BlockBuffer& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(capacity_, other.capacity_);
    }

    void* data() noexcept { return data_; }
    const void* data() const noexcept { return data_; }
    std::size_t capacity() const noexcept { return capacity_; }

private:
    static constexpr std::size_t kAlignment = 64;
    void* data_ = nullptr;
    std::size_t capacity_ = 0;
};

namespace detail {
struct BlockAccess;  // the decode and the block source (src/io/backed_h5ad/block_decode.hpp)
}

class DecodedBlock {
public:
    DecodedBlock() noexcept = default;
    DecodedBlock(const DecodedBlock&) = delete;
    DecodedBlock& operator=(const DecodedBlock&) = delete;
    DecodedBlock(DecodedBlock&& other) noexcept { take(other); }
    DecodedBlock& operator=(DecodedBlock&& other) noexcept {
        if (this != &other) take(other);
        return *this;
    }

    // False for a block that holds nothing: default-constructed, moved from, or left by a
    // decode that threw.
    bool valid() const noexcept { return valid_; }

    // The block as a compressed matrix (see the top of this file).  values is nullptr when the
    // block was decoded without values.
    const SparseView& view() const noexcept { return view_; }

    // The same matrix with implicit ones: values == nullptr, whether the block holds values or
    // not.  For consumers of BlockContent::Indices.
    SparseView pattern() const noexcept {
        SparseView v = view_;
        v.values = nullptr;
        return v;
    }

    bool has_values() const noexcept { return view_.values != nullptr; }

    // Outer slices [outer_begin, outer_end) of the matrix, and their entries [nnz_begin, nnz_end)
    // in the file's indices and data arrays.
    const Block& range() const noexcept { return range_; }
    std::uint64_t outer_begin() const noexcept { return range_.outer_begin; }
    std::uint64_t outer_end() const noexcept { return range_.outer_end; }
    std::uint64_t nnz_begin() const noexcept { return range_.nnz_begin; }
    std::uint64_t nnz_end() const noexcept { return range_.nnz_end; }

    // True when the stored block had unsorted or duplicate indices and was canonicalized.
    bool canonicalized() const noexcept { return canonicalized_; }

    // Bytes of the decoded arrays (indptr, indices and values) that the view addresses.
    std::size_t decoded_bytes() const noexcept {
        if (!valid_) return 0;
        const std::size_t index_bytes = dtype_size(view_.index_t);
        const auto n_outer = static_cast<std::size_t>(view_.outer());
        const auto nnz = static_cast<std::size_t>(view_.nnz);
        return (n_outer + 1 + nnz) * index_bytes + (has_values() ? nnz * dtype_size(view_.value_t) : 0);
    }

    // Bytes the block holds in its buffers, used or not.
    std::size_t capacity_bytes() const noexcept {
        return indptr_.capacity() + indices_.capacity() + values_.capacity();
    }

    // Forget the contents and free the buffers.
    void release() noexcept {
        invalidate();
        indptr_.release();
        indices_.release();
        values_.release();
        indices_adopted_ = values_adopted_ = false;
    }

private:
    friend struct detail::BlockAccess;

    void invalidate() noexcept {
        valid_ = false;
        canonicalized_ = false;
        range_ = Block{};
        view_ = SparseView{};
    }

    void take(DecodedBlock& other) noexcept {
        valid_ = other.valid_;
        canonicalized_ = other.canonicalized_;
        range_ = other.range_;
        view_ = other.view_;
        indptr_ = std::move(other.indptr_);
        indices_ = std::move(other.indices_);
        values_ = std::move(other.values_);
        indices_adopted_ = other.indices_adopted_;
        values_adopted_ = other.values_adopted_;
        other.invalidate();
        other.indices_adopted_ = other.values_adopted_ = false;
    }

    bool valid_ = false;
    bool canonicalized_ = false;
    Block range_{};
    SparseView view_{};
    BlockBuffer indptr_;
    BlockBuffer indices_;
    BlockBuffer values_;
    // The buffer was decoded in place and came from the raw block of the read; a streaming
    // source hands it back to the next read.
    bool indices_adopted_ = false;
    bool values_adopted_ = false;
};

// f(indptr, indices, values) with the typed arrays of a decoded view: indptr and indices are
// const int32_t* or const int64_t*, values is const double* or const float*, and a null
// const double* for a view without values.
template <class F>
decltype(auto) visit_typed(const SparseView& v, F&& f) {
    throw_if(v.indptr_t != v.index_t || (v.index_t != DType::I32 && v.index_t != DType::I64),
             "visit_typed: a decoded block has int32 or int64 indptr and indices, got ", dtype_name(v.indptr_t),
             " and ", dtype_name(v.index_t));
    throw_if(v.values != nullptr && !is_floating(v.value_t), "visit_typed: values must be float32 or float64, got ",
             dtype_name(v.value_t));
    const bool as_float = v.values != nullptr && v.value_t == DType::F32;
    if (v.index_t == DType::I32) {
        const auto* indptr = static_cast<const std::int32_t*>(v.indptr);
        const auto* indices = static_cast<const std::int32_t*>(v.indices);
        if (as_float) return f(indptr, indices, static_cast<const float*>(v.values));
        return f(indptr, indices, static_cast<const double*>(v.values));
    }
    const auto* indptr = static_cast<const std::int64_t*>(v.indptr);
    const auto* indices = static_cast<const std::int64_t*>(v.indices);
    if (as_float) return f(indptr, indices, static_cast<const float*>(v.values));
    return f(indptr, indices, static_cast<const double*>(v.values));
}

} // namespace actionet::backed

#endif //ACTIONET_IO_BACKED_H5AD_DECODED_BLOCK_HPP
