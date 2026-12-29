// SPDX-License-Identifier: MIT
//
// Decode of one block of a backed sparse matrix (private header).
//
// Reading and decoding are separate steps:
//
//   1. A read fills a RawBlock with the bytes of `indices` and, unless only the pattern is
//      wanted, `data`, at the widths of the file.  It is the only step that calls HDF5 and it
//      uses no OpenMP, so it can run on another thread than the decode.
//   2. decode_block() turns a RawBlock into a DecodedBlock in one pass over the block's outer
//      slices, on the caller's team.  It has no HDF5 dependency.
//
// An array that has the same width in the file and decoded is decoded in place: the block
// takes the buffer of the raw block over, and recycle_buffers() hands it back to the next
// read of a source that streams.  A source that keeps its blocks never recycles; its raw
// block then allocates anew for every read.

#pragma once

#include "core/execution_policy.hpp"
#include "core/views.hpp"
#include "io/backed_h5ad/block_planner.hpp"
#include "io/backed_h5ad/decoded_block.hpp"

#include <cstddef>
#include <cstdint>

namespace actionet::backed::detail {

    /// Element type of a raw array, as the read delivers it.
    enum class RawType : std::uint8_t { I8, U8, I16, U16, I32, U32, I64, U64, F32, F64 };

    constexpr std::size_t raw_size(RawType t) noexcept {
        switch (t) {
            case RawType::I8:
            case RawType::U8: return 1;
            case RawType::I16:
            case RawType::U16: return 2;
            case RawType::I32:
            case RawType::U32:
            case RawType::F32: return 4;
            default: return 8;
        }
    }

    constexpr bool raw_is_float(RawType t) noexcept { return t == RawType::F32 || t == RawType::F64; }

    /// What a read produces. Owns its bytes.
    struct RawBlock {
        Block range{};
        /// False for a read of the pattern only; `values` is then untouched.
        bool has_values = false;
        /// An integer type.
        RawType index_type = RawType::I32;
        RawType value_type = RawType::F64;
        /// `range.nnz()` elements each.
        BlockBuffer indices;
        BlockBuffer values;

        void release() noexcept {
            range = Block{};
            has_values = false;
            indices.release();
            values.release();
        }
    };

    /// The matrix a block belongs to, and the lazy transform of its values.
    struct DecodeSpec {
        SparseFormat fmt = SparseFormat::CSR;
        /// Outer slices and inner extent of the whole matrix.
        std::uint64_t n_outer = 0;
        std::uint64_t n_inner = 0;
        /// The `n_outer + 1` offsets of the matrix.
        const std::uint64_t* indptr = nullptr;
        /// One factor per observation row (the outer slice of a CSR matrix, the index of a
        /// CSC matrix), or nullptr.
        const double* row_scale = nullptr;
        bool apply_log1p = false;
        double log_scale = 1.0;

        bool has_transform() const noexcept { return row_scale != nullptr || apply_log1p; }
    };

    /// Index type of a decoded block: int32 when the inner extent and the block's nonzeros
    /// fit, else int64.
    DType decoded_index_dtype(std::uint64_t n_inner, std::uint64_t block_nnz) noexcept;

    /// Value type of a decoded block: float32 for float32 values without a transform, else
    /// float64.
    DType decoded_value_dtype(RawType stored, bool has_transform) noexcept;

    /// Nonzeros below which a decode runs on the calling thread, for a block that needs
    /// `units_per_entry` eighths of a unit of work per nonzero (decode_units_per_entry()).
    /// Exposed for tests.
    std::int64_t decode_min_parallel_nnz(int units_per_entry, const ExecutionPolicy& pol) noexcept;

    /// Work per nonzero of a decode, in eighths of the kernels' unit (one multiply-add):
    /// 1 for checks alone, 4 when an array is converted into another buffer or scaled, 24 for
    /// `log1p`.  With the kernels' threshold of 32768 units, a decode runs on the team from
    /// 262144, 65536 or 10923 nonzeros on: about 0.1 ms of work on one thread.
    int decode_units_per_entry(const RawBlock& raw, const DecodeSpec& spec, BlockContent content) noexcept;

    /// Decode `raw` into `out`.
    ///
    /// One pass over the block's outer slices, in tasks of slices:
    ///   - every index is checked against the sign and the inner extent, and every slice for
    ///     increasing indices;
    ///   - indices are converted to decoded_index_dtype(), with a block-local indptr of the
    ///     same type that starts at 0;
    ///   - with BlockContent::Values, values are converted to decoded_value_dtype() and the
    ///     lazy transform of `spec` is applied (`lazy_transform_value`, one value at a time);
    ///   - a slice with unsorted or duplicate indices is canonicalized: sorted (ties in
    ///     stored order), duplicates summed in that order before the transform (in float32
    ///     for float32 values, else in float64), explicit zeros kept.  If duplicates were
    ///     removed, the block is compacted afterwards.
    ///
    /// The tasks run on the calling thread below decode_min_parallel_nnz() nonzeros, else on
    /// the team of `pol`: the whole team with GNU OpenMP, at most one thread per 16384 units
    /// of work with LLVM and Intel OpenMP.  The result does not depend on the thread count.
    ///
    /// `raw` keeps its range and types; its buffers of the arrays that were decoded in place
    /// move into `out`.  `out.view().canonical` is true.
    ///
    /// @throws std::runtime_error "Sparse indices contain a negative value" or "Sparse index
    ///   exceeds minor-axis bounds" (the first wins when a block has both); std::invalid_argument
    ///   for a range that does not match `spec.indptr` or a raw block without the values that
    ///   `content` asks for; `Cancelled`.  `out` is then not valid.
    void decode_block(RawBlock& raw, const DecodeSpec& spec, BlockContent content, DecodedBlock& out,
                      const ExecutionPolicy& pol);

    /// Room for at least `bytes` bytes in `buffer`, as BlockBuffer::reserve(). A buffer that
    /// is allocated here with kHugePageMinBytes or more is marked for transparent huge pages,
    /// on Linux (`madvise(MADV_HUGEPAGE)`; nothing elsewhere, and nothing where the system
    /// has them always or never).
    ///
    /// The first write to new memory is a page fault per page. A resident store is all new
    /// memory: reading 6.2 GB into it took 4.0 s with 1.5 million faults of 4 KiB pages and
    /// 2.7-3.2 s with huge pages (Xeon 8581C; 1.5 s into buffers that are reused). The hint
    /// changes no value and no size.
    void* reserve_buffer(BlockBuffer& buffer, std::size_t bytes);
    inline constexpr std::size_t kHugePageMinBytes = std::size_t{4} << 20;

    /// Give the buffers that `stale` took over from a raw block back to `raw`, for the next
    /// read. `stale` is not valid afterwards.
    void recycle_buffers(DecodedBlock& stale, RawBlock& raw) noexcept;

    /// Mark `block` as holding nothing, keeping its buffers.
    void invalidate(DecodedBlock& block) noexcept;

} // namespace actionet::backed::detail
