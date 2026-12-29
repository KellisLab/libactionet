#ifndef ACTIONET_IO_BACKED_H5AD_BLOCK_PLANNER_HPP
#define ACTIONET_IO_BACKED_H5AD_BLOCK_PLANNER_HPP

// The blocks in which a backed matrix is read and processed: consecutive runs of the outer slices
// of a sparse matrix (rows of a CSR file, columns of a CSC file), sized by their nonzeros, and
// slabs of rows of a dense matrix, sized by their bytes.
//
// No HDF5 and no Armadillo, so it also compiles in builds without HDF5.  Header-only.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace actionet::backed {

// Outer slices [outer_begin, outer_end) and their nonzeros [nnz_begin, nnz_end), as positions in
// the indices and data arrays.  For a dense slab: its rows and their elements in row-major order.
struct Block {
    std::uint64_t outer_begin = 0;
    std::uint64_t outer_end = 0;
    std::uint64_t nnz_begin = 0;
    std::uint64_t nnz_end = 0;

    std::uint64_t slices() const noexcept { return outer_end - outer_begin; }
    std::uint64_t nnz() const noexcept { return nnz_end - nnz_begin; }
};

struct BlockPlanOptions {
    std::uint64_t chunk_size = 1;      // maximum outer slices per block (>= 1)
    std::uint64_t target_bytes = 0;    // bytes of one block while it is decoded; 0: automatic
    double fraction_of_cap = 0.5;      // automatic case: share of the nonzeros of chunk_size mean observation rows
    std::uint64_t bytes_per_nnz = 16;  // raw plus decoded bytes of one nonzero (decode_bytes_per_nnz)
    std::uint64_t n_obs = 0;           // observation rows of the matrix, for both formats
    std::uint64_t max_block_nnz = 0;   // hard limit, e.g. 2^31 - 1 for int32 block-local offsets; 0: none
};

// An automatic target never exceeds this many bytes (the default slab budget of dense matrices).
inline constexpr std::uint64_t kAutoTargetByteCap = std::uint64_t{256} * 1024 * 1024;

namespace detail {
inline void check_plan_options_(const BlockPlanOptions& opt) {
    if (opt.chunk_size == 0) throw std::invalid_argument("block planner: chunk_size must be >= 1");
    if (opt.bytes_per_nnz == 0) throw std::invalid_argument("block planner: bytes_per_nnz must be > 0");
    if (opt.target_bytes == 0 && !(std::isfinite(opt.fraction_of_cap) && opt.fraction_of_cap > 0.0)) {
        throw std::invalid_argument("block planner: fraction_of_cap must be finite and > 0 when target_bytes == 0");
    }
}
} // namespace detail

// Nonzeros a block aims for; 0: no target, blocks are chunk_size slices.
//   target_bytes > 0: max(1, target_bytes / bytes_per_nnz), not capped.
//   automatic, for a matrix with nonzeros and observation rows:
//       min(max(1, ceil(fraction_of_cap * chunk_size * total_nnz / n_obs)), kAutoTargetByteCap / bytes_per_nnz).
//   The mean is per observation row for both formats: an outer slice of a CSC file is a whole
//   feature column, whose nonzeros grow with the number of observations.
// Throws std::invalid_argument for chunk_size == 0, bytes_per_nnz == 0, and in the automatic case
// for a fraction_of_cap that is not finite and > 0.
inline std::uint64_t target_block_nnz(const BlockPlanOptions& opt, std::uint64_t total_nnz) {
    detail::check_plan_options_(opt);
    if (opt.target_bytes > 0) return std::max<std::uint64_t>(1, opt.target_bytes / opt.bytes_per_nnz);
    if (total_nnz == 0 || opt.n_obs == 0) return 0;
    const double mean_nnz_per_obs = static_cast<double>(total_nnz) / static_cast<double>(opt.n_obs);
    const double full_chunk_nnz = static_cast<double>(opt.chunk_size) * mean_nnz_per_obs;
    const double wanted = std::max(1.0, std::ceil(opt.fraction_of_cap * full_chunk_nnz));
    const double cap = static_cast<double>(kAutoTargetByteCap / opt.bytes_per_nnz);
    return static_cast<std::uint64_t>(std::min(wanted, cap));
}

// The blocks of a sparse matrix, in order.  indptr: n_outer + 1 non-decreasing offsets (unsigned
// 64-bit: std::uint64_t or unsigned long long).
//
// A block is the shortest run of slices whose nonzeros reach target_block_nnz(), with at most
// chunk_size slices and at least one; without a target it has chunk_size slices.  With
// max_block_nnz > 0 a block also stops before the slice that would take it above max_block_nnz
// nonzeros; a single slice above the limit is a block of its own, which the caller decodes with
// 64-bit offsets.
//
// The blocks cover [0, n_outer) exactly once, and their nonzeros [indptr[0], indptr[n_outer]).
// Throws std::invalid_argument for a null or decreasing indptr and for the options
// target_block_nnz() rejects.
template <class Offset>
std::vector<Block> plan_blocks(const Offset* indptr, std::uint64_t n_outer, const BlockPlanOptions& opt) {
    static_assert(std::is_integral_v<Offset> && std::is_unsigned_v<Offset> && sizeof(Offset) == 8,
                  "indptr holds unsigned 64-bit offsets");
    detail::check_plan_options_(opt);
    if (indptr == nullptr) throw std::invalid_argument("plan_blocks: null indptr");
    for (std::uint64_t q = 0; q < n_outer; ++q) {
        if (indptr[q + 1] < indptr[q]) throw std::invalid_argument("plan_blocks: indptr must be non-decreasing");
    }
    const std::uint64_t target = target_block_nnz(opt, indptr[n_outer] - indptr[0]);

    std::vector<Block> blocks;
    std::uint64_t start = 0;
    while (start < n_outer) {
        const std::uint64_t hard_end = opt.chunk_size < n_outer - start ? start + opt.chunk_size : n_outer;
        const std::uint64_t base = indptr[start];
        std::uint64_t end = hard_end;
        if (target != 0 && hard_end > start + 1) {
            // The first end whose run reaches the target.
            end = static_cast<std::uint64_t>(
                std::partition_point(indptr + start + 1, indptr + hard_end,
                                     [&](Offset offset) { return offset - base < target; }) -
                indptr);
        }
        if (opt.max_block_nnz != 0 && indptr[end] - base > opt.max_block_nnz) {
            // The last end whose run stays within the limit, or the first slice alone.
            const std::uint64_t above = static_cast<std::uint64_t>(
                std::partition_point(indptr + start + 1, indptr + end,
                                     [&](Offset offset) { return offset - base <= opt.max_block_nnz; }) -
                indptr);
            end = std::max(start + 1, above - 1);
        }
        blocks.push_back({start, end, base, static_cast<std::uint64_t>(indptr[end])});
        start = end;
    }
    return blocks;
}

template <class Offset>
std::vector<Block> plan_blocks(const std::vector<Offset>& indptr, const BlockPlanOptions& opt) {
    if (indptr.empty()) throw std::invalid_argument("plan_blocks: indptr must hold n_outer + 1 offsets");
    return plan_blocks(indptr.data(), static_cast<std::uint64_t>(indptr.size() - 1), opt);
}

// Bytes of one nonzero while a block is decoded: the raw read buffers at the file's widths, plus
// the decoded buffers of the arrays that cannot be decoded in place.  An array is decoded in
// place when its decoded width equals its width in the file, and then counts once.  Pass 0 for
// both widths of the values of an index-only read.
inline std::uint64_t decode_bytes_per_nnz(std::size_t file_value_bytes, std::size_t file_index_bytes,
                                          std::size_t decoded_value_bytes, std::size_t decoded_index_bytes) {
    const auto array_bytes = [](std::size_t file_bytes, std::size_t decoded_bytes) {
        return static_cast<std::uint64_t>(file_bytes == decoded_bytes ? file_bytes : file_bytes + decoded_bytes);
    };
    return array_bytes(file_value_bytes, decoded_value_bytes) + array_bytes(file_index_bytes, decoded_index_bytes);
}

// Rows per slab of a dense matrix: as many as fit byte_budget at n_cols * bytes_per_value bytes
// per row, at least one and at most chunk_size (one for a matrix without columns).  With
// align_rows > 0 (the height of an HDF5 chunk) that number is rounded down to a multiple of
// align_rows, but not below align_rows: slabs then start and end on chunk boundaries, and no
// chunk is read twice.
// Throws std::invalid_argument for chunk_size == 0 or bytes_per_value == 0.
inline std::uint64_t dense_slab_rows(std::uint64_t n_cols, std::uint64_t chunk_size, std::uint64_t bytes_per_value,
                                     std::uint64_t byte_budget, std::uint64_t align_rows) {
    if (chunk_size == 0) throw std::invalid_argument("dense_slab_rows: chunk_size must be >= 1");
    if (bytes_per_value == 0) throw std::invalid_argument("dense_slab_rows: bytes_per_value must be > 0");
    std::uint64_t rows_by_budget = 1;
    if (n_cols > 0) {
        const std::uint64_t max = std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t bytes_per_row = n_cols > max / bytes_per_value ? max : n_cols * bytes_per_value;
        rows_by_budget = std::max<std::uint64_t>(1, byte_budget / bytes_per_row);
    }
    std::uint64_t rows = std::min(chunk_size, rows_by_budget);
    if (align_rows > 0) rows = std::max(align_rows, rows - rows % align_rows);
    return rows;
}

// The slabs of a dense n_rows x n_cols matrix, in order: dense_slab_rows() rows each, the last one
// shorter.  nnz_begin and nnz_end count elements in row-major order.
// Throws std::invalid_argument as dense_slab_rows() does, and when n_rows * n_cols overflows.
inline std::vector<Block> plan_dense_slabs(std::uint64_t n_rows, std::uint64_t n_cols, std::uint64_t chunk_size,
                                           std::uint64_t bytes_per_value, std::uint64_t byte_budget,
                                           std::uint64_t align_rows) {
    const std::uint64_t rows = dense_slab_rows(n_cols, chunk_size, bytes_per_value, byte_budget, align_rows);
    if (n_cols > 0 && n_rows > std::numeric_limits<std::uint64_t>::max() / n_cols) {
        throw std::invalid_argument("plan_dense_slabs: n_rows * n_cols overflows");
    }
    std::vector<Block> slabs;
    for (std::uint64_t start = 0; start < n_rows;) {
        const std::uint64_t end = rows < n_rows - start ? start + rows : n_rows;
        slabs.push_back({start, end, start * n_cols, end * n_cols});
        start = end;
    }
    return slabs;
}

} // namespace actionet::backed

#endif //ACTIONET_IO_BACKED_H5AD_BLOCK_PLANNER_HPP
