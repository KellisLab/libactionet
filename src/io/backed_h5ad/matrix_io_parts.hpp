#ifndef ACTIONET_MATRIX_IO_PARTS_HPP
#define ACTIONET_MATRIX_IO_PARTS_HPP

// Private: what the files behind io/backed_h5ad/h5ad_matrix_io.hpp share.
//
//   matrix_open.cpp       opens a matrix and describes its datasets, layouts and filters
//   transfer_parts.cpp    creates, writes and finishes destinations; reads indices
//   matrix_subset.cpp     selected rows and columns: the loop of every subset
//   matrix_copy.cpp       whole matrices, as they are stored where that is possible
//   matrix_transform.cpp  scaled and log-transformed values
//   h5ad_matrix_io.cpp    the public functions: checks, files, dispatch
//
// Guarded sections (io/h5_guard.hpp) in these files:
// - every helper that is a sequence of HDF5 calls takes a guard for its whole
//   body (attributes, shapes, layouts, filters, creation of groups and
//   datasets, one read, one write);
// - the transfer functions take one guard for the setup of the destination,
//   one per read and per write (inside the helpers), one for the flush, and
//   one for the inventory of the result.  Planning, packing, the transform,
//   every conversion of values and the cancellation points are between guards,
//   never inside one;
// - copy_chunks, which moves stored chunks and nothing else, takes one guard for
//   at most 64 chunks of at most 32 MB in all, or for one larger chunk: HDF5
//   calls only, and no allocation;
// - fsync and the pacing of the writeback run outside (flush_and_fsync_file,
//   WritebackPacer).
//
// H5T_NATIVE_* arguments are macros that call H5open before the guard of the
// function they are passed to.  That is harmless: HDF5 is initialized by then,
// since every file is opened in a guarded section, and H5open only checks that.
//
// Threads: the value loops run on the team of the process (for_blocks,
// for_value_blocks).  Everything else runs on the calling thread.
//
// Cancellation: the transfers have a cancellation point before every read.
//
// Files that are not in the page cache: before a transfer reads a batch it asks the system for
// the next one (read_hints.hpp), so the disk works while the batch is read, packed and written.

#include "io/backed_h5ad/h5ad_matrix_io.hpp"

#include "_h5_utils.hpp"
#include "block_decode.hpp"
#include "chunk_reader.hpp"
#include "persist_blocks.hpp"
#include "read_hints.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace actionet::detail::h5ad_io {

using actionet::detail::h5::check_h5;
using actionet::detail::h5::dataset_shape;
using actionet::detail::h5::flush_and_fsync_file;
using actionet::detail::h5::for_blocks;
using actionet::detail::h5::for_value_blocks;
using actionet::detail::h5::kTransformBatchBytes;
using actionet::detail::h5::kValueBlock;
using actionet::detail::h5::narrow_like_hdf5;
using actionet::detail::h5::OpenMatrix;
using actionet::detail::h5::read_1d_slice_raw;
using actionet::detail::h5::read_2d_rows_raw;
using actionet::detail::h5::read_integer_1d;
using actionet::detail::h5::ReadHints;
using actionet::detail::h5::WritebackPacer;
using actionet::backed::BlockBuffer;
using actionet::backed::detail::reserve_buffer;
using actionet::h5::H5Guard;
using actionet::detail::h5::open_matrix;
using Clock = std::chrono::steady_clock;

using H5File = actionet::detail::h5::File;
using H5Group = actionet::detail::h5::Group;
using H5Dataset = actionet::detail::h5::Dataset;
using H5Space = actionet::detail::h5::Space;
using H5Type = actionet::detail::h5::Type;
using H5Attr = actionet::detail::h5::Attribute;
using H5Property = actionet::detail::h5::Property;

inline double elapsed_seconds(Clock::time_point started) {
    return std::chrono::duration<double>(Clock::now() - started).count();
}

// ---------------------------------------------------------------------------
// Opening and describing (matrix_open.cpp)
// ---------------------------------------------------------------------------

struct DatasetLayout {
    bool chunked = false;
    bool filtered = false;
    std::vector<hsize_t> chunks;
};

struct InspectedFilter {
    H5Z_filter_t id = H5Z_FILTER_ERROR;
    unsigned int flags = 0;
    std::string name;
    std::vector<unsigned int> client_data;
    unsigned int config = 0;
};

std::string normalize_h5_path(const std::string& path);

std::uint64_t checked_product(hsize_t a, hsize_t b, const char* context);

DatasetLayout inspect_layout(hid_t dataset);

InspectedFilter inspect_filter(hid_t dcpl, unsigned int index);

actionet::h5ad::DatasetInfo inspect_dataset_info(
    hid_t dataset,
    const std::string& name);

void append_dataset_info(actionet::h5ad::MatrixInfo& matrix,
                         actionet::h5ad::DatasetInfo dataset);

H5Property dataset_dcpl(hid_t source_dataset,
                        const std::vector<hsize_t>& output_dims,
                        bool extendable,
                        actionet::h5ad::LayoutPolicy policy);

// The largest dimensions of an output of `dims` that can grow where `source_dataset` can:
// H5S_UNLIMITED on the axes on which the source has no limit, else `dims`. AnnData creates
// the arrays of sparse matrices so, and appends to them; their outputs keep that.
std::vector<hsize_t> max_dims_like(hid_t source_dataset, const std::vector<hsize_t>& dims);

H5Dataset open_dataset(hid_t parent, const char* name);

// ---------------------------------------------------------------------------
// Parts of the transfers (transfer_parts.cpp)
// ---------------------------------------------------------------------------

// The memory type for stored indices: the stored class and sign, with 32 or 64 bits.
enum class IndexMemory { Int32, UInt32, Int64, UInt64 };

// A sparse matrix that is being written. Its datasets stay open until finish_destination():
// closing one writes its compressed chunks, and a failure of that would be lost.
struct SparseDestination {
    H5Group parent;
    H5Group group;
    H5Dataset data;
    H5Dataset indices;
    H5Dataset indptr;
};

std::uint64_t checked_bytes(std::uint64_t count, std::size_t item_size);

// A dataset of `initial_size` values with the layout of `source_dataset`. Unlimited if it is
// `extendable` (it grows as it is written) or if the source is (max_dims_like).
H5Dataset create_1d_dataset(
    hid_t parent,
    const char* name,
    hid_t file_type,
    hid_t source_dataset,
    std::uint64_t initial_size,
    bool extendable,
    actionet::h5ad::LayoutPolicy policy,
    bool written_in_chunks = false);

// Reopen a chunked 1-D dataset of the source for reads of large pieces.  It has to
// be closed first: HDF5 keeps the cache of an open dataset, whatever a second open
// asks for.
void reopen_for_chunk_reads(const OpenMatrix& source, const char* name, H5Dataset& dataset);

// Elements (rows of a dense matrix) of one batch of a transform that writes
// `dataset`: as many as fit kTransformBatchBytes, in whole chunks if at least one
// fits.  A larger chunk that is filtered gets a batch of its own if it fits
// `max_bytes`: every batch that touches a part of it would decompress and
// compress all of it.
std::uint64_t transform_batch(hid_t dataset, std::size_t max_bytes, std::size_t bytes_per_element,
                              std::uint64_t max_elements = std::numeric_limits<std::uint64_t>::max());

// The end of every writer, with all written datasets still open: hands what HDF5
// holds to the system and that to the disk, while the transfer owns the file. A
// write that failed is thrown here. The caller still syncs the closed file
// before it publishes it.
void finish_destination(hid_t destination_file, actionet::h5ad::TransferStats& stats);

IndexMemory index_memory(hid_t dataset);

std::size_t index_memory_size(IndexMemory memory);

// Read indices as they are, into `buffer`.
void read_index_batch(hid_t dataset, IndexMemory memory, std::uint64_t start, std::uint64_t count, void* buffer);

void write_1d(hid_t dataset, hid_t mem_type,
              std::uint64_t offset, std::uint64_t count,
              const void* source, bool extendable);

void write_dense_rows(hid_t dataset, hid_t mem_type,
                      std::uint64_t output_row_start,
                      std::uint64_t row_count,
                      std::uint64_t cols,
                      const void* source);

// The group and its attributes, in place of what is at `path`.
SparseDestination create_sparse_destination(hid_t file, const std::string& path, bool is_csr,
                                            std::uint64_t rows, std::uint64_t cols);

// Bytes per value in the file.
std::size_t stored_width(hid_t dataset);

bool fits_int32(std::uint64_t value);

// A dense matrix of `type`, in place of what is at `path`: one guarded section. Unlimited on
// the axes on which `source_dataset` is.
H5Dataset create_dense_destination(hid_t file, const std::string& path, hid_t type, hid_t source_dataset,
                                   std::uint64_t rows, std::uint64_t cols, actionet::h5ad::LayoutPolicy policy);

// Create and write the offsets of the slices, with 32 bits if they fit: one guarded section.
// Unlimited if the source's are.
void write_indptr(const OpenMatrix& source, const std::vector<long long>& offsets,
                  actionet::h5ad::LayoutPolicy policy, SparseDestination& destination,
                  actionet::h5ad::TransferStats& stats);

// The inventory of a matrix that was written, from its datasets: one guarded section.
void describe_destination(const std::vector<std::pair<const char*, hid_t>>& datasets,
                          std::uint64_t rows, std::uint64_t cols, std::uint64_t nnz,
                          actionet::h5ad::TransferStats& stats);

void describe_destination(const SparseDestination& destination, std::uint64_t rows, std::uint64_t cols,
                          std::uint64_t nnz, actionet::h5ad::TransferStats& stats);

// The types of indices that are written: in memory, and in the file.
template <class Out>
hid_t native_index_type() {
    return sizeof(Out) == sizeof(std::int32_t) ? H5T_NATIVE_INT32 : H5T_NATIVE_INT64;
}

template <class Out>
hid_t stored_index_type() {
    return sizeof(Out) == sizeof(std::int32_t) ? H5T_STD_I32LE : H5T_STD_I64LE;
}

template <class Out>
constexpr IndexMemory index_memory_of() {
    return sizeof(Out) == sizeof(std::int32_t) ? IndexMemory::Int32 : IndexMemory::Int64;
}

// f(const T*) with the indices of a batch.
template <class F>
void visit_index_batch(IndexMemory memory, const void* buffer, F&& f) {
    switch (memory) {
        case IndexMemory::Int32: f(static_cast<const std::int32_t*>(buffer)); return;
        case IndexMemory::UInt32: f(static_cast<const std::uint32_t*>(buffer)); return;
        case IndexMemory::Int64: f(static_cast<const std::int64_t*>(buffer)); return;
        case IndexMemory::UInt64: f(static_cast<const std::uint64_t*>(buffer)); return;
    }
}

constexpr char kIndexOutside[] = "H5AD sparse index exceeds minor-axis bounds";

// What is wrong with some indices, found on the team and thrown after the loop.
struct IndexFaults {
    std::atomic<bool> negative{false};
    std::atomic<bool> outside{false};

    // Looks for negative indices and, if `extent` is given, for indices that are not below
    // it. Returns whether there are none.
    template <class Index>
    bool check(const Index* indices, std::uint64_t count, const std::uint64_t* extent) {
        if (count == 0) {
            return true;
        }
        Index lowest = indices[0];
        Index highest = indices[0];
        for (std::uint64_t i = 1; i < count; ++i) {
            lowest = std::min(lowest, indices[i]);
            highest = std::max(highest, indices[i]);
        }
        bool good = true;
        if constexpr (std::is_signed_v<Index>) {
            if (lowest < 0) {
                negative.store(true, std::memory_order_relaxed);
                good = false;
            }
        }
        if (extent != nullptr && highest >= Index{0} && static_cast<std::uint64_t>(highest) >= *extent) {
            outside.store(true, std::memory_order_relaxed);
            good = false;
        }
        return good;
    }

    // A negative index is reported first, whatever the order.
    void raise(const char* outside_message) const {
        if (negative.load()) {
            throw std::runtime_error("Sparse indices contain a negative value");
        }
        if (outside.load()) {
            throw std::runtime_error(outside_message);
        }
    }
};

// Copy indices as `Out`. One beyond that type becomes its largest value, as in a conversion
// by HDF5. The callers check every index of a conversion first, and throw for such a one.
template <class Out, class Index>
void copy_indices(Out* to, const Index* from, std::uint64_t count) {
    constexpr auto kMax = static_cast<std::uint64_t>(std::numeric_limits<Out>::max());
    if constexpr (std::is_same_v<Out, Index>) {
        std::memcpy(to, from, static_cast<std::size_t>(count) * sizeof(Out));
    } else if constexpr (static_cast<std::uint64_t>(std::numeric_limits<Index>::max()) > kMax) {
        for (std::uint64_t i = 0; i < count; ++i) to[i] = static_cast<Out>(std::min(from[i], static_cast<Index>(kMax)));
    } else {
        for (std::uint64_t i = 0; i < count; ++i) to[i] = static_cast<Out>(from[i]);
    }
}

// ---------------------------------------------------------------------------
// Copies (matrix_copy.cpp)
// ---------------------------------------------------------------------------

// Copy `count` values or rows in batches: read(start, n), then write(start, n, pack(n)),
// where pack returns the values to write. `hints` are those of the dataset that is read.
template <class Read, class Pack, class Write>
void copy_ranges(std::uint64_t count, std::uint64_t batch, std::size_t source_width, std::size_t output_width,
                 ReadHints hints, WritebackPacer& writeback, actionet::h5ad::TransferStats& stats,
                 Read&& read, Pack&& pack, Write&& write) {
    for (std::uint64_t start = 0; start < count; start += batch) {
        actionet::cancellation_point();
        const std::uint64_t n = std::min(batch, count - start);
        const auto read_started = Clock::now();
        if (start == 0) hints.will_read(0, n);
        hints.will_read(start + n, batch);
        read(start, n);
        const auto pack_started = Clock::now();
        const void* values = pack(n);
        const auto write_started = Clock::now();
        write(start, n, values);
        const auto writeback_started = Clock::now();
        writeback.wrote(checked_bytes(n, output_width));
        stats.source_read_seconds += std::chrono::duration<double>(pack_started - read_started).count();
        stats.packing_seconds += std::chrono::duration<double>(write_started - pack_started).count();
        stats.destination_write_seconds += std::chrono::duration<double>(writeback_started - write_started).count();
        stats.destination_fsync_seconds += elapsed_seconds(writeback_started);
        stats.source_bytes_read += checked_bytes(n, source_width);
        ++stats.hdf5_read_calls;
        ++stats.hdf5_write_calls;
    }
}

// Copy all indices of a matrix as `Out`. With `check` a negative one is an error, and with
// `extent` also one that is not below it. Indices of another width or sign are converted, and
// always checked: without `extent`, one that `Out` cannot hold is an error too. `extent`, if
// given, fits `Out`.
template <class Out>
void copy_all_indices(OpenMatrix& source, hid_t destination, bool check, const std::uint64_t* extent,
                      std::size_t max_bytes, WritebackPacer& writeback, actionet::h5ad::TransferStats& stats) {
    const IndexMemory stored = index_memory(source.indices.get());
    const std::size_t width = index_memory_size(stored);
    const bool converted = stored != index_memory_of<Out>();
    const std::uint64_t beyond = static_cast<std::uint64_t>(std::numeric_limits<Out>::max()) + 1;
    const std::uint64_t* limit = extent != nullptr || !converted ? extent : &beyond;
    reopen_for_chunk_reads(source, "indices", source.indices);
    const std::uint64_t batch = transform_batch(destination, max_bytes, width + (converted ? sizeof(Out) : 0));
    const std::uint64_t reserved = std::min(batch, source.info.nnz);
    const actionet::ExecutionPolicy team;
    BlockBuffer buffer;
    BlockBuffer output_buffer;
    void* indices = reserve_buffer(buffer, static_cast<std::size_t>(checked_bytes(reserved, width)));
    auto* output = static_cast<Out*>(
        converted ? reserve_buffer(output_buffer, static_cast<std::size_t>(checked_bytes(reserved, sizeof(Out)))) : indices);
    copy_ranges(source.info.nnz, batch, source.info.indices_item_size, sizeof(Out),
        ReadHints(source.indices.get()), writeback, stats,
        [&](std::uint64_t start, std::uint64_t n) {
            read_index_batch(source.indices.get(), stored, start, n, indices);
        },
        [&](std::uint64_t n) {
            IndexFaults faults;
            if (check || converted) {
                visit_index_batch(stored, indices, [&](const auto* from) {
                    for_value_blocks(n, team, [&](std::uint64_t begin, std::uint64_t end) {
                        if (!faults.check(from + begin, end - begin, limit)) return;
                        if (converted) copy_indices(output + begin, from + begin, end - begin);
                    });
                });
            }
            faults.raise(kIndexOutside);
            return output;
        },
        [&](std::uint64_t start, std::uint64_t n, const void* values) {
            write_1d(destination, native_index_type<Out>(), start, n, values, false);
        });
    stats.peak_buffer_bytes = std::max<std::uint64_t>(stats.peak_buffer_bytes, buffer.capacity() + output_buffer.capacity());
}

// The path of a matrix in the destination file whose indices the output can share, checked:
// it has the shape and the number of values of the source and, unless it is known to be an
// exact copy, the same indptr and indices.
std::string checked_structure_path(OpenMatrix& source, hid_t destination_file, const std::string& destination_path,
                                   const std::string& structure_path, bool is_exact_copy, std::size_t max_bytes);

// Give the output the indices of the matrix at `structure_path`. Its indptr stays its own:
// a structural rewrite of either matrix must not change the other one.
void link_indices(hid_t file, const std::string& structure_path, SparseDestination& destination);

actionet::h5ad::TransferStats copy_compressed(
    OpenMatrix& source,
    hid_t destination_file,
    const std::string& destination_path,
    const actionet::h5ad::TransferOptions& options,
    const std::optional<std::string>& structure_path,
    bool structure_is_exact_copy);

// Copy a dense matrix as it is stored. False, with nothing done, if a conversion is needed.
bool copy_dense(const OpenMatrix& source, hid_t destination_file, const std::string& destination_path,
                const actionet::h5ad::TransferOptions& options, actionet::h5ad::TransferStats& stats);

// ---------------------------------------------------------------------------
// Transfers (matrix_subset.cpp)
// ---------------------------------------------------------------------------

// Write the selected slices of a compressed matrix, with the selected indices of the other axis.
actionet::h5ad::TransferStats subset_compressed(
    OpenMatrix& source,
    hid_t destination_file,
    const std::string& destination_path,
    const std::vector<std::uint64_t>& majors,
    const std::vector<std::uint64_t>& minors,
    const actionet::h5ad::TransferOptions& options);

// Write the selected rows and columns of a dense matrix: the loop of transfer_compressed with
// rows in place of values. The place of a row in the output is known before it is read, so a
// batch is packed span by span, and rows of one row of chunks are always read together.
actionet::h5ad::TransferStats subset_dense(
    const OpenMatrix& source,
    hid_t destination_file,
    const std::string& destination_path,
    const std::vector<std::uint64_t>& rows,
    const std::vector<std::uint64_t>& cols,
    const actionet::h5ad::TransferOptions& options);

// ---------------------------------------------------------------------------
// Transforms (matrix_transform.cpp)
// ---------------------------------------------------------------------------

actionet::h5ad::TransferStats transform_dense(
    const OpenMatrix& source,
    hid_t destination_file,
    const std::string& destination_path,
    const actionet::h5ad::TransformOptions& options);

actionet::h5ad::TransferStats transform_compressed(
    OpenMatrix& source,
    hid_t destination_file,
    const std::string& destination_path,
    const actionet::h5ad::TransformOptions& options);

} // namespace actionet::detail::h5ad_io

#endif // ACTIONET_MATRIX_IO_PARTS_HPP
