#include "matrix_io_parts.hpp"

namespace actionet::detail::h5ad_io {

namespace {

// ---------------------------------------------------------------------------
// Copies of whole matrices
// ---------------------------------------------------------------------------

// One guarded section copies at most this many chunks, of at most kCopySectionBytes in all,
// or one larger chunk.
// With small chunks a section of 32 MB would hold thousands of calls, and keep other HDF5
// users and Ctrl-C waiting for as long as a cold disk needs for them.
constexpr std::uint64_t kCopySectionChunks = 64;
// Chunks of about this many bytes are asked for at once, and handed to the pacer at once.
constexpr std::uint64_t kCopySectionBytes = std::uint64_t{32} << 20;

std::uint64_t chunk_count(const std::vector<hsize_t>& dims, const std::vector<hsize_t>& chunks) {
    std::uint64_t count = 1;
    for (std::size_t axis = 0; axis < dims.size(); ++axis) {
        count *= dims[axis] / chunks[axis] + (dims[axis] % chunks[axis] != 0);
    }
    return count;
}

// Whether a copy of `dataset` with this type and policy stores the same bytes: the same
// chunks behind the same filters, or no chunks at all.
bool keeps_stored_bytes(hid_t dataset, hid_t file_type, actionet::h5ad::LayoutPolicy policy) {
    const H5Guard guard;
    H5Type type(H5Dget_type(dataset));
    check_h5(static_cast<bool>(type), "Failed to inspect HDF5 dataset type");
    if (H5Tequal(type.get(), file_type) <= 0) {
        return false;
    }
    const DatasetLayout layout = inspect_layout(dataset);
    if (!layout.chunked) {
        return true;
    }
    const auto dims = dataset_shape(dataset);
    const auto rank = static_cast<int>(dims.size());
    H5Property source(H5Dget_create_plist(dataset));
    H5Space space(H5Dget_space(dataset));
    // As the copy is created: unlimited where the source is.
    const H5Property copy = dataset_dcpl(dataset, dims, max_dims_like(dataset, dims) != dims, policy);
    check_h5(static_cast<bool>(source) && static_cast<bool>(space), "Failed to inspect HDF5 dataset properties");
    std::vector<hsize_t> chunks(dims.size(), 0);
    unsigned int source_edges = 0;
    unsigned int copy_edges = 0;
    const int filters = H5Pget_nfilters(source.get());
    check_h5(H5Pget_chunk(copy.get(), rank, chunks.data()) == rank &&
                 H5Pget_chunk_opts(source.get(), &source_edges) >= 0 &&
                 H5Pget_chunk_opts(copy.get(), &copy_edges) >= 0 && filters >= 0,
             "Failed to inspect HDF5 chunks");
    if (chunks != layout.chunks || source_edges != copy_edges || H5Pget_nfilters(copy.get()) != filters) {
        return false;
    }
    for (int index = 0; index < filters; ++index) {
        const auto a = inspect_filter(source.get(), static_cast<unsigned int>(index));
        const auto b = inspect_filter(copy.get(), static_cast<unsigned int>(index));
        // Scale-offset is never copied as stored. H5Dcreate2 sets its parameters from the fill
        // value of the copy, which is not that of the source, and its chunks decode with them.
        if (a.id != b.id || a.client_data != b.client_data || a.id == H5Z_FILTER_SCALEOFFSET) {
            return false;
        }
    }
    // A chunk that was never written reads as the fill value, which can differ.
    hsize_t stored = 0;
    check_h5(H5Dget_num_chunks(dataset, space.get(), &stored) >= 0, "Failed to count HDF5 chunks");
    return stored == chunk_count(dims, chunks);
}

// Copy every chunk as it is stored, with its filter mask. All of them must be allocated.
//
// A guarded section copies at most kCopySectionChunks chunks and makes HDF5 calls only. The
// buffer has room for one chunk before the first section. A chunk whose stored bytes do not
// fit it ends its section, and the buffer grows between two sections.
void copy_chunks(hid_t source, hid_t destination, std::size_t width, WritebackPacer& writeback,
                 actionet::h5ad::TransferStats& stats) {
    const auto dims = dataset_shape(source);
    const auto chunks = inspect_layout(source).chunks;
    const std::uint64_t count = chunk_count(dims, chunks);
    if (count == 0) {
        return;
    }
    std::uint64_t chunk_bytes = width;
    for (const auto length : chunks) {
        chunk_bytes = checked_bytes(chunk_bytes, static_cast<std::size_t>(length));
    }
    // Chunks of about kCopySectionBytes, and those of one section.
    const std::uint64_t window = std::max<std::uint64_t>(1, kCopySectionBytes / std::max<std::uint64_t>(1, chunk_bytes));
    const std::uint64_t per_section = std::min(window, kCopySectionChunks);
    // Of a dense matrix, windows begin and end within a row of chunks.
    const std::uint64_t per_row = count / (dims[0] / chunks[0] + (dims[0] % chunks[0] != 0));
    auto ask = [&, hints = ReadHints(source)](std::uint64_t first) mutable {
        const std::uint64_t begin = first / per_row;
        const std::uint64_t end = (first + window - 1) / per_row + 1;
        hints.will_read(begin * chunks[0], (end - begin) * chunks[0]);
    };
    std::vector<hsize_t> offset(dims.size(), 0);
    BlockBuffer buffer;
    reserve_buffer(buffer, static_cast<std::size_t>(chunk_bytes));
    std::uint64_t asked = 0;    // the chunks before it are asked for
    std::uint64_t unpaced = 0;  // bytes written that the pacer has not seen
    for (std::uint64_t next = 0; next < count;) {
        actionet::cancellation_point();
        // The window after the current one is asked for when the copy enters the current one.
        const auto ask_started = Clock::now();
        for (; asked < count && asked <= next + window; asked += window) ask(asked);
        stats.source_read_seconds += elapsed_seconds(ask_started);
        std::uint64_t copied = 0;
        hsize_t larger = 0;  // the stored bytes of a chunk that does not fit the buffer
        {
            const H5Guard guard;
            for (const std::uint64_t end = std::min(count, next + per_section); next < end; ++next) {
                // Not H5Dget_chunk_info_by_coord: it walks through all chunks before this one.
                hsize_t bytes = 0;
                check_h5(H5Dget_chunk_storage_size(source, offset.data(), &bytes) >= 0 && bytes > 0,
                         "Failed to find a source HDF5 chunk");
                if (bytes > buffer.capacity()) {
                    larger = bytes;
                    break;
                }
                std::uint32_t filter_mask = 0;
                const auto read_started = Clock::now();
#if H5_VERSION_GE(2, 0, 0)
                // Set to the stored size of the chunk, which was read only if it fits.
                std::size_t room = buffer.capacity();
                const herr_t status = H5Dread_chunk2(source, H5P_DEFAULT, offset.data(), &filter_mask, buffer.data(), &room);
                check_h5(status >= 0 && room == bytes, "Failed to read a source HDF5 chunk");
#else
                const herr_t status = H5Dread_chunk(source, H5P_DEFAULT, offset.data(), &filter_mask, buffer.data());
                check_h5(status >= 0, "Failed to read a source HDF5 chunk");
#endif
                const auto write_started = Clock::now();
                stats.source_read_seconds += std::chrono::duration<double>(write_started - read_started).count();
                check_h5(H5Dwrite_chunk(destination, H5P_DEFAULT, filter_mask, offset.data(),
                                        static_cast<std::size_t>(bytes), buffer.data()) >= 0,
                         "Failed to write a destination HDF5 chunk");
                stats.destination_write_seconds += elapsed_seconds(write_started);
                ++stats.hdf5_read_calls;
                ++stats.hdf5_write_calls;
                copied += bytes;
                for (std::size_t axis = dims.size(); axis-- > 0;) {
                    offset[axis] += chunks[axis];
                    if (offset[axis] < dims[axis]) break;
                    offset[axis] = 0;
                }
            }
        }
        if (larger > 0) {
            reserve_buffer(buffer, static_cast<std::size_t>(larger));
        }
        stats.bytes_copied_raw += copied;
        unpaced += copied;
        if (unpaced >= kCopySectionBytes || next == count) {
            const auto writeback_started = Clock::now();
            writeback.wrote(unpaced);
            unpaced = 0;
            stats.destination_fsync_seconds += elapsed_seconds(writeback_started);
        }
    }
    stats.peak_buffer_bytes = std::max<std::uint64_t>(stats.peak_buffer_bytes, buffer.capacity());
}

// Copy the values of a dataset without a conversion of their type. `cols`: of a dense
// matrix, whose rows are then copied, or 0.
void copy_values(hid_t source, hid_t destination, std::uint64_t cols, std::size_t max_bytes,
                 WritebackPacer& writeback, actionet::h5ad::TransferStats& stats) {
    H5Type type;
    {
        const H5Guard guard;
        type.reset(H5Dget_type(source));
        check_h5(static_cast<bool>(type), "Failed to inspect HDF5 dataset type");
    }
    const auto width = static_cast<std::size_t>(checked_bytes(cols > 0 ? cols : 1, stored_width(source)));
    const std::uint64_t batch = transform_batch(destination, max_bytes, width);
    const std::uint64_t count = dataset_shape(source)[0];
    BlockBuffer buffer;
    void* values = reserve_buffer(buffer, static_cast<std::size_t>(checked_bytes(std::min(batch, count), width)));
    copy_ranges(count, batch, width, width, ReadHints(source), writeback, stats,
        [&](std::uint64_t start, std::uint64_t n) {
            if (cols > 0) {
                read_2d_rows_raw(source, type.get(), start, n, cols, values, "Failed to read dense source rows");
            } else {
                read_1d_slice_raw(source, type.get(), start, n, values, "Failed to read HDF5 dataset span");
            }
        },
        [&](std::uint64_t) { return values; },
        [&](std::uint64_t start, std::uint64_t n, const void* packed) {
            if (cols > 0) {
                write_dense_rows(destination, type.get(), start, n, cols, packed);
            } else {
                write_1d(destination, type.get(), start, n, packed, false);
            }
        });
    stats.peak_buffer_bytes = std::max<std::uint64_t>(stats.peak_buffer_bytes, buffer.capacity());
}

// Copy a dataset whose copy keeps the stored bytes.
void copy_stored(hid_t source, hid_t destination, std::uint64_t cols, std::size_t max_bytes,
                 WritebackPacer& writeback, actionet::h5ad::TransferStats& stats) {
    std::uint64_t bytes = stored_width(source);
    for (const auto length : dataset_shape(source)) {
        bytes = checked_bytes(bytes, static_cast<std::size_t>(length));
    }
    if (inspect_layout(source).chunked) {
        copy_chunks(source, destination, stored_width(source), writeback, stats);
        stats.source_bytes_read += bytes;
    } else if (bytes > 0) {
        copy_values(source, destination, cols, max_bytes, writeback, stats);
        stats.bytes_copied_raw += bytes;
    }
}

} // namespace

std::string checked_structure_path(OpenMatrix& source, hid_t destination_file, const std::string& destination_path,
                                   const std::string& structure_path, bool is_exact_copy, std::size_t max_bytes) {
    const std::string path = normalize_h5_path(structure_path);
    if (path == normalize_h5_path(destination_path)) {
        throw std::invalid_argument("The sparse structure path must differ from the destination");
    }
    const OpenMatrix structure = open_matrix(destination_file, path, true);
    if (structure.info.encoding != source.info.encoding || structure.info.rows != source.info.rows ||
        structure.info.cols != source.info.cols || structure.info.nnz != source.info.nnz) {
        throw std::invalid_argument("The hard-link source has an incompatible sparse structure");
    }
    if (is_exact_copy) {
        return path;
    }
    if (structure.indptr_values != source.indptr_values) {
        throw std::invalid_argument("The hard-link source has different indptr values");
    }
    const IndexMemory stored = index_memory(source.indices.get());
    const IndexMemory memory = stored == index_memory(structure.indices.get()) ? stored : IndexMemory::Int64;
    const std::size_t width = index_memory_size(memory);
    const std::uint64_t batch = std::max<std::uint64_t>(1, std::min(max_bytes, kTransformBatchBytes) / (2 * width));
    const actionet::ExecutionPolicy team;
    BlockBuffer buffers[2];
    ReadHints hints[] = {ReadHints(source.indices.get()), ReadHints(structure.indices.get())};
    for (std::uint64_t start = 0; start < source.info.nnz; start += batch) {
        actionet::cancellation_point();
        const std::uint64_t count = std::min(batch, source.info.nnz - start);
        for (ReadHints& each : hints) {
            if (start == 0) each.will_read(0, count);
            each.will_read(start + count, batch);
        }
        const auto bytes = static_cast<std::size_t>(checked_bytes(count, width));
        auto* expected = static_cast<unsigned char*>(reserve_buffer(buffers[0], bytes));
        auto* found = static_cast<unsigned char*>(reserve_buffer(buffers[1], bytes));
        read_index_batch(source.indices.get(), memory, start, count, expected);
        read_index_batch(structure.indices.get(), memory, start, count, found);
        std::atomic<bool> differs{false};
        for_value_blocks(count, team, [&](std::uint64_t begin, std::uint64_t end) {
            if (std::memcmp(expected + begin * width, found + begin * width, (end - begin) * width) != 0) {
                differs.store(true, std::memory_order_relaxed);
            }
        });
        if (differs.load()) {
            throw std::invalid_argument("The hard-link source has different indices");
        }
    }
    return path;
}

void link_indices(hid_t file, const std::string& structure_path, SparseDestination& destination) {
    const H5Guard guard;
    check_h5(H5Lcreate_hard(file, (structure_path + "/indices").c_str(), destination.group.get(), "indices",
                            H5P_DEFAULT, H5P_DEFAULT) >= 0,
             "Failed to hard-link sparse indices");
    destination.indices = open_dataset(destination.group.get(), "indices");
}

actionet::h5ad::TransferStats copy_compressed(
    OpenMatrix& source,
    hid_t destination_file,
    const std::string& destination_path,
    const actionet::h5ad::TransferOptions& options,
    const std::optional<std::string>& structure_path,
    bool structure_is_exact_copy) {
    const bool is_csr = source.info.encoding == actionet::h5ad::MatrixEncoding::CSR;
    const std::uint64_t minor_size = is_csr ? source.info.cols : source.info.rows;
    const std::uint64_t nnz = source.info.nnz;
    std::string shared;
    if (structure_path) {
        shared = checked_structure_path(source, destination_file, destination_path, *structure_path,
                                        structure_is_exact_copy, options.max_buffer_bytes);
    }

    actionet::h5ad::TransferStats stats;
    stats.source = source.info;
    SparseDestination destination = create_sparse_destination(
        destination_file, destination_path, is_csr, source.info.rows, source.info.cols);
    WritebackPacer writeback(destination_file);
    // Creates the copy of one dataset. A conversion writes whole chunks.
    const auto create = [&](const char* name, hid_t type, hid_t dataset, bool stored) {
        return create_1d_dataset(destination.group.get(), name, type, dataset, nnz, false, options.layout_policy, !stored);
    };

    H5Type value_type;
    {
        const H5Guard guard;
        value_type.reset(H5Dget_type(source.data.get()));
    }
    const bool stored_values = keeps_stored_bytes(source.data.get(), value_type.get(), options.layout_policy);
    destination.data = create("data", value_type.get(), source.data.get(), stored_values);
    if (stored_values) {
        copy_stored(source.data.get(), destination.data.get(), 0, options.max_buffer_bytes, writeback, stats);
    } else {
        reopen_for_chunk_reads(source, "data", source.data);
        copy_values(source.data.get(), destination.data.get(), 0, options.max_buffer_bytes, writeback, stats);
        stats.bytes_decoded += checked_bytes(nnz, source.info.data_item_size);
    }

    if (structure_path) {
        link_indices(destination_file, shared, destination);
    } else {
        const bool narrow = fits_int32(minor_size);
        const hid_t index_type = narrow ? stored_index_type<std::int32_t>() : stored_index_type<std::int64_t>();
        const bool stored_indices = keeps_stored_bytes(source.indices.get(), index_type, options.layout_policy);
        destination.indices = create("indices", index_type, source.indices.get(), stored_indices);
        if (stored_indices) {
            copy_stored(source.indices.get(), destination.indices.get(), 0, options.max_buffer_bytes, writeback, stats);
        } else {
            // As in transfer_compressed, indices that keep their width and sign are not checked.
            // Those of another sign are converted, which checks them.
            const bool check = source.info.indices_item_size != stored_width(destination.indices.get());
            const auto copy = narrow ? copy_all_indices<std::int32_t> : copy_all_indices<std::int64_t>;
            copy(source, destination.indices.get(), check, &minor_size, options.max_buffer_bytes, writeback, stats);
            stats.bytes_decoded += checked_bytes(nnz, source.info.indices_item_size);
        }
    }
    write_indptr(source, std::vector<long long>(source.indptr_values.begin(), source.indptr_values.end()),
                 options.layout_policy, destination, stats);
    finish_destination(destination_file, stats);

    describe_destination(destination, source.info.rows, source.info.cols, nnz, stats);
    stats.selected_source_bytes = stats.source_bytes_read;
    stats.span_count = stats.hdf5_read_calls;
    const auto& written = stats.destination;
    stats.destination_bytes_written =
        checked_bytes(nnz, written.data_item_size + (structure_path ? 0 : written.indices_item_size)) +
        checked_bytes(source.indptr_values.size(), written.indptr_item_size);
    return stats;
}

bool copy_dense(const OpenMatrix& source, hid_t destination_file, const std::string& destination_path,
                const actionet::h5ad::TransferOptions& options, actionet::h5ad::TransferStats& stats) {
    H5Type value_type;
    {
        const H5Guard guard;
        value_type.reset(H5Dget_type(source.object.get()));
    }
    if (!keeps_stored_bytes(source.object.get(), value_type.get(), options.layout_policy)) {
        return false;
    }
    stats.source = source.info;
    const H5Dataset destination = create_dense_destination(
        destination_file, destination_path, value_type.get(), source.object.get(),
        source.info.rows, source.info.cols, options.layout_policy);
    WritebackPacer writeback(destination_file);
    copy_stored(source.object.get(), destination.get(), source.info.cols, options.max_buffer_bytes, writeback, stats);
    finish_destination(destination_file, stats);
    stats.selected_source_bytes = stats.source_bytes_read;
    stats.span_count = stats.hdf5_read_calls;
    stats.destination_bytes_written = stats.source_bytes_read;
    describe_destination({{"data", destination.get()}}, source.info.rows, source.info.cols, source.info.nnz, stats);
    return true;
}

} // namespace actionet::detail::h5ad_io
