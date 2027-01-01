#include "matrix_io_parts.hpp"

#include "io/backed_h5ad/lazy_transform.hpp"

#include <cmath>

namespace actionet::detail::h5ad_io {

namespace {

// Throws if an index of the batch is negative; if `extent` is given, also if one is not below it.
void check_index_batch(IndexMemory memory, const void* buffer, std::uint64_t count,
                       const std::uint64_t* extent, const actionet::ExecutionPolicy& pol) {
    if (extent == nullptr && (memory == IndexMemory::UInt32 || memory == IndexMemory::UInt64)) {
        return;
    }
    IndexFaults faults;
    visit_index_batch(memory, buffer, [&](const auto* indices) {
        for_value_blocks(count, pol, [&](std::uint64_t begin, std::uint64_t end) {
            faults.check(indices + begin, end - begin, extent);
        });
    });
    faults.raise("CSC transform encountered an out-of-bounds row index");
}

// One value of a persisted transform.  At pseudocount 1 this is the lazy
// transform of the backed operators (lazy_transform.hpp), so persisted and
// lazy values are the same doubles, and both match numpy's log1p, which the
// in-memory and Python-engine paths use.  Other pseudocounts have no log1p
// form and use log(x + pseudocount), except that zeros stay zero, stored or
// not, so that sparse and dense storage give the same matrix.
double transform_value(
    double value,
    double scale,
    const actionet::h5ad::TransformOptions& options) {
    const double output = value * scale;
    if (!options.apply_log) {
        return output;
    }
    if (options.pseudocount == 1.0) {
        return actionet::lazy_log1p(output, options.log_scale);
    }
    return output == 0.0 ? 0.0 : std::log(output + options.pseudocount) * options.log_scale;
}

// A transformed value in the type of the output.  float32 gets the value that
// HDF5 would store for the double; this is the one place where a persisted
// transform narrows.
template <class Out>
Out transformed(double value, double scale, const actionet::h5ad::TransformOptions& options) {
    const double output = transform_value(value, scale, options);
    if constexpr (std::is_same_v<Out, float>) {
        return narrow_like_hdf5(output);
    } else {
        return output;
    }
}

} // namespace

actionet::h5ad::TransferStats transform_dense(
    const OpenMatrix& source,
    hid_t destination_file,
    const std::string& destination_path,
    const actionet::h5ad::TransformOptions& options) {
    using actionet::h5ad::TransferStats;

    const H5Dataset destination = create_dense_destination(
        destination_file, destination_path,
        options.output_dtype == actionet::h5ad::TransformDType::Float32 ? H5T_IEEE_F32LE : H5T_IEEE_F64LE,
        source.object.get(), source.info.rows, source.info.cols, options.transfer.layout_policy);

    TransferStats stats;
    stats.source = source.info;
    stats.selected_source_bytes = checked_bytes(
        source.info.rows * source.info.cols, source.info.data_item_size);
    const bool narrow = options.output_dtype == actionet::h5ad::TransformDType::Float32;
    const std::size_t output_width = narrow ? sizeof(float) : sizeof(double);
    const std::uint64_t cols = source.info.cols;
    // A row takes its doubles and, for float32 output, the narrowed copy.
    const std::size_t bytes_per_row = static_cast<std::size_t>(checked_bytes(
        cols, sizeof(double) + (narrow ? sizeof(float) : 0)));
    const std::uint64_t row_batch = transform_batch(
        destination.get(), options.transfer.max_buffer_bytes, bytes_per_row,
        options.transfer.max_rows_per_batch);
    const actionet::ExecutionPolicy team;
    WritebackPacer writeback(destination_file);
    BlockBuffer value_buffer;
    BlockBuffer narrow_buffer;
    ReadHints hints(source.object.get());

    for (std::uint64_t row_start = 0;
         row_start < source.info.rows;
         row_start += row_batch) {
        actionet::cancellation_point();
        const std::uint64_t row_count = std::min<std::uint64_t>(
            row_batch, source.info.rows - row_start);
        const std::uint64_t element_count = row_count * cols;
        auto* values = static_cast<double*>(reserve_buffer(
            value_buffer, static_cast<std::size_t>(checked_bytes(element_count, sizeof(double)))));
        const auto read_started = Clock::now();
        if (row_start == 0) hints.will_read(0, row_count);
        hints.will_read(row_start + row_count, row_batch);
        read_2d_rows_raw(
            source.object.get(), H5T_NATIVE_DOUBLE, row_start, row_count,
            cols, values, "Failed to read dense source rows");
        stats.source_read_seconds += elapsed_seconds(read_started);
        ++stats.hdf5_read_calls;
        stats.source_bytes_read += checked_bytes(
            element_count, source.info.data_item_size);

        const auto packing_started = Clock::now();
        const auto transform_into = [&](auto* output) {
            using Out = std::remove_pointer_t<decltype(output)>;
            for_value_blocks(element_count, team, [&](std::uint64_t begin, std::uint64_t end) {
                for (std::uint64_t i = begin; i < end;) {
                    const std::uint64_t local_row = i / cols;
                    const std::uint64_t row_end = std::min(end, (local_row + 1) * cols);
                    const double scale = options.row_scale[static_cast<std::size_t>(row_start + local_row)];
                    for (; i < row_end; ++i) {
                        output[i] = transformed<Out>(values[i], scale, options);
                    }
                }
            });
        };
        const void* output = values;
        if (narrow) {
            auto* narrowed = static_cast<float*>(reserve_buffer(
                narrow_buffer, static_cast<std::size_t>(checked_bytes(element_count, sizeof(float)))));
            transform_into(narrowed);
            output = narrowed;
        } else {
            transform_into(values);
        }
        stats.packing_seconds += elapsed_seconds(packing_started);
        stats.peak_buffer_bytes = std::max<std::uint64_t>(
            stats.peak_buffer_bytes, value_buffer.capacity() + narrow_buffer.capacity());

        const auto write_started = Clock::now();
        write_dense_rows(
            destination.get(), narrow ? H5T_NATIVE_FLOAT : H5T_NATIVE_DOUBLE,
            row_start, row_count, cols, output);
        stats.destination_write_seconds += elapsed_seconds(write_started);
        ++stats.hdf5_write_calls;
        ++stats.span_count;
        const auto writeback_started = Clock::now();
        writeback.wrote(checked_bytes(element_count, output_width));
        stats.destination_fsync_seconds += elapsed_seconds(writeback_started);
    }

    finish_destination(destination_file, stats);
    const std::size_t output_item_size =
        options.output_dtype == actionet::h5ad::TransformDType::Float32 ? 4 : 8;
    stats.destination_bytes_written = checked_bytes(
        source.info.rows * source.info.cols, output_item_size);
    describe_destination({{"data", destination.get()}}, source.info.rows, source.info.cols, source.info.nnz, stats);
    // The dtype on disk must be the one that the values were converted to.
    check_h5(stats.destination.data_item_size == output_item_size,
             "Transformed dense destination dtype width is inconsistent");
    return stats;
}

actionet::h5ad::TransferStats transform_compressed(
    OpenMatrix& source,
    hid_t destination_file,
    const std::string& destination_path,
    const actionet::h5ad::TransformOptions& options) {
    using actionet::h5ad::MatrixEncoding;
    using actionet::h5ad::TransferStats;

    const bool is_csr = source.info.encoding == MatrixEncoding::CSR;
    const std::uint64_t minor_size =
        is_csr ? source.info.cols : source.info.rows;
    const auto& indptr = source.indptr_values;  // read by open_matrix
    std::string structure_path;
    if (options.destination_structure_path) {
        structure_path = checked_structure_path(
            source, destination_file, destination_path, *options.destination_structure_path,
            options.destination_structure_is_exact_copy, options.transfer.max_buffer_bytes);
    }

    SparseDestination destination = create_sparse_destination(
        destination_file, destination_path, is_csr, source.info.rows, source.info.cols);
    destination.data = create_1d_dataset(
        destination.group.get(), "data",
        options.output_dtype == actionet::h5ad::TransformDType::Float32 ? H5T_IEEE_F32LE : H5T_IEEE_F64LE,
        source.data.get(), source.info.nnz, false, options.transfer.layout_policy, true);

    TransferStats stats;
    const actionet::ExecutionPolicy team;
    WritebackPacer writeback(destination_file);
    const auto paced = [&](std::uint64_t bytes) {
        const auto started = Clock::now();
        writeback.wrote(bytes);
        stats.destination_fsync_seconds += elapsed_seconds(started);
    };
    const IndexMemory stored_index = index_memory(source.indices.get());
    const std::size_t stored_index_size = index_memory_size(stored_index);
    BlockBuffer index_buffer;
    stats.source = source.info;
    stats.selected_source_bytes =
        checked_bytes(source.info.nnz, source.info.data_item_size);

    if (options.destination_structure_path) {
        link_indices(destination_file, structure_path, destination);
    } else {
        const bool narrow_indices = fits_int32(minor_size);
        destination.indices = create_1d_dataset(
            destination.group.get(), "indices",
            narrow_indices ? stored_index_type<std::int32_t>() : stored_index_type<std::int64_t>(),
            source.indices.get(), source.info.nnz, false, options.transfer.layout_policy, true);
        const auto copy = narrow_indices ? copy_all_indices<std::int32_t> : copy_all_indices<std::int64_t>;
        copy(source, destination.indices.get(), true, nullptr, options.transfer.max_buffer_bytes, writeback, stats);
    }

    write_indptr(source, std::vector<long long>(indptr.begin(), indptr.end()),
                 options.transfer.layout_policy, destination, stats);
    stats.source_bytes_read += checked_bytes(
        indptr.size(), source.info.indptr_item_size);

    const bool narrow = options.output_dtype == actionet::h5ad::TransformDType::Float32;
    const std::size_t output_width = narrow ? sizeof(float) : sizeof(double);
    // A batch holds the values as double, the rows of a CSC matrix, and for
    // float32 output the narrowed copy.
    const std::size_t bytes_per_value =
        sizeof(double) + (is_csr ? 0 : stored_index_size) + (narrow ? sizeof(float) : 0);
    reopen_for_chunk_reads(source, "data", source.data);
    if (!is_csr) {
        reopen_for_chunk_reads(source, "indices", source.indices);
    }
    const std::uint64_t batch =
        transform_batch(destination.data.get(), options.transfer.max_buffer_bytes, bytes_per_value);
    BlockBuffer value_buffer;
    BlockBuffer narrow_buffer;
    ReadHints hints[] = {ReadHints(source.data.get()), is_csr ? ReadHints() : ReadHints(source.indices.get())};
    for (std::uint64_t start = 0; start < source.info.nnz; start += batch) {
        actionet::cancellation_point();
        const std::uint64_t count = std::min(batch, source.info.nnz - start);
        auto* values = static_cast<double*>(reserve_buffer(
            value_buffer, static_cast<std::size_t>(checked_bytes(count, sizeof(double)))));
        const auto read_started = Clock::now();
        for (ReadHints& each : hints) {
            if (start == 0) each.will_read(0, count);
            each.will_read(start + count, batch);
        }
        read_1d_slice_raw(
            source.data.get(), H5T_NATIVE_DOUBLE, start, count, values,
            "Failed to read HDF5 dataset span");
        ++stats.hdf5_read_calls;
        stats.source_bytes_read += checked_bytes(
            count, source.info.data_item_size);
        const void* rows = nullptr;
        if (!is_csr) {
            void* buffer = reserve_buffer(
                index_buffer, static_cast<std::size_t>(checked_bytes(count, stored_index_size)));
            read_index_batch(source.indices.get(), stored_index, start, count, buffer);
            rows = buffer;
            ++stats.hdf5_read_calls;
            stats.source_bytes_read += checked_bytes(
                count, source.info.indices_item_size);
        }
        stats.source_read_seconds += elapsed_seconds(read_started);

        const auto packing_started = Clock::now();
        if (!is_csr) {
            check_index_batch(stored_index, rows, count, &source.info.rows, team);
        }
        const auto transform_into = [&](auto* output) {
            using Out = std::remove_pointer_t<decltype(output)>;
            if (is_csr) {
                for_value_blocks(count, team, [&](std::uint64_t begin, std::uint64_t end) {
                    // The row of the first value, then row by row.
                    std::size_t row = static_cast<std::size_t>(
                        std::upper_bound(indptr.begin(), indptr.end(), start + begin) - indptr.begin()) - 1;
                    for (std::uint64_t i = begin; i < end; ++row) {
                        const std::uint64_t row_end = std::min(end, indptr[row + 1] - start);
                        const double scale = options.row_scale[row];
                        for (; i < row_end; ++i) {
                            output[i] = transformed<Out>(values[i], scale, options);
                        }
                    }
                });
                return;
            }
            visit_index_batch(stored_index, rows, [&](const auto* row_of) {
                for_value_blocks(count, team, [&](std::uint64_t begin, std::uint64_t end) {
                    for (std::uint64_t i = begin; i < end; ++i) {
                        output[i] = transformed<Out>(
                            values[i], options.row_scale[static_cast<std::size_t>(row_of[i])], options);
                    }
                });
            });
        };
        const void* output = values;
        if (narrow) {
            auto* narrowed = static_cast<float*>(reserve_buffer(
                narrow_buffer, static_cast<std::size_t>(checked_bytes(count, sizeof(float)))));
            transform_into(narrowed);
            output = narrowed;
        } else {
            transform_into(values);
        }
        stats.packing_seconds += elapsed_seconds(packing_started);
        stats.peak_buffer_bytes = std::max<std::uint64_t>(
            stats.peak_buffer_bytes,
            value_buffer.capacity() + index_buffer.capacity() + narrow_buffer.capacity());

        const auto write_started = Clock::now();
        write_1d(
            destination.data.get(), narrow ? H5T_NATIVE_FLOAT : H5T_NATIVE_DOUBLE,
            start, count, output, false);
        stats.destination_write_seconds += elapsed_seconds(write_started);
        ++stats.hdf5_write_calls;
        ++stats.span_count;
        paced(checked_bytes(count, output_width));
    }

    finish_destination(destination_file, stats);
    const std::size_t output_item_size =
        options.output_dtype == actionet::h5ad::TransformDType::Float32 ? 4 : 8;
    stats.destination_bytes_written =
        checked_bytes(source.info.nnz, output_item_size);
    describe_destination(destination, source.info.rows, source.info.cols, source.info.nnz, stats);
    // The dtype on disk must be the one that the values were converted to.
    check_h5(stats.destination.data_item_size == output_item_size,
             "Transformed sparse destination dtype width is inconsistent");
    return stats;
}

} // namespace actionet::detail::h5ad_io
