#include "matrix_io_parts.hpp"

namespace actionet::detail::h5ad_io {

namespace {

std::pair<std::string, std::string> split_parent_name(const std::string& raw_path) {
    const std::string path = normalize_h5_path(raw_path);
    const auto slash = path.find_last_of('/');
    const std::string parent = slash == 0 ? "/" : path.substr(0, slash);
    const std::string name = path.substr(slash + 1);
    if (name.empty()) {
        throw std::runtime_error("Invalid HDF5 object path: " + raw_path);
    }
    return {parent, name};
}

void write_string_attr(hid_t object, const char* name, const std::string& value) {
    const H5Guard guard;
    H5Type type(H5Tcopy(H5T_C_S1));
    check_h5(static_cast<bool>(type), "Failed to create HDF5 string attribute type");
    check_h5(H5Tset_size(type.get(), H5T_VARIABLE) >= 0,
             "Failed to set HDF5 variable string size");
    check_h5(H5Tset_cset(type.get(), H5T_CSET_UTF8) >= 0,
             "Failed to set HDF5 string charset");
    H5Space scalar(H5Screate(H5S_SCALAR));
    check_h5(static_cast<bool>(scalar), "Failed to create scalar HDF5 dataspace");
    H5Attr attr(H5Acreate2(object, name, type.get(), scalar.get(), H5P_DEFAULT, H5P_DEFAULT));
    check_h5(static_cast<bool>(attr), "Failed to create HDF5 string attribute");
    const char* ptr = value.c_str();
    check_h5(H5Awrite(attr.get(), type.get(), &ptr) >= 0,
             "Failed to write HDF5 string attribute");
}

void write_shape_attr(hid_t object, std::uint64_t rows, std::uint64_t cols) {
    if (rows > static_cast<std::uint64_t>(std::numeric_limits<long long>::max()) ||
        cols > static_cast<std::uint64_t>(std::numeric_limits<long long>::max())) {
        throw std::runtime_error("H5AD matrix shape exceeds signed 64-bit storage");
    }
    const long long shape[2] = {static_cast<long long>(rows), static_cast<long long>(cols)};
    const hsize_t dims[1] = {2};
    const H5Guard guard;
    H5Space space(H5Screate_simple(1, dims, nullptr));
    H5Attr attr(H5Acreate2(object, "shape", H5T_STD_I64LE, space.get(),
                           H5P_DEFAULT, H5P_DEFAULT));
    check_h5(static_cast<bool>(space) && static_cast<bool>(attr),
             "Failed to create H5AD sparse shape attribute");
    check_h5(H5Awrite(attr.get(), H5T_NATIVE_LLONG, shape) >= 0,
             "Failed to write H5AD sparse shape attribute");
}

void reset_dataset_inventory(actionet::h5ad::MatrixInfo& matrix) {
    matrix.logical_bytes = 0;
    matrix.stored_bytes = 0;
    matrix.datasets.clear();
}

H5Group ensure_group(hid_t file, const std::string& raw_path) {
    const std::string path = raw_path.empty() ? "/" :
        (raw_path.front() == '/' ? raw_path : "/" + raw_path);
    const H5Guard guard;
    if (path == "/") {
        return H5Group(H5Gopen2(file, "/", H5P_DEFAULT));
    }
    H5Group current(H5Gopen2(file, "/", H5P_DEFAULT));
    check_h5(static_cast<bool>(current), "Failed to open HDF5 root group");
    std::size_t start = 1;
    while (start < path.size()) {
        const auto slash = path.find('/', start);
        const std::string part = path.substr(start, slash - start);
        if (!part.empty()) {
            hid_t next = -1;
            if (H5Lexists(current.get(), part.c_str(), H5P_DEFAULT) > 0) {
                next = H5Gopen2(current.get(), part.c_str(), H5P_DEFAULT);
            } else {
                next = H5Gcreate2(current.get(), part.c_str(), H5P_DEFAULT,
                                  H5P_DEFAULT, H5P_DEFAULT);
            }
            check_h5(next >= 0, "Failed to create destination HDF5 parent group");
            current.reset(next);
        }
        if (slash == std::string::npos) {
            break;
        }
        start = slash + 1;
    }
    return current;
}

void delete_if_exists(hid_t parent, const std::string& name) {
    const H5Guard guard;
    if (H5Lexists(parent, name.c_str(), H5P_DEFAULT) > 0) {
        check_h5(H5Ldelete(parent, name.c_str(), H5P_DEFAULT) >= 0,
                 "Failed to replace destination HDF5 object");
    }
}

} // namespace

std::uint64_t checked_bytes(std::uint64_t count, std::size_t item_size) {
    if (item_size != 0 && count > std::numeric_limits<std::uint64_t>::max() / item_size) {
        throw std::runtime_error("H5AD transfer byte count overflow");
    }
    return count * static_cast<std::uint64_t>(item_size);
}

namespace {

// Access properties for a 1-D dataset of `width` bytes per value that is read or written in
// large pieces, given its creation properties.
//
// Without filters: no chunk cache, so the values go between the file and the caller's buffer.
// (For a new chunk HDF5 does that only if it need not fill the chunk first.) With filters:
// room for at least one chunk. Pieces that follow each other in the file then decompress
// or compress the chunk they share once.
H5Property chunk_access(hid_t dcpl, std::size_t width) {
    const H5Guard guard;
    H5Property dapl(H5Pcreate(H5P_DATASET_ACCESS));
    check_h5(static_cast<bool>(dapl), "Failed to create HDF5 dataset access properties");
    std::size_t slots = 1;
    std::size_t bytes = 0;
    double preemption = 1.0;
    if (H5Pget_nfilters(dcpl) > 0) {
        hsize_t chunk = 0;
        check_h5(H5Pget_chunk(dcpl, 1, &chunk) == 1 &&
                     H5Pget_chunk_cache(dapl.get(), &slots, &bytes, &preemption) >= 0,
                 "Failed to inspect the HDF5 chunk cache");
        bytes = std::max<std::size_t>(bytes, static_cast<std::size_t>(checked_bytes(chunk, width)));
    }
    check_h5(H5Pset_chunk_cache(dapl.get(), slots, bytes, preemption) >= 0,
             "Failed to configure the HDF5 chunk cache");
    return dapl;
}

} // namespace

H5Dataset create_1d_dataset(
    hid_t parent,
    const char* name,
    hid_t file_type,
    hid_t source_dataset,
    std::uint64_t initial_size,
    bool extendable,
    actionet::h5ad::LayoutPolicy policy,
    bool written_in_chunks) {
    const hsize_t dims[1] = {static_cast<hsize_t>(initial_size)};
    const H5Guard guard;
    std::vector<hsize_t> maxdims = max_dims_like(source_dataset, {dims[0]});
    if (extendable) maxdims[0] = H5S_UNLIMITED;
    H5Space space(H5Screate_simple(1, dims, maxdims.data()));
    check_h5(static_cast<bool>(space), "Failed to create destination HDF5 dataspace");
    H5Property dcpl = dataset_dcpl(source_dataset, {dims[0]}, maxdims[0] == H5S_UNLIMITED, policy);
    H5Property dapl;
    if (written_in_chunks && H5Pget_layout(dcpl.get()) == H5D_CHUNKED) {
        // The caller writes every value once, whole chunks at a time.
        dapl = chunk_access(dcpl.get(), H5Tget_size(file_type));
        if (H5Pget_nfilters(dcpl.get()) == 0) {
            check_h5(H5Pset_fill_time(dcpl.get(), H5D_FILL_TIME_NEVER) >= 0,
                     "Failed to configure the destination HDF5 fill time");
        }
    }
    H5Dataset dataset(H5Dcreate2(parent, name, file_type, space.get(), H5P_DEFAULT,
                                 dcpl.get(), dapl ? dapl.get() : H5P_DEFAULT));
    check_h5(static_cast<bool>(dataset), "Failed to create destination HDF5 dataset");
    return dataset;
}

void reopen_for_chunk_reads(const OpenMatrix& source, const char* name, H5Dataset& dataset) {
    const H5Guard guard;
    H5Property dcpl(H5Dget_create_plist(dataset.get()));
    H5Type type(H5Dget_type(dataset.get()));
    check_h5(static_cast<bool>(dcpl) && static_cast<bool>(type), "Failed to inspect a source HDF5 dataset");
    if (H5Pget_layout(dcpl.get()) != H5D_CHUNKED) {
        return;
    }
    const H5Property dapl = chunk_access(dcpl.get(), H5Tget_size(type.get()));
    dataset.reset();
    dataset.reset(H5Dopen2(source.group.get(), name, dapl.get()));
    check_h5(static_cast<bool>(dataset), "Failed to reopen a source HDF5 dataset");
}

std::uint64_t transform_batch(hid_t dataset, std::size_t max_bytes, std::size_t bytes_per_element,
                              std::uint64_t max_elements) {
    const std::size_t width = std::max<std::size_t>(1, bytes_per_element);
    const std::uint64_t batch = std::min(
        max_elements, std::max<std::uint64_t>(1, std::min(kTransformBatchBytes, max_bytes) / width));
    const DatasetLayout layout = inspect_layout(dataset);
    if (!layout.chunked || layout.chunks[0] == 0) {
        return batch;
    }
    const std::uint64_t chunk = layout.chunks[0];
    if (chunk <= batch) {
        return batch - batch % chunk;
    }
    return layout.filtered && chunk <= std::min<std::uint64_t>(max_bytes / width, max_elements) ? chunk : batch;
}

void finish_destination(hid_t destination_file, actionet::h5ad::TransferStats& stats) {
    const auto flush_started = Clock::now();
    {
        const H5Guard guard;
        check_h5(H5Fflush(destination_file, H5F_SCOPE_LOCAL) >= 0,
                 "Failed to flush destination HDF5 file");
    }
    stats.flush_seconds = elapsed_seconds(flush_started);
    const auto fsync_started = Clock::now();
    flush_and_fsync_file(destination_file, false);
    stats.destination_fsync_seconds += elapsed_seconds(fsync_started);
}

IndexMemory index_memory(hid_t dataset) {
    const H5Guard guard;
    H5Type type(H5Dget_type(dataset));
    check_h5(static_cast<bool>(type), "Failed to inspect sparse indices dtype");
    const bool wide = H5Tget_size(type.get()) > sizeof(std::int32_t);
    if (H5Tget_sign(type.get()) == H5T_SGN_NONE) {
        return wide ? IndexMemory::UInt64 : IndexMemory::UInt32;
    }
    return wide ? IndexMemory::Int64 : IndexMemory::Int32;
}

namespace {

hid_t index_memory_type(IndexMemory memory) {
    switch (memory) {
        case IndexMemory::Int32: return H5T_NATIVE_INT32;
        case IndexMemory::UInt32: return H5T_NATIVE_UINT32;
        case IndexMemory::Int64: return H5T_NATIVE_INT64;
        case IndexMemory::UInt64: break;
    }
    return H5T_NATIVE_UINT64;
}

} // namespace

std::size_t index_memory_size(IndexMemory memory) {
    return memory == IndexMemory::Int32 || memory == IndexMemory::UInt32 ? sizeof(std::int32_t) : sizeof(std::int64_t);
}

void read_index_batch(hid_t dataset, IndexMemory memory, std::uint64_t start, std::uint64_t count, void* buffer) {
    read_1d_slice_raw(dataset, index_memory_type(memory), start, count, buffer, "Failed to read sparse indices slice");
}

void write_1d(hid_t dataset, hid_t mem_type,
              std::uint64_t offset, std::uint64_t count,
              const void* source, bool extendable) {
    if (count == 0) {
        return;
    }
    const H5Guard guard;
    if (extendable) {
        const hsize_t next_dims[1] = {static_cast<hsize_t>(offset + count)};
        check_h5(H5Dset_extent(dataset, next_dims) >= 0,
                 "Failed to extend destination HDF5 dataset");
    }
    const hsize_t starts[1] = {static_cast<hsize_t>(offset)};
    const hsize_t counts[1] = {static_cast<hsize_t>(count)};
    H5Space file_space(H5Dget_space(dataset));
    check_h5(static_cast<bool>(file_space), "Failed to open destination HDF5 dataspace");
    check_h5(H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET,
                                 starts, nullptr, counts, nullptr) >= 0,
             "Failed to select destination HDF5 hyperslab");
    H5Space mem_space(H5Screate_simple(1, counts, nullptr));
    check_h5(static_cast<bool>(mem_space), "Failed to create destination memory dataspace");
    check_h5(H5Dwrite(dataset, mem_type, mem_space.get(), file_space.get(),
                      H5P_DEFAULT, source) >= 0,
             "Failed to write destination HDF5 dataset");
}

void write_dense_rows(hid_t dataset, hid_t mem_type,
                      std::uint64_t output_row_start,
                      std::uint64_t row_count,
                      std::uint64_t cols,
                      const void* source) {
    if (row_count == 0 || cols == 0) {
        return;
    }
    const hsize_t starts[2] = {
        static_cast<hsize_t>(output_row_start), 0};
    const hsize_t counts[2] = {
        static_cast<hsize_t>(row_count), static_cast<hsize_t>(cols)};
    const H5Guard guard;
    H5Space file_space(H5Dget_space(dataset));
    check_h5(H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET,
                                 starts, nullptr, counts, nullptr) >= 0,
             "Failed to select dense destination rows");
    H5Space mem_space(H5Screate_simple(2, counts, nullptr));
    check_h5(H5Dwrite(dataset, mem_type, mem_space.get(), file_space.get(),
                      H5P_DEFAULT, source) >= 0,
             "Failed to write dense destination rows");
}

SparseDestination create_sparse_destination(hid_t file, const std::string& path, bool is_csr,
                                            std::uint64_t rows, std::uint64_t cols) {
    SparseDestination out;
    const H5Guard guard;
    const auto [parent_path, name] = split_parent_name(path);
    out.parent = ensure_group(file, parent_path);
    delete_if_exists(out.parent.get(), name);
    out.group.reset(H5Gcreate2(out.parent.get(), name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
    check_h5(static_cast<bool>(out.group), "Failed to create destination H5AD sparse group");
    write_string_attr(out.group.get(), "encoding-type", is_csr ? "csr_matrix" : "csc_matrix");
    write_string_attr(out.group.get(), "encoding-version", "0.1.0");
    write_shape_attr(out.group.get(), rows, cols);
    return out;
}

std::size_t stored_width(hid_t dataset) {
    const H5Guard guard;
    H5Type type(H5Dget_type(dataset));
    check_h5(static_cast<bool>(type), "Failed to inspect HDF5 dataset type");
    return H5Tget_size(type.get());
}

bool fits_int32(std::uint64_t value) {
    return value <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
}

H5Dataset create_dense_destination(hid_t file, const std::string& path, hid_t type, hid_t source_dataset,
                                   std::uint64_t rows, std::uint64_t cols, actionet::h5ad::LayoutPolicy policy) {
    const hsize_t dims[2] = {static_cast<hsize_t>(rows), static_cast<hsize_t>(cols)};
    H5Dataset out;
    const H5Guard guard;
    const auto [parent_path, name] = split_parent_name(path);
    const H5Group parent = ensure_group(file, parent_path);
    delete_if_exists(parent.get(), name);
    const std::vector<hsize_t> maxdims = max_dims_like(source_dataset, {dims[0], dims[1]});
    H5Space space(H5Screate_simple(2, dims, maxdims.data()));
    H5Property dcpl = dataset_dcpl(source_dataset, {dims[0], dims[1]},
                                   maxdims[0] != dims[0] || maxdims[1] != dims[1], policy);
    out.reset(H5Dcreate2(parent.get(), name.c_str(), type, space.get(), H5P_DEFAULT, dcpl.get(), H5P_DEFAULT));
    check_h5(static_cast<bool>(out), "Failed to create dense destination H5AD matrix");
    write_string_attr(out.get(), "encoding-type", "array");
    write_string_attr(out.get(), "encoding-version", "0.2.0");
    return out;
}

void write_indptr(const OpenMatrix& source, const std::vector<long long>& offsets,
                  actionet::h5ad::LayoutPolicy policy, SparseDestination& destination,
                  actionet::h5ad::TransferStats& stats) {
    const auto started = Clock::now();
    const hsize_t dims[1] = {static_cast<hsize_t>(offsets.size())};
    const H5Guard guard;
    const std::vector<hsize_t> maxdims = max_dims_like(source.indptr.get(), {dims[0]});
    H5Space space(H5Screate_simple(1, dims, maxdims.data()));
    H5Property dcpl = dataset_dcpl(source.indptr.get(), {dims[0]}, maxdims[0] == H5S_UNLIMITED, policy);
    destination.indptr.reset(H5Dcreate2(
        destination.group.get(), "indptr",
        fits_int32(static_cast<std::uint64_t>(offsets.back())) ? H5T_STD_I32LE : H5T_STD_I64LE,
        space.get(), H5P_DEFAULT, dcpl.get(), H5P_DEFAULT));
    check_h5(static_cast<bool>(destination.indptr), "Failed to create destination H5AD indptr");
    check_h5(H5Dwrite(destination.indptr.get(), H5T_NATIVE_LLONG, H5S_ALL, H5S_ALL,
                      H5P_DEFAULT, offsets.data()) >= 0,
             "Failed to write destination H5AD indptr");
    ++stats.hdf5_write_calls;
    stats.destination_write_seconds += elapsed_seconds(started);
}

void describe_destination(const std::vector<std::pair<const char*, hid_t>>& datasets,
                          std::uint64_t rows, std::uint64_t cols, std::uint64_t nnz,
                          actionet::h5ad::TransferStats& stats) {
    auto& info = stats.destination;
    info = stats.source;
    info.rows = rows;
    info.cols = cols;
    info.nnz = nnz;
    info.chunked = false;
    info.filtered = false;
    reset_dataset_inventory(info);
    std::size_t* const widths[] = {&info.data_item_size, &info.indices_item_size, &info.indptr_item_size};
    const H5Guard guard;
    for (std::size_t i = 0; i < datasets.size(); ++i) {
        const auto [name, dataset] = datasets[i];
        const DatasetLayout layout = inspect_layout(dataset);
        info.chunked = info.chunked || layout.chunked;
        info.filtered = info.filtered || layout.filtered;
        *widths[i] = stored_width(dataset);
        append_dataset_info(info, inspect_dataset_info(dataset, name));
    }
}

void describe_destination(const SparseDestination& destination, std::uint64_t rows, std::uint64_t cols,
                          std::uint64_t nnz, actionet::h5ad::TransferStats& stats) {
    describe_destination({{"data", destination.data.get()},
                          {"indices", destination.indices.get()},
                          {"indptr", destination.indptr.get()}},
                         rows, cols, nnz, stats);
}

} // namespace actionet::detail::h5ad_io
