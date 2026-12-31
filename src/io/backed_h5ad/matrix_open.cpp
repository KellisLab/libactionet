#include "matrix_io_parts.hpp"

#include <cmath>

namespace actionet::detail::h5ad_io {

std::string normalize_h5_path(const std::string& path) {
    if (path.empty() || path == "/") {
        throw std::runtime_error("H5AD matrix path must not be empty or '/'");
    }
    return path.front() == '/' ? path : "/" + path;
}

namespace {

std::string read_string_attr(hid_t object, const char* name) {
    const H5Guard guard;
    if (H5Aexists(object, name) <= 0) {
        return "";
    }
    H5Attr attr(H5Aopen(object, name, H5P_DEFAULT));
    check_h5(static_cast<bool>(attr), "Failed to open HDF5 string attribute");
    H5Type type(H5Aget_type(attr.get()));
    check_h5(static_cast<bool>(type), "Failed to inspect HDF5 string attribute");
    // The reads below have room for one value.
    H5Space space(H5Aget_space(attr.get()));
    check_h5(static_cast<bool>(space), "Failed to inspect HDF5 string attribute");
    if (H5Sget_simple_extent_npoints(space.get()) != 1) {
        throw std::runtime_error(std::string("Attribute '") + name + "' must hold one string");
    }

    if (H5Tget_class(type.get()) != H5T_STRING) {
        throw std::runtime_error(std::string("Attribute '") + name + "' is not a string");
    }

    if (H5Tis_variable_str(type.get()) > 0) {
        H5Type mem(H5Tcopy(H5T_C_S1));
        check_h5(static_cast<bool>(mem), "Failed to copy HDF5 string type");
        check_h5(H5Tset_size(mem.get(), H5T_VARIABLE) >= 0,
                 "Failed to set variable HDF5 string size");
        check_h5(H5Tset_cset(mem.get(), H5T_CSET_UTF8) >= 0,
                 "Failed to set UTF-8 HDF5 string type");
        char* value = nullptr;
        check_h5(H5Aread(attr.get(), mem.get(), &value) >= 0,
                 "Failed to read variable HDF5 string attribute");
        std::string out = value == nullptr ? "" : value;
        if (value != nullptr) {
            H5free_memory(value);
        }
        return out;
    }

    const std::size_t size = H5Tget_size(type.get());
    std::string out(size, '\0');
    if (size > 0) {
        check_h5(H5Aread(attr.get(), type.get(), out.data()) >= 0,
                 "Failed to read fixed HDF5 string attribute");
        const auto nul = out.find('\0');
        if (nul != std::string::npos) {
            out.resize(nul);
        }
    }
    return out;
}

std::vector<std::uint64_t> read_shape_attr(hid_t object) {
    const H5Guard guard;
    if (H5Aexists(object, "shape") <= 0) {
        throw std::runtime_error("Missing H5AD sparse shape attribute");
    }
    H5Attr attr(H5Aopen(object, "shape", H5P_DEFAULT));
    H5Space space(H5Aget_space(attr.get()));
    check_h5(static_cast<bool>(attr) && static_cast<bool>(space),
             "Failed to open H5AD sparse shape attribute");
    check_h5(H5Sget_simple_extent_ndims(space.get()) == 1,
             "H5AD sparse shape attribute must be one-dimensional");
    hsize_t dims[1] = {0};
    check_h5(H5Sget_simple_extent_dims(space.get(), dims, nullptr) == 1 && dims[0] == 2,
             "H5AD sparse shape attribute must have length two");
    std::vector<long long> signed_shape(2, 0);
    check_h5(H5Aread(attr.get(), H5T_NATIVE_LLONG, signed_shape.data()) >= 0,
             "Failed to read H5AD sparse shape");
    if (signed_shape[0] < 0 || signed_shape[1] < 0) {
        throw std::runtime_error("H5AD sparse shape contains a negative dimension");
    }
    return {static_cast<std::uint64_t>(signed_shape[0]),
            static_cast<std::uint64_t>(signed_shape[1])};
}

void require_numeric_type(hid_t dataset, const char* name) {
    const H5Guard guard;
    H5Type type(H5Dget_type(dataset));
    check_h5(static_cast<bool>(type), "Failed to inspect HDF5 dataset type");
    const H5T_class_t cls = H5Tget_class(type.get());
    if (cls != H5T_INTEGER && cls != H5T_FLOAT) {
        throw std::runtime_error(std::string("H5AD matrix dataset '") + name +
                                 "' must have an integer or floating dtype");
    }
}

void require_integer_type(hid_t dataset, const char* name) {
    const H5Guard guard;
    H5Type type(H5Dget_type(dataset));
    check_h5(static_cast<bool>(type), "Failed to inspect HDF5 dataset type");
    if (H5Tget_class(type.get()) != H5T_INTEGER) {
        throw std::runtime_error(std::string("H5AD sparse dataset '") + name +
                                 "' must have an integer dtype");
    }
}

} // namespace

std::uint64_t checked_product(hsize_t a, hsize_t b, const char* context) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::runtime_error(std::string(context) + " exceeds uint64 range");
    }
    return static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b);
}

DatasetLayout inspect_layout(hid_t dataset) {
    DatasetLayout out;
    const H5Guard guard;
    H5Property dcpl(H5Dget_create_plist(dataset));
    check_h5(static_cast<bool>(dcpl), "Failed to inspect HDF5 dataset creation properties");
    const H5D_layout_t layout = H5Pget_layout(dcpl.get());
    out.chunked = layout == H5D_CHUNKED;
    const int filters = H5Pget_nfilters(dcpl.get());
    check_h5(filters >= 0, "Failed to inspect HDF5 filter pipeline");
    out.filtered = filters > 0;
    if (out.chunked) {
        const auto rank = static_cast<int>(dataset_shape(dataset).size());
        out.chunks.resize(static_cast<std::size_t>(rank), 0);
        check_h5(H5Pget_chunk(dcpl.get(), rank, out.chunks.data()) == rank,
                 "Failed to inspect HDF5 chunk dimensions");
    }
    return out;
}

namespace {

std::string dtype_name(hid_t dataset) {
    const H5Guard guard;
    H5Type type(H5Dget_type(dataset));
    check_h5(static_cast<bool>(type), "Failed to inspect HDF5 dataset type");
    const H5T_class_t cls = H5Tget_class(type.get());
    const std::size_t bits = H5Tget_precision(type.get());
    if (cls == H5T_INTEGER) {
        return std::string(H5Tget_sign(type.get()) == H5T_SGN_NONE ? "uint" : "int") +
               std::to_string(bits);
    }
    if (cls == H5T_FLOAT) {
        return "float" + std::to_string(bits);
    }
    switch (cls) {
        case H5T_STRING:
            return "string";
        case H5T_COMPOUND:
            return "compound";
        case H5T_ENUM:
            return "enum";
        case H5T_ARRAY:
            return "array";
        case H5T_VLEN:
            return "vlen";
        case H5T_OPAQUE:
            return "opaque";
        case H5T_REFERENCE:
            return "reference";
        default:
            return "unknown";
    }
}

std::string layout_name(H5D_layout_t layout) {
    switch (layout) {
        case H5D_COMPACT:
            return "compact";
        case H5D_CONTIGUOUS:
            return "contiguous";
        case H5D_CHUNKED:
            return "chunked";
        case H5D_VIRTUAL:
            return "virtual";
        default:
            return "unknown";
    }
}

} // namespace

InspectedFilter inspect_filter(hid_t dcpl, unsigned int index) {
    InspectedFilter out;
    const H5Guard guard;
    std::vector<unsigned int> parameters(32, 0);
    std::size_t parameter_count = parameters.size();
    char name[128] = {0};
    out.id = H5Pget_filter2(
        dcpl, index, &out.flags, &parameter_count, parameters.data(),
        sizeof(name), name, &out.config);
    check_h5(out.id >= 0, "Failed to inspect HDF5 dataset filter");
    if (parameter_count > parameters.size()) {
        parameters.assign(parameter_count, 0);
        std::size_t retry_count = parameters.size();
        out.id = H5Pget_filter2(
            dcpl, index, &out.flags, &retry_count, parameters.data(),
            sizeof(name), name, &out.config);
        check_h5(out.id >= 0 && retry_count <= parameters.size(),
                 "Failed to read complete HDF5 filter parameters");
        parameter_count = retry_count;
    }
    parameters.resize(parameter_count);
    out.name = name;
    out.client_data = std::move(parameters);
    return out;
}

actionet::h5ad::DatasetInfo inspect_dataset_info(
    hid_t dataset,
    const std::string& name) {
    const H5Guard guard;
    actionet::h5ad::DatasetInfo out;
    out.name = name;
    out.dtype = dtype_name(dataset);

    const auto dimensions = dataset_shape(dataset);
    out.shape.assign(dimensions.begin(), dimensions.end());
    H5Type type(H5Dget_type(dataset));
    check_h5(static_cast<bool>(type), "Failed to inspect HDF5 dataset type");
    std::uint64_t elements = 1;
    for (const auto dimension : dimensions) {
        if (dimension != 0 &&
            elements > std::numeric_limits<std::uint64_t>::max() / dimension) {
            throw std::runtime_error("HDF5 dataset logical size exceeds uint64 range");
        }
        elements *= static_cast<std::uint64_t>(dimension);
    }
    const std::size_t item_size = H5Tget_size(type.get());
    if (item_size != 0 &&
        elements > std::numeric_limits<std::uint64_t>::max() / item_size) {
        throw std::runtime_error("HDF5 dataset logical byte size exceeds uint64 range");
    }
    out.logical_bytes = elements * item_size;
    out.stored_bytes = H5Dget_storage_size(dataset);

    H5Property dcpl(H5Dget_create_plist(dataset));
    check_h5(static_cast<bool>(dcpl), "Failed to inspect HDF5 dataset properties");
    const H5D_layout_t layout = H5Pget_layout(dcpl.get());
    out.layout = layout_name(layout);
    if (layout == H5D_CHUNKED) {
        std::vector<hsize_t> chunks(dimensions.size(), 0);
        check_h5(H5Pget_chunk(
                     dcpl.get(), static_cast<int>(chunks.size()), chunks.data()) ==
                     static_cast<int>(chunks.size()),
                 "Failed to inspect HDF5 chunk dimensions");
        out.chunks.assign(chunks.begin(), chunks.end());
    }

    const int filter_count = H5Pget_nfilters(dcpl.get());
    check_h5(filter_count >= 0, "Failed to count HDF5 dataset filters");
    out.filters.reserve(static_cast<std::size_t>(filter_count));
    for (int index = 0; index < filter_count; ++index) {
        const auto filter =
            inspect_filter(dcpl.get(), static_cast<unsigned int>(index));

        actionet::h5ad::FilterInfo filter_info;
        filter_info.id = static_cast<std::uint32_t>(filter.id);
        filter_info.flags = filter.flags;
        filter_info.name = filter.name;
        filter_info.client_data.assign(
            filter.client_data.begin(), filter.client_data.end());
        unsigned int available_config = 0;
        if (H5Zfilter_avail(filter.id) > 0 &&
            H5Zget_filter_info(filter.id, &available_config) >= 0) {
            filter_info.decode_available =
                (available_config & H5Z_FILTER_CONFIG_DECODE_ENABLED) != 0;
            filter_info.encode_available =
                (available_config & H5Z_FILTER_CONFIG_ENCODE_ENABLED) != 0;
        }
        out.filters.push_back(std::move(filter_info));
    }
    return out;
}

void append_dataset_info(actionet::h5ad::MatrixInfo& matrix,
                         actionet::h5ad::DatasetInfo dataset) {
    if (matrix.logical_bytes >
            std::numeric_limits<std::uint64_t>::max() - dataset.logical_bytes ||
        matrix.stored_bytes >
            std::numeric_limits<std::uint64_t>::max() - dataset.stored_bytes) {
        throw std::runtime_error("H5AD matrix byte inventory exceeds uint64 range");
    }
    matrix.logical_bytes += dataset.logical_bytes;
    matrix.stored_bytes += dataset.stored_bytes;
    matrix.datasets.push_back(std::move(dataset));
}

namespace {

void copy_filters(hid_t source_dataset, hid_t destination_dcpl) {
    const H5Guard guard;
    H5Property source_dcpl(H5Dget_create_plist(source_dataset));
    check_h5(static_cast<bool>(source_dcpl), "Failed to inspect source HDF5 filters");
    const int nfilters = H5Pget_nfilters(source_dcpl.get());
    check_h5(nfilters >= 0, "Failed to count source HDF5 filters");
    for (int index = 0; index < nfilters; ++index) {
        const auto filter =
            inspect_filter(source_dcpl.get(), static_cast<unsigned int>(index));
        unsigned int available_config = 0;
        if (H5Zfilter_avail(filter.id) <= 0 ||
            H5Zget_filter_info(filter.id, &available_config) < 0 ||
            (available_config & H5Z_FILTER_CONFIG_ENCODE_ENABLED) == 0) {
            throw std::runtime_error(
                "Cannot preserve HDF5 filter '" + filter.name +
                "' because its encoder is unavailable");
        }
        check_h5(H5Pset_filter(
                     destination_dcpl, filter.id, filter.flags,
                     filter.client_data.size(), filter.client_data.data()) >= 0,
                 "Failed to apply destination HDF5 filter");
    }
}

} // namespace

H5Property dataset_dcpl(hid_t source_dataset,
                        const std::vector<hsize_t>& output_dims,
                        bool extendable,
                        actionet::h5ad::LayoutPolicy policy) {
    const H5Guard guard;
    H5Property dcpl(H5Pcreate(H5P_DATASET_CREATE));
    check_h5(static_cast<bool>(dcpl), "Failed to create destination HDF5 DCPL");
    const DatasetLayout source_layout = inspect_layout(source_dataset);
    const bool needs_chunks = extendable || source_layout.chunked ||
                              (policy == actionet::h5ad::LayoutPolicy::Preserve &&
                               source_layout.filtered);
    if (needs_chunks) {
        std::vector<hsize_t> chunks(output_dims.size(), 1);
        if (source_layout.chunked && source_layout.chunks.size() == output_dims.size()) {
            chunks = source_layout.chunks;
            // Cap an oversized inherited 1-D chunk. Some sources store huge
            // chunks (e.g. 10M elements); reusing them for a smaller subset
            // over-allocates a trailing chunk and concentrates dirty pages.
            // Only shrink toward a byte-budget target; never grow, so filtered
            // sources keep chunk boundaries their codecs expect.
            if (output_dims.size() == 1) {
                std::size_t element_size = 0;
                {
                    H5Type source_type(H5Dget_type(source_dataset));
                    if (source_type) {
                        element_size = H5Tget_size(source_type.get());
                    }
                }
                if (element_size == 0) {
                    element_size = 1;
                }
                constexpr hsize_t kMaxChunkBytes = 32ULL * 1024ULL * 1024ULL;
                hsize_t max_elements = kMaxChunkBytes /
                    static_cast<hsize_t>(element_size);
                if (max_elements == 0) {
                    max_elements = 1;
                }
                // Do not cap filtered chunks: their compressed layout is tied
                // to the exact chunk shape and the encoder was validated for it.
                if (!source_layout.filtered && chunks[0] > max_elements) {
                    chunks[0] = max_elements;
                }
            }
        } else if (!output_dims.empty()) {
            if (output_dims.size() == 1) {
                // A contiguous source gives no chunk hint. A tiny fixed chunk
                // (the former 65536-element default) builds an enormous chunk
                // B-tree over billions of NNZ, while blindly inheriting a huge
                // source chunk over-allocates a trailing chunk. Size the chunk
                // to a fixed target byte budget derived from the element width
                // so the B-tree stays small and writeback is contiguous.
                std::size_t element_size = 0;
                {
                    H5Type source_type(H5Dget_type(source_dataset));
                    if (source_type) {
                        element_size = H5Tget_size(source_type.get());
                    }
                }
                if (element_size == 0) {
                    element_size = 1;
                }
                constexpr hsize_t kTargetChunkBytes = 16ULL * 1024ULL * 1024ULL;
                hsize_t elements = kTargetChunkBytes /
                    static_cast<hsize_t>(element_size);
                if (elements == 0) {
                    elements = 1;
                }
                const hsize_t bound = output_dims[0] == 0 ? elements
                                                          : output_dims[0];
                chunks[0] = std::max<hsize_t>(1, std::min<hsize_t>(elements, bound));
            } else {
                chunks[0] = std::max<hsize_t>(1, std::min<hsize_t>(
                    output_dims[0] == 0 ? 1024 : output_dims[0], 1024));
                for (std::size_t axis = 1; axis < output_dims.size(); ++axis) {
                    chunks[axis] = std::max<hsize_t>(1, output_dims[axis]);
                }
            }
        }
        for (std::size_t axis = 0; axis < chunks.size(); ++axis) {
            if (output_dims[axis] > 0) {
                chunks[axis] = std::max<hsize_t>(1, std::min(chunks[axis], output_dims[axis]));
            } else {
                chunks[axis] = std::max<hsize_t>(1, chunks[axis]);
            }
        }
        check_h5(H5Pset_chunk(dcpl.get(), static_cast<int>(chunks.size()), chunks.data()) >= 0,
                 "Failed to configure destination HDF5 chunks");
    }
    if (policy == actionet::h5ad::LayoutPolicy::Preserve && source_layout.filtered) {
        copy_filters(source_dataset, dcpl.get());
    }
    return dcpl;
}

std::vector<hsize_t> max_dims_like(hid_t source_dataset, const std::vector<hsize_t>& dims) {
    std::vector<hsize_t> out = dims;
    std::vector<hsize_t> current(dims.size(), 0);
    std::vector<hsize_t> most(dims.size(), 0);
    {
        const H5Guard guard;
        H5Space space(H5Dget_space(source_dataset));
        check_h5(static_cast<bool>(space), "Failed to inspect a source HDF5 dataspace");
        const int rank = H5Sget_simple_extent_ndims(space.get());
        check_h5(rank >= 0, "Failed to inspect a source HDF5 dataspace");
        if (static_cast<std::size_t>(rank) != dims.size()) {
            return out;
        }
        check_h5(rank == 0 || H5Sget_simple_extent_dims(space.get(), current.data(), most.data()) == rank,
                 "Failed to inspect a source HDF5 dataspace");
    }
    for (std::size_t axis = 0; axis < dims.size(); ++axis) {
        if (most[axis] == H5S_UNLIMITED) out[axis] = H5S_UNLIMITED;
    }
    return out;
}

H5Dataset open_dataset(hid_t parent, const char* name) {
    const H5Guard guard;
    H5Dataset dataset(H5Dopen2(parent, name, H5P_DEFAULT));
    if (!dataset) {
        throw std::runtime_error(std::string("Missing H5AD matrix dataset '") + name + "'");
    }
    return dataset;
}

namespace {

// Open the matrix at ``raw_path`` and describe it: one guarded section.
OpenMatrix open_matrix_handles(hid_t file, const std::string& raw_path) {
    using actionet::h5ad::MatrixEncoding;

    const std::string path = normalize_h5_path(raw_path);
    // Declared before the guard: if a check throws, the identifiers opened so
    // far are closed after the guard is gone, each under its own.
    OpenMatrix out;
    const H5Guard guard;
    const H5I_type_t object_type = actionet::detail::h5::probe_object_type(file, path);
    check_h5(object_type != H5I_BADID, "H5AD matrix path does not exist");

    if (object_type == H5I_DATASET) {
        out.object.reset(H5Dopen2(file, path.c_str(), H5P_DEFAULT));
        check_h5(static_cast<bool>(out.object), "Failed to open dense H5AD matrix");
        const auto dims = dataset_shape(out.object.get());
        if (dims.size() != 2) {
            throw std::runtime_error("Dense H5AD matrix must be two-dimensional");
        }
        require_numeric_type(out.object.get(), "array");
        out.info.encoding = MatrixEncoding::Dense;
        out.info.rows = dims[0];
        out.info.cols = dims[1];
        out.info.nnz = checked_product(dims[0], dims[1], "Dense H5AD element count");
        H5Type type(H5Dget_type(out.object.get()));
        out.info.data_item_size = H5Tget_size(type.get());
        out.info.encoding_type = read_string_attr(out.object.get(), "encoding-type");
        out.info.encoding_version = read_string_attr(out.object.get(), "encoding-version");
        if (out.info.encoding_type != "array" || out.info.encoding_version != "0.2.0") {
            throw std::runtime_error(
                "Unsupported dense H5AD encoding; expected array 0.2.0");
        }
        const auto layout = inspect_layout(out.object.get());
        out.info.chunked = layout.chunked;
        out.info.filtered = layout.filtered;
        append_dataset_info(
            out.info, inspect_dataset_info(out.object.get(), "data"));
        return out;
    }

    if (object_type != H5I_GROUP) {
        throw std::runtime_error("H5AD matrix must be a dataset or sparse group");
    }
    out.group.reset(H5Gopen2(file, path.c_str(), H5P_DEFAULT));
    check_h5(static_cast<bool>(out.group), "Failed to open sparse H5AD matrix");
    out.info.encoding_type = read_string_attr(out.group.get(), "encoding-type");
    out.info.encoding_version = read_string_attr(out.group.get(), "encoding-version");
    if (out.info.encoding_version != "0.1.0") {
        throw std::runtime_error(
            "Unsupported sparse H5AD encoding version; expected 0.1.0");
    }
    if (out.info.encoding_type == "csr_matrix") {
        out.info.encoding = MatrixEncoding::CSR;
    } else if (out.info.encoding_type == "csc_matrix") {
        out.info.encoding = MatrixEncoding::CSC;
    } else {
        throw std::runtime_error(
            "Unsupported sparse H5AD encoding; expected csr_matrix or csc_matrix");
    }

    const auto shape = read_shape_attr(out.group.get());
    out.info.rows = shape[0];
    out.info.cols = shape[1];
    out.data = open_dataset(out.group.get(), "data");
    out.indices = open_dataset(out.group.get(), "indices");
    out.indptr = open_dataset(out.group.get(), "indptr");
    require_numeric_type(out.data.get(), "data");
    require_integer_type(out.indices.get(), "indices");
    require_integer_type(out.indptr.get(), "indptr");
    const auto data_dims = dataset_shape(out.data.get());
    const auto indices_dims = dataset_shape(out.indices.get());
    const auto indptr_dims = dataset_shape(out.indptr.get());
    if (data_dims.size() != 1 || indices_dims.size() != 1 || indptr_dims.size() != 1) {
        throw std::runtime_error("H5AD sparse payload datasets must be one-dimensional");
    }
    if (data_dims[0] != indices_dims[0]) {
        throw std::runtime_error("H5AD sparse data and indices lengths differ");
    }
    const std::uint64_t major = out.info.encoding == MatrixEncoding::CSR
        ? out.info.rows : out.info.cols;
    if (indptr_dims[0] != major + 1) {
        throw std::runtime_error("H5AD sparse indptr length does not match matrix shape");
    }
    out.info.nnz = data_dims[0];
    H5Type data_type(H5Dget_type(out.data.get()));
    H5Type indices_type(H5Dget_type(out.indices.get()));
    H5Type indptr_type(H5Dget_type(out.indptr.get()));
    out.info.data_item_size = H5Tget_size(data_type.get());
    out.info.indices_item_size = H5Tget_size(indices_type.get());
    out.info.indptr_item_size = H5Tget_size(indptr_type.get());
    const auto data_layout = inspect_layout(out.data.get());
    const auto indices_layout = inspect_layout(out.indices.get());
    const auto indptr_layout = inspect_layout(out.indptr.get());
    out.info.chunked = data_layout.chunked || indices_layout.chunked ||
                       indptr_layout.chunked;
    out.info.filtered = data_layout.filtered || indices_layout.filtered ||
                        indptr_layout.filtered;
    append_dataset_info(
        out.info, inspect_dataset_info(out.data.get(), "data"));
    append_dataset_info(
        out.info, inspect_dataset_info(out.indices.get(), "indices"));
    append_dataset_info(
        out.info, inspect_dataset_info(out.indptr.get(), "indptr"));
    return out;
}

} // namespace

} // namespace actionet::detail::h5ad_io

namespace actionet::detail::h5 {

// Declared in chunk_reader.hpp. The identifiers are opened and described in
// one guarded section; the pointers are read in a second one and checked
// outside.
OpenMatrix open_matrix(hid_t file, const std::string& raw_path, bool structural_check) {
    OpenMatrix out = h5ad_io::open_matrix_handles(file, raw_path);
    if (structural_check && out.info.encoding != actionet::h5ad::MatrixEncoding::Dense) {
        auto indptr = read_integer_1d(out.indptr.get());
        if (indptr.empty() || indptr.front() != 0 || indptr.back() != out.info.nnz) {
            throw std::runtime_error("H5AD sparse indptr endpoints are invalid");
        }
        for (std::size_t i = 1; i < indptr.size(); ++i) {
            if (indptr[i] < indptr[i - 1]) {
                throw std::runtime_error("H5AD sparse indptr is not monotonic");
            }
        }
        out.indptr_values = std::move(indptr);
    }
    return out;
}

} // namespace actionet::detail::h5
