#include "io/backed_h5ad/h5ad_matrix_io.hpp"
#include "io/backed_h5ad/lazy_transform.hpp"

#include "_h5_utils.hpp"
#include "block_decode.hpp"
#include "chunk_reader.hpp"
#include "persist_blocks.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Guarded sections (io/h5_guard.hpp) in this file:
//
// - every helper that is a sequence of HDF5 calls takes a guard for its whole
//   body (attributes, shapes, layouts, filters, creation of groups and
//   datasets, one read, one write);
// - the transfer functions take one guard for the setup of the destination,
//   one per read and per write (inside the helpers), one for the flush, and
//   one for the inventory of the result.  Planning, packing, the transform,
//   every conversion of values and the cancellation points are between guards,
//   never inside one;
// - copy_chunks, which moves stored bytes and nothing else, takes one guard for
//   about 32 MB of chunks;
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

namespace {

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
using actionet::detail::h5::read_indices_slice;
using actionet::detail::h5::read_integer_1d;
using actionet::detail::h5::WritebackPacer;
using actionet::backed::BlockBuffer;
using actionet::backed::detail::reserve_buffer;
using actionet::h5::H5Guard;
using Clock = std::chrono::steady_clock;

double elapsed_seconds(Clock::time_point started) {
    return std::chrono::duration<double>(Clock::now() - started).count();
}

using H5File = actionet::detail::h5::File;
using H5Group = actionet::detail::h5::Group;
using H5Dataset = actionet::detail::h5::Dataset;
using H5Space = actionet::detail::h5::Space;
using H5Type = actionet::detail::h5::Type;
using H5Attr = actionet::detail::h5::Attribute;
using H5Property = actionet::detail::h5::Property;

std::string normalize_h5_path(const std::string& path) {
    if (path.empty() || path == "/") {
        throw std::runtime_error("H5AD matrix path must not be empty or '/'");
    }
    return path.front() == '/' ? path : "/" + path;
}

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

H5File open_readonly(const std::string& path, const char* context) {
    return H5File(actionet::detail::h5::open_h5_readonly(path, context));
}

H5File open_readwrite(const std::string& path, const char* context) {
    return H5File(actionet::detail::h5::open_h5_readwrite(path, context));
}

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

std::uint64_t checked_product(hsize_t a, hsize_t b, const char* context) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::runtime_error(std::string(context) + " exceeds uint64 range");
    }
    return static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b);
}

struct DatasetLayout {
    bool chunked = false;
    bool filtered = false;
    std::vector<hsize_t> chunks;
};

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
#if H5_VERSION_GE(1, 10, 0)
        case H5D_VIRTUAL:
            return "virtual";
#endif
        default:
            return "unknown";
    }
}

struct InspectedFilter {
    H5Z_filter_t id = H5Z_FILTER_ERROR;
    unsigned int flags = 0;
    std::string name;
    std::vector<unsigned int> client_data;
    unsigned int config = 0;
};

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

void reset_dataset_inventory(actionet::h5ad::MatrixInfo& matrix) {
    matrix.logical_bytes = 0;
    matrix.stored_bytes = 0;
    matrix.datasets.clear();
}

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

void validate_filter_capability(hid_t source_dataset, bool require_encoder) {
    const H5Guard guard;
    H5Property source_dcpl(H5Dget_create_plist(source_dataset));
    check_h5(static_cast<bool>(source_dcpl), "Failed to inspect source HDF5 filters");
    const int nfilters = H5Pget_nfilters(source_dcpl.get());
    check_h5(nfilters >= 0, "Failed to count source HDF5 filters");
    for (int index = 0; index < nfilters; ++index) {
        const auto filter =
            inspect_filter(source_dcpl.get(), static_cast<unsigned int>(index));
        unsigned int available_config = 0;
        const bool available =
            H5Zfilter_avail(filter.id) > 0 &&
            H5Zget_filter_info(filter.id, &available_config) >= 0;
        const bool can_decode =
            available &&
            (available_config & H5Z_FILTER_CONFIG_DECODE_ENABLED) != 0;
        const bool can_encode =
            available &&
            (available_config & H5Z_FILTER_CONFIG_ENCODE_ENABLED) != 0;
        if (!can_decode || (require_encoder && !can_encode)) {
            throw std::runtime_error(
                "HDF5 filter '" + filter.name +
                "' is unavailable for native " +
                (require_encoder ? "decode/encode" : "decode"));
        }
    }
}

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

void delete_if_exists(hid_t file, const std::string& raw_path) {
    const std::string path = normalize_h5_path(raw_path);
    const H5Guard guard;
    if (H5Lexists(file, path.c_str(), H5P_DEFAULT) > 0) {
        check_h5(H5Ldelete(file, path.c_str(), H5P_DEFAULT) >= 0,
                 "Failed to replace destination HDF5 object");
    }
}

H5Dataset open_dataset(hid_t parent, const char* name) {
    const H5Guard guard;
    H5Dataset dataset(H5Dopen2(parent, name, H5P_DEFAULT));
    if (!dataset) {
        throw std::runtime_error(std::string("Missing H5AD matrix dataset '") + name + "'");
    }
    return dataset;
}

// Open the matrix at ``raw_path`` and describe it: one guarded section.
OpenMatrix open_matrix_handles(hid_t file, const std::string& raw_path) {
    using actionet::h5ad::MatrixEncoding;

    const std::string path = normalize_h5_path(raw_path);
    // Declared before the guard: if a check throws, the identifiers opened so
    // far are closed after the guard is gone, each under its own.
    OpenMatrix out;
    const H5Guard guard;
    H5O_info_t object_info;
#if H5_VERSION_GE(1, 12, 0)
    check_h5(H5Oget_info_by_name(file, path.c_str(), &object_info,
                                 H5O_INFO_BASIC, H5P_DEFAULT) >= 0,
             "H5AD matrix path does not exist");
#else
    check_h5(H5Oget_info_by_name(file, path.c_str(), &object_info,
                                 H5P_DEFAULT) >= 0,
             "H5AD matrix path does not exist");
#endif

    if (object_info.type == H5O_TYPE_DATASET) {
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

    if (object_info.type != H5O_TYPE_GROUP) {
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

namespace actionet::detail::h5 {

// Declared in chunk_reader.hpp. The identifiers are opened and described in
// one guarded section; the pointers are read in a second one and checked
// outside.
OpenMatrix open_matrix(hid_t file, const std::string& raw_path, bool structural_check) {
    OpenMatrix out = open_matrix_handles(file, raw_path);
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

namespace {

using actionet::detail::h5::open_matrix;

void validate_transfer_filters(
    const OpenMatrix& source,
    actionet::h5ad::LayoutPolicy policy) {
    const H5Guard guard;
    const bool require_encoder =
        policy == actionet::h5ad::LayoutPolicy::Preserve;
    if (source.info.encoding == actionet::h5ad::MatrixEncoding::Dense) {
        validate_filter_capability(source.object.get(), require_encoder);
        return;
    }
    validate_filter_capability(source.data.get(), require_encoder);
    validate_filter_capability(source.indices.get(), require_encoder);
    validate_filter_capability(source.indptr.get(), require_encoder);
}

std::vector<std::uint64_t> resolve_axis(
    const actionet::h5ad::AxisSelection& selection,
    std::uint64_t size) {
    if (!selection.indices.has_value()) {
        std::vector<std::uint64_t> out(static_cast<std::size_t>(size));
        std::iota(out.begin(), out.end(), std::uint64_t{0});
        return out;
    }
    std::vector<std::uint64_t> out = *selection.indices;
    for (const auto value : out) {
        if (value >= size) {
            throw std::out_of_range("H5AD matrix selection index is out of bounds");
        }
    }
    return out;
}

bool strictly_increasing(const std::vector<std::uint64_t>& values) {
    for (std::size_t i = 1; i < values.size(); ++i) {
        if (values[i] <= values[i - 1]) {
            return false;
        }
    }
    return true;
}

bool is_identity(const std::vector<std::uint64_t>& selection, std::uint64_t size) {
    if (selection.size() != static_cast<std::size_t>(size)) {
        return false;
    }
    for (std::size_t i = 0; i < selection.size(); ++i) {
        if (selection[i] != i) {
            return false;
        }
    }
    return true;
}

std::uint64_t checked_bytes(std::uint64_t count, std::size_t item_size) {
    if (item_size != 0 && count > std::numeric_limits<std::uint64_t>::max() / item_size) {
        throw std::runtime_error("H5AD transfer byte count overflow");
    }
    return count * static_cast<std::uint64_t>(item_size);
}

// The transfers work on slices: rows of a CSR or dense matrix, columns of a CSC matrix.
// Positions and lengths below are in values, or in rows of a dense matrix.

// A range of the source that is read at once.
struct ReadSpan {
    std::uint64_t major_start = 0;
    std::uint64_t major_end = 0;
    std::uint64_t start = 0;
    std::uint64_t stop = 0;
    std::uint64_t slices = 0;     // selected ones, each counted once
    std::uint64_t at = 0;         // length of the spans before it
    std::size_t order_begin = 0;  // its slices, with repeats, in SliceBatch::file_order
    std::size_t order_end = 0;
};

// The slices [begin, end) of a selection, in its order, and where they are in the spans.
struct SliceBatch {
    std::size_t begin = 0;
    std::size_t end = 0;
    std::vector<std::uint64_t> offsets;  // of the slices, if they were packed whole; one more than slices
    std::vector<std::uint64_t> from;     // of each slice in the spans, one after the other
    std::vector<ReadSpan> spans;         // ascending and disjoint
    std::uint64_t read = 0;              // length of all spans
    std::vector<std::pair<std::uint64_t, std::size_t>> file_order;  // (slice, its number in the batch)
};

// Cuts a selection into batches and plans their reads: every slice once, in file order.
struct ReadPlanner {
    const std::vector<std::uint64_t>& indptr;
    const std::vector<std::uint64_t>& selection;
    std::uint64_t max_span;             // only a single slice may be longer
    std::uint64_t max_read;             // the same for all spans of a batch
    std::size_t max_slices;             // of a batch
    std::uint64_t max_gap;              // costs as much to read as one more read call
    std::vector<std::uint64_t> chunks;  // lengths of chunks that HDF5 loads as a whole

    // Whether to read what is between two slices instead of reading them apart.
    bool joins(std::uint64_t stop, std::uint64_t start) const {
        return start - stop <= max_gap ||
               std::any_of(chunks.begin(), chunks.end(), [&](std::uint64_t chunk) {
                   return (stop - 1) / chunk == start / chunk;
               });
    }

    // The batch that starts at `begin`: as many slices as can be read together and hold at
    // most `most` values, and at least one.
    void plan(std::size_t begin, std::uint64_t most, SliceBatch& batch) const {
        batch.begin = begin;
        batch.offsets.assign(1, 0);
        batch.file_order.clear();
        // What the spans below take: the selected values and, while the selection ascends,
        // the gaps to join. The gaps of any other selection are not known yet; they get the
        // room that is left.
        std::uint64_t selected = 0;
        std::uint64_t gaps = 0;
        std::uint64_t last_start = 0;
        std::uint64_t last_stop = 0;
        bool ascending = true;
        std::size_t end = begin;
        for (; end < selection.size() && end - begin < max_slices; ++end) {
            const std::uint64_t start = indptr[selection[end]];
            const std::uint64_t stop = indptr[selection[end] + 1];
            const std::uint64_t length = stop - start;
            if (length > 0) {
                const bool first = selected == 0;
                const bool repeated = !first && start == last_start;
                ascending = ascending && (first || start >= last_start);
                if (!ascending) gaps = 0;
                const std::uint64_t added = repeated ? 0 : length;
                std::uint64_t gap = 0;
                if (ascending && !first && !repeated && joins(last_stop, start)) {
                    gap = start - last_stop;
                }
                if (selected + added + gaps + gap > max_read) gap = 0;
                if (!first && ((added > 0 && selected + added + gaps > max_read) ||
                               batch.offsets.back() + length > most)) {
                    break;
                }
                selected += added;
                gaps += gap;
                last_start = start;
                last_stop = stop;
            }
            batch.offsets.push_back(batch.offsets.back() + length);
            batch.file_order.emplace_back(selection[end], end - begin);
        }
        batch.end = end;

        if (!std::is_sorted(batch.file_order.begin(), batch.file_order.end())) {
            std::sort(batch.file_order.begin(), batch.file_order.end());
        }
        selected = 0;
        for (std::size_t i = 0; i < batch.file_order.size(); ++i) {
            const std::uint64_t major = batch.file_order[i].first;
            if (i == 0 || major != batch.file_order[i - 1].first) {
                selected += indptr[major + 1] - indptr[major];
            }
        }
        std::uint64_t spare = max_read > selected ? max_read - selected : 0;
        batch.from.assign(end - begin, 0);
        batch.spans.clear();
        batch.read = 0;
        for (std::size_t i = 0; i < batch.file_order.size(); ++i) {
            const auto& [major, position] = batch.file_order[i];
            const std::uint64_t start = indptr[major];
            const std::uint64_t stop = indptr[major + 1];
            if (start == stop) {
                continue;
            }
            const bool repeated = !batch.spans.empty() && batch.spans.back().major_end == major + 1;
            if (!repeated) {
                bool joined = false;
                if (!batch.spans.empty()) {
                    const ReadSpan& last = batch.spans.back();
                    const std::uint64_t gap = start - last.stop;
                    joined = stop - last.start <= max_span && gap <= spare && joins(last.stop, start);
                    if (joined) spare -= gap;
                }
                if (!joined) {
                    batch.spans.push_back({major, major, start, start, 0, batch.read, i, i});
                }
                ReadSpan& span = batch.spans.back();
                batch.read += stop - span.stop;
                span.major_end = major + 1;
                span.stop = stop;
                ++span.slices;
            }
            ReadSpan& span = batch.spans.back();
            span.order_end = i + 1;
            batch.from[position] = span.at + (start - span.start);
        }
    }
};

// f(slice, skip, length) for the parts of the slices that hold the values [begin, end) of a
// batch: `length` values of its slice number `slice`, after the first `skip`.
template <class F>
void for_slice_parts(const SliceBatch& batch, std::uint64_t begin, std::uint64_t end, F&& f) {
    const auto& offsets = batch.offsets;
    std::size_t slice = static_cast<std::size_t>(
        std::upper_bound(offsets.begin(), offsets.end(), begin) - offsets.begin()) - 1;
    for (std::uint64_t i = begin; i < end; ++slice) {
        const std::uint64_t stop = std::min(end, offsets[slice + 1]);
        if (stop > i) {
            f(slice, i - offsets[slice], stop - i);
        }
        i = stop;
    }
}

// Read a span with read(), which makes `calls` HDF5 reads, and account for it. A batch can
// decompress the whole file, so every read has a cancellation point.
template <class Read>
void read_span(const ReadSpan& span, std::uint64_t values_per_unit, std::size_t bytes_per_value,
               std::uint64_t calls, bool collect, actionet::h5ad::TransferStats& stats, Read&& read) {
    actionet::cancellation_point();
    const auto started = Clock::now();
    read();
    const double seconds = elapsed_seconds(started);
    const std::uint64_t values = (span.stop - span.start) * values_per_unit;
    const std::uint64_t bytes = checked_bytes(values, bytes_per_value);
    stats.source_read_seconds += seconds;
    stats.source_bytes_read += bytes;
    stats.hdf5_read_calls += calls;
    ++stats.span_count;
    if (collect) {
        stats.spans.push_back({span.major_start, span.major_end, span.slices, values, bytes, seconds, 0.0});
    }
}

// Account for the packing of a batch. Its spans share the time by their length.
void add_packing_time(const SliceBatch& batch, double seconds, bool collect, actionet::h5ad::TransferStats& stats) {
    stats.packing_seconds += seconds;
    if (collect) {
        for (std::size_t i = 0; i < batch.spans.size(); ++i) {
            const ReadSpan& span = batch.spans[i];
            stats.spans[stats.spans.size() - batch.spans.size() + i].packing_seconds =
                seconds * static_cast<double>(span.stop - span.start) / static_cast<double>(batch.read);
        }
    }
}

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

H5Dataset create_1d_dataset(
    hid_t parent,
    const char* name,
    hid_t file_type,
    hid_t source_dataset,
    std::uint64_t initial_size,
    bool extendable,
    actionet::h5ad::LayoutPolicy policy,
    bool written_in_chunks = false) {
    const hsize_t dims[1] = {static_cast<hsize_t>(initial_size)};
    const hsize_t maxdims[1] = {extendable ? H5S_UNLIMITED :
                                static_cast<hsize_t>(initial_size)};
    const H5Guard guard;
    H5Space space(H5Screate_simple(1, dims, extendable ? maxdims : nullptr));
    check_h5(static_cast<bool>(space), "Failed to create destination HDF5 dataspace");
    H5Property dcpl = dataset_dcpl(source_dataset, {dims[0]}, extendable, policy);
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

// Reopen a chunked 1-D dataset of the source for reads of large pieces.  It has to
// be closed first: HDF5 keeps the cache of an open dataset, whatever a second open
// asks for.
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

// Elements (rows of a dense matrix) of one batch of a transform that writes
// `dataset`: as many as fit kTransformBatchBytes, in whole chunks if at least one
// fits.  A larger chunk that is filtered gets a batch of its own if it fits
// `max_bytes`: every batch that touches a part of it would decompress and
// compress all of it.
std::uint64_t transform_batch(hid_t dataset, std::size_t max_bytes, std::size_t bytes_per_element,
                              std::uint64_t max_elements = std::numeric_limits<std::uint64_t>::max()) {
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

// The end of every writer, with all written datasets still open: hands what HDF5
// holds to the system and that to the disk, while the transfer owns the file. A
// write that failed is thrown here. The caller still syncs the closed file
// before it publishes it.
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

// The memory type for stored indices: the stored class and sign, with 32 or 64 bits.
enum class IndexMemory { Int32, UInt32, Int64, UInt64 };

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

hid_t index_memory_type(IndexMemory memory) {
    switch (memory) {
        case IndexMemory::Int32: return H5T_NATIVE_INT32;
        case IndexMemory::UInt32: return H5T_NATIVE_UINT32;
        case IndexMemory::Int64: return H5T_NATIVE_INT64;
        case IndexMemory::UInt64: break;
    }
    return H5T_NATIVE_UINT64;
}

std::size_t index_memory_size(IndexMemory memory) {
    return memory == IndexMemory::Int32 || memory == IndexMemory::UInt32 ? sizeof(std::int32_t) : sizeof(std::int64_t);
}

// Read indices as they are, into `buffer`.
void read_index_batch(hid_t dataset, IndexMemory memory, std::uint64_t start, std::uint64_t count, void* buffer) {
    read_1d_slice_raw(dataset, index_memory_type(memory), start, count, buffer, "Failed to read sparse indices slice");
}

// The types of indices that are written: in memory, and in the file.
template <class Out>
hid_t native_index_type() {
    return sizeof(Out) == sizeof(std::int32_t) ? H5T_NATIVE_INT32 : H5T_NATIVE_INT64;
}

template <class Out>
hid_t stored_index_type() {
    return sizeof(Out) == sizeof(std::int32_t) ? H5T_STD_I32LE : H5T_STD_I64LE;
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

// A sparse matrix that is being written. Its datasets stay open until finish_destination():
// closing one writes its compressed chunks, and a failure of that would be lost.
struct SparseDestination {
    H5Group parent;
    H5Group group;
    H5Dataset data;
    H5Dataset indices;
    H5Dataset indptr;
};

// The group and its attributes, in place of what is at `path`.
SparseDestination create_sparse_destination(hid_t file, const std::string& path, bool is_csr,
                                            std::uint64_t rows, std::uint64_t cols) {
    SparseDestination out;
    const H5Guard guard;
    delete_if_exists(file, path);
    const auto [parent_path, name] = split_parent_name(path);
    out.parent = ensure_group(file, parent_path);
    out.group.reset(H5Gcreate2(out.parent.get(), name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
    check_h5(static_cast<bool>(out.group), "Failed to create destination H5AD sparse group");
    write_string_attr(out.group.get(), "encoding-type", is_csr ? "csr_matrix" : "csc_matrix");
    write_string_attr(out.group.get(), "encoding-version", "0.1.0");
    write_shape_attr(out.group.get(), rows, cols);
    return out;
}

// Bytes per value in the file.
std::size_t stored_width(hid_t dataset) {
    const H5Guard guard;
    H5Type type(H5Dget_type(dataset));
    check_h5(static_cast<bool>(type), "Failed to inspect HDF5 dataset type");
    return H5Tget_size(type.get());
}

bool fits_int32(std::uint64_t value) {
    return value <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
}

// A dense matrix of `type`, in place of what is at `path`: one guarded section.
H5Dataset create_dense_destination(hid_t file, const std::string& path, hid_t type, hid_t source_dataset,
                                   std::uint64_t rows, std::uint64_t cols, actionet::h5ad::LayoutPolicy policy) {
    const hsize_t dims[2] = {static_cast<hsize_t>(rows), static_cast<hsize_t>(cols)};
    H5Dataset out;
    const H5Guard guard;
    delete_if_exists(file, path);
    const auto [parent_path, name] = split_parent_name(path);
    const H5Group parent = ensure_group(file, parent_path);
    H5Space space(H5Screate_simple(2, dims, nullptr));
    H5Property dcpl = dataset_dcpl(source_dataset, {dims[0], dims[1]}, false, policy);
    out.reset(H5Dcreate2(parent.get(), name.c_str(), type, space.get(), H5P_DEFAULT, dcpl.get(), H5P_DEFAULT));
    check_h5(static_cast<bool>(out), "Failed to create dense destination H5AD matrix");
    write_string_attr(out.get(), "encoding-type", "array");
    write_string_attr(out.get(), "encoding-version", "0.2.0");
    return out;
}

// Create and write the offsets of the slices, with 32 bits if they fit: one guarded section.
void write_indptr(const OpenMatrix& source, const std::vector<long long>& offsets,
                  actionet::h5ad::LayoutPolicy policy, SparseDestination& destination,
                  actionet::h5ad::TransferStats& stats) {
    const auto started = Clock::now();
    const hsize_t dims[1] = {static_cast<hsize_t>(offsets.size())};
    const H5Guard guard;
    H5Space space(H5Screate_simple(1, dims, nullptr));
    H5Property dcpl = dataset_dcpl(source.indptr.get(), {dims[0]}, false, policy);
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

// The inventory of a matrix that was written, from its datasets: one guarded section.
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

// The buffer of an output dataset. The team packs behind the values that wait for the
// rest of their chunk, and write() passes on whole chunks: of values, or of the rows of a
// dense matrix.
class PayloadWriter {
public:
    // `capacity` is the share of the budget, in rows or values; `most` is the length of the
    // whole output, if it is known to be shorter.
    PayloadWriter(hid_t dataset, hid_t memory_type, std::size_t width, std::uint64_t cols, bool extendable,
                  std::uint64_t capacity, std::uint64_t most)
        : dataset_(dataset), memory_type_(memory_type), width_(width), cols_(cols), extendable_(extendable),
          capacity_(std::max<std::uint64_t>(1, std::min(capacity, most))) {
        const DatasetLayout layout = inspect_layout(dataset);
        // A chunk that takes most of the buffer is written in parts.
        if (layout.chunked && layout.chunks[0] <= capacity / 2) chunk_ = layout.chunks[0];
        reserve_buffer(buffer_, bytes(capacity_));
    }

    // Values that fit behind the waiting ones.
    std::uint64_t room() const { return capacity_ - waiting_; }
    std::uint64_t written() const { return written_; }
    std::size_t buffer_bytes() const { return buffer_.capacity(); }
    unsigned char* next() { return static_cast<unsigned char*>(buffer_.data()) + bytes(waiting_); }

    // Make room for `count` values that do not fit. No value may wait.
    void grow(std::uint64_t count) {
        capacity_ = count;
        reserve_buffer(buffer_, bytes(count));
    }

    // Take over `added` values that were packed at next(), and write what fills chunks, or
    // everything. Returns the bytes written.
    std::uint64_t write(std::uint64_t added, bool everything) {
        waiting_ += added;
        const std::uint64_t end = written_ + waiting_;
        const std::uint64_t whole = everything ? end : end - end % chunk_;
        if (whole <= written_) return 0;
        const std::uint64_t count = whole - written_;
        if (cols_ > 0) {
            write_dense_rows(dataset_, memory_type_, written_, count, cols_, buffer_.data());
        } else {
            write_1d(dataset_, memory_type_, written_, count, buffer_.data(), extendable_);
        }
        written_ = whole;
        waiting_ -= count;
        auto* values = static_cast<unsigned char*>(buffer_.data());
        std::memmove(values, values + bytes(count), bytes(waiting_));
        return bytes(count);
    }

private:
    std::size_t bytes(std::uint64_t count) const { return static_cast<std::size_t>(checked_bytes(count, width_)); }

    hid_t dataset_;
    hid_t memory_type_;
    std::size_t width_;   // bytes per value, or per row
    std::uint64_t cols_;  // of a dense matrix, else 0
    bool extendable_;
    std::uint64_t chunk_ = 1;
    std::uint64_t capacity_;
    std::uint64_t waiting_ = 0;
    std::uint64_t written_ = 0;
    BlockBuffer buffer_;
};

// PayloadWriter::write for the datasets of an output, with the pacing of the writeback.
void write_packed(std::initializer_list<PayloadWriter*> writers, std::uint64_t added, bool everything,
                  WritebackPacer& writeback, actionet::h5ad::TransferStats& stats) {
    for (PayloadWriter* writer : writers) {
        const auto write_started = Clock::now();
        const std::uint64_t bytes = writer->write(added, everything);
        stats.destination_write_seconds += elapsed_seconds(write_started);
        if (bytes == 0) continue;
        ++stats.hdf5_write_calls;
        const auto writeback_started = Clock::now();
        writeback.wrote(bytes);
        stats.destination_fsync_seconds += elapsed_seconds(writeback_started);
    }
}

// f(std::integral_constant<std::size_t, W>) with W the width of a value in bytes, or 0 for
// a width without a case of its own.
template <class F>
void visit_width(std::size_t width, F&& f) {
    switch (width) {
        case 1: f(std::integral_constant<std::size_t, 1>{}); return;
        case 2: f(std::integral_constant<std::size_t, 2>{}); return;
        case 4: f(std::integral_constant<std::size_t, 4>{}); return;
        case 8: f(std::integral_constant<std::size_t, 8>{}); return;
        default: f(std::integral_constant<std::size_t, 0>{}); return;
    }
}

template <std::size_t W>
void copy_value(unsigned char* to, std::uint64_t to_index, const unsigned char* from, std::uint64_t from_index,
                std::size_t width) {
    if constexpr (W > 0) {
        std::memcpy(to + to_index * W, from + from_index * W, W);
    } else {
        std::memcpy(to + to_index * width, from + from_index * width, width);
    }
}

// Where the indices of a minor axis are in the output.
template <class Out>
class MinorMap {
public:
    MinorMap(const std::vector<std::uint64_t>& selection, std::uint64_t extent) {
        const auto n = static_cast<std::size_t>(extent);
        only_.assign(n, Out{-1});
        std::vector<std::uint64_t> counts(n + 1, 0);
        for (std::size_t position = 0; position < selection.size(); ++position) {
            const auto index = static_cast<std::size_t>(selection[position]);
            only_[index] = static_cast<Out>(position);
            most_ = std::max(most_, ++counts[index + 1]);
        }
        if (most_ <= 1) return;
        std::partial_sum(counts.begin(), counts.end(), counts.begin());
        first_ = counts;
        positions_.resize(selection.size());
        for (std::size_t position = 0; position < selection.size(); ++position) {
            positions_[counts[static_cast<std::size_t>(selection[position])]++] = static_cast<Out>(position);
        }
    }

    // The most output values of one source value.
    std::uint64_t most() const { return most_; }

    // Output values of `count` source values with these indices.
    template <class Index>
    std::uint64_t kept(const Index* indices, std::uint64_t count) const {
        std::uint64_t out = 0;
        if (first_.empty()) {
            for (std::uint64_t i = 0; i < count; ++i) out += only_[indices[i]] >= 0;
        } else {
            for (std::uint64_t i = 0; i < count; ++i) out += first_[indices[i] + 1] - first_[indices[i]];
        }
        return out;
    }

    // Pack the kept ones of `count` source values from position `to` of the output on, at
    // most up to `end`. In stored order; a repeated index gives its value once for each
    // position, in ascending order. Returns the next position.
    template <std::size_t W, class Index>
    std::uint64_t pack(const Index* indices, const unsigned char* values, std::uint64_t count, std::size_t width,
                       Out* out_indices, unsigned char* out_values, std::uint64_t to, std::uint64_t end) const {
        if (first_.empty()) {
            // Without a branch per value: one that is not kept is overwritten by the next.
            for (std::uint64_t i = 0; i < count && to < end; ++i) {
                const Out position = only_[indices[i]];
                out_indices[to] = position;
                copy_value<W>(out_values, to, values, i, width);
                to += position >= 0;
            }
            return to;
        }
        for (std::uint64_t i = 0; i < count; ++i) {
            for (std::uint64_t p = first_[indices[i]]; p < first_[indices[i] + 1]; ++p, ++to) {
                out_indices[to] = positions_[p];
                copy_value<W>(out_values, to, values, i, width);
            }
        }
        return to;
    }

private:
    std::vector<Out> only_;             // the output position, or -1
    std::vector<std::uint64_t> first_;  // if an index repeats: its positions are positions_[first_[i], first_[i + 1])
    std::vector<Out> positions_;
    std::uint64_t most_ = 1;
};

// Copy indices as `Out`. One beyond that type becomes its largest value, as in a conversion
// by HDF5; the callers check for it where an error is wanted.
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

// Write the selected slices of a compressed matrix, with the selected indices of the other
// axis; `Out` is the type of the output's indices. One loop for every selection:
//
// 1. read the slices of a batch, each once and in file order (ReadPlanner);
// 2. check the indices and count what is kept, on the team, block by block: that gives
//    the place of every block in the output;
// 3. pack the blocks on the team, in the order of the selection;
// 4. write whole chunks. What is left waits for the next batch.
//
// Half of the budget holds what is read, the other half what is packed.
template <class Out>
actionet::h5ad::TransferStats transfer_compressed(
    OpenMatrix& source,
    hid_t destination_file,
    const std::string& destination_path,
    const std::vector<std::uint64_t>& majors,
    const std::vector<std::uint64_t>& minors,
    const actionet::h5ad::TransferOptions& options) {
    using actionet::h5ad::MatrixEncoding;

    const auto planning_started = Clock::now();
    const bool is_csr = source.info.encoding == MatrixEncoding::CSR;
    const std::uint64_t source_minor = is_csr ? source.info.cols : source.info.rows;
    const std::uint64_t output_rows = is_csr ? majors.size() : minors.size();
    const std::uint64_t output_cols = is_csr ? minors.size() : majors.size();
    const bool whole_slices = is_identity(minors, source_minor);
    const auto& indptr = source.indptr_values;  // read by open_matrix
    std::uint64_t selected = 0;
    for (const auto major : majors) {
        selected += indptr[major + 1] - indptr[major];
    }

    const IndexMemory stored_index = index_memory(source.indices.get());
    const std::size_t value_width = source.info.data_item_size;
    const std::size_t index_width = index_memory_size(stored_index);
    const std::size_t source_width = value_width + source.info.indices_item_size;
    // The checks of the indices are left out where they are copied as they are.
    const bool check_indices = !whole_slices || !strictly_increasing(majors) ||
                               source.info.indices_item_size != sizeof(Out);
    const std::optional<MinorMap<Out>> minor_map =
        whole_slices ? std::nullopt : std::make_optional<MinorMap<Out>>(minors, source_minor);

    actionet::h5ad::TransferStats stats;
    stats.source = source.info;
    stats.selected_source_bytes = minors.empty() ? 0 : checked_bytes(selected, source_width);
    stats.planning_seconds = elapsed_seconds(planning_started);

    SparseDestination destination =
        create_sparse_destination(destination_file, destination_path, is_csr, output_rows, output_cols);
    H5Type value_type;
    {
        const H5Guard guard;
        value_type.reset(H5Dget_type(source.data.get()));
        check_h5(static_cast<bool>(value_type), "Failed to inspect source sparse data dtype");
        const std::uint64_t size = whole_slices ? selected : 0;
        destination.data = create_1d_dataset(
            destination.group.get(), "data", value_type.get(), source.data.get(),
            size, !whole_slices, options.layout_policy, true);
        destination.indices = create_1d_dataset(
            destination.group.get(), "indices", stored_index_type<Out>(),
            source.indices.get(), size, !whole_slices, options.layout_policy, true);
        reopen_for_chunk_reads(source, "data", source.data);
        reopen_for_chunk_reads(source, "indices", source.indices);
    }

    const std::size_t half = options.max_buffer_bytes / 2;
    const std::uint64_t read_capacity = std::max<std::uint64_t>(1, half / (value_width + index_width));
    const std::uint64_t pack_capacity = std::max<std::uint64_t>(1, half / (value_width + sizeof(Out)));
    const std::uint64_t repeats = minor_map ? minor_map->most() : 1;
    const std::uint64_t most = selected > pack_capacity / repeats ? pack_capacity : selected * repeats;
    PayloadWriter values(destination.data.get(), value_type.get(), value_width, 0, !whole_slices, pack_capacity, most);
    PayloadWriter indices(destination.indices.get(), native_index_type<Out>(), sizeof(Out), 0, !whole_slices,
                          pack_capacity, most);
    // Blocks of source values: what one gives fits the buffers of the writers.
    const std::uint64_t block_size = std::clamp<std::uint64_t>(pack_capacity / repeats, 1, kValueBlock);

    ReadPlanner planner{indptr, majors, read_capacity, read_capacity, options.max_rows_per_batch,
                        options.gap_merge_bytes / source_width, {}};
    for (const hid_t dataset : {source.data.get(), source.indices.get()}) {
        const DatasetLayout layout = inspect_layout(dataset);
        if (layout.chunked && layout.filtered) planner.chunks.push_back(layout.chunks[0]);
    }

    const actionet::ExecutionPolicy team;
    WritebackPacer writeback(destination_file);
    BlockBuffer value_buffer;
    BlockBuffer index_buffer;
    SliceBatch batch;
    std::vector<std::uint64_t> placed;  // values that the blocks before a block give
    std::vector<std::uint64_t> kept;    // values that a slice gives in the block of its last value, up to that
    std::vector<long long> offsets(1, 0);
    offsets.reserve(majors.size() + 1);

    while (batch.end < majors.size() && !minors.empty()) {
        const auto plan_started = Clock::now();
        planner.plan(batch.end, whole_slices ? std::min(values.room(), indices.room())
                                             : std::numeric_limits<std::uint64_t>::max(), batch);
        stats.planning_seconds += elapsed_seconds(plan_started);

        const std::uint64_t reserved = std::max(batch.read, std::min(read_capacity, source.info.nnz));
        auto* source_values = static_cast<unsigned char*>(reserve_buffer(
            value_buffer, static_cast<std::size_t>(checked_bytes(reserved, value_width))));
        auto* source_indices = static_cast<unsigned char*>(reserve_buffer(
            index_buffer, static_cast<std::size_t>(checked_bytes(reserved, index_width))));
        for (const ReadSpan& span : batch.spans) {
            read_span(span, 1, source_width, 2, options.collect_span_stats, stats, [&] {
                read_1d_slice_raw(source.data.get(), value_type.get(), span.start, span.stop - span.start,
                                  source_values + span.at * value_width, "Failed to read HDF5 dataset span");
                read_index_batch(source.indices.get(), stored_index, span.start, span.stop - span.start,
                                 source_indices + span.at * index_width);
            });
        }

        auto packing_started = Clock::now();
        double packing_seconds = 0.0;
        const std::uint64_t n = batch.offsets.back();
        const std::uint64_t n_blocks = (n + block_size - 1) / block_size;
        placed.assign(static_cast<std::size_t>(n_blocks) + 1, 0);
        kept.assign(batch.offsets.size(), 0);
        IndexFaults faults;
        const auto examine = [&](std::uint64_t block) {
            const std::uint64_t begin = block * block_size;
            const std::uint64_t end = std::min(n, begin + block_size);
            if (whole_slices) placed[block + 1] = end - begin;
            if (!check_indices) return;
            visit_index_batch(stored_index, source_indices, [&](const auto* from) {
                std::uint64_t count = 0;
                for_slice_parts(batch, begin, end, [&](std::size_t slice, std::uint64_t skip, std::uint64_t length) {
                    const auto* part = from + batch.from[slice] + skip;
                    if (!faults.check(part, length, &source_minor) || whole_slices) return;
                    count += minor_map->kept(part, length);
                    if (batch.offsets[slice] + skip + length == batch.offsets[slice + 1]) kept[slice] = count;
                });
                if (!whole_slices) placed[block + 1] = count;
            });
        };
        for_blocks(n_blocks, check_indices ? n : 0, team, examine);
        faults.raise(kIndexOutside);
        std::partial_sum(placed.begin(), placed.end(), placed.begin());

        const long long before = offsets.back();
        if (placed.back() > static_cast<std::uint64_t>(std::numeric_limits<long long>::max() - before)) {
            throw std::runtime_error("Destination H5AD sparse indptr exceeds int64");
        }
        for (std::size_t slice = 0; slice + 1 < batch.offsets.size(); ++slice) {
            const std::uint64_t stop = batch.offsets[slice + 1];
            if (stop == batch.offsets[slice]) {
                offsets.push_back(offsets.back());
            } else {
                offsets.push_back(before + static_cast<long long>(
                    whole_slices ? stop : placed[(stop - 1) / block_size] + kept[slice]));
            }
        }

        // As many blocks at a time as fit behind the values that wait: normally all.
        for (std::uint64_t first = 0; first < n_blocks;) {
            const std::uint64_t room = std::min(values.room(), indices.room());
            std::uint64_t last = first;
            while (last < n_blocks && placed[last + 1] - placed[first] <= room) ++last;
            if (last == first) {
                packing_seconds += elapsed_seconds(packing_started);
                write_packed({&values, &indices}, 0, true, writeback, stats);
                packing_started = Clock::now();
                const std::uint64_t count = placed[first + 1] - placed[first];
                if (count > pack_capacity) {
                    values.grow(count);
                    indices.grow(count);
                }
                continue;
            }
            auto* out_values = values.next();
            auto* out_indices = reinterpret_cast<Out*>(indices.next());
            for_blocks(last - first, placed[last] - placed[first], team, [&](std::uint64_t i) {
                const std::uint64_t block = first + i;
                const std::uint64_t begin = block * block_size;
                std::uint64_t to = placed[block] - placed[first];
                const std::uint64_t end = placed[block + 1] - placed[first];
                visit_index_batch(stored_index, source_indices, [&](const auto* from) {
                    visit_width(value_width, [&](auto width) {
                        for_slice_parts(batch, begin, std::min(n, begin + block_size), [&](
                            std::size_t slice, std::uint64_t skip, std::uint64_t length) {
                            const std::uint64_t at = batch.from[slice] + skip;
                            if (whole_slices) {
                                std::memcpy(out_values + to * value_width, source_values + at * value_width,
                                            static_cast<std::size_t>(length) * value_width);
                                copy_indices(out_indices + to, from + at, length);
                                to += length;
                            } else {
                                to = minor_map->template pack<decltype(width)::value>(
                                    from + at, source_values + at * value_width, length, value_width,
                                    out_indices, out_values, to, end);
                            }
                        });
                    });
                });
            });
            packing_seconds += elapsed_seconds(packing_started);
            write_packed({&values, &indices}, placed[last] - placed[first], false, writeback, stats);
            packing_started = Clock::now();
            first = last;
        }
        packing_seconds += elapsed_seconds(packing_started);
        add_packing_time(batch, packing_seconds, options.collect_span_stats, stats);
        stats.peak_buffer_bytes = std::max<std::uint64_t>(
            stats.peak_buffer_bytes, value_buffer.capacity() + index_buffer.capacity() +
                                         values.buffer_bytes() + indices.buffer_bytes());
    }
    write_packed({&values, &indices}, 0, true, writeback, stats);
    if (minors.empty()) {
        offsets.assign(majors.size() + 1, 0);
    }
    if (offsets.size() != majors.size() + 1) {
        throw std::runtime_error("Internal H5AD transfer indptr length mismatch");
    }

    write_indptr(source, offsets, options.layout_policy, destination, stats);
    finish_destination(destination_file, stats);
    const std::uint64_t nnz = values.written();
    stats.destination_bytes_written =
        checked_bytes(nnz, value_width + sizeof(Out)) +
        checked_bytes(offsets.size(), stored_width(destination.indptr.get()));
    stats.gap_bytes_read = stats.source_bytes_read > stats.selected_source_bytes
        ? stats.source_bytes_read - stats.selected_source_bytes : 0;
    describe_destination(destination, output_rows, output_cols, nnz, stats);
    return stats;
}

// Bytes of the buffers for a contiguous dense matrix, if the caller's limit is not lower.
constexpr std::size_t kContiguousBatchBytes = std::size_t{32} << 20;

// Write the selected rows and columns of a dense matrix: the loop of transfer_compressed with
// rows in place of values. The place of a row in the output is known before it is read, so a
// batch is packed span by span, and rows of one row of chunks are always read together.
actionet::h5ad::TransferStats transfer_dense(
    const OpenMatrix& source,
    hid_t destination_file,
    const std::string& destination_path,
    const std::vector<std::uint64_t>& rows,
    const std::vector<std::uint64_t>& cols,
    const actionet::h5ad::TransferOptions& options) {
    const auto planning_started = Clock::now();
    const bool whole_rows = is_identity(cols, source.info.cols);
    const std::size_t value_width = source.info.data_item_size;
    const auto source_row = static_cast<std::size_t>(checked_bytes(source.info.cols, value_width));
    const auto output_row = static_cast<std::size_t>(checked_bytes(cols.size(), value_width));
    if (source_row > std::numeric_limits<std::size_t>::max() - output_row) {
        throw std::runtime_error("Dense H5AD row buffer size overflow");
    }
    if (source_row + output_row > options.max_buffer_bytes) {
        throw std::runtime_error("One dense H5AD row exceeds the configured transfer buffer");
    }

    H5Type value_type;
    {
        const H5Guard guard;
        value_type.reset(H5Dget_type(source.object.get()));
    }
    const H5Dataset destination = create_dense_destination(
        destination_file, destination_path, value_type.get(), source.object.get(),
        rows.size(), cols.size(), options.layout_policy);

    actionet::h5ad::TransferStats stats;
    stats.source = source.info;
    stats.selected_source_bytes = cols.empty() ? 0 : checked_bytes(rows.size(), source_row);

    if (!cols.empty() && !rows.empty()) {
        const DatasetLayout layout = inspect_layout(source.object.get());
        const std::uint64_t chunk_rows = layout.chunked ? layout.chunks[0] : 0;
        // A larger batch is faster only for rows out of order from chunks, which every batch
        // loads again.
        const std::size_t budget = std::max(source_row + output_row, layout.chunked
            ? options.max_buffer_bytes : std::min(options.max_buffer_bytes, kContiguousBatchBytes));
        // A quarter for what is read, or up to half to hold a row of chunks; at least one row.
        const std::uint64_t read_capacity = std::clamp<std::uint64_t>(
            std::max<std::uint64_t>(budget / 4 / source_row, std::min<std::uint64_t>(chunk_rows, budget / 2 / source_row)),
            1, (budget - output_row) / source_row);
        const std::uint64_t pack_capacity = (budget - read_capacity * source_row) / output_row;
        PayloadWriter packed(destination.get(), value_type.get(), output_row, cols.size(), false,
                             pack_capacity, rows.size());
        std::vector<std::uint64_t> row_offsets(static_cast<std::size_t>(source.info.rows) + 1);
        std::iota(row_offsets.begin(), row_offsets.end(), std::uint64_t{0});
        ReadPlanner planner{row_offsets, rows, read_capacity, std::numeric_limits<std::uint64_t>::max(),
                            options.max_rows_per_batch,
                            options.gap_merge_bytes / source_row, {}};
        if (chunk_rows > 0) planner.chunks.push_back(chunk_rows);

        const actionet::ExecutionPolicy team;
        WritebackPacer writeback(destination_file);
        BlockBuffer row_buffer;
        SliceBatch batch;
        stats.planning_seconds = elapsed_seconds(planning_started);
        while (batch.end < rows.size()) {
            const auto plan_started = Clock::now();
            planner.plan(batch.end, packed.room(), batch);
            stats.planning_seconds += elapsed_seconds(plan_started);

            auto* source_rows = static_cast<unsigned char*>(reserve_buffer(
                row_buffer, static_cast<std::size_t>(std::min(read_capacity, source.info.rows)) * source_row));
            auto* output = packed.next();
            for (const ReadSpan& span : batch.spans) {
                read_span(span, source.info.cols, value_width, 1, options.collect_span_stats, stats, [&] {
                    read_2d_rows_raw(source.object.get(), value_type.get(), span.start, span.stop - span.start,
                                     source.info.cols, source_rows, "Failed to read dense source rows");
                });
                const auto packing_started = Clock::now();
                const std::uint64_t n = span.order_end - span.order_begin;
                // A copy of whole rows is too fast for the team unless it is long.
                for_blocks(n, n * cols.size() / (whole_rows ? 16 : 1), team, [&](std::uint64_t i) {
                    const auto& [row, position] = batch.file_order[span.order_begin + i];
                    const unsigned char* from = source_rows + (row - span.start) * source_row;
                    unsigned char* to = output + position * output_row;
                    if (whole_rows) {
                        std::memcpy(to, from, output_row);
                        return;
                    }
                    visit_width(value_width, [&, from, to](auto width) {
                        for (std::size_t col = 0; col < cols.size(); ++col) {
                            copy_value<decltype(width)::value>(to, col, from, cols[col], value_width);
                        }
                    });
                });
                const double packing_seconds = elapsed_seconds(packing_started);
                stats.packing_seconds += packing_seconds;
                if (options.collect_span_stats) stats.spans.back().packing_seconds = packing_seconds;
            }
            stats.peak_buffer_bytes = row_buffer.capacity() + packed.buffer_bytes();
            write_packed({&packed}, batch.end - batch.begin, batch.end == rows.size(), writeback, stats);
        }
    }

    finish_destination(destination_file, stats);
    const std::uint64_t output_elements = checked_product(rows.size(), cols.size(), "Dense destination element count");
    stats.destination_bytes_written = checked_bytes(output_elements, value_width);
    stats.gap_bytes_read = stats.source_bytes_read > stats.selected_source_bytes
        ? stats.source_bytes_read - stats.selected_source_bytes : 0;
    describe_destination({{"data", destination.get()}}, rows.size(), cols.size(), output_elements, stats);
    return stats;
}

// ---------------------------------------------------------------------------
// Copies of whole matrices
// ---------------------------------------------------------------------------

// Chunks that one guarded section copies hold about this many bytes.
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
    const H5Property copy = dataset_dcpl(dataset, dims, false, policy);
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
        if (a.id != b.id || a.client_data != b.client_data) {
            return false;
        }
    }
    // A chunk that was never written reads as the fill value, which can differ.
    hsize_t stored = 0;
    check_h5(H5Dget_num_chunks(dataset, space.get(), &stored) >= 0, "Failed to count HDF5 chunks");
    return stored == chunk_count(dims, chunks);
}

// Copy every chunk as it is stored, with its filter mask. All of them must be allocated.
void copy_chunks(hid_t source, hid_t destination, std::size_t width, WritebackPacer& writeback,
                 actionet::h5ad::TransferStats& stats) {
    const auto dims = dataset_shape(source);
    const auto chunks = inspect_layout(source).chunks;
    const std::uint64_t count = chunk_count(dims, chunks);
    std::uint64_t chunk_bytes = width;
    for (const auto length : chunks) {
        chunk_bytes = checked_bytes(chunk_bytes, static_cast<std::size_t>(length));
    }
    const std::uint64_t per_section = std::max<std::uint64_t>(1, kCopySectionBytes / std::max<std::uint64_t>(1, chunk_bytes));
    std::vector<hsize_t> offset(dims.size(), 0);
    BlockBuffer buffer;
    for (std::uint64_t next = 0; next < count;) {
        actionet::cancellation_point();
        std::uint64_t copied = 0;
        {
            const H5Guard guard;
            for (const std::uint64_t end = std::min(count, next + per_section); next < end; ++next) {
                // Not H5Dget_chunk_info_by_coord: it walks through all chunks before this one.
                hsize_t bytes = 0;
                check_h5(H5Dget_chunk_storage_size(source, offset.data(), &bytes) >= 0 && bytes > 0,
                         "Failed to find a source HDF5 chunk");
                void* stored = reserve_buffer(buffer, static_cast<std::size_t>(std::max<std::uint64_t>(bytes, chunk_bytes)));
                std::uint32_t filter_mask = 0;
                const auto read_started = Clock::now();
#if H5_VERSION_GE(2, 0, 0)
                std::size_t room = buffer.capacity();
                const herr_t status = H5Dread_chunk2(source, H5P_DEFAULT, offset.data(), &filter_mask, stored, &room);
#else
                const herr_t status = H5Dread_chunk(source, H5P_DEFAULT, offset.data(), &filter_mask, stored);
#endif
                check_h5(status >= 0, "Failed to read a source HDF5 chunk");
                const auto write_started = Clock::now();
                stats.source_read_seconds += std::chrono::duration<double>(write_started - read_started).count();
                check_h5(H5Dwrite_chunk(destination, H5P_DEFAULT, filter_mask, offset.data(),
                                        static_cast<std::size_t>(bytes), stored) >= 0,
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
        stats.bytes_copied_raw += copied;
        const auto writeback_started = Clock::now();
        writeback.wrote(copied);
        stats.destination_fsync_seconds += elapsed_seconds(writeback_started);
    }
    stats.peak_buffer_bytes = std::max<std::uint64_t>(stats.peak_buffer_bytes, buffer.capacity());
}

// Copy `count` values or rows in batches: read(start, n), then write(start, n, pack(n)),
// where pack returns the values to write.
template <class Read, class Pack, class Write>
void copy_ranges(std::uint64_t count, std::uint64_t batch, std::size_t source_width, std::size_t output_width,
                 WritebackPacer& writeback, actionet::h5ad::TransferStats& stats, Read&& read, Pack&& pack, Write&& write) {
    for (std::uint64_t start = 0; start < count; start += batch) {
        actionet::cancellation_point();
        const std::uint64_t n = std::min(batch, count - start);
        const auto read_started = Clock::now();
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
    copy_ranges(count, batch, width, width, writeback, stats,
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

// Copy all indices of a matrix as `Out`. With `check` a negative one is an error, and with
// `extent` also one that is not below it.
template <class Out>
void copy_all_indices(OpenMatrix& source, hid_t destination, bool check, const std::uint64_t* extent,
                      std::size_t max_bytes, WritebackPacer& writeback, actionet::h5ad::TransferStats& stats) {
    const IndexMemory stored = index_memory(source.indices.get());
    const std::size_t width = index_memory_size(stored);
    const bool converted = stored != (sizeof(Out) == sizeof(std::int32_t) ? IndexMemory::Int32 : IndexMemory::Int64);
    reopen_for_chunk_reads(source, "indices", source.indices);
    const std::uint64_t batch = transform_batch(destination, max_bytes, width + (converted ? sizeof(Out) : 0));
    const std::uint64_t reserved = std::min(batch, source.info.nnz);
    const actionet::ExecutionPolicy team;
    BlockBuffer buffer;
    BlockBuffer output_buffer;
    void* indices = reserve_buffer(buffer, static_cast<std::size_t>(checked_bytes(reserved, width)));
    auto* output = static_cast<Out*>(
        converted ? reserve_buffer(output_buffer, static_cast<std::size_t>(checked_bytes(reserved, sizeof(Out)))) : indices);
    copy_ranges(source.info.nnz, batch, source.info.indices_item_size, sizeof(Out), writeback, stats,
        [&](std::uint64_t start, std::uint64_t n) {
            read_index_batch(source.indices.get(), stored, start, n, indices);
        },
        [&](std::uint64_t n) {
            IndexFaults faults;
            if (check || converted) {
                visit_index_batch(stored, indices, [&](const auto* from) {
                    for_value_blocks(n, team, [&](std::uint64_t begin, std::uint64_t end) {
                        if (check && !faults.check(from + begin, end - begin, extent)) return;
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
    for (std::uint64_t start = 0; start < source.info.nnz; start += batch) {
        actionet::cancellation_point();
        const std::uint64_t count = std::min(batch, source.info.nnz - start);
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

// Give the output the indices of the matrix at `structure_path`. Its indptr stays its own:
// a structural rewrite of either matrix must not change the other one.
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
            // As in transfer_compressed, indices that keep their width are not checked.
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

// Copy a dense matrix as it is stored. False, with nothing done, if a conversion is needed.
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

// One value of a persisted transform.  At pseudocount 1 this is the lazy
// transform of the backed operators (lazy_transform.hpp), so persisted and
// lazy values are the same doubles, and both match numpy's log1p, which the
// in-memory and Python-engine paths use.  Other pseudocounts have no log1p
// form and keep log(x + pseudocount).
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
    return std::log(output + options.pseudocount) * options.log_scale;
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
    for (std::uint64_t start = 0; start < source.info.nnz; start += batch) {
        actionet::cancellation_point();
        const std::uint64_t count = std::min(batch, source.info.nnz - start);
        auto* values = static_cast<double*>(reserve_buffer(
            value_buffer, static_cast<std::size_t>(checked_bytes(count, sizeof(double)))));
        const auto read_started = Clock::now();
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

} // namespace

namespace actionet::h5ad {

MatrixInfo inspect_matrix(const std::string& file_path,
                          const std::string& group_path) {
    H5File file = open_readonly(file_path, "inspect_matrix");
    return open_matrix(file.get(), group_path, true).info;
}

ValidationReport validate_matrix(const std::string& file_path,
                                 const std::string& group_path,
                                 ValidationLevel level) {
    ValidationReport report;
    try {
        H5File file = open_readonly(file_path, "validate_matrix");
        OpenMatrix matrix = open_matrix(file.get(), group_path, true);
        report.info = matrix.info;
        if (level == ValidationLevel::Full &&
            matrix.info.encoding != MatrixEncoding::Dense) {
            const auto indices = read_integer_1d(matrix.indices.get());
            const std::uint64_t minor =
                matrix.info.encoding == MatrixEncoding::CSR
                ? matrix.info.cols : matrix.info.rows;
            for (const auto index : indices) {
                if (index >= minor) {
                    throw std::runtime_error(kIndexOutside);
                }
            }
            report.indices_scanned = indices.size();
        }
        report.valid = true;
    } catch (const std::exception& error) {
        report.valid = false;
        report.error = error.what();
    }
    return report;
}

TransferStats subset_matrix(const std::string& source_file_path,
                            const std::string& source_group_path,
                            const std::string& destination_file_path,
                            const std::string& destination_group_path,
                            const AxisSelection& row_selection,
                            const AxisSelection& column_selection,
                            const TransferOptions& options) {
    if (options.max_buffer_bytes == 0 || options.max_rows_per_batch == 0) {
        throw std::invalid_argument(
            "H5AD transfer buffer and row limits must be greater than zero");
    }
    H5File source_file = open_readonly(source_file_path, "subset_matrix");
    OpenMatrix source = open_matrix(source_file.get(), source_group_path, true);

    // Capability validation is deliberately completed before the destination
    // file is opened or its object path is changed.
    const auto rows = resolve_axis(row_selection, source.info.rows);
    const auto cols = resolve_axis(column_selection, source.info.cols);
    validate_transfer_filters(source, options.layout_policy);

    H5File destination_file =
        open_readwrite(destination_file_path, "subset_matrix");
    TransferStats stats;
    if (source.info.encoding == MatrixEncoding::Dense) {
        stats = transfer_dense(source, destination_file.get(), destination_group_path, rows, cols, options);
    } else {
        const bool is_csr = source.info.encoding == MatrixEncoding::CSR;
        const auto& majors = is_csr ? rows : cols;
        const auto& minors = is_csr ? cols : rows;
        stats = fits_int32(minors.size())
            ? transfer_compressed<std::int32_t>(
                  source, destination_file.get(), destination_group_path, majors, minors, options)
            : transfer_compressed<std::int64_t>(
                  source, destination_file.get(), destination_group_path, majors, minors, options);
    }
    destination_file.close("Failed to close destination HDF5 file");
    return stats;
}

TransferStats copy_matrix(const std::string& source_file_path,
                          const std::string& source_group_path,
                          const std::string& destination_file_path,
                          const std::string& destination_group_path,
                          const TransferOptions& options,
                          const std::optional<std::string>& destination_structure_path,
                          bool destination_structure_is_exact_copy) {
    if (options.max_buffer_bytes == 0 || options.max_rows_per_batch == 0) {
        throw std::invalid_argument(
            "H5AD transfer buffer and row limits must be greater than zero");
    }
    H5File source_file = open_readonly(source_file_path, "copy_matrix");
    OpenMatrix source = open_matrix(source_file.get(), source_group_path, true);
    const bool dense = source.info.encoding == MatrixEncoding::Dense;
    if (dense && destination_structure_path) {
        throw std::invalid_argument("Only a sparse H5AD matrix can share the indices of another one");
    }
    validate_transfer_filters(source, options.layout_policy);

    H5File destination_file = open_readwrite(destination_file_path, "copy_matrix");
    TransferStats stats;
    if (!dense) {
        stats = copy_compressed(source, destination_file.get(), destination_group_path, options,
                                destination_structure_path, destination_structure_is_exact_copy);
    } else if (!copy_dense(source, destination_file.get(), destination_group_path, options, stats)) {
        stats = transfer_dense(source, destination_file.get(), destination_group_path,
                               resolve_axis(AxisSelection::all(), source.info.rows),
                               resolve_axis(AxisSelection::all(), source.info.cols), options);
        stats.bytes_decoded = stats.source_bytes_read;
    }
    destination_file.close("Failed to close destination HDF5 file");
    return stats;
}

TransferStats transform_matrix(
    const std::string& source_file_path,
    const std::string& source_group_path,
    const std::string& destination_file_path,
    const std::string& destination_group_path,
    const TransformOptions& options) {
    if (options.transfer.max_buffer_bytes == 0 ||
        options.transfer.max_rows_per_batch == 0) {
        throw std::invalid_argument(
            "H5AD transform buffer and row limits must be greater than zero");
    }
    if (!std::isfinite(options.pseudocount) || options.pseudocount <= 0.0) {
        throw std::invalid_argument(
            "H5AD transform pseudocount must be finite and positive");
    }
    if (!std::isfinite(options.log_scale)) {
        throw std::invalid_argument("H5AD transform log scale must be finite");
    }

    H5File source_file = open_readonly(source_file_path, "transform_matrix");
    OpenMatrix source = open_matrix(source_file.get(), source_group_path, true);
    if (options.row_scale.size() != source.info.rows) {
        throw std::invalid_argument(
            "H5AD transform row-scale length does not match matrix rows");
    }
    for (const double scale : options.row_scale) {
        if (!std::isfinite(scale)) {
            throw std::invalid_argument(
                "H5AD transform row scales must be finite");
        }
    }
    validate_transfer_filters(source, options.transfer.layout_policy);

    H5File destination_file =
        open_readwrite(destination_file_path, "transform_matrix");
    TransferStats stats = source.info.encoding == MatrixEncoding::Dense
        ? transform_dense(source, destination_file.get(), destination_group_path, options)
        : transform_compressed(source, destination_file.get(), destination_group_path, options);
    destination_file.close("Failed to close destination HDF5 file");
    return stats;
}

} // namespace actionet::h5ad
