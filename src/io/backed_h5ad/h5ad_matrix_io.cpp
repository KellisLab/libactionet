#include "matrix_io_parts.hpp"

#include <atomic>
#include <cmath>
#include <numeric>
#include <thread>

namespace actionet::h5ad {

using namespace actionet::detail::h5ad_io;

namespace {

H5File open_readonly(const std::string& path, const char* context) {
    return H5File(actionet::detail::h5::open_h5_readonly(path, context));
}

H5File open_readwrite(const std::string& path, const char* context) {
    return H5File(actionet::detail::h5::open_h5_readwrite(path, context));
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

} // namespace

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

struct MatrixReadAhead::State {
    H5File file;
    OpenMatrix matrix;
    std::vector<ReadHints> hints;
    std::vector<std::uint64_t> pieces;  // rows or values of about 16 MB, for each of the hints
    std::uint64_t rows = 0;
    std::atomic<std::uint64_t> asked{0};
    std::atomic<bool> stop{false};
    std::thread thread;

    void ask_for_all() noexcept {
        for (std::size_t i = 0; i < hints.size(); ++i) {
            for (std::uint64_t start = 0; start < rows && !stop; start += pieces[i]) {
                asked += hints[i].will_read(start, pieces[i]);
            }
        }
    }
};

MatrixReadAhead::MatrixReadAhead(const std::string& file_path, const std::string& group_path)
    : state_(std::make_unique<State>()) {
    State& state = *state_;
    state.file = open_readonly(file_path, "read_ahead");
    state.matrix = open_matrix(state.file.get(), group_path, false);
    const MatrixInfo& info = state.matrix.info;
    const auto add = [&](hid_t dataset, std::uint64_t row_bytes) {
        ReadHints hints(dataset, 0);
        // Finds the chunks now: the thread must not wait for the lock of the read it is to help.
        (void)hints.byte_ranges(0, 1);
        if (!hints.active()) return;
        state.hints.push_back(std::move(hints));
        state.pieces.push_back(std::max<std::uint64_t>(1, (std::uint64_t{16} << 20) / std::max<std::uint64_t>(1, row_bytes)));
    };
    if (info.encoding == MatrixEncoding::Dense) {
        state.rows = info.rows;
        add(state.matrix.object.get(), checked_bytes(info.cols, info.data_item_size));
    } else {
        state.rows = info.nnz;
        add(state.matrix.data.get(), info.data_item_size);
        add(state.matrix.indices.get(), info.indices_item_size);
    }
    if (!state.hints.empty()) state.thread = std::thread(&State::ask_for_all, &state);
}

MatrixReadAhead::~MatrixReadAhead() { close(); }

void MatrixReadAhead::close() noexcept {
    State& state = *state_;
    state.stop = true;
    if (state.thread.joinable()) state.thread.join();
    // The hints use the datasets, and the datasets the file.
    state.hints.clear();
    state.matrix = OpenMatrix{};
    state.file.reset();
}

std::uint64_t MatrixReadAhead::bytes_asked() const noexcept { return state_->asked; }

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
        stats = subset_dense(source, destination_file.get(), destination_group_path, rows, cols, options);
    } else {
        const bool is_csr = source.info.encoding == MatrixEncoding::CSR;
        const auto& majors = is_csr ? rows : cols;
        const auto& minors = is_csr ? cols : rows;
        stats = subset_compressed(source, destination_file.get(), destination_group_path, majors, minors, options);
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
        stats = subset_dense(source, destination_file.get(), destination_group_path,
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
