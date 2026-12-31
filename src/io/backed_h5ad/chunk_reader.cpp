// SPDX-License-Identifier: MIT

#include "chunk_reader.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace actionet::detail::h5 {

    namespace {
        using actionet::h5ad::MatrixEncoding;

        // The native type of a stored numeric type: same class, sign and
        // width, in the byte order of this machine.
        Type native_type_of(hid_t dataset, NumericType& described, const char* err_context) {
            const H5Guard guard;
            Type stored(H5Dget_type(dataset));
            check_h5(static_cast<bool>(stored), err_context);
            Type native(H5Tget_native_type(stored.get(), H5T_DIR_ASCEND));
            check_h5(static_cast<bool>(native), err_context);
            const H5T_class_t cls = H5Tget_class(native.get());
            check_h5(cls == H5T_INTEGER || cls == H5T_FLOAT, err_context);
            described.kind = cls == H5T_INTEGER ? NumericType::Kind::Integer : NumericType::Kind::Float;
            described.bytes = H5Tget_size(native.get());
            described.is_signed = cls == H5T_INTEGER && H5Tget_sign(native.get()) != H5T_SGN_NONE;
            check_h5(described.bytes > 0, err_context);
            return native;
        }
    } // namespace

    // ---- SparseChunkReader ----------------------------------------------

    std::unique_ptr<SparseChunkReader> SparseChunkReader::open(const std::string& file_path,
                                                               const std::string& group_path,
                                                               const char* err_context) {
        File file(open_h5_readonly(file_path, err_context, kOperatorSieveBytes));
        return std::make_unique<SparseChunkReader>(std::move(file), group_path);
    }

    SparseChunkReader::SparseChunkReader(File file, const std::string& group_path) : file_(std::move(file)) {
        OpenMatrix matrix = open_matrix(file_.get(), group_path, true);
        check_h5(matrix.info.encoding == MatrixEncoding::CSR || matrix.info.encoding == MatrixEncoding::CSC,
                 "BackedSparseMatrixOperator requires a sparse H5AD matrix");
        group_ = std::move(matrix.group);
        data_ = std::move(matrix.data);
        indices_ = std::move(matrix.indices);
        indptr_ds_ = std::move(matrix.indptr);
        info_ = std::move(matrix.info);
        indptr_ = std::move(matrix.indptr_values);

        const H5Guard guard;
        {
            Type data_type(H5Dget_type(data_.get()));
            Type indices_type(H5Dget_type(indices_.get()));
            check_h5(static_cast<bool>(data_type) && static_cast<bool>(indices_type),
                     "Failed to inspect sparse dataset types");
            data_item_size_ = H5Tget_size(data_type.get());
            const std::size_t indices_item_size = H5Tget_size(indices_type.get());
            check_h5(data_item_size_ > 0, "Sparse data dtype has zero width");
            check_h5(H5Tget_class(indices_type.get()) == H5T_INTEGER && indices_item_size > 0 &&
                         indices_item_size <= 8,
                     "Sparse indices must use an integer dtype no wider than 64 bits");
        }

        Property dcpl(H5Dget_create_plist(data_.get()));
        check_h5(static_cast<bool>(dcpl), "Failed to inspect sparse data layout");
        data_layout_ = H5Pget_layout(dcpl.get());
        if (data_layout_ == H5D_CHUNKED) {
            hsize_t chunk_extent[1] = {0};
            check_h5(H5Pget_chunk(dcpl.get(), 1, chunk_extent) == 1 && chunk_extent[0] > 0,
                     "Sparse data must use one-dimensional HDF5 chunks");
            data_io_block_elements_ = chunk_extent[0];
        } else if (data_layout_ == H5D_CONTIGUOUS) {
            data_io_block_elements_ =
                static_cast<hsize_t>(std::max<std::size_t>(1, kOperatorSieveBytes / data_item_size_));
        } else {
            data_io_block_elements_ = std::numeric_limits<hsize_t>::max();
        }

        data_native_ = native_type_of(data_.get(), data_type_, "Failed to resolve the native type of sparse data");
        indices_native_ =
            native_type_of(indices_.get(), indices_type_, "Failed to resolve the native type of sparse indices");
        data_hints_ = ReadHints(data_.get());
        indices_hints_ = ReadHints(indices_.get());
    }

    SparseChunkReader::~SparseChunkReader() {
        // One guarded section for all identifiers, instead of one each.
        const H5Guard guard;
        indices_native_.reset();
        data_native_.reset();
        indptr_ds_.reset();
        indices_.reset();
        data_.reset();
        group_.reset();
        file_.reset();
    }

    void SparseChunkReader::read_data_points_double(const std::vector<hsize_t>& positions,
                                                    std::vector<double>& values) const {
        read_double_points(data_.get(), positions, values);
    }

    void SparseChunkReader::read_data_native(unsigned long long start, unsigned long long count,
                                             void* destination) const {
        read_1d_slice_raw(data_.get(), data_native_.get(), start, count, destination,
                          "Failed to read sparse data slice");
    }

    void SparseChunkReader::read_indices_native(unsigned long long start, unsigned long long count,
                                                void* destination) const {
        read_1d_slice_raw(indices_.get(), indices_native_.get(), start, count, destination,
                          "Failed to read sparse indices slice");
    }

    void SparseChunkReader::read_block(unsigned long long start, unsigned long long count,
                                       void* indices_destination, void* data_destination,
                                       bool data_as_double) const {
        if (count == 0) {
            return;
        }
        if (data_destination != nullptr) data_hints_.will_read(start, count);
        if (indices_destination != nullptr) indices_hints_.will_read(start, count);
        // The reads below nest in this guard: one section.
        const H5Guard guard;
        if (data_destination != nullptr) {
            if (data_as_double) {
                read_1d_slice_raw(data_.get(), H5T_NATIVE_DOUBLE, start, count, data_destination,
                                  "Failed to read sparse data slice");
            } else {
                read_data_native(start, count, data_destination);
            }
        }
        if (indices_destination != nullptr) {
            read_indices_native(start, count, indices_destination);
        }
    }

    // ---- DenseSlabReader ------------------------------------------------

    std::unique_ptr<DenseSlabReader> DenseSlabReader::open(const std::string& file_path,
                                                           const std::string& dataset_path,
                                                           const char* err_context) {
        File file(open_h5_readonly(file_path, err_context, kOperatorSieveBytes));
        return std::make_unique<DenseSlabReader>(std::move(file), dataset_path);
    }

    DenseSlabReader::DenseSlabReader(File file, const std::string& dataset_path) : file_(std::move(file)) {
        OpenMatrix matrix = open_matrix(file_.get(), dataset_path, true);
        check_h5(matrix.info.encoding == MatrixEncoding::Dense,
                 "BackedDenseMatrixOperator requires a dense H5AD matrix");
        dataset_ = std::move(matrix.object);
        info_ = std::move(matrix.info);
        hints_ = ReadHints(dataset_.get());
    }

    DenseSlabReader::~DenseSlabReader() {
        const H5Guard guard;
        dataset_.reset();
        file_.reset();
    }

    void DenseSlabReader::read_rows_double(std::uint64_t row_start, std::uint64_t row_count,
                                           double* destination) const {
        hints_.will_read(row_start, row_count);
        read_2d_rows_raw(dataset_.get(), H5T_NATIVE_DOUBLE, row_start, row_count, info_.cols, destination,
                         "Failed to read dense slab");
    }

} // namespace actionet::detail::h5
