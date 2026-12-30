// SPDX-License-Identifier: MIT
//
// The HDF5 side of the backed compute operators (private header).
//
// A reader owns the file, group and dataset identifiers of one matrix as RAII
// members and performs every read of its operator.  The operators hold a
// reader through a pointer, so no HDF5 type appears in their public headers,
// and a constructor that throws cannot leak an identifier.
//
// Threading: every method takes an ``actionet::h5::H5Guard`` for its HDF5
// calls and for nothing else (io/h5_guard.hpp).  Buffers are allocated before
// the guard and values are converted and checked after it.  A reader has no
// mutable state, but it belongs to one operator, and an operator is used from
// one thread at a time.
//
// One file open per reader: ``open`` calls ``H5Fopen`` once, and the
// constructors take over a file that is open already.

#pragma once

#include "_h5_utils.hpp"

#include "io/backed_h5ad/h5ad_matrix_io.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace actionet::detail::h5 {

    /// Data sieve buffer of the file an operator opens. Point reads of a
    /// contiguous dataset cost one sieve-sized read per touched block.
    constexpr std::size_t kOperatorSieveBytes = 4ULL * 1024;

    /// A matrix opened on a file that is already open: its description and
    /// its identifiers. ``group``, ``data``, ``indices`` and ``indptr`` are
    /// set for a sparse matrix, ``object`` for a dense one.
    struct OpenMatrix {
        actionet::h5ad::MatrixInfo info;
        Group group;
        Dataset object;
        Dataset data;
        Dataset indices;
        Dataset indptr;
        /// The row or column pointers of a sparse matrix, when the structural
        /// check read them.
        std::vector<std::uint64_t> indptr_values;
    };

    /// ``h5ad::inspect_matrix`` on an open file: the same checks and errors,
    /// and the identifiers stay open. ``structural_check`` also reads
    /// ``indptr`` and checks its end points and monotonicity. Defined in
    /// h5ad_matrix_io.cpp.
    OpenMatrix open_matrix(hid_t file, const std::string& path, bool structural_check);

    /// In-memory element type of a native-width read.
    struct NumericType {
        enum class Kind { Integer, Float };
        Kind kind = Kind::Integer;
        /// Bytes per element of the buffer a native-width read fills.
        std::size_t bytes = 0;
        /// Integers only.
        bool is_signed = false;
    };

    /// Reads of one sparse (CSR or CSC) H5AD matrix.
    class SparseChunkReader {
    public:
        /// Open ``file_path`` read-only (one ``H5Fopen``) and the matrix at
        /// ``group_path``. ``err_context`` prefixes the message of a failed
        /// open.
        static std::unique_ptr<SparseChunkReader> open(const std::string& file_path,
                                                       const std::string& group_path,
                                                       const char* err_context);

        /// Take over an open file. Throws, and closes the file, unless
        /// ``group_path`` is a supported sparse matrix.
        SparseChunkReader(File file, const std::string& group_path);
        ~SparseChunkReader();

        SparseChunkReader(const SparseChunkReader&) = delete;
        SparseChunkReader& operator=(const SparseChunkReader&) = delete;

        const actionet::h5ad::MatrixInfo& info() const { return info_; }
        bool is_csr() const { return info_.encoding == actionet::h5ad::MatrixEncoding::CSR; }

        /// The row (CSR) or column (CSC) pointers, read and checked at open:
        /// non-negative, from 0 to nnz, non-decreasing.
        const std::vector<std::uint64_t>& indptr() const { return indptr_; }
        /// Move the pointers out; ``indptr()`` is empty afterwards.
        std::vector<std::uint64_t> take_indptr() { return std::move(indptr_); }

        /// Element type and width of ``data`` and ``indices`` in memory for
        /// the native-width reads: the native type of the stored class, width
        /// and sign (byte order converted, nothing else).
        NumericType data_type() const { return data_type_; }
        NumericType indices_type() const { return indices_type_; }
        /// Bytes per stored element in the file.
        std::size_t data_item_size() const { return data_item_size_; }
        std::size_t indices_item_size() const { return indices_item_size_; }
        bool indices_are_signed() const { return indices_type_.is_signed; }

        /// Storage layout of ``data``, and the number of its elements one
        /// HDF5 read unit holds: a chunk, or a data sieve buffer for
        /// contiguous storage.
        H5D_layout_t data_layout() const { return data_layout_; }
        hsize_t data_io_block_elements() const { return data_io_block_elements_; }

        // -- Converting reads --------------------------------------------

        /// ``data[start, start + count)`` as double; ``values`` is resized.
        void read_data_double(unsigned long long start, unsigned long long count,
                              std::vector<double>& values) const;

        /// ``indices[start, start + count)`` as uint64. A negative stored
        /// index throws.
        std::vector<std::uint64_t> read_indices(unsigned long long start, unsigned long long count) const;

        /// ``indices[start, start + count)`` converted by HDF5 to ``T``
        /// (int32, uint32, int64 or uint64), unchecked.
        template <typename T>
        std::vector<T> read_indices_as(unsigned long long start, unsigned long long count,
                                       const char* err_context) const {
            std::vector<T> values(static_cast<std::size_t>(count));
            read_1d_slice_raw(indices_.get(), memory_type_of<T>(), start, count, values.data(), err_context);
            return values;
        }

        /// The elements of ``data`` at ``positions`` as double; ``values`` is
        /// resized.
        void read_data_points_double(const std::vector<hsize_t>& positions, std::vector<double>& values) const;

        // -- Native-width reads into a caller's buffer -------------------

        /// ``data[start, start + count)`` in ``data_type()``: ``destination``
        /// has room for ``count * data_type().bytes`` bytes.
        void read_data_native(unsigned long long start, unsigned long long count, void* destination) const;

        /// ``indices[start, start + count)`` in ``indices_type()``, unchecked:
        /// ``destination`` has room for ``count * indices_type().bytes`` bytes.
        void read_indices_native(unsigned long long start, unsigned long long count, void* destination) const;

        /// Both of the above in one guarded section instead of two: with an
        /// outer lock, each section costs two round trips through the host's
        /// interpreter lock.
        void read_chunk_native(unsigned long long start, unsigned long long count, void* data_destination,
                               void* indices_destination) const;

        /// The read of one block (block_decode.hpp), in one guarded section:
        /// ``indices[start, start + count)`` in ``indices_type()`` and the
        /// same range of ``data``, in ``data_type()`` or, with
        /// ``data_as_double``, converted by HDF5 to double. A null
        /// destination leaves that dataset out. No HDF5 call for ``count == 0``. Uses no OpenMP, so it
        /// can run on a thread of its own.
        void read_block(unsigned long long start, unsigned long long count, void* indices_destination,
                        void* data_destination, bool data_as_double) const;

    private:
        template <typename T>
        static hid_t memory_type_of() {
            if constexpr (std::is_same_v<T, std::int32_t>) {
                return H5T_NATIVE_INT32;
            } else if constexpr (std::is_same_v<T, std::uint32_t>) {
                return H5T_NATIVE_UINT32;
            } else if constexpr (std::is_same_v<T, std::int64_t>) {
                return H5T_NATIVE_INT64;
            } else {
                static_assert(std::is_same_v<T, std::uint64_t>, "unsupported index type");
                return H5T_NATIVE_UINT64;
            }
        }

        // Declared in the order they are opened; the destructor closes them
        // in reverse, in one guarded section.
        File file_;
        Group group_;
        Dataset data_;
        Dataset indices_;
        Dataset indptr_ds_;
        Type data_native_;
        Type indices_native_;

        actionet::h5ad::MatrixInfo info_;
        std::vector<std::uint64_t> indptr_;
        NumericType data_type_;
        NumericType indices_type_;
        std::size_t data_item_size_ = 0;
        std::size_t indices_item_size_ = 0;
        H5D_layout_t data_layout_ = H5D_LAYOUT_ERROR;
        hsize_t data_io_block_elements_ = 1;
    };

    /// Reads of one dense (two-dimensional) H5AD matrix.
    class DenseSlabReader {
    public:
        /// Open ``file_path`` read-only (one ``H5Fopen``) and the matrix at
        /// ``dataset_path``.
        static std::unique_ptr<DenseSlabReader> open(const std::string& file_path,
                                                     const std::string& dataset_path,
                                                     const char* err_context);

        /// Take over an open file. Throws, and closes the file, unless
        /// ``dataset_path`` is a supported dense matrix.
        DenseSlabReader(File file, const std::string& dataset_path);
        ~DenseSlabReader();

        DenseSlabReader(const DenseSlabReader&) = delete;
        DenseSlabReader& operator=(const DenseSlabReader&) = delete;

        const actionet::h5ad::MatrixInfo& info() const { return info_; }
        std::uint64_t rows() const { return info_.rows; }
        std::uint64_t cols() const { return info_.cols; }

        /// Element type and width in memory for the native-width reads.
        NumericType value_type() const { return value_type_; }
        /// Chunk shape (rows, columns) of a chunked dataset; empty otherwise.
        const std::vector<std::uint64_t>& chunk_shape() const { return chunk_shape_; }

        /// Rows ``[row_start, row_start + row_count)`` as double in row-major
        /// order: ``destination`` has room for ``row_count * cols()`` values.
        void read_rows_double(std::uint64_t row_start, std::uint64_t row_count, double* destination) const;

        /// The same rows in ``value_type()``: ``destination`` has room for
        /// ``row_count * cols() * value_type().bytes`` bytes.
        void read_rows_native(std::uint64_t row_start, std::uint64_t row_count, void* destination) const;

        /// The ``columns`` (strictly increasing) of the same rows as double,
        /// in row-major order: ``destination`` has room for
        /// ``row_count * columns.size()`` values. Only these columns are
        /// selected in the file.
        void read_columns_double(std::uint64_t row_start, std::uint64_t row_count,
                                 const std::vector<std::uint64_t>& columns, double* destination) const;

        /// The same selection in ``value_type()``.
        void read_columns_native(std::uint64_t row_start, std::uint64_t row_count,
                                 const std::vector<std::uint64_t>& columns, void* destination) const;

    private:
        void read_columns_(std::uint64_t row_start, std::uint64_t row_count,
                           const std::vector<std::uint64_t>& columns, hid_t memory_type, void* destination) const;

        File file_;
        Dataset dataset_;
        Type native_;

        actionet::h5ad::MatrixInfo info_;
        NumericType value_type_;
        std::vector<std::uint64_t> chunk_shape_;
    };

} // namespace actionet::detail::h5
