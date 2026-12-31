#ifndef ACTIONET_H5AD_MATRIX_IO_HPP
#define ACTIONET_H5AD_MATRIX_IO_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// Path-based transfers of H5AD matrices (dense, CSR, CSC).
//
// Thread-safety. Every function here may be called from any thread, and next
// to the backed compute operators:
//
// - HDF5 calls are serialized for the whole process. Each open, read, write,
//   flush and close runs in a guarded section (io/h5_guard.hpp); planning,
//   packing and the transform of the values run between the sections, on the
//   thread team. A transfer therefore blocks other HDF5 users for one read or
//   one write at a time, not for its whole duration. The exception is a copy
//   of stored chunks (copy_matrix): one section moves at most 64 chunks of at
//   most 32 MB in all, or one larger chunk, and makes no other call. fsync
//   runs outside the sections.
// - Files are not protected from each other's writers: two transfers must not
//   write the same destination file at the same time. Python gives each
//   rewrite a private temporary destination.
// - subset_matrix, copy_matrix and transform_matrix have a cancellation point
//   (core/parallel.hpp) before every read. A cancelled transfer closes its
//   files and leaves an incomplete destination.
//
// Outputs can grow where their sources can. Each dataset of an output (data,
// indices, indptr, or a dense matrix) has no limit on the axes on which its
// source has none: AnnData creates the arrays of sparse matrices so, to append
// to them. Subsets of the minor axis (columns of a CSR matrix, rows of a CSC
// one) write data and indices without a limit in any case, since their length
// is known only at the end. Chunks, filters and dtypes do not depend on it.

namespace actionet::h5ad {

enum class MatrixEncoding {
    Dense,
    CSR,
    CSC,
};

enum class LayoutPolicy {
    Preserve,
    Uncompressed,
};

enum class ValidationLevel {
    Structural,
    Full,
};

enum class TransformDType {
    Float32,
    Float64,
};

struct AxisSelection {
    // nullopt selects the complete axis. An explicitly present empty vector
    // selects an empty axis.
    std::optional<std::vector<std::uint64_t>> indices;

    static AxisSelection all() { return AxisSelection{}; }
    static AxisSelection from_indices(std::vector<std::uint64_t> values) {
        AxisSelection out;
        out.indices = std::move(values);
        return out;
    }
};

struct FilterInfo {
    std::uint32_t id = 0;
    std::uint32_t flags = 0;
    std::string name;
    std::vector<std::uint32_t> client_data;
    bool decode_available = false;
    bool encode_available = false;
};

struct DatasetInfo {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t logical_bytes = 0;
    std::uint64_t stored_bytes = 0;
    std::string layout;
    std::vector<std::uint64_t> chunks;
    std::vector<FilterInfo> filters;
};

struct MatrixInfo {
    MatrixEncoding encoding = MatrixEncoding::Dense;
    std::uint64_t rows = 0;
    std::uint64_t cols = 0;
    std::uint64_t nnz = 0;
    std::size_t data_item_size = 0;
    std::size_t indices_item_size = 0;
    std::size_t indptr_item_size = 0;
    bool chunked = false;
    bool filtered = false;
    std::string encoding_type;
    std::string encoding_version;
    std::uint64_t logical_bytes = 0;
    std::uint64_t stored_bytes = 0;
    std::vector<DatasetInfo> datasets;
};

struct ValidationReport {
    bool valid = false;
    MatrixInfo info;
    std::uint64_t indices_scanned = 0;
    std::string error;
};

struct SpanStats {
    std::uint64_t major_start = 0;
    std::uint64_t major_end = 0;
    std::uint64_t selected_major_entries = 0;
    std::uint64_t source_elements = 0;
    std::uint64_t source_bytes = 0;
    double source_read_seconds = 0.0;
    double packing_seconds = 0.0;
};

struct TransferOptions {
    // For the buffers of one batch. A longer slice (a row of a CSR matrix, a
    // column of a CSC matrix) is still read as a whole.
    std::size_t max_buffer_bytes = 128ULL * 1024ULL * 1024ULL;
    // Bytes that take as long to read as another read call: a gap of at most
    // this size between two selected slices is read with them.
    std::size_t gap_merge_bytes = 64ULL * 1024ULL;
    std::size_t max_rows_per_batch = 16384;
    LayoutPolicy layout_policy = LayoutPolicy::Preserve;
    bool collect_span_stats = false;
};

struct TransferStats {
    MatrixInfo source;
    MatrixInfo destination;
    std::uint64_t selected_source_bytes = 0;
    std::uint64_t source_bytes_read = 0;
    std::uint64_t gap_bytes_read = 0;
    std::uint64_t destination_bytes_written = 0;
    // Of copy_matrix, without indptr, which is always read and checked: bytes
    // copied as they are stored, compressed or not, and bytes of values that
    // were read and written again because their type, chunks or filters change.
    std::uint64_t bytes_copied_raw = 0;
    std::uint64_t bytes_decoded = 0;
    std::uint64_t hdf5_read_calls = 0;
    std::uint64_t hdf5_write_calls = 0;
    std::uint64_t span_count = 0;
    std::uint64_t peak_buffer_bytes = 0;
    double planning_seconds = 0.0;
    double source_read_seconds = 0.0;
    double packing_seconds = 0.0;
    double destination_write_seconds = 0.0;
    double flush_seconds = 0.0;
    double destination_fsync_seconds = 0.0;
    // Of subset_matrix, with TransferOptions::collect_span_stats.
    std::vector<SpanStats> spans;
};

struct TransformOptions {
    std::vector<double> row_scale;
    bool apply_log = false;
    double pseudocount = 1.0;
    double log_scale = 1.0;
    TransformDType output_dtype = TransformDType::Float32;
    TransferOptions transfer;
    // When present, immutable sparse indices may be hard-linked from this
    // already-existing matrix in the destination file. indptr remains
    // independent so later structural rewrites cannot alias it.
    std::optional<std::string> destination_structure_path;
    // Skip the bounded equality check only when the caller created the
    // destination structure from this exact source in the same transaction.
    bool destination_structure_is_exact_copy = false;
};

/// Inspect one H5AD dense/CSR/CSC matrix at ``group_path``.
///
/// Supported encoding versions are dense ``array`` 0.2.0 and sparse
/// ``csr_matrix``/``csc_matrix`` 0.1.0. Unsupported or malformed objects
/// throw ``std::runtime_error``.
MatrixInfo inspect_matrix(const std::string& file_path,
                          const std::string& group_path);

/// Validate a matrix. Structural validation checks shapes, sparse pointer
/// monotonicity, and payload lengths. Full validation additionally scans
/// sparse indices for bounds violations. Errors are returned in the report.
ValidationReport validate_matrix(const std::string& file_path,
                                 const std::string& group_path,
                                 ValidationLevel level = ValidationLevel::Structural);

/// Lets the disk read a matrix ahead while other code loads all of it into memory. HDF5, and
/// so h5py, waits for one chunk after the other, which takes several times as long if the file
/// is not in the page cache. The functions of this library do this for their own reads.
///
/// The constructor opens the file and starts a thread, which asks the system for all bytes of
/// the matrix at the speed of the disk and makes no HDF5 call. It throws if the file cannot
/// be opened or the path is not a supported matrix, with the errors of ``inspect_matrix``.
/// It does not read ``indptr``, so a matrix with a bad one is read ahead like any other.
/// ``close()``, or the destructor, ends the thread and closes the file. No result depends on it.
///
/// The page cache holds what is asked for and not loaded yet, in the worst case the stored
/// matrix, so the caller makes sure that there is room for it. Where the platform or HDF5
/// gives no way to ask (see read_hints.hpp), nothing happens.
class MatrixReadAhead {
public:
    MatrixReadAhead(const std::string& file_path, const std::string& group_path);
    ~MatrixReadAhead();
    MatrixReadAhead(const MatrixReadAhead&) = delete;
    MatrixReadAhead& operator=(const MatrixReadAhead&) = delete;

    /// Ends the thread, which waits for the request in flight, and closes the file: guarded
    /// sections (io/h5_guard.hpp), so a host releases its interpreter lock around this call.
    /// Does nothing the second time.
    void close() noexcept;

    /// Bytes of the file that were asked for so far; after close(), in all.
    std::uint64_t bytes_asked() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

/// Write a row/column subset from one H5AD matrix into another HDF5 file.
///
/// The destination file must already exist. Parent groups are created as
/// needed and an existing object at ``destination_group_path`` is replaced.
/// Sparse orientation and exact selector order/duplicates are preserved: a
/// slice keeps its stored order, and an index that is selected several times
/// gives its value once per position, in ascending order.
/// Every selector takes the same loop. A batch follows the order of the
/// selector and reads each slice once, in file order. So the cost of an
/// unordered selector is one read per slice instead of one per range.
TransferStats subset_matrix(const std::string& source_file_path,
                            const std::string& source_group_path,
                            const std::string& destination_file_path,
                            const std::string& destination_group_path,
                            const AxisSelection& row_selection,
                            const AxisSelection& column_selection,
                            const TransferOptions& options = {});

/// Copy a complete matrix, optionally changing only its storage layout.
///
/// The result is that of ``subset_matrix`` with complete axes. A dataset that
/// keeps its type, chunks and filters is copied as it is stored, without
/// decompression: chunk by chunk, or in ranges if it is contiguous. Others,
/// and datasets with chunks that were never written, are read and written.
///
/// ``destination_structure_path`` names a sparse matrix that is already in the
/// destination file. The copy gets a hard link to its ``indices`` instead of
/// its own. The structure must equal that of the source, which is checked by
/// reading both unless ``destination_structure_is_exact_copy``.
TransferStats copy_matrix(const std::string& source_file_path,
                          const std::string& source_group_path,
                          const std::string& destination_file_path,
                          const std::string& destination_group_path,
                          const TransferOptions& options = {},
                          const std::optional<std::string>& destination_structure_path = std::nullopt,
                          bool destination_structure_is_exact_copy = false);

/// Apply row scaling and an optional logarithm while preserving matrix
/// orientation and sparse structure.
TransferStats transform_matrix(const std::string& source_file_path,
                               const std::string& source_group_path,
                               const std::string& destination_file_path,
                               const std::string& destination_group_path,
                               const TransformOptions& options);

} // namespace actionet::h5ad

#endif // ACTIONET_H5AD_MATRIX_IO_HPP
