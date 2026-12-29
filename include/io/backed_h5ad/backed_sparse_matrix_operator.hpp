#ifndef ACTIONET_BACKED_SPARSE_MATRIX_OPERATOR_HPP
#define ACTIONET_BACKED_SPARSE_MATRIX_OPERATOR_HPP

#include "decomposition/matrix_operator.hpp"
#include "io/backed_h5ad/lazy_transform.hpp"
#include "utils_internal/utils_parallel.hpp"
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace actionet {

    class BackedSparseMatrixOperator;

    namespace detail::h5 {
        // The HDF5 side of the operator (src/io/backed_h5ad/chunk_reader.hpp).
        class SparseChunkReader;
    } // namespace detail::h5

    /// @brief MatrixOperator implementation backed by sparse AnnData h5ad storage.
    ///
    /// The underlying h5ad matrix is stored as obs x var (cells x genes).
    /// This operator exposes the native obs x var shape (cells x genes),
    /// matching the AnnData-native orientation contract (Plan 02).
    ///
    /// @par Lazy transform
    /// Every returned value is
    /// @code v_out = apply_log1p ? log1p(row_scale * v_in) * log_scale : row_scale * v_in @endcode
    /// where @c row_scale is 1.0 for every row when no factors are given, and
    /// @c log_scale applies only with @c apply_log1p.  The logarithm is the
    /// exact @c std::log1p in double (@c lazy_transform.hpp), the function the
    /// native persisted transform uses at pseudocount 1, so lazy and persisted
    /// values are the same doubles.  They agree with numpy's @c log1p to the
    /// last bit or two.
    ///
    /// The transform is applied to each chunk after it is read (see
    /// @c ensure_chunk_transformed_csr_ / @c ensure_chunk_transformed_csc_), on
    /// the operator's thread team, so on-disk data is never changed.  The cache
    /// holds one transformed chunk at a time.  Results do not depend on the
    /// thread count.
    ///
    /// @par Lifetime
    /// The operator opens the file once and keeps it, the matrix group and
    /// its three datasets open until @c close() or destruction.  The
    /// identifiers belong to a private reader, so a constructor that throws
    /// leaves none open.  @c close() releases the reader and the chunk
    /// cache.  After it, every method that reads the matrix throws
    /// @c std::invalid_argument ("operator is closed"); @c rows(), @c cols(),
    /// @c filePath(), @c groupPath(), @c isCSR() and @c targetChunkNnz() keep
    /// working.  A moved-from operator is closed.
    ///
    /// @par Thread-safety
    /// - HDF5 calls are serialized for the whole process: opening, every
    ///   read, @c close() and destruction each run in guarded sections
    ///   (@c io/h5_guard.hpp).  Different operator objects, on the same file
    ///   or on different files, can therefore be used from different threads
    ///   at the same time, and next to other HDF5 users that take the same
    ///   lock.  Decoding, transforms and products run outside the lock.
    /// - One operator object is not synchronized: its chunk cache is mutable,
    ///   also in @c const methods.  Call its methods, @c close() included,
    ///   from one thread at a time.
    /// - OpenMP is used inside a call, on a chunk that is already in memory.
    ///   No HDF5 call is made from an OpenMP region.
    class BackedSparseMatrixOperator final : public MatrixOperator {
    public:
        /// @brief Open @p file_path (one @c H5Fopen) and the sparse matrix at
        /// @p group_path.
        BackedSparseMatrixOperator(const std::string& file_path,
                                   const std::string& group_path = "/X",
                                   arma::uword chunk_size = 4096,
                                   const std::vector<double>& row_scale_factors = {},
                                   bool apply_log1p = false,
                                   double log_scale = 1.0,
                                   // Per-read sparse I/O target in bytes. If non-zero, this
                                   // is used directly for NNZ-targeted chunking.
                                   size_t io_target_chunk_bytes = 0,
                                   // Auto-target multiplier used only when
                                   // io_target_chunk_bytes == 0.
                                   //
                                   // Let:
                                   //   bytes_per_nnz = sizeof(double) + sizeof(uint64_t) = 16
                                   //   mean_nnz_per_obs = total_nnz / n_obs  (CSR and CSC)
                                   //   estimated_cap_nnz = chunk_size * mean_nnz_per_obs
                                   //   byte_cap = 256 MiB
                                   //
                                   // Then:
                                   //   target_chunk_nnz = min(
                                   //     ceil(io_target_chunk_fraction_of_cap * estimated_cap_nnz),
                                   //     byte_cap / bytes_per_nnz)
                                   //   target_chunk_bytes =
                                   //     target_chunk_nnz * bytes_per_nnz
                                   //
                                   // The default (0.5) was chosen from coarse atlas-scale
                                   // benchmarks to retain near-cap throughput while reducing
                                   // peak RSS substantially versus full-cap behavior.
                                   // An explicit io_target_chunk_bytes is not capped.
                                   double io_target_chunk_fraction_of_cap = 0.5,
                                   int n_threads = 0);
        ~BackedSparseMatrixOperator() override;

        BackedSparseMatrixOperator(const BackedSparseMatrixOperator&) = delete;
        BackedSparseMatrixOperator& operator=(const BackedSparseMatrixOperator&) = delete;
        /// Moving transfers the open file; the source is closed afterwards.
        BackedSparseMatrixOperator(BackedSparseMatrixOperator&& other) noexcept;
        BackedSparseMatrixOperator& operator=(BackedSparseMatrixOperator&& other) noexcept;

        /// @brief Release the HDF5 identifiers and the chunk cache before
        /// object destruction.
        ///
        /// Idempotent so a language binding can enforce scoped ownership even
        /// when its wrapper object remains referenced after the scope exits.
        /// The row pointers and row scale factors (8 bytes per row each) stay
        /// until destruction.
        void close();

        /// @brief True after @c close(), and for a moved-from operator.
        bool isClosed() const { return reader_ == nullptr; }

        arma::uword rows() const override { return n_obs_; } // rows = cells (obs)
        arma::uword cols() const override { return n_var_; } // cols = genes (var)
        ExecutionPolicy execution_policy() const override {
            ExecutionPolicy pol;
            pol.n_threads = static_cast<int>(n_threads_);
            return pol;
        }

        void matmat(const arma::mat& X, arma::mat& Y) const override;
        void rmatmat(const arma::mat& X, arma::mat& Y) const override;
        /// One pass over the file, whatever the number of factors and levels.
        void rmatmat_indicator(const arma::imat& labels, const arma::uvec& n_levels, arma::mat& Y) const override;

        const std::string& filePath() const { return file_path_; }
        const std::string& groupPath() const { return group_path_; }
        bool isCSR() const { return is_csr_; }
        /// @brief Resolved NNZ target per read chunk (0 for an empty matrix).
        unsigned long long targetChunkNnz() const { return target_chunk_nnz_; }

        /// @brief Extract selected columns as a dense matrix.
        ///
        /// Returns an (n_selected_rows × n_selected_cols) dense matrix containing
        /// the requested columns in request order.  When @p row_indices is non-empty,
        /// only those observation rows are included; otherwise all rows are returned.
        ///
        /// @param col_indices  Column indices to extract (0-based, request-ordered).
        /// @param row_indices  Row indices to extract (0-based); empty = all rows.
        arma::mat takeColumnsDense(const arma::uvec& col_indices,
                                   const arma::uvec& row_indices = {}) const;

        /// @brief Extract selected columns as a sparse matrix.
        ///
        /// Same semantics as takeColumnsDense but returns CSC sparse output.
        arma::sp_mat takeColumnsSparse(const arma::uvec& col_indices,
                                       const arma::uvec& row_indices = {}) const;

        /// @brief Compute fused per-row statistics in a single NNZ pass.
        ///
        /// Streams through the on-disk sparse data once, applying the
        /// lazy transform (row_scale + log1p) before accumulation.
        /// Replaces the former Pass 2 (matvec for row_sum) + Pass 3
        /// (column-chunked dense extraction for row_sum_sq / nnz).
        ///
        /// @param[out] row_sum     Sum of (transformed) values per row.
        /// @param[out] row_sum_sq  Sum of squared (transformed) values per row.
        /// @param[out] nnz         Count of stored (non-zero) entries per row.
        void rowStats(arma::vec& row_sum, arma::vec& row_sum_sq,
                      arma::vec& nnz) const;
    
    private:
        // createBackedOperator (create_backed_operator.hpp) opens the file to
        // find out what the path holds and hands it on, inside the reader, so
        // the file is opened once.
        friend std::shared_ptr<MatrixOperator> createBackedOperator(
            const std::string&, const std::string&, arma::uword, const std::vector<double>&, bool, double, size_t,
            double, int);
        BackedSparseMatrixOperator(std::unique_ptr<detail::h5::SparseChunkReader> reader,
                                   const std::string& file_path,
                                   const std::string& group_path,
                                   arma::uword chunk_size,
                                   const std::vector<double>& row_scale_factors,
                                   bool apply_log1p,
                                   double log_scale,
                                   size_t io_target_chunk_bytes,
                                   double io_target_chunk_fraction_of_cap,
                                   int n_threads);

        // Chunk-visitor entry point shared by all backed-sparse specificity
        // scans. Loads each chunk once and invokes @p visit with the chunk
        // metadata; the caller performs its own inner iteration over the
        // buffered data/indices. Public specificity overloads use this
        // visitor and therefore no longer need friend access.
        friend struct BackedSparseSpecificityWalker;
        void read_data_indices_slice_(unsigned long long start, unsigned long long count,
                                      std::vector<double>& data, std::vector<unsigned long long>& indices) const;
        void load_chunk_cached_(unsigned long long nnz_start, unsigned long long nnz_count,
                                const std::vector<double>*& data, const std::vector<unsigned long long>*& indices) const;
        void ensure_chunk_transformed_csr_(arma::uword row_start, arma::uword row_end,
                                           unsigned long long nnz_start) const;
        void ensure_chunk_transformed_csc_() const;
        arma::uword next_block_end_(arma::uword start, arma::uword limit) const;
        // The lazy transform of one stored value of row obs_index.
        inline double transform_value_(arma::uword obs_index, double value) const {
            if (no_transform_) return value;
            return transform_scaled_(value * row_scale_for_(obs_index));
        }
        inline double row_scale_for_(arma::uword obs_index) const {
            return has_row_scale_ ? row_scale_(obs_index) : 1.0;
        }
        // The lazy transform of a value that is already multiplied by its row scale.
        inline double transform_scaled_(double scaled_value) const {
            return apply_log1p_ ? lazy_log1p(scaled_value, log_scale_) : scaled_value;
        }
        // Throws std::invalid_argument("<method>: operator is closed") after close().
        void ensure_open_(const char* method) const {
            if (isClosed()) {
                throw std::invalid_argument(std::string("BackedSparseMatrixOperator::") + method +
                                            ": operator is closed");
            }
        }

        // Private CSR/CSC block kernels.
        //
        // Naming reflects true semantics of the operator's public interface
        // (S is n_obs × n_var):
        //   * ``matmat_*_impl_``  : Y = S  * X  (X (n_var × q) -> Y (n_obs × q))
        //   * ``rmatmat_*_impl_`` : Y = S' * X  (X (n_obs × q) -> Y (n_var × q))
        void matmat_csr_impl_(const arma::mat& X, arma::mat& Y) const;
        void rmatmat_csr_impl_(const arma::mat& X, arma::mat& Y) const;

        void matmat_csc_impl_(const arma::mat& X, arma::mat& Y) const;
        void rmatmat_csc_impl_(const arma::mat& X, arma::mat& Y) const;

        void take_columns_dense_csr_(const arma::uvec& col_indices,
                                     const arma::uvec& row_indices,
                                     arma::mat& out) const;
        void take_columns_dense_csc_(const arma::uvec& col_indices,
                                     const arma::uvec& row_indices,
                                     arma::mat& out) const;

        void row_stats_csr_(arma::vec& row_sum, arma::vec& row_sum_sq,
                            arma::vec& nnz) const;
        void row_stats_csc_(arma::vec& row_sum, arma::vec& row_sum_sq,
                            arma::vec& nnz) const;

        std::string file_path_;
        std::string group_path_;
        bool is_csr_;
        bool apply_log1p_;
        double log_scale_;
        bool has_row_scale_;
        bool no_transform_;
        arma::uword chunk_size_;
        unsigned long long target_chunk_nnz_;
        arma::uword n_obs_;
        arma::uword n_var_;
        arma::vec row_scale_;
        unsigned int n_threads_;

        // Owns the file, group and dataset identifiers and does every read.
        // Null after close() and in a moved-from operator.
        std::unique_ptr<detail::h5::SparseChunkReader> reader_;

        std::vector<unsigned long long> indptr_;

        // LRU-1 chunk cache: avoids re-reading the same contiguous slice on
        // back-to-back matmat/rmatmat calls that share the same chunk window.
        struct ChunkCache {
            unsigned long long start = 0;
            unsigned long long count = 0;
            bool transformed = false;
            std::vector<double> data;
            std::vector<unsigned long long> indices;
        };
        mutable ChunkCache chunk_cache_;
    };
} // namespace actionet

#endif // ACTIONET_BACKED_SPARSE_MATRIX_OPERATOR_HPP
