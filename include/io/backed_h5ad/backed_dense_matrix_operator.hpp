#ifndef ACTIONET_BACKED_DENSE_MATRIX_OPERATOR_HPP
#define ACTIONET_BACKED_DENSE_MATRIX_OPERATOR_HPP

#include "decomposition/matrix_operator.hpp"
#include "utils_internal/utils_parallel.hpp"
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace actionet {

    namespace detail::h5 {
        // The HDF5 side of the operator (src/io/backed_h5ad/chunk_reader.hpp).
        class DenseSlabReader;
    } // namespace detail::h5

    /// @brief MatrixOperator implementation backed by dense AnnData h5ad storage.
    ///
    /// The underlying h5ad matrix is stored as obs x var (cells x genes).
    /// This operator exposes the native obs x var shape (cells x genes),
    /// matching the AnnData-native orientation contract (Plan 02).
    ///
    /// Dense slabs are read via HDF5 hyperslabs.  The user-supplied chunk_size
    /// is treated as an upper bound on rows-per-slab; the actual slab height is
    /// internally clamped to a byte budget (default 256 MiB) to keep peak memory
    /// bounded regardless of the number of features.
    ///
    /// @par Lazy transform
    /// Every value read from disk is transformed by @c apply_transforms_ as
    /// @code v_out = apply_log1p ? log1p(row_scale * v_in) * log_scale : row_scale * v_in @endcode
    /// with the row_scale factor of the value's obs row (1.0 when no factors
    /// are given); @c log_scale applies only with @c apply_log1p.  The
    /// logarithm is the exact @c std::log1p in double (@c lazy_transform.hpp),
    /// the function the sparse operator and the native persisted transform
    /// use.  Stored zeros stay exactly 0, since @c log1p(0) is 0, so
    /// @c rowStats counts the same nonzero entries with and without the
    /// transform.  The log pass runs on the operator's thread team and its
    /// result does not depend on the thread count.
    ///
    /// @par Performance
    /// This operator is correct but slow, and that is a known limitation:
    /// dense backed matrices are rare.  Every pass reads the whole matrix,
    /// converted to double by HDF5 and then transposed, serially with the
    /// products; a column take reads full rows.  One pass over 25,000 x
    /// 31,728 float32 values takes about 8 s.  Prefer a CSR file, or a matrix
    /// in memory.  The @c prefetch option of @c createBackedOperator is
    /// ignored.
    ///
    /// @par No resident mode
    /// Every pass reads the file: the operator keeps no slab.  The resident
    /// budget of @c createBackedOperator applies to sparse matrices only and
    /// is ignored for a dense one.
    ///
    /// @par No fused normal product, no side products
    /// @c normal_matmat is the default of @c MatrixOperator (two passes),
    /// @c normal_matmat_is_fused() and @c reads_storage_per_pass() are false,
    /// and the @c fuse_normal option of @c createBackedOperator is ignored:
    /// Halko makes @c 2 * (iters + 1) passes over a dense file, and kernel
    /// reductions and corrections make their setup products separately.
    ///
    /// @par Lifetime
    /// The operator opens the file once and keeps it and the dataset open
    /// until @c close() or destruction.  The identifiers belong to a private
    /// reader, so a constructor that throws leaves none open.  @c close()
    /// releases the reader; the operator keeps no slab between calls.  After
    /// it, every method that reads the matrix throws @c std::invalid_argument
    /// ("operator is closed"); @c rows(), @c cols(), @c filePath(),
    /// @c groupPath() and @c effectiveChunkSize() keep working.  A moved-from
    /// operator is closed.
    ///
    /// @par Thread-safety
    /// - HDF5 calls are serialized for the whole process: opening, every slab
    ///   read, @c close() and destruction each run in guarded sections
    ///   (@c io/h5_guard.hpp).  Different operator objects, on the same file
    ///   or on different files, can therefore be used from different threads
    ///   at the same time, and next to other HDF5 users that take the same
    ///   lock.  Transforms and products run outside the lock.
    /// - One operator object is not synchronized.  The @c const methods keep
    ///   no state between calls, but the contract is that of every
    ///   @c MatrixOperator: call its methods, @c close() included, from one
    ///   thread at a time.
    /// - OpenMP is used inside a call, for the log1p pass of a slab that is
    ///   already in memory.  No HDF5 call is made from an OpenMP region.
    class BackedDenseMatrixOperator final : public MatrixOperator {
    public:
        /// @brief Open @p file_path (one @c H5Fopen) and the dense matrix at
        /// @p group_path.
        ///
        /// @param file_path        Path to the .h5ad file.
        /// @param group_path       HDF5 path to the dense dataset (e.g. "/X" or "/layers/counts").
        /// @param chunk_size       Upper bound on observation rows per slab.
        /// @param row_scale_factors Per-observation scale factors (length n_obs, or empty).
        /// @param apply_log1p       Apply log1p transform to each element.
        /// @param log_scale         Scalar multiplier applied after log1p.
        ///                          Defaults to 1.0.
        /// @param slab_byte_budget  Maximum bytes per dense slab buffer (default 256 MiB).
        /// @param n_threads         OpenMP thread count hint for compute loops (0 = auto, 1 = serial).
        BackedDenseMatrixOperator(const std::string& file_path,
                                  const std::string& group_path = "/X",
                                  arma::uword chunk_size = 4096,
                                  const std::vector<double>& row_scale_factors = {},
                                  bool apply_log1p = false,
                                  double log_scale = 1.0,
                                  size_t slab_byte_budget = 256ULL * 1024 * 1024,
                                  int n_threads = 0);
        ~BackedDenseMatrixOperator() override;

        BackedDenseMatrixOperator(const BackedDenseMatrixOperator&) = delete;
        BackedDenseMatrixOperator& operator=(const BackedDenseMatrixOperator&) = delete;
        /// Moving transfers the open file; the source is closed afterwards.
        BackedDenseMatrixOperator(BackedDenseMatrixOperator&& other) noexcept;
        BackedDenseMatrixOperator& operator=(BackedDenseMatrixOperator&& other) noexcept;

        /// @brief Close all HDF5 identifiers before object destruction.
        ///
        /// Idempotent so a language binding can enforce scoped ownership even
        /// when its wrapper object remains referenced after the scope exits.
        void close();

        /// @brief True after @c close(), and for a moved-from operator.
        bool isClosed() const { return reader_ == nullptr; }

        arma::uword rows() const override { return n_obs_; }  // rows = cells (obs)
        arma::uword cols() const override { return n_var_; }  // cols = genes (var)
        bool products_use_blas() const override { return true; }
        ExecutionPolicy execution_policy() const override {
            ExecutionPolicy pol;
            pol.n_threads = static_cast<int>(n_threads_);
            return pol;
        }

        void matmat(const arma::mat& X, arma::mat& Y) const override;
        void rmatmat(const arma::mat& X, arma::mat& Y) const override;

        const std::string& filePath() const { return file_path_; }
        const std::string& groupPath() const { return group_path_; }
        arma::uword effectiveChunkSize() const { return effective_chunk_size_; }

        /// @brief Extract selected columns as a dense matrix via matmat with a
        ///        selector matrix.
        ///
        /// @param col_indices  Column indices to extract (0-based, request-ordered).
        /// @param row_indices  Row indices to extract (0-based); empty = all rows.
        arma::mat takeColumnsDense(const arma::uvec& col_indices,
                                   const arma::uvec& row_indices = {}) const;

        /// @brief Extract selected columns as a sparse matrix.
        arma::sp_mat takeColumnsSparse(const arma::uvec& col_indices,
                                       const arma::uvec& row_indices = {}) const;

        /// @brief Read an obs-chunk into a dense matrix (obs_count × n_var).
        ///
        /// The slab is read from HDF5 and all configured transforms (log1p,
        /// row_scale) are applied before returning.  The resulting matrix has
        /// @p obs_count rows and n_var columns.
        ///
        /// @param obs_start  First observation row to read.
        /// @param obs_count  Number of rows to read (clamped to available rows).
        /// @param slab       Output matrix; resized to (obs_count × n_var).
        void readSlab(arma::uword obs_start, arma::uword obs_count, arma::mat& slab) const {
            ensure_open_("readSlab");
            const arma::uword clamped = std::min(obs_count, n_obs_ - obs_start);
            read_slab_(obs_start, clamped, slab);
            apply_transforms_(obs_start, slab);
        }

        /// @brief Compute fused per-row statistics in a single slab pass.
        ///
        /// Reads each observation-chunk once (applying the configured
        /// row_scale + log1p transform), accumulating row_sum, row_sum_sq
        /// and the count of nonzero entries. Signature mirrors the
        /// BackedSparseMatrixOperator counterpart so callers can be
        /// templated across the two operator types.
        ///
        /// @param[out] row_sum     Sum of (transformed) values per row.
        /// @param[out] row_sum_sq  Sum of squared (transformed) values per row.
        /// @param[out] nnz         Count of nonzero entries per row.
        void rowStats(arma::vec& row_sum, arma::vec& row_sum_sq,
                      arma::vec& nnz) const;

    private:
        // createBackedOperator (create_backed_operator.hpp) opens the file to
        // find out what the path holds and hands it on, inside the reader, so
        // the file is opened once.
        friend std::shared_ptr<MatrixOperator> createBackedOperator(
            const std::string&, const std::string&, arma::uword, const std::vector<double>&, bool, double, size_t,
            double, int, size_t, bool, bool);
        BackedDenseMatrixOperator(std::unique_ptr<detail::h5::DenseSlabReader> reader,
                                  const std::string& file_path,
                                  const std::string& group_path,
                                  arma::uword chunk_size,
                                  const std::vector<double>& row_scale_factors,
                                  bool apply_log1p,
                                  double log_scale,
                                  size_t slab_byte_budget,
                                  int n_threads);

        void read_slab_(arma::uword obs_start, arma::uword obs_count,
                        arma::mat& slab) const;
        void apply_transforms_(arma::uword obs_start, arma::mat& slab) const;
        // Throws std::invalid_argument("<method>: operator is closed") after close().
        void ensure_open_(const char* method) const {
            if (isClosed()) {
                throw std::invalid_argument(std::string("BackedDenseMatrixOperator::") + method +
                                            ": operator is closed");
            }
        }

        std::string file_path_;
        std::string group_path_;
        bool apply_log1p_;
        double log_scale_;
        arma::uword chunk_size_;
        arma::uword effective_chunk_size_;
        arma::uword n_obs_;
        arma::uword n_var_;
        arma::vec row_scale_;
        unsigned int n_threads_;

        // Owns the file and dataset identifiers and does every read. Null
        // after close() and in a moved-from operator.
        std::unique_ptr<detail::h5::DenseSlabReader> reader_;
    };

} // namespace actionet

#endif // ACTIONET_BACKED_DENSE_MATRIX_OPERATOR_HPP
