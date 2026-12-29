#ifndef ACTIONET_BACKED_DENSE_MATRIX_OPERATOR_HPP
#define ACTIONET_BACKED_DENSE_MATRIX_OPERATOR_HPP

#include "decomposition/matrix_operator.hpp"
#include "utils_internal/utils_parallel.hpp"
#include <hdf5.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace actionet {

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
    /// @par Lifetime
    /// @c close() releases the HDF5 identifiers; the operator keeps no slab
    /// between calls.  After it, every method that reads the matrix throws
    /// @c std::invalid_argument ("operator is closed"); @c rows(), @c cols(),
    /// @c filePath(), @c groupPath() and @c effectiveChunkSize() keep working.
    /// A moved-from operator is closed.
    ///
    /// @par Thread-safety
    /// All @c const methods (@c matvec, @c rmatvec, @c matmat, @c rmatmat,
    /// @c takeColumnsDense, @c takeColumnsSparse, @c readSlab, @c rowStats)
    /// are safe to call on different operator instances concurrently.  A
    /// @b single instance must not be used from several host threads at once:
    /// its HDF5 identifiers are not protected by a lock.  OpenMP is used
    /// internally for the log1p pass of a slab that only the calling method
    /// owns.
    class BackedDenseMatrixOperator final : public MatrixOperator {
    public:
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
        BackedDenseMatrixOperator(BackedDenseMatrixOperator&& other) noexcept;
        BackedDenseMatrixOperator& operator=(BackedDenseMatrixOperator&& other) noexcept;

        /// @brief Close all HDF5 identifiers before object destruction.
        ///
        /// Idempotent so a language binding can enforce scoped ownership even
        /// when its wrapper object remains referenced after the scope exits.
        void close() { close_handles_(); }

        /// @brief True after @c close(), and for a moved-from operator.
        bool isClosed() const { return file_id_ < 0; }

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
        void read_slab_(arma::uword obs_start, arma::uword obs_count,
                        arma::mat& slab) const;
        void apply_transforms_(arma::uword obs_start, arma::mat& slab) const;
        void close_handles_();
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

        hid_t file_id_;
        hid_t dataset_id_;
    };

} // namespace actionet

#endif // ACTIONET_BACKED_DENSE_MATRIX_OPERATOR_HPP
