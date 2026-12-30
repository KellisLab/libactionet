#ifndef ACTIONET_CREATE_BACKED_OPERATOR_HPP
#define ACTIONET_CREATE_BACKED_OPERATOR_HPP

#include "decomposition/matrix_operator.hpp"
#include "io/backed_h5ad/backed_options.hpp"
#include <memory>
#include <string>
#include <vector>

namespace actionet {

    /// @brief Create the appropriate backed MatrixOperator for an h5ad path.
    ///
    /// Probes the HDF5 object at @p group_path to determine whether it is:
    ///   - a group containing sparse CSR/CSC datasets → BackedSparseMatrixOperator
    ///   - a 2D dataset → BackedDenseMatrixOperator
    ///
    /// The file is opened once (one @c H5Fopen): the operator takes over the
    /// file that the probe opened.  If anything throws, no HDF5 identifier
    /// stays open.  The HDF5 calls run in guarded sections
    /// (@c io/h5_guard.hpp), so the function may be called from any thread.
    ///
    /// @param file_path         Path to the .h5ad file.
    /// @param group_path        HDF5 path (e.g. "/X", "/layers/counts").
    /// @param chunk_size        Upper bound on rows per slab / chunk.
    /// @param row_scale_factors Per-observation scale factors (or empty).
    /// @param apply_log1p       Apply log1p element-wise.
    /// @param log_scale         Scalar multiplier applied after log1p transform.
    ///                          Defaults to 1.0 (natural log behavior).
    /// @param io_target_chunk_bytes Approximate target bytes per sparse read chunk.
    ///                              Set >0 to force an explicit byte target.
    ///                              Set 0 to enable automatic NNZ-targeted chunking.
    /// @param io_target_chunk_fraction_of_cap Auto-target multiplier used when
    ///                              io_target_chunk_bytes == 0.
    /// @param n_threads         OpenMP thread count hint for backed operator compute
    ///                          loops (0 = auto, 1 = serial).
    /// @param resident_budget_bytes Bytes of decoded blocks a sparse operator may
    ///                          keep in memory (its "Resident mode"): the blocks are
    ///                          kept when all of them fit, and later passes then read
    ///                          nothing.  0 (the default) keeps nothing.  Results do
    ///                          not depend on it.  The library has no policy for the
    ///                          value; the caller decides how much memory it may use.
    ///                          Ignored for a dense matrix, which is always streamed.
    /// @param fuse_normal       On by default. Let a sparse operator on a CSR file
    ///                          with cells >= genes compute @c normal_matmat in one
    ///                          pass and report @c normal_matmat_is_fused(), which
    ///                          makes @c svdHalko run its fused variant: half the
    ///                          passes, and results that equal the unfused ones up
    ///                          to rounding (@c backed_options.hpp).  A CSR file
    ///                          with fewer cells than genes, a CSC file and a dense
    ///                          matrix do not fuse, with or without the option.
    ///                          @c false: nothing fuses, and every result is
    ///                          bitwise that of the separate products.
    /// @param prefetch          Let a pass of a sparse operator read the next block
    ///                          on a thread of its own while the current one is
    ///                          decoded and used ("Prefetch" of
    ///                          @c BackedSparseMatrixOperator).  Results do not
    ///                          depend on it.  Ignored for a dense matrix.
    ///
    /// Auto-target math for sparse inputs (CSR and CSC alike):
    ///   bytes_per_nnz = raw plus decoded bytes of one nonzero
    ///                   (backed::decode_bytes_per_nnz: 12 for float64 values
    ///                   with int32 indices, both decoded in place)
    ///   mean_nnz_per_obs = total_nnz / n_obs
    ///   estimated_cap_nnz = chunk_size * mean_nnz_per_obs
    ///   target_chunk_nnz = min(ceil(io_target_chunk_fraction_of_cap * estimated_cap_nnz),
    ///                          256 MiB / bytes_per_nnz)
    ///   target_chunk_bytes = target_chunk_nnz * bytes_per_nnz
    ///
    /// Default fraction is 0.5 (picked empirically for a memory-first default
    /// that preserves near-cap throughput on atlas-scale backed SVD workloads).
    ///
    /// @return A shared_ptr to the appropriate MatrixOperator subclass.
    std::shared_ptr<MatrixOperator> createBackedOperator(
        const std::string& file_path,
        const std::string& group_path = "/X",
        arma::uword chunk_size = 4096,
        const std::vector<double>& row_scale_factors = {},
        bool apply_log1p = false,
        double log_scale = 1.0,
        size_t io_target_chunk_bytes = 0,
        double io_target_chunk_fraction_of_cap = 0.5,
        int n_threads = 0,
        size_t resident_budget_bytes = 0,
        bool fuse_normal = backed::kFuseNormalDefault,
        bool prefetch = backed::kPrefetchDefault);

} // namespace actionet

#endif // ACTIONET_CREATE_BACKED_OPERATOR_HPP
