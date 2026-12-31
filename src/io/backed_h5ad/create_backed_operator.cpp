#include "io/backed_h5ad/create_backed_operator.hpp"
#include "io/backed_h5ad/backed_sparse_matrix_operator.hpp"
#include "io/backed_h5ad/backed_dense_matrix_operator.hpp"

#include "_h5_utils.hpp"
#include "chunk_reader.hpp"

#include <memory>
#include <stdexcept>
#include <utility>

namespace actionet {

    std::shared_ptr<MatrixOperator> createBackedOperator(
        const std::string& file_path,
        const std::string& group_path,
        arma::uword chunk_size,
        const std::vector<double>& row_scale_factors,
        bool apply_log1p,
        double log_scale,
        size_t io_target_chunk_bytes,
        double io_target_chunk_fraction_of_cap,
        int n_threads,
        size_t resident_budget_bytes,
        bool fuse_normal,
        bool prefetch) {

        // One H5Fopen per operator: open the file, look at the object at
        // group_path, and hand the open file to the reader of the concrete
        // operator. Every step takes its own guarded section (the opener,
        // the probe, the reader); none is held across the construction.
        // If a step throws, the RAII owners close what is open.
        detail::h5::File file(detail::h5::open_h5_readonly(
            file_path, "createBackedOperator", detail::h5::kOperatorSieveBytes));
        const H5I_type_t obj_type = detail::h5::probe_object_type(file.get(), group_path);
        if (obj_type == H5I_BADID) {
            throw std::runtime_error("createBackedOperator: path not found: " + group_path);
        }

        if (obj_type == H5I_GROUP) {
            auto reader = std::make_unique<detail::h5::SparseChunkReader>(std::move(file), group_path);
            // Not make_shared: the constructor that takes a reader is private.
            return std::shared_ptr<BackedSparseMatrixOperator>(new BackedSparseMatrixOperator(
                std::move(reader),
                file_path,
                group_path,
                chunk_size,
                row_scale_factors,
                apply_log1p,
                log_scale,
                io_target_chunk_bytes,
                io_target_chunk_fraction_of_cap,
                n_threads,
                resident_budget_bytes,
                fuse_normal,
                prefetch));
        } else if (obj_type == H5I_DATASET) {
            // A dense matrix is always streamed, with separate products and without
            // read-ahead: resident_budget_bytes, fuse_normal and prefetch are not used.
            const size_t slab_budget = io_target_chunk_bytes > 0
                ? io_target_chunk_bytes
                : 256ULL * 1024 * 1024;
            auto reader = std::make_unique<detail::h5::DenseSlabReader>(std::move(file), group_path);
            return std::shared_ptr<BackedDenseMatrixOperator>(new BackedDenseMatrixOperator(
                std::move(reader),
                file_path,
                group_path,
                chunk_size,
                row_scale_factors,
                apply_log1p,
                log_scale,
                slab_budget,
                n_threads));
        }
        throw std::runtime_error(
            "createBackedOperator: HDF5 object at '" + group_path +
            "' is neither a group (sparse) nor a dataset (dense)");
    }

} // namespace actionet
