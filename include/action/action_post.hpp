// Postprocess ACTION output
#ifndef ACTIONET_ACTION_POST_HPP
#define ACTIONET_ACTION_POST_HPP

#include "libactionet_config.hpp"
#include "core/execution_policy.hpp"

// Exported
namespace actionet {
    // Structs
    /// @brief Stores the output of <code>collectArchetypes()</code>.
    ///
    /// Members:
    /// - <b>selected_archs</b>: Indices of retained archetypes.
    /// - <b>C_stacked</b>: Row-wise concatenation of filtered C matrices.
    /// - <b>H_stacked</b>: Column-wise concatenation of filtered H matrices.
    struct ResCollectArch {
        arma::uvec selected_archs; // If hub removal requested, this will hold the indices
        // of retained archetypes
        arma::mat C_stacked; // Stacking of C matrices, after potentially removing the hub
        // archetypes
        arma::mat H_stacked; // Stacking of H matrices, after potentially removing the hub
        // archetypes
    };

    /// @brief Stores the output of <code>mergeArchetypes()</code>.
    ///
    /// Members:
    /// - <b>selected_archetypes</b>: Indices of representative archetypes.
    /// - <b>C_merged</b>: Reduced representative C matrix.
    /// - <b>H_merged</b>: Reduced representative H matrix.
    /// - <b>assigned_archetypes</b>: Assignment per observation.
    struct ResMergeArch {
        arma::uvec selected_archetypes;
        arma::mat C_merged;
        arma::mat H_merged;
        arma::uvec assigned_archetypes;
    };

    /// @brief Filter and aggregate multi-level archetypes.
    ///
    /// Drops archetypes with low specificity (z-score of their transitivity in the
    /// correlation network of the rows of H), without a landmark cell that supports
    /// them, or with fewer than min_obs supporting cells. An archetype whose H row is
    /// constant has no correlations; it does not affect the test of the others.
    ///
    /// @param C_stacked Pre-stacked C matrix from <code>decompACTION()</code> (n_cells x T).
    /// @param H_stacked Pre-stacked H matrix from <code>decompACTION()</code> (T x n_cells).
    /// @param spec_th Archetypes with a specificity z-score below this are dropped.
    /// @param min_obs Minimum observations per archetype.
    /// @param pol Threads and cancellation. The result does not depend on the thread count,
    ///            which does not limit the correlations: they use the BLAS library's threads.
    ///
    /// @return <code>ResCollectArch</code> with pruned C/H and selected indices.
    /// @throws std::invalid_argument if no archetype is left.
    ResCollectArch
        collectArchetypes(const arma::mat& C_stacked, const arma::mat& H_stacked, double spec_th = -3,
                          int min_obs = 3, const ExecutionPolicy& pol = {});

    /// @brief <code>ResCollectArch</code> with a sparse C.
    struct ResCollectArchSparse {
        arma::uvec selected_archs;
        arma::sp_mat C_stacked;
        arma::mat H_stacked;
    };

    /// @brief The same for a sparse C, consuming H: it is freed once its retained rows are
    /// copied, and moved if nothing is pruned.
    ResCollectArchSparse
        collectArchetypes(const arma::sp_mat& C_stacked, arma::mat&& H_stacked, double spec_th = -3,
                          int min_obs = 3, const ExecutionPolicy& pol = {});

    /// @brief Identify and merge redundant archetypes into a representative subset.
    ///
    /// @param S_r Reduced data matrix (<em>k</em> x <em>obs</em>).
    /// @param C_stacked Filtered C matrix from <code>collectArchetypes()</code>.
    /// @param H_stacked Filtered H matrix from <code>collectArchetypes()</code>.
    ///        <b>Modified in place:</b> each column (cell) is scaled to sum to 1.
    ///        <code>runACTION()</code> returns the scaled matrix.
    /// @param pol Threads and cancellation.
    ///
    /// @return <code>ResMergeArch</code> with merged results and assignments.
    /// @throws std::invalid_argument if there are no archetypes to merge.
    ResMergeArch
        mergeArchetypes(const arma::mat& S_r, const arma::mat& C_stacked, arma::mat& H_stacked,
                        const ExecutionPolicy& pol);

    /// @brief <code>ResMergeArch</code> with a sparse C.
    struct ResMergeArchSparse {
        arma::uvec selected_archetypes;
        arma::sp_mat C_merged;
        arma::mat H_merged;
        arma::uvec assigned_archetypes;
    };

    /// @brief The same for a sparse C.
    ResMergeArchSparse
        mergeArchetypes(const arma::mat& S_r, const arma::sp_mat& C_stacked, arma::mat& H_stacked,
                        const ExecutionPolicy& pol);

    /// @brief The same with a thread count (0 = auto). Kept for <code>actionet-r</code>.
    ResMergeArch
        mergeArchetypes(const arma::mat& S_r, const arma::mat& C_stacked, arma::mat& H_stacked, int thread_no = 0);
} // namespace actionet

#endif //ACTIONET_ACTION_POST_HPP
