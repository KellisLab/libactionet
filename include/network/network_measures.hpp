// Tools for graph operations
#ifndef ACTIONET_NETWORK_MEASURES_HPP
#define ACTIONET_NETWORK_MEASURES_HPP

#include "libactionet_config.hpp"
#include "core/execution_policy.hpp"
#include "core/views.hpp"

// Exported
namespace actionet {
    /// @brief Compute k-core/coreness values for each node.
    ///
    /// Reads the pattern of the graph only. CSR input is used in place; CSC input takes one
    /// index-only transpose. The neighbors of a node are the entries of its row.
    ///
    /// @param G Graph adjacency matrix (square).
    /// @param pol Threads and cancellation. The peeling itself is serial.
    /// @return Coreness per node.
    arma::uvec computeCoreness(const SparseView& G, const ExecutionPolicy& pol = {});

    /// @brief `computeCoreness` on an Armadillo matrix, with all available threads.
    arma::uvec computeCoreness(const arma::sp_mat& G);

    /// @brief Compute archetype-specific centrality scores.
    ///
    /// The coreness of each node within the subgraph of the nodes with its label, divided by the
    /// standard deviation of the coreness in that subgraph (if it is not 0). Labels run in parallel;
    /// results do not depend on the thread count. Input handling as in `computeCoreness`.
    ///
    /// @param G Graph adjacency matrix (square).
    /// @param sample_assignments Label per node, smaller than the number of nodes.
    /// @param pol Threads and cancellation.
    /// @return Centrality per node.
    arma::vec computeArchetypeCentrality(const SparseView& G, const arma::uvec& sample_assignments,
                                         const ExecutionPolicy& pol = {});

    /// @brief `computeArchetypeCentrality` on an Armadillo matrix, with all available threads.
    arma::vec computeArchetypeCentrality(const arma::sp_mat& G, const arma::uvec& sample_assignments);
} // namespace actionet

#endif //ACTIONET_NETWORK_MEASURES_HPP
