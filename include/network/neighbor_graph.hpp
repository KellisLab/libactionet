// Assembly of a symmetric graph from the neighbors found for each cell.
//
// This is the boundary between the neighbor search and the graph: any search that
// fills a NeighborRows can use assembleGraph.
#ifndef ACTIONET_NEIGHBOR_GRAPH_HPP
#define ACTIONET_NEIGHBOR_GRAPH_HPP

#include "core/execution_policy.hpp"
#include "network/build_network_core.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace actionet {

    struct Neighbor {
        CSRVertexIndex id;
        float value;  // distance; assembleGraph turns it into a similarity in place
    };

    /// @brief The neighbors of each cell, written by parallel queries.
    ///
    /// Each writer (thread) appends to blocks of its own, which are never reallocated, so growing
    /// needs no second copy.
    class NeighborRows {
    public:
        NeighborRows(std::size_t n_cells, int n_writers);

        /// @brief Store the neighbors of a cell, sorted by id. `row` is left sorted.
        ///
        /// Ids must be distinct, different from `cell`, and smaller than the number of cells.
        /// Each cell is set at most once; different writers may run concurrently.
        void set(std::size_t cell, std::vector<Neighbor>& row, int writer);

        std::size_t n_cells() const { return size_.size(); }
        std::uint32_t size(std::size_t cell) const { return size_[cell]; }
        Neighbor* row(std::size_t cell) { return begin_[cell]; }

    private:
        struct alignas(64) Writer {
            std::vector<std::unique_ptr<Neighbor[]>> blocks;
            std::size_t used = 0;
            std::size_t capacity = 0;
        };

        std::vector<Neighbor*> begin_;
        std::vector<std::uint32_t> size_;
        std::vector<Writer> writers_;
    };

    /// @brief How a distance `d` from a cell to its neighbor becomes a similarity (at least 1e-7).
    enum class Similarity {
        OneMinusDistance,  ///< 1 - d
        CellMax,           ///< largest distance among the cell's neighbors, minus d
        NeighborMax,       ///< largest distance at which any cell has this neighbor, minus d
    };

    /// @brief Symmetric CSR graph (sorted, without diagonal) of the neighbor rows, which it consumes.
    ///
    /// With `mutual_edges_only`, an edge needs both directions and its weight is the geometric mean of
    /// the two similarities. Otherwise it is their arithmetic mean, a missing direction counting as 0.
    /// The result does not depend on the thread count.
    CSRGraph assembleGraph(NeighborRows rows, Similarity similarity, bool mutual_edges_only,
                           const ExecutionPolicy& pol = {});

} // namespace actionet

#endif //ACTIONET_NEIGHBOR_GRAPH_HPP
