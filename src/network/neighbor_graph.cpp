#include "network/neighbor_graph.hpp"

#include "core/checks.hpp"
#include "core/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <utility>

namespace actionet {

namespace {

constexpr std::size_t kBlockSize = std::size_t(1) << 17;  // neighbors (1 MiB)
constexpr std::int64_t kCellsPerTask = 256;
constexpr float kMinSimilarity = 1e-7f;

bool by_id(const Neighbor& a, const Neighbor& b) { return a.id < b.id; }

// body(cell) for every cell, in parallel.
template <class Body>
void for_cells(std::size_t n_cells, const ExecutionPolicy& pol, Body&& body) {
    const auto n = static_cast<std::int64_t>(n_cells);
    parallel_for_safe(0, (n + kCellsPerTask - 1) / kCellsPerTask, pol, Schedule::Dynamic(1), [&](std::ptrdiff_t t) {
        const std::int64_t end = std::min(n, (t + 1) * kCellsPerTask);
        for (std::int64_t cell = t * kCellsPerTask; cell < end; ++cell) body(static_cast<std::size_t>(cell));
    });
}

void store_max(std::atomic<float>& target, float value) {
    float seen = target.load(std::memory_order_relaxed);
    while (value > seen && !target.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
}

void distances_to_similarities(NeighborRows& rows, Similarity similarity, const ExecutionPolicy& pol) {
    const std::size_t n = rows.n_cells();
    std::vector<std::atomic<float>> neighbor_max(similarity == Similarity::NeighborMax ? n : 0);
    if (similarity == Similarity::NeighborMax) {
        for (std::atomic<float>& m : neighbor_max) m.store(0.0f, std::memory_order_relaxed);
        for_cells(n, pol, [&](std::size_t cell) {
            const Neighbor* row = rows.row(cell);
            for (std::uint32_t p = 0; p < rows.size(cell); ++p) store_max(neighbor_max[row[p].id], row[p].value);
        });
    }
    for_cells(n, pol, [&](std::size_t cell) {
        Neighbor* row = rows.row(cell);
        const std::uint32_t size = rows.size(cell);
        float cell_max = 0.0f;
        if (similarity == Similarity::CellMax) {
            for (std::uint32_t p = 0; p < size; ++p) cell_max = std::max(cell_max, row[p].value);
        }
        for (std::uint32_t p = 0; p < size; ++p) {
            const float reference = similarity == Similarity::OneMinusDistance ? 1.0f
                                    : similarity == Similarity::CellMax
                                        ? cell_max
                                        : neighbor_max[row[p].id].load(std::memory_order_relaxed);
            row[p].value = std::max(kMinSimilarity, reference - row[p].value);
        }
    });
}

// Finds the pairs with both directions and stores minus the weight of the edge in both
// entries.  Similarities are positive, so the sign tells the two kinds of entries apart.
// The lower-numbered cell handles the pair: no other task reads or writes its two values.
void join_directions(NeighborRows& rows, bool mutual_edges_only, const ExecutionPolicy& pol) {
    for_cells(rows.n_cells(), pol, [&](std::size_t cell) {
        const Neighbor self{static_cast<CSRVertexIndex>(cell), 0.0f};
        Neighbor* row = rows.row(cell);
        Neighbor* end = row + rows.size(cell);
        for (Neighbor* entry = std::upper_bound(row, end, self, by_id); entry != end; ++entry) {
            Neighbor* other = rows.row(entry->id);
            Neighbor* other_end = other + rows.size(entry->id);
            Neighbor* reverse = std::lower_bound(other, other_end, self, by_id);
            if (reverse == other_end || reverse->id != self.id) continue;
            const double there = entry->value;
            const double back = reverse->value;
            const float weight = mutual_edges_only ? std::sqrt(static_cast<float>(there * back))
                                                   : static_cast<float>(0.5 * (there + back));
            entry->value = -weight;
            reverse->value = -weight;
        }
    });
}

CSRGraph with_degrees(const std::vector<CSROffset>& degree) {
    CSRGraph g;
    g.n = degree.size();
    g.indptr.resize(degree.size() + 1);
    g.indptr[0] = 0;
    for (std::size_t cell = 0; cell < degree.size(); ++cell) g.indptr[cell + 1] = g.indptr[cell] + degree[cell];
    g.indices.resize(g.indptr.back());
    g.data.resize(g.indptr.back());
    return g;
}

CSRGraph mutual_graph(NeighborRows& rows, const ExecutionPolicy& pol) {
    const std::size_t n = rows.n_cells();
    std::vector<CSROffset> degree(n);
    for_cells(n, pol, [&](std::size_t cell) {
        const Neighbor* row = rows.row(cell);
        degree[cell] = static_cast<CSROffset>(
            std::count_if(row, row + rows.size(cell), [](const Neighbor& e) { return e.value < 0.0f; }));
    });
    CSRGraph g = with_degrees(degree);
    for_cells(n, pol, [&](std::size_t cell) {
        const Neighbor* row = rows.row(cell);
        CSROffset at = g.indptr[cell];
        for (std::uint32_t p = 0; p < rows.size(cell); ++p) {
            if (row[p].value >= 0.0f) continue;
            g.indices[at] = row[p].id;
            g.data[at] = -row[p].value;
            ++at;
        }
    });
    return g;
}

// Every entry gives an edge; entries without a reverse are also written to the row of
// their neighbor, after its own entries, and those rows are sorted at the end.
CSRGraph union_graph(NeighborRows& rows, const ExecutionPolicy& pol) {
    const std::size_t n = rows.n_cells();
    std::vector<std::atomic<CSROffset>> added(n);
    for (std::atomic<CSROffset>& a : added) a.store(0, std::memory_order_relaxed);
    for_cells(n, pol, [&](std::size_t cell) {
        const Neighbor* row = rows.row(cell);
        for (std::uint32_t p = 0; p < rows.size(cell); ++p) {
            if (row[p].value > 0.0f) added[row[p].id].fetch_add(1, std::memory_order_relaxed);
        }
    });
    std::vector<CSROffset> degree(n);
    for (std::size_t cell = 0; cell < n; ++cell) degree[cell] = rows.size(cell) + added[cell].load();
    CSRGraph g = with_degrees(degree);

    // added[cell] becomes the next free position in the row of cell.
    for (std::size_t cell = 0; cell < n; ++cell) added[cell].store(g.indptr[cell] + rows.size(cell));
    for_cells(n, pol, [&](std::size_t cell) {
        const Neighbor* row = rows.row(cell);
        CSROffset at = g.indptr[cell];
        for (std::uint32_t p = 0; p < rows.size(cell); ++p, ++at) {
            const bool one_way = row[p].value > 0.0f;
            const float weight = one_way ? static_cast<float>(0.5 * static_cast<double>(row[p].value)) : -row[p].value;
            g.indices[at] = row[p].id;
            g.data[at] = weight;
            if (!one_way) continue;
            const CSROffset reverse = added[row[p].id].fetch_add(1, std::memory_order_relaxed);
            g.indices[reverse] = static_cast<CSRVertexIndex>(cell);
            g.data[reverse] = weight;
        }
    });
    const auto n_i64 = static_cast<std::int64_t>(n);
    parallel_for_safe(0, (n_i64 + kCellsPerTask - 1) / kCellsPerTask, pol, Schedule::Dynamic(1),
                      [&](std::ptrdiff_t t) {
        const std::int64_t end = std::min(n_i64, (t + 1) * kCellsPerTask);
        std::vector<Neighbor> row;
        for (std::int64_t c = t * kCellsPerTask; c < end; ++c) {
            const auto cell = static_cast<std::size_t>(c);
            const CSROffset begin = g.indptr[cell];
            const CSROffset size = g.indptr[cell + 1] - begin;
            if (size == rows.size(cell)) continue;  // nothing was added
            row.resize(static_cast<std::size_t>(size));
            for (CSROffset p = 0; p < size; ++p) {
                row[static_cast<std::size_t>(p)] = {g.indices[begin + p], g.data[begin + p]};
            }
            std::sort(row.begin(), row.end(), by_id);
            for (CSROffset p = 0; p < size; ++p) {
                g.indices[begin + p] = row[static_cast<std::size_t>(p)].id;
                g.data[begin + p] = row[static_cast<std::size_t>(p)].value;
            }
        }
    });
    return g;
}

} // namespace

NeighborRows::NeighborRows(std::size_t n_cells, int n_writers)
    : begin_(n_cells, nullptr), size_(n_cells, 0), writers_(static_cast<std::size_t>(std::max(n_writers, 1))) {}

void NeighborRows::set(std::size_t cell, std::vector<Neighbor>& row, int writer) {
    throw_if(cell >= n_cells(), "NeighborRows: cell ", cell, " is outside the valid range [0, ", n_cells(), ")");
    throw_if(writer < 0 || static_cast<std::size_t>(writer) >= writers_.size(), "NeighborRows: writer ", writer,
             " is outside the valid range [0, ", writers_.size(), ")");
    if (row.empty()) return;
    throw_if(row.size() > std::numeric_limits<std::uint32_t>::max(), "NeighborRows: row of cell ", cell, " has ",
             row.size(), " entries, exceeding uint32_t range");
    std::sort(row.begin(), row.end(), by_id);
    throw_if(row.back().id >= n_cells(), "NeighborRows: neighbor ", row.back().id, " of cell ", cell,
             " is outside the valid range [0, ", n_cells(), ")");

    Writer& w = writers_[static_cast<std::size_t>(writer)];
    if (w.capacity - w.used < row.size()) {
        w.capacity = std::max(kBlockSize, row.size());
        w.blocks.emplace_back(new Neighbor[w.capacity]);
        w.used = 0;
    }
    Neighbor* to = w.blocks.back().get() + w.used;
    std::copy(row.begin(), row.end(), to);
    w.used += row.size();
    begin_[cell] = to;
    size_[cell] = static_cast<std::uint32_t>(row.size());
}

CSRGraph assembleGraph(NeighborRows rows, Similarity similarity, bool mutual_edges_only, const ExecutionPolicy& pol) {
    distances_to_similarities(rows, similarity, pol);
    join_directions(rows, mutual_edges_only, pol);
    return mutual_edges_only ? mutual_graph(rows, pol) : union_graph(rows, pol);
}

} // namespace actionet
