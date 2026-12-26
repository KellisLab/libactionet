// assembleGraph against the previous implementation (edge list, global sort, serial
// passes), kept here as the reference.  Graphs must be bitwise identical, for every
// similarity, both modes and every thread count.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_neighbor_graph

#include "core/parallel.hpp"
#include "network/neighbor_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using actionet::CSRGraph;
using actionet::ExecutionPolicy;
using actionet::Neighbor;
using actionet::NeighborRows;
using actionet::Similarity;

namespace {

int g_failed = 0;

void report(bool ok, const std::string& name) {
    std::fprintf(stderr, "  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
    g_failed += !ok;
}

using Rows = std::vector<std::vector<Neighbor>>;

// The edge list of the previous builders: k*nn stored (neighbor, cell), knn (cell,
// neighbor), and both measured distances against the largest one into dst.
struct Edge {
    std::uint32_t src, dst;
    float value;
};

CSRGraph reference(const Rows& rows, Similarity similarity, bool mutual) {
    const std::size_t n = rows.size();
    std::vector<Edge> edges;
    for (std::uint32_t cell = 0; cell < n; ++cell) {
        for (const Neighbor& e : rows[cell]) {
            if (similarity == Similarity::NeighborMax) {
                edges.push_back({cell, e.id, e.value});
            } else {
                edges.push_back({e.id, cell, e.value});
            }
        }
    }
    const float epsilon = 1e-7f;
    if (similarity == Similarity::OneMinusDistance) {
        for (Edge& e : edges) e.value = std::max(epsilon, 1.0f - e.value);
    } else {
        std::vector<float> max_d(n, 0.0f);
        for (const Edge& e : edges) max_d[e.dst] = std::max(max_d[e.dst], e.value);
        for (Edge& e : edges) e.value = std::max(epsilon, max_d[e.dst] - e.value);
    }
    const auto lo = [](const Edge& e) { return std::min(e.src, e.dst); };
    const auto hi = [](const Edge& e) { return std::max(e.src, e.dst); };
    std::sort(edges.begin(), edges.end(), [&](const Edge& a, const Edge& b) {
        if (lo(a) != lo(b)) return lo(a) < lo(b);
        if (hi(a) != hi(b)) return hi(a) < hi(b);
        return a.src < b.src;
    });

    Rows out(n);
    for (std::size_t i = 0; i < edges.size();) {
        const std::uint32_t a = lo(edges[i]);
        const std::uint32_t b = hi(edges[i]);
        double w_ab = 0.0;
        double w_ba = 0.0;
        for (; i < edges.size() && lo(edges[i]) == a && hi(edges[i]) == b; ++i) {
            (edges[i].src == a ? w_ab : w_ba) += edges[i].value;
        }
        float weight = 0.0f;
        if (mutual) {
            if (w_ab <= 0.0 || w_ba <= 0.0) continue;
            weight = std::sqrt(static_cast<float>(w_ab * w_ba));
        } else {
            weight = static_cast<float>(0.5 * (w_ab + w_ba));
        }
        out[a].push_back({b, weight});
        out[b].push_back({a, weight});
    }
    CSRGraph g;
    g.n = n;
    g.indptr = {0};
    for (const auto& row : out) {
        for (const Neighbor& e : row) {
            g.indices.push_back(e.id);
            g.data.push_back(e.value);
        }
        g.indptr.push_back(g.indices.size());
    }
    return g;
}

bool same(const CSRGraph& a, const CSRGraph& b) {
    return a.n == b.n && a.indptr == b.indptr && a.indices == b.indices && a.data.size() == b.data.size() &&
           (a.data.empty() || std::memcmp(a.data.data(), b.data.data(), a.data.size() * sizeof(float)) == 0);
}

Rows random_rows(std::size_t n, std::size_t max_size, bool negative, std::uint64_t seed) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<float> distance(negative ? -0.5f : 0.0f, 1.1f);
    Rows rows(n);
    for (std::size_t cell = 0; cell < n; ++cell) {
        if (gen() % 11 == 0) continue;  // no neighbors
        std::vector<char> seen(n, 0);
        seen[cell] = 1;
        for (std::size_t tries = gen() % (max_size + 1); tries > 0; --tries) {
            const std::size_t id = gen() % 3 == 0 ? gen() % n : (cell + n - max_size / 2 % n + gen() % (max_size + 1)) % n;
            if (seen[id]) continue;
            seen[id] = 1;
            rows[cell].push_back({static_cast<std::uint32_t>(id), distance(gen)});
        }
    }
    return rows;
}

NeighborRows fill(const Rows& rows, int n_threads) {
    ExecutionPolicy pol;
    pol.n_threads = n_threads;
    NeighborRows out(rows.size(), n_threads);
    actionet::parallel_for_safe(0, static_cast<std::ptrdiff_t>(rows.size()), pol, actionet::Schedule::Dynamic(16),
                                [&](std::ptrdiff_t cell) {
        std::vector<Neighbor> row = rows[static_cast<std::size_t>(cell)];
#if defined(_OPENMP)
        out.set(static_cast<std::size_t>(cell), row, omp_get_thread_num());
#else
        out.set(static_cast<std::size_t>(cell), row, 0);
#endif
    });
    return out;
}

} // namespace

int main() {
    const char* names[] = {"1 - d", "cell max", "neighbor max"};
    struct Case {
        std::size_t n, max_size;
    };
    for (const Case c : {Case{2, 1}, Case{40, 12}, Case{3000, 60}, Case{700, 699}}) {
        for (const Similarity similarity : {Similarity::OneMinusDistance, Similarity::CellMax, Similarity::NeighborMax}) {
            for (const bool mutual : {true, false}) {
                bool ok = true;
                std::size_t edges = 0;
                for (std::uint64_t seed = 0; seed < 5; ++seed) {
                    const Rows rows = random_rows(c.n, c.max_size, similarity != Similarity::OneMinusDistance, seed);
                    const CSRGraph want = reference(rows, similarity, mutual);
                    edges += want.indices.size();
                    for (const int threads : {1, 3, 8}) {
                        ExecutionPolicy pol;
                        pol.n_threads = threads;
                        ok = ok && same(actionet::assembleGraph(fill(rows, threads), similarity, mutual, pol), want);
                    }
                }
                report(ok, "n=" + std::to_string(c.n) + ", " + names[static_cast<int>(similarity)] +
                               (mutual ? ", mutual" : ", union") + " (" + std::to_string(edges) + " entries)");
            }
        }
    }

    report(actionet::assembleGraph(NeighborRows(0, 1), Similarity::CellMax, false).indptr.size() == 1, "no cells");

    bool threw = false;
    try {
        NeighborRows rows(3, 1);
        std::vector<Neighbor> row = {{3, 0.5f}};
        rows.set(0, row, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    report(threw, "a neighbor out of range throws");

    // A block holds 131072 neighbors: rows must not move when a writer starts a new one.
    {
        const std::size_t n = 200001;
        NeighborRows rows(n, 1);
        for (std::size_t cell = 0; cell < n; ++cell) {
            std::vector<Neighbor> row = {{static_cast<std::uint32_t>((cell + 1) % n), 0.25f},
                                         {static_cast<std::uint32_t>((cell + n - 1) % n), 0.25f}};
            rows.set(cell, row, 0);
        }
        const CSRGraph g = actionet::assembleGraph(std::move(rows), Similarity::OneMinusDistance, true);
        report(g.indices.size() == 2 * n && std::all_of(g.data.begin(), g.data.end(), [](float w) { return w == 0.75f; }),
               "a ring over several blocks");
    }

    std::fprintf(stderr, "%d failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
