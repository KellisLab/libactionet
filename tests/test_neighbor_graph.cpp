// assembleGraph against the previous implementation (edge list, global sort, serial
// passes), kept here as the reference.  Graphs must be bitwise identical, for every
// similarity, both modes and every thread count.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_neighbor_graph

#include "core/parallel.hpp"
#include "core/views_arma.hpp"
#include "network/build_network_core.hpp"
#include "network/neighbor_graph.hpp"
#include "network/network_diffusion.hpp"
#include "network/network_measures.hpp"
#include "tools/enrichment.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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

template <class Fn>
bool throws_invalid_arg(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    }
}

Rows all_negative_rows(std::size_t n, std::size_t max_size, std::uint64_t seed) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<float> distance(-2.5f, -0.1f);
    Rows rows(n);
    for (std::size_t cell = 0; cell < n; ++cell) {
        std::vector<char> seen(n, 0);
        seen[cell] = 1;
        for (std::size_t tries = 1 + gen() % max_size; tries > 0; --tries) {
            const std::size_t id = gen() % n;
            if (seen[id]) continue;
            seen[id] = 1;
            rows[cell].push_back({static_cast<std::uint32_t>(id), distance(gen)});
        }
    }
    return rows;
}

void test_neighbor_graph_edge_cases() {
    // n == 1
    {
        bool ok = true;
        for (const Similarity similarity :
             {Similarity::OneMinusDistance, Similarity::CellMax, Similarity::NeighborMax}) {
            for (const bool mutual : {true, false}) {
                const CSRGraph g = actionet::assembleGraph(NeighborRows(1, 1), similarity, mutual);
                ok = ok && g.n == 1 && g.indptr == std::vector<actionet::CSROffset>{0, 0} && g.indices.empty() &&
                     g.data.empty();
            }
        }
        report(ok, "n == 1 produces empty 1-node graph");
    }

    // All-empty rows
    {
        bool ok = true;
        for (const Similarity similarity :
             {Similarity::OneMinusDistance, Similarity::CellMax, Similarity::NeighborMax}) {
            for (const bool mutual : {true, false}) {
                for (const int threads : {1, 4}) {
                    ExecutionPolicy pol;
                    pol.n_threads = threads;
                    NeighborRows rows(20, threads);
                    std::vector<Neighbor> empty;
                    for (std::size_t c = 0; c < 20; ++c) rows.set(c, empty, 0);
                    const CSRGraph g = actionet::assembleGraph(std::move(rows), similarity, mutual, pol);
                    ok = ok && g.n == 20 && g.indptr.size() == 21 &&
                         std::all_of(g.indptr.begin(), g.indptr.end(), [](actionet::CSROffset x) { return x == 0; }) &&
                         g.indices.empty() && g.data.empty();
                }
            }
        }
        report(ok, "all-empty rows produce empty graph");
    }

    // All-negative inner-product distances
    {
        bool ok = true;
        const Rows rows = all_negative_rows(40, 12, 42);
        for (const Similarity similarity : {Similarity::CellMax, Similarity::NeighborMax}) {
            for (const bool mutual : {true, false}) {
                const CSRGraph want = reference(rows, similarity, mutual);
                ok = ok && !want.data.empty();
                for (const int threads : {1, 4}) {
                    ExecutionPolicy pol;
                    pol.n_threads = threads;
                    const CSRGraph got = actionet::assembleGraph(fill(rows, threads), similarity, mutual, pol);
                    const bool positive_finite = std::all_of(got.data.begin(), got.data.end(), [](float w) {
                        return std::isfinite(w) && w >= 1e-7f;
                    });
                    ok = ok && same(got, want) && positive_finite;
                }
            }
        }
        report(ok, "all-negative ip distances match reference and stay finite/positive");
    }

    // Invalid cell / writer in NeighborRows::set
    {
        bool ok = true;
        ok = ok && throws_invalid_arg([] {
            NeighborRows rows(3, 2);
            std::vector<Neighbor> row = {{1, 0.2f}};
            rows.set(3, row, 0);
        });
        ok = ok && throws_invalid_arg([] {
            NeighborRows rows(3, 2);
            std::vector<Neighbor> empty;
            rows.set(3, empty, 0);
        });
        ok = ok && throws_invalid_arg([] {
            NeighborRows rows(3, 2);
            std::vector<Neighbor> row = {{1, 0.2f}};
            rows.set(0, row, -1);
        });
        ok = ok && throws_invalid_arg([] {
            NeighborRows rows(3, 2);
            std::vector<Neighbor> empty;
            rows.set(0, empty, -1);
        });
        ok = ok && throws_invalid_arg([] {
            NeighborRows rows(3, 2);
            std::vector<Neighbor> row = {{1, 0.2f}};
            rows.set(0, row, 2);
        });
        ok = ok && throws_invalid_arg([] {
            NeighborRows rows(3, 2);
            std::vector<Neighbor> empty;
            rows.set(0, empty, 2);
        });
        ok = ok && throws_invalid_arg([] {
            NeighborRows rows(0, 1);
            std::vector<Neighbor> empty;
            rows.set(0, empty, 0);
        });
        report(ok, "NeighborRows::set rejects invalid cell and writer indices");
    }
}

void test_build_network_edge_cases() {
    ExecutionPolicy pol;
    pol.n_threads = 1;
    pol.deterministic = true;
    pol.verbose = false;

    // Subnormal positive row (1e-40f) normalizes cleanly instead of becoming a zero-distance hub.
    {
        constexpr std::size_t n = 20;
        constexpr std::size_t dim = 8;
        std::vector<float> X(n * dim, 0.0f);
        X[0] = 1e-40f;  // positive subnormal -> normalizes to one-hot at dim 0
        for (std::size_t i = 1; i < 10; ++i) {
            const float a = 0.90f + 0.008f * static_cast<float>(i);
            X[i * dim + 0] = a;
            X[i * dim + 1] = 1.0f - a;
        }
        for (std::size_t i = 10; i < n; ++i) {
            const float delta = 0.002f * static_cast<float>(i - 10);
            X[i * dim + 4] = 0.25f + delta;
            X[i * dim + 5] = 0.25f - delta;
            X[i * dim + 6] = 0.25f;
            X[i * dim + 7] = 0.25f;
        }
        actionet::BuildNetworkParams params;
        params.algorithm = "knn";
        params.distance_metric = "jsd";
        params.k = 5;
        params.mutual_edges_only = false;

        const CSRGraph g = actionet::buildNetworkCore(
            actionet::dense_view_c(X.data(), static_cast<std::int64_t>(n), static_cast<std::int64_t>(dim)), params, pol);
        bool ok = g.n == n && (g.indptr[1] - g.indptr[0]) >= 5;
        ok = ok && std::all_of(g.data.begin(), g.data.end(), [](float w) {
            return std::isfinite(w) && w > 0.0f && w <= 1.0f;
        });
        for (actionet::CSROffset p = g.indptr[0]; p < g.indptr[1]; ++p) {
            ok = ok && g.indices[p] >= 1 && g.indices[p] < 10;
        }
        report(ok, "buildNetworkCore normalizes subnormal positive row without creating a zero-distance hub");
    }

    // n == 1 with NaN or Inf throws std::invalid_argument before early return.
    {
        float x_nan[4] = {0.25f, std::numeric_limits<float>::quiet_NaN(), 0.25f, 0.5f};
        float x_inf[4] = {0.25f, std::numeric_limits<float>::infinity(), 0.25f, 0.5f};
        float x_ok[4] = {0.25f, 0.25f, 0.25f, 0.25f};
        bool ok = true;
        for (const std::string& alg : {std::string("k*nn"), std::string("knn")}) {
            actionet::BuildNetworkParams params;
            params.algorithm = alg;
            params.distance_metric = "jsd";
            params.k = 3;
            ok = ok && throws_invalid_arg([&] {
                actionet::buildNetworkCore(actionet::dense_view_c(x_nan, 1, 4), params, pol);
            });
            ok = ok && throws_invalid_arg([&] {
                actionet::buildNetworkCore(actionet::dense_view_c(x_inf, 1, 4), params, pol);
            });
            const CSRGraph g = actionet::buildNetworkCore(actionet::dense_view_c(x_ok, 1, 4), params, pol);
            ok = ok && g.n == 1 && g.nnz() == 0;
        }
        report(ok, "buildNetworkCore validates finite input on n == 1 before early return");
    }

    // knn with k == 0 and NaN / Inf throws std::invalid_argument before early return.
    {
        std::vector<float> X_nan(5 * 4, 0.25f);
        X_nan[3 * 4 + 2] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> X_inf(5 * 4, 0.25f);
        X_inf[2 * 4 + 1] = -std::numeric_limits<float>::infinity();
        std::vector<float> X_ok(5 * 4, 0.25f);

        actionet::BuildNetworkParams params;
        params.algorithm = "knn";
        params.distance_metric = "l2";
        params.k = 0;

        bool ok = true;
        ok = ok && throws_invalid_arg([&] {
            actionet::buildNetworkCore(actionet::dense_view_c(X_nan.data(), 5, 4), params, pol);
        });
        ok = ok && throws_invalid_arg([&] {
            actionet::buildNetworkCore(actionet::dense_view_c(X_inf.data(), 5, 4), params, pol);
        });
        const CSRGraph g = actionet::buildNetworkCore(actionet::dense_view_c(X_ok.data(), 5, 4), params, pol);
        ok = ok && g.n == 5 && g.nnz() == 0;
        report(ok, "buildNetworkCore validates finite input on knn with k == 0 before early return");
    }
}

void test_coreness_invalid_indices() {
    ExecutionPolicy pol;
    pol.n_threads = 2;
    const arma::uvec labels = {0, 0, 1};
    bool ok = true;

    // Signed int32 CSR: out-of-range and negative indices
    {
        const std::vector<std::int32_t> indptr = {0, 1, 2, 2};
        const std::vector<std::int32_t> oob = {1, 3};
        const std::vector<std::int32_t> neg = {-1, 0};
        const auto v_oob = actionet::sparse_view<std::int32_t, double>(
            actionet::SparseFormat::CSR, 3, 3, 2, indptr.data(), oob.data(), nullptr, true);
        const auto v_neg = actionet::sparse_view<std::int32_t, double>(
            actionet::SparseFormat::CSR, 3, 3, 2, indptr.data(), neg.data(), nullptr, true);
        ok = ok && throws_invalid_arg([&] { actionet::computeCoreness(v_oob, pol); });
        ok = ok && throws_invalid_arg([&] { actionet::computeArchetypeCentrality(v_oob, labels, pol); });
        ok = ok && throws_invalid_arg([&] { actionet::computeCoreness(v_neg, pol); });
        ok = ok && throws_invalid_arg([&] { actionet::computeArchetypeCentrality(v_neg, labels, pol); });
    }

    // Signed int64 CSR: negative index
    {
        const std::vector<std::int64_t> indptr = {0, 1, 1, 1};
        const std::vector<std::int64_t> neg = {-2};
        const auto v_neg = actionet::sparse_view<std::int64_t, double>(
            actionet::SparseFormat::CSR, 3, 3, 1, indptr.data(), neg.data(), nullptr, true);
        ok = ok && throws_invalid_arg([&] { actionet::computeCoreness(v_neg, pol); });
        ok = ok && throws_invalid_arg([&] { actionet::computeArchetypeCentrality(v_neg, labels, pol); });
    }

    // Unsigned uint64 CSR: out-of-range index
    {
        const std::vector<arma::uword> indptr = {0, 1, 1, 1};
        const std::vector<arma::uword> oob = {3};
        const auto v_oob = actionet::sparse_view<arma::uword, double>(
            actionet::SparseFormat::CSR, 3, 3, 1, indptr.data(), oob.data(), nullptr, true);
        ok = ok && throws_invalid_arg([&] { actionet::computeCoreness(v_oob, pol); });
        ok = ok && throws_invalid_arg([&] { actionet::computeArchetypeCentrality(v_oob, labels, pol); });
    }

    // Valid triangle CSR: coreness is 2 for every node
    {
        const std::vector<std::int32_t> indptr = {0, 2, 4, 6};
        const std::vector<std::int32_t> indices = {1, 2, 0, 2, 0, 1};
        const auto v_tri = actionet::sparse_view<std::int32_t, double>(
            actionet::SparseFormat::CSR, 3, 3, 6, indptr.data(), indices.data(), nullptr, true);
        const arma::uvec cores = actionet::computeCoreness(v_tri, pol);
        ok = ok && cores.n_elem == 3 && cores[0] == 2 && cores[1] == 2 && cores[2] == 2;
    }

    report(ok, "computeCoreness and computeArchetypeCentrality reject invalid CSR indices");
}

void test_diffusion_chebyshev_stability() {
    constexpr arma::uword n = 10;
    arma::sp_mat G(n, n);
    for (arma::uword i = 0; i < n; ++i) {
        const arma::uword next = (i + 1) % n;
        G(i, next) = 1.0;
        G(next, i) = 1.0;
    }
    arma::mat X0(n, 3);
    for (arma::uword i = 0; i < n; ++i) {
        for (arma::uword c = 0; c < 3; ++c) X0(i, c) = static_cast<double>(i + 1) * static_cast<double>(c + 1);
    }

    ExecutionPolicy pol;
    pol.n_threads = 2;
    bool ok = true;

    for (const int norm_method : {0, 1, 2}) {
        const actionet::PreparedGraph P = actionet::prepareGraph(actionet::view_of(G), norm_method, pol);
        for (const double alpha : {1e-4, 1e-300, 0.0, 0.85, 1.0}) {
            // tol = 0.0 forces all 1000 Chebyshev iterations to run (past the old double overflow at ~72).
            const actionet::DiffusionParams dp{alpha, /*max_it=*/1000, /*approx=*/true, /*tol=*/0.0};
            const arma::mat out = actionet::diffuse(P, actionet::view_of(X0), dp, pol);
            ok = ok && out.n_rows == 3 && out.n_cols == n && out.is_finite();
            if (alpha == 0.0) {
                ok = ok && arma::approx_equal(out, X0.t(), "absdiff", 0.0);
            } else if (alpha == 1e-300) {
                ok = ok && arma::approx_equal(out, X0.t(), "reldiff", 1e-12);
            }
        }
    }

    // Mismatched PreparedGraph scaling vector sizes throw std::invalid_argument.
    {
        const actionet::PreparedGraph P = actionet::prepareGraph(actionet::view_of(G), 0, pol);
        const actionet::DiffusionParams dp{0.85, 5, true, 1e-8};
        actionet::PreparedGraph bad_left = P;
        bad_left.left.set_size(n - 1);
        actionet::PreparedGraph bad_right = P;
        bad_right.right.set_size(n - 1);
        ok = ok && throws_invalid_arg([&] { actionet::diffuse(bad_left, actionet::view_of(X0), dp, pol); });
        ok = ok && throws_invalid_arg([&] { actionet::diffuse(bad_right, actionet::view_of(X0), dp, pol); });
    }

    report(ok, "Chebyshev diffusion stays finite for small alpha and high max_it, and validates PreparedGraph");
}

void test_enrichment_empty_labels() {
    arma::sp_mat G(5, 5);
    for (arma::uword i = 0; i < 5; ++i) {
        G(i, (i + 1) % 5) = 1.0;
        G((i + 1) % 5, i) = 1.0;
    }
    const arma::mat empty_scores(5, 0);
    bool ok = true;
    for (const int threads : {1, 4}) {
        ExecutionPolicy pol;
        pol.n_threads = threads;
        const arma::mat out = actionet::computeGraphLabelEnrichment(G, empty_scores, pol);
        ok = ok && out.n_rows == 5 && out.n_cols == 0;
    }
    const arma::sp_mat G0(0, 0);
    const arma::mat scores0(0, 3);
    ExecutionPolicy pol;
    pol.n_threads = 2;
    const arma::mat out0 = actionet::computeGraphLabelEnrichment(G0, scores0, pol);
    ok = ok && out0.n_rows == 0 && out0.n_cols == 3;
    report(ok, "computeGraphLabelEnrichment handles n_labels == 0 and empty graph");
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

    test_neighbor_graph_edge_cases();
    test_build_network_edge_cases();
    test_coreness_invalid_indices();
    test_diffusion_chebyshev_stability();
    test_enrichment_empty_labels();

    std::fprintf(stderr, "%d failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
