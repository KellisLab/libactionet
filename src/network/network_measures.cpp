#include "network/network_measures.hpp"

#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "core/views_arma.hpp"
#include "kernels/sparse_kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

namespace {

using Vertex = std::uint32_t;

// Rows per task of the parallel degree count, and vertices between cancellation points.
constexpr std::int64_t kRowsPerTask = 4096;

// The vertices of each group in increasing order: members[start[g], start[g + 1]).
struct Groups {
    std::vector<Vertex> members;
    std::vector<std::int64_t> start;

    std::int64_t count() const { return static_cast<std::int64_t>(start.size()) - 1; }
    std::int64_t size(std::int64_t g) const { return start[g + 1] - start[g]; }
};

Groups one_group(std::int64_t n) {
    Groups groups;
    groups.members.resize(static_cast<std::size_t>(n));
    std::iota(groups.members.begin(), groups.members.end(), Vertex{0});
    groups.start = {0, n};
    return groups;
}

Groups group_by_label(const arma::uvec& labels) {
    Groups groups;
    groups.start.assign(static_cast<std::size_t>(labels.max()) + 2, 0);
    for (const arma::uword label : labels) ++groups.start[label + 1];
    std::partial_sum(groups.start.begin(), groups.start.end(), groups.start.begin());
    std::vector<std::int64_t> next(groups.start.begin(), groups.start.end() - 1);
    groups.members.resize(labels.n_elem);
    for (arma::uword v = 0; v < labels.n_elem; ++v) groups.members[next[labels[v]]++] = static_cast<Vertex>(v);
    return groups;
}

// Coreness of every vertex within the subgraph induced by its group (Batagelj and
// Zaversnik).  The peeling reads the rows of the graph itself and skips neighbors
// in other groups, so it needs no copy of any edge.  Groups touch disjoint entries
// of cores, pos and vert, and can run in parallel.
template <class I>
class InducedCoreness {
public:
    InducedCoreness(const I* indptr, const I* indices, const arma::uvec* labels, const Groups& groups)
        : indptr_(indptr), indices_(indices), labels_(labels != nullptr ? labels->memptr() : nullptr), groups_(groups),
          cores_(groups.members.size()), pos_(groups.members.size()), vert_(groups.members.size()) {}

    void count_degrees(const actionet::ExecutionPolicy& pol, const char* who) {
        const auto n = static_cast<std::int64_t>(cores_.size());
        const std::int64_t n_tasks = (n + kRowsPerTask - 1) / kRowsPerTask;
        actionet::parallel_for_safe(0, n_tasks, pol, actionet::Schedule::Dynamic(1), [&](std::ptrdiff_t t) {
            const std::int64_t end = std::min(n, (t + 1) * kRowsPerTask);
            for (std::int64_t v = t * kRowsPerTask; v < end; ++v) {
                Vertex degree = 0;
                for (I p = indptr_[v]; p < indptr_[v + 1]; ++p) {
                    const I u = indices_[p];
                    if constexpr (std::is_signed_v<I>) {
                        actionet::throw_if(u < 0, who, ": column index ", u, " is out of range [0, ", n, ")");
                    }
                    actionet::throw_if(static_cast<std::uint64_t>(u) >= static_cast<std::uint64_t>(n), who,
                                       ": column index ", u, " is out of range [0, ", n, ")");
                    degree += same_group(v, static_cast<std::int64_t>(u));
                }
                cores_[v] = degree;
            }
        });
    }

    // Turns the degrees of group g into its coreness.
    void peel(std::int64_t g) {
        const Vertex* members = groups_.members.data() + groups_.start[g];
        Vertex* vert = vert_.data() + groups_.start[g];
        const std::int64_t m = groups_.size(g);

        // bin[d]: position in vert of the first vertex of degree d
        Vertex max_degree = 0;
        for (std::int64_t i = 0; i < m; ++i) max_degree = std::max(max_degree, cores_[members[i]]);
        std::vector<Vertex> bin(static_cast<std::size_t>(max_degree) + 2, 0);
        for (std::int64_t i = 0; i < m; ++i) ++bin[static_cast<std::size_t>(cores_[members[i]]) + 1];
        std::partial_sum(bin.begin(), bin.end(), bin.begin());
        {
            std::vector<Vertex> next(bin.begin(), bin.end() - 1);
            for (std::int64_t i = 0; i < m; ++i) {
                const Vertex v = members[i];
                pos_[v] = next[cores_[v]]++;
                vert[pos_[v]] = v;
            }
        }

        for (std::int64_t i = 0; i < m; ++i) {
            if (i % kRowsPerTask == 0) actionet::cancellation_point();
            const Vertex v = vert[i];
            for (I p = indptr_[v]; p < indptr_[v + 1]; ++p) {
                const auto u = static_cast<Vertex>(indices_[p]);
                if (!same_group(v, u) || cores_[u] <= cores_[v]) continue;
                // Swap u with the first vertex of its degree, then move the boundary past it.
                const Vertex du = cores_[u];
                const Vertex pu = pos_[u];
                const Vertex pw = bin[du];
                const Vertex w = vert[pw];
                if (u != w) {
                    pos_[u] = pw;
                    pos_[w] = pu;
                    vert[pu] = w;
                    vert[pw] = u;
                }
                ++bin[du];
                --cores_[u];
            }
        }
    }

    const std::vector<Vertex>& cores() const { return cores_; }

private:
    bool same_group(std::int64_t v, std::int64_t u) const { return labels_ == nullptr || labels_[u] == labels_[v]; }

    const I* indptr_;
    const I* indices_;
    const arma::uword* labels_;
    const Groups& groups_;
    std::vector<Vertex> cores_;
    std::vector<Vertex> pos_;
    std::vector<Vertex> vert_;
};

// Runs f(engine) on the rows of G.  CSC input needs an index-only transpose first.
template <class F>
void with_coreness(const actionet::SparseView& G, const arma::uvec* labels, const Groups& groups,
                   const actionet::ExecutionPolicy& pol, const char* who, F&& f) {
    actionet::SparseView rows = G;
    rows.values = nullptr;  // only the pattern matters
    actionet::kernels::OwnedSparse transposed;
    if (G.fmt == actionet::SparseFormat::CSC) {
        transposed = actionet::kernels::other_format(rows, pol);
        rows = transposed.view;
    }
    actionet::with_indices(rows, who, [&](const auto* indptr, const auto* indices) {
        InducedCoreness engine(indptr, indices, labels, groups);
        engine.count_degrees(pol, who);
        f(engine);
    });
}

void check_graph(const actionet::SparseView& G, const char* who) {
    actionet::kernels::check_sparse_input(G, who);
    actionet::throw_if(G.rows != G.cols, who, ": the graph must be square, got ", G.rows, " x ", G.cols);
    actionet::throw_if(G.rows > static_cast<std::int64_t>(std::numeric_limits<Vertex>::max()), who, ": too many nodes (",
                       G.rows, ")");
}

} // namespace

namespace actionet {
    arma::uvec computeCoreness(const SparseView& G, const ExecutionPolicy& pol) {
        check_graph(G, "computeCoreness");
        arma::uvec out(static_cast<arma::uword>(G.rows), arma::fill::none);
        if (G.rows == 0) return out;

        const Groups all = one_group(G.rows);
        with_coreness(G, nullptr, all, pol, "computeCoreness", [&](auto& engine) {
            const CancellationScope scope(effective_token(pol));
            engine.peel(0);
            std::copy(engine.cores().begin(), engine.cores().end(), out.begin());
        });
        return out;
    }

    arma::uvec computeCoreness(const arma::sp_mat& G) { return computeCoreness(view_of(G), ExecutionPolicy{}); }

    arma::vec computeArchetypeCentrality(const SparseView& G, const arma::uvec& sample_assignments,
                                         const ExecutionPolicy& pol) {
        check_graph(G, "computeArchetypeCentrality");
        const auto n = static_cast<arma::uword>(G.rows);
        throw_if(sample_assignments.n_elem != n, "computeArchetypeCentrality: sample_assignments has ",
                 sample_assignments.n_elem, " entries but G has ", n, " rows");

        arma::vec conn(n, arma::fill::zeros);
        if (n == 0) return conn;
        const arma::uword max_assign = sample_assignments.max();
        throw_if(max_assign >= n, "computeArchetypeCentrality: assignment label ", max_assign,
                 " must be smaller than the number of nodes (", n, ")");

        const Groups groups = group_by_label(sample_assignments);
        // Largest first, so that the last tasks are short.
        std::vector<std::int64_t> order(static_cast<std::size_t>(groups.count()));
        std::iota(order.begin(), order.end(), std::int64_t{0});
        std::stable_sort(order.begin(), order.end(),
                         [&](std::int64_t a, std::int64_t b) { return groups.size(a) > groups.size(b); });
        while (!order.empty() && groups.size(order.back()) == 0) order.pop_back();

        with_coreness(G, &sample_assignments, groups, pol, "computeArchetypeCentrality", [&](auto& engine) {
            parallel_for_safe(0, static_cast<std::ptrdiff_t>(order.size()), pol, Schedule::Dynamic(1),
                              [&](std::ptrdiff_t t) {
                const std::int64_t g = order[static_cast<std::size_t>(t)];
                engine.peel(g);
                const Vertex* members = groups.members.data() + groups.start[g];
                arma::vec cores(static_cast<arma::uword>(groups.size(g)), arma::fill::none);
                for (arma::uword i = 0; i < cores.n_elem; ++i) cores[i] = engine.cores()[members[i]];
                const double sigma = arma::stddev(cores);
                const double scale = sigma == 0 ? 1 : sigma;
                for (arma::uword i = 0; i < cores.n_elem; ++i) conn[members[i]] = cores[i] / scale;
            });
        });
        return conn;
    }

    arma::vec computeArchetypeCentrality(const arma::sp_mat& G, const arma::uvec& sample_assignments) {
        return computeArchetypeCentrality(view_of(G), sample_assignments, ExecutionPolicy{});
    }
} // namespace actionet
