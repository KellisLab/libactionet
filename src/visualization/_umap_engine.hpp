#ifndef ACTIONET_VISUALIZATION_UMAP_ENGINE_HPP
#define ACTIONET_VISUALIZATION_UMAP_ENGINE_HPP

// Internal stages of layoutUmap, declared here for umap_layout.cpp and its tests
// (tests/test_umap_layout.cpp): edge preparation (spec §4), the schedule step (§6.4), one epoch of
// batch mode in its two passes (§7) and one epoch of the in-place mode (§8).

#include "core/execution_policy.hpp"
#include "core/views.hpp"
#include "_umap_gradients.hpp"
#include "_umap_optimizers.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace actionet::umap_internal {

/// One kept edge of the prepared graph: 16 bytes.
struct EdgeRecord {
    std::uint32_t tail;  // j
    float period;        // T_q = w_max / w_q, in epochs
    float next_s;        // the time at which the edge is next due
    float next_n;        // the time up to which its negatives have been drawn
};
static_assert(sizeof(EdgeRecord) == 16, "edge records are 16 bytes");

/// The kept edges of a graph in CSR order: row i's edges are edges[offsets[i], offsets[i + 1]).
struct PreparedEdges {
    std::int64_t n = 0;                   // vertices
    std::vector<std::uint64_t> offsets;   // n + 1 entries
    std::unique_ptr<EdgeRecord[]> edges;  // m entries
    std::uint64_t m = 0;                  // kept edges
    double w_max = 0.0;                   // largest candidate weight (0 without candidates)
};

/// offsets[i + 1] holds the count of row i and offsets[0] is 0; afterwards offsets[i] is the sum
/// of the counts of rows before i (exact uint64 arithmetic).
void counts_to_offsets(std::uint64_t* offsets, std::int64_t n) noexcept;

/// Prepare the edges of a square graph, CSR or CSC (converted once), with V5's checks of the
/// indices and weights (std::invalid_argument). Candidates are entries with w > 0 and j != i;
/// those with w >= w_max / n_epochs are kept, in stored order.
PreparedEdges prepare_edges(const SparseView& G, int n_epochs, double negative_sample_rate,
                            const ExecutionPolicy& pol);

/// Schedule step of a due edge at time t (the caller has checked next_s <= t): advances next_s by
/// the period, returns the number of negatives to draw and advances next_n past them. Throws
/// std::logic_error for more than 255 draws, which valid input cannot reach.
inline unsigned schedule_step(EdgeRecord& rec, float t, float rate) {
    rec.next_s = rec.next_s + rec.period;
    const float neg_period = rec.period / rate;
    const float x = (t - rec.next_n) / neg_period;
    float n_draws = 0.0f;
    if (x > 0.0f) {
        if (!(x < 256.0f)) throw std::logic_error("layoutUmap: more than 255 negative draws for one edge");
        n_draws = std::trunc(x);
    }
    rec.next_n = rec.next_n + n_draws * neg_period;
    return static_cast<unsigned>(n_draws);
}

/// y + alpha h: the update of a coordinate by a step alpha along h (shared with the tests, so that
/// a replay rounds the same way).
inline float moved(float y, float alpha, float h) noexcept { return y + alpha * h; }

/// What one epoch needs besides the coordinates.
struct EpochContext {
    std::uint64_t epoch = 0;  // e
    float time = 1.0f;        // t = e + 1
    float rate = 3.0f;        // (float) negative_sample_rate
    std::uint64_t key = 0;    // stream_key(seed)
    TermConstants terms;
};

/// Pass A of a batch epoch: grad[i] = the sum of row i's clipped terms at Y (n x d, row-major), the
/// attractive ones scaled by eta. Advances the schedule of every due edge. Parallel over rows;
/// the result does not depend on the thread count.
void batch_gradient(PreparedEdges& E, const float* Y, int d, const EpochContext& ctx, float eta, float* grad,
                    const ExecutionPolicy& pol);

/// Pass B of a batch epoch: one SGD step, or one Adam step (with its moments m1, m2), of each of the
/// `count` coordinates.
void sgd_pass(float* Y, const float* grad, std::int64_t count, float alpha_e, const ExecutionPolicy& pol);
void adam_pass(float* Y, const float* grad, float* m1, float* m2, std::int64_t count, float alpha_e,
               const AdamStepConstants& k, const ExecutionPolicy& pol);

/// One epoch of the in-place mode: SGD that moves the head (+alpha_e h) and the tail (-alpha_e h)
/// of each due edge, and the head of each negative. On one thread when pol.deterministic is set.
void inplace_epoch(PreparedEdges& E, float* Y, int d, const EpochContext& ctx, float alpha_e,
                   const ExecutionPolicy& pol);

} // namespace actionet::umap_internal

#endif // ACTIONET_VISUALIZATION_UMAP_ENGINE_HPP
