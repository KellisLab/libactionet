// UMAP, t-UMAP and LargeVis layout engine, written from the clean-room specification
// plans/core_cleanup/PL_umap_layout_spec.md (python repository). Section numbers below are the spec's.

#include "visualization/umap_layout.hpp"

#include "_umap_engine.hpp"
#include "_umap_gradients.hpp"
#include "_umap_optimizers.hpp"
#include "_umap_rng.hpp"
#include "umap_curve_fit.hpp"

#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "core/views_arma.hpp"
#include "kernels/sparse_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace actionet {

namespace umap_internal {

namespace {

// Rows per task of the passes over rows, and coordinates per task of the passes over coordinates.
// The coordinate blocks are fixed, so every coordinate takes the same code path for every thread
// count.
constexpr std::int64_t kRowsPerTask = 256;
constexpr std::int64_t kCoordsPerTask = 16384;

// Limits of the parameters and inputs (§3.2, §3.4, §10.2).
constexpr int kMaxEpochs = 1 << 16;
constexpr double kMaxStep = 1e6;
constexpr double kMinSpread = 1e-3, kMaxSpread = 1e3;
constexpr double kMinA = 1e-30, kMaxA = 1e30;
constexpr double kMinB = 1e-3, kMaxB = 16.0;
constexpr double kMinGamma = 1e-30, kMaxGamma = 1e6;
constexpr double kMinRate = 1e-6, kMaxRate = 100.0;
constexpr double kMaxFitRatio = 2.0;  // min_dist / spread when fitting
constexpr std::int64_t kMaxVertices = std::int64_t(1) << 32;
constexpr std::int64_t kMaxStored = std::int64_t(1) << 36;

std::int64_t n_tasks(std::int64_t items, std::int64_t per_task) { return (items + per_task - 1) / per_task; }

// ---- Reading a graph (§4) ---------------------------------------------------------------

template <class T>
struct StoredWeight {
    const T* values;
    double operator()(std::int64_t p) const { return static_cast<double>(values[p]); }
};

struct UnitWeight {
    double operator()(std::int64_t) const { return 1.0; }
};

// f(indptr, indices, weight) for the view's dtypes.
template <class F>
void with_graph_arrays(const SparseView& G, F&& f) {
    with_indices(G, "layoutUmap", [&](const auto* indptr, const auto* indices) {
        if (G.values == nullptr) {
            f(indptr, indices, UnitWeight{});
        } else if (G.value_t == DType::F32) {
            f(indptr, indices, StoredWeight<float>{static_cast<const float*>(G.values)});
        } else {
            f(indptr, indices, StoredWeight<double>{static_cast<const double*>(G.values)});
        }
    });
}

template <class I>
bool index_in_range(I j, std::int64_t n) {
    // A negative signed index becomes a huge unsigned value.
    return static_cast<std::uint64_t>(j) < static_cast<std::uint64_t>(n);
}

// V5 for one stored entry: slice `outer`, inner index j, weight w. `inner_name` names the index.
template <class I>
void check_entry(std::int64_t outer, I j, double w, std::int64_t n, const char* outer_name, const char* inner_name) {
    throw_if(!index_in_range(j, n), "layoutUmap: ", inner_name, " index ", j, " of ", outer_name, " ", outer,
             " is out of range [0, ", n, ")");
    throw_if(!(w >= 0.0) || !std::isfinite(w), "layoutUmap: the weight of the entry in ", outer_name, " ", outer,
             ", ", inner_name, " ", j, " must be finite and non-negative, got ", w);
}

// V5 over the arrays of a CSC graph, before it is converted.
void check_csc_entries(const SparseView& G, const ExecutionPolicy& pol) {
    const std::int64_t n = G.cols;
    with_graph_arrays(G, [&](const auto* indptr, const auto* indices, auto weight) {
        parallel_for_safe(0, n_tasks(n, kRowsPerTask), pol, Schedule::Dynamic(1), [&](std::ptrdiff_t t) {
            const std::int64_t c1 = std::min(n, (t + 1) * kRowsPerTask);
            for (std::int64_t c = t * kRowsPerTask; c < c1; ++c) {
                const auto p1 = static_cast<std::int64_t>(indptr[c + 1]);
                for (auto p = static_cast<std::int64_t>(indptr[c]); p < p1; ++p) {
                    check_entry(c, indices[p], weight(p), n, "column", "row");
                }
            }
        });
    });
}

template <class I, class W>
void prepare_rows(const I* indptr, const I* indices, W weight, int n_epochs, float rate, PreparedEdges& E,
                  const ExecutionPolicy& pol) {
    const std::int64_t n = E.n;
    const std::int64_t tasks = n_tasks(n, kRowsPerTask);

    // Pass 1: V5, and the largest candidate weight (w > 0, j != i) of each task.
    std::vector<double> task_max(static_cast<std::size_t>(tasks), 0.0);
    parallel_for_safe(0, tasks, pol, Schedule::Dynamic(1), [&](std::ptrdiff_t t) {
        const std::int64_t i1 = std::min(n, (t + 1) * kRowsPerTask);
        double largest = 0.0;
        for (std::int64_t i = t * kRowsPerTask; i < i1; ++i) {
            const auto p1 = static_cast<std::int64_t>(indptr[i + 1]);
            for (auto p = static_cast<std::int64_t>(indptr[i]); p < p1; ++p) {
                const double w = weight(p);
                check_entry(i, indices[p], w, n, "row", "column");
                if (w > 0.0 && static_cast<std::int64_t>(indices[p]) != i) largest = std::max(largest, w);
            }
        }
        task_max[static_cast<std::size_t>(t)] = largest;
    });
    E.w_max = 0.0;
    for (const double w : task_max) E.w_max = std::max(E.w_max, w);
    if (E.w_max == 0.0) return;  // no candidate: m = 0

    // Pass 2: the kept count of each row (w >= w_max / N), into offsets[i + 1].
    const double threshold = E.w_max / static_cast<double>(n_epochs);
    std::uint64_t* offsets = E.offsets.data();
    const auto kept = [&](std::int64_t i, std::int64_t p, double w) {
        return w > 0.0 && w >= threshold && static_cast<std::int64_t>(indices[p]) != i;
    };
    parallel_for_safe(0, tasks, pol, Schedule::Dynamic(1), [&](std::ptrdiff_t t) {
        const std::int64_t i1 = std::min(n, (t + 1) * kRowsPerTask);
        for (std::int64_t i = t * kRowsPerTask; i < i1; ++i) {
            std::uint64_t count = 0;
            const auto p1 = static_cast<std::int64_t>(indptr[i + 1]);
            for (auto p = static_cast<std::int64_t>(indptr[i]); p < p1; ++p) count += kept(i, p, weight(p)) ? 1 : 0;
            offsets[i + 1] = count;
        }
    });
    counts_to_offsets(offsets, n);
    E.m = offsets[n];
    if (E.m == 0) return;

    // Pass 3: the records, in stored order.
    E.edges.reset(new EdgeRecord[static_cast<std::size_t>(E.m)]);
    EdgeRecord* edges = E.edges.get();
    const double w_max = E.w_max;
    parallel_for_safe(0, tasks, pol, Schedule::Dynamic(1), [&](std::ptrdiff_t t) {
        const std::int64_t i1 = std::min(n, (t + 1) * kRowsPerTask);
        for (std::int64_t i = t * kRowsPerTask; i < i1; ++i) {
            std::uint64_t q = offsets[i];
            const auto p1 = static_cast<std::int64_t>(indptr[i + 1]);
            for (auto p = static_cast<std::int64_t>(indptr[i]); p < p1; ++p) {
                const double w = weight(p);
                if (!kept(i, p, w)) continue;
                EdgeRecord& rec = edges[q++];
                rec.tail = static_cast<std::uint32_t>(indices[p]);
                rec.period = static_cast<float>(w_max / w);
                rec.next_s = rec.period;
                rec.next_n = rec.period / rate;
            }
        }
    });
}

// ---- Batch mode (§7) --------------------------------------------------------------------

template <UmapMethod M, int D>
void batch_rows(PreparedEdges& E, const float* Y, int d, const EpochContext& ctx, float eta, float* grad,
                const ExecutionPolicy& pol) {
    const std::int64_t n = E.n;
    const auto n32 = static_cast<std::uint32_t>(n);
    const std::uint64_t* offsets = E.offsets.data();
    EdgeRecord* edges = E.edges.get();
    const auto width = static_cast<std::size_t>(d);
    parallel_for_safe(0, n_tasks(n, kRowsPerTask), pol, Schedule::Dynamic(1), [&](std::ptrdiff_t t) {
        const TermConstants k = ctx.terms;  // a local copy: no store through grad can change it
        const float time = ctx.time, rate = ctx.rate;
        const std::uint64_t key = ctx.key, epoch = ctx.epoch;
        float fixed_delta[D > 0 ? D : 1];
        float fixed_g[D > 0 ? D : 1];
        std::vector<float> scratch;
        if constexpr (D == 0) scratch.resize(width);
        float* delta = D > 0 ? fixed_delta : scratch.data();
        const std::int64_t i1 = std::min(n, (t + 1) * kRowsPerTask);
        for (std::int64_t i = t * kRowsPerTask; i < i1; ++i) {
            float* g = D > 0 ? fixed_g : grad + static_cast<std::size_t>(i) * width;
            for (int c = 0; c < row_width<D>(d); ++c) g[c] = 0.0f;
            const float* yi = Y + static_cast<std::size_t>(i) * width;
            for (std::uint64_t q = offsets[i]; q < offsets[i + 1]; ++q) {
                EdgeRecord& rec = edges[q];
                if (!(rec.next_s <= time)) continue;
                const unsigned n_draws = schedule_step(rec, time, rate);
                add_attraction<M, D>(yi, Y + static_cast<std::size_t>(rec.tail) * width, d, k, eta, g, delta);
                for (unsigned sigma = 0; sigma < n_draws; ++sigma) {
                    const std::uint32_t neg = bounded_draw(draw64(key, draw_counter(epoch, q, sigma)), n32);
                    add_repulsion<M, D>(yi, Y + static_cast<std::size_t>(neg) * width, d, k, g, delta);
                }
            }
            if constexpr (D > 0) {
                float* out = grad + static_cast<std::size_t>(i) * width;
                for (int c = 0; c < D; ++c) out[c] = g[c];
            }
        }
    });
}

template <UmapMethod M>
void batch_rows_dims(PreparedEdges& E, const float* Y, int d, const EpochContext& ctx, float eta, float* grad,
                     const ExecutionPolicy& pol) {
    switch (d) {
        case 2: batch_rows<M, 2>(E, Y, d, ctx, eta, grad, pol); break;
        case 3: batch_rows<M, 3>(E, Y, d, ctx, eta, grad, pol); break;
        default: batch_rows<M, 0>(E, Y, d, ctx, eta, grad, pol); break;
    }
}

// ---- In-place mode (§8) -----------------------------------------------------------------

// Relaxed atomic accesses: plain moves on x86-64 and arm64, and no data race in the C++ memory model
// when rows run concurrently (Hogwild).
inline float load_relaxed(const float* p) noexcept {
    float v;
    __atomic_load(p, &v, __ATOMIC_RELAXED);
    return v;
}

inline void store_relaxed(float* p, float v) noexcept { __atomic_store(p, &v, __ATOMIC_RELAXED); }

struct RelaxedLoad {
    float operator()(const float* p) const noexcept { return load_relaxed(p); }
};

template <UmapMethod M, int D>
void inplace_rows(PreparedEdges& E, float* Y, int d, const EpochContext& ctx, float alpha_e,
                  const ExecutionPolicy& pol) {
    const std::int64_t n = E.n;
    const auto n32 = static_cast<std::uint32_t>(n);
    const std::uint64_t* offsets = E.offsets.data();
    EdgeRecord* edges = E.edges.get();
    const auto width = static_cast<std::size_t>(d);
    parallel_for_safe(0, n_tasks(n, kRowsPerTask), pol, Schedule::Dynamic(1), [&](std::ptrdiff_t t) {
        const TermConstants k = ctx.terms;
        float fixed_delta[D > 0 ? D : 1];
        std::vector<float> scratch;
        if constexpr (D == 0) scratch.resize(width);
        float* delta = D > 0 ? fixed_delta : scratch.data();
        const std::int64_t i1 = std::min(n, (t + 1) * kRowsPerTask);
        for (std::int64_t i = t * kRowsPerTask; i < i1; ++i) {
            float* yi = Y + static_cast<std::size_t>(i) * width;
            for (std::uint64_t q = offsets[i]; q < offsets[i + 1]; ++q) {
                EdgeRecord& rec = edges[q];
                if (!(rec.next_s <= ctx.time)) continue;
                const unsigned n_draws = schedule_step(rec, ctx.time, ctx.rate);
                float* yj = Y + static_cast<std::size_t>(rec.tail) * width;
                const float s = squared_distance<D>(yi, yj, d, delta, RelaxedLoad{});
                if (s > 0.0f) {
                    const float kappa = attraction_coefficient<M>(s, k);
                    for (int c = 0; c < row_width<D>(d); ++c) {
                        const float h = clip_component(kappa * delta[c], k.clip);
                        store_relaxed(yi + c, moved(load_relaxed(yi + c), alpha_e, h));
                        store_relaxed(yj + c, moved(load_relaxed(yj + c), -alpha_e, h));
                    }
                }
                for (unsigned sigma = 0; sigma < n_draws; ++sigma) {
                    const std::uint32_t neg = bounded_draw(draw64(ctx.key, draw_counter(ctx.epoch, q, sigma)), n32);
                    const float* yk = Y + static_cast<std::size_t>(neg) * width;
                    const float sk = squared_distance<D>(yi, yk, d, delta, RelaxedLoad{});
                    if (!(sk > 0.0f)) continue;
                    const float kappa = repulsion_coefficient<M>(sk, k);
                    for (int c = 0; c < row_width<D>(d); ++c) {
                        const float h = clip_component(kappa * delta[c], k.clip);
                        store_relaxed(yi + c, moved(load_relaxed(yi + c), alpha_e, h));
                    }
                }
            }
        }
    });
}

template <UmapMethod M>
void inplace_rows_dims(PreparedEdges& E, float* Y, int d, const EpochContext& ctx, float alpha_e,
                       const ExecutionPolicy& pol) {
    switch (d) {
        case 2: inplace_rows<M, 2>(E, Y, d, ctx, alpha_e, pol); break;
        case 3: inplace_rows<M, 3>(E, Y, d, ctx, alpha_e, pol); break;
        default: inplace_rows<M, 0>(E, Y, d, ctx, alpha_e, pol); break;
    }
}

} // namespace

void counts_to_offsets(std::uint64_t* offsets, std::int64_t n) noexcept {
    offsets[0] = 0;
    for (std::int64_t i = 0; i < n; ++i) offsets[i + 1] += offsets[i];
}

PreparedEdges prepare_edges(const SparseView& G, int n_epochs, double negative_sample_rate,
                            const ExecutionPolicy& pol) {
    PreparedEdges E;
    E.n = G.rows;
    E.offsets.assign(static_cast<std::size_t>(E.n) + 1, 0);
    if (E.n == 0) return E;
    const auto rate = static_cast<float>(negative_sample_rate);

    SparseView rows = G;
    kernels::OwnedSparse converted;  // freed when preparation returns
    if (G.fmt == SparseFormat::CSC) {
        check_csc_entries(G, pol);
        converted = kernels::other_format(G, pol);
        rows = converted.view;
    }
    with_graph_arrays(rows, [&](const auto* indptr, const auto* indices, auto weight) {
        prepare_rows(indptr, indices, weight, n_epochs, rate, E, pol);
    });
    return E;
}

void batch_gradient(PreparedEdges& E, const float* Y, int d, const EpochContext& ctx, float eta, float* grad,
                    const ExecutionPolicy& pol) {
    switch (ctx.terms.method) {
        case UmapMethod::Tumap: batch_rows_dims<UmapMethod::Tumap>(E, Y, d, ctx, eta, grad, pol); break;
        case UmapMethod::LargeVis: batch_rows_dims<UmapMethod::LargeVis>(E, Y, d, ctx, eta, grad, pol); break;
        default: batch_rows_dims<UmapMethod::Umap>(E, Y, d, ctx, eta, grad, pol); break;
    }
}

void sgd_pass(float* Y, const float* grad, std::int64_t count, float alpha_e, const ExecutionPolicy& pol) {
    parallel_for_safe(0, n_tasks(count, kCoordsPerTask), pol, Schedule::Static(), [&](std::ptrdiff_t t) {
        const std::int64_t x1 = std::min(count, (t + 1) * kCoordsPerTask);
        for (std::int64_t x = t * kCoordsPerTask; x < x1; ++x) sgd_step(Y[x], grad[x], alpha_e);
    });
}

void adam_pass(float* Y, const float* grad, float* m1, float* m2, std::int64_t count, float alpha_e,
               const AdamStepConstants& k, const ExecutionPolicy& pol) {
    parallel_for_safe(0, n_tasks(count, kCoordsPerTask), pol, Schedule::Static(), [&](std::ptrdiff_t t) {
        const std::int64_t x1 = std::min(count, (t + 1) * kCoordsPerTask);
        for (std::int64_t x = t * kCoordsPerTask; x < x1; ++x) adam_step(Y[x], grad[x], m1[x], m2[x], alpha_e, k);
    });
}

void inplace_epoch(PreparedEdges& E, float* Y, int d, const EpochContext& ctx, float alpha_e,
                   const ExecutionPolicy& pol) {
    ExecutionPolicy ip = pol;
    if (pol.deterministic) ip.n_threads = 1;
    switch (ctx.terms.method) {
        case UmapMethod::Tumap: inplace_rows_dims<UmapMethod::Tumap>(E, Y, d, ctx, alpha_e, ip); break;
        case UmapMethod::LargeVis: inplace_rows_dims<UmapMethod::LargeVis>(E, Y, d, ctx, alpha_e, ip); break;
        default: inplace_rows_dims<UmapMethod::Umap>(E, Y, d, ctx, alpha_e, ip); break;
    }
}

namespace {

// ---- Validation (§3.4) ------------------------------------------------------------------

const char* method_name(UmapMethod m) {
    switch (m) {
        case UmapMethod::Umap: return "umap";
        case UmapMethod::Tumap: return "tumap";
        case UmapMethod::LargeVis: return "largevis";
    }
    return "?";
}

void check_params(const UmapLayoutParams& p) {
    throw_if(static_cast<unsigned>(p.method) > static_cast<unsigned>(UmapMethod::LargeVis),
             "layoutUmap: method must be Umap, Tumap or LargeVis, got value ", static_cast<unsigned>(p.method));
    throw_if(static_cast<unsigned>(p.optimizer) > static_cast<unsigned>(UmapOptimizer::Sgd),
             "layoutUmap: optimizer must be Adam or Sgd, got value ", static_cast<unsigned>(p.optimizer));
    throw_if(p.n_components < 1, "layoutUmap: n_components must be at least 1, got ", p.n_components);
    throw_if(!(p.spread >= kMinSpread && p.spread <= kMaxSpread), "layoutUmap: spread must lie in [", kMinSpread,
             ", ", kMaxSpread, "], got ", p.spread);
    throw_if(!(std::isfinite(p.min_dist) && p.min_dist >= 0.0),
             "layoutUmap: min_dist must be finite and non-negative, got ", p.min_dist);
    const bool fit = p.a == 0.0 && p.b == 0.0;
    throw_if(!fit && !(p.a >= kMinA && p.a <= kMaxA && p.b >= kMinB && p.b <= kMaxB),
             "layoutUmap: a and b must both be 0 (fitted from spread and min_dist) or both be given, with a in [",
             kMinA, ", ", kMaxA, "] and b in [", kMinB, ", ", kMaxB, "]; got a = ", p.a, ", b = ", p.b);
    throw_if(fit && p.method == UmapMethod::Umap && !(p.min_dist <= kMaxFitRatio * p.spread),
             "layoutUmap: fitting a and b needs min_dist <= 2 * spread, got min_dist = ", p.min_dist,
             " and spread = ", p.spread, "; pass a and b instead");
    throw_if(p.n_epochs < 0 || p.n_epochs > kMaxEpochs, "layoutUmap: n_epochs must be 0 (automatic) or in [1, ",
             kMaxEpochs, "], got ", p.n_epochs);
    throw_if(!(p.learning_rate > 0.0 && p.learning_rate <= kMaxStep), "layoutUmap: learning_rate must lie in (0, ",
             kMaxStep, "], got ", p.learning_rate);
    throw_if(!(p.repulsion_strength == 0.0 || (p.repulsion_strength >= kMinGamma && p.repulsion_strength <= kMaxGamma)),
             "layoutUmap: repulsion_strength must be 0 or lie in [", kMinGamma, ", ", kMaxGamma, "], got ",
             p.repulsion_strength);
    throw_if(!(p.negative_sample_rate >= kMinRate && p.negative_sample_rate <= kMaxRate),
             "layoutUmap: negative_sample_rate must lie in [", kMinRate, ", ", kMaxRate, "], got ",
             p.negative_sample_rate);
    throw_if(!(std::isfinite(p.alpha) && p.alpha != 0.0 && p.alpha <= kMaxStep),
             "layoutUmap: alpha must be negative (use learning_rate) or in (0, ", kMaxStep, "], got ", p.alpha);
    throw_if(!(p.beta1 >= 0.0 && p.beta1 < 1.0), "layoutUmap: beta1 must lie in [0, 1), got ", p.beta1);
    throw_if(!(p.beta2 >= 0.0 && p.beta2 < 1.0), "layoutUmap: beta2 must lie in [0, 1), got ", p.beta2);
    const double flt_min = static_cast<double>(std::numeric_limits<float>::min());
    throw_if(!(p.eps >= flt_min && p.eps <= 1.0), "layoutUmap: eps must lie in [", flt_min, ", 1], got ", p.eps);
    throw_if(!(p.batch_attraction_scale > 0.0 && p.batch_attraction_scale <= kMaxStep),
             "layoutUmap: batch_attraction_scale must lie in (0, ", kMaxStep, "], got ", p.batch_attraction_scale);
}

std::uint64_t magnitude(std::int64_t v) {
    return v < 0 ? std::uint64_t(0) - static_cast<std::uint64_t>(v) : static_cast<std::uint64_t>(v);
}

// a * b and a + b in uint64, false if they overflow.
bool mul_fits(std::uint64_t a, std::uint64_t b, std::uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool add_fits(std::uint64_t a, std::uint64_t b, std::uint64_t& out) {
    out = a + b;
    return out >= a;
}

// Address range [lo, hi) of the elements of a view or array. ok is false when the range does not fit
// in the address space, which no view of real memory does.
struct ByteRange {
    std::uint64_t lo = 0;
    std::uint64_t hi = 0;
    bool ok = true;
    bool empty() const { return hi <= lo; }
};

ByteRange dense_range(const DenseView& v) {
    ByteRange r;
    if (v.size() == 0 || v.data == nullptr) return r;
    // Element offsets of the last row and column, as magnitudes, split by the sign of the stride.
    std::uint64_t row_span = 0, col_span = 0, below = 0, above = 0;
    const std::uint64_t size = dtype_size(v.dtype);
    const auto base = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(v.data));
    r.ok = mul_fits(static_cast<std::uint64_t>(v.rows - 1), magnitude(v.rs), row_span) &&
           mul_fits(static_cast<std::uint64_t>(v.cols - 1), magnitude(v.cs), col_span) &&
           add_fits(v.rs < 0 ? row_span : 0, v.cs < 0 ? col_span : 0, below) &&
           add_fits(v.rs < 0 ? 0 : row_span, v.cs < 0 ? 0 : col_span, above) && add_fits(above, 1, above) &&
           mul_fits(below, size, below) && mul_fits(above, size, above) && below <= base &&
           add_fits(base, above, r.hi);
    r.lo = r.ok ? base - below : 0;
    return r;
}

ByteRange array_range(const void* data, std::int64_t count, DType dtype) {
    ByteRange r;
    if (data == nullptr || count <= 0) return r;
    std::uint64_t bytes = 0;
    r.lo = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(data));
    r.ok = mul_fits(static_cast<std::uint64_t>(count), dtype_size(dtype), bytes) && add_fits(r.lo, bytes, r.hi);
    return r;
}

bool intersect(const ByteRange& x, const ByteRange& y) {
    return !x.empty() && !y.empty() && x.lo < y.hi && y.lo < x.hi;
}

void check_graph(const SparseView& G) {
    kernels::check_sparse_input(G, "layoutUmap");
    throw_if(G.rows != G.cols, "layoutUmap: the graph must be square, got ", G.rows, " x ", G.cols);
    throw_if(G.rows >= kMaxVertices, "layoutUmap: the graph has ", G.rows, " vertices; at most 2^32 - 1 are supported");
    throw_if(G.nnz >= kMaxStored, "layoutUmap: the graph stores ", G.nnz, " entries; fewer than 2^36 are supported");
}

void check_init(const DenseView& init, std::int64_t n, int d) {
    validate(init, "layoutUmap: init");
    throw_if(!is_floating(init.dtype), "layoutUmap: init must be float32 or float64, got ", dtype_name(init.dtype));
    throw_if(init.rows != n, "layoutUmap: init has ", init.rows, " rows, expected ", n, " (the graph's vertices)");
    throw_if(init.cols < d, "layoutUmap: init has ", init.cols, " columns, expected at least n_components = ", d);
}

void check_out(const DenseView& out, const SparseView& G, const DenseView& init, std::int64_t n, int d) {
    validate(out, "layoutUmap: out");
    throw_if(out.dtype != DType::F64, "layoutUmap: out must be float64, got ", dtype_name(out.dtype));
    throw_if(!out.writable, "layoutUmap: out must be writable");
    throw_if(out.rows != n || out.cols != d, "layoutUmap: out must be ", n, " x ", d, ", got ", out.rows, " x ",
             out.cols);
    // Distinct elements. The stride of an axis of length 1 is ignored, and an empty view has none.
    // |rs| >= d |cs| and |cs| >= n |rs| are tested as |cs| <= |rs| / d and |rs| <= |cs| / n, exactly.
    const std::uint64_t rs = magnitude(out.rs);
    const std::uint64_t cs = magnitude(out.cs);
    const bool distinct = out.size() == 0 ||
                          ((n <= 1 || rs != 0) && (d <= 1 || cs != 0) &&
                           (n <= 1 || d <= 1 || cs <= rs / static_cast<std::uint64_t>(d) ||
                            rs <= cs / static_cast<std::uint64_t>(n)));
    throw_if(!distinct, "layoutUmap: the strides (", out.rs, ", ", out.cs, ") of out give elements that overlap");
    const ByteRange written = dense_range(out);
    throw_if(!written.ok, "layoutUmap: the strides (", out.rs, ", ", out.cs, ") of out reach beyond the address space");
    const ByteRange read = dense_range(init);
    throw_if(!read.ok, "layoutUmap: the strides (", init.rs, ", ", init.cs, ") of init reach beyond the address space");
    throw_if(intersect(written, read), "layoutUmap: out overlaps init");
    const ByteRange indptr = array_range(G.indptr, G.outer() + 1, G.indptr_t);
    const ByteRange indices = array_range(G.indices, G.nnz, G.index_t);
    const ByteRange values = array_range(G.values, G.nnz, G.value_t);
    throw_if(!indptr.ok || !indices.ok || !values.ok, "layoutUmap: the graph's arrays reach beyond the address space");
    throw_if(intersect(written, indptr) || intersect(written, indices) || intersect(written, values),
             "layoutUmap: out overlaps the graph's arrays");
}

// ---- Coordinates (§12.1, §3.5) ----------------------------------------------------------

template <class T>
void copy_init(const DenseView& init, int d, float* Y, const ExecutionPolicy& pol) {
    const T* src = static_cast<const T*>(init.data);
    const std::int64_t n = init.rows;
    const auto width = static_cast<std::size_t>(d);
    constexpr double kFloatMax = static_cast<double>(std::numeric_limits<float>::max());
    parallel_for_safe(0, n_tasks(n, kRowsPerTask), pol, Schedule::Static(), [&](std::ptrdiff_t t) {
        const std::int64_t i1 = std::min(n, (t + 1) * kRowsPerTask);
        for (std::int64_t i = t * kRowsPerTask; i < i1; ++i) {
            for (int c = 0; c < d; ++c) {
                const T x = src[i * init.rs + static_cast<std::int64_t>(c) * init.cs];
                const auto wide = static_cast<double>(x);
                throw_if(!(std::fabs(wide) <= kFloatMax), "layoutUmap: init(", i, ", ", c,
                         ") must be finite and within float range, got ", wide);
                Y[static_cast<std::size_t>(i) * width + static_cast<std::size_t>(c)] = static_cast<float>(x);
            }
        }
    });
}

void check_finite(const float* Y, std::int64_t count, const ExecutionPolicy& pol) {
    parallel_for_safe(0, n_tasks(count, kCoordsPerTask), pol, Schedule::Static(), [&](std::ptrdiff_t t) {
        const std::int64_t x1 = std::min(count, (t + 1) * kCoordsPerTask);
        bool finite = true;
        for (std::int64_t x = t * kCoordsPerTask; x < x1; ++x) finite &= std::isfinite(Y[x]);
        if (!finite) {
            throw std::runtime_error(
                "layoutUmap: the layout diverged (non-finite coordinates); lower alpha or learning_rate");
        }
    });
}

// The final write: no cancellation check and nothing that throws, so out is never left partial.
void write_out(const float* Y, std::int64_t n, int d, DenseView out, const ExecutionPolicy& pol) {
    double* dst = static_cast<double*>(out.data);
    const std::int64_t rs = out.rs;
    const std::int64_t cs = out.cs;
    const auto width = static_cast<std::size_t>(d);
    const std::int64_t tasks = n_tasks(n, kRowsPerTask);
    const int threads = tasks > 1 ? pol.resolved_threads() : 1;
    (void)threads;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (std::int64_t t = 0; t < tasks; ++t) {
        const std::int64_t i1 = std::min(n, (t + 1) * kRowsPerTask);
        for (std::int64_t i = t * kRowsPerTask; i < i1; ++i) {
            const float* y = Y + static_cast<std::size_t>(i) * width;
            for (int c = 0; c < d; ++c) dst[i * rs + static_cast<std::int64_t>(c) * cs] = static_cast<double>(y[c]);
        }
    }
}

// ---- Progress (§3.7) --------------------------------------------------------------------

void print_header(const UmapLayoutParams& p, const UmapLayoutResolved& R, std::int64_t n, std::uint64_t m,
                  std::int64_t nnz) {
    const char* opt = !p.batch ? "sgd" : p.optimizer == UmapOptimizer::Adam ? "adam" : "sgd";
    if (p.batch) {
        stderr_printf("layoutUmap: %s, %lld vertices, %llu of %lld stored edges kept, %d dimensions, a = %.6g, "
                      "b = %.6g, %d epochs, %s in batch mode (attraction scale %g)\n",
                      method_name(p.method), static_cast<long long>(n), static_cast<unsigned long long>(m),
                      static_cast<long long>(nnz), p.n_components, R.a, R.b, R.n_epochs, opt,
                      p.batch_attraction_scale);
    } else {
        stderr_printf("layoutUmap: %s, %lld vertices, %llu of %lld stored edges kept, %d dimensions, a = %.6g, "
                      "b = %.6g, %d epochs, %s in place\n",
                      method_name(p.method), static_cast<long long>(n), static_cast<unsigned long long>(m),
                      static_cast<long long>(nnz), p.n_components, R.a, R.b, R.n_epochs, opt);
    }
    FLUSH;
}

} // namespace

} // namespace umap_internal

UmapLayoutResolved resolveUmapLayout(const UmapLayoutParams& params, std::int64_t n_vertices) {
    umap_internal::check_params(params);
    UmapLayoutResolved R{};
    R.n_epochs = params.n_epochs > 0 ? params.n_epochs : (n_vertices <= 10000 ? 500 : 200);
    switch (params.method) {
        case UmapMethod::Umap:
            if (params.a == 0.0 && params.b == 0.0) {
                const umap_internal::CurveFit fit = umap_internal::fit_curve(params.spread, params.min_dist);
                if (!(fit.a >= 1e-30 && fit.a <= 1e30) || !(fit.b > 0.0 && std::isfinite(fit.b))) {
                    throw std::logic_error("layoutUmap: the fitted curve parameters are out of range (a = " +
                                           std::to_string(fit.a) + ", b = " + std::to_string(fit.b) + ")");
                }
                R.a = fit.a;
                R.b = fit.b;
            } else {
                R.a = params.a;
                R.b = params.b;
            }
            break;
        case UmapMethod::Tumap:
            R.a = 1.0;
            R.b = 1.0;
            break;
        case UmapMethod::LargeVis:
            R.a = 0.0;
            R.b = 0.0;
            break;
    }
    R.alpha = params.alpha > 0.0 ? params.alpha : params.learning_rate;
    return R;
}

void layoutUmap(const SparseView& G, const DenseView& init, DenseView out, const UmapLayoutParams& params,
                const ExecutionPolicy& pol) {
    using namespace umap_internal;
    throw_if(pol.backend != Backend::Cpu, "layoutUmap: only the CPU backend is supported, got backend value ",
             static_cast<unsigned>(pol.backend));                                        // V0
    const UmapLayoutResolved R = resolveUmapLayout(params, G.rows);                      // V1
    check_graph(G);                                                                      // V2
    const std::int64_t n = G.rows;
    const int d = params.n_components;
    check_init(init, n, d);                                                              // V3
    check_out(out, G, init, n, d);                                                       // V4

    const CancellationScope scope(effective_token(pol));
    if (n == 0) return;
    const bool verbose = params.verbose && pol.verbose;

    PreparedEdges E = prepare_edges(G, R.n_epochs, params.negative_sample_rate, pol);  // §4, V5
    const auto count = static_cast<std::int64_t>(static_cast<std::size_t>(n) * static_cast<std::size_t>(d));
    std::vector<float> Y(static_cast<std::size_t>(count));
    if (init.dtype == DType::F32) {
        copy_init<float>(init, d, Y.data(), pol);
    } else {
        copy_init<double>(init, d, Y.data(), pol);
    }
    if (verbose) print_header(params, R, n, E.m, G.nnz);

    if (E.m > 0) {
        EpochContext ctx;
        ctx.rate = static_cast<float>(params.negative_sample_rate);
        ctx.key = stream_key(params.seed);
        ctx.terms = make_term_constants(params.method, R.a, R.b, params.repulsion_strength, params.approx_pow);
        const bool adam = params.batch && params.optimizer == UmapOptimizer::Adam;
        const auto eta = static_cast<float>(params.batch_attraction_scale);
        std::vector<float> grad, m1, m2;
        if (params.batch) grad.assign(static_cast<std::size_t>(count), 0.0f);
        if (adam) {
            m1.assign(static_cast<std::size_t>(count), 0.0f);
            m2.assign(static_cast<std::size_t>(count), 0.0f);
        }
        AdamSchedule moments(params.beta1, params.beta2, params.eps);

        const int N = R.n_epochs;
        int next_report = 1;  // progress after the epochs e with e + 1 = ceil(k N / 10), k = 1 .. 10
        for (int e = 0; e < N; ++e) {
            cancellation_point();
            ctx.epoch = static_cast<std::uint64_t>(e);
            ctx.time = static_cast<float>(e + 1);
            const auto alpha_e = static_cast<float>(R.alpha * (1.0 - static_cast<double>(e) / N));
            if (params.batch) {
                batch_gradient(E, Y.data(), d, ctx, eta, grad.data(), pol);
                if (adam) {
                    adam_pass(Y.data(), grad.data(), m1.data(), m2.data(), count, alpha_e, moments.next(), pol);
                } else {
                    sgd_pass(Y.data(), grad.data(), count, alpha_e, pol);
                }
            } else {
                inplace_epoch(E, Y.data(), d, ctx, alpha_e, pol);
            }
            if (verbose) {
                bool report = false;
                while (next_report <= 10 &&
                       (static_cast<std::int64_t>(next_report) * N + 9) / 10 <= static_cast<std::int64_t>(e) + 1) {
                    report = true;
                    ++next_report;
                }
                if (report) {
                    stderr_printf("layoutUmap: epoch %d of %d\n", e + 1, N);
                    FLUSH;
                }
            }
        }
    }

    check_finite(Y.data(), count, pol);  // divergence guard: the last point where anything is thrown
    write_out(Y.data(), n, d, out, pol);
}

arma::mat layoutUmap(const arma::sp_mat& G, const arma::mat& init, const UmapLayoutParams& params,
                     const ExecutionPolicy& pol) {
    const auto d = static_cast<arma::uword>(std::max(params.n_components, 0));
    arma::mat out(G.n_rows, d, arma::fill::zeros);
    layoutUmap(view_of(G), view_of(init), dense_view_f(out.memptr(), static_cast<std::int64_t>(out.n_rows),
                                                       static_cast<std::int64_t>(out.n_cols)),
               params, pol);
    return out;
}

} // namespace actionet
