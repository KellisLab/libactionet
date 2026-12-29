#include "kernels/sparse_kernels.hpp"

#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "core/views_arma.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace actionet::kernels {

namespace {

// Tile accumulator bytes per thread in the cross-format gathers: each tile
// rescans every outer slice and the rows of X they select, so tiles should be
// as large as a core's share of L2 allows.
constexpr int64_t kTileBytes = int64_t(1) << 20;

// The cross-format scan reads a short run of every slice, which the hardware
// prefetchers do not follow; it prefetches the expected run, up to
// kRunPrefetch entries, this many slices ahead.
constexpr int64_t kSlicesAhead = 16;
constexpr int64_t kRunPrefetch = 64;
constexpr int64_t kLineBytes = 64;

// The same-format gather reads rows of X in random order; it prefetches the
// row of the entry this many positions ahead.
constexpr int64_t kEntriesAhead = 24;

// The cross-format gather counts a sample of fewer entries on the calling
// thread, and a larger one on as many threads as have this many entries each.
constexpr int64_t kMinParallelSample = 16384;
constexpr int64_t kMinSamplePerThread = 2048;

// Where element c of output row o goes: y[o * rs + c * cs].
using Output = BlockOutput;

// The first double at or after p that starts a cache line (p is a multiple of 8 bytes).
inline double* line_aligned(double* p) {
    const auto line = static_cast<std::uintptr_t>(kLineBytes);
    const std::uintptr_t past = reinterpret_cast<std::uintptr_t>(p) % line;
    return past == 0 ? p : p + (line - past) / sizeof(double);
}

inline void prefetch(const void* p) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p);
#else
    (void)p;
#endif
}

// Multiply-adds (or additions) below which waking the team costs more than it saves.
constexpr int64_t kMinParallelWork = 32768;

// Outputs between cancellation points in the same-format gather.
constexpr int64_t kCancelEvery = 1024;

template <class T> struct Tag { using type = T; };

template <class T>
struct StoredValues {
    using type = T;
    const T* v;
    double operator()(int64_t p) const { return static_cast<double>(v[p]); }
    void prefetch_entries(int64_t p0, int64_t p1) const {
        for (int64_t p = p0; p < p1; p += kLineBytes / int64_t{sizeof(T)}) prefetch(v + p);
    }
};

struct ImplicitOnes {
    double operator()(int64_t) const { return 1.0; }
    void prefetch_entries(int64_t, int64_t) const {}
};

template <class I, class Val>
struct Compressed {
    const I* indptr;
    const I* indices;
    Val val;
    int64_t n_outer;
    int64_t n_inner;

    int64_t begin(int64_t q) const { return static_cast<int64_t>(indptr[q]); }
    int64_t end(int64_t q) const { return static_cast<int64_t>(indptr[q + 1]); }
    int64_t index(int64_t p) const { return static_cast<int64_t>(indices[p]); }
    void prefetch_entries(int64_t p0, int64_t p1) const {
        for (int64_t p = p0; p < p1; p += kLineBytes / int64_t{sizeof(I)}) prefetch(indices + p);
        val.prefetch_entries(p0, p1);
    }
};

template <class I, class Val>
Compressed<I, Val> compressed(const SparseView& A) {
    Compressed<I, Val> a{static_cast<const I*>(A.indptr), static_cast<const I*>(A.indices), Val{}, A.outer(),
                         A.inner()};
    if constexpr (!std::is_same_v<Val, ImplicitOnes>) {
        a.val.v = static_cast<const typename Val::type*>(A.values);
    }
    return a;
}

// Accumulators.  outer() computes output row o of a same-format gather and
// stores element c at y[c * ldy].  slice() adds the entries of outer slice q
// from cursor p while their index is below o1 into a row-major tile holding
// output rows [o0, o1), and leaves p at the first entry it did not consume.
// Both accumulate each output element in increasing inner index.
//
// For a block of a larger matrix (sparse_kernels.hpp, "Blocks"), o and q count
// from the block's first slice: outer() reads X or the labels at the block's
// indices, slice() at q.

// Y(o, :) = sum over entries of A(o, j) X(j, :), with X packed as rows of k.
struct DenseRhs {
    const double* xt;
    int64_t k;

    int64_t width() const { return k; }
    int64_t work_per_entry() const { return k; }
    int64_t scratch() const { return 0; }

    template <int B, class A_t>
    void outer_block(const A_t& A, int64_t p0, int64_t p1, int64_t c, double* y, int64_t ldy) const {
        double acc[B] = {};
        const auto inner = static_cast<uint64_t>(A.n_inner);
        for (int64_t p = p0; p < p1; ++p) {
            const int64_t idx = A.index(p);
            throw_if(static_cast<uint64_t>(idx) >= inner,
                     "sparse kernel: index ", idx, " out of range [0, ", A.n_inner, ")");
            if (p + kEntriesAhead < p1) {
                const int64_t ahead_idx = A.index(p + kEntriesAhead);
                if (static_cast<uint64_t>(ahead_idx) < inner) {
                    const double* ahead = xt + ahead_idx * k + c;
                    prefetch(ahead);
                    if (B > 8) prefetch(ahead + 8);
                }
            }
            const double a = A.val(p);
            const double* xr = xt + idx * k + c;
            for (int t = 0; t < B; ++t) acc[t] += a * xr[t];
        }
        for (int t = 0; t < B; ++t) y[(c + t) * ldy] = acc[t];
    }

    // Column blocks keep the accumulators in registers.
    template <class A_t>
    void outer(const A_t& A, int64_t o, double* y, int64_t ldy, double*) const {
        const int64_t p0 = A.begin(o);
        const int64_t p1 = A.end(o);
        int64_t c = 0;
        for (; c + 16 <= k; c += 16) outer_block<16>(A, p0, p1, c, y, ldy);
        if (c + 8 <= k) { outer_block<8>(A, p0, p1, c, y, ldy); c += 8; }
        if (c + 4 <= k) { outer_block<4>(A, p0, p1, c, y, ldy); c += 4; }
        if (c + 2 <= k) { outer_block<2>(A, p0, p1, c, y, ldy); c += 2; }
        if (c < k) outer_block<1>(A, p0, p1, c, y, ldy);
    }

    template <class A_t>
    void slice(const A_t& A, int64_t q, int64_t& p, int64_t end, int64_t o0, int64_t o1, double* tile) const {
        const double* xr = xt + q * k;
        int64_t prev = o0;
        if (k == 1) {
            const double x = xr[0];
            for (; p < end; ++p) {
                const int64_t o = A.index(p);
                if (o >= o1) break;
                throw_if(o < prev, "sparse kernel: negative or unsorted index ", o, " in slice ", q);
                prev = o;
                tile[o - o0] += A.val(p) * x;
            }
            return;
        }
        for (; p < end; ++p) {
            const int64_t o = A.index(p);
            if (o >= o1) break;
            throw_if(o < prev, "sparse kernel: negative or unsorted index ", o, " in slice ", q);
            prev = o;
            const double a = A.val(p);
            double* acc = tile + (o - o0) * k;
            for (int64_t c = 0; c < k; ++c) acc[c] += a * xr[c];
        }
    }
};

// G(o, g) = sum of the entries of output row o whose source index has label g.
struct GroupRhs {
    const arma::sword* labels;
    int64_t n_levels;

    int64_t width() const { return n_levels; }
    int64_t work_per_entry() const { return 1; }
    int64_t scratch() const { return n_levels; }

    template <class A_t>
    void outer(const A_t& A, int64_t o, double* y, int64_t ldy, double* acc) const {
        std::fill(acc, acc + n_levels, 0.0);
        const auto inner = static_cast<uint64_t>(A.n_inner);
        for (int64_t p = A.begin(o); p < A.end(o); ++p) {
            const int64_t idx = A.index(p);
            throw_if(static_cast<uint64_t>(idx) >= inner,
                     "sparse kernel: index ", idx, " out of range [0, ", A.n_inner, ")");
            const arma::sword g = labels[idx];
            if (g >= 0) acc[g] += A.val(p);
        }
        for (int64_t g = 0; g < n_levels; ++g) y[g * ldy] = acc[g];
    }

    template <class A_t>
    void slice(const A_t& A, int64_t q, int64_t& p, int64_t end, int64_t o0, int64_t o1, double* tile) const {
        const arma::sword g = labels[q];
        int64_t prev = o0;
        for (; p < end; ++p) {
            const int64_t o = A.index(p);
            if (o >= o1) break;
            throw_if(o < prev, "sparse kernel: negative or unsorted index ", o, " in slice ", q);
            prev = o;
            if (g >= 0) tile[(o - o0) * n_levels + g] += A.val(p);
        }
    }
};

// Sums of the values or, with Square, of their squares (as a + a * a, the
// expression Armadillo's sum(square(S), 1) uses).
template <bool Square>
struct SumRhs {
    int64_t width() const { return 1; }
    int64_t work_per_entry() const { return 1; }
    int64_t scratch() const { return 0; }

    template <class A_t>
    void outer(const A_t& A, int64_t o, double* y, int64_t, double*) const {
        double acc = 0.0;
        const auto inner = static_cast<uint64_t>(A.n_inner);
        for (int64_t p = A.begin(o); p < A.end(o); ++p) {
            const int64_t idx = A.index(p);
            throw_if(static_cast<uint64_t>(idx) >= inner,
                     "sparse kernel: index ", idx, " out of range [0, ", A.n_inner, ")");
            const double a = A.val(p);
            if constexpr (Square) {
                acc += a * a;
            } else {
                acc += a;
            }
        }
        y[0] = acc;
    }

    template <class A_t>
    void slice(const A_t& A, int64_t q, int64_t& p, int64_t end, int64_t o0, int64_t o1, double* tile) const {
        int64_t prev = o0;
        for (; p < end; ++p) {
            const int64_t o = A.index(p);
            if (o >= o1) break;
            throw_if(o < prev, "sparse kernel: negative or unsorted index ", o, " in slice ", q);
            prev = o;
            const double a = A.val(p);
            if constexpr (Square) {
                tile[o - o0] += a * a;
            } else {
                tile[o - o0] += a;
            }
        }
    }
};

// ---- Same format: gather over the outer slices -----------------------------

// Chunk bounds over the outer slices, balanced on (nnz + 1) per slice.
template <class A_t>
std::vector<int64_t> outer_bounds(const A_t& A, int64_t n_chunks) {
    const int64_t n = A.n_outer;
    const int64_t base = A.begin(0);
    const int64_t total = A.begin(n) - base + n;
    std::vector<int64_t> bounds(static_cast<size_t>(n_chunks) + 1, n);
    bounds[0] = 0;
    int64_t lo = 0;
    for (int64_t c = 1; c < n_chunks; ++c) {
        const int64_t target = total / n_chunks * c + total % n_chunks * c / n_chunks;
        int64_t hi = n;
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (A.begin(mid) - base + mid < target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        bounds[c] = lo;
    }
    return bounds;
}

template <class A_t, class Rhs>
void outer_gather(const A_t& A, const Rhs& rhs, const Output& out, const ExecutionPolicy& pol) {
    const int64_t n = A.n_outer;
    if (n == 0) return;
    const int n_threads = pol.resolved_threads();
    const int64_t n_chunks = std::min<int64_t>(n, n_threads == 1 ? 1 : 8 * int64_t{n_threads});
    const std::vector<int64_t> bounds = outer_bounds(A, n_chunks);

    parallel_for_safe(0, n_chunks, pol, Schedule::Dynamic(1), [&](std::ptrdiff_t chunk) {
        std::vector<double> scratch(static_cast<size_t>(rhs.scratch()));
        const int64_t o_begin = bounds[chunk];
        const int64_t o_end = bounds[chunk + 1];
        for (int64_t o = o_begin; o < o_end; ++o) {
            if ((o - o_begin) % kCancelEvery == kCancelEvery - 1) cancellation_point();
            rhs.outer(A, o, out.y + o * out.rs, out.cs, scratch.data());
        }
    });
}

// ---- Cross format: output tiles with per-slice cursors ---------------------

// Chunk bounds over the inner (output) dimension, balanced on (nnz + 1) per
// output, with nnz estimated from a deterministic sample of the outer slices.
// A large sample is counted by the team, each thread in its own bins: the
// counts are whole numbers, so the bounds do not depend on the thread count.
template <class A_t>
std::vector<int64_t> inner_bounds(const A_t& A, int64_t n_chunks, const ExecutionPolicy& pol) {
    const int64_t n_out = A.n_inner;
    const int64_t n_q = A.n_outer;
    std::vector<int64_t> bounds(static_cast<size_t>(n_chunks) + 1, n_out);
    bounds[0] = 0;
    if (n_chunks == 1) return bounds;

    const int64_t bin_len = std::max<int64_t>(1, (n_out + 64 * n_chunks - 1) / (64 * n_chunks));
    const int64_t n_bins = (n_out + bin_len - 1) / bin_len;
    const int64_t nnz = A.begin(n_q) - A.begin(0);
    const int64_t stride = std::max<int64_t>(1, nnz / (int64_t(1) << 18));
    const int64_t n_sampled = (n_q + stride - 1) / stride;

    // Adds the entries per bin of the sampled slices [s0, s1) to w.
    const auto count = [&](int64_t s0, int64_t s1, double* w) {
        for (int64_t q = s0 * stride; q < std::min(n_q, s1 * stride); q += stride) {
            for (int64_t p = A.begin(q); p < A.end(q); ++p) {
                const int64_t idx = A.index(p);
                throw_if(static_cast<uint64_t>(idx) >= static_cast<uint64_t>(n_out),
                         "sparse kernel: index ", idx, " out of range [0, ", n_out, ")");
                w[idx / bin_len] += static_cast<double>(stride);
            }
        }
    };

    // Bounds from the sampled entries per bin; every output also weighs one.
    const auto bounds_of = [&](std::vector<double>& weight) {
        double total = 0.0;
        for (int64_t b = 0; b < n_bins; ++b) {
            weight[b] += static_cast<double>(std::min(bin_len, n_out - b * bin_len));
            total += weight[b];
        }
        double cum = 0.0;
        int64_t c = 1;
        for (int64_t b = 0; b < n_bins && c < n_chunks; ++b) {
            cum += weight[b];
            while (c < n_chunks && cum >= total * static_cast<double>(c) / static_cast<double>(n_chunks)) {
                bounds[c++] = std::min(n_out, (b + 1) * bin_len);
            }
        }
        return bounds;
    };

    std::vector<double> weight(static_cast<size_t>(n_bins), 0.0);
    const int64_t n_entries = nnz / stride;
    const int n_threads = pol.resolved_threads();
    const int64_t n_parts = n_entries < kMinParallelSample
                                ? 1
                                : std::min({n_sampled, int64_t{n_threads}, n_entries / kMinSamplePerThread});
    if (n_parts <= 1) {
        count(0, n_sampled, weight.data());
        return bounds_of(weight);
    }
    std::unique_ptr<double[]> part(new double[static_cast<size_t>(n_parts * n_bins)]);
    ParallelGuard guard(pol);
    #pragma omp parallel num_threads(n_threads)
    {
        ParallelGuard::Worker w(guard);
        #pragma omp for schedule(static)
        for (int64_t t = 0; t < n_parts; ++t) {
            w.run([&] {
                double* mine = part.get() + t * n_bins;
                std::fill(mine, mine + n_bins, 0.0);
                count(n_sampled * t / n_parts, n_sampled * (t + 1) / n_parts, mine);
            });
        }
        #pragma omp for nowait schedule(static)
        for (int64_t t = 0; t < n_parts; ++t) {
            w.run([&] {
                const int64_t b_end = n_bins * (t + 1) / n_parts;
                for (int64_t b = n_bins * t / n_parts; b < b_end; ++b) {
                    double sum = 0.0;
                    for (int64_t u = 0; u < n_parts; ++u) sum += part[static_cast<size_t>(u * n_bins + b)];
                    weight[static_cast<size_t>(b)] = sum;
                }
            });
        }
        w.finish();
    }
    guard.rethrow();
    return bounds_of(weight);
}

// First position in [p, end) of a sorted slice whose index is >= key, given
// that every position before p holds a smaller index.  Gallops forward, then
// bisects.
template <class A_t>
int64_t seek(const A_t& A, int64_t p, int64_t end, int64_t key) {
    int64_t probe = p;
    int64_t step = 1;
    while (probe < end && A.index(probe) < key) {
        p = probe + 1;
        probe = p + step;
        step *= 2;
    }
    int64_t hi = std::min(probe, end);
    while (p < hi) {
        const int64_t mid = p + (hi - p) / 2;
        if (A.index(mid) < key) {
            p = mid + 1;
        } else {
            hi = mid;
        }
    }
    return p;
}

// cursors[c * n_outer + q]: first position of slice q with index >= bounds[c].
template <class A_t>
void chunk_cursors(const A_t& A, const std::vector<int64_t>& bounds, int64_t* cursors, const ExecutionPolicy& pol) {
    const int64_t n_q = A.n_outer;
    const int64_t n_chunks = static_cast<int64_t>(bounds.size()) - 1;
    const int64_t n_blocks = std::min<int64_t>(n_q, 8 * int64_t{pol.resolved_threads()});
    if (n_blocks == 0) return;
    const int64_t block_len = (n_q + n_blocks - 1) / n_blocks;
    parallel_for_safe(0, n_blocks, pol, Schedule::Dynamic(1), [&](std::ptrdiff_t block) {
        const int64_t q_end = std::min(n_q, (block + 1) * block_len);
        for (int64_t q = block * block_len; q < q_end; ++q) {
            const int64_t end = A.end(q);
            int64_t p = A.begin(q);
            cursors[q] = p;
            for (int64_t c = 1; c < n_chunks; ++c) {
                p = seek(A, p, end, bounds[c]);
                cursors[c * n_q + q] = p;
            }
        }
    });
}

// Writes a row-major tile to output rows [o0, o0 + len).
inline void store_tile(const double* tile, int64_t len, int64_t w, const Output& out, int64_t o0) {
    for (int64_t c = 0; c < w; ++c) {
        double* yc = out.y + o0 * out.rs + c * out.cs;
        for (int64_t r = 0; r < len; ++r) yc[r * out.rs] = tile[r * w + c];
    }
}

// Reads output rows [o0, o0 + len) into a row-major tile.
inline void load_tile(double* tile, int64_t len, int64_t w, const Output& out, int64_t o0) {
    for (int64_t c = 0; c < w; ++c) {
        const double* yc = out.y + o0 * out.rs + c * out.cs;
        for (int64_t r = 0; r < len; ++r) tile[r * w + c] = yc[r * out.rs];
    }
}

// accumulate: the tiles start from the values in the output instead of zero, so the terms of A
// follow those of the blocks added before (sparse_kernels.hpp, "Blocks").
template <class A_t, class Rhs>
void inner_gather(const A_t& A, const Rhs& rhs, const Output& out, bool accumulate, const ExecutionPolicy& pol) {
    const int64_t n_out = A.n_inner;
    const int64_t n_q = A.n_outer;
    const int64_t w = rhs.width();
    if (n_out == 0 || w == 0) return;
    const int64_t nnz = A.begin(n_q) - A.begin(0);
    if (accumulate && nnz == 0) return;
    const int64_t n_threads = pol.resolved_threads();

    // Width 1 uses one tile per chunk, and every chunk rescans all slices, so
    // it uses one chunk per thread.  Wider outputs rescan the slices once per
    // tile anyway, so they use about one chunk per tile, which lets the dynamic
    // schedule balance unequal cores.  Outputs stored by row are accumulated in
    // place, others in a buffer.
    const bool one_tile = (w == 1);
    const bool in_place = out.rs == w && (w == 1 || out.cs == 1);
    int64_t tile_len = one_tile ? n_out : std::max<int64_t>(16, kTileBytes / (8 * w));
    int64_t n_tiles = (n_out + tile_len - 1) / tile_len;
    if (accumulate && in_place && !one_tile) {
        // Nothing is filled or copied, so a tile costs its entries and one pass over the
        // cursors.  A block with few entries touches few output rows, and needs only the
        // tiles those rows fill.
        const int64_t n_touched = (nnz + tile_len - 1) / tile_len;
        if (n_touched < n_tiles) {
            n_tiles = n_touched;
            tile_len = (n_out + n_tiles - 1) / n_tiles;
        }
    }
    const int64_t n_chunks =
        std::min(n_out, n_threads == 1 ? 1 : one_tile ? n_threads : std::clamp(n_tiles, n_threads, 4 * n_threads));
    const std::vector<int64_t> bounds = inner_bounds(A, n_chunks, pol);
    std::unique_ptr<int64_t[]> cursors(new int64_t[static_cast<size_t>(std::max<int64_t>(1, n_chunks * n_q))]);
    chunk_cursors(A, bounds, cursors.get(), pol);

    parallel_for_safe(0, n_chunks, pol, Schedule::Dynamic(1), [&](std::ptrdiff_t chunk) {
        int64_t* cur = cursors.get() + chunk * n_q;
        const int64_t o_begin = bounds[chunk];
        const int64_t o_end = bounds[chunk + 1];
        // The buffer starts on a cache line boundary: a row of 8 columns is then one line, not two.
        std::vector<double> storage(in_place ? 0 : static_cast<size_t>(std::min(tile_len, o_end - o_begin) * w) +
                                                       kLineBytes / sizeof(double) - 1);
        double* const tile = line_aligned(storage.data());
        for (int64_t o0 = o_begin; o0 < o_end; o0 += tile_len) {
            if (o0 != o_begin) cancellation_point();
            const int64_t o1 = std::min(o0 + tile_len, o_end);
            double* buf = in_place ? out.y + o0 * w : tile;
            if (!accumulate) {
                std::fill(buf, buf + (o1 - o0) * w, 0.0);
            } else if (!in_place) {
                load_tile(buf, o1 - o0, w, out, o0);
            }
            const double run = static_cast<double>(nnz) * static_cast<double>(o1 - o0) /
                               (static_cast<double>(n_out) * static_cast<double>(std::max<int64_t>(n_q, 1)));
            const int64_t run_ahead = static_cast<int64_t>(std::min(static_cast<double>(kRunPrefetch), run)) + 1;
            for (int64_t q = 0; q < n_q; ++q) {
                if (q + kSlicesAhead < n_q) {
                    const int64_t pa = cur[q + kSlicesAhead];
                    A.prefetch_entries(pa, std::min(pa + run_ahead, A.end(q + kSlicesAhead)));
                }
                int64_t p = cur[q];
                const int64_t end = A.end(q);
                if (p == end) continue;
                rhs.slice(A, q, p, end, o0, o1, buf);
                if (o1 == n_out && p != end) {
                    throw_if(true, "sparse kernel: index ", A.index(p), " out of range [0, ", n_out, ")");
                }
                if (!one_tile) cur[q] = p;
            }
            if (!in_place) store_tile(buf, o1 - o0, w, out, o0);
        }
    });
}

// ---- Typed kernels -----------------------------------------------------------

// same_format: the output rows are A's outer slices (CSR A X, CSC A^T X).
// accumulate: A is a block whose cross-format terms are added to the output.
template <class I, class Val>
struct Typed {
    template <class Rhs>
    static void run(const SparseView& A, bool same_format, bool accumulate, const Rhs& rhs, const Output& out,
                    const ExecutionPolicy& pol) {
        const Compressed<I, Val> a = compressed<I, Val>(A);
        const int64_t work = (A.nnz + a.n_outer) * rhs.work_per_entry();
        ExecutionPolicy team = pol;
        const int64_t min_work = pol.min_parallel_work > 0 ? pol.min_parallel_work : kMinParallelWork;
        if (work < min_work) {
            team.n_threads = 1;
        }
#if defined(ACTIONET_OPENMP_RUNTIME_LLVM) || defined(ACTIONET_OPENMP_RUNTIME_INTEL)
        else if (pol.min_parallel_work == 0) {
            const int resolved = pol.resolved_threads();
            const int64_t scaled = std::max<int64_t>(1, work / 16384);
            team.n_threads = static_cast<int>(std::min<int64_t>(resolved, scaled));
        }
#endif
        if (same_format) {
            outer_gather(a, rhs, out, team);
        } else {
            inner_gather(a, rhs, out, accumulate, team);
        }
    }

    static void product(const SparseView& A, bool same_format, bool accumulate, const double* xt, int64_t k,
                        const Output& out, const ExecutionPolicy& pol) {
        run(A, same_format, accumulate, DenseRhs{xt, k}, out, pol);
    }

    static void group(const SparseView& A, bool same_format, bool accumulate, const arma::sword* labels,
                      int64_t n_levels, const Output& out, const ExecutionPolicy& pol) {
        run(A, same_format, accumulate, GroupRhs{labels, n_levels}, out, pol);
    }

    static void sums(const SparseView& A, bool same_format, bool accumulate, bool square, double* y,
                     const ExecutionPolicy& pol) {
        if (square) {
            run(A, same_format, accumulate, SumRhs<true>{}, Output{y, 1, 0}, pol);
        } else {
            run(A, same_format, accumulate, SumRhs<false>{}, Output{y, 1, 0}, pol);
        }
    }
};

template struct Typed<int32_t, StoredValues<float>>;
template struct Typed<int32_t, StoredValues<double>>;
template struct Typed<int32_t, ImplicitOnes>;
template struct Typed<int64_t, StoredValues<float>>;
template struct Typed<int64_t, StoredValues<double>>;
template struct Typed<int64_t, ImplicitOnes>;
template struct Typed<arma::uword, StoredValues<float>>;
template struct Typed<arma::uword, StoredValues<double>>;
template struct Typed<arma::uword, ImplicitOnes>;

// Calls f(Tag<Index>, Tag<Values>) for A's dtypes (checked by check_sparse_input).
template <class F>
void dispatch(const SparseView& A, F&& f) {
    auto by_values = [&](auto index_tag) {
        if (A.values == nullptr) {
            f(index_tag, Tag<ImplicitOnes>{});
        } else if (A.value_t == DType::F32) {
            f(index_tag, Tag<StoredValues<float>>{});
        } else {
            f(index_tag, Tag<StoredValues<double>>{});
        }
    };
    switch (A.index_t) {
        case DType::I32: by_values(Tag<int32_t>{}); break;
        case DType::I64: by_values(Tag<int64_t>{}); break;
        default: by_values(Tag<arma::uword>{}); break;
    }
}

bool overlaps(const DenseView& X, const arma::mat& Y) {
    if (X.size() == 0 || Y.n_elem == 0) return false;
    const int64_t lo = std::min<int64_t>(0, (X.rows - 1) * X.rs) + std::min<int64_t>(0, (X.cols - 1) * X.cs);
    const int64_t hi = std::max<int64_t>(0, (X.rows - 1) * X.rs) + std::max<int64_t>(0, (X.cols - 1) * X.cs) + 1;
    const auto size = static_cast<int64_t>(dtype_size(X.dtype));
    const auto x0 = reinterpret_cast<std::uintptr_t>(X.data) + static_cast<std::uintptr_t>(lo * size);
    const auto x1 = reinterpret_cast<std::uintptr_t>(X.data) + static_cast<std::uintptr_t>(hi * size);
    const auto y0 = reinterpret_cast<std::uintptr_t>(Y.memptr());
    const auto y1 = y0 + Y.n_elem * sizeof(double);
    return x0 < y1 && y0 < x1;
}

void check_cross_format(const SparseView& A, bool same_format, const char* who) {
    throw_if(!same_format && !A.canonical && A.nnz > 0, who,
             ": this format needs canonical input (sorted indices, no duplicates); got canonical = false");
}

// transpose: Y = A^T X instead of A X.
void product(const SparseView& A, const DenseView& X, arma::mat& Y, bool transpose, const ExecutionPolicy& pol,
             const char* who) {
    check_sparse_input(A, who);
    validate(X, who);
    const int64_t n_src = transpose ? A.rows : A.cols;
    const int64_t n_dst = transpose ? A.cols : A.rows;
    throw_if(X.rows != n_src, who, ": X has ", X.rows, " rows, expected ", n_src);
    const bool same_format = (A.fmt == SparseFormat::CSR) != transpose;
    check_cross_format(A, same_format, who);

    arma::mat tmp;
    const bool alias = overlaps(X, Y);
    arma::mat& out = alias ? tmp : Y;
    const PackedRows xt = pack_rows(X, pol);
    out.set_size(static_cast<arma::uword>(n_dst), static_cast<arma::uword>(X.cols));
    if (out.n_elem > 0) {
        dispatch(A, [&](auto index_tag, auto value_tag) {
            using I = typename decltype(index_tag)::type;
            using V = typename decltype(value_tag)::type;
            Typed<I, V>::product(A, same_format, false, xt.data(), X.cols, Output{out.memptr(), 1, n_dst}, pol);
        });
    }
    if (alias) Y = std::move(tmp);
}

arma::vec sums(const SparseView& A, bool over_cols, bool square, const ExecutionPolicy& pol, const char* who) {
    check_sparse_input(A, who);
    const bool same_format = (A.fmt == SparseFormat::CSR) != over_cols;
    check_cross_format(A, same_format, who);
    arma::vec out(static_cast<arma::uword>(over_cols ? A.cols : A.rows), arma::fill::none);
    if (out.n_elem > 0) {
        dispatch(A, [&](auto index_tag, auto value_tag) {
            using I = typename decltype(index_tag)::type;
            using V = typename decltype(value_tag)::type;
            Typed<I, V>::sums(A, same_format, false, square, out.memptr(), pol);
        });
    }
    return out;
}

// False when a block has nothing to write (same format) or to add (cross format) to an
// output of the given width.
bool block_has_work(const SparseView& A, bool same_format, int64_t width) {
    if (width == 0) return false;
    return same_format ? A.outer() > 0 : A.nnz > 0;
}

template <class I>
void check_indptr_ends(const SparseView& A, const char* who) {
    const I* indptr = static_cast<const I*>(A.indptr);
    const int64_t n_outer = A.outer();
    const auto first = static_cast<int64_t>(indptr[0]);
    const auto last = static_cast<int64_t>(indptr[n_outer]);
    throw_if(first != 0 || last != A.nnz, who, ": indptr must run from 0 to nnz = ", A.nnz, ", got ", first, " to ",
             last);
    int64_t prev = first;
    for (int64_t q = 1; q <= n_outer; ++q) {
        const auto cur = static_cast<int64_t>(indptr[q]);
        throw_if(cur < prev, who, ": indptr must be non-decreasing (slice ", q - 1, " runs from ", prev, " to ", cur,
                 ")");
        prev = cur;
    }
}

} // namespace

PackedRows pack_rows(const DenseView& X, const ExecutionPolicy& pol) {
    validate(X, "pack_rows");
    PackedRows out;
    out.k = X.cols;
    if (X.size() == 0) return out;
    const bool rows_contiguous = X.cols == 1 ? X.rs == 1 : (X.cs == 1 && X.rs == X.cols);
    if (X.dtype == DType::F64 && rows_contiguous) {
        out.borrowed = static_cast<const double*>(X.data);
        return out;
    }
    // Armadillo's memory starts on a multiple of 8 bytes, at most 7 doubles before a cache line.
    out.owned.set_size(static_cast<arma::uword>(X.size()) + kLineBytes / sizeof(double) - 1);
    out.offset = line_aligned(out.owned.memptr()) - out.owned.memptr();
    materialize_into(X.t(), out.owned.memptr() + out.offset, pol);
    return out;
}

void check_sparse_input(const SparseView& A, const char* who) {
    validate(A, who);
    throw_if(A.indptr_t != A.index_t, who, ": indptr (", dtype_name(A.indptr_t), ") and indices (",
             dtype_name(A.index_t), ") must share one dtype");
    switch (A.index_t) {
        case DType::I32: check_indptr_ends<int32_t>(A, who); break;
        case DType::I64: check_indptr_ends<int64_t>(A, who); break;
        case DType::U64: check_indptr_ends<arma::uword>(A, who); break;
        default: throw_if(true, who, ": index dtype must be int32, int64 or uint64, got ", dtype_name(A.index_t));
    }
}

void spmm(const SparseView& A, const arma::mat& X, arma::mat& Y, const ExecutionPolicy& pol) {
    product(A, view_of(X), Y, false, pol, "spmm");
}

void spmm(const SparseView& A, const DenseView& X, arma::mat& Y, const ExecutionPolicy& pol) {
    product(A, X, Y, false, pol, "spmm");
}

void spmm_rows(const SparseView& A, const arma::mat& Xt, arma::mat& Yt, const ExecutionPolicy& pol) {
    check_sparse_input(A, "spmm_rows");
    throw_if(static_cast<int64_t>(Xt.n_cols) != A.cols, "spmm_rows: Xt has ", Xt.n_cols, " columns, expected ", A.cols);
    throw_if(&Xt == &Yt || overlaps(view_of(Xt), Yt), "spmm_rows: Xt and Yt must not overlap");
    const bool same_format = A.fmt == SparseFormat::CSR;
    check_cross_format(A, same_format, "spmm_rows");
    const auto k = static_cast<int64_t>(Xt.n_rows);
    Yt.set_size(Xt.n_rows, static_cast<arma::uword>(A.rows));
    if (Yt.n_elem == 0) return;
    dispatch(A, [&](auto index_tag, auto value_tag) {
        using I = typename decltype(index_tag)::type;
        using V = typename decltype(value_tag)::type;
        Typed<I, V>::product(A, same_format, false, Xt.memptr(), k, Output{Yt.memptr(), k, 1}, pol);
    });
}

void spmm_t(const SparseView& A, const arma::mat& X, arma::mat& Y, const ExecutionPolicy& pol) {
    product(A, view_of(X), Y, true, pol, "spmm_t");
}

void spmm_t(const SparseView& A, const DenseView& X, arma::mat& Y, const ExecutionPolicy& pol) {
    product(A, X, Y, true, pol, "spmm_t");
}

arma::mat group_sum(const SparseView& A, const arma::Col<arma::sword>& labels, arma::uword n_levels, int axis,
                    const ExecutionPolicy& pol) {
    check_sparse_input(A, "group_sum");
    throw_if(axis != 0 && axis != 1, "group_sum: axis must be 0 or 1, got ", axis);
    const bool over_cols = (axis == 0);
    const int64_t n_src = over_cols ? A.rows : A.cols;
    const int64_t n_dst = over_cols ? A.cols : A.rows;
    throw_if(static_cast<int64_t>(labels.n_elem) != n_src, "group_sum: ", labels.n_elem, " labels for ", n_src,
             axis == 0 ? " rows" : " columns");
    for (arma::uword i = 0; i < labels.n_elem; ++i) {
        if (labels[i] >= 0 && static_cast<arma::uword>(labels[i]) >= n_levels) {
            throw_if(true, "group_sum: label ", labels[i], " at position ", i, " is not below n_levels = ", n_levels);
        }
    }
    const bool same_format = (A.fmt == SparseFormat::CSR) != over_cols;
    check_cross_format(A, same_format, "group_sum");

    arma::mat G(static_cast<arma::uword>(n_dst), n_levels, arma::fill::none);
    if (G.n_elem > 0) {
        dispatch(A, [&](auto index_tag, auto value_tag) {
            using I = typename decltype(index_tag)::type;
            using V = typename decltype(value_tag)::type;
            Typed<I, V>::group(A, same_format, false, labels.memptr(), static_cast<int64_t>(n_levels),
                               Output{G.memptr(), 1, n_dst}, pol);
        });
    }
    return G;
}

void spmm_block(const SparseView& A, const double* xt, int64_t k, bool transpose, const BlockOutput& out,
                const ExecutionPolicy& pol) {
    check_sparse_input(A, "spmm_block");
    throw_if(k < 0, "spmm_block: k must not be negative, got ", k);
    const bool same_format = (A.fmt == SparseFormat::CSR) != transpose;
    check_cross_format(A, same_format, "spmm_block");
    if (!block_has_work(A, same_format, k)) return;
    throw_if(out.y == nullptr || (A.nnz > 0 && xt == nullptr), "spmm_block: null output or X");
    dispatch(A, [&](auto index_tag, auto value_tag) {
        using I = typename decltype(index_tag)::type;
        using V = typename decltype(value_tag)::type;
        Typed<I, V>::product(A, same_format, !same_format, xt, k, out, pol);
    });
}

void group_sum_block(const SparseView& A, const arma::sword* labels, int64_t n_levels, int axis,
                     const BlockOutput& out, const ExecutionPolicy& pol) {
    check_sparse_input(A, "group_sum_block");
    throw_if(axis != 0 && axis != 1, "group_sum_block: axis must be 0 or 1, got ", axis);
    throw_if(n_levels < 0, "group_sum_block: n_levels must not be negative, got ", n_levels);
    const bool same_format = (A.fmt == SparseFormat::CSR) != (axis == 0);
    check_cross_format(A, same_format, "group_sum_block");
    if (!block_has_work(A, same_format, n_levels)) return;
    throw_if(out.y == nullptr || (A.nnz > 0 && labels == nullptr), "group_sum_block: null output or labels");
    dispatch(A, [&](auto index_tag, auto value_tag) {
        using I = typename decltype(index_tag)::type;
        using V = typename decltype(value_tag)::type;
        Typed<I, V>::group(A, same_format, !same_format, labels, n_levels, out, pol);
    });
}

void sums_block(const SparseView& A, bool over_cols, bool square, double* y, const ExecutionPolicy& pol) {
    check_sparse_input(A, "sums_block");
    const bool same_format = (A.fmt == SparseFormat::CSR) != over_cols;
    check_cross_format(A, same_format, "sums_block");
    if (!block_has_work(A, same_format, 1)) return;
    throw_if(y == nullptr, "sums_block: null output");
    dispatch(A, [&](auto index_tag, auto value_tag) {
        using I = typename decltype(index_tag)::type;
        using V = typename decltype(value_tag)::type;
        Typed<I, V>::sums(A, same_format, !same_format, square, y, pol);
    });
}

arma::vec row_sums(const SparseView& A, const ExecutionPolicy& pol) { return sums(A, false, false, pol, "row_sums"); }

arma::vec col_sums(const SparseView& A, const ExecutionPolicy& pol) { return sums(A, true, false, pol, "col_sums"); }

arma::vec row_sum_sq(const SparseView& A, const ExecutionPolicy& pol) {
    return sums(A, false, true, pol, "row_sum_sq");
}

arma::vec col_sum_sq(const SparseView& A, const ExecutionPolicy& pol) {
    return sums(A, true, true, pol, "col_sum_sq");
}

// ---- Copy in the other format ------------------------------------------------

namespace {

template <class T>
std::shared_ptr<void> uninitialized(int64_t n) {
    return std::shared_ptr<void>(new T[static_cast<size_t>(n)], [](void* p) { delete[] static_cast<T*>(p); });
}

// by_row: the source with its outer slices as rows.
template <class I, class Val, class IndexOut>
void fill_other_format(const SparseView& by_row, OwnedSparse& out, const ExecutionPolicy& pol) {
    constexpr bool ones = std::is_same_v<Val, ImplicitOnes>;
    using ValueOut = typename std::conditional_t<ones, Tag<double>, Val>::type;
    out.indptr = uninitialized<IndexOut>(by_row.cols + 1);
    out.indices = uninitialized<IndexOut>(by_row.nnz);
    if (!ones) out.values = uninitialized<ValueOut>(by_row.nnz);
    out.view.indptr_t = out.view.index_t = dtype_of<IndexOut>();
    actionet::detail::counting_transpose_<std::make_unsigned_t<IndexOut>, I>(
        by_row, compressed<I, Val>(by_row).val, static_cast<IndexOut*>(out.indptr.get()),
        static_cast<IndexOut*>(out.indices.get()), static_cast<ValueOut*>(out.values.get()), pol);
}

} // namespace

OwnedSparse other_format(const SparseView& A, const ExecutionPolicy& pol) {
    check_sparse_input(A, "other_format");
    SparseView by_row = A;
    by_row.fmt = SparseFormat::CSR;
    by_row.rows = A.outer();
    by_row.cols = A.inner();

    OwnedSparse out;
    out.view = A;
    out.view.fmt = A.fmt == SparseFormat::CSR ? SparseFormat::CSC : SparseFormat::CSR;
    constexpr int64_t int32_max = std::numeric_limits<int32_t>::max();
    const bool narrow = A.nnz <= int32_max && A.rows <= int32_max && A.cols <= int32_max;
    dispatch(A, [&](auto index_tag, auto value_tag) {
        using I = typename decltype(index_tag)::type;
        using V = typename decltype(value_tag)::type;
        actionet::detail::check_indptr_ends_<I>(by_row);
        narrow ? fill_other_format<I, V, int32_t>(by_row, out, pol) : fill_other_format<I, V, int64_t>(by_row, out, pol);
    });
    out.view.indptr = out.indptr.get();
    out.view.indices = out.indices.get();
    out.view.values = out.values.get();
    return out;
}

} // namespace actionet::kernels
