// SPDX-License-Identifier: MIT

#include "block_decode.hpp"

#include "core/parallel.hpp"
#include "io/backed_h5ad/lazy_transform.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace actionet::backed::detail {

    // The private members of DecodedBlock, for the decode and the block source.
    struct BlockAccess {
        static BlockBuffer& indptr(DecodedBlock& b) noexcept { return b.indptr_; }
        static BlockBuffer& indices(DecodedBlock& b) noexcept { return b.indices_; }
        static BlockBuffer& values(DecodedBlock& b) noexcept { return b.values_; }
        static bool& indices_adopted(DecodedBlock& b) noexcept { return b.indices_adopted_; }
        static bool& values_adopted(DecodedBlock& b) noexcept { return b.values_adopted_; }
        static void invalidate(DecodedBlock& b) noexcept { b.invalidate(); }
        static void publish(DecodedBlock& b, const Block& range, const SparseView& view, bool canonicalized) noexcept {
            b.range_ = range;
            b.view_ = view;
            b.canonicalized_ = canonicalized;
            b.valid_ = true;
        }
    };

    namespace {

        // The kernels' threshold (kMinParallelWork in src/kernels/sparse_kernels.cpp): work
        // below this many multiply-adds runs on the calling thread.  A decode counts its
        // entries in eighths of that unit (decode_units_per_entry), which puts its own
        // threshold at about 0.1 ms of work on one thread.  A region on 48 threads costs
        // 10-15 us to start between blocks, and it moves a block that the calling thread
        // has just read through the caches of the other cores and back for the product:
        // measured on 6,800 nonzeros with log1p, the team took as long as one thread
        // (64 us), and from 22,000 on it was 2.5 times faster.
        constexpr std::int64_t kMinParallelWork = 32768;
        // Work per thread with LLVM and Intel OpenMP, as in the kernels.
        [[maybe_unused]] constexpr std::int64_t kWorkPerThread = 16384;
        // Nonzeros per task: a task checks its indices and then converts its values, and both
        // passes should find the task in the cache (about 400 KiB at 12 bytes per nonzero).
        constexpr std::int64_t kTaskEntries = 32768;
        // Entries of a slice that are checked with one pair of 32-bit counters.
        constexpr std::int64_t kCheckRun = std::int64_t{1} << 20;

        template <class T>
        inline T load(const unsigned char* p) noexcept {
            T v;
            std::memcpy(&v, p, sizeof(T));
            return v;
        }

        template <class T>
        inline void store(unsigned char* p, T v) noexcept {
            std::memcpy(p, &v, sizeof(T));
        }

        // One block being decoded. Slices are counted from the block's first one.
        struct Ctx {
            const std::uint64_t* indptr = nullptr;  // offsets of the block's slices: n_slices + 1 entries
            std::uint64_t nnz0 = 0;                 // indptr[0]
            std::uint64_t outer0 = 0;               // the block's first slice in the matrix
            std::uint64_t n_inner = 0;
            const unsigned char* raw_indices = nullptr;
            unsigned char* indices = nullptr;       // raw_indices when decoded in place
            unsigned char* indptr_local = nullptr;
            const unsigned char* raw_values = nullptr;
            unsigned char* values = nullptr;        // raw_values when decoded in place
            bool csr = true;
            const double* row_scale = nullptr;
            bool apply_log1p = false;
            double log_scale = 1.0;
            bool has_transform = false;

            std::int64_t begin(std::int64_t o) const noexcept { return static_cast<std::int64_t>(indptr[o] - nnz0); }
        };

        struct IndexFlags {
            bool negative = false;
            bool too_large = false;
        };

        // Per-thread scratch of the tasks. Empty unless a block is not canonical.
        struct Scratch {
            std::vector<std::int64_t> bad;     // slices of the task that are not canonical
            std::vector<std::int64_t> order;
            std::vector<unsigned char> index_tmp;
            std::vector<unsigned char> value_tmp;
        };

        Scratch& thread_scratch() {
            static thread_local Scratch scratch;
            return scratch;
        }

        // Checks the indices of slices [o_begin, o_end), writes their block-local offsets and,
        // unless they are decoded in place, the indices in the decoded type. Slices whose
        // indices are not strictly increasing are appended to `bad`.
        template <class RI, class I, bool InPlace>
        IndexFlags index_pass(const Ctx& c, std::int64_t o_begin, std::int64_t o_end, std::vector<std::int64_t>& bad) {
            using UR = std::make_unsigned_t<RI>;
            const RI* raw = reinterpret_cast<const RI*>(c.raw_indices);
            I* dst = reinterpret_cast<I*>(c.indices);
            I* local = reinterpret_cast<I*>(c.indptr_local);

            // A value v is invalid when UR(v) >= limit: negative, or not below the inner extent.
            // The non-negative values of RI are [0, span); span == 0 stands for 2^64.
            constexpr int bits = 8 * static_cast<int>(sizeof(RI));
            const std::uint64_t span =
                std::is_signed_v<RI> ? std::uint64_t{1} << (bits - 1) : (bits == 64 ? 0 : std::uint64_t{1} << (bits % 64));
            const bool extent_in_span = span == 0 || c.n_inner < span;
            const bool can_be_invalid = std::is_signed_v<RI> || extent_in_span;
            const UR limit = extent_in_span ? static_cast<UR>(c.n_inner) : static_cast<UR>(span);

            IndexFlags flags;
            for (std::int64_t o = o_begin; o < o_end; ++o) {
                const std::int64_t p0 = c.begin(o);
                const std::int64_t p1 = c.begin(o + 1);
                local[o] = static_cast<I>(p0);
                if (p1 == p0) continue;
                // Counts instead of flags: the compiler vectorizes a sum of comparisons, and
                // does not vectorize an OR of them (2.4 times faster on int32 indices).  A
                // count cannot wrap within a run.
                std::uint32_t n_invalid = 0;
                std::uint32_t n_not_increasing = 0;
                for (std::int64_t q = p0; q < p1; q += kCheckRun) {
                    const std::int64_t run_end = std::min(p1, q + kCheckRun);
                    std::uint32_t invalid = 0;
                    std::uint32_t not_increasing = 0;
                    for (std::int64_t p = q; p < run_end; ++p) {
                        invalid += static_cast<UR>(raw[p]) >= limit;
                        if constexpr (!InPlace) dst[p] = static_cast<I>(raw[p]);
                    }
                    for (std::int64_t p = std::max(q, p0 + 1); p < run_end; ++p) {
                        not_increasing += !(raw[p - 1] < raw[p]);
                    }
                    n_invalid |= invalid;
                    n_not_increasing |= not_increasing;
                }
                if (can_be_invalid && n_invalid != 0) {
                    bool negative = false;
                    if constexpr (std::is_signed_v<RI>) {
                        for (std::int64_t p = p0; p < p1; ++p) negative |= raw[p] < 0;
                    }
                    (negative ? flags.negative : flags.too_large) = true;
                    continue;
                }
                if (n_not_increasing != 0) bad.push_back(o);
            }
            return flags;
        }

        // Values of slices [o_begin, o_end) as double, no transform.
        template <class RV>
        void values_convert(const Ctx& c, std::int64_t o_begin, std::int64_t o_end) {
            const std::int64_t p1 = c.begin(o_end);
            for (std::int64_t p = c.begin(o_begin); p < p1; ++p) {
                const RV v = load<RV>(c.raw_values + static_cast<std::size_t>(p) * sizeof(RV));
                store<double>(c.values + static_cast<std::size_t>(p) * sizeof(double), static_cast<double>(v));
            }
        }

        // The lazy transform with one scale factor per slice: a CSR matrix, or no row scaling.
        template <class RV>
        void values_transform_slices(const Ctx& c, std::int64_t o_begin, std::int64_t o_end) {
            const auto run = [&](bool apply_log1p) {
                for (std::int64_t o = o_begin; o < o_end; ++o) {
                    const double scale = c.row_scale != nullptr ? c.row_scale[c.outer0 + static_cast<std::uint64_t>(o)] : 1.0;
                    const std::int64_t p1 = c.begin(o + 1);
                    for (std::int64_t p = c.begin(o); p < p1; ++p) {
                        const RV v = load<RV>(c.raw_values + static_cast<std::size_t>(p) * sizeof(RV));
                        store<double>(c.values + static_cast<std::size_t>(p) * sizeof(double),
                                      lazy_transform_value(static_cast<double>(v), scale, apply_log1p, c.log_scale));
                    }
                }
            };
            // Two loops, so that the one without a logarithm has no branch.
            if (c.apply_log1p) {
                run(true);
            } else {
                run(false);
            }
        }

        // The lazy transform of a CSC matrix with row scaling: the factor of each entry's index.
        template <class RV, class I>
        void values_transform_entries(const Ctx& c, std::int64_t o_begin, std::int64_t o_end) {
            const I* index = reinterpret_cast<const I*>(c.indices);
            const std::int64_t p0 = c.begin(o_begin);
            const std::int64_t p1 = c.begin(o_end);
            const auto run = [&](bool apply_log1p) {
                for (std::int64_t p = p0; p < p1; ++p) {
                    const RV v = load<RV>(c.raw_values + static_cast<std::size_t>(p) * sizeof(RV));
                    store<double>(c.values + static_cast<std::size_t>(p) * sizeof(double),
                                  lazy_transform_value(static_cast<double>(v), c.row_scale[index[p]], apply_log1p,
                                                       c.log_scale));
                }
            };
            if (c.apply_log1p) {
                run(true);
            } else {
                run(false);
            }
        }

        // Positions of slice o in index order, ties in stored order.
        template <class I>
        void sorted_order(const I* index, std::int64_t n, std::vector<std::int64_t>& order) {
            order.resize(static_cast<std::size_t>(n));
            std::iota(order.begin(), order.end(), std::int64_t{0});
            std::sort(order.begin(), order.end(), [index](std::int64_t a, std::int64_t b) {
                return index[a] < index[b] || (index[a] == index[b] && a < b);
            });
        }

        // Canonical form of the pattern of slice o, in place at its start. Returns its entries.
        template <class I>
        std::int64_t canonicalize_pattern(const Ctx& c, std::int64_t o, Scratch&) {
            const std::int64_t p0 = c.begin(o);
            const std::int64_t n = c.begin(o + 1) - p0;
            I* index = reinterpret_cast<I*>(c.indices) + p0;
            std::sort(index, index + n);
            return static_cast<std::int64_t>(std::unique(index, index + n) - index);
        }

        // Canonical form of slice o, in place at its start: sorted, duplicates summed in stored
        // order before the transform. Returns its entries.
        template <class I, class RV>
        std::int64_t canonicalize_slice(const Ctx& c, std::int64_t o, Scratch& s) {
            // scipy sums in the value type; integers are summed as doubles here.
            using Sum = std::conditional_t<std::is_same_v<RV, float>, float, double>;
            const std::int64_t p0 = c.begin(o);
            const std::int64_t n = c.begin(o + 1) - p0;
            I* index = reinterpret_cast<I*>(c.indices) + p0;
            const unsigned char* raw = c.raw_values + static_cast<std::size_t>(p0) * sizeof(RV);
            sorted_order(index, n, s.order);

            s.index_tmp.resize(static_cast<std::size_t>(n) * sizeof(I));
            s.value_tmp.resize(static_cast<std::size_t>(n) * sizeof(Sum));
            unsigned char* index_tmp = s.index_tmp.data();
            unsigned char* sum_tmp = s.value_tmp.data();
            std::int64_t w = 0;
            for (std::int64_t k = 0; k < n;) {
                const auto at = [&](std::int64_t j) { return static_cast<std::size_t>(s.order[static_cast<std::size_t>(j)]); };
                const I idx = index[at(k)];
                Sum sum = static_cast<Sum>(load<RV>(raw + at(k) * sizeof(RV)));
                for (++k; k < n && index[at(k)] == idx; ++k) sum += static_cast<Sum>(load<RV>(raw + at(k) * sizeof(RV)));
                store<I>(index_tmp + static_cast<std::size_t>(w) * sizeof(I), idx);
                store<Sum>(sum_tmp + static_cast<std::size_t>(w) * sizeof(Sum), sum);
                ++w;
            }

            // Every raw value of the slice has been read: the decoded ones may overwrite them.
            const bool keep_float = std::is_same_v<RV, float> && !c.has_transform;
            unsigned char* out = c.values + static_cast<std::size_t>(p0) * (keep_float ? sizeof(float) : sizeof(double));
            for (std::int64_t j = 0; j < w; ++j) {
                const I idx = load<I>(index_tmp + static_cast<std::size_t>(j) * sizeof(I));
                const Sum sum = load<Sum>(sum_tmp + static_cast<std::size_t>(j) * sizeof(Sum));
                index[j] = idx;
                if (keep_float) {
                    store<float>(out + static_cast<std::size_t>(j) * sizeof(float), static_cast<float>(sum));
                    continue;
                }
                double v = static_cast<double>(sum);
                if (c.has_transform) {
                    const double scale =
                        c.row_scale == nullptr
                            ? 1.0
                            : c.row_scale[c.csr ? c.outer0 + static_cast<std::uint64_t>(o) : static_cast<std::uint64_t>(idx)];
                    v = lazy_transform_value(v, scale, c.apply_log1p, c.log_scale);
                }
                store<double>(out + static_cast<std::size_t>(j) * sizeof(double), v);
            }
            return w;
        }

        using IndexFn = IndexFlags (*)(const Ctx&, std::int64_t, std::int64_t, std::vector<std::int64_t>&);
        using ValueFn = void (*)(const Ctx&, std::int64_t, std::int64_t);
        using CanonFn = std::int64_t (*)(const Ctx&, std::int64_t, Scratch&);

        template <class RI>
        IndexFn index_fn_for(DType index_t) {
            if (index_t == DType::I32) {
                return sizeof(RI) == sizeof(std::int32_t) ? &index_pass<RI, std::int32_t, true>
                                                          : &index_pass<RI, std::int32_t, false>;
            }
            return sizeof(RI) == sizeof(std::int64_t) ? &index_pass<RI, std::int64_t, true>
                                                      : &index_pass<RI, std::int64_t, false>;
        }

        IndexFn select_index_fn(RawType raw, DType index_t) {
            switch (raw) {
                case RawType::I8: return index_fn_for<std::int8_t>(index_t);
                case RawType::U8: return index_fn_for<std::uint8_t>(index_t);
                case RawType::I16: return index_fn_for<std::int16_t>(index_t);
                case RawType::U16: return index_fn_for<std::uint16_t>(index_t);
                case RawType::I32: return index_fn_for<std::int32_t>(index_t);
                case RawType::U32: return index_fn_for<std::uint32_t>(index_t);
                case RawType::I64: return index_fn_for<std::int64_t>(index_t);
                case RawType::U64: return index_fn_for<std::uint64_t>(index_t);
                default: break;
            }
            throw std::invalid_argument("decode_block: sparse indices must have an integer type");
        }

        template <class RV>
        ValueFn value_fn_for(const Ctx& c, DType index_t) {
            if (!c.has_transform) {
                // float32 and float64 values are used as they are.
                if (std::is_floating_point_v<RV>) return nullptr;
                return &values_convert<RV>;
            }
            if (!c.csr && c.row_scale != nullptr) {
                return index_t == DType::I32 ? &values_transform_entries<RV, std::int32_t>
                                             : &values_transform_entries<RV, std::int64_t>;
            }
            return &values_transform_slices<RV>;
        }

        template <class RV>
        CanonFn canon_fn_for(DType index_t) {
            return index_t == DType::I32 ? &canonicalize_slice<std::int32_t, RV> : &canonicalize_slice<std::int64_t, RV>;
        }

        // f(Tag<RV>) for the C++ type of a raw value type.
        template <class T>
        struct Tag {
            using type = T;
        };

        template <class F>
        decltype(auto) with_value_type(RawType raw, F&& f) {
            switch (raw) {
                case RawType::I8: return f(Tag<std::int8_t>{});
                case RawType::U8: return f(Tag<std::uint8_t>{});
                case RawType::I16: return f(Tag<std::int16_t>{});
                case RawType::U16: return f(Tag<std::uint16_t>{});
                case RawType::I32: return f(Tag<std::int32_t>{});
                case RawType::U32: return f(Tag<std::uint32_t>{});
                case RawType::I64: return f(Tag<std::int64_t>{});
                case RawType::U64: return f(Tag<std::uint64_t>{});
                case RawType::F32: return f(Tag<float>{});
                default: return f(Tag<double>{});
            }
        }

        // Closes the gaps that removed duplicates left: slice o holds `count` entries at its old
        // offset. Rewrites the block-local offsets and returns the block's entries.
        template <class I>
        std::int64_t compact(unsigned char* indptr_local, unsigned char* indices, unsigned char* values,
                             std::size_t value_bytes, std::int64_t n_slices, std::int64_t nnz,
                             std::vector<std::pair<std::int64_t, std::int64_t>>& shrunk) {
            std::sort(shrunk.begin(), shrunk.end());
            I* local = reinterpret_cast<I*>(indptr_local);
            std::size_t next = 0;
            const std::int64_t first = shrunk.front().first;
            auto write = static_cast<std::int64_t>(local[first]);
            for (std::int64_t o = first; o < n_slices; ++o) {
                const auto old_begin = static_cast<std::int64_t>(local[o]);
                const std::int64_t old_end = o + 1 < n_slices ? static_cast<std::int64_t>(local[o + 1]) : nnz;
                std::int64_t count = old_end - old_begin;
                if (next < shrunk.size() && shrunk[next].first == o) count = shrunk[next++].second;
                if (write != old_begin && count > 0) {
                    std::memmove(indices + static_cast<std::size_t>(write) * sizeof(I),
                                 indices + static_cast<std::size_t>(old_begin) * sizeof(I),
                                 static_cast<std::size_t>(count) * sizeof(I));
                    if (values != nullptr) {
                        std::memmove(values + static_cast<std::size_t>(write) * value_bytes,
                                     values + static_cast<std::size_t>(old_begin) * value_bytes,
                                     static_cast<std::size_t>(count) * value_bytes);
                    }
                }
                local[o] = static_cast<I>(write);
                write += count;
            }
            return write;
        }

    } // namespace

    DType decoded_index_dtype(std::uint64_t n_inner, std::uint64_t block_nnz) noexcept {
        constexpr auto int32_max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
        return (n_inner <= int32_max && block_nnz <= int32_max) ? DType::I32 : DType::I64;
    }

    DType decoded_value_dtype(RawType stored, bool has_transform) noexcept {
        return (stored == RawType::F32 && !has_transform) ? DType::F32 : DType::F64;
    }

    int decode_units_per_entry(const RawBlock& raw, const DecodeSpec& spec, BlockContent content) noexcept {
        const bool with_values = content == BlockContent::Values;
        if (with_values && spec.apply_log1p) return 24;
        const DType index_t = decoded_index_dtype(spec.n_inner, raw.range.nnz());
        const bool index_copy = raw_size(raw.index_type) != dtype_size(index_t);
        const bool value_pass = with_values && (spec.has_transform() || !raw_is_float(raw.value_type));
        return (index_copy || value_pass) ? 4 : 1;
    }

    std::int64_t decode_min_parallel_nnz(int units_per_entry, const ExecutionPolicy& pol) noexcept {
        const std::int64_t min_work = pol.min_parallel_work > 0 ? pol.min_parallel_work : kMinParallelWork;
        const std::int64_t units = std::max(1, units_per_entry);
        return (8 * min_work + units - 1) / units;
    }

    void invalidate(DecodedBlock& block) noexcept { BlockAccess::invalidate(block); }

    void* reserve_buffer(BlockBuffer& buffer, std::size_t bytes) {
        if (bytes <= buffer.capacity()) return buffer.data();
        void* data = buffer.reserve(bytes);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (bytes >= kHugePageMinBytes) {
            // The whole pages inside the buffer. A failure (no huge pages on this system)
            // leaves ordinary pages.
            static const long page_size = ::sysconf(_SC_PAGESIZE);
            if (page_size > 0) {
                const auto page = static_cast<std::uintptr_t>(page_size);
                const auto first = reinterpret_cast<std::uintptr_t>(data);
                const std::uintptr_t begin = (first + page - 1) / page * page;
                const std::uintptr_t end = (first + bytes) / page * page;
                if (end > begin) (void)::madvise(reinterpret_cast<void*>(begin), end - begin, MADV_HUGEPAGE);
            }
        }
#endif
        return data;
    }

    void recycle_buffers(DecodedBlock& stale, RawBlock& raw) noexcept {
        if (BlockAccess::indices_adopted(stale)) {
            BlockAccess::indices(stale).swap(raw.indices);
            BlockAccess::indices_adopted(stale) = false;
        }
        if (BlockAccess::values_adopted(stale)) {
            BlockAccess::values(stale).swap(raw.values);
            BlockAccess::values_adopted(stale) = false;
        }
        BlockAccess::invalidate(stale);
    }

    void decode_block(RawBlock& raw, const DecodeSpec& spec, BlockContent content, DecodedBlock& out,
                      const ExecutionPolicy& pol) {
        BlockAccess::invalidate(out);

        const Block range = raw.range;
        if (spec.indptr == nullptr || range.outer_begin > range.outer_end || range.outer_end > spec.n_outer ||
            spec.indptr[range.outer_begin] != range.nnz_begin || spec.indptr[range.outer_end] != range.nnz_end ||
            range.nnz_end < range.nnz_begin) {
            throw std::invalid_argument("decode_block: the block does not match the offsets of the matrix");
        }
        const bool with_values = content == BlockContent::Values;
        if (with_values && !raw.has_values) {
            throw std::invalid_argument("decode_block: values requested from a block that was read without them");
        }
        if (spec.n_inner > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
            range.nnz() > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            throw std::invalid_argument("decode_block: the matrix exceeds the 64-bit index range");
        }
        const auto nnz = static_cast<std::int64_t>(range.nnz());
        const auto n_slices = static_cast<std::int64_t>(range.slices());

        // Types and buffers. An array of the same width in the file and decoded is decoded in
        // the buffer the read filled.
        const DType index_t = decoded_index_dtype(spec.n_inner, range.nnz());
        const DType value_t = decoded_value_dtype(raw.value_type, spec.has_transform());
        const std::size_t index_bytes = dtype_size(index_t);
        const std::size_t value_bytes = dtype_size(value_t);
        const bool index_in_place = raw_size(raw.index_type) == index_bytes;
        const bool value_in_place = with_values && raw_size(raw.value_type) == value_bytes;
        const auto entries = static_cast<std::size_t>(nnz);

        BlockBuffer& indptr_buffer = BlockAccess::indptr(out);
        BlockBuffer& index_buffer = BlockAccess::indices(out);
        BlockBuffer& value_buffer = BlockAccess::values(out);
        reserve_buffer(indptr_buffer, (static_cast<std::size_t>(n_slices) + 1) * index_bytes);
        if (index_in_place) {
            index_buffer.swap(raw.indices);
        } else {
            reserve_buffer(index_buffer, entries * index_bytes);
        }
        BlockAccess::indices_adopted(out) = index_in_place;
        if (with_values) {
            if (value_in_place) {
                value_buffer.swap(raw.values);
            } else {
                reserve_buffer(value_buffer, entries * value_bytes);
            }
            BlockAccess::values_adopted(out) = value_in_place;
        }
        // An empty block still has arrays: a null values pointer would mean implicit ones.
        if (index_buffer.data() == nullptr) index_buffer.reserve(index_bytes);
        if (with_values && value_buffer.data() == nullptr) value_buffer.reserve(value_bytes);

        Ctx c;
        c.indptr = spec.indptr + range.outer_begin;
        c.nnz0 = range.nnz_begin;
        c.outer0 = range.outer_begin;
        c.n_inner = spec.n_inner;
        c.raw_indices = static_cast<const unsigned char*>(index_in_place ? index_buffer.data() : raw.indices.data());
        c.indices = static_cast<unsigned char*>(index_buffer.data());
        c.indptr_local = static_cast<unsigned char*>(indptr_buffer.data());
        if (with_values) {
            c.raw_values = static_cast<const unsigned char*>(value_in_place ? value_buffer.data() : raw.values.data());
            c.values = static_cast<unsigned char*>(value_buffer.data());
        }
        c.csr = spec.fmt == SparseFormat::CSR;
        c.row_scale = spec.row_scale;
        c.apply_log1p = spec.apply_log1p;
        c.log_scale = spec.log_scale;
        c.has_transform = spec.has_transform();

        const IndexFn index_fn = select_index_fn(raw.index_type, index_t);
        ValueFn value_fn = nullptr;
        CanonFn canon_fn = index_t == DType::I32 ? &canonicalize_pattern<std::int32_t>
                                                 : &canonicalize_pattern<std::int64_t>;
        if (with_values) {
            with_value_type(raw.value_type, [&](auto tag) {
                using RV = typename decltype(tag)::type;
                value_fn = value_fn_for<RV>(c, index_t);
                canon_fn = canon_fn_for<RV>(index_t);
            });
        }

        // Tasks of about kTaskEntries nonzeros, on one thread or on the team.
        const int units = decode_units_per_entry(raw, spec, content);
        const int resolved = pol.resolved_threads();
        const bool on_team = resolved > 1 && nnz + n_slices >= decode_min_parallel_nnz(units, pol);
        std::int64_t n_tasks = std::clamp<std::int64_t>((nnz + kTaskEntries - 1) / kTaskEntries, 1,
                                                        std::max<std::int64_t>(1, n_slices));
        if (on_team) {
            n_tasks = std::max(n_tasks, std::min<std::int64_t>(n_slices, 4 * std::int64_t{resolved}));
        }
        // Task t holds the slices [bound(t), bound(t + 1)): bounds balanced on the nonzeros.
        std::vector<std::int64_t> bounds;
        if (n_tasks > 1) {
            bounds.resize(static_cast<std::size_t>(n_tasks) + 1);
            bounds[0] = 0;
            for (std::int64_t t = 1; t < n_tasks; ++t) {
                const std::uint64_t target = range.nnz_begin + static_cast<std::uint64_t>(nnz / n_tasks * t + nnz % n_tasks * t / n_tasks);
                const std::uint64_t* from = c.indptr + bounds[static_cast<std::size_t>(t) - 1];
                bounds[static_cast<std::size_t>(t)] = std::lower_bound(from, c.indptr + n_slices, target) - c.indptr;
            }
            bounds[static_cast<std::size_t>(n_tasks)] = n_slices;
        }

        std::atomic<bool> any_negative{false};
        std::atomic<bool> any_too_large{false};
        std::atomic<bool> any_bad{false};
        std::mutex shrunk_mutex;
        std::vector<std::pair<std::int64_t, std::int64_t>> shrunk;  // (slice, entries left) where duplicates went

        const auto canonicalize = [&](std::int64_t o, Scratch& s) {
            const std::int64_t before = c.begin(o + 1) - c.begin(o);
            const std::int64_t left = canon_fn(c, o, s);
            if (left != before) {
                const std::lock_guard<std::mutex> lock(shrunk_mutex);
                shrunk.emplace_back(o, left);
            }
        };

        const auto run_task = [&](std::int64_t t) {
            const std::int64_t o_begin = n_tasks > 1 ? bounds[static_cast<std::size_t>(t)] : 0;
            const std::int64_t o_end = n_tasks > 1 ? bounds[static_cast<std::size_t>(t) + 1] : n_slices;
            Scratch& s = thread_scratch();
            s.bad.clear();
            const IndexFlags flags = index_fn(c, o_begin, o_end, s.bad);
            if (flags.negative || flags.too_large) {
                // The block is rejected; its values are not touched with indices that may be invalid.
                if (flags.negative) any_negative.store(true, std::memory_order_relaxed);
                if (flags.too_large) any_too_large.store(true, std::memory_order_relaxed);
                return;
            }
            if (s.bad.empty()) {
                if (value_fn != nullptr) value_fn(c, o_begin, o_end);
                return;
            }
            any_bad.store(true, std::memory_order_relaxed);
            std::int64_t from = o_begin;
            for (std::size_t i = 0; i < s.bad.size(); ++i) {
                const std::int64_t o = s.bad[i];
                if (value_fn != nullptr && o > from) value_fn(c, from, o);
                canonicalize(o, s);
                from = o + 1;
            }
            if (value_fn != nullptr && from < o_end) value_fn(c, from, o_end);
        };

        if (on_team) {
            ExecutionPolicy team = pol;
#if defined(ACTIONET_OPENMP_RUNTIME_LLVM) || defined(ACTIONET_OPENMP_RUNTIME_INTEL)
            if (pol.min_parallel_work == 0) {
                const std::int64_t work = (nnz + n_slices) * units / 8;
                team.n_threads = static_cast<int>(std::min<std::int64_t>(resolved, std::max<std::int64_t>(1, work / kWorkPerThread)));
            }
#endif
            parallel_for_safe(0, static_cast<std::ptrdiff_t>(n_tasks), team, Schedule::Dynamic(1),
                              [&](std::ptrdiff_t t) { run_task(static_cast<std::int64_t>(t)); });
        } else {
            for (std::int64_t t = 0; t < n_tasks; ++t) run_task(t);
        }

        // A negative index wins over one that is too large, whichever task found its own first.
        if (any_negative.load(std::memory_order_relaxed)) {
            throw std::runtime_error("Sparse indices contain a negative value");
        }
        if (any_too_large.load(std::memory_order_relaxed)) {
            throw std::runtime_error("Sparse index exceeds minor-axis bounds");
        }

        std::int64_t decoded_nnz = nnz;
        if (!shrunk.empty()) {
            auto* values = with_values ? static_cast<unsigned char*>(value_buffer.data()) : nullptr;
            decoded_nnz = index_t == DType::I32
                              ? compact<std::int32_t>(c.indptr_local, c.indices, values, value_bytes, n_slices, nnz, shrunk)
                              : compact<std::int64_t>(c.indptr_local, c.indices, values, value_bytes, n_slices, nnz, shrunk);
        }
        if (index_t == DType::I32) {
            reinterpret_cast<std::int32_t*>(c.indptr_local)[n_slices] = static_cast<std::int32_t>(decoded_nnz);
        } else {
            reinterpret_cast<std::int64_t*>(c.indptr_local)[n_slices] = decoded_nnz;
        }

        SparseView view;
        view.fmt = spec.fmt;
        view.rows = c.csr ? n_slices : static_cast<std::int64_t>(spec.n_inner);
        view.cols = c.csr ? static_cast<std::int64_t>(spec.n_inner) : n_slices;
        view.nnz = decoded_nnz;
        view.indptr = indptr_buffer.data();
        view.indptr_t = index_t;
        view.indices = index_buffer.data();
        view.index_t = index_t;
        view.values = with_values ? value_buffer.data() : nullptr;
        view.value_t = with_values ? value_t : DType::F64;
        view.canonical = true;
        BlockAccess::publish(out, range, view, any_bad.load(std::memory_order_relaxed));
    }

} // namespace actionet::backed::detail
