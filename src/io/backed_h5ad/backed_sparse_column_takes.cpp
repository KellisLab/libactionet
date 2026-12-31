// The column takes of BackedSparseMatrixOperator.
//
// As in backed_sparse_matrix_operator.cpp, every read goes through reader_ and no
// code here holds an H5Guard. The one parallel region of this file is the index
// scan (scan_rows_): the calling thread or, with GNU OpenMP, the operator's whole team.

#include "io/backed_h5ad/backed_sparse_matrix_operator.hpp"

#include "_h5_utils.hpp"
#include "block_decode.hpp"
#include "block_stream.hpp"
#include "chunk_reader.hpp"

#include "core/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <omp.h>

namespace {
    using actionet::detail::h5::check_h5;
    using actionet::backed::Block;
    using actionet::backed::BlockContent;
    using actionet::backed::DecodedBlock;
    using actionet::backed::detail::Clock;
    using actionet::backed::detail::RawType;
    using actionet::backed::detail::seconds_between;

    // A column take reads the values it found by points or with one read of the whole block.
    //
    // Contiguous `data`: points cost one read of a data sieve buffer (kOperatorSieveBytes,
    // 4 KiB) per touched buffer. With the file in the page cache that wins up to about 50% of
    // the buffers; from a disk, 5% of them already take twice as long as the block, since the
    // reads are scattered. So points are for sparse hits only.
    //
    // Chunked `data` with chunks that fit HDF5's chunk cache: HDF5 reads (and decompresses)
    // whole chunks either way, so points save the chunks without a match, from a disk too. What
    // limits them is the cost of a point, about that of reading 100 values. Measured at 50% of the
    // chunks and up to 1 point per 256 values: 0.3-0.7 of the time of the block in the page
    // cache, 0.4-0.9 from a disk. Larger chunks are not cached, and an uncompressed one is
    // then read point by point: they get the rule for contiguous data.
    constexpr double kPointReadMaxUnitFraction = 0.05;
    constexpr double kPointReadMaxChunkFraction = 0.5;
    constexpr std::uint64_t kPointReadMinValuesPerPoint = 256;
    constexpr std::uint64_t kChunkCacheBytes = std::uint64_t{1} << 20;  // HDF5's default; 8 MiB from 2.0 on
    constexpr arma::uword kDirectSelectedRowLimit = 4096;
    // Entries below which the index scan of a column take runs on the calling
    // thread (the kernels' threshold), and entries per thread of the scan
    // with LLVM and Intel OpenMP.
    constexpr unsigned long long kMinParallelScan = 32768;
    [[maybe_unused]] constexpr unsigned long long kScanEntriesPerThread = 16384;
} // namespace

namespace actionet {
    // ---- takeColumns implementations ------------------------------------------------
    //
    // A take of a CSR file goes over the planned blocks, or over single rows when few rows are
    // selected. Each step is
    //
    //   scan     the indices of the step, for the entries of the selected rows and columns;
    //   read     the values of those entries: by points, or with one read of the whole step;
    //   scatter  the entries to the dense or to the sparse output.
    //
    // A block that is in memory already (resident store, or the buffers) is scanned there and
    // nothing is read. So is a block that is not canonical, once it is decoded: its duplicates
    // are summed before the transform.
    //
    // A take of a CSC file reads each requested column as a block of one slice.

    namespace {
        constexpr arma::uword kNoIndex = std::numeric_limits<arma::uword>::max();

        // Where the requested rows or columns go: for each source index the output positions
        // that asked for it, in request order. A repeated index has several.
        class OutputSlots {
        public:
            OutputSlots() = default;
            OutputSlots(arma::uword n_source, const arma::uvec& request)
                : first_(static_cast<std::size_t>(n_source), kNoIndex), next_(request.n_elem, kNoIndex) {
                for (arma::uword i = request.n_elem; i-- > 0;) {
                    arma::uword& first = first_[static_cast<std::size_t>(request(i))];
                    next_[static_cast<std::size_t>(i)] = first;
                    first = i;
                }
            }

            const arma::uword* first() const noexcept { return first_.data(); }
            bool contains(arma::uword source) const noexcept { return first_[static_cast<std::size_t>(source)] != kNoIndex; }

            // f(position) for `slot`, the first output position of a source index, and its repeats.
            template <class F>
            void for_each_from(arma::uword slot, F&& f) const {
                for (; slot != kNoIndex; slot = next_[static_cast<std::size_t>(slot)]) f(slot);
            }

        private:
            std::vector<arma::uword> first_;
            std::vector<arma::uword> next_;
        };

        // f(p) with the raw array `data` as a typed pointer.
        template <class F>
        void with_raw_array(RawType type, const void* data, F&& f) {
            switch (type) {
                case RawType::I8: return f(static_cast<const std::int8_t*>(data));
                case RawType::U8: return f(static_cast<const std::uint8_t*>(data));
                case RawType::I16: return f(static_cast<const std::int16_t*>(data));
                case RawType::U16: return f(static_cast<const std::uint16_t*>(data));
                case RawType::I32: return f(static_cast<const std::int32_t*>(data));
                case RawType::U32: return f(static_cast<const std::uint32_t*>(data));
                case RawType::I64: return f(static_cast<const std::int64_t*>(data));
                case RawType::U64: return f(static_cast<const std::uint64_t*>(data));
                case RawType::F32: return f(static_cast<const float*>(data));
                case RawType::F64: return f(static_cast<const double*>(data));
            }
        }

        // The state of the stored rows that a scan went over; the largest one counts.
        enum class RowState : int { Canonical = 0, NotCanonical = 1, InvalidIndex = 2 };

        // Whether the indices [begin, end) of a row increase and lie in [0, n_inner).
        template <class Index>
        RowState check_row(const Index* begin, const Index* end, std::uint64_t n_inner) {
            if (begin == end) return RowState::Canonical;
            const auto valid = [n_inner](Index v) {
                if constexpr (std::is_signed_v<Index>) {
                    if (v < 0) return false;
                }
                return static_cast<std::uint64_t>(v) < n_inner;
            };
            // A sum of comparisons is vectorized, an OR is not; 32 bits cannot wrap within a run.
            constexpr std::ptrdiff_t run = std::ptrdiff_t{1} << 20;
            bool increasing = true;
            for (const Index* p = begin + 1; p < end && increasing;) {
                const Index* const stop = p + std::min<std::ptrdiff_t>(run, end - p);
                std::uint32_t breaks = 0;
                for (; p < stop; ++p) breaks += !(p[-1] < p[0]);
                increasing = breaks == 0;
            }
            // Increasing: the first and the last index bound the others.
            if (increasing) return valid(*begin) && valid(end[-1]) ? RowState::Canonical : RowState::InvalidIndex;
            return std::all_of(begin, end, valid) ? RowState::NotCanonical : RowState::InvalidIndex;
        }

        // The entries of a sparse result, collected step by step, then sorted by counting into
        // CSC order. Zeros are dropped. The entries are kept in parts, so that collecting never
        // copies them and finish() can free them as it goes.
        class SparseEntries {
        public:
            explicit SparseEntries(arma::uword n_cols) : col_ends_(static_cast<std::size_t>(n_cols) + 1, 0) {}

            void add(arma::uword row, arma::uword col, double value) {
                if (value == 0.0) return;
                if (parts_.empty() || parts_.back().size() == kPartEntries) parts_.emplace_back();
                parts_.back().push_back(Entry{row, col, value});
                ++col_ends_[static_cast<std::size_t>(col) + 1];
            }

            // `rows_in_order`: the entries of each column were added by increasing row.
            arma::sp_mat finish(arma::uword n_rows, bool rows_in_order) {
                const auto n_cols = static_cast<arma::uword>(col_ends_.size() - 1);
                arma::sp_mat out(n_rows, n_cols);
                if (parts_.empty()) return out;
                std::partial_sum(col_ends_.begin(), col_ends_.end(), col_ends_.begin());
                out.mem_resize(col_ends_.back());
                arma::uword* const col_ptrs = arma::access::rwp(out.col_ptrs);
                arma::uword* const rows = arma::access::rwp(out.row_indices);
                double* const values = arma::access::rwp(out.values);
                std::copy(col_ends_.begin(), col_ends_.end(), col_ptrs);
                // col_ends_[c] is now where the next entry of column c goes.
                for (std::vector<Entry>& part : parts_) {
                    for (const Entry& e : part) {
                        const arma::uword at = col_ends_[static_cast<std::size_t>(e.col)]++;
                        rows[at] = e.row;
                        values[at] = e.value;
                    }
                    std::vector<Entry>().swap(part);
                }
                parts_.clear();
                if (!rows_in_order) sort_rows(n_cols, col_ptrs, rows, values);
                return out;
            }

        private:
            struct Entry {
                arma::uword row;
                arma::uword col;
                double value;
            };
            static constexpr std::size_t kPartEntries = std::size_t{1} << 20;

            static void sort_rows(arma::uword n_cols, const arma::uword* col_ptrs, arma::uword* rows, double* values) {
                std::vector<std::pair<arma::uword, double>> column;
                for (arma::uword c = 0; c < n_cols; ++c) {
                    const arma::uword begin = col_ptrs[c];
                    const arma::uword n = col_ptrs[c + 1] - begin;
                    if (std::is_sorted(rows + begin, rows + begin + n)) continue;
                    column.resize(static_cast<std::size_t>(n));
                    for (arma::uword i = 0; i < n; ++i) column[i] = {rows[begin + i], values[begin + i]};
                    // A row occurs once per column: the order is unique.
                    std::sort(column.begin(), column.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                    for (arma::uword i = 0; i < n; ++i) std::tie(rows[begin + i], values[begin + i]) = column[i];
                }
            }

            std::vector<std::vector<Entry>> parts_;
            std::vector<arma::uword> col_ends_;
        };
    } // namespace

    // One take of a CSR file: what is requested, and the entries of the current step.
    struct BackedSparseMatrixOperator::ColumnTake {
        struct Match {
            std::uint64_t position;  // counted from the first entry of the scanned array
            arma::uword row;         // of the matrix
            arma::uword slot;        // the first output column of the entry's column
        };

        OutputSlots cols;
        // The rows: all, or by `rows`, or (few rows) `order`, the output rows sorted by the
        // matrix row they ask for; the current step then is the row of order[run_begin, run_end).
        enum class Rows { All, Mapped, Single };
        Rows mode = Rows::All;
        OutputSlots rows;
        std::vector<arma::uword> order;
        std::size_t run_begin = 0;
        std::size_t run_end = 0;
        // Sparse output: a resident operator keeps the blocks this take goes over.
        bool fill_store = false;
        // Dense output: an invalid index has a message of its own, not that of the decode.
        bool scan_reports_invalid = false;

        // The entries of the current step in row order, and their transformed values.
        std::vector<Match> matches;
        std::vector<double> values;
        // Scratch, reused from step to step.
        std::vector<std::vector<Match>> found;
        std::vector<hsize_t> points;
        std::vector<double> point_values;

        bool selects(arma::uword row) const noexcept { return mode != Rows::Mapped || rows.contains(row); }

        // f(output row, output column, value) for every entry of the step and every place it goes to.
        template <class F>
        void for_each_target(F&& f) const {
            const auto entry = [&](arma::uword out_row, const Match& m, double v) {
                cols.for_each_from(m.slot, [&](arma::uword out_col) { f(out_row, out_col, v); });
            };
            for (std::size_t i = 0; i < matches.size(); ++i) {
                const Match& m = matches[i];
                const double v = values[i];
                switch (mode) {
                    case Rows::All: entry(m.row, m, v); break;
                    case Rows::Mapped:
                        rows.for_each_from(rows.first()[m.row], [&](arma::uword out_row) { entry(out_row, m, v); });
                        break;
                    case Rows::Single:
                        for (std::size_t k = run_begin; k < run_end; ++k) entry(order[k], m, v);
                        break;
                }
            }
        }
    };

    // Rows [row_begin, row_end) of an array of stored or decoded indices into take.matches.
    // `offset(r)` is the position of the first entry of row r in `indices`. With `Check`, the
    // indices come from the file: unless the result is Canonical, the matches are not complete.
    template <bool Check, class Index, class Offset>
    int BackedSparseMatrixOperator::scan_rows_(ColumnTake& take, arma::uword row_begin, arma::uword row_end,
                                               const Index* indices, const Offset& offset) const {
        using Match = ColumnTake::Match;
        take.matches.clear();
        const std::uint64_t n_entries = offset(row_end) - offset(row_begin);
        // One thread below kMinParallelScan entries, else the whole team (GNU OpenMP; LLVM and
        // Intel: a thread per kScanEntriesPerThread entries). Static chunks of rows in thread
        // order, so the matches, joined in thread order, are in row order for every team size.
        ExecutionPolicy pol = execution_policy();
        if (n_entries < kMinParallelScan || row_end - row_begin < 2) {
            pol.n_threads = 1;
        }
#if defined(ACTIONET_OPENMP_RUNTIME_LLVM) || defined(ACTIONET_OPENMP_RUNTIME_INTEL)
        else {
            pol.n_threads = pol.resolved_threads(static_cast<std::int64_t>(
                std::min<std::uint64_t>(row_end - row_begin, n_entries / kScanEntriesPerThread)));
        }
#endif
        const int threads = pol.resolved_threads();
        if (take.found.size() < static_cast<std::size_t>(threads)) take.found.resize(static_cast<std::size_t>(threads));
        for (auto& found : take.found) found.clear();
        std::atomic<int> state{static_cast<int>(RowState::Canonical)};
        const arma::uword* const slot_of = take.cols.first();
        const auto n_inner = static_cast<std::uint64_t>(n_var_);

        ParallelGuard guard(pol);
        #pragma omp parallel num_threads(threads)
        {
            ParallelGuard::Worker worker(guard);
            // Moved here and back: the vectors' own fields share cache lines.
            std::vector<Match> found = std::move(take.found[static_cast<std::size_t>(omp_get_thread_num())]);
            RowState worst = RowState::Canonical;

            #pragma omp for nowait schedule(static)
            for (arma::sword rs = static_cast<arma::sword>(row_begin); rs < static_cast<arma::sword>(row_end); ++rs) {
                worker.run([&] {
                    const auto r = static_cast<arma::uword>(rs);
                    if (!take.selects(r)) return;
                    const auto begin = static_cast<std::uint64_t>(offset(r));
                    const auto end = static_cast<std::uint64_t>(offset(r + 1));
                    if constexpr (Check) {
                        const RowState row = check_row(indices + begin, indices + end, n_inner);
                        worst = std::max(worst, row);
                        if (row != RowState::Canonical) return;
                    }
                    for (std::uint64_t p = begin; p < end; ++p) {
                        const arma::uword slot = slot_of[static_cast<std::size_t>(indices[p])];
                        if (slot != kNoIndex) found.push_back(Match{p, r, slot});
                    }
                });
            }
            take.found[static_cast<std::size_t>(omp_get_thread_num())] = std::move(found);
            int seen = state.load(std::memory_order_relaxed);
            while (seen < static_cast<int>(worst) &&
                   !state.compare_exchange_weak(seen, static_cast<int>(worst), std::memory_order_relaxed)) {}
            worker.finish();
        }
        guard.rethrow();

        if (threads == 1) {
            take.matches.swap(take.found.front());
        } else {
            std::size_t total = 0;
            for (const auto& found : take.found) total += found.size();
            take.matches.reserve(total);
            for (const auto& found : take.found) take.matches.insert(take.matches.end(), found.begin(), found.end());
        }
        return state.load(std::memory_order_relaxed);
    }

    // take.values[i] = value_of(take.matches[i]), on the team if there are many.
    template <class ValueOf>
    void BackedSparseMatrixOperator::set_take_values_(ColumnTake& take, const ValueOf& value_of) const {
        const auto n = static_cast<std::int64_t>(take.matches.size());
        take.values.resize(take.matches.size());
        const auto run = [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                const auto at = static_cast<std::size_t>(i);
                take.values[at] = value_of(at, take.matches[at]);
            }
        };
        // The decode's cost of a value: 24 eighths of a multiply-add for a logarithm, else 4.
        const ExecutionPolicy pol = execution_policy();
        if (pol.resolved_threads() <= 1 || n < backed::detail::decode_min_parallel_nnz(apply_log1p_ ? 24 : 4, pol)) {
            run(0, n);
            return;
        }
        constexpr std::int64_t task = 4096;
        parallel_for_safe(0, static_cast<std::ptrdiff_t>((n + task - 1) / task), pol, Schedule::Static(),
                          [&](std::ptrdiff_t t) { run(t * task, std::min(n, (t + 1) * task)); });
    }

    // Scan and read of a step whose rows are in a decoded block.
    void BackedSparseMatrixOperator::take_from_block_(ColumnTake& take, const DecodedBlock& block, const Block& range) const {
        const std::uint64_t outer = block.outer_begin();
        backed::visit_typed(block.view(), [&](const auto* indptr, const auto* indices, const auto* values) {
            scan_rows_<false>(take, range.outer_begin, range.outer_end, indices,
                              [indptr, outer](arma::uword r) { return static_cast<std::uint64_t>(indptr[r - outer]); });
            // The transform is applied already.
            set_take_values_(take, [values](std::size_t, const ColumnTake::Match& m) {
                return static_cast<double>(values[m.position]);
            });
        });
    }

    // Scan and read of a step from the file. Returns the RowState of the scan; the values are
    // read if it is Canonical.
    int BackedSparseMatrixOperator::take_from_file_(ColumnTake& take, const Block& range) const {
        BlockStream& s = *stream_;
        // The reads use the buffers of the block source, so a block in them is gone.
        backed::detail::recycle_buffers(s.block, s.raw);
        read_raw_(s.raw, range, BlockContent::Indices, kNoSlot, nullptr);
        ++profile_.blocks_loaded;
        ++profile_.blocks_read;
        profile_.nnz_read += range.nnz();
        profile_.bytes_read += range.nnz() * backed::detail::raw_size(s.raw.index_type);

        int state = static_cast<int>(RowState::Canonical);
        with_raw_array(s.raw.index_type, s.raw.indices.data(), [&](const auto* indices) {
            using Index = std::remove_const_t<std::remove_pointer_t<decltype(indices)>>;
            if constexpr (std::is_integral_v<Index>) {
                state = scan_rows_<true>(take, range.outer_begin, range.outer_end, indices,
                                         [this, &range](arma::uword r) { return indptr_[r] - range.nnz_begin; });
            }
        });
        if (state == static_cast<int>(RowState::Canonical) && !take.matches.empty()) read_take_values_(take, range);
        return state;
    }

    // The values of take.matches, whose positions count from range.nnz_begin.
    void BackedSparseMatrixOperator::read_take_values_(ColumnTake& take, const Block& range) const {
        BlockStream& s = *stream_;
        // How many read units of `data` hold a match, and how many the range has.
        const std::uint64_t unit = reader_->data_io_block_elements();
        std::uint64_t touched = 0;
        std::uint64_t previous = std::numeric_limits<std::uint64_t>::max();
        for (const ColumnTake::Match& m : take.matches) {
            const std::uint64_t at = (range.nnz_begin + m.position) / unit;
            touched += at != previous ? 1 : 0;
            previous = at;
        }
        const std::uint64_t units = (range.nnz_end - 1) / unit - range.nnz_begin / unit + 1;
        const auto at_most = [touched, units](double fraction) {
            return static_cast<double>(touched) <= fraction * static_cast<double>(units);
        };
        const H5D_layout_t layout = reader_->data_layout();
        const bool whole_chunks = layout == H5D_CHUNKED && unit <= kChunkCacheBytes / reader_->data_item_size();
        const bool by_points =
            layout != H5D_COMPACT &&
            (at_most(kPointReadMaxUnitFraction) ||
             (whole_chunks && at_most(kPointReadMaxChunkFraction) &&
              take.matches.size() <= range.nnz() / kPointReadMinValuesPerPoint));
        const std::size_t width = backed::detail::raw_size(s.value_type);
        ++profile_.value_reads;

        if (by_points) {
            take.points.resize(take.matches.size());
            for (std::size_t i = 0; i < take.matches.size(); ++i) {
                take.points[i] = static_cast<hsize_t>(range.nnz_begin + take.matches[i].position);
            }
            const auto t0 = Clock::now();
            reader_->read_data_points_double(take.points, take.point_values);
            profile_.read_seconds += seconds_between(t0, Clock::now());
            profile_.bytes_read += take.matches.size() * width;
            set_take_values_(take, [&](std::size_t i, const ColumnTake::Match& m) {
                return transform_value_(m.row, take.point_values[i]);
            });
            return;
        }

        // The whole range, at the width of the file, into the raw buffer of the block source.
        const std::uint64_t entries = std::max<std::uint64_t>(range.nnz(), s.resident ? 0 : s.reserve_nnz);
        backed::detail::reserve_buffer(s.raw.values, static_cast<std::size_t>(entries) * width);
        const auto t0 = Clock::now();
        reader_->read_block(range.nnz_begin, range.nnz(), nullptr, s.raw.values.data(), s.values_as_double);
        profile_.read_seconds += seconds_between(t0, Clock::now());
        profile_.bytes_read += range.nnz() * width;
        with_raw_array(s.value_type, s.raw.values.data(), [&](const auto* values) {
            set_take_values_(take, [&](std::size_t, const ColumnTake::Match& m) {
                return transform_value_(m.row, static_cast<double>(values[m.position]));
            });
        });
    }

    std::size_t BackedSparseMatrixOperator::block_in_memory_(std::uint64_t outer) const noexcept {
        const BlockStream& s = *stream_;
        const auto it = std::upper_bound(blocks_.begin(), blocks_.end(), outer,
                                         [](std::uint64_t value, const Block& block) { return value < block.outer_end; });
        if (it == blocks_.end()) return kNoSlot;
        const auto slot = static_cast<std::size_t>(it - blocks_.begin());
        const bool kept = s.resident && slot < s.kept.size() && s.kept[slot].valid() && s.kept[slot].has_values();
        const bool in_buffers = s.block.valid() && s.block.has_values() && s.block.outer_begin() == it->outer_begin &&
                                s.block.outer_end() == it->outer_end;
        // A resident operator keeps its planned blocks in the store only.
        return kept || (in_buffers && !s.resident) ? slot : kNoSlot;
    }

    // The entries of `range` that `take` asks for, whichever way they are read.
    void BackedSparseMatrixOperator::take_step_(ColumnTake& take, const Block& range, std::size_t slot) const {
        take.matches.clear();
        if (range.nnz() == 0) return;
        const std::size_t loaded = block_in_memory_(range.outer_begin);
        if (loaded != kNoSlot) {
            take_from_block_(take, load_block_(blocks_[loaded], BlockContent::Values, loaded), range);
            return;
        }
        if (take.fill_store && stream_->resident && slot != kNoSlot) {
            take_from_block_(take, load_block_(range, BlockContent::Values, slot), range);
            return;
        }
        const auto state = static_cast<RowState>(take_from_file_(take, range));
        if (state == RowState::Canonical) return;
        check_h5(state != RowState::InvalidIndex || !take.scan_reports_invalid,
                 "Sparse column index is negative or exceeds matrix shape");
        // Duplicates are summed before the transform, and an invalid index is reported, by the decode.
        take_from_block_(take, load_block_(range, BlockContent::Values, slot), range);
    }

    template <class Scatter>
    void BackedSparseMatrixOperator::take_columns_csr_(ColumnTake& take, const arma::uvec& row_indices,
                                                       const Scatter& scatter) const {
        using Rows = ColumnTake::Rows;
        if (row_indices.n_elem > 0 && row_indices.n_elem <= kDirectSelectedRowLimit) {
            // Few rows: read each distinct one on its own instead of scanning the file.
            take.mode = Rows::Single;
            take.order.resize(static_cast<std::size_t>(row_indices.n_elem));
            std::iota(take.order.begin(), take.order.end(), arma::uword{0});
            std::stable_sort(take.order.begin(), take.order.end(),
                             [&](arma::uword a, arma::uword b) { return row_indices(a) < row_indices(b); });
            for (take.run_begin = 0; take.run_begin < take.order.size(); take.run_begin = take.run_end) {
                const arma::uword row = row_indices(take.order[take.run_begin]);
                take.run_end = take.run_begin + 1;
                while (take.run_end < take.order.size() && row_indices(take.order[take.run_end]) == row) ++take.run_end;
                cancellation_point();
                take_step_(take, Block{row, row + 1, indptr_[row], indptr_[row + 1]}, kNoSlot);
                scatter(take);
            }
            return;
        }
        if (!row_indices.is_empty()) {
            take.mode = Rows::Mapped;
            take.rows = OutputSlots(n_obs_, row_indices);
        }
        for (std::size_t slot = 0; slot < blocks_.size(); ++slot) {
            cancellation_point();
            take_step_(take, blocks_[slot], slot);
            scatter(take);
        }
    }

    // CSC: each requested column is a block of one slice, read once however often it is requested.
    // The entries of a column come by increasing row.
    template <class Scatter>
    void BackedSparseMatrixOperator::take_columns_csc_(const arma::uvec& col_indices, const arma::uvec& row_indices,
                                                       const Scatter& scatter) const {
        const bool all_rows = row_indices.is_empty();
        const OutputSlots cols(n_var_, col_indices);
        const OutputSlots rows = all_rows ? OutputSlots() : OutputSlots(n_obs_, row_indices);
        for (arma::uword c = 0; c < n_var_; ++c) {
            const Block column{c, c + 1, indptr_[c], indptr_[c + 1]};
            if (!cols.contains(c) || column.nnz() == 0) continue;

            cancellation_point();
            const DecodedBlock& block = load_block_(column, BlockContent::Values);
            const std::int64_t nnz = block.view().nnz;
            backed::visit_typed(block.view(), [&](const auto*, const auto* indices, const auto* values) {
                cols.for_each_from(cols.first()[c], [&](arma::uword out_col) {
                    for (std::int64_t p = 0; p < nnz; ++p) {
                        const auto row = static_cast<arma::uword>(indices[p]);
                        const auto v = static_cast<double>(values[p]);
                        if (all_rows) {
                            scatter(row, out_col, v);
                        } else {
                            rows.for_each_from(rows.first()[row], [&](arma::uword out_row) { scatter(out_row, out_col, v); });
                        }
                    }
                });
            });
        }
    }

    void BackedSparseMatrixOperator::check_take_(const char* method, const arma::uvec& col_indices,
                                                 const arma::uvec& row_indices) const {
        ensure_open_(method);
        const auto check = [method](const arma::uvec& indices, arma::uword n, const char* axis) {
            if (!indices.is_empty() && indices.max() >= n) {
                throw std::out_of_range(std::string("BackedSparseMatrixOperator::") + method + " " + axis +
                                        " index out of range");
            }
        };
        check(col_indices, n_var_, "column");
        check(row_indices, n_obs_, "row");
    }

    arma::mat BackedSparseMatrixOperator::takeColumnsDense(const arma::uvec& col_indices,
                                                           const arma::uvec& row_indices) const {
        check_take_("takeColumnsDense", col_indices, row_indices);
        arma::mat out(row_indices.is_empty() ? n_obs_ : row_indices.n_elem, col_indices.n_elem, arma::fill::zeros);
        if (out.is_empty()) return out;
        const auto put = [&](arma::uword row, arma::uword col, double v) { out.at(row, col) = v; };
        if (is_csr_) {
            ColumnTake take;
            take.cols = OutputSlots(n_var_, col_indices);
            take.scan_reports_invalid = true;
            take_columns_csr_(take, row_indices, [&](const ColumnTake& step) { step.for_each_target(put); });
        } else {
            take_columns_csc_(col_indices, row_indices, put);
        }
        return out;
    }

    arma::sp_mat BackedSparseMatrixOperator::takeColumnsSparse(const arma::uvec& col_indices,
                                                               const arma::uvec& row_indices) const {
        check_take_("takeColumnsSparse", col_indices, row_indices);
        const bool all_rows = row_indices.is_empty();
        SparseEntries entries(col_indices.n_elem);
        const auto put = [&](arma::uword row, arma::uword col, double v) { entries.add(row, col, v); };
        if (is_csr_) {
            ColumnTake take;
            take.cols = OutputSlots(n_var_, col_indices);
            take.fill_store = true;
            take_columns_csr_(take, row_indices, [&](const ColumnTake& step) { step.for_each_target(put); });
        } else {
            take_columns_csc_(col_indices, row_indices, put);
        }
        return entries.finish(all_rows ? n_obs_ : row_indices.n_elem, all_rows);
    }

} // namespace actionet
