#include "matrix_io_parts.hpp"

#include <initializer_list>
#include <numeric>

namespace actionet::detail::h5ad_io {

namespace {

bool strictly_increasing(const std::vector<std::uint64_t>& values) {
    for (std::size_t i = 1; i < values.size(); ++i) {
        if (values[i] <= values[i - 1]) {
            return false;
        }
    }
    return true;
}

bool is_identity(const std::vector<std::uint64_t>& selection, std::uint64_t size) {
    if (selection.size() != static_cast<std::size_t>(size)) {
        return false;
    }
    for (std::size_t i = 0; i < selection.size(); ++i) {
        if (selection[i] != i) {
            return false;
        }
    }
    return true;
}

// The transfers work on slices: rows of a CSR or dense matrix, columns of a CSC matrix.
// Positions and lengths below are in values, or in rows of a dense matrix.

// A range of the source that is read at once.
struct ReadSpan {
    std::uint64_t major_start = 0;
    std::uint64_t major_end = 0;
    std::uint64_t start = 0;
    std::uint64_t stop = 0;
    std::uint64_t slices = 0;     // selected ones, each counted once
    std::uint64_t at = 0;         // length of the spans before it
    std::size_t order_begin = 0;  // its slices, with repeats, in SliceBatch::file_order
    std::size_t order_end = 0;
};

// The slices [begin, end) of a selection, in its order, and where they are in the spans.
struct SliceBatch {
    std::size_t begin = 0;
    std::size_t end = 0;
    std::vector<std::uint64_t> offsets;  // of the slices, if they were packed whole; one more than slices
    std::vector<std::uint64_t> from;     // of each slice in the spans, one after the other
    std::vector<ReadSpan> spans;         // ascending and disjoint
    std::uint64_t read = 0;              // length of all spans
    std::vector<std::pair<std::uint64_t, std::size_t>> file_order;  // (slice, its number in the batch)
};

// Cuts a selection into batches and plans their reads: every slice once, in file order.
struct ReadPlanner {
    const std::vector<std::uint64_t>& indptr;
    const std::vector<std::uint64_t>& selection;
    std::uint64_t max_span;             // only a single slice may be longer
    std::uint64_t max_read;             // the same for all spans of a batch
    std::size_t max_slices;             // of a batch
    std::uint64_t max_gap;              // costs as much to read as one more read call
    std::vector<std::uint64_t> chunks;  // lengths of chunks that HDF5 loads as a whole

    // Whether to read what is between two slices instead of reading them apart.
    bool joins(std::uint64_t stop, std::uint64_t start) const {
        return start - stop <= max_gap ||
               std::any_of(chunks.begin(), chunks.end(), [&](std::uint64_t chunk) {
                   return (stop - 1) / chunk == start / chunk;
               });
    }

    // The batch that starts at `begin`: as many slices as can be read together and hold at
    // most `most` values, and at least one.
    void plan(std::size_t begin, std::uint64_t most, SliceBatch& batch) const {
        batch.begin = begin;
        batch.offsets.assign(1, 0);
        batch.file_order.clear();
        // What the spans below take: the selected values and, while the selection ascends,
        // the gaps to join. The gaps of any other selection are not known yet; they get the
        // room that is left.
        std::uint64_t selected = 0;
        std::uint64_t gaps = 0;
        std::uint64_t last_start = 0;
        std::uint64_t last_stop = 0;
        bool ascending = true;
        std::size_t end = begin;
        for (; end < selection.size() && end - begin < max_slices; ++end) {
            const std::uint64_t start = indptr[selection[end]];
            const std::uint64_t stop = indptr[selection[end] + 1];
            const std::uint64_t length = stop - start;
            if (length > 0) {
                const bool first = selected == 0;
                const bool repeated = !first && start == last_start;
                ascending = ascending && (first || start >= last_start);
                if (!ascending) gaps = 0;
                const std::uint64_t added = repeated ? 0 : length;
                std::uint64_t gap = 0;
                if (ascending && !first && !repeated && joins(last_stop, start)) {
                    gap = start - last_stop;
                }
                if (selected + added + gaps + gap > max_read) gap = 0;
                if (!first && ((added > 0 && selected + added + gaps > max_read) ||
                               batch.offsets.back() + length > most)) {
                    break;
                }
                selected += added;
                gaps += gap;
                last_start = start;
                last_stop = stop;
            }
            batch.offsets.push_back(batch.offsets.back() + length);
            batch.file_order.emplace_back(selection[end], end - begin);
        }
        batch.end = end;

        if (!std::is_sorted(batch.file_order.begin(), batch.file_order.end())) {
            std::sort(batch.file_order.begin(), batch.file_order.end());
        }
        selected = 0;
        for (std::size_t i = 0; i < batch.file_order.size(); ++i) {
            const std::uint64_t major = batch.file_order[i].first;
            if (i == 0 || major != batch.file_order[i - 1].first) {
                selected += indptr[major + 1] - indptr[major];
            }
        }
        std::uint64_t spare = max_read > selected ? max_read - selected : 0;
        batch.from.assign(end - begin, 0);
        batch.spans.clear();
        batch.read = 0;
        for (std::size_t i = 0; i < batch.file_order.size(); ++i) {
            const auto& [major, position] = batch.file_order[i];
            const std::uint64_t start = indptr[major];
            const std::uint64_t stop = indptr[major + 1];
            if (start == stop) {
                continue;
            }
            const bool repeated = !batch.spans.empty() && batch.spans.back().major_end == major + 1;
            if (!repeated) {
                bool joined = false;
                if (!batch.spans.empty()) {
                    const ReadSpan& last = batch.spans.back();
                    const std::uint64_t gap = start - last.stop;
                    joined = stop - last.start <= max_span && gap <= spare && joins(last.stop, start);
                    if (joined) spare -= gap;
                }
                if (!joined) {
                    batch.spans.push_back({major, major, start, start, 0, batch.read, i, i});
                }
                ReadSpan& span = batch.spans.back();
                batch.read += stop - span.stop;
                span.major_end = major + 1;
                span.stop = stop;
                ++span.slices;
            }
            ReadSpan& span = batch.spans.back();
            span.order_end = i + 1;
            batch.from[position] = span.at + (start - span.start);
        }
    }
};

// The hints of a transfer: asks the system for the spans of a batch and then for those of the
// batch after it, at most about `window` bytes ahead of the reads. A batch of scattered rows can
// touch most of a chunked file, which must not fill the page cache.
class SpanHints {
public:
    SpanHints(std::vector<ReadHints> hints, std::uint64_t window) : hints_(std::move(hints)), window_(window) {}

    // Call when `batch` is planned. `most` is the largest limit of a batch (ReadPlanner::plan):
    // the next one can turn out shorter than it is planned here.
    void start(const ReadPlanner& planner, const SliceBatch& batch, std::uint64_t most) {
        active_ = std::any_of(hints_.begin(), hints_.end(), [](const ReadHints& each) { return each.active(); });
        if (!active_) return;
        const bool as_planned = batch.begin > 0 && batch.begin == next_.begin && batch.end == next_.end;
        const bool all_asked = as_planned && asked_.size() == batch_spans_ + next_.spans.size();
        batch_spans_ = batch.spans.size();
        asked_.assign(all_asked ? batch_spans_ : 0, 0);
        ahead_ = 0;
        reading_ = 0;
        if (batch.end < planner.selection.size()) {
            planner.plan(batch.end, most, next_);
        } else {
            next_.spans.clear();
        }
    }

    // Call before each span of the batch is read, in their order.
    void before_read(const SliceBatch& batch) {
        if (!active_) return;
        if (reading_ > 0) ahead_ -= asked_[reading_ - 1];
        ++reading_;
        while (asked_.size() < batch_spans_ + next_.spans.size() && (ahead_ < window_ || asked_.size() < reading_)) {
            const std::size_t i = asked_.size();
            const ReadSpan& span = i < batch_spans_ ? batch.spans[i] : next_.spans[i - batch_spans_];
            std::uint64_t bytes = 0;
            for (ReadHints& each : hints_) bytes += each.will_read(span.start, span.stop - span.start);
            asked_.push_back(bytes);
            ahead_ += bytes;
        }
    }

private:
    std::vector<ReadHints> hints_;  // of the datasets that are read
    std::uint64_t window_;
    bool active_ = false;
    SliceBatch next_;
    std::size_t batch_spans_ = 0;
    std::vector<std::uint64_t> asked_;  // bytes of each span that was asked for: of the batch, then of the next
    std::uint64_t ahead_ = 0;           // of them, not read yet
    std::size_t reading_ = 0;           // spans of the batch that are read, with the current one
};

// f(slice, skip, length) for the parts of the slices that hold the values [begin, end) of a
// batch: `length` values of its slice number `slice`, after the first `skip`.
template <class F>
void for_slice_parts(const SliceBatch& batch, std::uint64_t begin, std::uint64_t end, F&& f) {
    const auto& offsets = batch.offsets;
    std::size_t slice = static_cast<std::size_t>(
        std::upper_bound(offsets.begin(), offsets.end(), begin) - offsets.begin()) - 1;
    for (std::uint64_t i = begin; i < end; ++slice) {
        const std::uint64_t stop = std::min(end, offsets[slice + 1]);
        if (stop > i) {
            f(slice, i - offsets[slice], stop - i);
        }
        i = stop;
    }
}

// Read a span with read(), which makes `calls` HDF5 reads, and account for it. A batch can
// decompress the whole file, so every read has a cancellation point.
template <class Read>
void read_span(const ReadSpan& span, std::uint64_t values_per_unit, std::size_t bytes_per_value,
               std::uint64_t calls, bool collect, actionet::h5ad::TransferStats& stats, Read&& read) {
    actionet::cancellation_point();
    const auto started = Clock::now();
    read();
    const double seconds = elapsed_seconds(started);
    const std::uint64_t values = (span.stop - span.start) * values_per_unit;
    const std::uint64_t bytes = checked_bytes(values, bytes_per_value);
    stats.source_read_seconds += seconds;
    stats.source_bytes_read += bytes;
    stats.hdf5_read_calls += calls;
    ++stats.span_count;
    if (collect) {
        stats.spans.push_back({span.major_start, span.major_end, span.slices, values, bytes, seconds, 0.0});
    }
}

// Account for the packing of a batch. Its spans share the time by their length.
void add_packing_time(const SliceBatch& batch, double seconds, bool collect, actionet::h5ad::TransferStats& stats) {
    stats.packing_seconds += seconds;
    if (collect) {
        for (std::size_t i = 0; i < batch.spans.size(); ++i) {
            const ReadSpan& span = batch.spans[i];
            stats.spans[stats.spans.size() - batch.spans.size() + i].packing_seconds =
                seconds * static_cast<double>(span.stop - span.start) / static_cast<double>(batch.read);
        }
    }
}

// The buffer of an output dataset. The team packs behind the values that wait for the
// rest of their chunk, and write() passes on whole chunks: of values, or of the rows of a
// dense matrix.
class PayloadWriter {
public:
    // `capacity` is the share of the budget, in rows or values; `most` is the length of the
    // whole output, if it is known to be shorter.
    PayloadWriter(hid_t dataset, hid_t memory_type, std::size_t width, std::uint64_t cols, bool extendable,
                  std::uint64_t capacity, std::uint64_t most)
        : dataset_(dataset), memory_type_(memory_type), width_(width), cols_(cols), extendable_(extendable),
          capacity_(std::max<std::uint64_t>(1, std::min(capacity, most))) {
        const DatasetLayout layout = inspect_layout(dataset);
        // A chunk that takes most of the buffer is written in parts.
        if (layout.chunked && layout.chunks[0] <= capacity / 2) chunk_ = layout.chunks[0];
        reserve_buffer(buffer_, bytes(capacity_));
    }

    // Values that fit behind the waiting ones.
    std::uint64_t room() const { return capacity_ - waiting_; }
    std::uint64_t written() const { return written_; }
    std::size_t buffer_bytes() const { return buffer_.capacity(); }
    unsigned char* next() { return static_cast<unsigned char*>(buffer_.data()) + bytes(waiting_); }

    // Make room for `count` values that do not fit. No value may wait.
    void grow(std::uint64_t count) {
        capacity_ = count;
        reserve_buffer(buffer_, bytes(count));
    }

    // Take over `added` values that were packed at next(), and write what fills chunks, or
    // everything. Returns the bytes written.
    std::uint64_t write(std::uint64_t added, bool everything) {
        waiting_ += added;
        const std::uint64_t end = written_ + waiting_;
        const std::uint64_t whole = everything ? end : end - end % chunk_;
        if (whole <= written_) return 0;
        const std::uint64_t count = whole - written_;
        if (cols_ > 0) {
            write_dense_rows(dataset_, memory_type_, written_, count, cols_, buffer_.data());
        } else {
            write_1d(dataset_, memory_type_, written_, count, buffer_.data(), extendable_);
        }
        written_ = whole;
        waiting_ -= count;
        auto* values = static_cast<unsigned char*>(buffer_.data());
        std::memmove(values, values + bytes(count), bytes(waiting_));
        return bytes(count);
    }

private:
    std::size_t bytes(std::uint64_t count) const { return static_cast<std::size_t>(checked_bytes(count, width_)); }

    hid_t dataset_;
    hid_t memory_type_;
    std::size_t width_;   // bytes per value, or per row
    std::uint64_t cols_;  // of a dense matrix, else 0
    bool extendable_;
    std::uint64_t chunk_ = 1;
    std::uint64_t capacity_;
    std::uint64_t waiting_ = 0;
    std::uint64_t written_ = 0;
    BlockBuffer buffer_;
};

// PayloadWriter::write for the datasets of an output, with the pacing of the writeback.
void write_packed(std::initializer_list<PayloadWriter*> writers, std::uint64_t added, bool everything,
                  WritebackPacer& writeback, actionet::h5ad::TransferStats& stats) {
    for (PayloadWriter* writer : writers) {
        const auto write_started = Clock::now();
        const std::uint64_t bytes = writer->write(added, everything);
        stats.destination_write_seconds += elapsed_seconds(write_started);
        if (bytes == 0) continue;
        ++stats.hdf5_write_calls;
        const auto writeback_started = Clock::now();
        writeback.wrote(bytes);
        stats.destination_fsync_seconds += elapsed_seconds(writeback_started);
    }
}

// f(std::integral_constant<std::size_t, W>) with W the width of a value in bytes, or 0 for
// a width without a case of its own.
template <class F>
void visit_width(std::size_t width, F&& f) {
    switch (width) {
        case 1: f(std::integral_constant<std::size_t, 1>{}); return;
        case 2: f(std::integral_constant<std::size_t, 2>{}); return;
        case 4: f(std::integral_constant<std::size_t, 4>{}); return;
        case 8: f(std::integral_constant<std::size_t, 8>{}); return;
        default: f(std::integral_constant<std::size_t, 0>{}); return;
    }
}

template <std::size_t W>
void copy_value(unsigned char* to, std::uint64_t to_index, const unsigned char* from, std::uint64_t from_index,
                std::size_t width) {
    if constexpr (W > 0) {
        std::memcpy(to + to_index * W, from + from_index * W, W);
    } else {
        std::memcpy(to + to_index * width, from + from_index * width, width);
    }
}

// Where the indices of a minor axis are in the output.
template <class Out>
class MinorMap {
public:
    MinorMap(const std::vector<std::uint64_t>& selection, std::uint64_t extent) {
        const auto n = static_cast<std::size_t>(extent);
        only_.assign(n, Out{-1});
        std::vector<std::uint64_t> counts(n + 1, 0);
        for (std::size_t position = 0; position < selection.size(); ++position) {
            const auto index = static_cast<std::size_t>(selection[position]);
            only_[index] = static_cast<Out>(position);
            most_ = std::max(most_, ++counts[index + 1]);
        }
        if (most_ <= 1) return;
        std::partial_sum(counts.begin(), counts.end(), counts.begin());
        first_ = counts;
        positions_.resize(selection.size());
        for (std::size_t position = 0; position < selection.size(); ++position) {
            positions_[counts[static_cast<std::size_t>(selection[position])]++] = static_cast<Out>(position);
        }
    }

    // The most output values of one source value.
    std::uint64_t most() const { return most_; }

    // Output values of `count` source values with these indices.
    template <class Index>
    std::uint64_t kept(const Index* indices, std::uint64_t count) const {
        std::uint64_t out = 0;
        if (first_.empty()) {
            for (std::uint64_t i = 0; i < count; ++i) out += only_[indices[i]] >= 0;
        } else {
            for (std::uint64_t i = 0; i < count; ++i) out += first_[indices[i] + 1] - first_[indices[i]];
        }
        return out;
    }

    // Pack the kept ones of `count` source values from position `to` of the output on, at
    // most up to `end`. In stored order; a repeated index gives its value once for each
    // position, in ascending order. Returns the next position.
    template <std::size_t W, class Index>
    std::uint64_t pack(const Index* indices, const unsigned char* values, std::uint64_t count, std::size_t width,
                       Out* out_indices, unsigned char* out_values, std::uint64_t to, std::uint64_t end) const {
        if (first_.empty()) {
            // Without a branch per value: one that is not kept is overwritten by the next.
            for (std::uint64_t i = 0; i < count && to < end; ++i) {
                const Out position = only_[indices[i]];
                out_indices[to] = position;
                copy_value<W>(out_values, to, values, i, width);
                to += position >= 0;
            }
            return to;
        }
        for (std::uint64_t i = 0; i < count; ++i) {
            for (std::uint64_t p = first_[indices[i]]; p < first_[indices[i] + 1]; ++p, ++to) {
                out_indices[to] = positions_[p];
                copy_value<W>(out_values, to, values, i, width);
            }
        }
        return to;
    }

private:
    std::vector<Out> only_;             // the output position, or -1
    std::vector<std::uint64_t> first_;  // if an index repeats: its positions are positions_[first_[i], first_[i + 1])
    std::vector<Out> positions_;
    std::uint64_t most_ = 1;
};

// Write the selected slices of a compressed matrix, with the selected indices of the other
// axis; `Out` is the type of the output's indices. One loop for every selection:
//
// 1. read the slices of a batch, each once and in file order (ReadPlanner);
// 2. check the indices and count what is kept, on the team, block by block: that gives
//    the place of every block in the output;
// 3. pack the blocks on the team, in the order of the selection;
// 4. write whole chunks. What is left waits for the next batch.
//
// Half of the budget holds what is read, the other half what is packed.
template <class Out>
actionet::h5ad::TransferStats transfer_compressed(
    OpenMatrix& source,
    hid_t destination_file,
    const std::string& destination_path,
    const std::vector<std::uint64_t>& majors,
    const std::vector<std::uint64_t>& minors,
    const actionet::h5ad::TransferOptions& options) {
    using actionet::h5ad::MatrixEncoding;

    const auto planning_started = Clock::now();
    const bool is_csr = source.info.encoding == MatrixEncoding::CSR;
    const std::uint64_t source_minor = is_csr ? source.info.cols : source.info.rows;
    const std::uint64_t output_rows = is_csr ? majors.size() : minors.size();
    const std::uint64_t output_cols = is_csr ? minors.size() : majors.size();
    const bool whole_slices = is_identity(minors, source_minor);
    const auto& indptr = source.indptr_values;  // read by open_matrix
    std::uint64_t selected = 0;
    for (const auto major : majors) {
        selected += indptr[major + 1] - indptr[major];
    }

    const IndexMemory stored_index = index_memory(source.indices.get());
    const std::size_t value_width = source.info.data_item_size;
    const std::size_t index_width = index_memory_size(stored_index);
    const std::size_t source_width = value_width + source.info.indices_item_size;
    // The checks of the indices are left out where they are copied as they are: whole slices in
    // order, of the width and sign of the output.
    const bool check_indices = !whole_slices || !strictly_increasing(majors) ||
                               source.info.indices_item_size != sizeof(Out) || stored_index != index_memory_of<Out>();
    const std::optional<MinorMap<Out>> minor_map =
        whole_slices ? std::nullopt : std::make_optional<MinorMap<Out>>(minors, source_minor);

    actionet::h5ad::TransferStats stats;
    stats.source = source.info;
    stats.selected_source_bytes = minors.empty() ? 0 : checked_bytes(selected, source_width);
    stats.planning_seconds = elapsed_seconds(planning_started);

    SparseDestination destination =
        create_sparse_destination(destination_file, destination_path, is_csr, output_rows, output_cols);
    H5Type value_type;
    {
        const H5Guard guard;
        value_type.reset(H5Dget_type(source.data.get()));
        check_h5(static_cast<bool>(value_type), "Failed to inspect source sparse data dtype");
        const std::uint64_t size = whole_slices ? selected : 0;
        destination.data = create_1d_dataset(
            destination.group.get(), "data", value_type.get(), source.data.get(),
            size, !whole_slices, options.layout_policy, true);
        destination.indices = create_1d_dataset(
            destination.group.get(), "indices", stored_index_type<Out>(),
            source.indices.get(), size, !whole_slices, options.layout_policy, true);
        reopen_for_chunk_reads(source, "data", source.data);
        reopen_for_chunk_reads(source, "indices", source.indices);
    }

    const std::size_t half = options.max_buffer_bytes / 2;
    const std::uint64_t read_capacity = std::max<std::uint64_t>(1, half / (value_width + index_width));
    const std::uint64_t pack_capacity = std::max<std::uint64_t>(1, half / (value_width + sizeof(Out)));
    const std::uint64_t repeats = minor_map ? minor_map->most() : 1;
    const std::uint64_t most = selected > pack_capacity / repeats ? pack_capacity : selected * repeats;
    PayloadWriter values(destination.data.get(), value_type.get(), value_width, 0, !whole_slices, pack_capacity, most);
    PayloadWriter indices(destination.indices.get(), native_index_type<Out>(), sizeof(Out), 0, !whole_slices,
                          pack_capacity, most);
    // Blocks of source values: what one gives fits the buffers of the writers.
    const std::uint64_t block_size = std::clamp<std::uint64_t>(pack_capacity / repeats, 1, kValueBlock);

    ReadPlanner planner{indptr, majors, read_capacity, read_capacity, options.max_rows_per_batch,
                        options.gap_merge_bytes / source_width, {}};
    for (const hid_t dataset : {source.data.get(), source.indices.get()}) {
        const DatasetLayout layout = inspect_layout(dataset);
        if (layout.chunked && layout.filtered) planner.chunks.push_back(layout.chunks[0]);
    }

    const actionet::ExecutionPolicy team;
    WritebackPacer writeback(destination_file);
    BlockBuffer value_buffer;
    BlockBuffer index_buffer;
    SliceBatch batch;
    SpanHints hints({ReadHints(source.data.get()), ReadHints(source.indices.get())}, options.max_buffer_bytes);
    std::vector<std::uint64_t> placed;  // values that the blocks before a block give
    std::vector<std::uint64_t> kept;    // values that a slice gives in the block of its last value, up to that
    std::vector<long long> offsets(1, 0);
    offsets.reserve(majors.size() + 1);

    while (batch.end < majors.size() && !minors.empty()) {
        const auto plan_started = Clock::now();
        planner.plan(batch.end, whole_slices ? std::min(values.room(), indices.room())
                                             : std::numeric_limits<std::uint64_t>::max(), batch);
        hints.start(planner, batch, whole_slices ? pack_capacity : std::numeric_limits<std::uint64_t>::max());
        stats.planning_seconds += elapsed_seconds(plan_started);

        const std::uint64_t reserved = std::max(batch.read, std::min(read_capacity, source.info.nnz));
        auto* source_values = static_cast<unsigned char*>(reserve_buffer(
            value_buffer, static_cast<std::size_t>(checked_bytes(reserved, value_width))));
        auto* source_indices = static_cast<unsigned char*>(reserve_buffer(
            index_buffer, static_cast<std::size_t>(checked_bytes(reserved, index_width))));
        for (const ReadSpan& span : batch.spans) {
            read_span(span, 1, source_width, 2, options.collect_span_stats, stats, [&] {
                hints.before_read(batch);
                read_1d_slice_raw(source.data.get(), value_type.get(), span.start, span.stop - span.start,
                                  source_values + span.at * value_width, "Failed to read HDF5 dataset span");
                read_index_batch(source.indices.get(), stored_index, span.start, span.stop - span.start,
                                 source_indices + span.at * index_width);
            });
        }

        auto packing_started = Clock::now();
        double packing_seconds = 0.0;
        const std::uint64_t n = batch.offsets.back();
        const std::uint64_t n_blocks = (n + block_size - 1) / block_size;
        placed.assign(static_cast<std::size_t>(n_blocks) + 1, 0);
        kept.assign(batch.offsets.size(), 0);
        IndexFaults faults;
        const auto examine = [&](std::uint64_t block) {
            const std::uint64_t begin = block * block_size;
            const std::uint64_t end = std::min(n, begin + block_size);
            if (whole_slices) placed[block + 1] = end - begin;
            if (!check_indices) return;
            visit_index_batch(stored_index, source_indices, [&](const auto* from) {
                std::uint64_t count = 0;
                for_slice_parts(batch, begin, end, [&](std::size_t slice, std::uint64_t skip, std::uint64_t length) {
                    const auto* part = from + batch.from[slice] + skip;
                    if (!faults.check(part, length, &source_minor) || whole_slices) return;
                    count += minor_map->kept(part, length);
                    if (batch.offsets[slice] + skip + length == batch.offsets[slice + 1]) kept[slice] = count;
                });
                if (!whole_slices) placed[block + 1] = count;
            });
        };
        for_blocks(n_blocks, check_indices ? n : 0, team, examine);
        faults.raise(kIndexOutside);
        std::partial_sum(placed.begin(), placed.end(), placed.begin());

        const long long before = offsets.back();
        if (placed.back() > static_cast<std::uint64_t>(std::numeric_limits<long long>::max() - before)) {
            throw std::runtime_error("Destination H5AD sparse indptr exceeds int64");
        }
        for (std::size_t slice = 0; slice + 1 < batch.offsets.size(); ++slice) {
            const std::uint64_t stop = batch.offsets[slice + 1];
            if (stop == batch.offsets[slice]) {
                offsets.push_back(offsets.back());
            } else {
                offsets.push_back(before + static_cast<long long>(
                    whole_slices ? stop : placed[(stop - 1) / block_size] + kept[slice]));
            }
        }

        // As many blocks at a time as fit behind the values that wait: normally all.
        for (std::uint64_t first = 0; first < n_blocks;) {
            const std::uint64_t room = std::min(values.room(), indices.room());
            std::uint64_t last = first;
            while (last < n_blocks && placed[last + 1] - placed[first] <= room) ++last;
            if (last == first) {
                packing_seconds += elapsed_seconds(packing_started);
                write_packed({&values, &indices}, 0, true, writeback, stats);
                packing_started = Clock::now();
                const std::uint64_t count = placed[first + 1] - placed[first];
                if (count > pack_capacity) {
                    values.grow(count);
                    indices.grow(count);
                }
                continue;
            }
            auto* out_values = values.next();
            auto* out_indices = reinterpret_cast<Out*>(indices.next());
            for_blocks(last - first, placed[last] - placed[first], team, [&](std::uint64_t i) {
                const std::uint64_t block = first + i;
                const std::uint64_t begin = block * block_size;
                std::uint64_t to = placed[block] - placed[first];
                const std::uint64_t end = placed[block + 1] - placed[first];
                visit_index_batch(stored_index, source_indices, [&](const auto* from) {
                    visit_width(value_width, [&](auto width) {
                        for_slice_parts(batch, begin, std::min(n, begin + block_size), [&](
                            std::size_t slice, std::uint64_t skip, std::uint64_t length) {
                            const std::uint64_t at = batch.from[slice] + skip;
                            if (whole_slices) {
                                std::memcpy(out_values + to * value_width, source_values + at * value_width,
                                            static_cast<std::size_t>(length) * value_width);
                                copy_indices(out_indices + to, from + at, length);
                                to += length;
                            } else {
                                to = minor_map->template pack<decltype(width)::value>(
                                    from + at, source_values + at * value_width, length, value_width,
                                    out_indices, out_values, to, end);
                            }
                        });
                    });
                });
            });
            packing_seconds += elapsed_seconds(packing_started);
            write_packed({&values, &indices}, placed[last] - placed[first], false, writeback, stats);
            packing_started = Clock::now();
            first = last;
        }
        packing_seconds += elapsed_seconds(packing_started);
        add_packing_time(batch, packing_seconds, options.collect_span_stats, stats);
        stats.peak_buffer_bytes = std::max<std::uint64_t>(
            stats.peak_buffer_bytes, value_buffer.capacity() + index_buffer.capacity() +
                                         values.buffer_bytes() + indices.buffer_bytes());
    }
    write_packed({&values, &indices}, 0, true, writeback, stats);
    if (minors.empty()) {
        offsets.assign(majors.size() + 1, 0);
    }
    if (offsets.size() != majors.size() + 1) {
        throw std::runtime_error("Internal H5AD transfer indptr length mismatch");
    }

    write_indptr(source, offsets, options.layout_policy, destination, stats);
    finish_destination(destination_file, stats);
    const std::uint64_t nnz = values.written();
    stats.destination_bytes_written =
        checked_bytes(nnz, value_width + sizeof(Out)) +
        checked_bytes(offsets.size(), stored_width(destination.indptr.get()));
    stats.gap_bytes_read = stats.source_bytes_read > stats.selected_source_bytes
        ? stats.source_bytes_read - stats.selected_source_bytes : 0;
    describe_destination(destination, output_rows, output_cols, nnz, stats);
    return stats;
}

// Bytes of the buffers for a contiguous dense matrix, if the caller's limit is not lower.
constexpr std::size_t kContiguousBatchBytes = std::size_t{32} << 20;

} // namespace

actionet::h5ad::TransferStats subset_dense(
    const OpenMatrix& source,
    hid_t destination_file,
    const std::string& destination_path,
    const std::vector<std::uint64_t>& rows,
    const std::vector<std::uint64_t>& cols,
    const actionet::h5ad::TransferOptions& options) {
    const auto planning_started = Clock::now();
    const bool whole_rows = is_identity(cols, source.info.cols);
    const std::size_t value_width = source.info.data_item_size;
    const auto source_row = static_cast<std::size_t>(checked_bytes(source.info.cols, value_width));
    const auto output_row = static_cast<std::size_t>(checked_bytes(cols.size(), value_width));
    if (source_row > std::numeric_limits<std::size_t>::max() - output_row) {
        throw std::runtime_error("Dense H5AD row buffer size overflow");
    }
    if (source_row + output_row > options.max_buffer_bytes) {
        throw std::runtime_error("One dense H5AD row exceeds the configured transfer buffer");
    }

    H5Type value_type;
    {
        const H5Guard guard;
        value_type.reset(H5Dget_type(source.object.get()));
    }
    const H5Dataset destination = create_dense_destination(
        destination_file, destination_path, value_type.get(), source.object.get(),
        rows.size(), cols.size(), options.layout_policy);

    actionet::h5ad::TransferStats stats;
    stats.source = source.info;
    stats.selected_source_bytes = cols.empty() ? 0 : checked_bytes(rows.size(), source_row);

    if (!cols.empty() && !rows.empty()) {
        const DatasetLayout layout = inspect_layout(source.object.get());
        const std::uint64_t chunk_rows = layout.chunked ? layout.chunks[0] : 0;
        // A larger batch is faster only for rows out of order from chunks, which every batch
        // loads again.
        const std::size_t budget = std::max(source_row + output_row, layout.chunked
            ? options.max_buffer_bytes : std::min(options.max_buffer_bytes, kContiguousBatchBytes));
        // A quarter for what is read, or up to half to hold a row of chunks; at least one row.
        const std::uint64_t read_capacity = std::clamp<std::uint64_t>(
            std::max<std::uint64_t>(budget / 4 / source_row, std::min<std::uint64_t>(chunk_rows, budget / 2 / source_row)),
            1, (budget - output_row) / source_row);
        const std::uint64_t pack_capacity = (budget - read_capacity * source_row) / output_row;
        PayloadWriter packed(destination.get(), value_type.get(), output_row, cols.size(), false,
                             pack_capacity, rows.size());
        std::vector<std::uint64_t> row_offsets(static_cast<std::size_t>(source.info.rows) + 1);
        std::iota(row_offsets.begin(), row_offsets.end(), std::uint64_t{0});
        ReadPlanner planner{row_offsets, rows, read_capacity, std::numeric_limits<std::uint64_t>::max(),
                            options.max_rows_per_batch,
                            options.gap_merge_bytes / source_row, {}};
        if (chunk_rows > 0) planner.chunks.push_back(chunk_rows);

        const actionet::ExecutionPolicy team;
        WritebackPacer writeback(destination_file);
        BlockBuffer row_buffer;
        SliceBatch batch;
        SpanHints hints({ReadHints(source.object.get())}, options.max_buffer_bytes);
        stats.planning_seconds = elapsed_seconds(planning_started);
        while (batch.end < rows.size()) {
            const auto plan_started = Clock::now();
            planner.plan(batch.end, packed.room(), batch);
            hints.start(planner, batch, pack_capacity);
            stats.planning_seconds += elapsed_seconds(plan_started);

            auto* source_rows = static_cast<unsigned char*>(reserve_buffer(
                row_buffer, static_cast<std::size_t>(std::min(read_capacity, source.info.rows)) * source_row));
            auto* output = packed.next();
            for (const ReadSpan& span : batch.spans) {
                read_span(span, source.info.cols, value_width, 1, options.collect_span_stats, stats, [&] {
                    hints.before_read(batch);
                    read_2d_rows_raw(source.object.get(), value_type.get(), span.start, span.stop - span.start,
                                     source.info.cols, source_rows, "Failed to read dense source rows");
                });
                const auto packing_started = Clock::now();
                const std::uint64_t n = span.order_end - span.order_begin;
                // A copy of whole rows is too fast for the team unless it is long.
                for_blocks(n, n * cols.size() / (whole_rows ? 16 : 1), team, [&](std::uint64_t i) {
                    const auto& [row, position] = batch.file_order[span.order_begin + i];
                    const unsigned char* from = source_rows + (row - span.start) * source_row;
                    unsigned char* to = output + position * output_row;
                    if (whole_rows) {
                        std::memcpy(to, from, output_row);
                        return;
                    }
                    visit_width(value_width, [&, from, to](auto width) {
                        for (std::size_t col = 0; col < cols.size(); ++col) {
                            copy_value<decltype(width)::value>(to, col, from, cols[col], value_width);
                        }
                    });
                });
                const double packing_seconds = elapsed_seconds(packing_started);
                stats.packing_seconds += packing_seconds;
                if (options.collect_span_stats) stats.spans.back().packing_seconds = packing_seconds;
            }
            stats.peak_buffer_bytes = row_buffer.capacity() + packed.buffer_bytes();
            write_packed({&packed}, batch.end - batch.begin, batch.end == rows.size(), writeback, stats);
        }
    }

    finish_destination(destination_file, stats);
    const std::uint64_t output_elements = checked_product(rows.size(), cols.size(), "Dense destination element count");
    stats.destination_bytes_written = checked_bytes(output_elements, value_width);
    stats.gap_bytes_read = stats.source_bytes_read > stats.selected_source_bytes
        ? stats.source_bytes_read - stats.selected_source_bytes : 0;
    describe_destination({{"data", destination.get()}}, rows.size(), cols.size(), output_elements, stats);
    return stats;
}

actionet::h5ad::TransferStats subset_compressed(
    OpenMatrix& source,
    hid_t destination_file,
    const std::string& destination_path,
    const std::vector<std::uint64_t>& majors,
    const std::vector<std::uint64_t>& minors,
    const actionet::h5ad::TransferOptions& options) {
    return fits_int32(minors.size())
        ? transfer_compressed<std::int32_t>(source, destination_file, destination_path, majors, minors, options)
        : transfer_compressed<std::int64_t>(source, destination_file, destination_path, majors, minors, options);
}

} // namespace actionet::detail::h5ad_io
