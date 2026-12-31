#include "io/backed_h5ad/backed_sparse_matrix_operator.hpp"
#include "io/backed_h5ad/h5ad_matrix_io.hpp"

#include "_h5_utils.hpp"
#include "block_decode.hpp"
#include "block_stream.hpp"
#include "chunk_reader.hpp"
#include "read_ahead.hpp"

#include "core/parallel.hpp"
#include "core/views_arma.hpp"
#include "kernels/sparse_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

#include <omp.h>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

// HDF5 access: every read goes through reader_ (chunk_reader.hpp), which takes
// an H5Guard for the HDF5 calls of that read only.  No code in this file
// holds a guard, so decoding, transforms and products, the OpenMP regions and
// the cancellation points always run outside the HDF5 lock.
//
// Teams: every parallel region of this file is the decode
// (block_decode.cpp), a kernel (kernels/sparse_kernels.hpp) or a copy of
// core/views_arma.hpp.
// Each runs on the calling thread or, with GNU OpenMP, on the operator's whole
// team: libgomp ends and creates threads when the team size changes between
// regions.

// The column takes are in backed_sparse_column_takes.cpp.

namespace {
    using actionet::detail::h5::check_h5;
    using actionet::detail::h5::NumericType;
    using actionet::detail::h5::SparseChunkReader;
    using actionet::backed::Block;
    using actionet::backed::BlockContent;
    using actionet::backed::DecodedBlock;
    using actionet::backed::detail::RawBlock;
    using actionet::backed::detail::Clock;
    using actionet::backed::detail::RawType;
    using actionet::backed::detail::seconds_between;

    // The raw type of an integer of `bytes` bytes; false if there is none.
    bool integer_raw_type(std::size_t bytes, bool is_signed, RawType& out) {
        switch (bytes) {
            case 1: out = is_signed ? RawType::I8 : RawType::U8; return true;
            case 2: out = is_signed ? RawType::I16 : RawType::U16; return true;
            case 4: out = is_signed ? RawType::I32 : RawType::U32; return true;
            case 8: out = is_signed ? RawType::I64 : RawType::U64; return true;
            default: return false;
        }
    }

    // The raw type in which `data` is read: the stored one for float32, float64
    // and integers of 1 to 8 bytes. Anything else is converted to double by HDF5
    // (`convert`).
    RawType value_raw_type(const NumericType& stored, bool& convert) {
        RawType type = RawType::F64;
        convert = false;
        if (stored.kind == NumericType::Kind::Float) {
            if (stored.bytes == sizeof(float)) return RawType::F32;
            if (stored.bytes == sizeof(double)) return RawType::F64;
        } else if (integer_raw_type(stored.bytes, stored.is_signed, type)) {
            return type;
        }
        convert = true;
        return RawType::F64;
    }

    // Sums and products of byte counts that stop at the largest value instead of wrapping.
    constexpr std::uint64_t kSaturated = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t add_saturating(std::uint64_t a, std::uint64_t b) { return b > kSaturated - a ? kSaturated : a + b; }
    std::uint64_t multiply_saturating(std::uint64_t a, std::uint64_t b) {
        return (a != 0 && b > kSaturated / a) ? kSaturated : a * b;
    }
} // namespace

namespace actionet {
    BackedSparseMatrixOperator::BackedSparseMatrixOperator(
        const std::string& file_path,
        const std::string& group_path,
        arma::uword chunk_size,
        const std::vector<double>& row_scale_factors,
        bool apply_log1p,
        double log_scale,
        size_t io_target_chunk_bytes,
        double io_target_chunk_fraction_of_cap,
        int n_threads,
        size_t resident_budget_bytes,
        bool fuse_normal,
        bool prefetch)
        : BackedSparseMatrixOperator(
              SparseChunkReader::open(file_path, group_path, "BackedSparseMatrixOperator"),
              file_path,
              group_path,
              chunk_size,
              row_scale_factors,
              apply_log1p,
              log_scale,
              io_target_chunk_bytes,
              io_target_chunk_fraction_of_cap,
              n_threads,
              resident_budget_bytes,
              fuse_normal,
              prefetch) {}

    // The reader is owned by a member before the body runs: whatever throws below, its
    // destructor closes the file, the group and the datasets.
    BackedSparseMatrixOperator::BackedSparseMatrixOperator(
        std::unique_ptr<detail::h5::SparseChunkReader> reader,
        const std::string& file_path,
        const std::string& group_path,
        arma::uword chunk_size,
        const std::vector<double>& row_scale_factors,
        bool apply_log1p,
        double log_scale,
        size_t io_target_chunk_bytes,
        double io_target_chunk_fraction_of_cap,
        int n_threads,
        size_t resident_budget_bytes,
        bool fuse_normal,
        bool prefetch)
        : file_path_(file_path),
          group_path_(group_path),
          is_csr_(true),
          fuse_normal_(fuse_normal),
          prefetch_(prefetch),
          apply_log1p_(apply_log1p),
          log_scale_(log_scale),
          has_row_scale_(!row_scale_factors.empty()),
          no_transform_(row_scale_factors.empty() && !apply_log1p),
          target_chunk_nnz_(0),
          n_obs_(0),
          n_var_(0),
          n_threads_(static_cast<unsigned int>(std::max(0, n_threads))),
          reader_(std::move(reader)) {

        check_h5(reader_ != nullptr, "BackedSparseMatrixOperator requires an open reader");
        const auto& matrix_info = reader_->info();
        check_h5(
            matrix_info.rows <= std::numeric_limits<arma::uword>::max() &&
                matrix_info.cols <= std::numeric_limits<arma::uword>::max(),
            "Sparse H5AD shape exceeds the compute operator index range");
        is_csr_ = reader_->is_csr();
        n_obs_ = static_cast<arma::uword>(matrix_info.rows);
        n_var_ = static_cast<arma::uword>(matrix_info.cols);

        // The reader read the pointers when it opened the matrix, and checked
        // that they are non-negative and non-decreasing and run from 0 to nnz.
        indptr_ = reader_->take_indptr();

        const size_t expected = static_cast<size_t>((is_csr_ ? n_obs_ : n_var_) + 1);
        check_h5(indptr_.size() == expected, "indptr length does not match sparse shape");

        if (!row_scale_factors.empty()) {
            check_h5(row_scale_factors.size() == static_cast<size_t>(n_obs_),
                     "row_scale_factors length must equal n_obs");
            row_scale_ = arma::vec(row_scale_factors);
        }
        check_h5(std::isfinite(log_scale_) && log_scale_ > 0.0,
                 "log_scale must be finite and > 0");

        // The types a read delivers.
        stream_ = std::make_unique<BlockStream>();
        const NumericType stored_indices = reader_->indices_type();
        check_h5(stored_indices.kind == NumericType::Kind::Integer &&
                     integer_raw_type(stored_indices.bytes, stored_indices.is_signed, stream_->index_type),
                 "Sparse indices must use an integer dtype of 1, 2, 4 or 8 bytes");
        stream_->value_type = value_raw_type(reader_->data_type(), stream_->values_as_double);

        // The block plan. A nonzero costs its raw bytes plus the decoded bytes of the arrays
        // that are not decoded in place; a block keeps 32-bit offsets when the indices do.
        if (io_target_chunk_bytes == 0) {
            check_h5(std::isfinite(io_target_chunk_fraction_of_cap) && io_target_chunk_fraction_of_cap > 0.0,
                     "io_target_chunk_fraction_of_cap must be finite and > 0 when io_target_chunk_bytes == 0");
        }
        const std::uint64_t n_inner = static_cast<std::uint64_t>(is_csr_ ? n_var_ : n_obs_);
        constexpr auto int32_max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
        const bool narrow_indices = backed::detail::decoded_index_dtype(n_inner, 0) == DType::I32;
        backed::BlockPlanOptions plan;
        plan.chunk_size = std::max<std::uint64_t>(1, chunk_size);
        plan.target_bytes = static_cast<std::uint64_t>(io_target_chunk_bytes);
        plan.fraction_of_cap = io_target_chunk_fraction_of_cap;
        plan.bytes_per_nnz = backed::decode_bytes_per_nnz(
            backed::detail::raw_size(stream_->value_type), backed::detail::raw_size(stream_->index_type),
            dtype_size(backed::detail::decoded_value_dtype(stream_->value_type, !no_transform_)),
            narrow_indices ? sizeof(std::int32_t) : sizeof(std::int64_t));
        plan.n_obs = static_cast<std::uint64_t>(n_obs_);
        plan.max_block_nnz = narrow_indices ? int32_max : 0;
        target_chunk_nnz_ = backed::target_block_nnz(plan, indptr_.back() - indptr_.front());
        blocks_ = backed::plan_blocks(indptr_, plan);

        // What the blocks take when each is kept with its values: known from the offsets and
        // the types, before anything is read. A block allocates at least one entry (an empty
        // block still has arrays). The sum saturates instead of wrapping.
        const std::uint64_t value_bytes = dtype_size(backed::detail::decoded_value_dtype(stream_->value_type, !no_transform_));
        std::uint64_t decoded_bytes = 0;
        for (const Block& block : blocks_) {
            stream_->reserve_nnz = std::max(stream_->reserve_nnz, block.nnz());
            const std::uint64_t index_bytes = dtype_size(backed::detail::decoded_index_dtype(n_inner, block.nnz()));
            const std::uint64_t entries = std::max<std::uint64_t>(block.nnz(), 1);
            decoded_bytes = add_saturating(decoded_bytes, add_saturating(multiply_saturating(block.slices() + 1, index_bytes),
                                                                         multiply_saturating(entries, index_bytes + value_bytes)));
        }
        resident_decoded_bytes_ = decoded_bytes;

        // The read-ahead: what it could read, and where it could run.
        const std::uint64_t raw_bytes =
            backed::detail::raw_size(stream_->index_type) + backed::detail::raw_size(stream_->value_type);
        for (std::size_t slot = 1; slot < blocks_.size(); ++slot) {
            prefetch_max_bytes_ = std::max(prefetch_max_bytes_, multiply_saturating(blocks_[slot].nnz(), raw_bytes));
        }
        num_procs_ = std::max(1, omp_get_num_procs());

        // The caller's budget decides; this class has no policy of its own.
        stream_->resident = resident_budget_bytes > 0 && decoded_bytes <= static_cast<std::uint64_t>(resident_budget_bytes);
    }

    BackedSparseMatrixOperator::PrefetchPlan BackedSparseMatrixOperator::prefetch_plan_() const noexcept {
        if (!prefetch_ || stream_ == nullptr || prefetch_max_bytes_ == 0 || prefetch_max_bytes_ < prefetch_min_bytes_) {
            return PrefetchPlan::Off;
        }
        ExecutionPolicy requested;
        requested.n_threads = static_cast<int>(n_threads_);
        const int team = requested.resolved_threads();
        if (team < num_procs_) return PrefetchPlan::SpareCpu;
        // One thread less for good is too much for one filling pass.
        // The team that would shrink is at most one thread per CPU (execution_policy()).
        if (stream_->resident || std::min(team, num_procs_) < backed::kPrefetchMinFullTeam) return PrefetchPlan::Off;
        return PrefetchPlan::GiveUpCpu;
    }

    void BackedSparseMatrixOperator::close() {
        // Closes the file, the group and the datasets (one guarded section).
        reader_.reset();
        // Frees the raw and the decoded buffers and the resident store.
        stream_.reset();
    }

    bool BackedSparseMatrixOperator::residentCapable() const noexcept {
        return stream_ != nullptr && reader_ != nullptr && stream_->resident;
    }

    std::uint64_t BackedSparseMatrixOperator::residentBytes() const noexcept {
        return stream_ != nullptr ? stream_->kept_bytes : 0;
    }

    BackedSparseMatrixOperator::BlockProfile BackedSparseMatrixOperator::blockProfile() const noexcept {
        BlockProfile profile = profile_;
        profile.resident_capable = residentCapable();
        profile.resident_bytes = residentBytes();
        profile.resident_decoded_bytes = resident_decoded_bytes_;
        if (stream_ != nullptr) {
            profile.resident_blocks = stream_->kept_blocks;
            profile.resident_value_blocks = stream_->kept_value_blocks;
        }
        return profile;
    }

    // Out of line: the reader and the block stream are incomplete types in the header.
    BackedSparseMatrixOperator::~BackedSparseMatrixOperator() = default;
    BackedSparseMatrixOperator::BackedSparseMatrixOperator(BackedSparseMatrixOperator&& other) noexcept = default;
    BackedSparseMatrixOperator& BackedSparseMatrixOperator::operator=(BackedSparseMatrixOperator&& other) noexcept =
        default;

    // ---- The block source ------------------------------------------------------

    namespace {
        // The matrix of an operator, for the decode.
        backed::detail::DecodeSpec decode_spec(bool is_csr, arma::uword n_obs, arma::uword n_var,
                                               const std::vector<std::uint64_t>& indptr, const arma::vec& row_scale,
                                               bool has_row_scale, bool apply_log1p, double log_scale) {
            backed::detail::DecodeSpec spec;
            spec.fmt = is_csr ? SparseFormat::CSR : SparseFormat::CSC;
            spec.n_outer = static_cast<std::uint64_t>(is_csr ? n_obs : n_var);
            spec.n_inner = static_cast<std::uint64_t>(is_csr ? n_var : n_obs);
            spec.indptr = indptr.data();
            spec.row_scale = has_row_scale ? row_scale.memptr() : nullptr;
            spec.apply_log1p = apply_log1p;
            spec.log_scale = log_scale;
            return spec;
        }

        // Room for `bytes` bytes in a buffer of a raw block that fills the resident store.
        // `adopted`: the array is decoded in place, so the buffer becomes the kept block's
        // and must hold exactly `bytes`. Otherwise it is scratch that only grows.
        void* fill_buffer(backed::BlockBuffer& buffer, std::size_t bytes, bool adopted) {
            if (adopted && buffer.capacity() != bytes) buffer.release();
            return backed::detail::reserve_buffer(buffer, bytes);
        }
    } // namespace

    std::size_t BackedSparseMatrixOperator::plan_slot_(const Block& range) const noexcept {
        const auto it = std::lower_bound(blocks_.begin(), blocks_.end(), range.outer_begin,
                                         [](const Block& block, std::uint64_t outer) { return block.outer_begin < outer; });
        if (it == blocks_.end() || it->outer_begin != range.outer_begin || it->outer_end != range.outer_end) {
            return kNoSlot;
        }
        return static_cast<std::size_t>(it - blocks_.begin());
    }

    void BackedSparseMatrixOperator::drop_store_() const noexcept {
        BlockStream& s = *stream_;
        s.resident = false;
        std::vector<DecodedBlock>().swap(s.kept);
        s.fill.release();
        s.ahead.release();
        s.kept_blocks = s.kept_value_blocks = s.kept_bytes = 0;
    }

    // The read-ahead of one pass over the blocks. It lives on the stack of for_each_block_, so its
    // thread has ended when the pass has, however it ends: before close(), a move or the
    // destruction of the operator.
    struct BackedSparseMatrixOperator::BlockPass {
        // The planned block that `io` reads or has read into BlockStream::ahead; kNoSlot: none.
        std::size_t slot = kNoSlot;
        BlockContent content = BlockContent::Values;
        // Of that read; written by the I/O thread.
        double read_seconds = 0.0;
        PrefetchPlan plan = PrefetchPlan::Off;
        // Seconds of the pass so far: its reads, on either thread, and the decode and the consumer.
        double read_total = 0.0;
        double work_total = 0.0;
        // The I/O thread may run on every CPU of the process; used by that thread only.
        bool unbound = false;
        // Last: destroyed first, which ends the job that writes the member above.
        backed::detail::ReadAhead io;

        void discard() noexcept {
            io.discard();
            slot = kNoSlot;
        }

        // Whether to read the next block ahead. Next to a team that gave up a CPU, only while
        // the pass has enough work to overlap. The clock decides when a block is read, never
        // what a pass computes.
        bool worthwhile() const noexcept {
            return plan == PrefetchPlan::SpareCpu ||
                   (plan == PrefetchPlan::GiveUpCpu && work_total >= backed::kPrefetchMinWorkShare * read_total);
        }
    };

    namespace {
        // Describe the read of `range` in `raw` and make room for it. `exact`: the read fills the
        // resident store, so an array that is decoded in place gets a buffer of exactly its size;
        // else both buffers hold at least `reserve_nnz` entries.
        void prepare_raw(RawBlock& raw, const Block& range, bool with_values, RawType index_type, RawType value_type,
                         bool exact, std::uint64_t reserve_nnz, std::uint64_t n_inner, bool has_transform) {
            raw.range = range;
            raw.has_values = with_values;
            raw.index_type = index_type;
            raw.value_type = value_type;
            const std::size_t index_width = backed::detail::raw_size(index_type);
            const std::size_t value_width = backed::detail::raw_size(value_type);
            const auto entries =
                static_cast<std::size_t>(std::max<std::uint64_t>({range.nnz(), exact ? 0 : reserve_nnz, 1}));
            const bool index_in_place =
                index_width == dtype_size(backed::detail::decoded_index_dtype(n_inner, range.nnz()));
            const bool value_in_place = value_width == dtype_size(backed::detail::decoded_value_dtype(value_type, has_transform));
            fill_buffer(raw.indices, entries * index_width, exact && index_in_place);
            if (with_values) fill_buffer(raw.values, entries * value_width, exact && value_in_place);
        }

        // Let the calling thread run on every CPU of the OpenMP places. A thread starts on the CPUs
        // of its creator, and with OMP_PROC_BIND the runtime binds the calling thread of a pass to
        // one place: its I/O thread would share that CPU with it. Nothing to do otherwise.
        void unbind_this_thread() noexcept {
#if defined(__linux__) && defined(_OPENMP) && _OPENMP >= 201511
            if (omp_get_proc_bind() == omp_proc_bind_false) return;
            cpu_set_t cpus;
            CPU_ZERO(&cpus);
            int found = 0;
            int ids[CPU_SETSIZE];
            for (int place = 0; place < omp_get_num_places(); ++place) {
                const int n = omp_get_place_num_procs(place);
                if (n <= 0 || n > CPU_SETSIZE) continue;
                omp_get_place_proc_ids(place, ids);
                for (int i = 0; i < n; ++i) {
                    if (ids[i] < 0 || ids[i] >= CPU_SETSIZE) continue;
                    CPU_SET(ids[i], &cpus);
                    ++found;
                }
            }
            // A failure leaves the thread where it is.
            if (found > 0) (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cpus), &cpus);
#endif
        }
    } // namespace

    void BackedSparseMatrixOperator::read_raw_(RawBlock& raw, const Block& range, BlockContent content, std::size_t slot,
                                               BlockPass* pass) const {
        BlockStream& s = *stream_;
        const bool with_values = content == BlockContent::Values;
        const auto t0 = Clock::now();
        if (pass != nullptr && slot != kNoSlot && pass->slot == slot && pass->content == content) {
            // Read ahead. An error of that read leaves here, where the block is due.
            pass->slot = kNoSlot;
            pass->io.wait();
            std::swap(raw, s.ahead);
            ++profile_.blocks_prefetched;
            profile_.prefetch_wait_seconds += seconds_between(t0, Clock::now());
            profile_.prefetch_read_seconds += pass->read_seconds;
            profile_.read_seconds += pass->read_seconds;
        } else {
            // Buffers first, then one guarded section. No OpenMP, no cancellation point.
            // Next to a resident store only requests that are not planned blocks use the
            // streaming buffers (single slices of column takes): those grow with the requests.
            prepare_raw(raw, range, with_values, s.index_type, s.value_type, &raw == &s.fill,
                        s.resident ? 0 : s.reserve_nnz, static_cast<std::uint64_t>(is_csr_ ? n_var_ : n_obs_), !no_transform_);
            reader_->read_block(range.nnz_begin, range.nnz(), raw.indices.data(), with_values ? raw.values.data() : nullptr,
                                s.values_as_double);
            profile_.read_seconds += seconds_between(t0, Clock::now());
        }
    }

    void BackedSparseMatrixOperator::read_ahead_(BlockPass* pass, std::size_t slot, BlockContent content) const noexcept {
        if (pass == nullptr || pass->plan == PrefetchPlan::Off) return;
        if (pass->slot != kNoSlot) {
            if (pass->slot == slot) return;
            pass->discard();
        }
        // Nothing is measured yet when the first block asks for the second.
        if (slot >= blocks_.size() || !pass->worthwhile()) return;
        BlockStream& s = *stream_;
        const Block& range = blocks_[slot];
        const bool with_values = content == BlockContent::Values;
        const std::uint64_t entry_bytes =
            backed::detail::raw_size(s.index_type) + (with_values ? backed::detail::raw_size(s.value_type) : 0);
        if (range.nnz() == 0 || range.nnz() < prefetch_min_bytes_ / entry_bytes) return;
        // Kept already: the block will not be read.
        if (s.resident && slot < s.kept.size() && s.kept[slot].valid() && (!with_values || s.kept[slot].has_values())) return;
        try {
            // The buffers are allocated here, not on the I/O thread: that thread only reads.
            prepare_raw(s.ahead, range, with_values, s.index_type, s.value_type, s.resident, s.reserve_nnz,
                        static_cast<std::uint64_t>(is_csr_ ? n_var_ : n_obs_), !no_transform_);
            pass->content = content;
            pass->io.start([reader = reader_.get(), begin = range.nnz_begin, count = range.nnz(),
                            indices = s.ahead.indices.data(), values = with_values ? s.ahead.values.data() : nullptr,
                            as_double = s.values_as_double, seconds = &pass->read_seconds, unbound = &pass->unbound] {
                if (!std::exchange(*unbound, true)) unbind_this_thread();
                const auto t0 = Clock::now();
                reader->read_block(begin, count, indices, values, as_double);
                *seconds = seconds_between(t0, Clock::now());
            });
            pass->slot = slot;
        } catch (...) {
            // No memory for the buffers or no thread: the block is read when it is due, and an
            // error that persists is reported there.
            s.ahead.release();
        }
    }

    // Decode the raw block `range` into `out`: on the calling thread or the team, outside the
    // HDF5 lock.
    void BackedSparseMatrixOperator::decode_(RawBlock& raw, const Block& range, BlockContent content,
                                             DecodedBlock& out) const {
        const bool with_values = content == BlockContent::Values;
        const auto started = Clock::now();
        backed::detail::decode_block(
            raw, decode_spec(is_csr_, n_obs_, n_var_, indptr_, row_scale_, has_row_scale_, apply_log1p_, log_scale_), content,
            out, execution_policy());
        profile_.decode_seconds += seconds_between(started, Clock::now());

        ++profile_.blocks_read;
        profile_.value_reads += with_values ? 1 : 0;
        profile_.nnz_read += range.nnz();
        profile_.bytes_read += range.nnz() * (backed::detail::raw_size(raw.index_type) +
                                              (with_values ? backed::detail::raw_size(raw.value_type) : 0));
        profile_.blocks_canonicalized += out.canonicalized() ? 1 : 0;
    }

    const DecodedBlock& BackedSparseMatrixOperator::keep_block_(std::size_t slot, BlockContent content, BlockPass* pass) const {
        BlockStream& s = *stream_;
        const Block& range = blocks_[slot];
        const bool with_values = content == BlockContent::Values;
        if (s.kept.empty()) s.kept.resize(blocks_.size());

        // Read: into buffers of this block's size. Then the next block, while this one is decoded.
        RawBlock& raw = s.fill;
        read_raw_(raw, range, content, slot, pass);
        read_ahead_(pass, slot + 1, content);

        // Decode into a block of its own. If the read or the decode throws, the slot keeps
        // what it had: nothing, or the pattern.
        DecodedBlock fresh;
        decode_(raw, range, content, fresh);

        DecodedBlock& kept = s.kept[slot];
        if (kept.valid()) {
            // A pattern that gives way to the block with values.
            s.kept_bytes -= kept.capacity_bytes();
            --s.kept_blocks;
            s.kept_value_blocks -= kept.has_values() ? 1 : 0;
        }
        kept = std::move(fresh);
        s.kept_bytes += kept.capacity_bytes();
        ++s.kept_blocks;
        s.kept_value_blocks += with_values ? 1 : 0;
        // Complete: nothing is read any more, so the scratch of the reads can go.
        if (s.kept_value_blocks == blocks_.size()) {
            s.fill.release();
            s.ahead.release();
        }
        return kept;
    }

    const DecodedBlock& BackedSparseMatrixOperator::load_block_(const Block& range, BlockContent content,
                                                                std::size_t slot, BlockPass* pass) const {
        ensure_open_("load_block");
        BlockStream& s = *stream_;
        ++profile_.blocks_loaded;
        const bool with_values = content == BlockContent::Values;

        // A planned block of a resident operator: the kept one, or read, decoded and kept.
        if (s.resident) {
            if (slot == kNoSlot) slot = plan_slot_(range);
            if (slot != kNoSlot) {
                if (slot < s.kept.size()) {
                    const DecodedBlock& kept = s.kept[slot];
                    if (kept.valid() && (!with_values || kept.has_values())) {
                        ++profile_.blocks_from_store;
                        return kept;
                    }
                }
                try {
                    return keep_block_(slot, content, pass);
                } catch (const std::bad_alloc&) {
                    // No memory for the store: free it and stream from now on. The block
                    // that failed has not reached its consumer; it is read below, through
                    // the streaming buffers, so the pass sees every block once. The read of
                    // the next block, if it has begun, is dropped first: it uses the store's
                    // buffers, and its block is read again when it is due.
                    if (pass != nullptr) pass->discard();
                    drop_store_();
                }
            }
        }

        if (s.block.valid() && s.block.outer_begin() == range.outer_begin && s.block.outer_end() == range.outer_end &&
            (!with_values || s.block.has_values())) {
            return s.block;
        }

        // From here on the buffers hold nothing until the decode has finished: a read or a
        // decode that throws leaves no block behind.
        backed::detail::recycle_buffers(s.block, s.raw);
        RawBlock& raw = s.raw;
        read_raw_(raw, range, content, slot, pass);
        read_ahead_(pass, slot + 1, content);
        decode_(raw, range, content, s.block);
        return s.block;
    }

    template <class Visit>
    void BackedSparseMatrixOperator::for_each_block_(BlockContent content, Visit&& visit) const {
        BlockPass pass;
        pass.plan = prefetch_plan_();
        for (std::size_t slot = 0; slot < blocks_.size(); ++slot) {
            // Outside every HDF5 section and OpenMP region: the poll may wait for a lock of
            // the host (the GIL), which a thread that holds the HDF5 mutex must never do.
            // Once per block also when the blocks come from the resident store.
            cancellation_point();
            const double read_before = profile_.read_seconds;
            const double decode_before = profile_.decode_seconds;
            const DecodedBlock& block = load_block_(blocks_[slot], content, slot, &pass);
            // Begun by the load, unless this block came from the store or the buffers.
            read_ahead_(&pass, slot + 1, content);
            const auto t0 = Clock::now();
            visit(block);
            const double visit_seconds = seconds_between(t0, Clock::now());
            profile_.visit_seconds += visit_seconds;
            pass.read_total += profile_.read_seconds - read_before;
            pass.work_total += profile_.decode_seconds - decode_before + visit_seconds;
        }
    }

    void BackedSparseMatrixOperator::for_each_block(const BlockVisitor& visitor, BlockContent content) const {
        ensure_open_("for_each_block");
        if (!visitor) {
            throw std::invalid_argument("BackedSparseMatrixOperator::for_each_block: empty visitor");
        }
        for_each_block_(content, visitor);
    }

    // ---- Products ----------------------------------------------------------------
    //
    // A block of the file is a block of kernels/sparse_kernels.hpp ("Blocks"): the kernel
    // called once per block, in file order, gives every output element the additions of the
    // whole-matrix kernel in the same order.
    //
    //   same format  (CSR: S X,  CSC: S' X): a block writes its own rows of Y.
    //   cross format (CSR: S' X, CSC: S X):  a block adds to an output that is stored by row
    //                                         and was zeroed before the first block; Y is its
    //                                         transpose.

    void BackedSparseMatrixOperator::matmat(const arma::mat& X, arma::mat& Y) const {
        // S is n_obs × n_var.  matmat: Y = S * X  (X (n_var × q) -> Y (n_obs × q)).
        ensure_open_("matmat");
        if (X.n_rows != n_var_) {
            throw std::runtime_error("BackedSparseMatrixOperator::matmat dimension mismatch");
        }
        product_(X, Y, false);
    }

    void BackedSparseMatrixOperator::rmatmat(const arma::mat& X, arma::mat& Y) const {
        // S is n_obs × n_var.  rmatmat: Y = S' * X  (X (n_obs × q) -> Y (n_var × q)).
        ensure_open_("rmatmat");
        if (X.n_rows != n_obs_) {
            throw std::runtime_error("BackedSparseMatrixOperator::rmatmat dimension mismatch");
        }
        product_(X, Y, true);
    }

    void BackedSparseMatrixOperator::product_(const arma::mat& X, arma::mat& Y, bool transpose) const {
        const arma::uword n_out = transpose ? n_var_ : n_obs_;
        const auto k = static_cast<std::int64_t>(X.n_cols);
        if (k == 0) {
            Y.zeros(n_out, 0);
            return;
        }
        // pol: once per product (packing X, the final transpose); block_pol: the kernel
        // calls, once per block.
        const ExecutionPolicy pol = execution_policy();
        const ExecutionPolicy block_pol = block_execution_policy();
        // The rows of X, packed once for all blocks (X itself for one column).
        const kernels::PackedRows xt = kernels::pack_rows(view_of(X), pol);
        arma::mat aliased;
        arma::mat& out = (&X == &Y) ? aliased : Y;

        const bool same_format = is_csr_ != transpose;
        if (same_format) {
            out.set_size(n_out, X.n_cols);
            for_each_block_(BlockContent::Values, [&](const DecodedBlock& block) {
                kernels::spmm_block(block.view(), xt.data(), k, transpose,
                                    kernels::BlockOutput{out.memptr() + block.outer_begin(), 1,
                                                         static_cast<std::int64_t>(n_out)},
                                    block_pol);
            });
        } else if (k == 1) {
            // A single column is stored by row already.
            out.zeros(n_out, 1);
            for_each_block_(BlockContent::Values, [&](const DecodedBlock& block) {
                kernels::spmm_block(block.view(), xt.data() + block.outer_begin(), 1, transpose,
                                    kernels::BlockOutput{out.memptr(), 1, 1}, block_pol);
            });
        } else {
            arma::mat by_row(X.n_cols, n_out, arma::fill::zeros);  // the transpose of Y
            for_each_block_(BlockContent::Values, [&](const DecodedBlock& block) {
                kernels::spmm_block(block.view(), xt.data() + static_cast<std::int64_t>(block.outer_begin()) * k, k,
                                    transpose, kernels::BlockOutput{by_row.memptr(), k, 1}, block_pol);
            });
            out.set_size(n_out, X.n_cols);
            materialize_into(dense_view_c(by_row.memptr(), static_cast<std::int64_t>(n_out), k), out.memptr(), pol);
        }
        if (&out != &Y) Y = std::move(aliased);
    }

    // Y = S P and Z = S' Y in one pass over a CSR file with rows >= cols
    // (normal_matmat_is_fused()), else the two products of the base class.
    //
    // Per block of rows, the two kernel calls that matmat and rmatmat make on that block:
    //   1. same format: the block's rows of Y = S P.  They are written by row
    //      (BlockOutput{rows, k, 1}), which is the layout the next call reads;
    //   2. cross format: Z += S_blk' Y_blk, added to an output that is stored by row, as in
    //      rmatmat.
    // Call 1 stores the accumulators that matmat stores in a column-major Y, and call 2 reads
    // the values that rmatmat packs from Y (pack_rows) and makes its additions in the order of
    // rmatmat, block after block.  So Y and Z have the bits of matmat(P, Y) and
    // rmatmat(Y, Z), for every blocking and thread count.
    //
    // A CSC file cannot do this: its blocks are columns, and a row of Y is complete only
    // after the last block.  A CSR file with fewer rows than columns could, with the same
    // bits, but keeps the two products: the operator must not report a fused pass there
    // (Halko's fused variant is another approximation for that shape), and what it reports
    // is what it does.
    void BackedSparseMatrixOperator::normal_matmat(const arma::mat& P, arma::mat& Y, arma::mat& Z) const {
        if (!normal_matmat_is_fused()) {
            MatrixOperator::normal_matmat(P, Y, Z);
            return;
        }
        ensure_open_("normal_matmat");
        if (P.n_rows != n_var_) {
            throw std::runtime_error("BackedSparseMatrixOperator::normal_matmat dimension mismatch");
        }
        const auto k = static_cast<std::int64_t>(P.n_cols);
        if (k == 0) {
            Y.zeros(n_obs_, 0);
            Z.zeros(n_var_, 0);
            return;
        }
        const ExecutionPolicy pol = execution_policy();
        const ExecutionPolicy block_pol = block_execution_policy();
        const kernels::PackedRows xt = kernels::pack_rows(view_of(P), pol);

        // Y by row (k x n_obs), from a cache line boundary as the packed rows of rmatmat
        // are, and Z by row (k x n_var), zeroed: every block adds to it.  Every row of Y is
        // written by the block that holds it.
        constexpr std::size_t line_doubles = 64 / sizeof(double);
        arma::vec y_storage(static_cast<arma::uword>(n_obs_) * P.n_cols + (line_doubles - 1), arma::fill::none);
        const std::size_t past = (reinterpret_cast<std::uintptr_t>(y_storage.memptr()) / sizeof(double)) % line_doubles;
        double* const y_rows = y_storage.memptr() + (past == 0 ? 0 : line_doubles - past);
        arma::mat z_rows(P.n_cols, n_var_, arma::fill::zeros);

        for_each_block_(BlockContent::Values, [&](const DecodedBlock& block) {
            double* const y_block = y_rows + static_cast<std::int64_t>(block.outer_begin()) * k;
            kernels::spmm_block(block.view(), xt.data(), k, false, kernels::BlockOutput{y_block, k, 1}, block_pol);
            kernels::spmm_block(block.view(), y_block, k, true, kernels::BlockOutput{z_rows.memptr(), k, 1},
                                block_pol);
        });

        // P is not read any more, so Y and Z may be P.
        Y.set_size(n_obs_, P.n_cols);
        materialize_into(dense_view_c(y_rows, static_cast<std::int64_t>(n_obs_), k), Y.memptr(), pol);
        Z.set_size(n_var_, static_cast<arma::uword>(k));
        materialize_into(dense_view_c(z_rows.memptr(), static_cast<std::int64_t>(n_var_), k), Z.memptr(), pol);
    }

    void BackedSparseMatrixOperator::rmatmat_indicator(const arma::imat& labels, const arma::uvec& n_levels,
                                                       arma::mat& Y) const {
        ensure_open_("rmatmat_indicator");
        // Checks the shapes and that every label is below its factor's level count, once.
        const arma::uword n_out = check_indicator_(labels, n_levels);
        Y.zeros(n_var_, n_out);
        if (Y.is_empty()) return;

        const arma::uword n_factors = labels.n_cols;
        arma::uvec first(n_factors, arma::fill::zeros);  // first column of Y of each factor
        for (arma::uword f = 1; f < n_factors; ++f) first(f) = first(f - 1) + n_levels(f - 1);
        const ExecutionPolicy pol = execution_policy();
        const ExecutionPolicy block_pol = block_execution_policy();
        const auto n_var = static_cast<std::int64_t>(n_var_);

        if (!is_csr_) {
            // Same format: the columns of a block are rows of Y.
            for_each_block_(BlockContent::Values, [&](const DecodedBlock& block) {
                for (arma::uword f = 0; f < n_factors; ++f) {
                    if (n_levels(f) == 0) continue;
                    kernels::group_sum_block(block.view(), labels.colptr(f), static_cast<std::int64_t>(n_levels(f)), 0,
                                             kernels::BlockOutput{Y.colptr(first(f)) + block.outer_begin(), 1, n_var},
                                             block_pol);
                }
            });
            return;
        }

        // Cross format: each factor adds to its own output, stored by row (levels x n_var).
        std::vector<arma::mat> by_row(n_factors);
        for (arma::uword f = 0; f < n_factors; ++f) {
            if (n_levels(f) > 0) by_row[f].zeros(n_levels(f), n_var_);
        }
        for_each_block_(BlockContent::Values, [&](const DecodedBlock& block) {
            for (arma::uword f = 0; f < n_factors; ++f) {
                if (n_levels(f) == 0) continue;
                const auto levels = static_cast<std::int64_t>(n_levels(f));
                kernels::group_sum_block(block.view(), labels.colptr(f) + block.outer_begin(), levels, 0,
                                         kernels::BlockOutput{by_row[f].memptr(), levels, 1}, block_pol);
            }
        });
        for (arma::uword f = 0; f < n_factors; ++f) {
            if (n_levels(f) == 0) continue;
            materialize_into(dense_view_c(by_row[f].memptr(), n_var, static_cast<std::int64_t>(n_levels(f))),
                             Y.colptr(first(f)), pol);
        }
    }

    // ---- rowStats implementation ------------------------------------------------

    void BackedSparseMatrixOperator::rowStats(
        arma::vec& row_sum, arma::vec& row_sum_sq, arma::vec& nnz) const {
        ensure_open_("rowStats");
        row_sum.zeros(n_obs_);
        row_sum_sq.zeros(n_obs_);
        nnz.zeros(n_obs_);
        if (n_obs_ == 0) return;
        const ExecutionPolicy pol = block_execution_policy();

        // Sums in stored order per row (kernels::sums_block): for a CSR file a block writes
        // its rows, for a CSC file it adds its columns' entries to the rows, block after block.
        for_each_block_(BlockContent::Values, [&](const DecodedBlock& block) {
            const SparseView& view = block.view();
            if (is_csr_) {
                const arma::uword row_start = block.outer_begin();
                kernels::sums_block(view, false, false, row_sum.memptr() + row_start, pol);
                kernels::sums_block(view, false, true, row_sum_sq.memptr() + row_start, pol);
                // The entries of a row are the difference of its offsets.
                double* counts = nnz.memptr() + row_start;
                backed::visit_typed(view, [&](const auto* indptr, const auto*, const auto*) {
                    const std::int64_t n_rows = view.rows;
                    for (std::int64_t r = 0; r < n_rows; ++r) counts[r] = static_cast<double>(indptr[r + 1] - indptr[r]);
                });
            } else {
                kernels::sums_block(view, false, false, row_sum.memptr(), pol);
                kernels::sums_block(view, false, true, row_sum_sq.memptr(), pol);
                // The pattern with implicit ones: each entry adds 1 to its row.
                kernels::sums_block(block.pattern(), false, false, nnz.memptr(), pol);
            }
        });
    }

    BackedSparseMatrixOperator::FilterStats BackedSparseMatrixOperator::filterStats(
        const arma::uvec& row_mask, const arma::uvec& col_mask, bool with_sums) const {
        ensure_open_("filterStats");
        if (row_mask.n_elem != n_obs_ || col_mask.n_elem != n_var_) {
            throw std::invalid_argument("BackedSparseMatrixOperator::filterStats: the masks have " +
                                        std::to_string(row_mask.n_elem) + " and " + std::to_string(col_mask.n_elem) +
                                        " elements for a " + std::to_string(n_obs_) + " x " + std::to_string(n_var_) +
                                        " matrix");
        }
        // Sums over one group that holds the selected columns (or rows). The kernel skips negative
        // labels, so an infinite value in a column that is not selected does not reach a sum.
        const auto labels_of = [](const arma::uvec& mask) {
            arma::ivec labels(mask.n_elem, arma::fill::value(-1));
            labels.elem(arma::find(mask)).zeros();
            return labels;
        };
        const arma::ivec row_labels = labels_of(row_mask);
        const arma::ivec col_labels = labels_of(col_mask);
        const ExecutionPolicy pol = block_execution_policy();

        FilterStats out;
        if (with_sums) out.row_sum.zeros(n_obs_);
        out.row_count.zeros(n_obs_);
        out.col_count.zeros(n_var_);

        struct DuplicateIndices {};
        try {
            for_each_block_(with_sums ? BlockContent::Values : BlockContent::Indices, [&](const DecodedBlock& block) {
                const SparseView pattern = block.pattern();
                if (static_cast<std::uint64_t>(pattern.nnz) != block.range().nnz()) throw DuplicateIndices{};
                // Per row (axis 1) or per column (axis 0). A block writes the outputs that are its
                // slices, and adds to the others, block after block.
                const auto add = [&](const SparseView& view, int axis, const arma::ivec& labels, arma::vec& y) {
                    const bool own_slices = is_csr_ == (axis == 1);
                    const auto first = static_cast<std::ptrdiff_t>(block.outer_begin());
                    kernels::group_sum_block(view, labels.memptr() + (own_slices ? 0 : first), 1, axis,
                                             kernels::BlockOutput{y.memptr() + (own_slices ? first : 0), 1, 1}, pol);
                };
                if (with_sums) add(block.view(), 1, col_labels, out.row_sum);
                add(pattern, 1, col_labels, out.row_count);
                add(pattern, 0, row_labels, out.col_count);
            });
        } catch (const DuplicateIndices&) {
            out = FilterStats{};
            out.has_duplicates = true;
            return out;
        }

        const arma::uvec other_rows = arma::find(row_mask == 0);
        if (with_sums) out.row_sum.elem(other_rows).zeros();
        out.row_count.elem(other_rows).zeros();
        out.col_count.elem(arma::find(col_mask == 0)).zeros();
        return out;
    }

} // namespace actionet
