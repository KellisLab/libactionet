#include "io/backed_h5ad/backed_sparse_matrix_operator.hpp"
#include "io/backed_h5ad/h5ad_matrix_io.hpp"

#include "_h5_utils.hpp"
#include "block_decode.hpp"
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
// (block_decode.cpp), a kernel (kernels/sparse_kernels.hpp), a copy of
// core/views_arma.hpp, or the index scan of the column takes (scan_rows_).
// Each runs on the calling thread or, with GNU OpenMP, on the operator's whole
// team: libgomp ends and creates threads when the team size changes between
// regions.

namespace {
    using actionet::detail::h5::check_h5;
    using actionet::detail::h5::NumericType;
    using actionet::detail::h5::SparseChunkReader;
    using actionet::backed::Block;
    using actionet::backed::BlockContent;
    using actionet::backed::DecodedBlock;
    using actionet::backed::detail::RawBlock;
    using actionet::backed::detail::RawType;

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

    using Clock = std::chrono::steady_clock;

    double seconds_between(Clock::time_point from, Clock::time_point to) {
        return std::chrono::duration<double>(to - from).count();
    }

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
    // The buffers of the block source.
    //
    // Streaming: `raw` is what a read fills and `block` is the one decoded block; both are
    // sized once for the largest planned block and reused.
    //
    // Resident (`resident`): `kept` has one slot per planned block, in plan order. A slot
    // holds nothing until its block is decoded; then it owns that block's arrays, each
    // allocated for exactly that block, so the bytes held are the bytes decoded. `fill` is the
    // raw block of the reads that fill the store: an array that is decoded in place is
    // allocated anew for every read and moves into the kept block; the others are scratch,
    // freed when every block is kept with its values. Requests that are not planned blocks
    // use `raw` and `block`.
    //
    // Prefetch: `ahead` is the raw block that the I/O thread of a pass fills while the calling
    // thread decodes the one before. When its block is due it changes places with `raw` (or
    // `fill`), whose buffers the next read then gets.
    struct BackedSparseMatrixOperator::BlockStream {
        RawBlock raw;
        DecodedBlock block;
        RawType index_type = RawType::I32;
        RawType value_type = RawType::F64;
        // `data` has a type the decode does not read: HDF5 converts it to double.
        bool values_as_double = false;
        // Nonzeros of the largest planned block: the buffers are sized for it once.
        std::uint64_t reserve_nnz = 0;

        // True while decoded planned blocks are kept. Set at construction from the budget;
        // cleared for good when an allocation for the store fails.
        bool resident = false;
        std::vector<DecodedBlock> kept;
        RawBlock fill;
        RawBlock ahead;
        std::uint64_t kept_blocks = 0;        // slots that hold a block
        std::uint64_t kept_value_blocks = 0;  // of those, with values
        std::uint64_t kept_bytes = 0;         // bytes of their buffers
    };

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
          chunk_size_(std::max<arma::uword>(1, chunk_size)),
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
        plan.chunk_size = static_cast<std::uint64_t>(chunk_size_);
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
        if (stream_->resident || team < backed::kPrefetchMinFullTeam) return PrefetchPlan::Off;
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
        const auto t1 = Clock::now();
        DecodedBlock fresh;
        backed::detail::decode_block(
            raw, decode_spec(is_csr_, n_obs_, n_var_, indptr_, row_scale_, has_row_scale_, apply_log1p_, log_scale_), content,
            fresh, execution_policy());
        const auto t2 = Clock::now();

        ++profile_.blocks_read;
        profile_.value_reads += with_values ? 1 : 0;
        profile_.nnz_read += range.nnz();
        profile_.bytes_read += range.nnz() * (backed::detail::raw_size(raw.index_type) +
                                              (with_values ? backed::detail::raw_size(raw.value_type) : 0));
        profile_.blocks_canonicalized += fresh.canonicalized() ? 1 : 0;
        profile_.decode_seconds += seconds_between(t1, t2);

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
        const auto t1 = Clock::now();

        // Decode: on the calling thread or the team, outside the HDF5 lock.
        backed::detail::decode_block(
            raw, decode_spec(is_csr_, n_obs_, n_var_, indptr_, row_scale_, has_row_scale_, apply_log1p_, log_scale_), content,
            s.block, execution_policy());
        const auto t2 = Clock::now();

        ++profile_.blocks_read;
        profile_.value_reads += with_values ? 1 : 0;
        profile_.nnz_read += range.nnz();
        profile_.bytes_read += range.nnz() * (backed::detail::raw_size(raw.index_type) +
                                              (with_values ? backed::detail::raw_size(raw.value_type) : 0));
        profile_.blocks_canonicalized += s.block.canonicalized() ? 1 : 0;
        profile_.decode_seconds += seconds_between(t1, t2);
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

    void BackedSparseMatrixOperator::take_columns_dense_csc_(
        const arma::uvec& col_indices,
        const arma::uvec& row_indices,
        arma::mat& out) const {

        const arma::uword n_sel_cols = col_indices.n_elem;
        const bool all_rows = row_indices.is_empty();
        const arma::uword n_sel_rows = all_rows ? n_obs_ : row_indices.n_elem;

        out.zeros(n_sel_rows, n_sel_cols);

        // Build row -> output-position lookup when row_indices is given.
        std::vector<arma::uword> row_map;
        if (!all_rows) {
            row_map.assign(static_cast<size_t>(n_obs_), n_sel_rows);
            for (arma::uword i = 0; i < n_sel_rows; ++i) {
                const arma::uword r = row_indices(i);
                if (row_map[r] == n_sel_rows) {
                    row_map[r] = i;
                }
            }
        }

        // CSC: each requested column is a block of one outer slice, decoded
        // (and transformed) by the block source.
        for (arma::uword j = 0; j < n_sel_cols; ++j) {
            const arma::uword c = col_indices(j);
            const Block column{c, c + 1, indptr_[c], indptr_[c + 1]};
            if (column.nnz() == 0) continue;

            cancellation_point();
            const DecodedBlock& block = load_block_(column, BlockContent::Values);
            const std::int64_t nnz = block.view().nnz;
            backed::visit_typed(block.view(), [&](const auto*, const auto* indices, const auto* values) {
                for (std::int64_t p = 0; p < nnz; ++p) {
                    const arma::uword row = static_cast<arma::uword>(indices[p]);
                    const arma::uword out_row = all_rows ? row : row_map[row];
                    if (out_row == n_sel_rows) continue;
                    out(out_row, j) = static_cast<double>(values[p]);
                }
            });
        }

        if (!all_rows) {
            for (arma::uword i = 0; i < n_sel_rows; ++i) {
                const arma::uword first = row_map[row_indices(i)];
                if (first != i) {
                    out.row(i) = out.row(first);
                }
            }
        }
    }

    arma::mat BackedSparseMatrixOperator::takeColumnsDense(
        const arma::uvec& col_indices,
        const arma::uvec& row_indices) const {

        ensure_open_("takeColumnsDense");
        for (arma::uword i = 0; i < col_indices.n_elem; ++i) {
            if (col_indices(i) >= n_var_) {
                throw std::out_of_range(
                    "BackedSparseMatrixOperator::takeColumnsDense column index out of range");
            }
        }
        for (arma::uword i = 0; i < row_indices.n_elem; ++i) {
            if (row_indices(i) >= n_obs_) {
                throw std::out_of_range(
                    "BackedSparseMatrixOperator::takeColumnsDense row index out of range");
            }
        }

        arma::mat out;
        if (is_csr_) {
            out.zeros(row_indices.is_empty() ? n_obs_ : row_indices.n_elem, col_indices.n_elem);
            if (out.is_empty()) return out;
            ColumnTake take;
            take.cols = OutputSlots(n_var_, col_indices);
            take.scan_reports_invalid = true;
            take_columns_csr_(take, row_indices, [&](const ColumnTake& step) {
                step.for_each_target([&](arma::uword row, arma::uword col, double v) { out.at(row, col) = v; });
            });
        } else {
            take_columns_dense_csc_(col_indices, row_indices, out);
        }
        return out;
    }

    arma::sp_mat BackedSparseMatrixOperator::takeColumnsSparse(
        const arma::uvec& col_indices,
        const arma::uvec& row_indices) const {

        ensure_open_("takeColumnsSparse");
        for (arma::uword i = 0; i < col_indices.n_elem; ++i) {
            if (col_indices(i) >= n_var_) {
                throw std::out_of_range(
                    "BackedSparseMatrixOperator::takeColumnsSparse column index out of range");
            }
        }
        for (arma::uword i = 0; i < row_indices.n_elem; ++i) {
            if (row_indices(i) >= n_obs_) {
                throw std::out_of_range(
                    "BackedSparseMatrixOperator::takeColumnsSparse row index out of range");
            }
        }

        const bool all_rows = row_indices.is_empty();
        const arma::uword n_sel_rows = all_rows ? n_obs_ : row_indices.n_elem;
        SparseEntries entries(col_indices.n_elem);
        const OutputSlots cols(n_var_, col_indices);
        if (is_csr_) {
            ColumnTake take;
            take.cols = cols;
            take.fill_store = true;
            take_columns_csr_(take, row_indices, [&](const ColumnTake& step) {
                step.for_each_target([&](arma::uword row, arma::uword col, double v) { entries.add(row, col, v); });
            });
            return entries.finish(n_sel_rows, all_rows);
        }

        // CSC: each requested column is a block of one slice, read once however often it is
        // requested.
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
                            entries.add(row, out_col, v);
                        } else {
                            rows.for_each_from(rows.first()[row],
                                               [&](arma::uword out_row) { entries.add(out_row, out_col, v); });
                        }
                    }
                });
            });
        }
        return entries.finish(n_sel_rows, all_rows);
    }

} // namespace actionet
