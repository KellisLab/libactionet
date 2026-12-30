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
// core/views_arma.hpp, or the index scan of take_columns_dense_csr_.  Each
// runs on the calling thread or, with GNU OpenMP, on the operator's whole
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

    // HDF5 point selection over a contiguous dataset turns into one data-sieve
    // read per touched block (kOperatorSieveBytes, 4 KiB). At atlas scale,
    // millions of otherwise efficient 4 KiB reads lose badly to one sequential
    // pass on cold or network-backed storage. Reserve point reads for
    // genuinely sparse hits; broader feature sets use the compact index scan
    // plus one sequential value read.
    constexpr double kPointReadMaxBlockFraction = 0.05;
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

    void BackedSparseMatrixOperator::take_columns_dense_csr_(
        const arma::uvec& col_indices,
        const arma::uvec& row_indices,
        arma::mat& out) const {

        const arma::uword n_sel_cols = col_indices.n_elem;
        const bool all_rows = row_indices.is_empty();
        const arma::uword n_sel_rows = all_rows ? n_obs_ : row_indices.n_elem;

        out.zeros(n_sel_rows, n_sel_cols);
        if (n_sel_cols == 0 || n_sel_rows == 0) {
            return;
        }

        // Build col -> output-position lookup (sentinel = n_sel_cols means "skip").
        std::vector<arma::uword> col_map(static_cast<size_t>(n_var_), n_sel_cols);
        for (arma::uword j = 0; j < n_sel_cols; ++j) {
            const arma::uword c = col_indices(j);
            if (col_map[c] == n_sel_cols) {
                col_map[c] = j;
            }
        }

        struct Match {
            hsize_t position;
            arma::uword source_row;
            arma::uword output_row;
            arma::uword output_col;
        };

        // Scans the indices of rows [row_start, row_end) at the width of the file and
        // collects the entries of the selected rows and columns. Returns false if a
        // scanned row is not canonical (its indices do not increase): the caller then
        // takes the block through the decode, which canonicalizes it.
        auto read_matches = [&](arma::uword row_start,
                                arma::uword row_end,
                                const std::vector<arma::uword>* row_map,
                                arma::uword missing_row,
                                std::vector<Match>& matches) -> bool {
            const unsigned long long nnz_start = indptr_[row_start];
            const unsigned long long nnz_end = indptr_[row_end];
            const unsigned long long nnz_count = nnz_end - nnz_start;
            matches.clear();
            if (nnz_count == 0) {
                return true;
            }
            std::atomic<bool> not_canonical{false};

            auto collect = [&](const auto& raw_indices) {
                using RawIndex = typename std::decay_t<decltype(raw_indices)>::value_type;
                // One thread below kMinParallelScan entries, else the whole team (GNU
                // OpenMP; LLVM and Intel: a thread per kScanEntriesPerThread entries).
                // Static chunks of rows in thread order, so the matches, joined in
                // thread order, are in row order for every team size.
                ExecutionPolicy scan_policy = execution_policy();
                if (nnz_count < kMinParallelScan || row_end - row_start < 2) {
                    scan_policy.n_threads = 1;
                }
#if defined(ACTIONET_OPENMP_RUNTIME_LLVM) || defined(ACTIONET_OPENMP_RUNTIME_INTEL)
                else {
                    scan_policy.n_threads = scan_policy.resolved_threads(static_cast<std::int64_t>(
                        std::min<unsigned long long>(row_end - row_start, nnz_count / kScanEntriesPerThread)));
                }
#endif
                const int threads_use = scan_policy.resolved_threads();
                std::vector<std::vector<Match>> thread_matches(static_cast<size_t>(threads_use));
                std::atomic<bool> invalid_index{false};

                ParallelGuard guard(scan_policy);
                #pragma omp parallel num_threads(threads_use)
                {
                    ParallelGuard::Worker worker(guard);
                    auto& local_matches = thread_matches[static_cast<size_t>(omp_get_thread_num())];

                    #pragma omp for nowait schedule(static)
                    for (arma::sword rs = static_cast<arma::sword>(row_start);
                         rs < static_cast<arma::sword>(row_end);
                         ++rs) {
                        worker.run([&] {
                            const arma::uword r = static_cast<arma::uword>(rs);
                            const arma::uword output_row =
                                row_map == nullptr
                                    ? r
                                    : (*row_map)[static_cast<size_t>(r)];
                            if (output_row == missing_row) {
                                return;
                            }
                            const unsigned long long local_start =
                                indptr_[r] - nnz_start;
                            const unsigned long long local_end =
                                indptr_[r + 1] - nnz_start;
                            bool increasing = true;
                            for (unsigned long long p = local_start;
                                 p < local_end;
                                 ++p) {
                                const RawIndex raw =
                                    raw_indices[static_cast<size_t>(p)];
                                if (p > local_start &&
                                    !(raw_indices[static_cast<size_t>(p - 1)] < raw)) {
                                    increasing = false;
                                }
                                if constexpr (std::is_signed_v<RawIndex>) {
                                    if (raw < 0) {
                                        invalid_index.store(
                                            true, std::memory_order_relaxed);
                                        continue;
                                    }
                                }
                                const auto as_unsigned =
                                    static_cast<unsigned long long>(raw);
                                if (as_unsigned >=
                                    static_cast<unsigned long long>(n_var_)) {
                                    invalid_index.store(
                                        true, std::memory_order_relaxed);
                                    continue;
                                }
                                const arma::uword output_col =
                                    col_map[static_cast<size_t>(as_unsigned)];
                                if (output_col != n_sel_cols) {
                                    local_matches.push_back(Match{
                                        static_cast<hsize_t>(nnz_start + p),
                                        r,
                                        output_row,
                                        output_col});
                                }
                            }
                            if (!increasing) {
                                not_canonical.store(true, std::memory_order_relaxed);
                            }
                        });
                    }
                    worker.finish();
                }
                guard.rethrow();

                check_h5(
                    !invalid_index.load(std::memory_order_relaxed),
                    "Sparse column index is negative or exceeds matrix shape");
                size_t total_matches = 0;
                for (const auto& local_matches : thread_matches) {
                    total_matches += local_matches.size();
                }
                matches.reserve(total_matches);
                for (auto& local_matches : thread_matches) {
                    matches.insert(
                        matches.end(),
                        std::make_move_iterator(local_matches.begin()),
                        std::make_move_iterator(local_matches.end()));
                }
            };

            // The read is one guarded section; the parallel scan in
            // collect() runs after it.
            if (reader_->indices_item_size() <= 4) {
                if (reader_->indices_are_signed()) {
                    collect(reader_->read_indices_as<std::int32_t>(
                        nnz_start,
                        nnz_count,
                        "Failed to read compact signed sparse indices"));
                } else {
                    collect(reader_->read_indices_as<std::uint32_t>(
                        nnz_start,
                        nnz_count,
                        "Failed to read compact unsigned sparse indices"));
                }
            } else if (reader_->indices_are_signed()) {
                collect(reader_->read_indices_as<std::int64_t>(
                    nnz_start,
                    nnz_count,
                    "Failed to read signed sparse indices"));
            } else {
                collect(reader_->read_indices_as<std::uint64_t>(
                    nnz_start,
                    nnz_count,
                    "Failed to read unsigned sparse indices"));
            }
            return !not_canonical.load(std::memory_order_relaxed);
        };

        const hsize_t data_io_block_elements = reader_->data_io_block_elements();
        const H5D_layout_t data_layout = reader_->data_layout();
        auto materialize_matches = [&](const std::vector<Match>& matches,
                                       unsigned long long nnz_start,
                                       unsigned long long nnz_end) {
            if (matches.empty()) {
                return;
            }

            const hsize_t first_block =
                matches.front().position / data_io_block_elements;
            hsize_t previous_block = first_block;
            unsigned long long touched_blocks = 1;
            for (size_t i = 1; i < matches.size(); ++i) {
                const hsize_t block =
                    matches[i].position / data_io_block_elements;
                if (block != previous_block) {
                    ++touched_blocks;
                    previous_block = block;
                }
            }

            const hsize_t source_first_block =
                static_cast<hsize_t>(nnz_start) / data_io_block_elements;
            const hsize_t source_last_block =
                static_cast<hsize_t>(nnz_end - 1) / data_io_block_elements;
            const unsigned long long source_blocks =
                static_cast<unsigned long long>(
                    source_last_block - source_first_block + 1);
            const bool use_points =
                data_layout != H5D_COMPACT &&
                static_cast<double>(touched_blocks) <=
                    kPointReadMaxBlockFraction *
                        static_cast<double>(source_blocks);

            std::vector<double> values;
            if (use_points) {
                std::vector<hsize_t> positions;
                positions.reserve(matches.size());
                for (const Match& match : matches) {
                    positions.push_back(match.position);
                }
                reader_->read_data_points_double(positions, values);
                for (size_t i = 0; i < matches.size(); ++i) {
                    const Match& match = matches[i];
                    out(match.output_row, match.output_col) =
                        transform_value_(match.source_row, values[i]);
                }
            } else {
                reader_->read_data_double(nnz_start, nnz_end - nnz_start, values);
                for (const Match& match : matches) {
                    out(match.output_row, match.output_col) =
                        transform_value_(
                            match.source_row,
                            values[static_cast<size_t>(
                                match.position - static_cast<hsize_t>(nnz_start))]);
                }
            }
        };

        // The selected entries of the rows of `block` into `out`. A row goes to output
        // row `*fixed_output_row`, or to its slot in `row_map` (`missing_row`: not
        // selected), or to its own index.
        std::vector<Match> matches;
        auto take_block = [&](const Block& block,
                              const std::vector<arma::uword>* row_map,
                              arma::uword missing_row,
                              const arma::uword* fixed_output_row) {
            const bool canonical = read_matches(
                static_cast<arma::uword>(block.outer_begin),
                static_cast<arma::uword>(block.outer_end),
                row_map,
                missing_row,
                matches);
            if (canonical) {
                if (fixed_output_row != nullptr) {
                    for (Match& match : matches) {
                        match.output_row = *fixed_output_row;
                    }
                }
                materialize_matches(matches, block.nnz_begin, block.nnz_end);
                return;
            }
            // Not canonical: the decoded block has its duplicates summed before the
            // transform, which the point reads above cannot do.
            const DecodedBlock& decoded = load_block_(block, BlockContent::Values);
            const std::int64_t n_rows = decoded.view().rows;
            backed::visit_typed(decoded.view(), [&](const auto* indptr, const auto* indices, const auto* values) {
                for (std::int64_t i = 0; i < n_rows; ++i) {
                    const arma::uword r = static_cast<arma::uword>(block.outer_begin) + static_cast<arma::uword>(i);
                    const arma::uword output_row =
                        fixed_output_row != nullptr ? *fixed_output_row
                                                    : (row_map == nullptr ? r : (*row_map)[static_cast<size_t>(r)]);
                    if (output_row == missing_row) continue;
                    for (auto p = indptr[i]; p < indptr[i + 1]; ++p) {
                        const arma::uword output_col = col_map[static_cast<size_t>(indices[p])];
                        if (output_col != n_sel_cols) {
                            out(output_row, output_col) = static_cast<double>(values[p]);
                        }
                    }
                }
            });
        };

        if (all_rows) {
            for (const Block& block : blocks_) {
                cancellation_point();
                take_block(block, nullptr, n_obs_, nullptr);
            }
        } else if (n_sel_rows <= kDirectSelectedRowLimit) {
            // Sparse row requests should not pay for a complete CSR scan.
            // Sort request slots by source row, read each unique row once,
            // and copy it into duplicate output slots in request order.
            std::vector<arma::uword> order(static_cast<size_t>(n_sel_rows));
            std::iota(order.begin(), order.end(), arma::uword{0});
            std::stable_sort(
                order.begin(),
                order.end(),
                [&](arma::uword lhs, arma::uword rhs) {
                    return row_indices(lhs) < row_indices(rhs);
                });

            size_t cursor = 0;
            while (cursor < order.size()) {
                const arma::uword source_row = row_indices(order[cursor]);
                const arma::uword first_output_row = order[cursor];
                cancellation_point();
                take_block(Block{source_row, source_row + 1, indptr_[source_row], indptr_[source_row + 1]},
                           nullptr, n_obs_, &first_output_row);

                size_t next = cursor + 1;
                while (next < order.size() &&
                       row_indices(order[next]) == source_row) {
                    out.row(order[next]) = out.row(first_output_row);
                    ++next;
                }
                cursor = next;
            }
        } else {
            // Large arbitrary row requests amortize better through one full
            // index scan. Keep only the first output slot in the lookup and
            // restore duplicate rows after the scan.
            std::vector<arma::uword> row_map(
                static_cast<size_t>(n_obs_), n_sel_rows);
            for (arma::uword i = 0; i < n_sel_rows; ++i) {
                if (row_map[static_cast<size_t>(row_indices(i))] == n_sel_rows) {
                    row_map[static_cast<size_t>(row_indices(i))] = i;
                }
            }

            for (const Block& block : blocks_) {
                cancellation_point();
                take_block(block, &row_map, n_sel_rows, nullptr);
            }

            for (arma::uword i = 0; i < n_sel_rows; ++i) {
                const arma::uword first =
                    row_map[static_cast<size_t>(row_indices(i))];
                if (first != i) {
                    out.row(i) = out.row(first);
                }
            }
        }

        // Handle duplicate columns: copy first-match values.
        for (arma::uword j = 0; j < n_sel_cols; ++j) {
            const arma::uword c = col_indices(j);
            if (col_map[c] != j) {
                out.col(j) = out.col(col_map[c]);
            }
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
            take_columns_dense_csr_(col_indices, row_indices, out);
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

        const arma::uword n_sel_cols = col_indices.n_elem;
        const bool all_rows = row_indices.is_empty();
        const arma::uword n_sel_rows = all_rows ? n_obs_ : row_indices.n_elem;

        // Build an inverse map ``src_col -> [output slot indices]`` so we
        // can emit one triplet per output slot per stored NNZ in a single
        // pass.  This replaces the previous O(D · T) post-hoc duplicate
        // expansion (D = number of duplicate slots, T = total triplets),
        // which pathologically blew up for wide gene-set queries.
        std::vector<std::vector<arma::uword>> col_to_slots(
            static_cast<size_t>(n_var_));
        for (arma::uword j = 0; j < n_sel_cols; ++j) {
            col_to_slots[static_cast<size_t>(col_indices(j))].push_back(j);
        }

        // Mirror the inverse map on the row axis so a source row selected more
        // than once scatters to every requested output slot (matching the
        // dense path and the ordered/duplicate-preservation contract). When
        // all rows are taken, the identity map is implied and row_to_slots is
        // left empty.
        std::vector<std::vector<arma::uword>> row_to_slots;
        if (!all_rows) {
            row_to_slots.assign(static_cast<size_t>(n_obs_), {});
            for (arma::uword i = 0; i < n_sel_rows; ++i) {
                row_to_slots[static_cast<size_t>(row_indices(i))].push_back(i);
            }
        }

        // Collect triplets then batch-construct.
        std::vector<arma::uword> trip_rows;
        std::vector<arma::uword> trip_cols;
        std::vector<double> trip_vals;

        // One stored entry (row, col) with its transformed value, to every output slot.
        const auto emit = [&](arma::uword row, const std::vector<arma::uword>& col_slots, double v) {
            if (v == 0.0) return;
            if (all_rows) {
                for (arma::uword out_col : col_slots) {
                    trip_rows.push_back(row);
                    trip_cols.push_back(out_col);
                    trip_vals.push_back(v);
                }
            } else {
                for (arma::uword out_row : row_to_slots[static_cast<size_t>(row)]) {
                    for (arma::uword out_col : col_slots) {
                        trip_rows.push_back(out_row);
                        trip_cols.push_back(out_col);
                        trip_vals.push_back(v);
                    }
                }
            }
        };

        if (is_csr_) {
            // The planned blocks, which are bounded by the byte budget, so a
            // dense band cannot blow the buffers.
            for (const Block& range : blocks_) {
                if (range.nnz() == 0) continue;

                cancellation_point();
                const DecodedBlock& block = load_block_(range, BlockContent::Values);
                const arma::uword row_start = range.outer_begin;
                const std::int64_t n_rows = block.view().rows;
                backed::visit_typed(block.view(), [&](const auto* indptr, const auto* indices, const auto* values) {
                    for (std::int64_t i = 0; i < n_rows; ++i) {
                        const arma::uword r = row_start + static_cast<arma::uword>(i);
                        // Skip rows that no output slot maps back to.
                        if (!all_rows && row_to_slots[static_cast<size_t>(r)].empty()) continue;
                        for (auto p = indptr[i]; p < indptr[i + 1]; ++p) {
                            const auto& slots = col_to_slots[static_cast<size_t>(indices[p])];
                            if (slots.empty()) continue;
                            emit(r, slots, static_cast<double>(values[p]));
                        }
                    }
                });
            }
        } else {
            // CSC path — dedupe requested columns before the disk sweep so
            // repeated references to the same column read from HDF5 only once.
            std::vector<arma::uword> unique_cols;
            unique_cols.reserve(n_sel_cols);
            for (arma::uword c = 0; c < n_var_; ++c) {
                if (!col_to_slots[static_cast<size_t>(c)].empty()) {
                    unique_cols.push_back(c);
                }
            }

            for (arma::uword c : unique_cols) {
                const Block column{c, c + 1, indptr_[c], indptr_[c + 1]};
                if (column.nnz() == 0) continue;

                cancellation_point();
                const DecodedBlock& block = load_block_(column, BlockContent::Values);
                const std::int64_t nnz = block.view().nnz;
                const auto& slots = col_to_slots[static_cast<size_t>(c)];
                backed::visit_typed(block.view(), [&](const auto*, const auto* indices, const auto* values) {
                    for (std::int64_t p = 0; p < nnz; ++p) {
                        emit(static_cast<arma::uword>(indices[p]), slots, static_cast<double>(values[p]));
                    }
                });
            }
        }

        if (trip_vals.empty()) {
            return arma::sp_mat(n_sel_rows, n_sel_cols);
        }

        arma::umat locations(2, trip_vals.size());
        for (size_t t = 0; t < trip_vals.size(); ++t) {
            locations(0, t) = trip_rows[t];
            locations(1, t) = trip_cols[t];
        }
        arma::vec values(trip_vals.data(), trip_vals.size(), /*copy_aux_mem=*/true);

        return arma::sp_mat(/*add_values=*/true, locations, values,
                            n_sel_rows, n_sel_cols, /*sort_locations=*/true);
    }

} // namespace actionet
