// SPDX-License-Identifier: MIT
//
// Building blocks of the writers of persisted H5AD matrices (private header): value loops on
// the thread team, the float32 conversion of HDF5, and the pacing of the writeback.
//
// Requires HDF5.  Safe to include from translation units already gated by
// LIBACTIONET_WITH_HDF5.

#pragma once

#include "_h5_utils.hpp"
#include "core/execution_policy.hpp"
#include "core/parallel.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#endif

namespace actionet::detail::h5 {

    /// Bytes of all buffers of one batch of a transform, if the caller's limit is not lower
    /// and no compressed chunk is larger.
    /// Larger batches are not faster; with less than about 16 MB the team waits more than it
    /// works (P8, `plans/core_cleanup/P8_NORMALIZE_SPEEDUP_PLAN.md`).
    inline constexpr std::size_t kTransformBatchBytes = std::size_t{64} << 20;

    /// Values per task of a value loop, and values below which it runs on the calling thread
    /// (less than 1 ms of `log1p`).
    inline constexpr std::uint64_t kValueBlock = 32768;
    inline constexpr std::uint64_t kMinParallelValues = 65536;

    /// Output written between two waits of `WritebackPacer`, and between two `fsync` calls
    /// where it cannot start the writeback early.
    inline constexpr std::uint64_t kWritebackWindowBytes = std::uint64_t{256} << 20;
    inline constexpr std::uint64_t kIncrementalFsyncBytes = std::uint64_t{512} << 20;

    /// `double` to `float` as HDF5 converts on write: beyond the range of float a value becomes
    /// infinite.  A C cast rounds the values just above FLT_MAX down to FLT_MAX instead.
    inline float narrow_like_hdf5(double value) noexcept {
        constexpr double kMax = static_cast<double>(std::numeric_limits<float>::max());
        if (value > kMax) return std::numeric_limits<float>::infinity();
        if (value < -kMax) return -std::numeric_limits<float>::infinity();
        return static_cast<float>(value);
    }

    /// Run `body(block)` for the blocks `[0, n_blocks)`, which hold @p n_values values together:
    /// on the calling thread for few values, else on the team of @p pol.  With GNU OpenMP that is
    /// the whole team, never a part of it (`DECISIONS.md`, "Sparse SVD runs in one thread pool").
    ///
    /// No HDF5 call and no H5Guard inside @p body.  To report an error of the data, set a flag
    /// and throw after the loop, so that the message does not depend on the threads.
    template <class Body>
    void for_blocks(std::uint64_t n_blocks, std::uint64_t n_values, const ExecutionPolicy& pol, Body&& body) {
        if (n_blocks < 2 || n_values < kMinParallelValues || pol.resolved_threads() <= 1) {
            for (std::uint64_t block = 0; block < n_blocks; ++block) body(block);
            return;
        }
        ExecutionPolicy team = pol;
#if defined(ACTIONET_OPENMP_RUNTIME_LLVM) || defined(ACTIONET_OPENMP_RUNTIME_INTEL)
        team.n_threads = pol.resolved_threads(static_cast<std::int64_t>(n_blocks));
#endif
        parallel_for_safe(0, static_cast<std::ptrdiff_t>(n_blocks), team, Schedule::Static(),
                          [&](std::ptrdiff_t block) { body(static_cast<std::uint64_t>(block)); });
    }

    /// Run `body(begin, end)` over disjoint blocks that cover `[0, n)`, as `for_blocks` does.
    /// The result must not depend on the blocks.
    template <class Body>
    void for_value_blocks(std::uint64_t n, const ExecutionPolicy& pol, Body&& body) {
        for_blocks((n + kValueBlock - 1) / kValueBlock, n, pol, [&](std::uint64_t block) {
            body(block * kValueBlock, std::min(n, (block + 1) * kValueBlock));
        });
    }

    /// Keeps the unwritten output of a long write small without stopping for it.
    ///
    /// On Linux, every `wrote()` starts the writeback of what is dirty, and once per window it
    /// waits for the output up to the window before the last one, then drops that from the page
    /// cache.  At most two windows are dirty.  Elsewhere, or where the file system does not
    /// support this, `wrote()` calls `flush_and_fsync_file` every kIncrementalFsyncBytes.
    ///
    /// This is pacing, not durability: `sync_file_range` writes neither the metadata of the
    /// file nor the cache of the disk.  The caller still needs an fsync before it publishes the
    /// file.
    ///
    /// A failed write is thrown here.  It must not be ignored: Linux reports it once, and the
    /// final fsync could then succeed.
    class WritebackPacer {
    public:
        /// @param file  An open, writable file that outlives the pacer.
        explicit WritebackPacer(hid_t file, std::uint64_t window = kWritebackWindowBytes,
                                std::uint64_t fsync_every = kIncrementalFsyncBytes)
            : file_(file), window_(window), fsync_every_(fsync_every) {
#if defined(__linux__) && defined(SYNC_FILE_RANGE_WRITE)
            fd_ = posix_descriptor(file);
#endif
        }

        /// Call after each write, outside any H5Guard, with the bytes written.
        void wrote(std::uint64_t bytes) {
            since_ += bytes;
#if defined(__linux__) && defined(SYNC_FILE_RANGE_WRITE)
            if (fd_ >= 0) {
                if (!sync_range(0, 0, SYNC_FILE_RANGE_WRITE)) return;
                if (since_ >= window_) close_window();
                return;
            }
#endif
            if (since_ >= fsync_every_) {
                since_ = 0;
                (void)flush_and_fsync_file(file_, true);
            }
        }

        /// False where `wrote()` uses fsync.
        bool starts_early() const noexcept { return fd_ >= 0; }

    private:
#if defined(__linux__) && defined(SYNC_FILE_RANGE_WRITE)
        // False, for good, if the file system does not support the call.
        bool sync_range(off_t offset, off_t bytes, unsigned int flags) {
            int status = 0;
            do {
                status = ::sync_file_range(fd_, offset, bytes, flags);
            } while (status != 0 && errno == EINTR);
            if (status == 0) return true;
            if (!sync_is_unsupported(errno)) throw_sync_error(errno);
            fd_ = -1;
            return false;
        }

        void close_window() {
            since_ = 0;
            struct stat info {};
            if (::fstat(fd_, &info) != 0) throw_sync_error(errno);
            if (last_ > 0) {
                if (!sync_range(0, last_,
                                SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER)) {
                    return;
                }
                // The pages are clean now.  A hint; failure only keeps them cached.
                if (last_ > dropped_) (void)::posix_fadvise(fd_, dropped_, last_ - dropped_, POSIX_FADV_DONTNEED);
                dropped_ = last_;
            }
            last_ = info.st_size;
        }

        off_t dropped_ = 0;  // [0, dropped_) is written and out of the page cache
        off_t last_ = 0;     // end of the file when the last window closed
#endif
        hid_t file_;
        std::uint64_t window_;
        std::uint64_t fsync_every_;
        std::uint64_t since_ = 0;
        int fd_ = -1;
    };

} // namespace actionet::detail::h5
