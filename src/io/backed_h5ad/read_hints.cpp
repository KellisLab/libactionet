// SPDX-License-Identifier: MIT

#include "read_hints.hpp"

#include <algorithm>

#if defined(__linux__) && defined(POSIX_FADV_WILLNEED)
#define ACTIONET_READ_HINTS 1
#include <sys/uio.h>
#endif

// H5Dchunk_iter. The older H5Dget_chunk_info finds one chunk by going through all before it.
#if H5_VERSION_GE(1, 14, 0) || (H5_VERS_MAJOR == 1 && H5_VERS_MINOR == 12 && H5_VERS_RELEASE >= 3) || \
    (H5_VERS_MAJOR == 1 && H5_VERS_MINOR == 10 && H5_VERS_RELEASE >= 10)
#define ACTIONET_HDF5_LISTS_CHUNKS 1
#endif

namespace actionet::detail::h5 {

    namespace {
        // One request. Linux reads at most max(read_ahead_kb, max_sectors_kb) of the disk per
        // call and ignores the rest; 128 kB is the default of the first.
        constexpr std::uint64_t kRequestBytes = std::uint64_t{128} << 10;

        // A stretch of the file whose last byte is in the page cache is taken to be there as a
        // whole. This costs a sixteenth of asking for it, in every pass over a cached file.
        constexpr std::uint64_t kProbedBytes = std::uint64_t{1} << 20;

        // HDF5 fills its sieve buffer for a shorter read of contiguous data and, since 2.1, of a
        // chunk that is not in the chunk cache.
        constexpr bool kSievesChunks = H5_VERSION_GE(2, 1, 0);

        // Datasets with more chunks (64 MB of addresses) get no hints.
        [[maybe_unused]] constexpr std::uint64_t kMaxChunks = std::uint64_t{1} << 22;
    } // namespace

    bool ReadHints::supported(bool chunked) noexcept {
#if !defined(ACTIONET_READ_HINTS)
        (void)chunked;
        return false;
#elif defined(ACTIONET_HDF5_LISTS_CHUNKS)
        (void)chunked;
        return true;
#else
        return !chunked;
#endif
    }

    ReadHints::ReadHints(hid_t dataset, std::uint64_t lookup_bytes) : lookup_bytes_(lookup_bytes) {
#if defined(ACTIONET_READ_HINTS)
        const H5Guard guard;
        // What cannot be described gets no hints; its errors belong to the reads.
        H5E_BEGIN_TRY {
            try {
                describe(dataset);
            } catch (...) {
                fd_ = -1;
            }
        } H5E_END_TRY
#else
        (void)dataset;
#endif
    }

    void ReadHints::describe(hid_t dataset) {
        const File file(H5Iget_file_id(dataset));
        const Property file_access(H5Fget_access_plist(file.get()));
        const Property file_creation(H5Fget_create_plist(file.get()));
        const Property dcpl(H5Dget_create_plist(dataset));
        const Type type(H5Dget_type(dataset));
        if (!file || !file_access || !file_creation || !dcpl || !type) return;
        // The addresses count from the end of a user block.
        hsize_t user_block = 1;
        if (H5Pget_driver(file_access.get()) != H5FD_SEC2 || H5Pget_userblock(file_creation.get(), &user_block) < 0 ||
            user_block != 0) {
            return;
        }
        const std::vector<hsize_t> dims = dataset_shape(dataset);
        if (dims.empty() || std::find(dims.begin(), dims.end(), hsize_t{0}) != dims.end()) return;
        rows_ = dims[0];
        row_bytes_ = H5Tget_size(type.get());
        std::size_t sieve = 0;
        if (H5Pget_sieve_buf_size(file_access.get(), &sieve) >= 0) sieve_bytes_ = sieve;

        const H5D_layout_t layout = H5Pget_layout(dcpl.get());
        if (layout == H5D_CONTIGUOUS) {
            const haddr_t offset = H5Dget_offset(dataset);
            if (offset == HADDR_UNDEF || H5Pget_external_count(dcpl.get()) != 0) return;
            offset_ = offset;
            for (std::size_t axis = 1; axis < dims.size(); ++axis) row_bytes_ *= dims[axis];
        } else if (layout == H5D_CHUNKED) {
#if defined(ACTIONET_HDF5_LISTS_CHUNKS)
            const auto rank = static_cast<int>(dims.size());
            chunk_dims_.assign(dims.size(), 0);
            chunk_counts_.assign(dims.size(), 0);
            if (H5Pget_chunk(dcpl.get(), rank, chunk_dims_.data()) != rank) return;
            std::uint64_t count = 1;
            for (std::size_t axis = 0; axis < dims.size(); ++axis) {
                if (chunk_dims_[axis] == 0) return;
                chunk_counts_[axis] = (dims[axis] - 1) / chunk_dims_[axis] + 1;
                if (chunk_counts_[axis] > kMaxChunks / count) return;
                count *= chunk_counts_[axis];
                if (axis > 0) row_bytes_ *= chunk_dims_[axis];
            }
            chunk_rows_ = chunk_dims_[0];
            chunks_per_row_ = count / chunk_counts_[0];
            const Property access(H5Dget_access_plist(dataset));
            std::size_t slots = 0;
            std::size_t cache_bytes = 0;
            double preemption = 0.0;
            whole_chunks_ = H5Pget_nfilters(dcpl.get()) != 0 || !access ||
                            H5Pget_chunk_cache(access.get(), &slots, &cache_bytes, &preemption) < 0 ||
                            chunk_rows_ * row_bytes_ <= cache_bytes;
#else
            return;
#endif
        } else {
            return;
        }
        dataset_ = dataset;
        fd_ = posix_descriptor(file.get());
    }

    bool ReadHints::look_up_chunks() noexcept {
#if defined(ACTIONET_HDF5_LISTS_CHUNKS)
        try {
            chunks_.assign(static_cast<std::size_t>(chunk_counts_[0] * chunks_per_row_), Chunk{});
            const auto add = [](const hsize_t* position, unsigned, haddr_t address, hsize_t bytes, void* data) -> int {
                auto& self = *static_cast<ReadHints*>(data);
                std::uint64_t index = 0;
                for (std::size_t axis = 0; axis < self.chunk_dims_.size(); ++axis) {
                    const std::uint64_t at = position[axis] / self.chunk_dims_[axis];
                    if (at >= self.chunk_counts_[axis]) return 0;
                    index = index * self.chunk_counts_[axis] + at;
                }
                if (address != HADDR_UNDEF) self.chunks_[static_cast<std::size_t>(index)] = {address, bytes};
                return 0;
            };
            const H5Guard guard;
            herr_t status = -1;
            H5E_BEGIN_TRY {
                status = H5Dchunk_iter(dataset_, H5P_DEFAULT, add, this);
            } H5E_END_TRY
            if (status >= 0) return true;
        } catch (...) {
            // No memory for the addresses, or no guard.
        }
#endif
        chunks_ = {};
        fd_ = -1;
        return false;
    }

    template <class F>
    void ReadHints::for_ranges(std::uint64_t start, std::uint64_t count, F&& f) const {
        const std::uint64_t stop = start + count;
        if (chunk_rows_ == 0) {
            f(ByteRange{offset_ + start * row_bytes_,
                        std::max(count * row_bytes_, std::min(sieve_bytes_, (rows_ - start) * row_bytes_))});
            return;
        }
        ByteRange joined;
        for (std::uint64_t row = start / chunk_rows_; row * chunk_rows_ < stop; ++row) {
            const std::uint64_t first = row * chunk_rows_;
            for (std::uint64_t i = 0; i < chunks_per_row_; ++i) {
                const Chunk& chunk = chunks_[static_cast<std::size_t>(row * chunks_per_row_ + i)];
                ByteRange range{chunk.offset, chunk.bytes};
                if (!whole_chunks_ && chunk.bytes > 0) {
                    const std::uint64_t skip = std::min(chunk.bytes, (std::max(start, first) - first) * row_bytes_);
                    std::uint64_t end = std::min(chunk.bytes, (std::min(stop, first + chunk_rows_) - first) * row_bytes_);
                    if (kSievesChunks) end = std::max(end, std::min(chunk.bytes, skip + sieve_bytes_));
                    range = {chunk.offset + skip, end - skip};
                }
                if (range.bytes == 0) continue;
                if (joined.offset + joined.bytes == range.offset) {
                    joined.bytes += range.bytes;
                    continue;
                }
                if (joined.bytes > 0) f(joined);
                joined = range;
            }
        }
        if (joined.bytes > 0) f(joined);
    }

    std::vector<ReadHints::ByteRange> ReadHints::byte_ranges(std::uint64_t start, std::uint64_t count) {
        std::vector<ByteRange> out;
        if (!active() || start >= rows_ || count == 0) return out;
        if (chunk_rows_ > 0 && chunks_.empty() && !look_up_chunks()) return out;
        for_ranges(start, std::min(count, rows_ - start), [&](const ByteRange& range) { out.push_back(range); });
        return out;
    }

    bool ReadHints::in_page_cache(std::uint64_t offset) const noexcept {
#if defined(ACTIONET_READ_HINTS) && defined(RWF_NOWAIT)
        char byte = 0;
        const struct iovec into {&byte, 1};
        return ::preadv2(fd_, &into, 1, static_cast<off_t>(offset), RWF_NOWAIT) == 1;
#else
        (void)offset;
        return false;
#endif
    }

    void ReadHints::ask(std::uint64_t begin, std::uint64_t end) noexcept {
#if defined(ACTIONET_READ_HINTS)
        for (std::uint64_t at = begin; at < end && fd_ >= 0; at += kRequestBytes) {
            // An error means that this file system does not support it: no more hints.
            if (::posix_fadvise(fd_, static_cast<off_t>(at), static_cast<off_t>(std::min(kRequestBytes, end - at)),
                                POSIX_FADV_WILLNEED) != 0) {
                fd_ = -1;
            }
        }
#else
        (void)begin;
        (void)end;
#endif
    }

    std::uint64_t ReadHints::will_read(std::uint64_t start, std::uint64_t count) noexcept {
        std::uint64_t asked = 0;
        if (!active() || start >= rows_ || count == 0) return 0;
        count = std::min(count, rows_ - start);
        if (chunk_rows_ > 0 && chunks_.empty()) {
            const std::uint64_t rows_of_chunks = (start + count - 1) / chunk_rows_ - start / chunk_rows_ + 1;
            asked_ += rows_of_chunks * chunks_per_row_ * chunk_rows_ * row_bytes_;
            if (asked_ < lookup_bytes_ || !look_up_chunks()) return 0;
        }
        for_ranges(start, count, [&](const ByteRange& range) {
            const std::uint64_t end = range.offset + range.bytes;
            for (std::uint64_t at = range.offset; at < end; at += kProbedBytes) {
                const std::uint64_t stop = std::min(end, at + kProbedBytes);
                if (stop - at <= kRequestBytes || !in_page_cache(stop - 1)) ask(at, stop);
            }
            asked += range.bytes;
        });
        return asked;
    }

} // namespace actionet::detail::h5
