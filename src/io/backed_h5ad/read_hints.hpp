// SPDX-License-Identifier: MIT
//
// Tells the system which bytes of a dataset will be read next (private header).
//
// HDF5 reads one chunk after the other and waits for each, so a disk that answers many
// requests at once has one or two to work on: files that are not in the page cache are read
// at a tenth of its speed.  A hint asks for all bytes of a batch before HDF5 reads the first
// one.  HDF5 then finds them in the page cache, or on their way there.
//
// A hint changes when bytes are read from the disk and nothing else: not what a read returns,
// nor its errors.  It takes no memory of the process, but the page cache holds what was asked
// for, so callers ask for what they read in the next moment, never for a whole matrix.
//
// Requires HDF5.  Hints are given on Linux, for files of the default file driver, and for
// chunked datasets if HDF5 can list the chunks (1.10.10, 1.12.3, 1.14 and later).  Elsewhere
// this class does nothing.

#pragma once

#include "_h5_utils.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace actionet::detail::h5 {

    /// Bytes of a chunked dataset that are asked for before its chunks are looked up. Finding
    /// them takes about 1 us per chunk, once, which a read of a few columns should not pay.
    inline constexpr std::uint64_t kHintLookupBytes = std::uint64_t{8} << 20;

    /// The hints for one dataset. Positions are elements of a 1-D dataset, or rows.
    ///
    /// Every method can be called from any thread, but from one at a time. Call them outside
    /// an ``H5Guard`` where possible: asking the system can take milliseconds, and only the
    /// constructor and the search for the chunks call HDF5 (one guarded section each).
    class ReadHints {
    public:
        struct ByteRange {
            std::uint64_t offset = 0;
            std::uint64_t bytes = 0;
        };

        /// Gives no hints.
        ReadHints() = default;

        /// @param dataset  Must stay open while the object is used.
        explicit ReadHints(hid_t dataset, std::uint64_t lookup_bytes = kHintLookupBytes);

        /// Positions ``[start, start + count)`` will be read soon. What is beyond the end is
        /// ignored. Never throws; a hint that cannot be given is left out. Returns the bytes
        /// that were asked for or found in the page cache.
        std::uint64_t will_read(std::uint64_t start, std::uint64_t count) noexcept;

        /// Whether this build gives hints, for chunked datasets too with @p chunked.
        static bool supported(bool chunked) noexcept;

        /// Whether hints are given at all.
        bool active() const noexcept { return fd_ >= 0; }

        /// The bytes of the file that HDF5 reads for ``[start, start + count)``, neighbors
        /// joined: whole chunks if they have filters or fit the chunk cache of the dataset, else
        /// those of the rows, and those that fill the sieve buffer. Empty if they are not known.
        std::vector<ByteRange> byte_ranges(std::uint64_t start, std::uint64_t count);

    private:
        struct Chunk {
            std::uint64_t offset = 0;
            std::uint64_t bytes = 0;  // 0: not in the file
        };

        void describe(hid_t dataset);
        bool look_up_chunks() noexcept;
        bool in_page_cache(std::uint64_t offset) const noexcept;
        void ask(std::uint64_t begin, std::uint64_t end) noexcept;
        template <class F>
        void for_ranges(std::uint64_t start, std::uint64_t count, F&& f) const;

        int fd_ = -1;
        hid_t dataset_ = -1;
        std::uint64_t rows_ = 0;
        std::uint64_t row_bytes_ = 0;  // of a row of the dataset, or of a chunk
        std::uint64_t sieve_bytes_ = 0;
        // Contiguous data: where it starts. Else the chunks, in the order of their positions.
        std::uint64_t offset_ = 0;
        std::uint64_t chunk_rows_ = 0;      // 0: contiguous
        std::uint64_t chunks_per_row_ = 1;  // chunks side by side
        bool whole_chunks_ = false;
        std::vector<hsize_t> chunk_dims_;
        std::vector<hsize_t> chunk_counts_;
        std::vector<Chunk> chunks_;
        std::uint64_t asked_ = 0;
        std::uint64_t lookup_bytes_ = 0;
    };

} // namespace actionet::detail::h5
