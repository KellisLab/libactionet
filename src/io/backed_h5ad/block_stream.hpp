#ifndef ACTIONET_IO_BACKED_H5AD_BLOCK_STREAM_HPP
#define ACTIONET_IO_BACKED_H5AD_BLOCK_STREAM_HPP

// Private to the two source files of BackedSparseMatrixOperator: the buffers of
// its block source, and the clock of its profile.

#include "io/backed_h5ad/backed_sparse_matrix_operator.hpp"

#include "block_decode.hpp"

#include <chrono>
#include <cstdint>
#include <vector>

namespace actionet::backed::detail {
    using Clock = std::chrono::steady_clock;

    inline double seconds_between(Clock::time_point from, Clock::time_point to) {
        return std::chrono::duration<double>(to - from).count();
    }
} // namespace actionet::backed::detail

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
        backed::detail::RawBlock raw;
        backed::DecodedBlock block;
        backed::detail::RawType index_type = backed::detail::RawType::I32;
        backed::detail::RawType value_type = backed::detail::RawType::F64;
        // `data` has a type the decode does not read: HDF5 converts it to double.
        bool values_as_double = false;
        // Nonzeros of the largest planned block: the buffers are sized for it once.
        std::uint64_t reserve_nnz = 0;

        // True while decoded planned blocks are kept. Set at construction from the budget;
        // cleared for good when an allocation for the store fails.
        bool resident = false;
        std::vector<backed::DecodedBlock> kept;
        backed::detail::RawBlock fill;
        backed::detail::RawBlock ahead;
        std::uint64_t kept_blocks = 0;        // slots that hold a block
        std::uint64_t kept_value_blocks = 0;  // of those, with values
        std::uint64_t kept_bytes = 0;         // bytes of their buffers
    };
} // namespace actionet

#endif // ACTIONET_IO_BACKED_H5AD_BLOCK_STREAM_HPP
