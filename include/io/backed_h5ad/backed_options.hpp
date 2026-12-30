#ifndef ACTIONET_BACKED_OPTIONS_HPP
#define ACTIONET_BACKED_OPTIONS_HPP

// Defaults that the backed operators, createBackedOperator and the language bindings share.

#include <cstddef>

namespace actionet::backed {

    /// @brief Default of the @c fuse_normal option of the backed operators: on.
    ///
    /// With the option, a sparse operator on a CSR file with at least as many rows
    /// as columns (cells >= genes) computes @c normal_matmat (Y = S P and Z = S' Y)
    /// in one pass over its file and reports @c normal_matmat_is_fused(), and
    /// @c svdHalko then runs its fused variant: @c iters + 1 passes instead of
    /// @c 2 * (iters + 1).
    ///
    /// The fused pass returns the bits of the two products.  The fused variant of
    /// Halko sketches the columns (A * Omega), which is what the unfused one does
    /// for rows >= columns: there the two apply the same polynomial of the matrix to
    /// the same sketch, and their results agree up to rounding.  With fewer rows
    /// than columns the unfused variant sketches the rows, and a fused solve would
    /// be another approximation (as accurate in the singular values, less accurate
    /// on the row side of the vectors); an operator of that shape therefore does
    /// not fuse, with or without the option.  Nor does a CSC file, whose blocks are
    /// columns, or a dense matrix.
    ///
    /// Without the option nothing fuses: every result is then bitwise that of the
    /// separate products.
    inline constexpr bool kFuseNormalDefault = true;

    /// @brief Default of the @c prefetch option of the backed operators: on.
    ///
    /// With the option, a pass of a sparse operator over its blocks reads the next block on
    /// a thread of its own while the calling thread decodes and uses the current one.  Results
    /// are bitwise the same.  Measured on 200,000 x 31,728 (519M nonzeros, 48 hardware threads,
    /// file in the page cache): a streamed Halko solve takes 0.64 of the time with 8 threads
    /// and 0.74 with 48.
    inline constexpr bool kPrefetchDefault = true;

    /// @brief Raw bytes from which a block is read ahead.  Below, handing the read over costs
    /// more than it saves.
    inline constexpr std::size_t kPrefetchMinBytes = std::size_t{1} << 20;

    /// @brief Smallest team that gives up a CPU for the read-ahead, when it would otherwise
    /// run on every CPU of the process.  A smaller one reads without it.
    inline constexpr int kPrefetchMinFullTeam = 6;

    /// @brief Work (decode and consumer) per second of reading from which a pass next to such a
    /// team goes on reading ahead.  The overlap saves at most the work, and the reads get up to
    /// a tenth slower next to a busy team.
    inline constexpr double kPrefetchMinWorkShare = 0.15;

} // namespace actionet::backed

#endif // ACTIONET_BACKED_OPTIONS_HPP
