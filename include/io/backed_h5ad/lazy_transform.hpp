#ifndef ACTIONET_BACKED_LAZY_TRANSFORM_HPP
#define ACTIONET_BACKED_LAZY_TRANSFORM_HPP

// The value transform of backed H5AD matrices: one definition for the lazy
// transform of both backed operators and for the native persisted transform
// at pseudocount 1.  No Armadillo and no HDF5 dependency.

#include "core/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace actionet {

    /// @brief `log1p(scaled_value) * log_scale`, in double.
    ///
    /// @p scaled_value is the stored value times the scale factor of its row.
    /// @p log_scale is `1 / ln(base)`, and 1 for the natural logarithm.
    ///
    /// `std::log1p` is accurate to about one unit in the last place for every
    /// magnitude, and `log1p(0) == 0`, so zeros stay exactly zero for any
    /// finite @p log_scale.  Numpy's `log1p` can differ from the C library's
    /// in the last bit; compare results across the two with a relative
    /// tolerance of about 1e-12, not bit for bit.
    inline double lazy_log1p(double scaled_value, double log_scale) noexcept {
        return std::log1p(scaled_value) * log_scale;
    }

    /// @brief The lazy transform of one value of a backed matrix:
    /// `apply_log1p ? log1p(row_scale * value) * log_scale : row_scale * value`.
    ///
    /// Pass `row_scale = 1.0` when the operator has no row scaling;
    /// multiplying by 1.0 leaves every double unchanged.
    inline double lazy_transform_value(double value, double row_scale, bool apply_log1p,
                                       double log_scale) noexcept {
        const double scaled = value * row_scale;
        return apply_log1p ? lazy_log1p(scaled, log_scale) : scaled;
    }

    namespace detail {
        // Values below which a transform runs on the calling thread: about 13 ms
        // of log1p (12.5 ns per value, Xeon 8581C).
        //
        // This function serves the dense operator, whose products run in BLAS.
        // A whole-team OpenMP region between two threaded BLAS calls competes
        // with the BLAS thread pool, which keeps polling after a call (OpenBLAS
        // with pthreads; "Sparse SVD runs in one thread pool"): with a threshold
        // of 4,096 values, a 600 x 400 dense fixture read in slabs of 137 rows
        // took 30-60 ms per product at 48 threads instead of 3 ms (P8 slice C
        // measurements).  Below the threshold the serial transform is cheaper
        // than that.
        //
        // The sparse operator does not use this function: it transforms in its
        // decode pass (src/io/backed_h5ad/block_decode.cpp), on one thread or on
        // the whole team by the threshold of the kernels, since its products run
        // on the same team.
        constexpr std::int64_t kLazyTransformMinParallel = std::int64_t{1} << 20;
        // Smallest block given to a thread.
        constexpr std::int64_t kLazyTransformBlock = 16384;
    } // namespace detail

    /// @brief Run `body(begin, end)` over disjoint blocks that cover `[0, n)`.
    ///
    /// From `kLazyTransformMinParallel` values on, the blocks run on the team
    /// of @p pol through `parallel_for_safe`; below it, and where @p pol
    /// resolves to one thread (inside a parallel region), `body(0, n)` runs on
    /// the calling thread.  With GNU OpenMP the region uses the whole team of
    /// @p pol, never a part of it ("Sparse SVD runs in one thread pool"); LLVM
    /// and Intel OpenMP cap the team at the number of blocks.
    ///
    /// Each value must be transformed independently of the others, so the
    /// result does not depend on the thread count or on the blocks.  An
    /// exception from @p body, or a cancellation, is thrown after the region;
    /// the values are then partly transformed.
    template <class Body>
    void lazy_transform_blocks(std::int64_t n, const ExecutionPolicy& pol, Body&& body) {
        if (n <= 0) return;
        const int threads = n < detail::kLazyTransformMinParallel ? 1 : pol.resolved_threads();
        if (threads <= 1) {
            body(std::int64_t{0}, n);
            return;
        }
        const std::int64_t n_blocks = std::min<std::int64_t>(
            (n + detail::kLazyTransformBlock - 1) / detail::kLazyTransformBlock, 4 * std::int64_t{threads});
        ExecutionPolicy team = pol;
#if defined(ACTIONET_OPENMP_RUNTIME_LLVM) || defined(ACTIONET_OPENMP_RUNTIME_INTEL)
        team.n_threads = pol.resolved_threads(n_blocks);
#endif
        parallel_for_safe(0, static_cast<std::ptrdiff_t>(n_blocks), team, Schedule::Static(), [&](std::ptrdiff_t b) {
            const std::int64_t block = static_cast<std::int64_t>(b);
            // n * n_blocks stays far below 2^63: n_blocks is at most 4 * threads.
            body(n * block / n_blocks, n * (block + 1) / n_blocks);
        });
    }

} // namespace actionet

#endif // ACTIONET_BACKED_LAZY_TRANSFORM_HPP
