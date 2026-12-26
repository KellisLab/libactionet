#ifndef ACTIONET_CORE_THREADS_HPP
#define ACTIONET_CORE_THREADS_HPP

#include <algorithm>
#include <cstdint>
#include <thread>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace actionet {

// Number of threads the next OpenMP parallel region would use (at least 1).
// Queried on every call so OMP_NUM_THREADS, the affinity mask (both applied by
// the OpenMP runtime), omp_set_num_threads() and threadpoolctl limits all apply.
inline unsigned int get_max_threads() {
#if defined(_OPENMP)
    const int n = omp_get_max_threads();
    return n > 0 ? static_cast<unsigned int>(n) : 1u;
#else
    const unsigned int hw = std::thread::hardware_concurrency();
    return hw > 0 ? hw : 1u;
#endif
}

namespace detail {
inline unsigned int& outer_parallel_depth_() {
    static thread_local unsigned int depth = 0;
    return depth;
}

// Nesting level of the enclosing OpenMP regions, counting serialized ones.
inline int omp_level_() noexcept {
#if defined(_OPENMP)
    return omp_get_level();
#else
    return 0;
#endif
}

// Legacy thread_no semantics: <=0 = all available, 1 = serial, >1 = cap.  Never
// more than max_threads (<=0 = no cap) or get_max_threads().
inline unsigned int capped_threads_(int64_t max_threads, int thread_no) {
    const unsigned int hw = actionet::get_max_threads();
    const unsigned int cap =
        (max_threads > 0 && max_threads < static_cast<int64_t>(hw)) ? static_cast<unsigned int>(max_threads) : hw;

    if (thread_no <= 0) return cap;
    if (thread_no > 1) return std::min(static_cast<unsigned int>(thread_no), cap);
    return 1;
}

// True at every nesting level below an OpenMP region, including a serialized
// num_threads(1) region, and inside an OuterParallelRegionScope.  Intel OpenMP
// may report omp_in_parallel() == false for the serialized case even though
// launching a new inner team would violate the outer ACTION thread limit.
inline bool nested_serial_() {
    return omp_level_() > 0 || outer_parallel_depth_() > 0;
}
} // namespace detail

// Marks work owned by a coarse-grained ACTION parallel loop.  The explicit
// marker is needed because some OpenMP runtimes report a one-thread team as
// inactive, which would otherwise allow a nested helper to start a new team.
class OuterParallelRegionScope {
public:
    OuterParallelRegionScope() { ++detail::outer_parallel_depth_(); }
    ~OuterParallelRegionScope() { --detail::outer_parallel_depth_(); }

    OuterParallelRegionScope(const OuterParallelRegionScope&) = delete;
    OuterParallelRegionScope& operator=(const OuterParallelRegionScope&) = delete;
};

} // namespace actionet

#endif //ACTIONET_CORE_THREADS_HPP
