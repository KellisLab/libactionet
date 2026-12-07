#ifndef ACTIONET_UTILS_PARALLEL_HPP
#define ACTIONET_UTILS_PARALLEL_HPP

#include <thread>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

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

inline unsigned get_num_threads(unsigned int max_threads = 0, const unsigned int thread_no = 0) {
    const unsigned int hw = actionet::get_max_threads();
    max_threads = (max_threads > 0) ? std::min(max_threads, hw) : hw;

    unsigned int threads_use;

    if (thread_no <= 0) {
        threads_use = max_threads;
    }
    else if (thread_no > 1) {
        threads_use = std::min(thread_no, max_threads);
    }
    else {
        threads_use = 1;
    }

    return (threads_use);
}

// Nested-OMP guard: returns 1 at every nesting level below an OpenMP region,
// including a serialized num_threads(1) region.  Intel OpenMP may report
// omp_in_parallel() == false for that serialized case even though launching a
// new inner team would violate the outer ACTION thread limit.
inline unsigned get_num_threads_nested_safe(unsigned int max_threads = 0,
                                            const unsigned int thread_no = 0) {
#if defined(_OPENMP)
    if (omp_get_level() > 0 || detail::outer_parallel_depth_() > 0) return 1;
#else
    if (detail::outer_parallel_depth_() > 0) return 1;
#endif
    return get_num_threads(max_threads, thread_no);
}

// Thread-safe progress monitor for parallel loops
// Uses standard printf (not R API) for thread safety
class ProgressMonitor {
private:
    std::atomic<int> counter;
    std::atomic<bool> done;
    std::thread monitor_thread;
    int total;
    int update_interval_ms;

    void monitor_loop() {
        while (!done.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(update_interval_ms));
            int completed = counter.load();
            if (completed > 0 && completed < total) {
                printf("\r\tProgress: %d/%d (%.1f%%)  ", completed, total,
                       100.0 * completed / total);
                fflush(stdout);
            }
        }
    }

public:
    ProgressMonitor(int total_items, int update_ms = 500)
        : counter(0), done(false), total(total_items), update_interval_ms(update_ms) {
        monitor_thread = std::thread(&ProgressMonitor::monitor_loop, this);
    }

    ~ProgressMonitor() {
        stop();
    }

    void increment() {
        ++counter;
    }

    void stop() {
        if (!done.load()) {
            done.store(true);
            if (monitor_thread.joinable()) {
                monitor_thread.join();
            }
        }
    }

    int get_count() const {
        return counter.load();
    }
};

} // namespace actionet

// Kept for actionet-r, which calls the global-namespace name.
[[deprecated("use actionet::get_max_threads()")]]
inline unsigned int get_max_threads() {
    return actionet::get_max_threads();
}

#endif //ACTIONET_UTILS_PARALLEL_HPP
