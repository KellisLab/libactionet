#ifndef ACTIONET_UTILS_PARALLEL_HPP
#define ACTIONET_UTILS_PARALLEL_HPP

#include "core/threads.hpp"

#include <thread>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace actionet {

// Legacy thread_no resolution; new code uses ExecutionPolicy (core/execution_policy.hpp).
inline unsigned get_num_threads(unsigned int max_threads = 0, const unsigned int thread_no = 0) {
    return detail::capped_threads_(max_threads, thread_no);
}

// Nested-OMP guard: returns 1 below any OpenMP region or inside an
// OuterParallelRegionScope.  Same as ExecutionPolicy::resolved_threads().
inline unsigned get_num_threads_nested_safe(unsigned int max_threads = 0,
                                            const unsigned int thread_no = 0) {
    if (detail::nested_serial_()) return 1;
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
