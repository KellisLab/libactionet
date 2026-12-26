#ifndef ACTIONET_UTILS_PARALLEL_HPP
#define ACTIONET_UTILS_PARALLEL_HPP

#include "core/threads.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <thread>

namespace actionet {

// Legacy thread_no resolution; new code uses ExecutionPolicy (core/execution_policy.hpp).
inline unsigned get_num_threads(unsigned int max_threads = 0, const unsigned int thread_no = 0) {
    const int requested = thread_no > static_cast<unsigned int>(std::numeric_limits<int>::max())
                              ? std::numeric_limits<int>::max()
                              : static_cast<int>(thread_no);
    return detail::capped_threads_(static_cast<int64_t>(max_threads), requested);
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
    std::mutex mutex;
    std::condition_variable wake;
    bool done;  // guarded by mutex
    std::thread monitor_thread;
    int total;
    int update_interval_ms;

    void monitor_loop() {
        std::unique_lock<std::mutex> lock(mutex);
        while (!wake.wait_for(lock, std::chrono::milliseconds(update_interval_ms), [this] { return done; })) {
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

    ~ProgressMonitor() noexcept {
        try {
            stop();
        } catch (...) {
        }
    }

    void increment() {
        ++counter;
    }

    // Wakes the monitor, so it returns at once instead of at the next update.
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            done = true;
        }
        wake.notify_all();
        if (monitor_thread.joinable()) {
            monitor_thread.join();
        }
    }
};

} // namespace actionet

// Kept for actionet-r, which calls the global-namespace name.
[[deprecated("use actionet::get_max_threads()")]]
inline unsigned int get_max_threads() {
    return actionet::get_max_threads();
}

#endif //ACTIONET_UTILS_PARALLEL_HPP
