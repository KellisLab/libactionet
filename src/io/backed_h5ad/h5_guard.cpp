#include "io/h5_guard.hpp"

#include <atomic>
#include <deque>
#include <stdexcept>

namespace actionet::h5 {

    namespace {
        // Guards open on this thread.
        thread_local unsigned t_depth = 0;

        std::atomic<const OuterLock*> g_outer{nullptr};
        std::atomic<std::uint64_t> g_sections{0};
        std::atomic<std::uint64_t> g_outer_sections{0};
        std::atomic<std::uint64_t> g_readonly_opens{0};
    } // namespace

    // Never destroyed: handles are closed, under a guard, by destructors that
    // can run after the static destructors of this file.
    std::recursive_mutex& h5_global_mutex() {
        static auto* mutex = new std::recursive_mutex;
        return *mutex;
    }

    void set_outer_lock(const OuterLock& lock) {
        if (lock.acquire == nullptr || lock.release == nullptr) {
            throw std::invalid_argument("set_outer_lock: acquire and release must not be null");
        }
        // Records are never freed or moved: a guard of another thread may
        // still hold a pointer to the one it started with.  The lock is set
        // once per process outside tests.
        static auto* registry_mutex = new std::mutex;
        static auto* records = new std::deque<OuterLock>;
        const std::lock_guard<std::mutex> hold(*registry_mutex);
        records->push_back(lock);
        g_outer.store(&records->back(), std::memory_order_release);
    }

    void clear_outer_lock() { g_outer.store(nullptr, std::memory_order_release); }

    bool has_outer_lock() { return g_outer.load(std::memory_order_acquire) != nullptr; }

    H5Guard::H5Guard() {
        std::recursive_mutex& mutex = h5_global_mutex();
        if (t_depth > 0) {
            // This thread is inside a guarded section and owns the mutex.
            mutex.lock();
            ++t_depth;
            return;
        }
        const OuterLock* outer = g_outer.load(std::memory_order_acquire);
        if (outer != nullptr) {
            outer->acquire(outer->context);
        }
        try {
            mutex.lock();
        } catch (...) {
            if (outer != nullptr) {
                outer->release(outer->context);
            }
            throw;
        }
        outer_ = outer;
        t_depth = 1;
        g_sections.fetch_add(1, std::memory_order_relaxed);
        if (outer != nullptr) {
            g_outer_sections.fetch_add(1, std::memory_order_relaxed);
        }
    }

    H5Guard::~H5Guard() {
        --t_depth;
        h5_global_mutex().unlock();
        if (outer_ != nullptr) {
            outer_->release(outer_->context);
        }
    }

    GuardCounters guard_counters() {
        GuardCounters out;
        out.guarded_sections = g_sections.load(std::memory_order_relaxed);
        out.outer_lock_sections = g_outer_sections.load(std::memory_order_relaxed);
        out.readonly_opens = g_readonly_opens.load(std::memory_order_relaxed);
        return out;
    }

    namespace detail {
        void count_readonly_open() noexcept { g_readonly_opens.fetch_add(1, std::memory_order_relaxed); }
    } // namespace detail

} // namespace actionet::h5
