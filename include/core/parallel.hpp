#ifndef ACTIONET_CORE_PARALLEL_HPP
#define ACTIONET_CORE_PARALLEL_HPP

// Exception-safe, cooperatively cancellable OpenMP loops.  No Armadillo and no
// front-end dependency: the bindings supply the cancellation poll.

#include "core/execution_policy.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace actionet {

// Cancellation flag shared by all threads of a call.  Only the thread that
// constructed the token runs poll(), at most once per `every`.
class CancellationToken {
public:
    explicit CancellationToken(std::function<bool()> poll = {},
                               std::chrono::milliseconds every = std::chrono::milliseconds(200))
        : poll_(std::move(poll)), every_(every), owner_(std::this_thread::get_id()),
          next_poll_(std::chrono::steady_clock::now()) {}

    CancellationToken(const CancellationToken&) = delete;
    CancellationToken& operator=(const CancellationToken&) = delete;

    bool requested() const noexcept { return flag_.load(std::memory_order_relaxed); }
    void request() const noexcept { flag_.store(true, std::memory_order_relaxed); }

    // True on the owner thread of a token that has a poll function.
    bool polls_here() const noexcept { return poll_ && std::this_thread::get_id() == owner_; }

    // Propagates any exception thrown by poll().
    void poll_if_owner() const {
        if (!polls_here() || requested()) return;
        const auto now = std::chrono::steady_clock::now();
        if (now < next_poll_) return;
        next_poll_ = now + every_;
        if (poll_()) request();
    }

private:
    std::function<bool()> poll_;
    std::chrono::milliseconds every_;
    std::thread::id owner_;
    mutable std::chrono::steady_clock::time_point next_poll_;  // owner thread only
    mutable std::atomic<bool> flag_{false};
};

struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("operation cancelled") {}
    using std::runtime_error::runtime_error;
};

namespace detail {
inline const CancellationToken*& current_token_() noexcept {
    static thread_local const CancellationToken* token = nullptr;
    return token;
}

// OpenMP level of the ParallelGuard body running on this thread; -1 outside one.
inline int& guarded_level_() noexcept {
    static thread_local int level = -1;
    return level;
}

inline int omp_team_size_() noexcept {
#if defined(_OPENMP)
    return omp_get_num_threads();
#else
    return 1;
#endif
}

// An exception thrown here reaches a handler without crossing the boundary of
// an OpenMP structured block.
inline bool can_unwind_() noexcept {
    const int level = omp_level_();
    return level == 0 || level == guarded_level_();
}

class GuardedLevelScope {
public:
    explicit GuardedLevelScope(int level) noexcept : prev_(guarded_level_()) { guarded_level_() = level; }
    ~GuardedLevelScope() { guarded_level_() = prev_; }

    GuardedLevelScope(const GuardedLevelScope&) = delete;
    GuardedLevelScope& operator=(const GuardedLevelScope&) = delete;

private:
    int prev_;
};
} // namespace detail

// Thread-local bridge into entry points that do not take an ExecutionPolicy
// yet: the binding installs a scope around the call, and an explicit
// ExecutionPolicy::cancel wins.  Each entry point drops the bridge when it gains
// a policy overload; the bridge is deleted when no binding needs it.
class CancellationScope {
public:
    explicit CancellationScope(const CancellationToken* token) noexcept : prev_(detail::current_token_()) {
        detail::current_token_() = token;
    }
    ~CancellationScope() { detail::current_token_() = prev_; }

    CancellationScope(const CancellationScope&) = delete;
    CancellationScope& operator=(const CancellationScope&) = delete;

private:
    const CancellationToken* prev_;
};

inline const CancellationToken* current_cancellation_token() noexcept { return detail::current_token_(); }

inline const CancellationToken* effective_token(const ExecutionPolicy& pol) noexcept {
    return pol.cancel ? pol.cancel : current_cancellation_token();
}

// Polls this thread's token and throws Cancelled once it is requested, but only
// where unwinding is safe: outside any OpenMP region, or directly in a
// ParallelGuard body at the guard's level.  Elsewhere it never throws.
inline void cancellation_point() {
    const CancellationToken* token = detail::current_token_();
    if (token == nullptr) return;
    if (!detail::can_unwind_()) {
        try {
            token->poll_if_owner();
        } catch (...) {
            token->request();
        }
        return;
    }
    token->poll_if_owner();
    if (token->requested()) throw Cancelled();
}

// Exception sink, stop flag and cancellation polling for an OpenMP region that
// keeps its own pragmas and per-thread setup.  Use one guard per region; every
// thread of the team constructs exactly one Worker directly in the region.
//
//   ParallelGuard guard(policy);
//   #pragma omp parallel num_threads(n)
//   {
//       ParallelGuard::Worker w(guard);
//       ... per-thread setup ...
//       #pragma omp for nowait schedule(static)
//       for (...) { w.run([&] { body }); }
//       w.finish();
//   }
//   guard.rethrow();
//
// A guard created where unwinding is unsafe (inside a raw OpenMP region)
// ignores cancellation, so rethrow() only rethrows captured exceptions there.
class ParallelGuard {
public:
    explicit ParallelGuard(const ExecutionPolicy& pol) noexcept
        : token_(detail::can_unwind_() ? effective_token(pol) : nullptr) {}

    ParallelGuard(const ParallelGuard&) = delete;
    ParallelGuard& operator=(const ParallelGuard&) = delete;

    bool stopped() const noexcept { return stop_.load(std::memory_order_relaxed); }

    // After the region: rethrows the first captured exception, or throws
    // Cancelled if cancellation was requested.
    void rethrow() const {
        if (error_) std::rethrow_exception(error_);
        if (token_ != nullptr && token_->requested()) throw Cancelled();
    }

    class Worker;

private:
    void capture(std::exception_ptr e) noexcept {
        if (!has_error_.exchange(true, std::memory_order_acq_rel)) error_ = std::move(e);
        stop_.store(true, std::memory_order_relaxed);
    }

    // Polls on the token's owner thread; sets stop once cancellation is requested.
    bool cancel_requested() {
        if (token_ == nullptr) return false;
        token_->poll_if_owner();
        if (!token_->requested()) return false;
        stop_.store(true, std::memory_order_relaxed);
        return true;
    }

    const CancellationToken* token_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> has_error_{false};
    std::atomic<int> finished_{0};
    std::exception_ptr error_;
};

// Installs the guard's token on this thread for the worker's lifetime and
// restores the previous one, so pooled OpenMP threads never keep it.
class ParallelGuard::Worker {
public:
    explicit Worker(ParallelGuard& guard) noexcept
        : guard_(guard), scope_(guard.token_), level_(detail::omp_level_()),
          team_(detail::omp_team_size_()), owner_(guard.token_ != nullptr && guard.token_->polls_here()) {}

    ~Worker() { finish(); }

    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    // Runs body() unless the guard has stopped.  The first exception from any
    // thread is kept for rethrow() and stops the remaining iterations.
    template <class Body>
    void run(Body&& body) noexcept {
        if (guard_.stopped()) return;
        try {
            if (guard_.cancel_requested()) return;
            const detail::GuardedLevelScope guarded(level_);
            body();
        } catch (...) {
            guard_.capture(std::current_exception());
        }
    }

    // Marks this thread done.  The owner thread keeps polling until the rest of
    // the team is done or the guard stops, so cancellation stays responsive
    // after its own share of the iterations.  Pass keep_polling = false when the
    // bodies use share_blocks(): the owner then goes on to the region's end like
    // the other threads, runs their tasks there, and polls before each one.
    void finish(bool keep_polling = true) noexcept {
        if (finished_) return;
        finished_ = true;
        guard_.finished_.fetch_add(1, std::memory_order_acq_rel);
        if (!owner_ || !keep_polling) return;

        const auto spin_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
        while (guard_.finished_.load(std::memory_order_acquire) < team_ && !guard_.stopped()) {
            try {
                guard_.cancel_requested();
            } catch (...) {
                guard_.capture(std::current_exception());
            }
            if (std::chrono::steady_clock::now() < spin_until) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }

private:
    ParallelGuard& guard_;
    CancellationScope scope_;
    int level_;
    int team_;
    bool owner_;
    bool finished_ = false;
};

struct Schedule {
    enum class Kind : uint8_t { Static, Dynamic };
    Kind kind = Kind::Static;
    int chunk = 0;

    static constexpr Schedule Static() noexcept { return {Kind::Static, 0}; }
    static constexpr Schedule Dynamic(int chunk = 1) noexcept { return {Kind::Dynamic, chunk}; }
};

// Body: void(std::ptrdiff_t i).  Iterations are distributed exactly as by
// `#pragma omp for schedule(static)` or `schedule(dynamic, chunk)` over
// num_threads(pol.resolved_threads()).
template <class Body>
void parallel_for_safe(std::ptrdiff_t begin, std::ptrdiff_t end, const ExecutionPolicy& pol,
                       Schedule sched, Body&& body) {
    ParallelGuard guard(pol);
    const int n_threads = pol.resolved_threads();
    if (sched.kind == Schedule::Kind::Dynamic) {
        const int chunk = std::max(sched.chunk, 1);
        #pragma omp parallel num_threads(n_threads)
        {
            ParallelGuard::Worker w(guard);
            #pragma omp for nowait schedule(dynamic, chunk)
            for (std::ptrdiff_t i = begin; i < end; ++i) {
                w.run([&] { body(i); });
            }
            w.finish();
        }
    } else {
        #pragma omp parallel num_threads(n_threads)
        {
            ParallelGuard::Worker w(guard);
            #pragma omp for nowait schedule(static)
            for (std::ptrdiff_t i = begin; i < end; ++i) {
                w.run([&] { body(i); });
            }
            w.finish();
        }
    }
    guard.rethrow();
}

// Body: void(std::ptrdiff_t block).  For use inside the body of a guarded loop:
// runs the blocks as OpenMP tasks, which threads of the team that have reached the
// end of the parallel region help with, and returns when all are done.  While every
// thread is busy, the caller simply runs its own blocks.  No nested team is created.
//
// Blocks must be independent, and may index per-thread scratch with
// omp_get_thread_num(): a thread waiting here only runs blocks of this call.
// The first exception, or Cancelled, is thrown in the caller.
template <class Body>
void share_blocks(std::ptrdiff_t n_blocks, bool share, Body&& body) {
    if (!share || n_blocks < 2 || detail::omp_team_size_() < 2) {
        for (std::ptrdiff_t block = 0; block < n_blocks; ++block) {
            cancellation_point();
            body(block);
        }
        return;
    }
    const CancellationToken* token = detail::current_token_();
    std::atomic<bool> stop{false};
    std::exception_ptr error;
    #pragma omp taskloop grainsize(1) default(shared)
    for (std::ptrdiff_t block = 0; block < n_blocks; ++block) {
        if (stop.load(std::memory_order_relaxed)) continue;
        try {
            if (token != nullptr) {
                token->poll_if_owner();
                if (token->requested()) {
                    stop.store(true, std::memory_order_relaxed);
                    continue;
                }
            }
            body(block);
        } catch (...) {
            if (!stop.exchange(true, std::memory_order_acq_rel)) error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);
    if (token != nullptr && token->requested()) throw Cancelled();
}

} // namespace actionet

#endif //ACTIONET_CORE_PARALLEL_HPP
