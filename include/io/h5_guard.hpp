#ifndef ACTIONET_H5_GUARD_HPP
#define ACTIONET_H5_GUARD_HPP

// Serialization of libactionet's HDF5 calls.
//
// HDF5 is not thread-safe in its usual builds, and the bindings release the
// host's interpreter lock around native work.  Every sequence of HDF5 calls in
// libactionet therefore runs inside a *guarded section*: the lifetime of an
// `H5Guard`.  Only one thread of the process is inside a guarded section at a
// time.
//
// What is serialized: HDF5 calls, process-wide, for every file.  What is not:
// an operator object.  Its methods are still called from one thread at a time
// (they share its block buffers); different operators, also on the same file,
// may be used from different threads.
//
// Rules for a guarded section.  It holds a process-wide mutex and, when the
// host installed one, the host's own HDF5 lock.  So inside it there must be
//
//   1. no cancellation point (`actionet::cancellation_point()`), no call into
//      the host language and no wait for a lock of the host.  The cancellation
//      poll of the Python bindings reacquires the GIL.  A thread that waits
//      for the GIL while it holds the mutex deadlocks with a thread that holds
//      the GIL and waits for the mutex (an operator destroyed by the garbage
//      collector, for example);
//   2. no OpenMP region that calls HDF5, and no HDF5 call from an OpenMP
//      worker thread at all: the guard counts its nesting per thread;
//   3. no decoding, transform or product, and no allocation of a buffer.
//      Guard the HDF5 calls of a read or a write, and work on the buffers after
//      the guard is gone.  A transfer loop takes one guard per read and per
//      write, never one around the loop.  One exception: a copy of stored
//      chunks, which makes HDF5 calls and nothing else, takes one guard for at
//      most 64 chunks of at most 32 MB in all, or for one larger chunk.
//
// A sequence that reads HDF5's error stack (a failed `H5Fopen` followed by
// `H5Ewalk2`) stays in one guarded section: the next HDF5 call of any thread
// clears the stack.
//
// Lock order: the outer lock, then the mutex.  The guard releases them in the
// reverse order.  Guards nest on a thread (the mutex is recursive); only the
// outermost guard of a thread takes the outer lock.
//
// This header has no HDF5 dependency, but it is compiled only in builds with
// HDF5 (its source is `src/io/backed_h5ad/h5_guard.cpp`).

#include <cstdint>
#include <mutex>

namespace actionet::h5 {

    /// @brief A lock of the host that must be held around HDF5 calls.
    ///
    /// Python installs one for `h5py._objects.phil` when h5py and libactionet
    /// share one libhdf5, so that h5py's calls and libactionet's exclude each
    /// other.  libactionet knows nothing about the host: it calls
    /// `acquire(context)` before it takes the mutex and `release(context)`
    /// after it has released it, once each per outermost guard, on the thread
    /// of the guard.
    ///
    /// Both functions must not throw, since guards live in destructors.  If
    /// `acquire` cannot take the lock, it returns without it, and the matching
    /// `release` must then do nothing.
    struct OuterLock {
        void (*acquire)(void* context) = nullptr;
        void (*release)(void* context) = nullptr;
        void* context = nullptr;
    };

    /// @brief Install the outer lock of all later guarded sections.
    ///
    /// May be called at any time and from any thread.  A guarded section that
    /// is open keeps the lock it started with, and releases that one.
    /// @throws std::invalid_argument if a function pointer is null.
    void set_outer_lock(const OuterLock& lock);

    /// @brief Remove the outer lock: later guarded sections take the mutex only.
    void clear_outer_lock();

    /// @brief True if an outer lock is installed.
    bool has_outer_lock();

    /// @brief The process-wide mutex of the guarded sections.  Use `H5Guard`;
    /// the mutex itself is exposed for tests.
    std::recursive_mutex& h5_global_mutex();

    /// @brief RAII guarded section: see the rules at the top of this file.
    ///
    /// Construct and destroy it on the same thread, in scope order.
    class H5Guard {
    public:
        H5Guard();
        ~H5Guard();

        H5Guard(const H5Guard&) = delete;
        H5Guard& operator=(const H5Guard&) = delete;

    private:
        // The outer lock this guard took: null for a nested guard, and when
        // none was installed.
        const OuterLock* outer_ = nullptr;
    };

    /// @brief Counters since the start of the process, for tests and
    /// measurements (relaxed; always compiled).
    struct GuardCounters {
        /// Guarded sections entered: outermost guards, on all threads.
        std::uint64_t guarded_sections = 0;
        /// Of those, the sections that took an outer lock.
        std::uint64_t outer_lock_sections = 0;
        /// Files opened by libactionet's read-only opener (`H5Fopen` calls
        /// that returned a file).
        std::uint64_t readonly_opens = 0;
    };

    GuardCounters guard_counters();

    namespace detail {
        /// Called by the read-only opener for each file it opened.
        void count_readonly_open() noexcept;
    } // namespace detail

} // namespace actionet::h5

#endif // ACTIONET_H5_GUARD_HPP
