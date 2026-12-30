// SPDX-License-Identifier: MIT
//
// One background thread that runs one job at a time (private header): the read-ahead of a pass
// over the blocks of a backed matrix ("Prefetch" in backed_sparse_matrix_operator.hpp).
//
// The owner is one thread, the one that runs the pass.  It hands over a job with start(), goes
// on with its own work, and collects the job with wait().  At most one job exists at a time, so
// the job and the owner never use one buffer at the same time: a buffer belongs to the job from
// start() until wait() or discard() returns.
//
//   - The thread is created by the first start() and joined by the destructor.  An owner that
//     never starts a job has no thread, and no thread outlives the object.
//   - An exception of a job is kept and rethrown by wait(), on the owner's thread.
//   - The destructor and discard() drop a job that has not begun and wait for one that has: an
//     HDF5 read cannot be interrupted.  They drop its exception.
//
// Rules for a job.  It runs outside the owner's OpenMP team and may not start one: a second team
// would compete with the first.  It may not call cancellation_point(): the cancellation token
// belongs to the owner's thread.  It may take an H5Guard, so the owner must not hold one in
// wait(), discard() or the destructor, nor a lock of the host that the guard's outer lock needs
// (the GIL).
//
// No HDF5 and no OpenMP dependency.

#pragma once

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace actionet::backed::detail {

    class ReadAhead {
    public:
        ReadAhead() = default;
        ~ReadAhead() {
            if (!thread_.joinable()) return;
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                stop_ = true;
                if (state_ == State::Queued) state_ = State::Idle;
            }
            changed_.notify_all();
            thread_.join();
        }

        ReadAhead(const ReadAhead&) = delete;
        ReadAhead& operator=(const ReadAhead&) = delete;

        /// Run `job` on the thread.  Precondition: no job is pending.  Throws, with no job
        /// pending, if the thread cannot be created.
        void start(std::function<void()> job) {
            if (!thread_.joinable()) thread_ = std::thread(&ReadAhead::loop, this);
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                job_ = std::move(job);
                error_ = nullptr;
                state_ = State::Queued;
            }
            pending_ = true;
            changed_.notify_all();
        }

        /// True from start() until wait() or discard().
        bool pending() const noexcept { return pending_; }

        /// Wait for the job to end and rethrow its exception.  Precondition: pending().
        void wait() {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(lock, [this] { return state_ == State::Done; });
                state_ = State::Idle;
            }
            pending_ = false;
            if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
        }

        /// Drop the pending job, if any: when this returns, it does not run (any more).
        void discard() noexcept {
            if (!pending_) return;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                if (state_ != State::Queued) {
                    changed_.wait(lock, [this] { return state_ == State::Done; });
                }
                state_ = State::Idle;
            }
            pending_ = false;
            error_ = nullptr;
        }

    private:
        enum class State { Idle, Queued, Running, Done };

        void loop() noexcept {
            std::unique_lock<std::mutex> lock(mutex_);
            for (;;) {
                changed_.wait(lock, [this] { return stop_ || state_ == State::Queued; });
                if (stop_) return;
                state_ = State::Running;
                lock.unlock();
                std::exception_ptr error;
                try {
                    job_();
                } catch (...) {
                    error = std::current_exception();
                }
                lock.lock();
                error_ = std::move(error);
                state_ = State::Done;
                changed_.notify_all();
            }
        }

        std::mutex mutex_;
        std::condition_variable changed_;
        // Guarded by mutex_, except that the thread runs job_ while the state is Running, and the
        // owner reads error_ once it has seen Done.
        State state_ = State::Idle;
        bool stop_ = false;
        std::function<void()> job_;
        std::exception_ptr error_;
        // The owner's thread only.
        bool pending_ = false;
        std::thread thread_;
    };

} // namespace actionet::backed::detail
