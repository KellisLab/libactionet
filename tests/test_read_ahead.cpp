// The read-ahead helper of the backed operators (src/io/backed_h5ad/read_ahead.hpp): one job at
// a time on a thread of its own, its results and errors delivered when they are asked for, and
// no job and no thread left when it is dropped or destroyed.  Meant to run under
// ThreadSanitizer too: the buffers below are plain memory that changes hands with the job.

#include "read_ahead.hpp"

#include <atomic>
#include <chrono>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using actionet::backed::detail::ReadAhead;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void pause(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// The pattern of a pass: two buffers, one filled by the job while the owner sums the other.
void check_two_buffers() {
    ReadAhead io;
    std::vector<long> current(512, 0), ahead(512, 0);
    long total = 0;
    std::thread::id worker;
    for (long block = 0; block < 2000; ++block) {
        if (io.pending()) {
            io.wait();
            std::swap(current, ahead);
        }
        require(!io.pending(), "a job is pending after wait()");
        io.start([&ahead, &worker, value = block + 1] {
            for (long& x : ahead) x = value;
            const auto self = std::this_thread::get_id();
            if (value == 1) worker = self;
            if (self != worker) throw std::runtime_error("another thread");
        });
        require(io.pending(), "no job is pending after start()");
        for (const long x : current) {
            require(x == block, "a buffer changed under its owner");
            total += x;
        }
    }
    io.wait();
    require(total == 512L * (1999L * 2000L / 2), "a job was lost or ran twice");
    require(worker != std::this_thread::get_id(), "the jobs ran on the owner's thread");
}

template <class Error>
void check_error(const char* what) {
    ReadAhead io;
    std::atomic<bool> thrown{false};
    io.start([&] {
        thrown = true;
        throw Error();
    });
    while (!thrown) pause(1);
    pause(5);
    // The error stays with the job until it is collected, and leaves nothing behind.
    require(io.pending(), std::string(what) + ": the error ended the job early");
    bool caught = false;
    try {
        io.wait();
    } catch (const Error&) {
        caught = true;
    }
    require(caught && !io.pending(), std::string(what) + ": wait() did not rethrow the error");
    int ran = 0;
    io.start([&] { ran = 1; });
    io.wait();
    require(ran == 1, std::string(what) + ": no job runs after an error");
    io.start([] { throw Error(); });
    io.discard();
    require(!io.pending(), std::string(what) + ": discard() kept the job");
    io.start([&] { ran = 2; });
    io.wait();
    require(ran == 2, std::string(what) + ": a dropped error came back");
}

struct OtherError {};

// A job that has begun is waited for: afterwards nobody writes its buffer.
void check_drop_running(bool by_destructor) {
    std::vector<int> buffer(1000, 0);
    std::atomic<bool> begun{false};
    {
        ReadAhead io;
        io.start([&] {
            begun = true;
            for (int& x : buffer) x = 1;
            pause(20);
            for (int& x : buffer) x = 2;
        });
        while (!begun) pause(1);
        if (!by_destructor) {
            io.discard();
            for (const int x : buffer) require(x == 2, "discard() returned while the job ran");
            io.discard();  // nothing to drop
        }
    }
    for (int& x : buffer) {
        require(x == 2, "the destructor returned while the job ran");
        x = 0;
    }
}

// Jobs that are dropped right after start(): they ran completely or not at all.
void check_drop_at_once() {
    long ran = 0;
    for (int i = 0; i < 500; ++i) {
        ReadAhead io;
        long half = 0;
        io.start([&] {
            ++half;
            ++ran;
            ++half;
        });
        if (i % 2 == 0) io.discard();
        if (i % 4 == 0) {
            require(half == 0 || half == 2, "a dropped job stopped half way");
            io.start([&] { half = 7; });
            io.wait();
            require(half == 7, "no job runs after a dropped one");
        }
    }
    require(ran >= 0 && ran <= 500, "a job ran twice");
    const ReadAhead unused;  // no job, no thread
    require(!unused.pending(), "a new object has a job");
}

}  // namespace

int main() {
    check_two_buffers();
    check_error<std::bad_alloc>("bad_alloc");
    check_error<OtherError>("another error");
    check_drop_running(false);
    check_drop_running(true);
    check_drop_at_once();
    std::cout << "read-ahead tests passed\n";
    return 0;
}
