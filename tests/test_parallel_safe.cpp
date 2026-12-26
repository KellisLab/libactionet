// parallel_for_safe, ParallelGuard and cooperative cancellation: exceptions in a
// region are rethrown after it, thread counts match the legacy helper, and
// cancellation stops a region promptly without leaving thread-local state on
// pooled OpenMP threads.  A failure that escapes a region aborts this binary.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_parallel_safe

#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "utils_internal/utils_parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using actionet::CancellationScope;
using actionet::CancellationToken;
using actionet::Cancelled;
using actionet::ExecutionPolicy;
using actionet::ParallelGuard;
using actionet::Schedule;
using actionet::cancellation_point;
using actionet::current_cancellation_token;
using actionet::parallel_for_safe;
using actionet::policy_from_thread_no;

using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;

int g_tests_run = 0;
int g_tests_failed = 0;

void report(bool ok, const std::string& name, const std::string& details = "") {
    ++g_tests_run;
    if (ok) {
        std::fprintf(stderr, "  PASS  %s\n", name.c_str());
    } else {
        ++g_tests_failed;
        std::fprintf(stderr, "  FAIL  %s\n", name.c_str());
        if (!details.empty()) {
            std::fprintf(stderr, "        %s\n", details.c_str());
        }
    }
}

void spin_for(std::chrono::microseconds d) {
    const auto until = Clock::now() + d;
    while (Clock::now() < until) {
    }
}

long long ms_between(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration_cast<milliseconds>(to - from).count();
}

ExecutionPolicy policy_with_token(int n_threads, const CancellationToken* token) {
    ExecutionPolicy pol = policy_from_thread_no(n_threads);
    pol.cancel = token;
    return pol;
}

void test_every_iteration_runs_once() {
    const std::ptrdiff_t n = 10007;
    for (const Schedule sched : {Schedule::Static(), Schedule::Dynamic(1), Schedule::Dynamic(64)}) {
        std::vector<int> hits(n, 0);
        parallel_for_safe(0, n, policy_from_thread_no(8), sched, [&](std::ptrdiff_t i) { ++hits[i]; });
        bool ok = true;
        for (int h : hits) ok = ok && h == 1;
        report(ok, std::string("every iteration runs exactly once (") +
                       (sched.kind == Schedule::Kind::Static ? "static" : "dynamic") + ", chunk " +
                       std::to_string(sched.chunk) + ")");
    }
}

void test_parallel_for_rethrows() {
    for (const Schedule sched : {Schedule::Static(), Schedule::Dynamic(1)}) {
        std::string what;
        try {
            parallel_for_safe(0, 10000, policy_from_thread_no(8), sched, [](std::ptrdiff_t i) {
                if (i == 37) throw std::runtime_error("boom at 37");
            });
        } catch (const std::runtime_error& e) {
            what = e.what();
        }
        report(what == "boom at 37",
               std::string("parallel_for_safe rethrows a body exception at i=37 of 10000 (") +
                   (sched.kind == Schedule::Kind::Static ? "static" : "dynamic") + ")",
               "caught: '" + what + "'");
    }

    bool out_of_range = false;
    try {
        parallel_for_safe(0, 1000, policy_from_thread_no(4), Schedule::Static(),
                          [](std::ptrdiff_t i) { if (i % 7 == 3) throw std::out_of_range("every 7th"); });
    } catch (const std::out_of_range&) {
        out_of_range = true;
    }
    report(out_of_range, "exceptions from many threads: one is rethrown with its dynamic type");
}

void test_guard_rethrows() {
    ParallelGuard guard(ExecutionPolicy{});
    std::atomic<int> setups{0};
    int team = 0;
    #pragma omp parallel num_threads(8)
    {
        ParallelGuard::Worker w(guard);
        std::vector<double> scratch(16, 0.0);
        setups.fetch_add(1);
        #pragma omp single nowait
        team = omp_get_num_threads();
        #pragma omp for nowait schedule(static)
        for (long long i = 0; i < 10000; ++i) {
            w.run([&] {
                scratch[static_cast<std::size_t>(i % 16)] += 1.0;
                if (i == 37) throw std::runtime_error("guard boom");
            });
        }
        w.finish();
    }
    std::string what;
    try {
        guard.rethrow();
    } catch (const std::runtime_error& e) {
        what = e.what();
    }
    report(what == "guard boom" && guard.stopped() && setups.load() == team,
           "ParallelGuard/Worker rethrows a body exception after the region", "caught: '" + what + "'");
}

std::string compare_policy_with_legacy() {
    const int hw = static_cast<int>(actionet::get_max_threads());
    for (int n : {0, 1, 2, hw + 5, -1}) {
        const ExecutionPolicy pol = policy_from_thread_no(n);
        for (int cap : {0, 1, 3, hw + 5}) {
            const int got = pol.resolved_threads(cap);
            const int want = static_cast<int>(actionet::get_num_threads_nested_safe(
                static_cast<unsigned int>(cap), static_cast<unsigned int>(n)));
            if (got != want) {
                return "n_threads=" + std::to_string(n) + " cap=" + std::to_string(cap) + ": " +
                       std::to_string(got) + " vs " + std::to_string(want);
            }
        }
        if (pol.resolved_threads() != static_cast<int>(actionet::get_num_threads_nested_safe(
                                          0, static_cast<unsigned int>(n)))) {
            return "default cap differs for n_threads=" + std::to_string(n);
        }
    }
    return "";
}

void test_resolved_threads() {
    const int hw = static_cast<int>(actionet::get_max_threads());
    std::string failure = compare_policy_with_legacy();
    report(failure.empty(), "resolved_threads matches get_num_threads_nested_safe outside a region", failure);
    report(policy_from_thread_no(0).resolved_threads() == hw &&
               policy_from_thread_no(hw + 5).resolved_threads() == hw &&
               policy_from_thread_no(1).resolved_threads() == 1 &&
               policy_from_thread_no(0).resolved_threads(3) == std::min(3, hw),
           "outside a region: 0 and hw+5 resolve to get_max_threads(), caps apply");

    for (int team : {1, 2}) {
        std::string inside;
        bool all_serial = true;
        #pragma omp parallel num_threads(team)
        {
            const std::string f = compare_policy_with_legacy();
            const bool serial = policy_from_thread_no(0).resolved_threads() == 1;
            #pragma omp critical(test_parallel_safe_resolved)
            {
                if (!f.empty() && inside.empty()) inside = f;
                all_serial = all_serial && serial;
            }
        }
        report(inside.empty() && all_serial,
               "inside a num_threads(" + std::to_string(team) + ") region: matches and resolves to 1", inside);
    }

    actionet::OuterParallelRegionScope outer;
    failure = compare_policy_with_legacy();
    report(failure.empty() && policy_from_thread_no(0).resolved_threads() == 1,
           "under OuterParallelRegionScope: matches and resolves to 1", failure);
}

void test_cancel_latency() {
    const auto every = milliseconds(50);
    const auto trigger_after = milliseconds(150);

    {
        const auto t0 = Clock::now();
        CancellationToken token([&] { return Clock::now() - t0 >= trigger_after; }, every);
        bool cancelled = false;
        try {
            parallel_for_safe(0, 8000, policy_with_token(4, &token), Schedule::Dynamic(1),
                              [](std::ptrdiff_t) { spin_for(milliseconds(1)); });
        } catch (const Cancelled&) {
            cancelled = true;
        }
        const long long latency = ms_between(t0 + trigger_after, Clock::now());
        report(cancelled && latency < 2 * every.count(),
               "poll true after 150 ms raises Cancelled within 2x the 50 ms poll interval",
               "cancelled=" + std::to_string(cancelled) + " latency=" + std::to_string(latency) + " ms");
    }

    // The owner gets the cheap first static block and must keep polling while
    // the other threads work; they never poll themselves.
    const ExecutionPolicy probe = policy_from_thread_no(4);
    const int nt = probe.resolved_threads();
    if (nt < 2) {
        report(true, "owner keeps polling after its share (skipped: one thread available)");
        return;
    }
    const std::ptrdiff_t per_thread = 500;
    const std::ptrdiff_t n = per_thread * nt;
    const auto t0 = Clock::now();
    CancellationToken token([&] { return Clock::now() - t0 >= trigger_after; }, every);
    bool cancelled = false;
    try {
        parallel_for_safe(0, n, policy_with_token(4, &token), Schedule::Static(), [&](std::ptrdiff_t i) {
            if (i >= per_thread) spin_for(milliseconds(1));
        });
    } catch (const Cancelled&) {
        cancelled = true;
    }
    const long long latency = ms_between(t0 + trigger_after, Clock::now());
    report(cancelled && latency < 2 * every.count(),
           "owner keeps polling after its own share until the team is done",
           "cancelled=" + std::to_string(cancelled) + " latency=" + std::to_string(latency) + " ms");
}

void test_poll_owner_and_rate() {
    const auto owner = std::this_thread::get_id();
    std::atomic<int> polls{0};
    std::atomic<int> foreign{0};
    CancellationToken token([&] {
        polls.fetch_add(1);
        if (std::this_thread::get_id() != owner) foreign.fetch_add(1);
        return false;
    }, milliseconds(20));
    CancellationScope scope(&token);
    const auto t0 = Clock::now();
    parallel_for_safe(0, 400, policy_from_thread_no(4), Schedule::Dynamic(1), [](std::ptrdiff_t) {
        spin_for(milliseconds(1));
        cancellation_point();
    });
    const long long elapsed = ms_between(t0, Clock::now());
    report(foreign.load() == 0 && polls.load() >= 1 && polls.load() <= elapsed / 20 + 2,
           "poll runs only on the owner thread, at most once per interval",
           "polls=" + std::to_string(polls.load()) + " foreign=" + std::to_string(foreign.load()) +
               " elapsed=" + std::to_string(elapsed) + " ms");

    bool poll_error = false;
    CancellationToken failing([]() -> bool { throw std::runtime_error("poll failed"); });
    try {
        parallel_for_safe(0, 100, policy_with_token(4, &failing), Schedule::Static(), [](std::ptrdiff_t) {});
    } catch (const std::runtime_error& e) {
        poll_error = std::string(e.what()) == "poll failed";
    }
    report(poll_error, "an exception from poll() is rethrown after the region");
}

void test_cancellation_point() {
    bool threw = false;
    try {
        cancellation_point();
    } catch (...) {
        threw = true;
    }
    report(!threw && current_cancellation_token() == nullptr, "cancellation_point without a token is a no-op");

    CancellationToken token;
    token.request();
    {
        CancellationScope scope(&token);
        threw = false;
        try {
            cancellation_point();
        } catch (const Cancelled&) {
            threw = true;
        }
        report(threw, "cancellation_point outside any region throws once requested");

        std::atomic<int> reached{0};
        int team = 0;
        #pragma omp parallel num_threads(2)
        {
            cancellation_point();
            #pragma omp parallel num_threads(2)
            {
                cancellation_point();
            }
            #pragma omp single nowait
            team = omp_get_num_threads();
            reached.fetch_add(1);
        }
        report(reached.load() == team, "cancellation_point in raw and nested raw regions does not throw");

        // A guard created inside a raw region cannot unwind, so it ignores the
        // requested token instead of throwing Cancelled into the raw block.
        std::atomic<int> ran{0};
        #pragma omp parallel num_threads(2)
        {
            parallel_for_safe(0, 8, policy_from_thread_no(1), Schedule::Static(),
                              [&](std::ptrdiff_t) { ran.fetch_add(1); });
        }
        report(ran.load() == 8 * team, "a guard inside a raw region ignores cancellation");
    }

    CancellationToken late;
    std::atomic<int> nested_reached{0};
    bool cancelled = false;
    try {
        parallel_for_safe(0, 64, policy_with_token(2, &late), Schedule::Static(), [&](std::ptrdiff_t) {
            late.request();
            #pragma omp parallel num_threads(2)
            {
                cancellation_point();
                nested_reached.fetch_add(1);
            }
            cancellation_point();
        });
    } catch (const Cancelled&) {
        cancelled = true;
    }
    report(cancelled && nested_reached.load() >= 1,
           "in a guarded body: throws at the guard's level, not in a nested raw region");
}

void test_scope_nesting() {
    CancellationToken a;
    CancellationToken b;
    bool ok = current_cancellation_token() == nullptr;
    {
        CancellationScope sa(&a);
        ok = ok && current_cancellation_token() == &a;
        {
            CancellationScope sb(&b);
            ok = ok && current_cancellation_token() == &b;
            {
                CancellationScope none(nullptr);
                ok = ok && current_cancellation_token() == nullptr;
            }
            ok = ok && current_cancellation_token() == &b;
        }
        ok = ok && current_cancellation_token() == &a;
    }
    ok = ok && current_cancellation_token() == nullptr;
    report(ok, "CancellationScope nests and restores the previous token");
}

int count_threads_with_state(int team) {
    std::atomic<int> stale{0};
    #pragma omp parallel num_threads(team)
    {
        if (current_cancellation_token() != nullptr || actionet::detail::guarded_level_() != -1) {
            stale.fetch_add(1);
        }
    }
    return stale.load();
}

void test_no_stale_state() {
    CancellationToken token;
    std::atomic<int> saw{0};
    parallel_for_safe(0, 64, policy_with_token(4, &token), Schedule::Static(), [&](std::ptrdiff_t) {
        if (current_cancellation_token() == &token && actionet::detail::guarded_level_() == 1) saw.fetch_add(1);
    });
    report(saw.load() == 64, "guarded bodies see the token and the guarded level");
    report(count_threads_with_state(4) == 0, "after a guarded region, a raw region sees no token on any thread");

    try {
        parallel_for_safe(0, 64, policy_with_token(4, &token), Schedule::Dynamic(1), [](std::ptrdiff_t i) {
            if (i == 5) throw std::runtime_error("x");
        });
    } catch (const std::runtime_error&) {
    }
    report(count_threads_with_state(4) == 0, "after a region that threw, no thread keeps the token");
}

void test_explicit_token_wins() {
    CancellationToken bridge;
    CancellationToken explicit_token;
    CancellationScope scope(&bridge);

    ExecutionPolicy pol = policy_from_thread_no(4);
    const bool bridge_used = actionet::effective_token(pol) == &bridge;
    pol.cancel = &explicit_token;
    const bool explicit_used = actionet::effective_token(pol) == &explicit_token;

    std::atomic<int> wrong{0};
    parallel_for_safe(0, 64, pol, Schedule::Static(), [&](std::ptrdiff_t) {
        if (current_cancellation_token() != &explicit_token) wrong.fetch_add(1);
    });
    report(bridge_used && explicit_used && wrong.load() == 0,
           "an explicit policy token wins over the bridge, in the body too");

    bridge.request();
    bool cancelled = false;
    try {
        parallel_for_safe(0, 64, pol, Schedule::Static(), [](std::ptrdiff_t) {});
    } catch (const Cancelled&) {
        cancelled = true;
    }
    report(!cancelled, "a requested bridge token is ignored when the policy has its own");

    explicit_token.request();
    std::atomic<int> ran{0};
    try {
        parallel_for_safe(0, 64, pol, Schedule::Static(), [&](std::ptrdiff_t) { ran.fetch_add(1); });
    } catch (const Cancelled&) {
        cancelled = true;
    }
    report(cancelled && ran.load() == 0, "a token requested before the region skips every iteration");
}

// The pattern of decompACTION: `jobs` guarded iterations on a team of `threads`, each handing
// out `blocks` shared blocks.
template <class Block>
void run_shared(int threads, int jobs, std::ptrdiff_t blocks, const ExecutionPolicy& pol, Block&& block) {
    ParallelGuard guard(pol);
    #pragma omp parallel num_threads(threads)
    {
        ParallelGuard::Worker worker(guard);
        #pragma omp for nowait schedule(dynamic, 1)
        for (int job = 0; job < jobs; ++job) {
            worker.run([&] { actionet::share_blocks(blocks, true, [&](std::ptrdiff_t b) { block(job, b); }); });
        }
        worker.finish(/*help=*/true);
    }
    guard.rethrow();
}

void test_share_blocks() {
    const ExecutionPolicy pol;
    for (int threads : {1, 4, 8}) {
        const int jobs = 3;
        const std::ptrdiff_t blocks = 200;
        std::vector<std::atomic<int>> runs(jobs * blocks);
        std::vector<std::atomic<int>> used(threads);
        run_shared(threads, jobs, blocks, pol, [&](int job, std::ptrdiff_t b) {
            ++runs[job * blocks + b];
            ++used[omp_get_thread_num()];
            spin_for(std::chrono::microseconds(100));
        });
        const bool once = std::all_of(runs.begin(), runs.end(), [](const std::atomic<int>& r) { return r == 1; });
        const auto n_used = std::count_if(used.begin(), used.end(), [](const std::atomic<int>& u) { return u > 0; });
        report(once, "share_blocks runs every block once on " + std::to_string(threads) + " threads");
        report(n_used > std::min(threads, jobs) || threads == 1,
               "threads without a job help (" + std::to_string(n_used) + " of " + std::to_string(threads) + " worked)");
    }

    // More blocks than libgomp shares as tasks (64 per thread), handed out by thread 1, so that
    // the token's owner (thread 0) can only help.
    const auto run_on_thread_1 = [](const ExecutionPolicy& policy, std::ptrdiff_t blocks, auto&& block) {
        ParallelGuard guard(policy);
        #pragma omp parallel num_threads(4)
        {
            ParallelGuard::Worker worker(guard);
            if (omp_get_thread_num() == 1) worker.run([&] { actionet::share_blocks(blocks, true, block); });
            worker.finish(/*help=*/true);
        }
        guard.rethrow();
    };
    {
        std::vector<std::atomic<int>> runs(3000);
        std::vector<std::atomic<int>> used(4);
        run_on_thread_1(pol, 3000, [&](std::ptrdiff_t b) {
            ++runs[b];
            ++used[omp_get_thread_num()];
            spin_for(std::chrono::microseconds(100));
        });
        const bool once = std::all_of(runs.begin(), runs.end(), [](const std::atomic<int>& r) { return r == 1; });
        const auto n_used = std::count_if(used.begin(), used.end(), [](const std::atomic<int>& u) { return u > 0; });
        report(once && n_used == 4, "3000 blocks run once each, shared by 4 threads", std::to_string(n_used) + " worked");
    }
    for (bool in_blocks : {true, false}) {
        const auto start = Clock::now();
        CancellationToken token([&] { return ms_between(start, Clock::now()) > 100; }, milliseconds(20));
        ExecutionPolicy cancellable;
        cancellable.cancel = &token;
        bool cancelled = false;
        try {
            if (in_blocks) {
                run_on_thread_1(cancellable, 100000, [](std::ptrdiff_t) { spin_for(std::chrono::microseconds(200)); });
            } else {
                // Serial work between shared calls: the idle owner must still poll.
                ParallelGuard guard(cancellable);
                #pragma omp parallel num_threads(4)
                {
                    ParallelGuard::Worker worker(guard);
                    if (omp_get_thread_num() == 1) {
                        worker.run([&] {
                            for (int i = 0; i < 100000; ++i) {
                                spin_for(std::chrono::microseconds(200));
                                cancellation_point();
                            }
                        });
                    }
                    worker.finish(/*help=*/true);
                }
                guard.rethrow();
            }
        } catch (const Cancelled&) {
            cancelled = true;
        }
        const long long ms = ms_between(start, Clock::now());
        report(cancelled && ms < 1000,
               std::string("an owner without a job of its own cancels ") + (in_blocks ? "shared blocks" : "serial work"),
               "after " + std::to_string(ms) + " ms");
    }

    for (int threads : {1, 6}) {
        std::string what;
        std::atomic<int> started{0};
        try {
            run_shared(threads, 2, 2000, pol, [&](int job, std::ptrdiff_t b) {
                ++started;
                if (job == 1 && b == 5) throw std::invalid_argument("block 5");
                spin_for(std::chrono::microseconds(20));
            });
        } catch (const std::invalid_argument& e) {
            what = e.what();
        }
        report(what == "block 5", "an exception in a shared block is rethrown after the region, " +
                                      std::to_string(threads) + " threads", what);
    }

    // Cancelled by the owner's poll while all the work is in shared blocks.
    for (int threads : {1, 2, 8}) {
        const auto start = Clock::now();
        CancellationToken token([&] { return ms_between(start, Clock::now()) > 100; }, milliseconds(20));
        ExecutionPolicy cancellable;
        cancellable.cancel = &token;
        bool cancelled = false;
        try {
            run_shared(threads, 1, 1 << 20, cancellable, [&](int, std::ptrdiff_t) { spin_for(std::chrono::microseconds(200)); });
        } catch (const Cancelled&) {
            cancelled = true;
        }
        const long long ms = ms_between(start, Clock::now());
        report(cancelled && ms < 1000, "shared blocks are cancelled on " + std::to_string(threads) + " threads",
               "after " + std::to_string(ms) + " ms");
    }

    // Inside a raw OpenMP region, ParallelGuard suppresses cancellation even when nested
    // for_each_block calls receive an explicit pol.cancel token (must not std::terminate).
    {
        CancellationToken cancelled_token;
        cancelled_token.request();
        ExecutionPolicy cancellable;
        cancellable.n_threads = 2;
        cancellable.cancel = &cancelled_token;
        std::atomic<int> ran{0};
        #pragma omp parallel num_threads(2)
        {
            #pragma omp single
            {
                ParallelGuard guard(cancellable);
                #pragma omp parallel num_threads(1)
                {
                    ParallelGuard::Worker w(guard);
                    w.run([&] {
                        actionet::for_each_block(4, cancellable, true, [&](std::ptrdiff_t) { ++ran; });
                    });
                    w.finish(true);
                }
                guard.rethrow();
            }
        }
        report(ran.load() == 4, "for_each_block inside raw OpenMP suppresses pol.cancel without terminating",
               "ran " + std::to_string(ran.load()));
    }

    // for_each_block(0, ...) is a no-op, and 64-bit caps / negative n_threads resolve safely.
    {
        std::atomic<int> calls{0};
        actionet::for_each_block(0, ExecutionPolicy{}, true, [&](std::ptrdiff_t) { ++calls; });
        ExecutionPolicy neg;
        neg.n_threads = -1;
        const int64_t huge_cap = (int64_t{1} << 33) + 1;
        report(calls.load() == 0 && neg.resolved_threads() == static_cast<int>(actionet::get_max_threads()) &&
                   ExecutionPolicy{}.resolved_threads(huge_cap) == static_cast<int>(actionet::get_max_threads()),
               "for_each_block(0) is a no-op and 64-bit/negative thread caps resolve safely");
    }
}

void test_throw_if() {
    std::string what;
    try {
        actionet::throw_if(true, "k_max (", 10, ") exceeds the rank ", 5);
    } catch (const std::invalid_argument& e) {
        what = e.what();
    }
    bool threw = false;
    try {
        actionet::throw_if(false, "unused");
    } catch (...) {
        threw = true;
    }
    report(what == "k_max (10) exceeds the rank 5" && !threw,
           "throw_if throws std::invalid_argument with the joined message", "message: '" + what + "'");
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running parallel safety tests (%u threads available)\n", actionet::get_max_threads());

    test_every_iteration_runs_once();
    test_parallel_for_rethrows();
    test_guard_rethrows();
    test_resolved_threads();
    test_cancel_latency();
    test_poll_owner_and_rate();
    test_cancellation_point();
    test_scope_nesting();
    test_no_stale_state();
    test_explicit_token_wins();
    test_share_blocks();
    test_throw_if();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
