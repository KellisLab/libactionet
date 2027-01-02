// Benchmark, not a test: the power Q = s^(b-1) of the umap terms (PowerTable, spec §5.5) against the
// float std::pow it replaced. Prints the time per power when the calls are independent (throughput) and
// when each input depends on the previous result (latency), and the accuracy of both against std::pow in
// double, on squared distances drawn log-uniformly from [1e-4, 1e3].
//
//   ./bench_umap_power [b] [reps]      (default b = 1.929, the fit at spread = 1, min_dist = 1; 200 reps)

#include "_umap_gradients.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using actionet::umap_internal::PowerTable;

template <class F>
double ns_per_call(const std::vector<float>& s, int reps, bool chained, F f, float& sink) {
    const auto t0 = std::chrono::steady_clock::now();
    float acc = 0.0f, x = 0.0f;
    for (int r = 0; r < reps; ++r) {
        if (chained) {
            for (const float v : s) x = f(v + x * 1e-30f);  // the next input waits for this result
        } else {
            for (const float v : s) acc += f(v);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    sink += acc + x;
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / (static_cast<double>(reps) * s.size());
}

std::int64_t ulps(float x, float y) {
    std::int32_t a, b;
    std::memcpy(&a, &x, sizeof(a));
    std::memcpy(&b, &y, sizeof(b));
    return std::llabs(static_cast<std::int64_t>(a) - b);  // both positive
}

} // namespace

int main(int argc, char** argv) {
    const double b = argc > 1 ? std::atof(argv[1]) : 1.929;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 200;
    const float e = static_cast<float>(b) - 1.0f;
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> log_s(std::log(1e-4), std::log(1e3));
    std::vector<float> s(1 << 16);
    for (float& v : s) v = static_cast<float>(std::exp(log_s(rng)));

    const auto t_setup = std::chrono::steady_clock::now();
    const PowerTable table(e);
    const double setup_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_setup).count();
    const auto by_table = [&](float v) { return table(v); };
    const auto by_pow = [&](float v) { return std::pow(v, e); };

    float sink = 0.0f;
    std::printf("s^(b-1), b = %g, %zu values of s in [1e-4, 1e3], %d reps; PowerTable set up in %.1f us\n", b,
                s.size(), reps, setup_us);
    for (int round = 0; round < 3; ++round) {
        std::printf("  round %d: std::pow %.2f ns (chained %.2f ns), PowerTable %.2f ns (chained %.2f ns)\n", round,
                    ns_per_call(s, reps, false, by_pow, sink), ns_per_call(s, reps, true, by_pow, sink),
                    ns_per_call(s, reps, false, by_table, sink), ns_per_call(s, reps, true, by_table, sink));
    }

    std::int64_t worst_pow = 0, worst_table = 0, differ = 0;
    double rel_pow = 0.0, rel_table = 0.0;
    for (const float v : s) {
        const double ref = std::pow(static_cast<double>(v), static_cast<double>(e));
        const auto rounded = static_cast<float>(ref);
        const float p = std::pow(v, e), t = table(v);
        worst_pow = std::max(worst_pow, ulps(p, rounded));
        worst_table = std::max(worst_table, ulps(t, rounded));
        rel_pow = std::max(rel_pow, std::fabs(p / ref - 1.0));
        rel_table = std::max(rel_table, std::fabs(t / ref - 1.0));
        differ += p != t;
    }
    std::printf("  against std::pow in double: std::pow(float) at most %lld ulp (relative %.3e), PowerTable %lld ulp "
                "(%.3e); the two differ on %lld of %zu values (sink %g)\n",
                static_cast<long long>(worst_pow), rel_pow, static_cast<long long>(worst_table), rel_table,
                static_cast<long long>(differ), s.size(), static_cast<double>(sink));
    return 0;
}
