// Parallel insertion into the vendored hnswlib index: every point ends up in the
// index and finds itself.  It uses std::thread, not OpenMP, so that ThreadSanitizer
// can check the vendored patches (include/extern/hnswlib/VENDORED_PATCHES.md)
// without an instrumented OpenMP runtime:
//
//   c++ -std=c++17 -O1 -g -fsanitize=thread -Iinclude/extern tests/test_hnsw_insert.cpp && ./a.out

#include "hnswlib/hnswlib.h"

#include <cstdio>
#include <random>
#include <thread>
#include <vector>

int main() {
    constexpr std::size_t n = 4000;
    constexpr std::size_t dim = 9;  // odd: the label after the vector is 8-byte aligned
    constexpr std::size_t n_threads = 8;

    std::mt19937_64 gen(1);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<float> X(n * dim);
    for (float& x : X) x = uniform(gen);

    hnswlib::L2Space space(dim);
    // A small M gives many levels, so the entry point changes often.
    hnswlib::HierarchicalNSW<float> index(&space, n, /*M=*/4, /*ef_construction=*/40);
    index.setEf(60);

    std::vector<std::thread> pool;
    for (std::size_t t = 0; t < n_threads; ++t) {
        pool.emplace_back([&, t] {
            for (std::size_t i = t; i < n; i += n_threads) index.addPoint(X.data() + i * dim, i);
        });
    }
    for (std::thread& thread : pool) thread.join();

    if (index.getCurrentElementCount() != n) {
        std::printf("FAIL: %zu of %zu points inserted\n", index.getCurrentElementCount(), n);
        return 1;
    }
    std::size_t found = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto nearest = index.searchKnn(X.data() + i * dim, 1);
        found += !nearest.empty() && nearest.top().second == i;
    }
    // The search is approximate, so a few points may be missed.
    if (found < n * 95 / 100) {
        std::printf("FAIL: only %zu of %zu points find themselves\n", found, n);
        return 1;
    }
    std::printf("ok: %zu of %zu points find themselves\n", found, n);
    return 0;
}
