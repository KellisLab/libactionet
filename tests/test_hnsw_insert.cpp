// Parallel insertion into the vendored hnswlib index: every point ends up in the
// index and finds itself.  It uses std::thread, not OpenMP, so that ThreadSanitizer
// can check the vendored patches (include/extern/hnswlib/VENDORED_PATCHES.md)
// without an instrumented OpenMP runtime:
//
//   c++ -std=c++17 -O1 -g -fsanitize=thread -Iinclude/extern tests/test_hnsw_insert.cpp && ./a.out

#include "hnswlib/hnswlib.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

namespace {

bool run_concurrent_search(const hnswlib::HierarchicalNSW<float>& index, const std::vector<float>& X, std::size_t n,
                           std::size_t dim, std::size_t n_threads, std::size_t k, std::size_t& found_out) {
    std::atomic<std::size_t> found{0};
    std::atomic<bool> valid{true};
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (std::size_t t = 0; t < n_threads; ++t) {
        pool.emplace_back([&, t] {
            std::size_t local_found = 0;
            bool local_valid = true;
            for (std::size_t i = t; i < n; i += n_threads) {
                auto nearest = index.searchKnn(X.data() + i * dim, k);
                if (nearest.empty()) {
                    local_valid = false;
                    continue;
                }
                bool saw_self = false;
                while (!nearest.empty()) {
                    const auto top = nearest.top();
                    nearest.pop();
                    if (!std::isfinite(top.first) || top.second >= n) local_valid = false;
                    if (top.second == i) saw_self = true;
                }
                local_found += saw_self;
            }
            found.fetch_add(local_found, std::memory_order_relaxed);
            if (!local_valid) valid.store(false, std::memory_order_relaxed);
        });
    }
    for (std::thread& thread : pool) thread.join();
    found_out = found.load();
    return valid.load();
}

} // namespace

int main() {
    constexpr std::size_t n = 4000;
    constexpr std::size_t dim = 9;  // odd: the label after the vector is 8-byte aligned
    constexpr std::size_t n_threads = 8;

    std::mt19937_64 gen(1);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    std::vector<float> X(n * dim);
    for (float& x : X) x = uniform(gen);

    hnswlib::L2Space space(dim);
    // Small M=4 gives many levels and saturates upper and base link lists (exercising SSE prefetch bounds).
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

    // Concurrent searchKnn after parallel addPoint (exercises searchBaseLayerST SSE prefetch paths).
    std::size_t found_concurrent = 0;
    if (!run_concurrent_search(index, X, n, dim, n_threads, /*k=*/10, found_concurrent)) {
        std::printf("FAIL: invalid neighbor or non-finite distance in concurrent searchKnn\n");
        return 1;
    }
    if (found_concurrent < n * 95 / 100) {
        std::printf("FAIL: only %zu of %zu points found themselves in concurrent searchKnn\n", found_concurrent, n);
        return 1;
    }

    // Exercise updatePoint -> repairConnectionsForUpdate on the saturated M=4 index, then re-query concurrently.
    for (std::size_t i = 0; i < 64; ++i) {
        X[i * dim] = std::min(1.0f, X[i * dim] + 1e-4f);
        index.addPoint(X.data() + i * dim, i);
    }
    std::size_t found_after_update = 0;
    if (!run_concurrent_search(index, X, n, dim, n_threads, /*k=*/1, found_after_update)) {
        std::printf("FAIL: invalid neighbor or non-finite distance after updatePoint\n");
        return 1;
    }
    // The search is approximate, so a few points may be missed.
    if (found_after_update < n * 95 / 100) {
        std::printf("FAIL: only %zu of %zu points find themselves after update\n", found_after_update, n);
        return 1;
    }
    std::printf("ok: %zu (k=10 concurrent) and %zu (k=1 post-update) of %zu points find themselves\n",
                found_concurrent, found_after_update, n);
    return 0;
}
