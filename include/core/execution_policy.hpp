#ifndef ACTIONET_CORE_EXECUTION_POLICY_HPP
#define ACTIONET_CORE_EXECUTION_POLICY_HPP

// Dependency-free (no Armadillo) so CUDA translation units can include it.

#include "core/threads.hpp"

#include <cstddef>
#include <cstdint>

namespace actionet {

enum class Backend : uint8_t { Cpu = 0 /* Cuda reserved */ };

class CancellationToken;  // core/parallel.hpp

struct ExecutionPolicy {
    int n_threads = 0;               // 0 = all available, 1 = serial, >1 = cap (legacy thread_no semantics)
    Backend backend = Backend::Cpu;
    bool deterministic = false;      // results independent of n_threads where a kernel supports it
    uint64_t seed = 0;
    size_t memory_budget_bytes = 0;  // 0 = kernel default
    const CancellationToken* cancel = nullptr;  // explicit token; wins over the thread-local bridge
    bool verbose = true;             // progress messages on stdout, in functions that print any
    int64_t work_per_thread = 0;     // least work worth one more thread, in kernels that limit it; 0 = kernel default

    // Threads for a new parallel region: 1 below any OpenMP region or inside an
    // OuterParallelRegionScope, otherwise n_threads resolved against cap
    // (<=0 = no cap) and get_max_threads().  Equals
    // get_num_threads_nested_safe(cap, n_threads).
    int resolved_threads(int64_t cap = 0) const {
        if (detail::nested_serial_()) return 1;
        return static_cast<int>(detail::capped_threads_(cap, n_threads));
    }
};

inline ExecutionPolicy policy_from_thread_no(int thread_no) {
    ExecutionPolicy pol;
    pol.n_threads = thread_no;
    return pol;
}

} // namespace actionet

#endif //ACTIONET_CORE_EXECUTION_POLICY_HPP
