# Local changes to the vendored hnswlib

Upstream: https://github.com/nmslib/hnswlib (Apache-2.0). The headers carry no version string; this copy has
`stop_condition.h`, so it is from the 0.8 series. Re-apply these changes when upgrading, unless upstream has them.

| # | File | Change | Reason |
|---|---|---|---|
| 1 | `hnswalg.h` | `level_generator_lock_`, held in `getRandomLevel` | `addPoint` calls it from several threads under a per-element lock only, so the shared generator was a data race. ThreadSanitizer reports it with `tests/test_hnsw_insert.cpp` |
| 2 | `hnswalg.h` | `addPoint` reads `enterpoint_node_` before it releases `global` | Another thread writes it under `global`. Found by reading the code; ThreadSanitizer has not reported it |
| 3 | `hnswalg.h` | Guard `#ifdef USE_SSE` lookahead `_mm_prefetch` dereferences in `searchBaseLayer`, `searchBaseLayerST` and `repairConnectionsForUpdate` against `size` | Unbounded lookahead (`*(datal + j + 1)`, `*(data + j + 1)`) read past saturated upper-level `linkLists_` allocations (`+ 1` byte beyond `maxM_` entries) and read float vector data as an `int` node ID on saturated level-0 lists |

None of these change the index built by one thread.
