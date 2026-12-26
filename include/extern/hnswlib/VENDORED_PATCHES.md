# Local changes to the vendored hnswlib

Upstream: https://github.com/nmslib/hnswlib (Apache-2.0). The headers carry no version string; this copy has
`stop_condition.h`, so it is from the 0.8 series. Re-apply these changes when upgrading, unless upstream has them.

| # | File | Change | Reason |
|---|---|---|---|
| 1 | `hnswalg.h` | `level_generator_lock_`, held in `getRandomLevel` | `addPoint` calls it from several threads under a per-element lock only, so the shared generator was a data race. ThreadSanitizer reports it with `tests/test_hnsw_insert.cpp` |
| 2 | `hnswalg.h` | `addPoint` reads `enterpoint_node_` before it releases `global` | Another thread writes it under `global`. Found by reading the code; ThreadSanitizer has not reported it |

Neither changes the index built by one thread.
