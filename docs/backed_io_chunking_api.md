# Backed Sparse I/O Chunking API (C++/pybind)

This note documents the backed sparse read-chunk controls exposed by the C++
API and low-level pybind bindings.

## Where the API lives

- C++ constructor:
  - `actionet::BackedSparseMatrixOperator(...)`
  - declared in `include/io/backed_h5ad/backed_sparse_matrix_operator.hpp`
- C++ factory:
  - `actionet::createBackedOperator(...)`
  - declared in `include/io/backed_h5ad/create_backed_operator.hpp`
- pybind low-level binding (in `actionet-python` repo):
  - `_core.create_backed_operator(...)`. The operator classes are registered
    without a constructor; the factory is the only way to create one.

These parameters are currently exposed at the low-level `_core` interface. The
high-level Python frontend functions are intentionally not wired to the new
fraction knob yet.

Thread control wiring:

- High-level `run_svd(...)` and `reduce_kernel(...)` pass
  `backed_n_threads -> _core.create_backed_operator(..., n_threads=...)`.
- In-memory dense/sparse paths are unchanged and continue to rely on
  BLAS/library threading behavior.

## Parameters

For sparse-backed operators, the new controls are:

- `io_target_chunk_bytes` (`size_t`, default `0`)
- `io_target_chunk_fraction_of_cap` (`double`, default `0.5`)
- `n_threads` (`int`, default `0`; `0` = auto, `1` = serial)

Behavior:

- If `io_target_chunk_bytes > 0`, that explicit byte budget is used. It is
  not capped.
- If `io_target_chunk_bytes == 0`, an automatic target is computed from
  `chunk_size`, sparse structure, and `io_target_chunk_fraction_of_cap`, and
  capped at 256 MiB.

The resolved target is readable as `targetChunkNnz()` in C++ and as the
`target_chunk_nnz` property in Python.

Every streaming pass splits the major axis (rows for CSR, columns for CSC)
into blocks of at most `chunk_size` entries. A block also ends at the first
entry that brings its NNZ to `target_chunk_nnz` or above. A block always
holds at least one major-axis entry, so one entry denser than the target
still loads whole. The operator products, `rowStats`, CSR column
extraction, and the backed specificity scans all use this partition.

## Mathematical relationship

Let:

- `bytes_per_nnz = sizeof(double) + sizeof(uint64_t) = 16`, the size of one
  cached value plus its index
- `mean_nnz_per_obs = total_nnz / n_obs`, for both CSR and CSC
- `estimated_cap_nnz = chunk_size * mean_nnz_per_obs`
- `byte_cap = 256 MiB` (the dense operator's default slab budget)

Then auto-targeting uses:

- `target_chunk_nnz = min(ceil(io_target_chunk_fraction_of_cap * estimated_cap_nnz), byte_cap / bytes_per_nnz)`
- `target_chunk_bytes = target_chunk_nnz * bytes_per_nnz`

The budget is in observation-row equivalents for both orientations. A CSC
major-axis entry is a whole gene column, and its NNZ grows with the cell
count. Under the old per-axis-entry mean, the CSC target grew with the cell
count too. An atlas-shaped CSC (1.58M cells, about 195k NNZ per gene) got
about 8e8 NNZ, a 12.8 GB cache. The CSR target is unchanged below the cap.
The same matrix gets the same target in either orientation.

Equivalent MB form (sparse cap estimate):

- `estimated_cap_mb ~= chunk_size * mean_nnz_per_obs * 16 / 2^20`
- `auto_target_mb ~= min(io_target_chunk_fraction_of_cap * estimated_cap_mb, 256)`

So for a fixed dataset structure, auto target is approximately linear in
`chunk_size` until it reaches the 256 MiB cap (`16,777,216` NNZ).

Block boundaries do not change results. Each kernel either accumulates
per major-axis entry into an output slot that starts at zero, or adds into
the output in ascending major-axis order. Neither depends on where blocks
start or end. A different target changes I/O granularity and peak memory,
not values.

## Why default fraction is 0.5

A coarse sweep on
`data/adata_agg_Hm_STR_MSN_1000plus_only_processed.h5ad` showed:

- `0.75 * cap` reduced memory, but left substantial avoidable RSS.
- `0.5 * cap` preserved practical backed SVD throughput while reducing peak RSS
  much more aggressively.

Integrated benchmark summary artifact:

- `tests/_tmp_chunk_target_integration_summary.json`

On that dataset, relative to prior backed defaults:

- Halko: about `+4%` wall-time, about `-61%` peak RSS
- Retired IRLB (replaced in PI by clean-room Block Lanczos): about `+4%` wall-time, about `-61%` peak RSS

Given the memory-first objective for backed atlas-scale workloads, `0.5` is the
default auto-target fraction.

## Backed Dense Operator

The dense counterpart lives at `actionet::BackedDenseMatrixOperator` (declared
in `include/io/backed_h5ad/backed_dense_matrix_operator.hpp`) and is selected
automatically by `createBackedOperator(...)` when the h5ad group is a dense
2-D dataset (rather than a CSR/CSC group).

The dense operator uses a distinct chunking model:

- Constructor parameters `chunk_size` and `slab_byte_budget` (default
  `256 MiB`).
- `chunk_size` is an **upper bound** on the number of observation rows loaded
  per slab.  The effective slab height (`effectiveChunkSize()`) is
  `min(chunk_size, floor(slab_byte_budget / (n_var * sizeof(double))))`,
  clamped to at least 1 row.
- The transposed slab (`n_var x rows_in_slab`) is cached with LRU-1 semantics;
  a repeated request within the same slab reuses the cached buffer.
- `slab_byte_budget` protects wide (n_var-heavy) datasets from unbounded RSS
  when the caller asks for a large `chunk_size`.

`n_threads` has the same semantics as for the sparse operator: it controls the
OpenMP thread count used by the internal compute loops (per-row scaling,
log1p pass, gather/scatter for `matmat`/`rmatmat`).  `0` = auto, `1` = serial.

Both sparse and dense operators apply the lazy transform in-place on the
cached chunk/slab (never on the on-disk data), so switching `row_scale` or
`apply_log1p` requires constructing a new operator.

The lazy transform is exact: `log1p(row_scale * x) * log_scale` with
`std::log1p` in double (`include/io/backed_h5ad/lazy_transform.hpp`), the
function the native persisted transform uses at pseudocount 1. Zeros stay
exactly zero. Chunks of `2^20` values or more are transformed on the
operator's thread team; results do not depend on the thread count.

## Lifetime and open errors

`close()` releases the HDF5 identifiers and, for the sparse operator, the
chunk cache. A closed operator throws `std::invalid_argument` ("operator is
closed") from every method that reads the matrix; `rows()`, `cols()`,
`filePath()` and `groupPath()` keep working.

A read-only open that fails because another handle holds the file throws
`actionet::h5::FileLockError` (`include/io/backed_h5ad/file_lock_error.hpp`,
`_core.BackedFileLockError` in Python); callers may retry it. Every other
open failure throws `std::runtime_error`. Both messages end with HDF5's
reason.

## Thread-safety contract

Both backed operators (sparse and dense) follow the same rule:

- All `const` methods are safe to call on **different** operator instances
  concurrently.
- A **single** operator instance is not re-entrant across host threads
  because the chunk/slab cache is mutable.
- Internal OpenMP parallelism is applied only after the cache is populated,
  so worker threads see a stable, read-only buffer.
- Callers must serialise access to a given operator instance across host
  threads.
