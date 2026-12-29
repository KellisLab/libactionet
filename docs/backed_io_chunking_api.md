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

The major axis (rows for CSR, columns for CSC) is split into blocks once,
when the operator is constructed, by the pure planner
`backed::plan_blocks` (`include/io/backed_h5ad/block_planner.hpp`); the plan
is readable as `blocks()`. A block has at most `chunk_size` entries, and ends
at the first entry that brings its NNZ to `target_chunk_nnz` or above. A block
always holds at least one major-axis entry, so one entry denser than the
target still loads whole. A block also stays within `2^31 - 1` nonzeros, so
that its block-local offsets fit 32 bits, unless a single entry has more. The
operator products, `rowStats`, CSR column extraction, the backed specificity
scans and `for_each_block()` all use this partition.

## Mathematical relationship

Let:

- `bytes_per_nnz`: the bytes one nonzero takes while a block is decoded
  (`backed::decode_bytes_per_nnz`): the raw value and index at the widths of
  the file, plus the decoded value or index when it has another width and so
  cannot be decoded in place. 12 for float64 values with int32 indices; 16 for
  float32 values with a lazy transform (4 raw, 8 decoded, 4 index); 8 for
  float32 values without one. (Until P8 it was a fixed 16, for a double and a
  64-bit index, while a chunk really took 32 to 48.)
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

- `estimated_cap_mb ~= chunk_size * mean_nnz_per_obs * bytes_per_nnz / 2^20`
- `auto_target_mb ~= min(io_target_chunk_fraction_of_cap * estimated_cap_mb, 256)`

So for a fixed dataset structure, auto target is approximately linear in
`chunk_size` until it reaches the 256 MiB cap (`22,369,621` NNZ at 12 bytes
per nonzero). The automatic target below the cap does not depend on
`bytes_per_nnz`; an explicit `io_target_chunk_bytes` and the cap do.

Block boundaries do not change results. The products and the row statistics
run the block kernels of `kernels/sparse_kernels.hpp` (`spmm_block`,
`group_sum_block`, `sums_block`): a block either writes its own output rows,
or adds to an output that was zeroed before the first block, in ascending
major-axis order. Every output element receives the additions of the
in-memory kernel in the same order, so backed products are bitwise equal to
the in-memory ones for every block size and thread count. A different target
changes I/O granularity and peak memory, not values.

## Reading and decoding a block

Each block is read in one guarded HDF5 section, at the widths of the file,
into buffers that the operator keeps for all blocks and all calls. It is then
decoded in one pass over its major-axis entries, on the calling thread or on
the operator's team (`include/io/backed_h5ad/decoded_block.hpp`,
`src/io/backed_h5ad/block_decode.hpp`):

- indices are checked against the sign and the minor extent, and converted to
  `int32` when the minor extent and the block's nonzeros fit, else `int64`,
  with a block-local `indptr` of the same type;
- values are converted to float64 and the lazy transform is applied; float32
  values without a transform stay float32;
- a block with unsorted or duplicate indices is canonicalized: sorted,
  duplicates summed in stored order before the transform, explicit zeros kept;
- a pass that needs only the pattern does not read `data`.

The buffers hold one decoded block. A request for that block reads nothing,
so a matrix that fits one block is read once for any number of products.

`for_each_block(visitor, content)` hands every decoded block to a visitor, in
file order, as a `backed::DecodedBlock` (a `SparseView` of the block, its
outer range and its entry range in the file).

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

Both sparse and dense operators apply the lazy transform in memory, to the
decoded block or slab (never to the on-disk data), so switching `row_scale` or
`apply_log1p` requires constructing a new operator.

The lazy transform is exact: `log1p(row_scale * x) * log_scale` with
`std::log1p` in double (`include/io/backed_h5ad/lazy_transform.hpp`), the
function the native persisted transform uses at pseudocount 1. Zeros stay
exactly zero. Results do not depend on the thread count.

- Sparse operator: the transform is part of the decode pass. A block runs on
  the calling thread below about 0.1 ms of work (262,144 nonzeros for index
  checks alone, 65,536 with a conversion or row scaling, 10,923 with `log1p`)
  and on the whole team above it.
- Dense operator: slabs of `2^20` values or more are transformed on the team.
  The threshold is high because the dense products run in BLAS, and a
  whole-team OpenMP region between BLAS calls competes with the BLAS threads.

## Threads and interrupts

With GNU OpenMP, every parallel region of the backed operators uses the
calling thread or the operator's whole team: the decode, the kernels, the
copies of `core/views_arma.hpp`, the index scan of CSR column takes and the
dense `log1p` pass. No region sizes its team by a block width or a column
count (libgomp ends and creates threads when the team size changes between
regions). LLVM and Intel OpenMP cap the team by the work.

Every pass calls `cancellation_point()` once per block (per slab for a dense
matrix), outside the HDF5 sections and the OpenMP regions, so a cancelled call
throws `Cancelled` within about one block.

## Lifetime and open errors

`close()` releases the HDF5 identifiers and, for the sparse operator, the
block buffers. A closed operator throws `std::invalid_argument` ("operator is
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
  because its block buffers (the slab, for a dense operator) are mutable.
- Internal OpenMP parallelism is applied only after a block or slab has been
  read; no HDF5 call is made from an OpenMP region.
- Callers must serialise access to a given operator instance across host
  threads.
