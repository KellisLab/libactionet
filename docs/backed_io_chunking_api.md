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
- `run_svd(...)`, `reduce_kernel(...)` and the corrections resolve
  `backed_resident` / `backed_resident_budget_mb` to a byte budget and pass it
  as `_core.create_backed_operator(..., resident_budget_bytes=...)`.
- In-memory dense/sparse paths are unchanged and continue to rely on
  BLAS/library threading behavior.

## Parameters

For sparse-backed operators, the new controls are:

- `io_target_chunk_bytes` (`size_t`, default `0`)
- `io_target_chunk_fraction_of_cap` (`double`, default `0.5`)
- `n_threads` (`int`, default `0`; `0` = auto, `1` = serial)
- `resident_budget_bytes` (`size_t`, default `0`): bytes of decoded blocks the
  operator may keep; see "Resident mode" below.
- `fuse_normal` (`bool`, default `true`); see "Fused normal product and side
  products" below.
- `prefetch` (`bool`, default `true`); see "Prefetch" below.

They are the last six parameters of the constructor and of
`createBackedOperator`, in this order, so `prefetch` is the last one.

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

Without a resident store, the buffers hold one decoded block. A request for
that block reads nothing, so a matrix that fits one block is read once for any
number of products.

`for_each_block(visitor, content)` hands every decoded block to a visitor, in
file order, as a `backed::DecodedBlock` (a `SparseView` of the block, its
outer range and its entry range in the file).

## Resident mode

A sparse operator can keep every block it decodes, so that only the first
pass over the matrix reads the file.

- `resident_budget_bytes` (`_core.create_backed_operator(...,
  resident_budget_bytes=0)` in Python) is the budget. The operator is *resident-capable* when the
  decoded size of all planned blocks is at most the budget:
  `residentDecodedBytes() <= resident_budget_bytes`. `0` keeps nothing.
- The library has no policy for the budget and does not look at the memory of
  the machine. The Python front end computes it
  (`actionet.io._resident`: a quarter of the memory limit of the process, at
  most half of the memory available now) and passes bytes.
- `residentDecodedBytes()`: per planned block, its slices plus one offsets,
  and its stored entries (at least one) indices and values, at the decoded
  widths. For float64 values and int32 indices that is 12 bytes per stored
  entry plus 4 bytes per slice and per block. It is known at construction,
  from `indptr` and the stored types.
- `residentCapable()`, `residentBytes()` (bytes of the blocks kept now) and
  `residentDecodedBytes()` are the `resident_capable`, `resident_bytes` and
  `resident_decoded_bytes` properties in Python; `blockProfile()` and
  `_core._debug.backed_block_profile` report them with the number of kept blocks and
  of blocks that came from the store.

What is kept, and when:

- Each planned block is kept in a `backed::DecodedBlock` of its own, whose
  buffers are allocated for exactly that block. An array that is decoded in
  place is read straight into the buffer that is kept. `residentBytes()`
  equals `residentDecodedBytes()` once every block is kept with its values.
  (Each kept block also costs about 0.3 kB outside this count, for its object
  and three allocations. That matters only for blocks of a few entries.)
- Values are kept with the lazy transform applied, and blocks that are not
  canonical in the file are kept canonical (in buffers of the stored size).
- Blocks are kept one by one. A pass that ends early, through an exception of
  a visitor, a cancellation or a block that fails its index checks, leaves the
  blocks it has read; the block that failed is not kept.
- A block that is first asked for without values (`BlockContent::Indices`) is
  kept as a pattern and serves later pattern requests. The first request for
  its values reads and decodes the block again, with values, and replaces the
  pattern. A kept block with values serves both.
- Passes over kept blocks run the same kernels on the same blocks in the same
  order as streamed passes, and call `cancellation_point()` once per block.
  Every result is bitwise the same with and without the store.
- If an allocation for the store fails (`std::bad_alloc`), the store is freed
  and the operator streams from then on. The block that was being loaded is
  read through the streaming buffers, so the running pass sees every block
  once.
- Column takes of a CSR file use the kept blocks. Where a block is not kept, the
  sparse take of all rows (or of more than 4,096) reads it whole and keeps it.
  The other takes read what they need from the file. They keep a block only if
  they had to decode it because a row is not canonical.
- Requests that are not planned blocks (every column of a CSC take) read the
  file as without a store.
- `close()` frees the store. A moved-from operator has none.
- Buffers of 4 MiB or more are marked for transparent huge pages on Linux
  (`madvise(MADV_HUGEPAGE)`): a store is all new memory, and reading into
  4 KiB pages costs a page fault per page.

The dense operator has no resident mode: `createBackedOperator` accepts the
budget for a dense matrix and ignores it, as it does `fuse_normal` and
`prefetch`. This is a known limitation, not work in progress.

## Column takes

`takeColumnsDense` and `takeColumnsSparse` go over a CSR file in the same three
steps per block, or per distinct row when at most 4,096 rows are selected:

1. **Scan.** Only `indices` are read, at the width of the file, and searched for
   the selected columns on the operator's team.
2. **Read.** The values of the entries found. By HDF5 point selection when they
   lie in few read units of `data`, else with one read of the block's values, at
   the width of the file. Nothing is read when no entry was found.
3. **Scatter.** The transformed values go to every output position that asked
   for them (repeated rows and columns included), dense or sparse.

A read unit is an HDF5 chunk, or 4 KiB of a contiguous dataset. Points are used

- for at most 5% of the read units, whatever the layout; and
- for at most 50% of the chunks when a chunk is not larger than 1 MiB (HDF5's
  default chunk cache) and there is at most one point per 256 values. HDF5 then
  reads whole chunks in either case, so points only leave chunks out.

A block that is already in memory (the block buffers, the resident store) is
scanned there. A block with a scanned row that is not canonical is decoded, and
the take is made from the decoded block. Rows that are not selected are not
checked: a take does not report an invalid index in them.

A CSC file is read column by column. A column that is requested more than once is
read once, for dense and for sparse output.

## Prefetch

`prefetch` (`_core.create_backed_operator(..., prefetch=...)` in Python) is on by default
(`backed::kPrefetchDefault`). A pass over all blocks then reads block `i+1` on
an I/O thread while the calling thread decodes and visits block `i`. Every
result is bitwise that of `prefetch = false`.

- **Where.** `for_each_block` and everything built on it (products, indicator
  products, `rowStats`, the backed specificity scans), streamed or filling a
  resident store, with and without values. Not column takes.
- **What the I/O thread does.** One `SparseChunkReader::read_block` per block,
  in one guarded HDF5 section. The calling thread allocates the buffers. No
  decode, OpenMP region or cancellation poll runs on the I/O thread.
- **Its life.** Created by the first read-ahead of a pass, joined before the
  pass returns or throws (`src/io/backed_h5ad/read_ahead.hpp`). A read in flight
  is waited for.
- **Errors** of a read are thrown when its block is due, after the blocks before
  it were visited. Without memory for the second buffer, or without a thread,
  the block is read when it is due.
- **Which blocks.** Those of at least `backed::kPrefetchMinBytes` (1 MiB) raw
  bytes that have to be read. A pass that reads nothing starts no thread.
- **The team.** If the operator's team would take every CPU of the process,
  `execution_policy()` is one thread smaller, for all regions of the operator
  and of a solve on it. Such a pass reads ahead only while its own work is at
  least `backed::kPrefetchMinWorkShare` (15%) of its read time. If the threads or
  the CPUs are fewer than `backed::kPrefetchMinFullTeam` (6), or with a resident
  store, a full team keeps its size and does not read ahead.
- **Memory.** One more raw block during a pass, kept with the other buffers
  until `close()`. The block plan does not count it, so the blocks are the same
  with and without `prefetch`.
- **Callers** must not hold an `H5Guard`, or a host lock that the guard's outer
  lock needs (the GIL), when they start a pass: they wait for the I/O thread.
- `blockProfile()` reports `blocks_prefetched`, `prefetch_read_seconds` (part of
  `read_seconds`) and `prefetch_wait_seconds`.

## Files that are not in the page cache

On Linux every block read first asks the system for all bytes of the block
(`src/io/backed_h5ad/read_hints.hpp`), so that the disk works on many requests at
once. HDF5 alone waits for each chunk. This is independent of `prefetch`, has no
option, and changes no result. It needs HDF5 1.10.10, 1.12.3, 1.14 or later for
chunked files. `actionet::h5ad::MatrixReadAhead` does the same for a matrix that
other code loads. Its `close()` ends its thread and closes the file; Python calls
it with the GIL released, so that the destructor finds nothing left to do.

## Fused normal product and side products

`MatrixOperator::normal_matmat(P, Y, Z)` computes `Y = S P` and `Z = S' Y`.
The default makes the two products, which are two passes over a backed file.

- **One pass for CSR files with rows >= columns.** `BackedSparseMatrixOperator`
  on a CSR file with at least as many rows as columns (cells >= genes)
  overrides `normal_matmat`: per block of rows it computes the block's rows of
  `Y` (the same-format kernel call of `matmat`, written by row) and at once
  adds `S_blk' Y_blk` to `Z` (the cross-format call of `rmatmat`). These are
  the kernel calls of the two products on the same blocks in the same order,
  so `Y` and `Z` have the bits of `matmat(P, Y)` followed by `rmatmat(Y, Z)`,
  for every block size and thread count and with or without a resident store.
  `Y` and `Z` may be `P`.
- **`fuse_normal`** (`_core.create_backed_operator(..., fuse_normal=...)` in
  Python) is on by default (`backed::kFuseNormalDefault`). `false` turns the fused
  pass off for every file. `true` cannot turn it on where the rule below says
  no.
- **`normal_matmat_is_fused()`** (virtual of `MatrixOperator`, `false` by
  default; the `normal_matmat_is_fused` property in Python) says whether the
  product is one pass. For the sparse operator it is
  `fuse_normal && isCSR() && rows() >= cols()`: the option, the storage format
  and the shape, never the resident store or its budget, the block size or
  the thread count. `RightFilteredOperator` and `SideProductOperator` forward
  it. Where it is `false`, `normal_matmat` is the default of the base class.
- **Halko follows it.** `svdHalko(const MatrixOperator&, ...)` sets
  `HalkoOptions::fused_power` from it: `iters + 1` passes instead of
  `2 * (iters + 1)`. Lanczos orthonormalizes between the two products and
  cannot fuse.
- **Why rows >= columns.** The fused variant of Halko always sketches the
  columns (`A * Omega`); the unfused one sketches the smaller side. For
  rows >= columns both apply the same polynomial of the matrix to the same
  sketch, and the results agree up to rounding (1.6e-14 in the singular values
  and 1.7e-12 in the sines of the singular subspaces on 200,000 x 31,728). For
  fewer rows than columns the fused solve is another approximation: as
  accurate in the singular values, about 1.6 times less accurate on the row
  (cell) side of the leading vectors and as much more accurate on the column
  side (25,000 x 31,728; `decomposition/svd_halko.hpp`). A wide CSR file
  therefore keeps the two passes, and its results are bitwise those of
  `fuse_normal = false`.
- **Not for CSC files.** Their blocks are columns, and a row of `Y` is
  complete only after the last block. Nor for the dense operator.
  Consequence: a CSR and a CSC file of one matrix with rows >= columns give
  Halko results that differ in their last digits; for fewer rows than columns
  they give the same bits.
- **Side products.** `reads_storage_per_pass()` (virtual, `false` by default,
  `true` for the sparse operator) tells `reduceKernel_Operator` and
  `orthogonalize` that a product is a pass over a file. They then wrap the
  operator in a `SideProductOperator`
  (`decomposition/side_product_operator.hpp`), which appends their setup
  columns to the first forward product of the solve: `[a1, 1]` for the kernel,
  `[Z, C w]` for a correction. The sparse kernels compute every column of a
  block on its own, so the results are bitwise those of a separate product,
  with one pass fewer, for both solvers and independently of `fuse_normal`.
  The history check of a correction runs when that first product returns.
  Operators that multiply in BLAS (`products_use_blas()`) keep the separate
  product. `SideProductOperator::applies_to(S)` holds this rule.

## Why default fraction is 0.5

A coarse sweep on
`data/adata_agg_Hm_STR_MSN_1000plus_only_processed.h5ad` showed:

- `0.75 * cap` reduced memory, but left substantial avoidable RSS.
- `0.5 * cap` preserved practical backed SVD throughput while reducing peak RSS
  much more aggressively.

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
- The operator keeps no slab between calls. Every pass, and every column take,
  reads its slabs from the file, converted to double by HDF5, and transposes
  them.
- `slab_byte_budget` protects wide (n_var-heavy) datasets from unbounded RSS
  when the caller asks for a large `chunk_size`.

`n_threads` (`0` = auto, `1` = serial) applies to the only OpenMP region of the
operator, the `log1p` pass over a slab. Row scaling and column takes run on the
calling thread, and the products run in BLAS, which has its own threads.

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
throws `Cancelled` within about one block. The transfers of `h5ad_matrix_io.hpp`
(subset, copy, transform) have one before every read.

## Lifetime and open errors

`close()` releases the HDF5 identifiers and, for the sparse operator, the
block buffers and the resident store. A closed operator throws `std::invalid_argument` ("operator is
closed") from every method that reads the matrix; `rows()`, `cols()`,
`filePath()` and `groupPath()` keep working.

A read-only open that fails because another handle holds the file throws
`actionet::h5::FileLockError` (`include/io/backed_h5ad/file_lock_error.hpp`,
`_core.BackedFileLockError` in Python); callers may retry it. Every other
open failure throws `std::runtime_error`, a lock that failed because the file
system has no locks included. Both messages end with HDF5's reason, and HDF5
prints no error stack.

## Thread-safety contract

Both backed operators (sparse and dense) follow the same rule:

- All `const` methods are safe to call on **different** operator instances
  concurrently.
- A **single** operator instance is not re-entrant across host threads
  because its block buffers and its resident store are mutable. The dense
  operator keeps no state between calls, but has the same contract.
- Internal OpenMP parallelism is applied only after a block or slab has been
  read; no HDF5 call is made from an OpenMP region.
- Callers must serialise access to a given operator instance across host
  threads.
