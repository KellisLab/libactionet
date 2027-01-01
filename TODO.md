## Primary
* Replace the remaining GPL-3 layout code (`include/extern/uwot/`, and the files in `src/visualization/` and `include/visualization/` derived from uwot and umappp) before public MIT release (tracked in `plans/core_cleanup/PL_umap_layout.md`; dead unused GPL/LGPL headers `uwot/rng.h`, `uwot/rparallel.h`, `uwot/smooth_knn.h`, `RcppPerpendicular.h`, and `_EXCLUDE/extern/asa241.cc` were removed in `880be74`).
* hnswlib race fixes: submitted upstream as nmslib/hnswlib#724 (2026-12-31; see actionet-python `plans/core_cleanup/HNSWLIB_UPSTREAM_PR.md`). When a release contains them, drop patches 1 and 2 of `vendor/patches/hnswlib/`.
* Legacy arma::field vs typed structs
  * dual return system across frontends
  * inconsistent return types
* Document C++ interface
* GPU backend (see plans/GPU_BACKEND_PLAN.md)
* Patch `actionet-r` package: remove `algorithm=2` (Feng) and `algorithm=3` (PRIMME) bindings from `wr_decomposition.cpp` (Roxygen entries, `C_runSVDSparse`/`C_runSVDDense` guards). `libactionet` no longer provides those SVD algorithms.
* `actionet-r` after bumping this submodule: `orthogonalizeBatchEffect()` / `orthogonalizeBasal()` outputs change (correction basis projected off `span([A_prior, 1])`, intercept augmentation removed, full Brand update for every column count; see `include/decomposition/orthogonalization.hpp`). Regenerate any R golden outputs, note the change in NEWS, and consider porting the within-group design (`build_batch_design` in actionet-python `tools/batch_correction.py`) to R.
* `actionet-r`: `ResACTION` now carries the clamped `k_min` / `k_max` and `col_offset` (first column of each k's block in `C_stacked`, first row in `H_stacked`; see `include/action/action_decomp.hpp`). R binds only `runACTION` today; a `decompACTION` wrapper should slice per-k matrices with these fields rather than recompute offsets from the requested range.
* Patch `actionet-r` package: adopt auto-resolved HNSW parameters for `buildNetwork`. `BuildNetworkParams` / `buildNetwork()` now treat `M`, `ef_construction`, and `ef` = `0` as "auto" (see `include/network/build_network_core.hpp`). Change the defaults in `R/network_tools.R::buildNetwork` and `R/main.R::runACTIONet` (`network_M`, `network_ef_construction`, `network_ef`) from `16/200/200` to `NULL`, map `NULL` to `0` before calling `C_buildNetwork`, update the `C_buildNetwork` Rcpp defaults to `0`, and update the Roxygen docs. Until patched, R passes `16/200/200` explicitly: unchanged for `k*nn` and `knn` with `k <= 40`, but without the `max(200, 4k)` / `max(200, 5k)` scaling for larger `knn` `k`.
* Deprecated global-namespace `get_max_threads()` alias (`include/utils_internal/utils_parallel.hpp`, kept for one release; it forwards to `actionet::get_max_threads()` in `include/core/threads.hpp`). It was kept for a vendored `uwot_actionet.cpp` in `actionet-r`, but `actionet-r` has no such file and no call to it outside this submodule (checked 2026-12-08 at `actionet-r` `bfaf1e8`), and this library's own `src/visualization/uwot_actionet.cpp` calls `actionet::get_max_threads()`. Removing the alias therefore doesn't affect R; the removal itself is left for a later phase. The function returns `omp_get_max_threads()` on every call (no cache, and `OMP_NUM_THREADS` is no longer capped at the hardware count).
* `actionet-r`: confirm R CI after the OpenMP and visibility changes (2026-12-07). The R SHLIB branch of `cmake/ConfigureOpenMP.cmake` is unchanged, but an R build with empty SHLIB OpenMP flags falls through to the default detection, whose settings are now `PUBLIC` and which includes the fixed macOS `FindOpenMP` link. Hidden symbol visibility now also applies to the static archive R links. `stderr_printf` is unchanged for R (`REprintf`).
* `actionet-r` after bumping this submodule past P3 (shared C++ seams, 2026-12-07; see `context/DECISIONS.md` "Parallel execution and data views"):
  * Verified on Linux (2026-12-08; actionet-python `plans/core_cleanup/linux_mkl/P3_LINUX_RESULTS.md`, "R check"): `actionet-r` `bfaf1e8` with this submodule at P3 (`15c871d`) installs through its CMake build (R 4.6.1, GCC 13, MKL) with no compiler warnings, and testthat passes (24 tests, 94 expectations). Smoke outputs (orthogonalization, ACTION, network, layout, coreness, feature stats) are bitwise identical to the pre-P3 tip `e72616c`. Both libactionet and the wrappers compile against RcppArmadillo's Armadillo 15.6.2, not the bundled 15.2.3, so the P3 sparse kernels and views build and pass with 15.6.2 too.
  * Interrupts (opportunity): R can install a `CancellationScope` (`include/core/parallel.hpp`) around a call, with a token whose poll checks for R interrupts. `R_CheckUserInterrupt` longjmps, so the poll must wrap it (for example with `R_ToplevelExec`) and must only run on the R main thread; the token's owner is the thread that constructs it, so construct it there. Today the bridge reaches the `decompACTION` k-loop, the `buildNetwork` HNSW build and query loops, and `runAA`'s iteration loop. It is temporary: each module phase removes it for the entry points it gives `ExecutionPolicy` overloads, and R then passes the token through `ExecutionPolicy::cancel` instead.
  * `actionet::Cancelled` reaches R as a C++ exception (a `std::runtime_error`), which Rcpp turns into an R error. Without an installed token nothing raises it.
  * `decompACTION` with `k_max` above the reduction rank no longer aborts the R session. P3 made it an R error, and since P5 `k_max` is lowered to the rank instead (P5 item below). Verified in R on a constructed input whose SPA residual is exactly 0 (generic input does not stop SPA early): `runACTION` gives an R error and the session survives, where the pre-P3 builds abort R (exit 134).
  * `SparseMatrixOperator` is now multithreaded by default (all available threads, nested-safe). R's sparse `orthogonalizeBatchEffect()` / `orthogonalizeBasal()` therefore use `omp_get_max_threads()` threads; results are identical for every thread count and unchanged (the Python `batch_correction` goldens stayed T0). Set `OMP_NUM_THREADS` to limit it.
  * R's batch correction has no thread-count argument, so `OMP_NUM_THREADS` is its only limit (the Linux check confirmed that it is respected). With 40 batches on 60,000 x 4,000 cells and genes, P3 is 1.7-2.1x faster than `e72616c` at every thread count, but extra threads barely change the wall time: single-threaded copies and the dense update dominate (actionet-python P7). Consider adding a `thread_no` argument when R adopts `ExecutionPolicy`.
  * Signature changes are const-only: `layoutNetwork`, `optimize_layout_uwot`, `computeCoreness`, `computeArchetypeCentrality`, `computeFeatureStats`, `computeFeatureStatsVision`, `computeFeatureStatsVisionFromStats`, `orthogonalizeBatchEffect`, `orthogonalizeBasal`, `reduceKernel`, `MWM_hungarian`. Non-const R arguments still bind and no overload was removed; the six `wr_*.cpp` wrappers compile against the new headers, and the R CMake build passes (Linux check above). `normalizeGraph` still mutates its argument in place.
  * The deprecated global `get_max_threads()` alias is still kept (it now forwards from `utils_parallel.hpp` to `include/core/threads.hpp`); nothing in `actionet-r` calls it (see the alias item above).
  * `int thread_no` entry points stay as shims over `ExecutionPolicy` (`policy_from_thread_no`).
* `actionet-r` after bumping this submodule past P4 slice A (2026-12-15; see `context/DECISIONS.md` "Portable Halko sketch, block orthonormalization and oriented perturbed SVD"):
  * Halko results change (T3): `C_runSVDSparse` / `C_runSVDDense` with `algorithm = 1` and `C_reduceKernelSparse` / `C_reduceKernelDense` with `svd_alg = 1`. Regenerate R reference outputs that include Halko. Seeds 0 and 1 now give different results; before, both used the same sketch.
  * `C_perturbedSVD`, `C_reduceKernel*` and the orthogonalization wrappers can return columns with flipped signs (`U` and `V` negated together); values are otherwise unchanged. Update tests that compare signed columns.
  * Halko no longer loses rank on small-scale input (entries around 1e-3 and below).
  * The old single-pass `gram_schmidt` (with an absolute 1e-4 cutoff) was removed from `utils_internal/utils_decomp.hpp` (D22 later added a team-parallel reorthogonalized `gram_schmidt`), and `randNorm` now takes `(arma::uword, arma::uword, std::uint64_t)`. Nothing in `actionet-r` calls either (checked at `bfaf1e8`).
  * Verified in R (2026-12-26, Linux, R 4.6.1): the rebuild has no warnings and testthat passes (24 tests, 94 expectations).
* `actionet-r` after bumping this submodule past P4 slice B (2026-12-15; see `context/DECISIONS.md` "IRLB iteration limit, basis width and SVD diagnostics"):
  * Results change only where IRLB was invalid before (T3): when it stops at `max_it` without converging, and when `dim + 7 > min(nrow, ncol)`. Converged results are bitwise unchanged.
  * IRLB's non-convergence message now prints only when `verbose` is set; R could raise a warning instead. The field returns of `runSVD` / `reduceKernel` carry no diagnostics; to report convergence, call `runSVD_InMemory` / `reduceKernel_Operator` (over a `SparseMatrixOperator` or `DenseMatrixOperator`) and read `SVDResult::diagnostics` or `KernelReductionResult::svd_diagnostics`.
  * `svdIRLB` and `svdHalko` now return `SVDResult` instead of `arma::field<arma::mat>`. The R wrappers call only `runSVD` and `reduceKernel`, whose signatures are unchanged (checked at `bfaf1e8`).
  * IRLB now throws `std::runtime_error` (an R error) if the small SVD of the bidiagonal matrix fails, where it used to continue with its output undefined.
  * Verified in R (2026-12-26, Linux, R 4.6.1): the rebuild has no warnings and testthat passes (24 tests, 94 expectations).
* `actionet-r` after bumping this submodule past P4.9 (2026-12-24; see `context/DECISIONS.md` "One Halko driver and direct solves for reductions and corrections"):
  * No output change: `reduceKernel` and the `orthogonalize*` functions R calls keep the low-rank update, checked bitwise against `b47eda8`.
  * R results therefore keep the truncation error that Python no longer has: the last kernel component, and about one trailing component per removed direction, are unreliable. R and Python reductions of the same data now differ.
  * To opt in, call `reduceKernel_Operator` and `orthogonalize(S, reduction, Z_raw, ...)` over a `SparseMatrixOperator` or `DenseMatrixOperator`. `Z_raw` is `S' D` (`rmatmat`, or `rmatmat_indicator` for batch labels) or the basal profile. Corrections then cost a full SVD, need `(svd_alg, max_it, seed)` arguments in R, and raise an R error if the reduction came from another matrix. This changes R output, so note it in NEWS and regenerate references.
  * Halko now throws `std::invalid_argument` when a matrix dimension is below 2.
* `actionet-r` after bumping this submodule past the Halko oversampling change (2026-12-25; see `context/DECISIONS.md` "Halko oversampling is 10"):
  * Halko results change (T3): `C_runSVDSparse` / `C_runSVDDense` with `algorithm = 1` and `C_reduceKernelSparse` / `C_reduceKernelDense` with `svd_alg = 1`. They are more accurate and take about 22% longer. Regenerate R references that include Halko, together with the P4 slice A ones. IRLB results are unchanged.
* `actionet-r` after bumping this submodule past the P4 audit follow-ups (2026-12-25; see `context/DECISIONS.md` "SVD requests, breakdowns and cancellation"):
  * `runSVD` and `reduceKernel` raise an R error when `k < 1` or a matrix dimension is below 2. IRLB returned empty factors for these, and Halko raised `k` to 1.
  * `C_perturbedSVD` raises an R error if its inner SVD fails (NaN or Inf input) instead of an indexing error.
  * IRLB is now correct for input whose largest singular value is below about 1e-12. Other converged results are bitwise unchanged.
  * IRLB on in-memory matrices runs on `SparseMatrixOperator` / `DenseMatrixOperator`, so `C_runSVDSparse` and `C_reduceKernelSparse` are multithreaded with `algorithm = 0` too (all available threads; limit with `OMP_NUM_THREADS`). Results are bitwise unchanged (96 `runSVD`, `reduceKernel` and `orthogonalizeBatchEffect` results against `a8918f7`), and 2.9x faster on 30,000 x 5,000 with 7.5M nonzeros (macOS).
  * `svdResultFromField` and `orient_SVD` (the field version of `orient_svd`) are removed. No R wrapper calls them (checked in `actionet-r/src/wr_*.cpp`).
  * IRLB and Halko check for cancellation before every product, so a `CancellationScope` (P3 item above) also covers SVD and kernel reduction.
* `actionet-r` after bumping past P5 (ACTION, 2026-12-25):
  * **Breaking for files written by Python:** reduction parameters, `sigma` included, are now in `uns[["<slot>_reduction_params"]]`, and `uns[["action_params"]]` holds `run_action`'s parameters. R reads and writes `<slot>_params$sigma` (`r_reduction.R`, `batch_correct.R`, `utils_anndata_adapter.R`). Adopt the new name, and fall back to the old one only if that entry contains `sigma`. Python reads files written by R through the same fallback.
  * `runACTION` lowers `k_max` to `min(dim(S_r))`, and to the rank SPA finds. Results change only for `k_max > ncol(S_r)` (T3), where the extra levels started from rounding noise. `actionet::runACTION_internal` returns the range that was run, so R can warn as Python does. If the range is empty, R gets an error.
  * `runACTION` and `C_mergeArchetypes` honor `thread_no` in the merge regression; it used all threads. An all-pruned run is an R error instead of undefined behavior, and an archetype with a constant H row no longer switches specificity pruning off.
  * `runSimplexRegression` and `runACTION` raise an R error when the active-set solver runs out of space, which happens for entries of about 100 and above. They used to write past the buffers. R's `runACTION` normalizes by default, so only `prenormalize = FALSE` on unscaled data is affected.
  * Opportunity (T1 when adopted): the core can L1-normalize the input itself (`ACTIONOptions::prenormalize`, off in the `runACTION` shim), in one pass that is also the only copy of the input. R could pass it and drop its `normalize.matrix` call. Check first that both give the same norms up to rounding.
  * Verified in R (2026-12-26, Linux, R 4.6.1): `actionet-r` `bfaf1e8` builds against P5 with no warnings, testthat passes (94 expectations), and reductions, corrections, `runACTION`, networks, layouts and feature stats are identical to the pre-P5 core.
  * After P5.B (2026-12-26): `runACTION`, `runAA`, `mergeArchetypes` and `runSimplexRegression(computeXtX = false)` change in the last digits (T1: same assignments), and `runACTION` is 3-5x faster with less than half the peak memory. A `tol` below 2.2e-16, such as R's default 1e-100, now always runs `max_it` iterations. Verified in R (Linux, R 4.6.1): no warnings, testthat 94/94; networks keep their edges, a few weights differ in the last float32 digit, and layouts amplify that.
  * After the P5 audit (2026-12-26): `runACTION`, `runAA` and `decompACTION` raise an R error for `max_it < 1` and a NaN `tol`. Before, `max_it = 0` gave all-zero matrices, or an error about pruning. Results on valid input are bitwise unchanged. Rebuilt in R on macOS (2026-12-26) and Linux (2026-12-27): no warnings, testthat 94/94.
  * After the rank tolerance (2026-12-28): `runACTION` lowers `k_max` to the numerical rank of `S_r`, and raises an R error if `k_min` is above it. Low-rank input used to run extra levels that started from rounding noise (T3 for such input only; full-rank input is bitwise unchanged). `runSPA` called directly is unchanged. Not built in R yet.
  * Opportunity: `runACTION_internal` returns a dense C; `decomposeLevels` and the sparse overloads would give R, which stores C sparse anyway, the sparse matrix directly.
  * Shims kept for R: `runACTION(cells x d, ...)` with field output over `runACTION_internal(DenseView of cells x d, ACTIONOptions, ExecutionPolicy)`, and `mergeArchetypes(..., int thread_no)` over the `ExecutionPolicy` overload.
* `actionet-r` after bumping past P6 (network, 2026-12-26):
  * Graphs built with `jsd`, the default, change slightly (T2: edge Jaccard 0.99998 on 25k cells at one thread), and layouts amplify that. They also depend on the SIMD level of the CPU. `buildNetwork` is about 2.5x faster (macOS) and uses less than half the memory. `actionet::jsdSimdLevel()` names the version in use.
  * `buildNetworkCore`, `computeNetworkDiffusion`, `computeCoreness` and `computeArchetypeCentrality` keep the signatures R calls. New overloads take views and an `ExecutionPolicy`.
  * `buildNetworkCore` throws `std::invalid_argument` (an R error) for NaN or infinite input. R had no check, and such rows gave meaningless neighbors.
  * Diffusion changes in the last digits (about 1e-15). Coreness and archetype centrality are bitwise unchanged, and now use all available threads (limit with `OMP_NUM_THREADS`).
  * `spmat_mat_product_parallel` and `utils_internal/utils_matrix.hpp` are removed; use `kernels/sparse_kernels.hpp`. No R wrapper calls them.
  * Verified in R (2026-12-26, macOS, R 4.6.1): `actionet-r` `bfaf1e8` builds without warnings and testthat passes (94 expectations). ACTION, centrality, coreness, label propagation and the l2 and ip networks are identical to the pre-P6 core. Same result on Linux (2026-12-27, R 4.6.1, GCC 13), where `buildNetwork`'s core is 2.6x faster on 200k cells.
  * Opportunities: `ExecutionPolicy::deterministic` for a reproducible graph on several threads; `ExecutionPolicy::verbose = false` to silence ACTION, `buildNetwork` and `runLPA`; `prepareGraph` and `diffuse` to run several diffusions on one graph.
* `actionet-r` after bumping past P7 (batch correction, 2026-12-27; see `context/DECISIONS.md` "One `orthogonalize` function, designs as labels, reproducible history columns"):
  * The columns that `orthogonalizeBatchEffect()` appends to `A` and `B` change once (T3): they are now the same for every platform and storage. `B %*% t(A)`, `sigma`, `S_r` and `U` agree with the previous core within 5e-13. Regenerate references that compare `A` or `B`.
  * The sparse design product runs on the parallel kernels.
  * **Smoothing (T3 when adopted):** `smoothKernel` (`r_reduction.R`) reverses all of `A` and `B`, so smoothing a corrected reduction undoes the correction. Python now reverses only the first two columns, the centering of `reduceKernel`. Port this.
  * The typed `orthogonalize*_Operator` and `orthogonalizeBatchEffect_Labels` are replaced by `orthogonalize`. No R wrapper calls them.
  * Verified in R (2026-12-27, macOS): `bfaf1e8` builds without warnings, testthat passes (94 expectations), kernel reductions and diffusion are identical.

* `actionet-r` after bumping past D22 (IRLB threads, 2026-12-28; see `context/DECISIONS.md` "Sparse SVD runs in one thread pool"):
  * No code change is needed. Built against this core, testthat passes (94 expectations).
  * Every sparse iterative SVD result changes in the last digits (about 1e-12 relative in `U`), so snapshots compared exactly need new values.
  * Small reductions and corrections no longer need `OPENBLAS_NUM_THREADS=1` on machines with many threads.
* `actionet-r` after bumping past PI (Clean-room Block Lanczos SVD & module consolidation, 2026-12-28; see `context/DECISIONS.md` "Clean-room Block Lanczos SVD, shared backend & module consolidation"):
  * **Rename in the R API:** the algorithm string `"irlb"` -> `"lanczos"` in `R/r_reduction.R` (`reduceKernel` and `runSVD`), and the Roxygen text of `wr_decomposition.cpp`, which still credits the IRLBA package, plus `NEWS`. The id stays `0`. The package does not use `ALG_IRLB` or `svdIRLB` (checked 2026-12-28), so it compiles without changes. Can be bundled with the Feng/PRIMME binding removal above. `runSVD` and `reduceKernel` shims keep their signatures and default to `ALG_LANCZOS = 0`.
  * **Output change (T3):** GPL-3 `svd_irbla.{hpp,cpp}` and `utils_decomp`'s `svd_lanczos` broken-arrow helper have been deleted and replaced by clean-room Thick-Restart Block Golub-Kahan-Lanczos (`block_size = 8`). Every `algorithm = 0` (`ALG_LANCZOS`) SVD, kernel reduction, and correction result changes (1.4-2.4x faster in memory, 4x on backed data, bitwise thread-count deterministic via `CpuOperatorBackend` / `Engine::Team`, and `+0.04-0.08x` RAM overhead instead of `+1.0x`). Regenerate R reference outputs.
  * **Operator API cleanup:** `SparseMatrixOperator::cache_transpose()` and `mirror_` have been deleted; `MatrixOperator::matvec` and `rmatvec` are now non-virtual 1-column convenience wrappers over `matmat` / `rmatmat` (no action needed unless custom `MatrixOperator` subclasses override `matvec`/`rmatvec`).
* `actionet-r` after bumping past P8 (backed operators, 2026-12-30; see `context/DECISIONS.md` "Backed H5AD operators"). The package at `bfaf1e8` builds against it without changes and passes its tests (94 of 94, Linux, 2026-12-31). It builds without HDF5, so most of these notes matter only once R uses the backed operators:
  * `include/extern/fastapprox/` is removed. Its BSD-3 notice is now `vendor/notices/fastapprox.txt` (the `jsd` distance still uses the `fasterlog2` formula); ship that file wherever the R package lists third-party notices.
  * Backed operators created with `apply_log1p = true` return the exact `log1p` (T3): values change by up to 0.3%. `h5ad::transform_matrix` at pseudocount 1 changes in the last digits.
  * A closed backed operator throws `std::invalid_argument` ("operator is closed") instead of failing inside HDF5, and `close()` frees the chunk cache.
  * Read-only opens throw `actionet::h5::FileLockError` (a `std::runtime_error`) when another handle holds the file; other open errors now end with HDF5's reason. A file system without locks gives the plain `std::runtime_error`. Code that matches the old message `"failed to open h5ad file: <path>"` exactly must allow the suffix.
  * `createBackedOperator` has three new last parameters with defaults: `resident_budget_bytes` (0: stream every pass), `fuse_normal` and `prefetch` (both on). Existing calls compile. To keep a matrix in memory during a solve, pass a budget; Python computes one from the free memory.
  * **Output change (T3, rounding level):** Halko on a backed CSR file with rows >= columns fuses the two products of an iteration. Other backed products give the bits of the in-memory kernels.
  * **Non-canonical files (T2):** rows with unsorted or duplicate indices are sorted and summed when they are read.
  * Native transfers throw when a write fails, also when the destination file is closed. The backed specificity throws `std::invalid_argument` when `H` has the wrong number of rows.
  * **Output change (T3):** feature specificity of sparse input with negative values. `C_archetypeFeatureSpecificitySparse` and `C_computeFeatureSpecificitySparse` give the scores of the matrix with its stored values shifted by the minimum, as in the first version. Before, the counts ignored the shift and the scores were meaningless. Dense input with a nonzero minimum changes slightly.
  * `<hdf5.h>` is no longer included by the public backed headers. Code that relied on that must include it.
  * If the R package shares one libhdf5 with another package that calls it from other threads (`rhdf5`, `hdf5r`), install the outer lock of `io/h5_guard.hpp`. R itself is single-threaded, so nothing is needed by default.
* `actionet-r` after bumping past P9 (transfers of H5AD matrices, 2026-12-31; see `context/DECISIONS.md` "Transfers of H5AD matrices"). The package at `bfaf1e8` builds against it without changes and passes its tests (94 of 94, Linux, 2026-12-31). It builds without HDF5, so these notes matter only once R reads or writes `.h5ad` files natively:
  * `src/io/backed_h5ad/h5ad_matrix_io.cpp` is six files now, and `read_hints.cpp` is new. A build that lists sources by name must add them.
  * `h5ad::copy_matrix` has two new last parameters with defaults: a copy can share the `indices` of a matrix that is in the destination already (its `indptr` stays its own). It copies stored bytes without decompression where it can.
  * `h5ad::TransferStats` has two new fields, `bytes_copied_raw` and `bytes_decoded`. Transfers can be cancelled.
  * `BackedSparseMatrixOperator::filterStats` gives the sums and counts of a masked submatrix in one pass (for the cell and gene filter).
  * `h5ad::MatrixReadAhead` asks the disk for a whole matrix while other code loads it. The transfers and the operators do this for their own reads (Linux only, no option).
  * Each dataset of a native output has no limit on the axes on which its source has none, as AnnData writes sparse arrays, so it can be appended to. Unsigned indices that the output's type cannot hold are an error instead of being stored as its largest value.
* `actionet-r` after bumping past the docs-cleanup findings (2026-12-31; actionet-python `plans/DOCS_CLEANUP_FINDINGS.md`):
  * Bad input of `buildNetwork` and `reduceKernel` throws `std::invalid_argument` instead of `std::runtime_error`; both are R errors, and some messages changed.
  * `assess_enrichment` scores marker sets with one matching gene, which scored 0 (T3 for such sets).
  * `computeNetworkDiffusion` with `approx = FALSE` stops once a step changes the scores by less than `tol`; it always ran `max_it` steps. Differences are of the size of `tol` (1e-8).
  * `runLPA` raises an error if no cell has a label (all negative), and skips cells with a negative label as before. R could map `NA` to `-1`, as Python now does.
  * `computeFeatureStats` works on matrices with stored zeros.
  * `computeFeatureSpecificity` has overloads with an `ExecutionPolicy`, and `orthogonalize` a `verbose` argument, so R can silence them. The overloads R calls print as before.
  * `networkCentrality(algorithm = "local_pagerank")` takes the largest score over all groups; Python now takes that of the cell's own group. Consider the same in R.
* `actionet-r` after bumping past D17 (node colors, 2026-12-31; see `context/DECISIONS.md` "Node colors use an oriented SVD"):
  * **Output change (T3):** `C_computeNodeColors` (`computeNodeColors` in `R/r_visualization.R`, called by `runACTIONet`) orients the left singular vectors of the coordinates. Colors change wherever LAPACK returned a vector with the other sign, then agree between platforms and with Python for the same coordinates. Regenerate R references and snapshots that store node colors, and note it in NEWS. No signature changed.
* `actionet-r` and the new layout engine `layoutUmap` (D24, 2027-01-01; see `context/DECISIONS.md` "A second layout engine beside uwot"):
  * **Until uwot is removed, nothing changes for R.** `layoutNetwork` and its R glue are unchanged. Build libactionet with `LIBACTIONET_WITH_UWOT=ON` (the default): an `OFF` build has no `layoutNetwork`.
  * **At the removal (PL Stage 3):** `wr_visualization.cpp` and `r_visualization.R` call `layoutUmap`, through the `layoutNetwork(G, init, UmapLayoutParams, ExecutionPolicy)` overload that forwards to it, and `RcppExports` is regenerated. Layouts change (T3): regenerate R references and snapshots that store layouts or node colors, and note it in NEWS.
  * Arguments at the removal: `leopold`, `leopold2`, `ai` and `aj` go; `pcg_rand`, `rng_type`, `grain_size` and `approx_pow` become deprecated no-ops; `opt_method = "sgd"` with `batch = TRUE` is an error (batch SGD fails at the default step size in both engines). `batch = FALSE` stays SGD in place.
  * Consider R's default epochs: Python's `run_actionet` runs 200 epochs in 2D with the new engine, because 100 leave batch layouts of large datasets unconverged.

## Secondary
* Compile to Windows x86
* Add formal test infrastructure (test/ directory)
  * `tests/` scaffold added (2026-07-21) with golden regression tests for `xicor`, `XICOR`, and `assess_enrichment`; opt-in via `-DLIBACTIONET_BUILD_TESTS=ON`. Extend as needed.
  * Tests are registered with CTest (2026-11-30): `ctest --test-dir <build-dir>`.

## Done
* PI — Clean-room Thick-Restart Block Golub-Kahan-Lanczos SVD & module consolidation (2026-12-28):
  * Deleted GPL-3 `irlba`-derived `include/decomposition/svd_irbla.hpp` and `src/decomposition/svd_irbla.cpp`, plus the single-vector broken-arrow helper `svd_lanczos` in `utils_decomp.{hpp,cpp}`.
  * Implemented clean-room `lanczos_driver.hpp` and `svd_lanczos.{hpp,cpp}` (`ALG_LANCZOS = 0`, `svdLanczos`, `tests/test_svd_lanczos.cpp`) under the PL clean-room firewall; independence audit passed (`plans/core_cleanup/PI_lanczos_spec.md` §10.2).
  * Introduced shared `CpuOperatorBackend` (`include/decomposition/svd_backend.hpp`) serving both `lanczos_driver.hpp` and `halko_driver.hpp`, isolating `Engine::Team` on sparse/backed-sparse operators and `Engine::Blas` on dense operators.
  * Made `MatrixOperator` block-only (`matvec`/`rmatvec` non-virtual 1-column wrappers over `matmat`/`rmatmat`, deleting 10 single-vector overrides), made `RightFilteredOperator` block filters honor `Engine::Team`, deleted `SparseMatrixOperator::cache_transpose()` / `mirror_`, and removed `orthogonalization.cpp`'s `k_solve = k + 2` special case.
* Fix 32-bit overflows and sparse-cache slow paths (2026-11-30); C++ and R outputs unchanged:
  * Active-set simplex solvers: the `100 * p` iteration cap is computed in 64-bit (`numeric_policy::active_set_max_iterations`; the `int` product overflowed above ~21.5M design columns), and column offsets into the design, Gram, and inverse buffers are `ptrdiff_t` (`small_dense::offset`).
  * Inline small-dense kernels (`gemv`, `symv_upper`, `rank_one_update`): column offsets are `ptrdiff_t`.
  * `svdIRLB`: Lanczos buffer sizes, offsets, and `memset` / `memmove` byte counts are 64-bit; throws `std::length_error` when `dim + 7` exceeds `int` or the workspace is not addressable. BLAS arguments are unchanged.
  * `normalizeGraph`: the unit diagonal for empty columns/rows is added with one sparse add instead of per-element inserts. The inserts went through Armadillo's `std::map` cache and left the CSC arrays stale until `sync()`; the Python bindings copy those arrays directly, so Python callers previously got the graph without the fill (R's converter syncs and was unaffected).
  * `runLPA`: the inertia diagonal is set with `diag().fill(lambda)`; `lambda == 0` previously copied the graph into the `std::map` cache.
  * `decompACTION`: k levels are scheduled largest first; `ResACTION` carries the clamped `k_min` / `k_max` and per-k `col_offset`; an empty range after clamping throws `std::invalid_argument` instead of sizing buffers from a negative count.
  * Tests: `test_index_overflow`, `test_action_decomp`, `test_graph_diagonal_fill`.
* Fix long-standing correctness bugs in `tools/xicor` and `tools/enrichment` (2026-07-21):
  * `rank_vec(method=1)` tie handling — now returns 1-based max-tie rank matching `R::rank(., ties.method="max")`.
  * `xicor` Z-score `ind` — switched to 1-based (`regspace(1, n)`) to match `XICOR::xicor` asymptotic. Prior 0-based version returned a systematically wrong Z on every input.
  * `xicor` seed — now controls random tie-breaking on X via joint permutation + `stable_sort_index`. Prior joint shuffle before non-stable sort was effectively non-deterministic; documented in header.
  * `XICOR` matrix path — removed the `swap(X, Y)` + transpose optimization, which was silently wrong for the asymmetric xi. Added per-column rank precomputation, yielding an O(min(nX, nY))× speedup.
  * `assess_enrichment` — no longer mutates its `associations` argument (was silently binarized in-place); signature now `const arma::sp_mat&`.
  * `assess_enrichment` output — renamed `thresholds` to `peak_rank_idx` (the return value is a rank position, not a score threshold); comment updated in header and R/Python bindings.
  * `assess_enrichment` — hoisted inner-loop scratch matrices, dropping the 4× per-iteration allocations.
  * Golden tests added under `tests/test_xicor_enrichment.cpp`.
* Automate link SuiteSparse on unix/macos
* Upgrade Armadillo
* Remove obsolete and broken igraph.
  * Fails to compile on ARM and newer x86.
* Remove obsolete libleidenalg
  * Fails to compile because of above. Unnecessarily complicated dependency.
* Compile to Unix x86
* Compile to Apple arm64 native
* Compile to Apple x86 via Rosetta2
* Remove Harmony
* Create "utils" module
* Duplicate JSD functions (wtf?) in "network_construction" and hnsw (space_js.h)
    * Moved to "network_construction_ext"
* Replace and remove inlined "ParallelFor" in build_network.
* Fix duplicate PCG headers
* Fix threading (RcppThread, mini_thread, inline, OpenMP)
  * OpenMP is now the threading model.
* Rename .cc/.cpp and .h/.hpp
* Fix defaults (Source -> header)
* Fix namespace usage in headers
* Consistent header guards
* Rcpp wrappers
  * Condensed and modularized.
* Update hnswlib
  * Fixed redefinition bug
* Condense redundant SVD functions
  * New interface for SVD
* Automatically link R BLAS/LAPACK
* Removed packaged cblas.h
  * Automatically finds headers used by installed BLAS/LAPACK
* Completely automate build system.
  * Fully portable and cross-platform
  * Automatically detects if built by R or stand-alone
  * Uses R build system in R package mode (99% CRAN compliant)
* Select armadillo based on build mode
  * Compiles with RcppArmadillo in R build mode and packaged arma in stand-alone.
* Automatically find BLAS/LAPACK
  * System BLAS (Linux), OpenBLAS, Accelerate, MKL supported.
  * Prefers BLAS used by R if in R build mode.
* Restructured R wrappers 
  * Added config for wrappers in R build mode
  * Conversion from arma::vec to Rcpp::NumricVector now automatic
* Template abstraction of functions accepting both dense and sparse matrix input.
* Add hnsw parameters to interfaces
* Completely remade UMAP/uwot integration.
  * Updated uwot to 0.2.4
  * Modular graph optimization
* Stand-alone color mapping i.e. de novo colors.
* Consolidate and abstract network_diffusion
* Fix various normalizations 
  * Fast matrix normalization/manipulation interface for R/Python preprocessing
* Detect Rosetta build (x86) outside R "CMAKE_OSX_ARCHITECTURES
* Modular cmake
* Standardize 'norm_type' vs. 'norm_method'
* pybind 11 wrappers
* Consolidate svdIRLB()
* Backed SVD
  * Operator-based Halko and IRLB paths
  * HDF5-backed sparse and dense matrix operators
  * Chunked I/O with configurable byte budget
* Backed network construction
* Backed specificity and annotation
  * Parallel backed specificity with thread hint
  * Overloads for BackedSparseMatrixOperator and BackedDenseMatrixOperator
  * Precomputed marker stats path for faster Python workflows
* Speed up AA and SPA
  * Stacked C/H matrices during ACTION decomposition to reduce memory footprint
  * Release memory and move archetype matrices in runACTION
  * Conditionally parallel simplex regression
  * Optimized archetype merging
* Reduce memory footprint
  * Eliminated unnecessary matrix copies across decomposition and annotation
  * Chebyshev diffusion with pointer rotation to avoid matrix moves
  * Memory corruption fixes
* Optimized kNN implementation
  * New graph builder with improved k*nn
* Batch orthogonalization (operator-backed variant)
* C++ified IRLB to fix memory leaks
* Optimized pseudobulk/aggregation functions
* Optimized specificity (analytical min-shift and single-pass label scatter)
* Exact `log1p` lazy transform for backed operators (replaced the approximate `fastlog` in P8)
