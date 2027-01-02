# Decisions (ADR-lite)

This document records **deliberate architectural and operational decisions** for the ACTIONet ecosystem. These decisions are considered settled unless explicitly revised.

---

## Software architecture

### Multi-repo structure

**Decision:** Maintain separate repositories for:

- `libactionet` (C++ core)
- `actionet-r` (R front-end)
- `actionet-python` (Python front-end)
- `ACTIONetExperiment` (Deprecated: Backwards-compatibility, AnnData symmetric data container for `actionet-r`)

**Rationale:**

- Clear separation of concerns
- Independent packaging and release cycles (C++ / CRAN-style / PyPI-style)
- Avoids monorepo friction while preserving coordination via shared specs

---

## Language bindings

### C++ core + wrappers

**Decision:**

- C++ core built with **CMake**
- R bindings via **Rcpp**
- Python bindings via **pybind11**

**Rationale:**

- Mature, stable tooling
- Explicit control over ABI and performance
- Good compatibility with HPC environments

---

## Front-end prioritization

### Python vs R

**Decision:**

- Python front-end is the **performance-first and pipeline-critical interface**
- R front-end remains supported and is more feature-complete.

**Rationale:**

- R performance and ecosystem limitations at scale
- Python integration with pipeline and HPC workflows
- Preserve backward compatibility for existing R users

---

<!-- ## Reproducibility and stability

### Output contracts
**Decision:**
- Output formats, directory structures, and file naming are treated as **contracts**
- Changes require explicit documentation and migration plans

### Versioning
**Decision:**
- Critical dependencies (especially `actionet-python`) must be version-pinned and logged in pipeline runs

--- -->

## SVD algorithm strategy

### Public Python SVD surface: Lanczos, Halko (IRLB replaced; Feng and PRIMME removed)

**Decision:**

- The public Python SVD API exposes only `"lanczos"` and `"halko"` plus `"auto"`.
- `"auto"` selects Lanczos for sparse in-memory inputs, Halko for dense in-memory inputs, and Halko for backed operator inputs.
- The core SVD entry points expose two algorithm codes at the C++ level (`ALG_LANCZOS` = 0, `ALG_HALKO` = 1; `ALG_IRLB` and `svdIRLB` were replaced by `ALG_LANCZOS` and `svdLanczos` in PI). The Python pybind layer (`_core.run_svd`, `_core.reduce_kernel`, `_core.reduce_kernel_from_svd`) rejects any other raw algorithm ID.
- The backed `IRLB -> PRIMME` fast path in `runSVD_Operator` has been removed. Backed operators requesting `ALG_LANCZOS` now use the honest `svdLanczos(const MatrixOperator&, ...)` overload unconditionally.
- The `MatrixOperator::prefer_block_solver_for_irlb()` virtual hint and its overrides in `BackedSparseMatrixOperator` / `BackedDenseMatrixOperator` have been deleted.
- `svd_irbla.{cpp,hpp}` (GPL-3 `irlba`-derived), the single-vector broken-arrow helper `svd_lanczos` in `utils_decomp.{hpp,cpp}`, `svd_primme.{cpp,hpp}`, `runSVD_PRIMME_Operator`, the vendored `src/extern/primme/` tree, `cmake/ConfigurePRIMME.cmake`, `svd_feng.{cpp,hpp}`, `ALG_FENG`/`ALG_PRIMME`, and the corresponding C++ dispatch cases have all been deleted.
- The standalone `actionet-r` package still exposes `algorithm=2` (Feng) and `algorithm=3` (PRIMME) bindings and needs a matching cleanup patch for Feng/PRIMME removal and the PI rename (`"irlb" -> "lanczos"`); see `TODO.md`.

**Rationale:**

- Sparse `nnz > 2^31 - 1` is 64-bit clean under the force-defined `ARMA_64BIT_WORD` in `libactionet_config.hpp`; PRIMME is no longer needed for realistic omics matrices.
- The hidden backed dispatch violated the algorithm contract callers had a right to expect.
- Feng did not win any auto-selection tier on the benchmark set and duplicated Halko's randomized category; retaining it added no distinct capability.
- PRIMME also caused persistent ODR/LTO warnings against Armadillo's BLAS/LAPACK symbols; the deletion obsoletes that defect class.

**Related:**

- Python-front-end decision record: `../../../context/DECISIONS.md`.
- Clean-room Block Lanczos spec and provenance audit: `../../../plans/core_cleanup/PI_lanczos_spec.md`.
- GPU-backed SVD launchpad: `../../../plans/GPU_BACKED_SVD_AGENT_LAUNCHPAD.md`.
- C++/build GPU roadmap: `../plans/GPU_BACKEND_PLAN.md`.

### Clean-room Block Lanczos SVD, shared backend & module consolidation (PI, 2026-12-28)

**Decision:**

- **Clean-room replacement:** Deleted GPL-3 `irlba`-derived `include/decomposition/svd_irbla.hpp` and `src/decomposition/svd_irbla.cpp`, plus the single-vector broken-arrow helper `svd_lanczos` in `utils_decomp.{hpp,cpp}`. Implemented **Thick-Restart Block Golub-Kahan-Lanczos** (`include/decomposition/lanczos_driver.hpp`, `include/decomposition/svd_lanczos.hpp`, `src/decomposition/svd_lanczos.cpp`; default `block_size = 8`, `w = 64` at `k = 30`, full two-sided per-column DGKS reorthogonalization, scale-invariant breakdown recovery, non-locked cluster-guarded thick restarts) under the PL clean-room firewall (spec derived from `[GK65]`, `[GLO81]`, `[DGKS76]`, `[WS00]`, `[BR05]` published equations, `[HRT08]`; independently audited before implementation; implemented by a fresh agent from the spec alone after deletion).
- **Canonical C++ API:** `ALG_IRLB = 0` -> `ALG_LANCZOS = 0`, `svdIRLB` -> `svdLanczos` (`MatrixOperator`, `arma::mat`, `arma::sp_mat`, and `LanczosOptions` overloads).
- **Shared `CpuOperatorBackend` (`include/decomposition/svd_backend.hpp`):** Serves both `lanczos_driver.hpp` (`ALG_LANCZOS`) and `halko_driver.hpp` (`ALG_HALKO`). Sparse and backed-sparse operators (`products_use_blas() == false`) run all between-product block work on `kernels::Engine::Team` (zero BLAS/LAPACK calls, bitwise thread-count determinism); dense operators (`products_use_blas() == true`) stay on `kernels::Engine::Blas` (preserving `T0` bitwise parity for dense Halko).
- **Block-only `MatrixOperator`:** `matvec` and `rmatvec` are now non-virtual 1-column convenience wrappers over `matmat` and `rmatmat`, removing 10 single-vector overrides across `DenseMatrixOperator`, `SparseMatrixOperator`, `RightFilteredOperator`, `BackedSparseMatrixOperator`, and `BackedDenseMatrixOperator`. `RightFilteredOperator` block filters honor `Engine::Team`.
- **Deleted `SparseMatrixOperator::cache_transpose()` and `mirror_`:** Block Lanczos (`block_size = 8`) amortizes cross-format `spmm_t` in L2 tiles and same-format `spmm` in `outer_block<8>` registers across 32-34 products of 8 columns (at `k = 30`) instead of about 144 of one column, running faster without a transpose copy at `200k` (`3.92-4.10 s` vs `5.14 s`) while cutting peak RAM overhead from `+1.03-1.10x` to `+0.04-0.08x`.
- **Removed `k_solve = k + 2` in `orthogonalization.cpp`:** Guarded thick restarts (`r >= k + max(8, b)`) natively retain guard Ritz vectors across restarts.
- **Tolerance (PI audit, 2026-12-28):** `svdLanczos`, `runSVD_InMemory`, `runSVD_Operator`, `reduceKernel_Operator` and `orthogonalize` take a trailing `tol` (default `kLanczosTol = 1e-5`). Halko ignores it. It is a C++ option only, decided by the user: the field shims for R, the Python bindings and the Python API keep the default. The bound is relative to `sigma_1`, so the trailing singular vectors are less accurate when `sigma_1` dominates: on 25k real cells their worst error is 5e-4 at `k = 30` and 4e-3 at `k = 50`, while singular values stay within 1e-6. With `sigma_1 / sigma_k` near 1000 the subspace error is 0.18 at the default and 1e-4 at `tol = 1e-8`, for twice the products.

**Rationale:**

- Removes GPL-3 `irlba`-derived code from `libactionet`. Independence audit (`../../../plans/core_cleanup/PI_lanczos_spec.md` §10.2) confirmed zero algorithmic overlap: against original GPL-3 import `5785927:svd_irbla.cpp`, `lanczos_driver.hpp` shares only 27 5-grams (Jaccard `0.0048`) and 2 8-grams (`i = 0 ; i < n ;`, `std :: min ( m , n )`); against pre-deletion `HEAD`, pooled 5-gram Jaccard `0.0343` / 8-gram `0.0107`, all public API signatures, Armadillo/C++ boilerplate, or in-house MIT helpers from `5b8d87c`/`2080449`; zero matches for `irlba`, `irbla`, `bwlewis`, `irlb_`, `ALG_IRLB`, `svdIRLB`, `Len_res`, `svratio` in active source.
- Faster and lower-memory than retired IRLB across every benchmarked regime (measured side by side on 2026-12-28: 2.0-2.2x faster on `scale_200k` sparse, with 5.9 GB less RAM on `reduce_kernel`; 1.6-2.4x on `scale_25k` sparse; 1.4-1.5x on a synthetic flat spectrum; 1.6x on dense `25k`; 4.1-4.4x on backed HDF5 sparse). The first version of this entry claimed 10.2x and 18-19x, against IRLB timings from before the sparse products were multithreaded.

**Effect:** T3 for every `ALG_LANCZOS` (formerly `ALG_IRLB`) solve, including the field-returning R shims; dense Halko is T0. R follow-ups are in `TODO.md`.

**Related:** `../../../plans/core_cleanup/PI_lanczos_spec.md`, `../../../plans/core_cleanup/RESULTS.md` (PI), `../../../docs/svd_algorithm_benchmark.md`, `tests/test_svd_lanczos.cpp`.

### Portable Halko sketch, block orthonormalization and oriented perturbed SVD (2026-12-15)

**Decision:**

- `randNorm(l, m, seed)` (`utils_internal/utils_decomp.hpp`) draws from `std::mt19937_64(seed)` with aarand Box-Muller pairs (`fill_standard_normal`, shared with IRLB), filled in column-major order. The sketch is the same on every platform up to libm rounding, and seeds 0 and 1 now differ.
- The sketch is generated on the host. Accelerator backends upload it and never draw their own, so their sketches match the CPU's.
- Halko orthonormalizes with `orthonormalize` (CholeskyQR2, with a sign-fixed `qr_econ` fallback when `chol` fails or `rcond(R) < 1e-7`). It has no absolute threshold. The old single-pass `gram_schmidt` with an absolute 1e-4 cutoff was removed (a separate team-parallel reorthogonalized `gram_schmidt` was later added in D22 for `orthonormal_basis` and `correction_basis_`).
- `perturbedSVD` orients its output with `orient_svd` (the `orient_SVD` rule on `arma::mat` pairs), so `reduceKernel`, the orthogonalization entry points and R's `C_perturbedSVD` return sign-stable columns.

**Rationale:**

- `std::default_random_engine` and `std::normal_distribution` are implementation-defined, so Halko differed between libstdc++ and libc++.
- `gram_schmidt` zeroed the remaining columns once a residual fell below an absolute 1e-4, which silently collapsed the sketch for small-scale input.
- Perturbed-SVD signs depended on LAPACK, BLAS threading and the RNG.

**Effect:** IRLB output is unchanged. Halko output changes (T3, same accuracy), and perturbed-SVD outputs can flip column signs. R follow-ups are in `TODO.md`.

**Related:**

- Python-front-end decision record and evidence: `../../../context/DECISIONS.md`; `../../../plans/core_cleanup/P4_kernel_reduction_svd.md`.
- `tests/test_decomp_utils.cpp`.

### Lanczos (formerly IRLB) iteration limit, basis width and SVD diagnostics (2026-12-15; updated in PI, 2026-12-28)

**Decision:**

- `svdLanczos` (formerly `svdIRLB`) and `svdHalko` return `SVDResult` (`decomposition/svd_main.hpp`): `U`, `sigma`, `V` and `SVDDiagnostics` (`converged`, `n_restarts`, `n_matvec`, the last counted per vector). `runSVD_InMemory` and `reduceKernel_Operator` return the structs, and `KernelReductionResult` carries `svd_diagnostics`. `runSVD` and `reduceKernel` stay as `arma::field` shims for R and drop the diagnostics.
- When Lanczos (formerly IRLB) reaches its iteration limit, it stops before restarting, so `U` and `V` come from the live Krylov basis. The result is then a valid partial SVD: `U` and `V` are orthonormal and `U' A V = diag(sigma)`. The non-convergence message prints only under `verbose`.
- The Krylov basis width is capped at `min(m, n)` (exact full-space exit in Cycle 0 for small matrices).
- A failed small SVD of the projected matrix throws `std::runtime_error`.
- *(Historical — superseded by PI, 2026-12-28:)* IRLB previously restarted with at most `dim` Ritz vectors (`if (k > dim) k = dim`); PI's Block Lanczos uses guarded thick restarts (`r >= k + max(8, b)`, with cluster-split protection).

**Rationale:**

- At the iteration limit, IRLB used to restart and then multiply the compressed basis by the previous small SVD. With `max_it` 1 to 3, `U` and `V` were 0.5-0.7 away from orthonormal.
- With `dim + 7 > min(m, n)` (for example 10 x 8 with `dim = 5`), the Lanczos process ran past the rank and returned singular values around 1e11.
- Callers couldn't tell a non-converged result from a converged one.
- The restart clamp isn't needed for memory safety (`irlb_convtests` caps `k` at the basis width minus 3), but keeping it is the better trade-off. Without it, IRLB was 6-15% faster on 25k- and 50k-cell sparse data, with singular values up to 70x less accurate, and about 20% slower on a flat spectrum.

**Effect:** converged results are bitwise unchanged (the synthetic goldens are T0). Non-converged results and inputs with `dim + 7 > min(m, n)` change (T3; both were invalid before). R follow-ups are in `TODO.md`.

**Related:**

- Python-front-end decision record and benchmark: `../../../context/DECISIONS.md`; `../../../plans/core_cleanup/P4_kernel_reduction_svd.md` (P4.2).
- `tests/test_index_overflow.cpp`; `../../../tests/test_svd_robustness.py`.

### Halko oversampling is 10 (2026-12-25)

**Decision:** `HalkoOptions::oversample` is 10 (was 2), so the sketch has `min(k + 10, m, n)` columns. `k` is still limited to `min(m, n) - 2`: a small matrix narrows the sketch, not the result. The default stays at 5 power iterations.

**Rationale:** the worst singular value's error at `k = 30` falls from 5.5-9.9% to 1.8-6.6%, for about 22% more time in memory and 4-5% on backed data.

**Effect:** every Halko result changes (T3), including the field-returning functions R calls. IRLB is bitwise unchanged. R follow-ups are in `TODO.md`.

**Related:** `../../../context/DECISIONS.md`, "Halko oversampling is 10"; `tests/test_decomp_utils.cpp`.

### SVD requests, breakdowns and cancellation (2026-12-25; updated in PI, 2026-12-28)

**Decision:**

- `runSVD`, `runSVD_InMemory`, `runSVD_Operator`, `reduceKernel` and `reduceKernel_Operator` throw `std::invalid_argument` when `k < 1` or a dimension is below 2 (`check_svd_request`), for both algorithms. A `k` above what the matrix allows is still clamped.
- Block Lanczos (PI) uses a strictly scale-invariant breakdown threshold `max(eps^(3/4), 10 * sqrt(d) * eps) * sigma_scale` with pre-scaled CholeskyQR2 and column-wise DGKS + random/canonical orthogonal replacement across the full IEEE-754 float64 dynamic range (superseding IRLB's `3e-13 * min(1, b_max)`).
- Lanczos and Halko call `cancellation_point()` before every product with the matrix, and the setup passes of reductions and corrections do so between passes. Backed solves stop within one block of the pass they are in (P8, 2026-12-29: the backed operators call `cancellation_point()` once per block; before, a solve stopped after its pass).
- `perturbedSVD` throws `std::runtime_error` when its inner SVD fails.

**Rationale:**

- For `k < 1` or a single row, IRLB returned empty factors or a memory error, while Halko returned one component or threw.
- The breakdown bound was an absolute 3e-13. On input scaled by 1e-14, IRLB broke down at every step, was 100% off and reported convergence. The bound is capped at the old value, so ordinary-scale solves are bitwise unchanged.
- A solve can take minutes, and nothing in it checked the cancellation token.

**Related:** `tests/test_decomp_utils.cpp`; `../../../tests/test_svd_robustness.py`, `../../../tests/test_parallel_safety.py`.

### Transposed copy of sparse input (2026-12-25; deleted in PI, 2026-12-28)

**Decision:**

- *(Superseded & removed in PI, 2026-12-28:)* `SparseMatrixOperator::cache_transpose()` and `mirror_` have been deleted.
- Previously (P4 audit, 2026-12-25), single-vector IRLB built `kernels::other_format(A)` (8 bytes/nnz float32, 12 bytes/nnz float64) to accelerate its many single-vector products (about 144 at `k = 30`). With PI's Block Lanczos (`block_size = 8`, 32-34 products of 8 columns), cross-format `spmm_t` is amortized in L2 tiles and same-format `spmm` in `outer_block<8>` registers, making transpose mirroring both slower at `200k` cells (`5.14 s` vs `3.92-4.10 s`) and unnecessary (`+0.04-0.08x` RAM overhead instead of `+1.03-1.10x`, saving 5.9 GB on `reduce_kernel`). `kernels::other_format` remains in `kernels/sparse_kernels.hpp` as a utility.

**Related:** `tests/test_decomp_utils.cpp` (`test_other_format`); `../../../docs/svd_algorithm_benchmark.md`.

### One Halko driver, shared `CpuOperatorBackend` and direct solves for reductions and corrections (2026-12-24; updated in PI, 2026-12-28)

**Decision:**

- `halko(be, opt)` (`decomposition/halko_driver.hpp`) is the only Halko implementation, and `lanczos(be, opt)` (`decomposition/lanczos_driver.hpp`, PI) is the only Lanczos implementation. Both work on the shared `CpuOperatorBackend` (`decomposition/svd_backend.hpp`), which wraps any `MatrixOperator`. `fused_power` uses `normal_matmat`; it is off in `HalkoOptions`, and `svdHalko` sets it from `MatrixOperator::normal_matmat_is_fused()` (P8, "Fused normal product and side products").
- `RightFilteredOperator` applies `S (I + C A')` for any `MatrixOperator`. `historyFilter(A)` gives the `C` with `B = S C` for a reduction history.
- `reduceKernel_Operator` and `orthogonalize` solve for the truncated SVD of `S + B A'`. `orthogonalize` takes `(svd_alg, max_it, seed)`, returns diagnostics, and throws `std::invalid_argument` when the stored history does not match `S`. (Until 2026-12-27 it was three functions; see "One orthogonalize function" below.)
- `reduceKernelFromSVD_Operator` and the field-returning functions (`reduceKernel<T>`, `orthogonalizeBatchEffect<T>`, `orthogonalizeBatchEffect_sparse_labels`, `orthogonalizeBasal<T>`) keep the `perturbedSVD` update.

**Rationale:** the update of a truncated SVD misses the part that was discarded, so trailing components are wrong and removed directions reappear in them.

**Effect:** the typed entry points change (T3). The field-returning functions are bitwise unchanged: 70 output arrays (dense and sparse, IRLB and Halko) match `b47eda8`. R follow-ups are in `TODO.md`.

**Related:**

- Python-front-end decision record and evidence: `../../../context/DECISIONS.md`, "Kernel reductions and corrections are direct solves"; `../../../plans/core_cleanup/P4_kernel_reduction_svd.md` (P4.9).
- `tests/test_kernel_correction.cpp`; `docs/batch_orthogonalization_algorithm.md`.

### One `orthogonalize` function, designs as labels, reproducible history columns (P7, 2026-12-27)

**Decision:**

- `orthogonalize(S, reduction, Z_raw, svd_alg, max_it, seed)` replaces `orthogonalizeBatchEffect_Operator`, `orthogonalizeBatchEffect_Labels` and `orthogonalizeBasal_Operator`. The caller forms the gene-space directions `Z_raw`.
- `MatrixOperator::rmatmat_indicator(labels, n_levels, Y)` computes `S' D` for one-hot designs given as labels. The base class forms the one-hot matrix; `SparseMatrixOperator` and `BackedSparseMatrixOperator` add their entries up directly, with the same bits as the one-hot product.
- The columns a correction appends to `A` and `B` are the left singular vectors of the projected `Z_raw`, with fixed signs. They no longer depend on rounding (T3 for those columns, approved by the user; also in the functions R calls).
- The sparse kernels run small products on fewer threads. Results do not depend on the thread count. (The rule changed with D22, below.)

**Related:** `../../../context/DECISIONS.md`, "Batch correction"; `../../../plans/core_cleanup/P7_batch_correction_imputation.md`; `docs/batch_orthogonalization_algorithm.md`; `tests/test_kernel_correction.cpp`, `tests/test_sparse_kernels.cpp`.

### Sparse SVD runs in one thread pool (D22, 2026-12-28; generalized in PI)

**Decision:**

- Everything between two sparse matrix products runs where the products run (`CpuOperatorBackend` in `decomposition/svd_backend.hpp`, shared by both `lanczos_driver.hpp` and `halko_driver.hpp` since PI). `MatrixOperator::products_use_blas()` tells which: true for `DenseMatrixOperator` and `BackedDenseMatrixOperator`, false for sparse and backed-sparse operators, forwarded by `RightFilteredOperator`. `MatrixOperator::execution_policy()` forwards the operator's thread policy into Lanczos, Halko, `RightFilteredOperator`, and `orthogonalize`.
- For sparse and backed-sparse operators the vector and block operations are `kernels/dense_kernels.hpp`, on the OpenMP team (`Engine::Team`). Sums over rows use fixed blocks of 1024 rows, added in block order, so Lanczos's result is bitwise the same for every thread count. Dense operators keep BLAS and LAPACK (`Engine::Blas`).
- `gemm_small` on `Engine::Team` uses register-blocked C++ SIMD microkernels over 64-row tiles, avoiding any `cblas_dgemm` calls inside OpenMP regions (zero BLAS thread-safety or vendor-threshold assumptions, and bitwise cross-BLAS determinism). `Engine::Blas` calls `cblas_dgemm` once outside OpenMP.
- LAPACK's SVD of the projected matrix can wake that pool, and its bits depend on the thread count. `svd_small` (Golub-Kahan Householder bidiagonalization + `svd_bidiagonal_` implicit-QR engine with full trailing 2x2 Wilkinson shifts of `B'B`, zero-diagonal splitting, and exceptional shifts) runs on the team behind `CpuOperatorBackend::svd_projected`. *(The single-vector broken-arrow helper `svd_lanczos` in `utils_decomp` was deleted in PI.)* `gram_schmidt` reorthogonalizes on the team for a correction's basis and `Engine::Team` rank-deficient orthonormalization fallback.
- On GNU OpenMP (`libgomp`), a kernel uses the calling thread or the whole team, never a part of it: libgomp needs 2.3 ms to go from 48 to 24 threads, and 7 us to start a region with the same team. Since 2026-12-29 the copies in `core/views_arma.hpp` follow the same rule (`capped_policy_`): their small teams between products made a solve of 600 x 300 about 10x slower at 48 threads. On LLVM (`libomp`) and Intel (`libiomp5`), where reducing `num_threads` does not tear down the pool, kernels cap threads to the available blocks/work units to avoid idle-thread and heterogeneous-core tail latency. The parallel threshold is `ExecutionPolicy::min_parallel_work` (was `work_per_thread`); 0 means the kernel's default, 32768 multiply-adds for sparse and 131072 for dense kernels.

**Rationale:** OpenBLAS with pthreads keeps its threads polling for about 0.2 s after each threaded call, next to an OpenMP team that also waits actively. With 48 threads a correction of 1,000 cells took 4 s instead of 0.05 s. The runtime BLAS-thread guard stays rejected ("BLAS policy for ACTION").

**Effect:** T1 for every IRLB result on sparse or backed-sparse input, with the same number of products and restarts. Dense input (in memory and backed) is unchanged. R follow-ups are in `TODO.md`.

**Limits:**

- Work outside IRLB still uses BLAS. In R with MKL, the sparse batch correction with a design matrix differs by about 1e-13 between 3 and 16 threads; the kernel reduction does not.
- On one thread, 100-200 components can be slower than with BLAS and LAPACK (11% for 2,000 x 1,000 at 100, 32% for 5,000 x 2,000 at 200).

**Related:** `tests/test_dense_kernels.cpp`, `tests/test_decomp_utils.cpp`; `../../../plans/core_cleanup/RESULTS.md` (D22).

---

## BLAS policy for ACTION

### Internal kernels for small and skinny AA operations

**Decision:**

- Keep ACTION's existing OpenMP decomposition over archetype count `k` as the
  owner of coarse-grained parallelism.
- Route dense operations whose smaller matrix dimension is at most 128 through
  the private column-major kernel layer in
  `include/utils_internal/utils_small_dense.hpp`.
- Retain CBLAS/Armadillo for larger general-purpose matrices.
- Do not add BLAS-vendor detection, process-global or per-scope BLAS thread
  mutation, environment requirements, or public diagnostics.
- Preserve active-set structure, iteration limits, regularization,
  convergence behavior, output orientation, and public C++ interfaces.

**Rationale:**

- On identical source and input, MKL completed `run_action` in 9.40 s while
  OpenBLAS-OpenMP required 79.36 s. The regression begins in AA, not SPA, and
  is concentrated in repeated tiny/skinny BLAS calls.
- Runtime OpenBLAS setters changed the reported thread count without reliably
  changing the already-initialized execution path, so the rejected thread
  guards did not address the measured bottleneck.
- The shape threshold covers default reduced ACTION workloads while preserving
  optimized BLAS throughput for genuinely large dense products.

**Correctness contract:**

- Thread/backend comparisons require identical assignments and numerically
  equivalent C/H matrices at `rtol=1e-8`, `atol=1e-10`.

**Deferred:**

- Batched active-set solves, blocked/fused AA updates, and convergence-policy
  evaluation are a separate redesign and are not part of this
  semantics-preserving fix.

**Landed since (2026-12-25): workspace reuse and the job seam.**

- `ActiveSetWorkspace` (one per thread) and `AAWorkspace` (one per level) hold
  the solver and AA buffers. A solve reads nothing an earlier one left behind
  (`test_active_set` checks this with NaN-filled workspaces).
- `run_aa_job(AAJob, AAWorkspace, ExecutionPolicy)` solves one level and writes
  into the stacked C and H. It is the function a batched or device implementation
  would replace.
- Results are bitwise unchanged.
- Until the next change removed the stored residual, row i of H was copied to a
  contiguous buffer first, because a strided sum rounds differently.

**Landed since (2026-12-26): lazy gradient and `GradientScreen`.**

- `activeSet_arma` keeps the residual `M x - b` and computes gradients at the active
  columns for a step, and at all columns only for the optimality test.
- `GradientScreen` (one per archetype) skips that scan when it can prove its result:
  after a scan at `r0`, columns outside a short list have gradient at least `threshold`,
  so at `r` they have at least `threshold - max|M_j| |r - r0|`. The bound allows for
  rounding, and a screened solve is bitwise equal to an unscreened one.
- T1 for `runAA`, `runACTION`, `mergeArchetypes` and
  `runSimplexRegression(computeXtX = false)`: the gradient is computed directly
  instead of being accumulated.

**Landed since (2026-12-26): no stored residual, shared levels, stopping rule.**

- `solve_aa` forms `R H'`, `H H'` and `|R|^2` once per iteration over fixed blocks of
  cells (`cross_products`). The archetypes' moves `delta` then update them in O(d k).
- `share_blocks` (`core/parallel.hpp`) offers blocks of a guarded loop's body to threads of
  the team that have run out of iterations and wait in `Worker::finish(true)`. There is no
  nested team, and every waiting thread, the cancellation owner included, keeps polling.
- It does not use OpenMP tasks. The first version did: libgomp runs a `taskloop` on one
  thread once more than 64 tasks per thread are queued, so large inputs were not shared,
  and an owner waiting at the region's barrier could not poll for Ctrl-C.
- A tolerance below machine epsilon stops AA only when `delta` is exactly 0. `max_it`
  below 1 and a NaN tolerance throw `std::invalid_argument`.
- The H update is `runSimplexRegression`, which works in blocks of at most 1024 columns
  through `for_each_block`: a new team, or `share_blocks` inside a parallel region. The
  block size does not affect results.
- `row_correlations` replaces `arma::cor` in `collectArchetypes`.
- C is sparse inside ACTION: `AAJob` returns `SparseColumn`s, and `decomposeLevels` and the
  sparse overloads of `collectArchetypes` and `mergeArchetypes` use `arma::sp_mat`. The
  dense functions are wrappers. A dense C would be as large as H.
- Measurements and the rejected warm start: `../../../context/DECISIONS.md`, under the
  same title.

**Related:**

- `plans/openblas_threading_and_odr_findings.md` in `actionet-python` (removed in `d34d9d6`; see git history)
- `../../../tests/benchmark_action_blas_backends.py`

---

## ACTION numerical decision stability

### Shared internal policy for meaningful simplex support

**Decision:**

- Keep ACTION's numerical decision constants in the private
  `include/utils_internal/utils_action_numeric_policy.hpp` header so CPU and
  future GPU implementations share the same semantics.
- Treat a simplex coefficient as support only when it is strictly greater
  than `1e-6`. Use this predicate for both landmark reproducibility and
  trivial-membership counting.
- Preserve all other SPA, AA, active-set, landmark, specificity, merge, and
  assignment thresholds and comparisons.
- Require exact discrete decisions on controlled inputs and numerical, not
  bitwise, C/H parity.

**Rationale:**

- In the MKL old/current comparison, a `7.22e-16` change in normalized ACTION
  input moved one coefficient from zero to `1.73e-18`. The previous exact
  positivity check retained an otherwise unreproducible archetype.
- The existing `1e-6` membership cutoff already defines meaningful simplex
  mass. Reusing it removes the inconsistent roundoff-sensitive decision
  without clamping or changing returned C/H matrices.
- The comparison has identical computational complexity to `C > 0`; no
  performance regression is expected.

**Related:**

- `plans/openblas_threading_fix_handoff.md` in `actionet-python` (removed in `d34d9d6`; see git history)
- `../../../tests/test_action_small_dense_kernels.py`

### `k_max` limit, pruning and input normalization (2026-12-25)

**Decision:**

- `decompACTION` lowers `k_max` to `min(S_r.n_rows, S_r.n_cols)` and to the rank SPA
  finds, and runs SPA once. An empty range throws `std::invalid_argument`.
- The rank is the number of SPA picks whose squared residual exceeds
  `spa_relative_rank_tolerance` (`1e-12`) of the first one's (2026-12-28). It was the
  number of columns `runSPA` selects, which stops only at a residual of exactly 0. The
  test is in `decomposeLevels`, because `mergeArchetypes` uses all of `runSPA`'s norms.
- `collectArchetypes` replaces NaN correlations (constant H rows) by 0, skips the
  specificity test when transitivity has no spread, and throws
  `std::invalid_argument` when nothing is left. The overload for a sparse C takes
  H by rvalue and frees it as soon as its retained rows are copied.
- `mergeArchetypes` normalizes `H_stacked` in place. This is documented and kept,
  because `runACTION` returns that matrix.
- The active-set solvers throw `std::invalid_argument` when the active set is
  full. The check was an `assert` after the write.
- `runACTION_internal(DenseView, ACTIONOptions, ExecutionPolicy)` is the typed
  entry point. It uses row-major float64 input in place, and returns H in the
  core's orientation, which is a row-major cells x archetypes buffer.
- `l1NormalizeCells` sums in component order without a SIMD reduction, so its
  result does not depend on the platform or thread count.
  `ACTIONOptions::prenormalize` applies it; it is off in the `runACTION` shim.

**Rationale:** see the Python record, `../../../context/DECISIONS.md`, under the
same title.

**Effect:** T3 for `k_max` above the reduction dimension or its rank, in R too. Otherwise these
changes left `runACTION` bitwise unchanged for valid input. The changes of 2026-12-26
("BLAS policy", above) are T1.

**Related:** `tests/test_action_decomp.cpp`, `tests/test_action_post.cpp`,
`tests/test_active_set.cpp`; R follow-ups in `TODO.md`.

---

## GPU backend scope and platform

### NVIDIA CUDA backend: optional, Python-first, SVD-first

**Decision:**

- GPU support is optional and disabled by default.
- The first supported front-end is Python. R-facing GPU support is deferred.
- The first algorithmic target is Halko-style randomized SVD over product
  backends; GPU support is not a separate public SVD algorithm.
- Disk-backed data is a first-class GPU target. Do not treat CPU
  `MatrixOperator::matmat` as the GPU product boundary.
- Native CUDA toolkit primitives are the default implementation direction.
  RAFT/RAPIDS may be evaluated only as an optional spike after the native
  product/streaming boundary exists.
- PRIMME and Feng have been deleted; they are not GPU implementation routes.

**Platform contract:**

- Linux x86_64 with NVIDIA GPUs is the production/runtime target.
- Linux x86_64 without GPUs must build like the CPU-only baseline.
- Windows 11 + WSL2 with NVIDIA GPUs is the developer validation target.
- CUDA 12.2 is the minimum toolkit target. CUDA 11.x is out of scope.
- Supported hardware starts at SM 8.0 / Ampere. Default architecture lists
  should cover Ampere, Ada, and Hopper (`80;86;89;90`) unless narrowed for a
  specific deployment.
- macOS remains CPU-only. Native Windows is out of scope.

**Rationale:**

- The failed PRIMME/cuBLAS attempt exposed the need for explicit host/device
  ownership, real GPU canaries, and validation on actual target hardware.
- The default dependency profile must remain compatible with de-containerized
  conda/HPC builds.

**Related:**

- `../plans/GPU_BACKEND_PLAN.md`
- `../../../plans/GPU_BACKED_SVD_AGENT_LAUNCHPAD.md`
- `../../../plans/GPU_INTEGRATION.md`

---

## Parallel execution and data views

### Execution policy and parallel safety

**Decision:**

- `include/core/execution_policy.hpp` defines `ExecutionPolicy`
  (`n_threads`, `backend`, `deterministic`, `seed`, `memory_budget_bytes`,
  `cancel`, `verbose`, `min_parallel_work`). It has no Armadillo dependency, so CUDA translation units can
  include it. `Backend` has `Cpu` only; `Cuda` is reserved.
  `resolved_threads(cap)` equals `get_num_threads_nested_safe(cap, n_threads)`.
- New and migrated APIs take `const ExecutionPolicy&`. `int thread_no` entry
  points stay as shims (`policy_from_thread_no`).
- `include/core/threads.hpp` holds `actionet::get_max_threads()` and
  `OuterParallelRegionScope`. `utils_parallel.hpp` forwards to it and keeps
  the deprecated global `get_max_threads()` for `actionet-r` (`TODO.md`).
- No exception may escape an OpenMP structured block
  (`include/core/parallel.hpp`):
  - A region with per-thread setup keeps its pragmas and uses one
    `ParallelGuard`, with one `ParallelGuard::Worker` per thread. Plain loops
    use `parallel_for_safe` with `Schedule::Static()` or
    `Schedule::Dynamic(chunk)`; there is no `schedule(runtime)`.
  - The first exception is captured, a shared stop flag skips the remaining
    bodies, and `rethrow()` rethrows it after the region.
  - `Worker` installs the guard's token on each thread and restores the
    previous one (RAII), so pooled OpenMP threads never keep it.
- Cancellation is hybrid:
  - The explicit `ExecutionPolicy::cancel` token is the primary path.
  - A thread-local `CancellationScope`, installed by a front end, bridges
    entry points without a policy. An explicit token wins
    (`effective_token`).
  - Each module phase removes the bridge for the entry points it gives policy
    overloads. The bridge is deleted once no front end needs it.
  - The token's owner is the `std::thread::id` that constructed it. Only the
    owner runs the poll, at most every 200 ms; after its share of a loop it
    keeps polling until the rest of the team is done.
  - `cancellation_point()` throws `Cancelled` only outside any OpenMP region
    or directly in a guarded body. Elsewhere it never throws; the guard sees
    the request at its next check.
  - A guard created inside a raw OpenMP region ignores cancellation and
    rethrows only real exceptions.
  - The core has no front-end dependency; the front end supplies the poll.
    Python's poll calls `PyErr_CheckSignals`, which works only from Python's
    main thread.
- `include/kernels/sparse_kernels.hpp` is the CPU product backend: `spmm`,
  `spmm_t`, `group_sum`, `row_sums`, `col_sums`,
  `row_sum_sq` and `col_sum_sq` over `SparseView`. Index dtypes are int32,
  int64 or uint64; values float32, float64 or implicit ones; CSR or CSC;
  accumulation is float64.
  - Every output is owned by one thread and accumulated in increasing inner
    index, so results are identical for every thread count.
  - float64 products are bitwise equal to Armadillo 15.8.1's sparse-dense
    products, except where Armadillo calls BLAS `gemv` (`k >= 2` and `k`
    equal to the inner dimension / 100, outside a parallel region; T2 at
    `rtol=1e-12`).
  - `row_sums` and `row_sum_sq` are bitwise equal to Armadillo's. `col_sums`
    and `col_sum_sq` equal `spmm_t` with a column of ones, and are T2 against
    `sum(S, 0)`.
  - Cross-format products (CSC `A X`, CSR `A^T X`) require canonical input.
  - Blocks (P8, 2026-12-29): `spmm_block`, `group_sum_block` and `sums_block`
    process a matrix in consecutive blocks of its outer slices, as the backed
    operators read it. A same-format block writes its own output rows; a
    cross-format block adds to the output, straight into an output stored by
    row. Blocks in order give the bits of the whole-matrix kernel (T0) for
    every partition, thread count and output layout.
  - Memory and code layout (2026-12-29): the packed rows of `X` (`pack_rows`)
    and the tile buffers start on cache line boundaries, and
    `sparse_kernels.cpp` is compiled with `-falign-loops=64` where the compiler
    has it. Before, a same-format product with `k = 8` was 1.5x slower when
    Armadillo's 32-byte alignment left the rows of `X` across two lines, and
    the cross-format products from `k = 16` on were 25% slower when the inner
    loop crossed a 64-byte boundary, which changed with any edit of the file.
- `MatrixOperator` gains a virtual `normal_matmat(P, Y, Z)` (default:
  `matmat`, then `rmatmat`), the seam for fused passes. `SparseMatrixOperator`
  runs on the kernels, from an `sp_mat` (aliased through `view_of`) or a
  `SparseView`, and carries an `ExecutionPolicy` (default: all available
  threads, nested-safe). `DenseMatrixOperator` accepts an `OrientedDense` and
  uses BLAS transpose flags instead of a copy.
- The scatter fallback (per-thread accumulators; T2 and thread-count
  dependent unless `deterministic`) was not built. P4 chooses between it and
  a cached transposed copy for cross-format `k = 1` products.
- Decided 2026-12-07.

**Rationale:**

- An exception escaping an OpenMP region calls `std::terminate`. For example,
  `decompACTION` with `k_max` above the reduction rank aborted the host
  process; it now throws.
- `int thread_no` could not carry determinism, seeds, memory budgets,
  cancellation or a backend.
- `omp_get_thread_num() == 0` cannot identify the polling thread: it is true
  in every serialized nested team.
- Gathers need no per-thread accumulators or memory budget, keep results
  independent of the thread count, and keep today's Armadillo results. On a
  200k x 30k matrix with 1e8 nonzeros at 14 threads, they are 33-193x faster
  than Armadillo's serial products for `k >= 30`. At `k = 1`, same-format
  products reach 87-88% of the STREAM triad bandwidth and cross-format
  products 24-27%.

**Correctness contract:**

- Kernel results are bitwise identical across thread counts (tested at 1, 2,
  7 and 16), and T0 against Armadillo except in the cases above.

**Related:**

- `tests/test_parallel_safe.cpp`, `tests/test_sparse_kernels.cpp`,
  `tests/bench_sparse_kernels.cpp`
- `../../../plans/core_cleanup/P3_shared_cpp_seams.md` (P3.1, P3.2, P3.4,
  Results)
- Python-front-end decision record: `../../../context/DECISIONS.md`.

### Views alias only into const consumers

**Decision:**

- `include/core/views.hpp` (no Armadillo) defines non-owning views:
  `DenseView` (dtype, shape, element strides) and `SparseView` (CSR or CSC,
  native index and value dtypes, `values == nullptr` for implicit ones, and a
  `canonical` flag). A view never owns or copies its buffers.
- `include/core/views_arma.hpp`: `alias_const` (strict alias of F-order
  float64), `alias_oriented` (C-order float64 as the transposed matrix),
  `materialize` (one parallel conversion otherwise), `view_of(mat)`,
  `view_of(sp_mat)` (calls `sync()`, then aliases the CSC arrays), and
  `to_sp_mat` (one pass into Armadillo's storage through its reserve
  constructor; CSR by a parallel counting transpose).
- An alias of external memory may be passed only to functions that take it
  by const reference.
- A view of an Armadillo object is valid while the object is alive and
  unmodified. A front end holds the owners of the buffers it views for the
  whole call.
- `arma::sp_mat` cannot alias external memory, so a consumer that needs one
  pays exactly one conversion. New consumers should take `SparseView` or a
  `MatrixOperator`.

**Rationale:**

- Views remove the binding copies (canonical CSR into `sp_mat`: one pass
  instead of 4-5 copies), and const signatures keep the caller's memory
  unmodified.

**Related:**

- `tests/test_views.cpp`
- `../../../src/actionet/bindings/wp_utils.h` (GIL and lifetime rule)

### Non-canonical sparse input

**Decision:**

- `SparseView::canonical` means indices sorted within each outer slice and no
  duplicates. `view_of(sp_mat)` is canonical.
- Front ends canonicalize other input. The Python binding converts it to
  scipy's form (sorted, duplicates summed in stored order, explicit zeros
  kept), so results for such input are T2 against earlier releases.
- The cross-format kernels throw `std::invalid_argument` on a view with
  `canonical == false`.

**Rationale:**

- Such input previously reached Armadillo with unsorted or duplicate entries,
  and the cross-format cursors need sorted indices.

### Const input contracts (P3.7)

**Decision:**

- These take their inputs by const reference, with no writes and no internal
  copies: `computeCoreness`,
  `computeArchetypeCentrality`, `computeFeatureStats`,
  `computeFeatureStatsVision` (including the backed overloads' `X`),
  `computeFeatureStatsVisionFromStats`, `orthogonalizeBatchEffect` and
  `orthogonalizeBasal` (4 instantiations, including the `_sparse_labels`
  path), `reduceKernel` (2 instantiations) and `MWM_hungarian`.
- `layoutUmap` reads the graph and the initial coordinates through const views
  and never writes them; it keeps its own float32 coordinates. (`layoutNetwork`
  and `optimize_layout_uwot`, const here since P3.7, were removed with uwot in
  PL Stage 3.)
- `normalizeGraph` mutates `G` in place by design, as its header documents.
- The changes are const-only; non-const R arguments still bind, and no
  overload was removed.
- Done in P5: `collectArchetypes` takes const inputs, and the header of
  `mergeArchetypes` documents that it normalizes `H_stacked` in place.
- Done in P6: `computeNetworkDiffusion` takes const scores.
- Candidates left for the module phases: `normalizeMatrix`, `scaleMatrix`, `zscore`, `robust_zscore` and `tzscoret`
  (in place, undocumented).

**Rationale:**

- Front ends may alias their arrays only into const consumers; the compiler
  now enforces it for these functions.

**Related:**

- `../../../plans/core_cleanup/P3_shared_cpp_seams.md` (P3.7, Results)
- `../../../tests/test_const_inputs.py`

---

## Network (P6, 2026-12-26)

**Decision:**

- `build_network` has one index and one query loop (`NeighborSearch`), which calls back once per cell with
  its candidates in order of distance. `assembleGraph` (`network/neighbor_graph.hpp`) turns the kept
  neighbors into the graph. An accelerated search would replace the first and keep the second.
- Edges are joined by binary search in sorted rows, without a global edge list or sort. For l2 and ip,
  k\*nn and knn still scale similarities differently (by cell and by neighbor), as before.
- The `jsd` distance uses one logarithm per element and values stored with each cell, and is chosen at
  runtime among SSE2, AVX2 and AVX-512 on x86-64. Results differ in the last bits between versions.
- A deterministic policy inserts cells into the index on one thread.
- Diffusion does not copy the graph: `PreparedGraph` holds a view and two scaling vectors. Scores are
  stored by cell. Sums over cells are formed over fixed blocks, so results do not depend on the thread count.
- Coreness runs on the graph itself and skips neighbors with another label.
- hnswlib carries three local patches ("Third-party code" below).

**Rationale and evidence:** `../../../context/DECISIONS.md` ("Network construction parameters"),
`../../../plans/core_cleanup/P6_network_downstream.md`.

---

## Visualization

### Node colors use an oriented SVD (D17, 2026-12-31)

- `computeNodeColors` orients the three left singular vectors of the coordinates with `orient_columns`
  (`utils_internal/utils_decomp.hpp`) before the Lab mapping: each is negated when its negative entries carry more of
  its norm. U is oriented alone, not with V as `orient_svd` does, because the colors use only U.
- The colors therefore do not depend on LAPACK's signs, which differed between Linux and macOS, and each node keeps
  its color when the coordinates are reflected, rotated or reordered (up to rounding, for distinct singular values).
  Orienting U with V would tie the colors to the orientation of the axes.
- `orient_columns` is the private rule of `orthogonalization.cpp`'s correction basis, now shared; corrections are bitwise
  unchanged.
- T3 for the colors wherever a vector is flipped, in R too. Decision and evidence: the parent's `context/DECISIONS.md`,
  "Node colors use an oriented SVD".

### UMAP layout implemented in libactionet (D24, 2026-12-31 and 2027-01-01)

- `layoutUmap` (`include/visualization/umap_layout.hpp`, `UmapLayoutParams`) is the network layout: an independent
  UMAP, t-UMAP and LargeVis layout, written clean-room from the parent's `plans/core_cleanup/PL_umap_layout_spec.md`.
  It has a view overload and an arma overload; R calls the arma one.
- uwot is removed (PL Stage 3, 2027-01-01): `include/extern/uwot/`, `include/extern/pcg/`, the uwot glue
  (`layoutNetwork` and its headers, `UwotArgs`, `OptimizerArgs`, `find_ab`, `uwot_actionet`, the `_uwot_*` and
  `_UmapFactory` internals), their `vendor/vendored.toml` entries and the CMake option `LIBACTIONET_WITH_UWOT`. There
  is no `layoutNetwork` forwarder. uwot's code was treated as GPL-3 (maintainer, 2026-12-10).
- Contract of `layoutUmap`: batch mode bitwise identical for every thread count, counter-based random numbers (the
  same stream on every platform), the graph read in place through views, float32 state, 64-bit edge offsets,
  cancellation through the execution policy. Batch mode uses Adam; in-place mode is SGD. The power comes from tables
  set up once per call, within one ulp.
- `THIRD_PARTY_NOTICES.md` lists the remaining third-party code (Armadillo, hnswlib, aarand, colorspace,
  fastapprox's formula).
- T3 for R's layouts and colors when it adopts the change (`TODO.md`, R follow-ups). Decision and evidence: the
  parent's `context/DECISIONS.md`, "UMAP layout implemented in libactionet".

---

## Annotation

### Feature specificity shifts by the minimum, in every path (2026-12-31)

- `computeFeatureSpecificity` gives the scores of `S - min(S)`: sums, counts of values above 0 and `Obs` all come from the shifted
  values. Dense input shifts every value; sparse input with a negative minimum shifts its stored values, and implicit zeros stay 0.
- The scans take the shift as an argument. `Obs` gets `shift` times the product of the pattern (sparse) or of ones (dense) with
  `H_norm`. Do not replace the counts by shortcuts: the former ones (`row_p = col_p = 1`) held only for matrices without values <= 0.
- In-memory and backed sparse results have the same bits. A backed matrix with a negative minimum takes a second pass.
- T3 for sparse input with negative values, in R too. Decision and evidence: the parent's `context/DECISIONS.md`, "Specificity of
  negative values".

---

## Backed H5AD operators (P8, 2026-12-29)

### Lazy transforms use the exact `log1p`

**Decision:**

- `actionet::lazy_log1p` (`io/backed_h5ad/lazy_transform.hpp`) is the one definition of the lazy transform:
  `std::log1p(row_scale * x) * log_scale` in double. `BackedSparseMatrixOperator` and `BackedDenseMatrixOperator`
  call it, and `h5ad::transform_matrix` does when the pseudocount is exactly 1. It replaces the float `fastlog`
  approximation (up to 0.3% relative error; a dense zero became about -1.65e-6).
- `lazy_transform_blocks` runs a transform in blocks of values: on the operator's team from 2^20 values on, on the
  calling thread below. Each value is transformed on its own, so results do not depend on the thread count. Since
  slice C of P8 only the dense operator uses it; the sparse operator transforms in its decode pass (below).
- No `#pragma omp simd`: compilers vectorize `log1p` only with `-ffast-math`.

**Rationale:** lazy and persisted values are the same doubles, and a device `log1p` matches them. The threshold
is above the kernels' because the dense products run in BLAS, and a whole-team OpenMP region between two threaded
BLAS calls competes with the BLAS thread pool (measured again in slice C: 30-60 ms instead of 3 ms per product of
a 600 x 400 fixture at 48 threads with a threshold of 4,096 values). Measurements are in
`../../../context/DECISIONS.md`, "Lazy transforms use the exact `log1p`".

**Effect:** T3 for operators with `apply_log1p`, and in the last digits for `transform_matrix` at pseudocount 1.
T0 without a transform or with row scaling only. R follow-ups are in `TODO.md`.

### Open errors and lifetime of backed operators

**Decision:**

- `open_h5_readonly` (`src/io/backed_h5ad/_h5_utils.hpp`) keeps its two attempts: HDF5's default locking, then once
  with locking disabled. If both fail, it reads HDF5's error stack of each attempt (`H5Ewalk2`, before the next API
  call clears it) and throws
  - `actionet::h5::FileLockError` (`io/backed_h5ad/file_lock_error.hpp`, a `std::runtime_error`) if the attempt
    without locking reports a lock condition or errno EAGAIN/EWOULDBLOCK, or if the attempt with locking found the
    lock held (EAGAIN/EWOULDBLOCK) and the other one failed for any reason;
  - `std::runtime_error` otherwise.

  Both messages are `"<context>: failed to open h5ad file: <path> (HDF5: <reason>)"`, with the reason of the
  attempt with locking appended when it differs.
  A lock that fails because the file system has none (ENOLCK, ENOSYS, ENOTSUP) in the attempt without locking is a
  `std::runtime_error`: a retry would fail too. Neither attempt prints HDF5's error stack.
- Lock conditions are matched by HDF5's message text, since their minor codes differ. HDF5 quotes the path of the file in
  its messages, so the path is removed first. Observed with HDF5 1.10.10:
  "unable to lock" (the file driver's and `H5F_open`'s), "flag values don't match" and "already open for write".
  Taken from the message tables of HDF5 1.10.10 and 2.0, not observed: "file lock failed", "file lock request
  failed" and the SWMR "access flag not the same for file that is already open".
- `close()` of both operators releases the HDF5 identifiers, and the sparse operator's chunk cache (and, since
  slice D1, its resident store). Afterwards every
  method that reads the matrix throws `std::invalid_argument` ("operator is closed"); `rows()`, `cols()`,
  `filePath()` and `groupPath()` keep working. The row pointers and row scale factors stay until destruction.

**Rationale:** callers could not tell a held file from a wrong path, and retried both. A closed operator failed
inside HDF5, and the sparse one kept its chunk cache. Evidence and the table of measured failures are in
`../../../context/DECISIONS.md`, "Open errors, views and lifetime of backed operators".

**Related:** `tests/test_h5ad_matrix_io.cpp` (exact transform, closed operators, open errors).

### HDF5 calls run in guarded sections

**Decision:**

- `actionet::h5::H5Guard` (`io/h5_guard.hpp`) is an RAII *guarded section*. It holds a process-wide recursive mutex,
  so one thread of the process makes HDF5 calls at a time. Every sequence of HDF5 calls of the library runs in one:
  the read-only and read-write openers, the closing of every `Handle`, the read helpers, the readers of the
  operators, `createBackedOperator`, and the transfers (`matrix_open.cpp`, `transfer_parts.cpp`, `matrix_subset.cpp`,
  `matrix_copy.cpp`, `matrix_transform.cpp`, `h5ad_matrix_io.cpp`), readers and writers.
- An optional *outer lock* (`OuterLock`: `acquire`, `release`, `context`; `set_outer_lock`, `clear_outer_lock`) is
  taken before the mutex and released after it, once per outermost guard of a thread. The library knows nothing
  about the host. Python installs h5py's lock when h5py shares the libhdf5. A section that is open keeps the lock
  it started with.
- Lock order: the outer lock, then the mutex. Guards nest on a thread; only the outermost takes the outer lock.
- A guarded section holds HDF5 calls only:
  - no `cancellation_point()`, no call into the host and no wait for a lock of the host;
  - no OpenMP region that calls HDF5, and no HDF5 call from an OpenMP worker;
  - no decode, transform or product. Buffers are allocated before the guard and values are converted and checked
    after it. A loop takes one guard per read and per write.
  - One exception: a copy of stored chunks (`copy_chunks`) takes one guard for at most 64 chunks of at most 32 MB
    in all, or for one larger chunk. It makes HDF5 calls only; a chunk that does not fit the buffer ends the
    section, and the buffer grows between two sections. With 8 KB chunks a section of 32 MB held about 4,000
    chunks (2026-12-31).
  - A failed `H5Fopen` and `H5Ewalk2` on its error stack are one section.
  - `fsync` of a destination file runs after the section that flushed it.
- The operators hold their HDF5 identifiers in a private reader (`SparseChunkReader`, `DenseSlabReader`;
  `src/io/backed_h5ad/chunk_reader.hpp`), through a pointer. The public operator headers have no HDF5 type, the
  move operations are defaulted, and a constructor that throws leaves no identifier open. `close()` releases the
  reader.
- One `H5Fopen` per operator: `createBackedOperator` opens the file, probes the path and hands the open file to the
  reader; `open_matrix` is `inspect_matrix` on an open file. The public constructors open once themselves. Both
  operators open with a 4 KiB data sieve buffer.
- The read helpers exist once, in `src/io/backed_h5ad/_h5_utils.hpp`: `read_1d_slice_raw`,
  `read_integer_1d`, `read_double_points`, `read_2d_rows_raw`, `dataset_shape`, and `probe_object_type` (dense or sparse; by opening
  the object, because the arguments of `H5Oget_info_by_name` depend on the HDF5 version). The transfers
  and the readers call them. The transfers read indices at their stored width (`read_index_batch`).
  `SparseChunkReader` reads at the stored width into a caller's buffer (`read_block`,
  `read_data_native`, `read_indices_native`). `DenseSlabReader` has one read, rows converted to double
  (`read_rows_double`): the rework of the dense operator that needed more was left out (P8.13), and its readers were
  removed on 2026-12-31.
- Thread safety, as documented in the headers: HDF5 calls are serialized for the process; one operator object is
  used from one thread at a time.

**Rationale:** the bindings release the interpreter lock, and HDF5 is not thread-safe in its usual builds. A guard
that spans a cancellation poll can deadlock: the poll of the Python bindings waits for the GIL, and a thread that
holds the GIL may wait for the mutex (an operator destroyed by the garbage collector). The policy for Python,
the alternatives and the measured cost are in `../../../context/DECISIONS.md`, "HDF5 calls are serialized".

**Effect:** T0. R is not affected: it builds without HDF5, and `h5_guard` is compiled only with HDF5.

**Related:** `tests/test_backed_h5_layer.cpp` (lock order, nesting, release on a throw, no identifier left by a
throwing constructor, one open per operator, moved-from and closed operators, the readers).

### Backed sparse operators decode blocks and run the shared kernels

**Decision:**

- **Blocks.** `BackedSparseMatrixOperator` plans its blocks once, with `backed::plan_blocks`
  (`io/backed_h5ad/block_planner.hpp`): consecutive outer slices (rows of a CSR file, columns of a CSC file), at
  most `chunk_size` of them, ended by the nonzero target, and never above 2^31 - 1 nonzeros unless one slice has
  more. `blocks()` returns the plan. The byte estimate of a nonzero is `backed::decode_bytes_per_nnz` with the
  widths of the file and of the decoded block (12 for float64 with int32), not a fixed 16.
- **Read and decode are separate steps** (`src/io/backed_h5ad/block_decode.hpp`).
  - A read fills a `RawBlock`: `indices` and, unless only the pattern is wanted, `data`, at the widths of the file
    (`SparseChunkReader::read_block`, one guarded section, no OpenMP). Values that are not float32, float64 or an
    integer of 1 to 8 bytes are converted to double by HDF5.
  - `decode_block` turns a `RawBlock` into a `backed::DecodedBlock` (`io/backed_h5ad/decoded_block.hpp`) in one
    pass over the slices, in tasks of about 32,768 nonzeros. It has no HDF5 dependency. Per slice it checks every
    index against the sign and the inner extent (the former messages; a negative index wins), checks that the
    indices increase, converts them to `int32`, or `int64` when the inner extent or the block's nonzeros need it,
    writes a block-local `indptr` of the same type, converts the values to float64 and applies
    `lazy_transform_value`. float32 values without a transform stay float32.
  - An array that has the same width in the file and decoded is decoded in place: the block takes over the buffer
    of the raw block. A source that streams hands it back to the next read (`recycle_buffers`); a source that
    keeps its blocks does not.
- **A `DecodedBlock` owns its buffers.** It carries a canonical `SparseView` of the block (block-local `indptr`,
  full inner dimension), its outer range and its entry range in the file. `pattern()` is the same view with
  implicit ones. The operator streams with one block object; its resident store keeps one per block ("Resident
  store of decoded blocks").
- **Non-canonical blocks.** A slice whose indices do not increase is sorted (ties in stored order) and its
  duplicates are summed in that order, before the transform, in float32 for float32 values and in float64
  otherwise; explicit zeros stay. If duplicates were removed the block is compacted. Canonical blocks take no
  extra pass. The decoded view always has `canonical == true`.
- **Products.** `matmat`, `rmatmat`, `rmatmat_indicator` and `rowStats` call `spmm_block`, `group_sum_block` and
  `sums_block` once per block, in file order: a same-format block writes its own output rows, a cross-format block
  adds to a zeroed output that is stored by row and transposed once at the end. `X` is packed once per product
  (`pack_rows`). The results are bitwise those of `SparseMatrixOperator` on the same matrix, for every block size
  and thread count.
- **`for_each_block(visitor, content)`** calls the visitor with every decoded block, in file order, on the
  calling thread, outside any HDF5 section and OpenMP region. `BlockContent::Indices` does not read `data`. The
  block is valid during the call only. The backed specificity scans use it: `Obs = S' H` is `spmm_block` per
  block, a matrix with a negative minimum is visited a second time, with values, and `friend struct BackedSparseSpecificityWalker` is gone.
- **Buffers.** Without a resident store, the raw and the decoded buffers are reused, without value-initialization. The raw
  ones are allocated once, for the largest block; decoded arrays with buffers of their own grow when a larger block
  arrives. They hold one decoded block: a request for that block (same outer range, and with values if values are asked
  for) reads nothing. A read or a decode that throws leaves no block. `close()` frees them.
- **Teams.** With GNU OpenMP every region of `src/io/backed_h5ad/` and of the backed sparse scans uses the
  calling thread or the operator's whole team ("Sparse SVD runs in one thread pool"):
  - the decode, below or above about 0.1 ms of work on one thread: 262,144 nonzeros for index checks alone,
    65,536 with a conversion or row scaling, 10,923 with `log1p`;
  - the kernels, with `block_execution_policy()`: the operator's policy with a parallel threshold of 131,072
    multiply-adds per block instead of 32,768 (GNU OpenMP only; results do not depend on it);
  - the index scan of CSR column takes (`scan_rows_`), below or above 32,768 entries (it was capped at 8 threads);
  - `pack_rows` and the final transposes (`core/views_arma.hpp`).

  LLVM and Intel OpenMP size these teams by the work. The dense operator is unchanged: its products run in BLAS
  and its `log1p` pass keeps the threshold of 2^20 values.
- **Cancellation.** Every loop over blocks calls `cancellation_point()` before each block (each slab of the
  dense operator, each selected row of a direct column take), outside the guarded sections and the OpenMP
  regions. The decode and the kernels poll inside their regions as before.

**Rationale:** the decode allocated and zero-filled 32 bytes per nonzero for every chunk and made three serial
passes over it, and the products ran on teams of the block width. Adding into one output block after block keeps
the order of the additions of the in-memory kernels, so the change is T0 instead of T2. Measurements, the effect
per tier and the known edges are in `../../../context/DECISIONS.md`, "Backed sparse products run on the shared
kernels, block by block".

**Effect:** T0 for canonical files; T2 for files with unsorted or duplicate indices. `targetChunkNnz()` changes
for an explicit byte target and at the 256 MiB cap. R is not affected (it builds without HDF5).

**Related:** `tests/test_block_decode.cpp` (widths, transforms, canonicalization, index errors, in-place
buffers, team against one thread, cancellation), `tests/test_backed_h5_layer.cpp` (the visitor, one guarded
section per block, the block in the buffers, closed operators), `tests/test_block_planner.cpp`;
`docs/backed_io_chunking_api.md`.

### Resident store of decoded blocks

**Decision:**

- **A byte budget at construction.** `BackedSparseMatrixOperator` and `createBackedOperator` take
  `resident_budget_bytes` (default 0). Their last three parameters are `resident_budget_bytes`, `fuse_normal` and
  `prefetch`, in this order. The operator is *resident-capable* when the decoded
  size of all planned blocks is at most the budget: `residentDecodedBytes() <= resident_budget_bytes`. With 0, or
  with a smaller budget, it streams as before.
- **No policy in the library.** It gets bytes. It does not look at the memory of the machine, at limits of the
  process or at the environment. The host decides (`../../../context/DECISIONS.md`, "Backed solves keep the matrix
  in memory when it fits").
- **The size is known before anything is read.** `residentDecodedBytes()` is, per planned block, its slices plus
  one offsets and its stored entries (at least one) indices and values, at the decoded widths
  (`decoded_index_dtype`, `decoded_value_dtype`): 12 bytes per stored entry for float64 values with int32
  indices, 8 for float32 values without a transform. The sum saturates.
- **One block object per planned block.** In a resident-capable operator a planned block that is decoded is kept
  in a `backed::DecodedBlock` of its own (`BlockStream::kept`, one slot per block of the plan). Its buffers are
  allocated for exactly that block: an array that is decoded in place is read into a buffer of its size, which
  the block takes over; the raw buffers of the other arrays are scratch and are freed when every block is kept
  with its values. `residentBytes()` is the sum of the buffers of the kept blocks and equals
  `residentDecodedBytes()` once the store is complete, also for a block that lost duplicates (it keeps the buffers
  of the stored entries). A later request for a kept block returns it: no guarded section, no read, no decode.
- **Kept as decoded.** Values carry the lazy transform, which therefore runs once per solve. A block that is not
  canonical in the file is kept canonical.
- **The same passes.** A pass over kept blocks is the pass of streaming: the same kernel calls on the same blocks
  in the same order, and one `cancellation_point()` per block. Results are bitwise equal by construction.
- **Blocks are kept one by one.** A pass that ends early (an exception of a visitor, `Cancelled`, a block that
  fails its index checks) leaves the blocks it has decoded, and the next pass reads only the others. A block
  whose read or decode throws is not kept.
- **Pattern first, values later.** A block that is first requested with `BlockContent::Indices` is read without
  `data` and kept as a pattern. It serves later pattern requests. The first request for its values reads and
  decodes the block again, with values, and the new block replaces the pattern. A kept block with values serves
  both kinds of request. Pattern and values are not kept as two objects: canonicalization needs both arrays of a
  block. The library itself makes no pattern-only pass since 2026-12-31 (the specificity needs the values for its
  shift); the option stays for visitors that need only the structure.
- **A failed allocation ends resident mode, not the pass.** `load_block_` catches `std::bad_alloc` from the
  allocation, the read and the decode of a block that was to be kept. It frees the store, clears the
  resident-capable state for the rest of the operator's life, and loads the same block through the streaming
  buffers. The block had not reached its consumer, so the pass sees every block once.
- **Requests that are not planned blocks** go through the streaming buffers, which next to a store grow with the
  requests instead of being sized for the largest block: every column of a CSC
  take, and the steps of a CSR take whose block is not kept ("Column takes scan, read and scatter").
- **Lifetime.** `close()` frees the store. `residentCapable()` is false and `residentBytes()` is 0 for a closed or
  moved-from operator; `residentDecodedBytes()` stays. A move takes the store along.
- **Profile.** `BlockProfile` gained `blocks_from_store` and the state of the store (`resident_capable`,
  `resident_blocks`, `resident_value_blocks`, `resident_bytes`, `resident_decoded_bytes`).
- **Huge pages for large buffers.** `reserve_buffer` (`src/io/backed_h5ad/block_decode.hpp`) marks a block buffer
  of 4 MiB or more with `madvise(MADV_HUGEPAGE)` on Linux. The decode and both read paths allocate through it.
- **The dense operator has no store.** `createBackedOperator` ignores the budget for a dense matrix. Its rework
  (P8.13) was left out on 2026-12-30: dense backed input is rare (`../../../context/DECISIONS.md`, "Dense backed
  matrices stay slow").

**Rationale:**

- A streamed pass is limited by the serial HDF5 read (93% of a pass at 48 threads), and a solve makes 12 to 40
  passes. Kept blocks turn every pass but the first into the in-memory product. One `S' X` of 1 / 8 / 40 columns
  at 48 threads (Xeon 8581C, median of 3 runs) takes 0.012 / 0.015 / 0.039 s over 65M nonzeros and 0.10 / 0.13 /
  0.31 s over 519M, against 0.23-0.26 s and 1.65-1.96 s streamed, and 0.014 / 0.015 / 0.039 s and 0.13 / 0.14 /
  0.33 s for the kernel on the whole matrix in memory. The pass that fills the store takes 0.36-0.39 s and
  2.7-3.0 s.
- One object per block, each with its own buffers, keeps a partial store valid without bookkeeping, lets a block
  be replaced alone, and frees the memory block by block. The cost is about 0.3 kB per block outside
  `residentBytes()` (the object and three allocations; measured with 200,000 blocks of 3 entries), which matters
  only for blocks of a few entries.
- Exact buffers make `residentBytes()` the memory the store really holds. Sized like the streaming buffers, for
  the largest block, a store would hold up to the largest block times the number of blocks.
- A store is all new memory, and the first write to a page is a fault. Reading 6.2 GB into 4 KiB pages took
  3.9-4.0 s (1.5 million faults) against 2.6-3.2 s with huge pages and 1.5-1.6 s into the reused streaming
  buffers; at 0.8 GB 0.51-0.56, 0.36-0.39 and 0.22 s. The remaining difference is the kernel zeroing the pages.
  The hint changes no value and no size, and does nothing where the system gives huge pages always or never.

**Effect:** T0. Nothing changes without a budget. R is not affected (it builds without HDF5).

**Related:** `tests/test_backed_resident.cpp` (budget boundary, fill, bytes held, later passes without an HDF5
section, the bits of streaming, pattern before values, partial stores after an exception, a cancellation and a
failing block, close and moves, every aligned allocation of a filling pass failing in turn);
`docs/backed_io_chunking_api.md` ("Resident mode").

### Fused normal product and side products

**Decision:**

- **Two virtuals of `MatrixOperator`,** both `false` by default and forwarded by `RightFilteredOperator` and
  `SideProductOperator`:
  - `virtual bool normal_matmat_is_fused() const`: `normal_matmat` is a single pass over the data. An operator
    decides it from what it is (its storage format, its shape and its options), never from what it holds in
    memory, because `svdHalko` chooses its variant by it.
  - `virtual bool reads_storage_per_pass() const`: every product is a pass over storage outside memory. Together
    with `!products_use_blas()` it tells a caller that products may be merged into one block.
- **`BackedSparseMatrixOperator::normal_matmat`** is one pass for a CSR file with at least as many rows as
  columns, unless `fuse_normal` is off. Per block it
  makes the two kernel calls that `matmat` and `rmatmat` make on that block: `spmm_block` in the same format,
  which writes the block's rows of `Y` by row (`BlockOutput{rows, k, 1}`), and `spmm_block` across formats,
  which reads those rows and adds `S_blk' Y_blk` to an output stored by row. Both outputs are transposed once at
  the end. `Y` and `Z` have the bits of `matmat(P, Y)` followed by `rmatmat(Y, Z)`, for every block size, thread
  count and transform and with or without a resident store; `Y` and `Z` may be `P`. `reads_storage_per_pass()` is
  `true`.
- **The rule** (2026-12-29): `normal_matmat_is_fused()` is `fuse_normal && isCSR() && rows() >= cols()`, also
  after `close()`. Nothing else enters: not the resident store or its budget, the block size or the thread count.
  - A CSC file cannot fuse: a row of `Y` is complete only after its last block of columns.
  - A CSR file with fewer rows than columns does not fuse. It could compute the product in one pass with the
    same bits, but Halko's fused variant would then be another approximation than the unfused one (below), and
    what the operator reports is what it does: its `normal_matmat` is the default of the base class.
  - rows == columns fuses: the unfused variant sketches `A * Omega` for rows >= columns
    (`transposed = !fused_power && m < n` in `halko_driver.hpp`), as the fused one does.
- **`fuse_normal`** is a parameter of the constructor and of `createBackedOperator`. Its default is
  `backed::kFuseNormalDefault` (`io/backed_h5ad/backed_options.hpp`), which is `true` (it was `false` until the
  decision of 2026-12-29). `false` turns the fused pass off for every file; `true` cannot force it for a wide or
  a CSC file. The dense operator ignores the option and reports `false` for both virtuals.
- **`svdHalko(const MatrixOperator&, ...)`** sets `HalkoOptions::fused_power` from
  `A.normal_matmat_is_fused()`: `iters + 1` normal products instead of `2 * (iters + 1)` products. In-memory
  operators report `false`, so the `arma::mat` and `arma::sp_mat` overloads do what they did. The fused variant
  sketches `A * Omega` for every shape, the other one the smaller side; `n_matvec` counts the same products. The
  driver does not look at the shape: an operator of another kind that reports a fused pass for rows < columns
  gets the fused variant there.
- **`SideProductOperator`** (`decomposition/side_product_operator.hpp`) wraps an operator `S` and side columns
  `R` (n x s):
  - the first `matmat(X, Y)` computes `S [X, R]` in one call of `S`, returns the first columns and keeps `S R`;
  - the first `normal_matmat(P, Y, Z)`, if it comes first, does the same with `[P, R]`: one
    `S.normal_matmat([P, R])` whose `Z` loses the side columns when `S` is fused, else the wrapper's `matmat`
    followed by `S.rmatmat(Y, Z)`;
  - later calls, `rmatmat` and `rmatmat_indicator` are the calls of `S`;
  - `side()` returns `S R` and computes it if no forward product was made; `take_side()` moves it out;
  - an optional callback gets `S R` once, right after the product that made it. It may throw, and `side()` stays
    valid.
- **`reduceKernel_Operator` and `orthogonalize` use it** when `SideProductOperator::applies_to(S)`, which is
  `S.reads_storage_per_pass() && !S.products_use_blas()`. The kernel makes one pass for the gene means and then solves with `R = [a1, 1]`; a
  correction solves with `R = [Z, C_prior w]` and checks the stored history in the callback, which throws the
  same `std::invalid_argument` as before, now from inside the solve. If the solve throws, `orthogonalize` ends
  its progress line first. For every other operator both functions make the separate product and the same calls
  as before. `reduceKernelFromSVD_Operator` and a correction of rank 0 make no solve and are unchanged.

**Rationale:** a pass over a streamed file is limited by its serial read, and a solve makes 12 to 70 of them.
The sparse kernels accumulate every output element on its own, so a column has the same bits whatever the width
of the block: a setup product can ride on the first product of the solve, and the two products of a normal
product can share a block while it is decoded. BLAS gives no such promise, hence the two conditions.

The rule of the fused pass follows from the two variants of Halko. For rows >= columns both sketch the columns
and apply the same polynomial of the matrix to the same sketch: fused and unfused results agree up to rounding
(200,000 x 31,728: 1.6e-14 in the singular values, 1.7e-12 in the sines of the singular subspaces). For rows <
columns the unfused variant sketches the rows, and each variant is more accurate on the side it does not sketch:
on 25,000 x 31,728 the fused singular values are as accurate, the leading 20 row-side vectors 1.5 to 1.7 times
less accurate and the column-side ones 0.56 to 0.67 times. The evidence gate of P8.10 therefore did not pass as
written for that shape, and the first version of this entry left the option off. The user's reasoning (in
practice there are more cells than genes; a dataset with fewer cells than genes is small and almost certainly in
memory) then led to the rule: the fused pass is on by default where it changes only the last digits, and never
runs elsewhere.
Measurements, the gate and the decision are in `../../../context/DECISIONS.md`, "Side products ride on the solve;
the fused Halko pass on CSR files with cells >= genes".

**Effect:**

- Side products: T0. A kernel reduction and a correction on a backed sparse operator read the file once less.
- The fused pass (T3, approved): Halko on a backed CSR file with rows >= columns makes 6 passes for a solve and 7
  for a kernel reduction or a correction with its setup pass (12 and 13 otherwise), and its results change in
  their last digits (T1 against the unfused ones). CSR files with fewer rows than columns, CSC files, dense
  files, every Lanczos result and every in-memory result are bitwise unchanged; with `fuse_normal = false`
  everything is.
- A CSR and a CSC file of one matrix with rows >= columns now give Halko results that differ by rounding.
- R is not affected: it builds without HDF5, in-memory operators make the same calls, and the field-returning
  functions are unchanged.

**Related:** `tests/test_decomp_utils.cpp` (`SideProductOperator`; `svdHalko` follows the operator, also through
the wrappers), `tests/test_kernel_correction.cpp` (kernel and corrections with side products: same bits, pass
counts, the history check from inside the solve), `tests/test_backed_resident.cpp` (the fused product of the
backed operator; the rule by format, shape and option for tall, square and wide files, its independence of the
store, the blocks and the threads, and `svdHalko` on them), `tests/probe_operator.hpp`; `docs/backed_io_chunking_api.md` ("Fused normal product and side
products").

### Read-ahead of the next block

**Decision (2026-12-30):**

- **`prefetch`** is a parameter of `BackedSparseMatrixOperator` and `createBackedOperator`, the last one, on by default
  (`backed::kPrefetchDefault`). `for_each_block_` then overlaps the read of block `i+1` with the decode and the
  visitor of block `i`. Column takes and the dense operator do not read ahead.
- **`ReadAhead`** (`src/io/backed_h5ad/read_ahead.hpp`, no HDF5) runs one job at a time on a thread of its own. It is a
  local of the pass: the first job creates the thread and the destructor joins it, so `close()`, a move and the
  destructor of the operator need no rule. One thread per pass instead of one per operator costs a thread start per
  pass, which the 1 MiB minimum of a block makes negligible.
- **Buffers change hands.** The read fills `BlockStream::ahead`, which changes places with the raw block of the pass
  when its block is due. The calling thread allocates it, so a failed allocation never crosses threads: a block
  whose buffer cannot be had is read when it is due. A read that fills the store uses buffers of exactly its size;
  if the store is dropped, the read in flight is waited for and dropped first.
- **The team** follows `prefetch_plan_()`: unchanged next to a spare CPU, one thread less in `execution_policy()` when
  it would run on every CPU, and no read-ahead for a full team if the threads or the CPUs are fewer than
  `kPrefetchMinFullTeam`, or with a store. A pass
  of a reduced team goes on reading ahead only at a work share of `kPrefetchMinWorkShare`. That test uses the
  clock: it decides when a block is read, never a result.
- **`OMP_PROC_BIND`.** A new thread inherits the CPU of the thread that starts it, which is bound to one place then.
  The I/O thread sets its affinity to all OpenMP places (Linux).

**Rationale, measurements, known edges:** `../../../context/DECISIONS.md`, "Passes over a backed sparse file read the
next block ahead".

**Effect:** T0. R is not affected (it builds without HDF5).

**Related:** `tests/test_read_ahead.cpp` (the hand-over; also under ThreadSanitizer), `tests/test_backed_resident.cpp`
(every check of the store runs with and without prefetch; the plan and the team); `docs/backed_io_chunking_api.md`
("Prefetch").

### Column takes scan, read and scatter

**Decision (2026-12-30):**

- **One path for both outputs.** `takeColumnsDense` and `takeColumnsSparse` of a CSR file share `take_columns_csr_`. It
  goes over the planned blocks, or over the distinct selected rows when at most 4,096 rows are selected. Each step
  is a scan of `indices` (`scan_rows_`), a read of the values found (`read_take_values_`) and a scatter, which is the
  only part that differs between dense and sparse output. The sparse take used to decode every block with its values.
- **Buffers.** The reads use the raw buffers of the block source, at the widths of the file. Values are converted to
  double and transformed for the selected entries only, on the team when there are many.
- **Blocks in memory** (the block buffers, the resident store) are scanned there. The sparse take of all or of more
  than 4,096 rows still fills a resident store; other takes keep a block only if they had to decode it because it is not
  canonical.
- **Fallback to the decode** for a step with a row that is not canonical. For sparse output also for an invalid
  index, so its error messages are those of the products; the dense take keeps its own message.
- **Point reads** for at most 5% of the read units of `data`, as before; and, new, for at most 50% of the chunks when a
  chunk is at most 1 MiB and there is at most one point per 256 values of the block.
- **Sparse results** are written straight into CSC arrays by a counting sort (`SparseEntries`).
- **CSC files** share `take_columns_csc_` for both outputs. It reads each requested column once, also if it is repeated.
- **Files:** the takes are in `src/io/backed_h5ad/backed_sparse_column_takes.cpp`; the private header `block_stream.hpp` holds the
  buffers of the block source that both files of the operator use.

**Rationale, measurements, known edges:** `../../../context/DECISIONS.md`, "Column takes read the indices, then only the
values they need".

**Effect:** T0. R is not affected (it builds without HDF5).

**Related:** `tests/test_backed_h5_layer.cpp`, `tests/test_backed_resident.cpp`; `docs/backed_io_chunking_api.md` ("Column
takes").

### Persisted transforms run on the team; writers report failed writes

**Decision (2026-12-31):** the building blocks are in the private header `src/io/backed_h5ad/persist_blocks.hpp`.

- **Value loops** of `h5ad::transform_matrix` go through `for_value_blocks`: one thread below 65,536 values, else the whole team
  (GNU OpenMP). No HDF5 call and no guard inside. Errors of the data set a flag and are thrown after the loop, so the message
  does not depend on the threads; a negative index is reported before one out of bounds.
- **Narrowing** to float32 happens there (`narrow_like_hdf5`), not in HDF5. It has HDF5's bits, which differ from a C cast just above
  `FLT_MAX`.
- **Batches** take 64 MB with all their buffers (less if the caller's limit is lower), in whole chunks. A compressed chunk larger than
  that gets a batch of its own up to the caller's limit: a batch that touches a part of it would decompress all of it.
- **Chunk cache.** Unfiltered datasets of a transform are read and written without one. A source dataset must be closed and reopened for
  that, since HDF5 keeps the cache of a dataset that is open. The output needs `H5D_FILL_TIME_NEVER`.
- **`WritebackPacer`** starts the writeback early on Linux and falls back to `fsync` where that is not supported. It limits dirty pages;
  it is not a durability guarantee.
- **`flush_and_fsync_file` throws when a write failed** and returns false only where `fsync` is not supported. All transfers use it.
- **No dataset is closed before the flush.** Closing a dataset writes its cached compressed chunks, and a destructor cannot
  report that this failed. Every writer keeps its datasets open until `finish_destination()` has flushed and synced the file, and
  `subset_matrix` (which `copy_matrix` calls) and `transform_matrix` close the file with `Handle::close`, which throws. (Found by
  the audit of P8: the transform closed `indices` early, and a failed write there was lost.)

**Rationale, measurements:** `../../../context/DECISIONS.md`, "Backed normalization uses the thread team, reads each value once and reports
failed writes".

**Effect:** T0. R is not affected (it builds without HDF5).

**Related:** `tests/test_persist_blocks.cpp`, which makes `fsync`, `sync_file_range` and single `pwrite` calls fail (Linux only).

---

### Readers tell the disk what they will read next (user, 2026-12-31)

**Decision:**

- **`ReadHints`** (`src/io/backed_h5ad/read_hints.hpp`) finds the byte ranges of rows or values in the file and asks the system for
  them with `posix_fadvise(WILLNEED)`, before HDF5 reads them. HDF5 still makes every read. No value, error or buffer changes.
- **Transfers** (subsets, copies, transforms) ask for the next batch before they read the current one. For subsets a window of
  `max_buffer_bytes` moves with the reads (`SpanHints`): a batch of scattered rows can touch most of a chunked file.
- **Compute operators** ask for each block right before it is read, on the thread that reads it. The dense operator does so per slab.
- **`MatrixReadAhead`** does it for a whole matrix, on a thread of its own, while other code (AnnData) loads it. The caller checks that the
  page cache has room.
- **The ranges are those that HDF5 reads:** whole chunks if they have filters or fit the chunk cache, and at least a sieve buffer of
  contiguous data (since HDF5 2.1 also of uncached chunks). A hint for less leaves the rest to a read that waits.
- **Requests of 128 kB.** Linux reads at most max(`read_ahead_kb`, `max_sectors_kb`) per call and drops the rest without an error.
- **Cached data costs almost nothing:** one `preadv2(RWF_NOWAIT)` of a byte per MB, and no request if it is in the page cache.
- **Chunk addresses** come from one `H5Dchunk_iter` per dataset, about 1 us per chunk, after 8 MB of it have been asked for.
  `H5Dget_chunk_info` walks through all chunks before the one it looks for.
- **No hints:** outside Linux; for chunked data with HDF5 before 1.10.10, 1.12.0 to 1.12.2; with a user block, another file driver, or more than
  4M chunks; where the file system refuses. The reads are then as before.

**Rationale:** HDF5 waits for every chunk. On a network disk that needs 0.8 ms per request, files that are not in the page cache were read at
0.1-0.3 of 1.3 GB/s. Reading the chunks without HDF5 would be faster still for uncompressed files, but it would be a second reader to
maintain, with filters and type conversions of its own.

**Limits:** point reads of `data` in column takes, and single columns or rows of a take below 8 MB in total, wait as before.

**Effect:** T0. Times: `plans/core_cleanup/linux_mkl/P9_LINUX_RESULTS.md` in actionet-python, Finding 1.

**Tests:** `tests/test_read_hints.cpp` compares the ranges with the stored bytes, and watches `posix_fadvise` and `pread`: every
transfer and reader asks for each byte before it is read.

### Transfers of H5AD matrices: one loop, stored bytes where possible (P9, 2026-12-31)

**Decision:**

- **One loop for every subset** (`matrix_subset.cpp`), for CSR, CSC and every selector. Per batch: read the selected
  slices once, in file order, with gaps of at most `gap_merge_bytes`; count what each block of values keeps; pack the
  blocks on the team in the order of the selection; write whole chunks. Half of `max_buffer_bytes` holds what is
  read, half what is packed.
- **`indices` keep their stored width in memory.** They are converted only where the output has another width or sign, and
  every converted index is checked: one that the output's type cannot hold is an error. Before 2026-12-31, unsigned indices
  above the output's largest value were stored as that value without one where the width stayed (`uint32` to `int32`).
- **Unfiltered datasets bypass HDF5's chunk cache.** Filtered ones keep room for at least one chunk, and slices in one
  chunk are read together, so that a batch decompresses it once.
- **`copy_matrix` moves stored chunks** without the filters if dtype, chunks and filters stay the same, and ranges of a
  contiguous dataset. Anything else is converted as before (64-bit indices that fit 32 bits, chunks above 32 MB, chunks that
  were never written, scale-offset filters: `H5Dcreate2` sets their parameters from the copy's fill value, which is not the
  source's). `structure_path` shares the `indices` of a matrix that is already in the destination.
- **Outputs keep the extendability of their sources** (user, 2026-12-31). Every dataset of a subset, copy or transform
  (`data`, `indices`, `indptr`, a dense matrix) has no limit on the axes on which its source has none, as AnnData writes the
  arrays of sparse matrices (`maxshape=(None,)`), so `sparse_dataset(...).append` works on native outputs. Subsets of the
  minor axis write `data` and `indices` without a limit in any case. Values, dtypes, chunks, filters and the raw copies are
  unchanged; shared `indices` stay a hard link.
- **Pacing:** `WritebackPacer` everywhere; no `fsync` every 512 MB in the transfers. The final `fsync` stays.
- **Cancellation:** every transfer has a cancellation point before each read.
- **`filterStats`** of the sparse operator gives the row sums and the stored entries per row and column of a masked submatrix in
  one pass. It reports files with duplicate indices instead of counting merged entries.

**Rationale:**

- Column subsets spent their time on per-value buffer checks on one thread, and shuffled rows on the chunk cache, which loads a
  whole chunk for each row. At 200k cells (macOS, 14 threads): columns 6.1 -> 0.9 s, shuffled rows 5.4 -> 1.8 s, ordered rows
  1.5 -> 0.8 s, a copy 2.6 -> 1.0 s; a copy of a gzip matrix takes no time for compression. All stored values, dtypes, chunks and
  filters are unchanged.
- Reading the whole selection in file order would need random writes or the whole output in memory. Shuffled rows therefore stay about
  twice as slow as ordered ones.

**Limits:** a negative index in a slice that is not selected is no longer an error. A filter without a decoder is still rejected for raw
copies.

**Files:** `src/io/backed_h5ad/`: `h5ad_matrix_io.cpp` (public functions), `matrix_open.cpp`, `transfer_parts.cpp`, `matrix_subset.cpp`,
`matrix_copy.cpp`, `matrix_transform.cpp`, and the private header `matrix_io_parts.hpp`. Tests: `test_h5ad_matrix_io.cpp`; stored bits:
`tests/backed/reference_rewrites.py` in actionet-python.

---

## Third-party code

### Vendored files equal upstream plus listed patches (2026-12-28)

**Decision:**

- Third-party code stays committed in `include/extern` and `src/extern`. `vendor/vendored.toml` records the version,
  source, license, users and upstream hash of each library.
- Local changes are patch files in `vendor/patches/`, each with its reason and upstream status. No other edits.
  `vendor/vendor.py check` enforces this offline, and CI runs it.
- `vendor/vendor.py update <library>` installs the recorded version and applies the patches. It stops if one no longer
  applies.
- hnswlib is at 0.9.0 with three patches: a lock around the level generator, the entry point read under its lock, and
  bounds on the x86 prefetches.
- StatsLib and gcem are removed: nothing used them. uwot and pcg went with phase PL (2027-01-01). fastapprox went with P8 (2026-12-29), when the
  backed operators moved to the exact `log1p`.
- Third-party code that first-party files reimplement, without its files, is listed under `[notices]` in
  `vendor/vendored.toml` with its notice in `vendor/notices/`. `vendor.py check` verifies that the notice exists and that
  every file using the code names it. fastapprox is the one entry: `src/network/_hnsw_jensen_shannon.hpp` uses its
  `fasterlog2` formula.

**Rationale:**

- R, HPC and offline builds need the files in the repository, already patched. Patching at build time or a fork of hnswlib
  would complicate them.
- hnswlib 0.10.0-rc.2 fixes none of the three problems. It mainly adds an API without exceptions. It also makes the label
  store safe when misaligned, which `build_network` already avoids by padding. Revisit it when it is released.
- Without the patches, the sanitizers report a data race (patch 1) and an out-of-bounds read on x86 (patch 3) with
  `tests/test_hnsw_insert.cpp`. Patch 2 was found by reading the code.

**Effect:** T0 for hnswlib 0.8.0 to 0.9.0, aarand to 1.1.0 and Armadillo 15.2.3 to 15.8.1. R uses RcppArmadillo's Armadillo.

---

## Change management

### Backward compatibility

**Decision:**

- Breaking changes are allowed if justified.
- Such changes must substantially improve:
  - Performance
  - Resource usage
  - User ease-of-use
  - Reproducibility

### Agent behavior

**Decision:**

- LLM/coding agents should not re-litigate decisions recorded in this document
- Deviations require explicit human approval

---
