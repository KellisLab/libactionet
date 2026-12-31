# libactionet

libactionet is the C++ backend for ACTIONet, providing high-performance kernels for graph-based dimensionality reduction, decomposition, and annotation. It is used by both the Python (`actionet-python`) and R (`actionet-r`) frontends.

## Architecture
libactionet uses native [Armadillo](http://arma.sourceforge.net/) sparse matrix operations for all sparse-dense computations, providing:
- **Thread-safe parallelism**: No shared context issues, scales efficiently to 30+ threads
- **Large matrix support**: Handles matrices with >2³¹ non-zero elements (tested with 5B+ nnz)
- **Memory efficiency**: ~50% lower peak memory vs. previous CHOLMOD-based implementation
- **Simplified dependencies**: No external SuiteSparse/CHOLMOD requirement

For large sparse matrix SVD, clean-room Thick-Restart Block Lanczos (`svdLanczos`, `ALG_LANCZOS`) provides a 64-bit-clean iterative path on the parallel sparse kernels (Armadillo is force-configured with `ARMA_64BIT_WORD`, so `arma::sp_mat` and `SparseMatrixOperator` handle matrices with >2³¹ non-zero elements natively).

HDF5-backed (out-of-core) operators allow SVD, kernel reduction, specificity, and annotation on datasets that exceed available memory, reading from `.h5ad` files via chunked I/O.

## System Requirements
- macOS 11+ (arm64 or x86_64) or Linux (manylinux2014+ / glibc ≥ 2.17 on x86_64).
- CMake ≥ 3.19.
- C++17 compiler:
  - macOS: Apple Clang or LLVM Clang; supports Accelerate by default.
  - Linux: GCC or Clang; manylinux-compatible flags are used by default.
- BLAS/LAPACK:
  - MKL preferred when available; otherwise generic/system BLAS (can be OpenBLAS/Accelerate/etc.).
- HDF5 (C library, required):
  - System or conda HDF5 is detected via `find_package(HDF5)`.
- OpenMP runtime (required):
  - GNU (`libgomp`) is the default on non-Apple.
  - Apple builds use Homebrew `libomp` if available.
  - INTEL runtime can be requested explicitly.

## Repository Layout

```
include/             Public C++ headers (API surface consumed by bindings)
  action/            Archetypal analysis (AA, SPA, simplex regression, kernel reduction)
  annotation/        Feature specificity and marker statistics
  decomposition/     SVD algorithms, matrix operators, batch orthogonalization
  io/backed_h5ad/    HDF5-backed out-of-core matrix operators
  network/           Network construction (HNSW kNN), diffusion, measures
  tools/             Matrix transforms, aggregation, autocorrelation, enrichment, MWM, XICOR
  visualization/     UMAP/layout optimization, node coloring
  utils_internal/    Internal helpers (not part of public API)
  extern/            Third-party headers (change them only through vendor/)
src/                 Core implementations (mirrors include/ structure)
  extern/            Third-party source files
vendor/              Catalog, patches, notices and check of the third-party code
cmake/               CMake modules (Apple, BLAS, OpenMP, R configuration)
docs/                Algorithm and API documentation
context/             Agent context and project decision records
tests/               Optional C++ regression tests (build with -DLIBACTIONET_BUILD_TESTS=ON)
_EXCLUDE/            Deprecated/archived code (not compiled)
```

## Build Configuration (CMake)
Key CMake options (with defaults):
- `BLA_VENDOR` (`All`): BLAS/LAPACK vendor. If unset and MKL is detected, it defaults to `Intel10_64lp` (non-R builds).
- `MKL_THREADING` (unset): When set to `GNU|INTEL|SEQUENTIAL` and MKL libs are found, libactionet links explicitly to the chosen threading variant (`mkl_gnu_thread`, `mkl_intel_thread`, or `mkl_sequential`) along with `mkl_intel_lp64` and `mkl_core`. This prevents accidental linkage to `mkl_intel_thread` when GNU OMP is desired.
- `LIBACTIONET_OPENMP_RUNTIME` (`AUTO`): `AUTO|GNU|INTEL|LLVM`. AUTO selects INTEL when MKL and `libiomp5` are found or with Intel compilers, LLVM with Clang, and GNU otherwise. Clang with GNU is rejected at configure time. R builds ignore this and use R's OpenMP flags.
- `LIBACTIONET_OPENMP_CXXFLAGS` / `LIBACTIONET_OPENMP_LDFLAGS` (empty): Used by the R build to pass `SHLIB_OPENMP_*` flags into the static library build.
- `LIBACTIONET_BUILD_R` (`OFF`): Enable R integration mode (set by the R wrapper).
- `TARGET_ARCHITECTURE` (macOS/R builds): Set by the R configure script to match R's target arch; used for Apple-specific paths.
- `CMAKE_INTERPROCEDURAL_OPTIMIZATION` (`OFF`): Enable LTO/IPO in standalone builds if your toolchain supports it. The Python build ignores it and uses `ACTIONET_ENABLE_LTO` (default ON, `_core` only) and `ACTIONET_ENABLE_LIBRARY_LTO` (default OFF).

OpenMP behavior:
- Non-R builds: `AUTO` ⇒ INTEL (MKL with `libiomp5`, or Intel compilers), LLVM (Clang) or GNU. `GNU` searches `libgomp`, `INTEL` searches `libiomp5` and `LLVM` searches `libomp` (also next to Clang and in `/usr/lib/llvm-*/lib`); when the selected runtime is not found, `find_package(OpenMP)` is the fallback. The build fails if no OpenMP runtime is found, or if an explicitly selected runtime is replaced by another one in the fallback (set `OPENMP_GOMP_LIBRARY`, `OPENMP_IOMP5_LIBRARY` or `OPENMP_OMP_LIBRARY` to the library's path).
- Clang's OpenMP code calls `__kmpc_*` entry points that `libgomp` lacks, so Clang with `GNU` fails at configure time. The compiler's `-fopenmp` link flag, which adds its own runtime, is used only when that runtime is the selected one, so GCC with `LLVM` links `libomp` alone (`libomp` also provides GCC's `GOMP_*` entry points).
- R builds: The R package passes `SHLIB_OPENMP_*` into these cache vars. If empty, standard OpenMP detection is attempted; the build fails if OpenMP cannot be found.
- The resolved runtime is exported as `ACTIONET_OPENMP_RUNTIME_GNU|INTEL|LLVM`. GCC with `libiomp5` is supported through its GOMP compatibility layer; Clang calls `libiomp5` directly.
- MKL mixing: with `mkl_rt` (`BLA_VENDOR=Intel10_64_dyn`), the Python extension selects the matching MKL threading layer (GNU for libgomp, INTEL for libiomp5/libomp) and the LP64 interface at import, unless `MKL_THREADING_LAYER` / `MKL_INTERFACE_LAYER` are set. Explicit link lines must use the matching `mkl_gnu_thread` / `mkl_intel_thread` (`MKL_THREADING`); configure warns on a mismatch and when the BLAS/LAPACK libraries bring a second OpenMP runtime.

BLAS behavior:
- MKL is preferred when detectable (`MKLROOT`, `libmkl_rt`). With `MKL_THREADING` set, an explicit MKL link line is used to avoid unintended `mkl_intel_thread`.
- Apple: Accelerate is supported and detected.
- Generic/system BLAS is used otherwise; `cblas.h` is searched in common system/conda/Homebrew paths.
- ILP64 (64-bit integer) BLAS/LAPACK is rejected at configure time: Armadillo is built without `ARMA_BLAS_LONG_LONG`.

## Building Standalone (C++)
```bash
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..    # add -DBLA_VENDOR=Intel10_64lp -DMKL_THREADING=GNU if desired
cmake --build . -j$(nproc)
```

## Regression Tests (optional)
```bash
mkdir -p build_tests && cd build_tests
cmake -DCMAKE_BUILD_TYPE=Release -DLIBACTIONET_BUILD_TESTS=ON ..
cmake --build . -j$(nproc)
ctest --output-on-failure    # or run a single binary, e.g. ./tests/test_xicor_enrichment
```
Tests:
- `xicor_enrichment`: `tools/xicor` and `tools/enrichment` (golden values against R's `XICOR::xicor` asymptotic path).
- `index_overflow`: 64-bit index arithmetic in the ACTION solvers, the inline dense kernels and the Lanczos workspace guard.
- `svd_lanczos`: clean-room Thick-Restart Block Golub-Kahan-Lanczos SVD accuracy, edge cases, per-column DGKS, thread-count determinism, and cancellation.
- `kernel_correction`: kernel reduction and batch/basal corrections against a dense SVD, and the low-rank update kept for R.
- `action_decomp`: `decompACTION` k-range and its limits, block offsets, results independent of loop order and thread count, and the AA job interface.
- `action_post`: pruning and merging on degenerate archetypes, empty results, and both `collectArchetypes` overloads.
- `active_set`: the active-set solvers and simplex regression with reused workspaces.
- `graph_diagonal_fill`: diagonal handling in `normalizeGraph` and `runLPA` on graphs with isolated nodes.
- `hnsw_insert`: parallel insertion into the vendored hnswlib index.
- `jsd_distance`: every SIMD version of the Jensen-Shannon distance against the formula in double precision.
- `neighbor_graph`: assembly of the network from neighbor lists, bitwise against a serial reference.
- `parallel_safe`: exceptions and cancellation in OpenMP loops.
- `views`: zero-copy views and conversions of dense and sparse buffers.
- `decomp_utils`: portable sketch RNG, orthonormalization, sign orientation, the Halko driver, and side products on a solve (`SideProductOperator`).
- `sparse_kernels`, `dense_kernels`: the shared product kernels against Armadillo, block by block and for every thread count.
- `block_planner`: how a backed sparse matrix is split into blocks.

Only with `LIBACTIONET_ENABLE_HDF5=ON`:
- `h5ad_matrix_io`: h5ad matrix I/O and backed operators, including reads of a file that another handle already holds open.
- `backed_h5_layer`: guarded HDF5 sections and the outer lock, the private readers, one file open per operator, and the block visitor.
- `block_decode`: decode of one block: stored types, transforms, non-canonical rows and invalid indices.
- `read_ahead`: the thread that reads the next block of a pass.
- `backed_resident`: blocks kept in memory, the fused normal product, and read-ahead by the operator.
- `read_hints`: the byte ranges that readers ask the disk for ahead of HDF5, against the stored bytes, and that every reader asks before it reads (Linux).
- `persist_blocks`: the writers of persisted matrices, and failed writes (the failures are simulated on Linux only).

## R Package Build Notes
- The R wrapper's `configure` script passes R's `SHLIB_OPENMP_*` into `LIBACTIONET_OPENMP_*`. If R reports no OpenMP flags, standard OpenMP detection is attempted; the build will fail if no OpenMP runtime is found.
- BLAS/LAPACK come from R (`R CMD config BLAS_LIBS/LAPACK_LIBS`) unless the user overrides `BLA_VENDOR`.
- On macOS, Accelerate is the default via R; OpenMP requires an OpenMP-enabled R toolchain (e.g., LLVM + libomp).
- HDF5-backed operators are excluded from R builds (R does not support >2^31 element matrices).

## Python Package Build Notes
- `actionet-python` includes libactionet as a submodule and is automatically installed.
- A typical install with custom build options:
  ```bash
  pip install .                        # defaults
  # or, to force MKL GNU threading:
  pip install . -C cmake.define.MKL_THREADING=GNU
  # or to switch OpenMP runtime:
  pip install . -C cmake.define.LIBACTIONET_OPENMP_RUNTIME=INTEL
  # CPU-specific build (when portability is not required), from the actionet-python root:
  ./install_optimized.sh --native
  # also apply LTO to the static library (LTO of _core is on by default):
  pip install . -C cmake.define.ACTIONET_ENABLE_LIBRARY_LTO=ON
  ```
  See "Optimized Builds" in the actionet-python README for the flags `install_optimized.sh` sets.

## Conda Environments
- If MKL is present, it will be preferred. To avoid `libiomp5` when using GNU OpenMP, link `mkl_rt` (the extension selects the GNU layer at import) or set `MKL_THREADING=GNU` so the link line uses `mkl_gnu_thread`.
- Ensure `mkl-include` is installed if building against MKL.

## Troubleshooting
- Mixed OpenMP runtimes (GNU vs Intel) can cause crashes in rare cases.
  - Align runtimes: use `MKL_THREADING=GNU` or `LIBACTIONET_OPENMP_RUNTIME=INTEL` consistently.
- Missing `cblas.h`: install BLAS dev headers (MKL, OpenBLAS, Accelerate SDK), if not in standard paths.
- HDF5 not found: install `hdf5` dev package (system, conda, or Homebrew). CMake requires the C component.

## Public API (C++)
All public symbols are exposed under the `actionet` namespace via `include/libactionet.hpp`.

- **Decomposition / SVD**: `runSVD`, `runSVD_InMemory`, `runSVD_Operator`, `svdLanczos`, `svdHalko`, `perturbedSVD`,
  plus result structs (`SVDResult`, `SVDDiagnostics`, `PerturbedSVDResult`), shared `CpuOperatorBackend` (`svd_backend.hpp`), backend-templated drivers (`lanczos_driver.hpp`, `halko_driver.hpp`), and the block-only `MatrixOperator` interface (`DenseMatrixOperator`, `SparseMatrixOperator`, `RightFilteredOperator`)
- **Batch orthogonalization**: `orthogonalize` (SVD of the corrected matrix), with `MatrixOperator::rmatmat_indicator` for batch labels; `orthogonalizeBatchEffect`, `orthogonalizeBasal` (low-rank update, used by R)
- **Kernel reduction**: `reduceKernel`, `reduceKernel_Operator`, `reduceKernelFromSVD_Operator`, `applyKernelPostSVD`, plus `KernelReductionResult`
- **ACTION decomposition**: `runACTION`, `decompACTION`, `collectArchetypes`, `mergeArchetypes`, `runAA`, `runSPA`, `runSimplexRegression`
- **Backed I/O**: `createBackedOperator` (auto-detects sparse/dense from HDF5), `BackedSparseMatrixOperator`, `BackedDenseMatrixOperator`
- **Network**: `buildNetwork`, `computeNetworkDiffusion`, `runLPA`, `computeCoreness`, `computeArchetypeCentrality`
- **Annotation / specificity**: `computeFeatureSpecificity`, `computeFeatureStats`, `computeFeatureStatsVision`, `computeFeatureStatsVisionFromStats` (with backed-operator overloads)
- **Visualization**: `layoutNetwork`, `computeNodeColors`
- **Tools**: `normalizeMatrix`, `scaleMatrix`, `normalizeGraph`, `normalize_scores`, `computeGroupedSums/Means/Vars`, `autocorrelation_Moran/Moran_parametric/Geary`, `assess_enrichment`, `computeGraphLabelEnrichment`, `MWM_hungarian`, `MWM_rank1`, `xicor`, `XICOR`, `fitGuidesSharedVarianceGMM`, `deriveGuideThresholdsQuantile`, `deriveGuideThresholdsEqualDensity`, `deriveGuideThresholdsValley`, `sweepGuideThresholdsQuantile`, `applyGuideThresholds`

Guide-calling API details: `docs/guide_calling_api.md`

## License
MIT License. See [LICENSE](LICENSE).
