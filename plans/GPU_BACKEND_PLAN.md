# NVIDIA GPU Backend for `libactionet` (v2 roadmap)

Status: active roadmap, reviewed 2026-07-12.

This document supersedes the earlier PRIMME-centered GPU roadmap. That older
plan was too implementation-specific and now contradicts the current SVD
strategy. This version records only durable goals, constraints, and design
direction. Concrete implementation details should live in focused spike notes
or implementation plans once they have been validated on real hardware.

## Background

A previous GPU attempt targeted cuBLAS-backed PRIMME SVD. It compiled and
passed basic runtime probes, but failed immediately on real GPU hardware. The
failure was structural: the wrapper design did not satisfy the device-memory
contract expected by PRIMME's GPU entry points.

The lesson is not merely "fix PRIMME." The larger lesson is that GPU support
must be designed around explicit CPU/device ownership, streaming boundaries,
fallback behavior, and hardware validation from the start.

PRIMME is no longer the intended GPU foundation.

## Primary Goals

- Add NVIDIA GPU acceleration without changing CPU behavior by default.
- Treat disk-backed data as a first-class GPU target from the beginning.
- Use one coherent SVD strategy across in-memory and backed data rather than
  adding a separate method for every storage/backend combination.
- Preserve realistic 64-bit sparse CPU support without relying on PRIMME.
- Keep the build usable in HPC-style conda environments without containers.
- Keep macOS and CPU-only Linux builds clean when GPU support is disabled.
- Prefer CUDA toolkit primitives and minimal dependencies unless a higher-level
  library clearly pays for its build and portability cost.

## Platform Constraints

These constraints are part of the current implementation contract:

- Linux x86_64 with NVIDIA GPUs is the production/runtime target.
- Linux x86_64 without a GPU must build and behave like the CPU-only baseline.
- Windows 11 + WSL2 with an NVIDIA GPU is the required developer test
  environment for GPU branches.
- macOS remains CPU-only and is the primary non-CUDA regression target.
- Native Windows is out of scope.
- CUDA 12.2 is the minimum CUDA toolkit target. Do not add a CUDA 11.x fallback.
- Supported GPUs are SM 8.0 (Ampere) or newer.
- Default CUDA architecture lists should cover Ampere, Ada, and Hopper
  (`80;86;89;90`) unless a build intentionally narrows the list for a specific
  deployment. Such narrowing does not lower the supported hardware floor.
- GPU support is optional at build time and disabled by default.
- R-facing GPU support is deferred; Python is the first supported front-end.

CUDA versions newer than 12.2 may be used by developers, but they are not a
project recommendation or support floor until validated on the target
Linux/WSL2 hardware and recorded here.

## Runtime Contract

GPU-capable entry points should expose a small backend policy:

- requested backend: automatic, CPU, or CUDA.
- device selection: CUDA device ordinal when relevant.
- fallback policy: whether unavailable or failed GPU execution may fall back
  to CPU.

The exact C++ names and wrapper details may change, but the contract should
remain:

- CPU execution is the baseline and must remain available.
- Automatic mode may choose GPU only when build, runtime, device, and a real
  execution canary pass.
- Forced GPU mode should either run on GPU or fail clearly unless fallback is
  explicitly allowed.
- Results should record the resolved backend so benchmarks and user reports
  are auditable.

## SVD Direction

SVD is the first GPU target, but the GPU SVD design should not be limited to
in-memory matrices. Disk-backed SVD is a primary use case.

Current direction:

- Use Halko-style randomized SVD as the shared scalable SVD family.
- Keep in-memory and disk-backed inputs on the same algorithmic path wherever
  possible.
- Implement CPU/GPU differences at the matrix-product and data-streaming
  layer, not as separate public SVD methods.
- Do not use PRIMME as the GPU vehicle.
- Keep PRIMME and Feng out of the Python SVD surface. Their C++ code has been
  fully deleted and must not be reintroduced.

Open choices:

- The first production implementation should start from CUDA toolkit primitives
  and the package-native product/streaming boundary. RAFT/RAPIDS may be
  evaluated later as an optional spike or reference backend, but it is not a
  default dependency.
- How much of the backed-data transform pipeline should run on CPU versus GPU.

See the Python-front-end launchpad at
`../../../plans/GPU_BACKED_SVD_AGENT_LAUNCHPAD.md` for the current SVD discussion.

## Disk-backed GPU Principle

The existing CPU `MatrixOperator` interface is a useful CPU abstraction, but it
must not become the GPU performance boundary. A GPU-backed path should avoid
running CPU matrix products and then copying their results to the GPU.

Instead, disk-backed GPU support should be planned around an explicit streaming
boundary:

- HDF5-backed data is read in bounded chunks.
- Existing lazy-transform semantics are preserved.
- Chunks are transferred to device memory in a controlled way.
- Matrix products accumulate into GPU-resident sketch/workspace buffers when
  possible.
- The same high-level randomized SVD driver can use either CPU products or GPU
  products.

The precise chunk representation, buffering strategy, and transform placement
are implementation details to be decided by spikes and benchmarks.

## Seams Available After P3, P4, PI, and P8

The core-cleanup phases P3 (2026-12-07,
`../../../plans/core_cleanup/P3_shared_cpp_seams.md`), P4, PI (2026-12-28,
`../../../plans/core_cleanup/PI_irlb_cleanroom.md`) and P8 (2026-12-30,
`../../../plans/core_cleanup/P8_backed_compute_operators.md`) added CPU-side seams
that a CUDA backend can build on:

- `ExecutionPolicy::backend` (`include/core/execution_policy.hpp`) reserves
  the backend selection. Only `Backend::Cpu` exists; the CUDA value is added
  with the backend. Device selection and fallback policy (Runtime Contract
  above) are not in the policy yet.
- `include/core/execution_policy.hpp` and `include/core/views.hpp` have no
  Armadillo dependency, so CUDA translation units can include them.
  `DenseView` and `SparseView` describe host buffers (dtype, shape, strides,
  CSR/CSC index and value arrays) without owning them.
- `MatrixOperator` (`include/decomposition/matrix_operator.hpp`) is block-only
  (`matmat` / `rmatmat` pure virtual; `matvec` / `rmatvec` are non-virtual
  1-column wrappers), and `MatrixOperator::normal_matmat(P, Y, Z)` computes
  `Y = A P` and `Z = A^T Y` as the seam for fused passes: the unified Halko
  driver uses it (P4), and backed operators override it with one pass over the
  data (P8).
- `CpuOperatorBackend` (`include/decomposition/svd_backend.hpp`, PI) is the
  shared CPU backend for both `halko(backend, options)` (`halko_driver.hpp`,
  `ALG_HALKO`) and `lanczos(backend, options)` (`lanczos_driver.hpp`,
  `ALG_LANCZOS`). A CUDA backend for **Halko** implements the Backend concept
  documented at the top of `halko_driver.hpp`: block type, `A`, `At`, `AtA`,
  `engine`, `orthonormalize`, `unscale`, `expand`, `svd_projected`, and the
  `upload` / `download` transfers. Sketches are generated on the host
  (`randNorm`) and uploaded, so CPU and GPU results are comparable.
- The **Lanczos** driver is not ready for a device backend. It keeps its bases
  and blocks in `arma::mat`, reads and writes them directly, and calls the CPU
  kernels (`kernels::norm2`, `gemm_small`, ...) on them. Porting it means moving
  those steps behind the backend first. GPU v1 needs only Halko.
- **The streaming boundary for disk-backed sparse data** (P8, 2026-12-30). A CUDA path replaces only the product step:
  - `backed::plan_blocks` (`include/io/backed_h5ad/block_planner.hpp`) is a pure function, without HDF5, from `indptr`
    and a byte budget to the list of blocks. A device budget can use it as it is.
  - `BackedSparseMatrixOperator::for_each_block(visitor, content)` hands every block to a visitor in order, as a
    `backed::DecodedBlock` (`decoded_block.hpp`): a `SparseView` of host memory with a block-local `indptr`, checked
    indices and the lazy transform applied. The view is valid during the call only, so a visitor copies the block to
    the device.
  - Reading ahead on an I/O thread (`prefetch`) and keeping the blocks in host memory (`resident_budget_bytes`) work
    below this interface and need nothing from the visitor.
  - One pass per power iteration exists for CSR files with cells >= genes (`normal_matmat_is_fused()`), and
    `SideProductOperator` (`include/decomposition/side_product_operator.hpp`) adds other products to a pass.
  - Dense backed files have no such interface; their operator is correct but slow (slice E was left out).
- The kernels in `include/kernels/sparse_kernels.hpp` (`spmm`, `spmm_t`,
  `group_sum`, row and column sums) take a `SparseView` and
  an `ExecutionPolicy`. They are the CPU product backend, and a parity
  reference for device kernels: their results are identical for every thread
  count.
- `run_aa_job(AAJob, AAWorkspace, ExecutionPolicy)` in `include/action/aa.hpp` (P5) solves one level
  of an ACTION decomposition: k archetypes from k starting cells. Jobs share the reduced matrix, are
  otherwise independent, and return C as a few nonzeros per archetype and H through a pointer with a
  leading dimension, so a batched or device implementation can replace this one function. ACTION is not in the v1 scope, which is
  SVD-first; this is a candidate for later.
- `MatrixOperator` stays the CPU host interface. Per the principle above, the
  CUDA backend is a sibling interface with device-resident buffers, not a
  wrapper around these CPU products.

## Dependency Policy

Dependencies should be added only when they materially reduce complexity or
risk.

Preference order:

1. CUDA toolkit libraries that are commonly available in target HPC
   environments.
2. Optional higher-level NVIDIA/RAPIDS libraries behind explicit build flags.
3. Heavy framework dependencies only if a spike proves they are worth the
   portability and maintenance cost.

Any dependency that requires raising the C++ or CUDA language standard must be
treated as an architectural decision, not an incidental implementation detail.

## Validation Requirements

GPU work is not considered viable until it is validated on real hardware.

Required validation themes:

- CPU-only builds remain unchanged.
- macOS builds remain CPU-only and green.
- GPU-enabled builds fail clearly when CUDA support is unavailable or
  unsupported.
- Runtime canaries exercise an actual small GPU computation, not just device
  discovery.
- Numerical parity is checked against CPU baselines.
- Disk-backed benchmarks report wall time, host memory, GPU memory, and data
  transfer behavior.
- Fallback behavior is tested for unavailable GPUs and GPU-path runtime
  failures.

Benchmarks should include both in-memory and disk-backed datasets. Disk-backed
performance is a primary acceptance criterion, not a later optimization.

## Phase Outline

This is intentionally high-level. Detailed phase plans should be written only
when the relevant design choices are settled.

1. Clean up SVD strategy.
   - Completed for Python: public SVD algorithms are `auto`, `lanczos`, and
     `halko`; GPL-3 IRLB has been replaced by clean-room Thick-Restart Block
     Lanczos (`ALG_LANCZOS`, `svdLanczos`), PRIMME/Feng have been fully deleted
     from the C++ core, and no hidden backed Lanczos dispatch remains.

2. Define the shared SVD/product abstraction.
   - Keep the randomized SVD algorithm independent of storage and execution
     backend.
   - Preserve existing CPU behavior while introducing the abstraction.

3. Establish GPU build/runtime policy.
   - Add optional GPU build plumbing.
   - Add runtime capability checks, canaries, errors, and fallback behavior.
   - Keep CPU-only builds clean by default.

4. Prototype GPU SVD product backends.
   - Cover in-memory and disk-backed data in the same design effort.
   - Implement the native CUDA path first; evaluate optional higher-level
     libraries only after the product and chunk-stream boundaries exist.
   - Validate on real hardware before committing to public API behavior.

5. Harden and expose.
   - Add parity tests, benchmarks, and CI/smoke coverage.
   - Record resolved backend metadata in user-visible results.
   - Document supported platforms, limitations, and fallback semantics.

## Out of Scope for v1

- Apple Silicon GPU support.
- Native Windows GPU support.
- Multi-GPU scheduling.
- Distributed GPU execution.
- R-facing GPU API.
- PRIMME GPU integration.
- Committing to RAPIDS/RAFT as a required dependency before a validated spike.

## Change Control

This roadmap should remain concise. Avoid adding low-level implementation
details until they have been validated and are unlikely to mislead future
agents. If a spike settles a design choice, record the decision in the relevant
decision log and update this document only at the level of stable direction.
