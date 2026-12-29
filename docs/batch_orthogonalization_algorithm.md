# Batch Orthogonalization Algorithm in ACTIONet

## Overview

`orthogonalize` (Python: `correct_batch_effect`, `correct_basal_expression`)
removes covariate-associated gene-space directions from a kernel reduction. It
takes the raw directions $Z_{raw}$, removes them from the matrix the reduction
describes, and computes its rank-k SVD. This costs a full truncated SVD, about
the same as `reduce_kernel`.

The caller forms $Z_{raw}$: $S^\top D$ for a design $D$, with
`MatrixOperator::rmatmat` or, for labels, `MatrixOperator::rmatmat_indicator`; or
the basal profile itself.

The field-returning C++ functions that R calls (`orthogonalizeBatchEffect`,
`orthogonalizeBasal`) differ in the last step: they update the existing rank-k SVD
instead ("Low-rank update (R)" below).

---

## Notation

| Symbol | Dimension | Description |
|--------|-----------|-------------|
| $S$ | $n \times g$ | Expression matrix (cells × genes), as passed to the reduction (possibly lazily transformed) |
| $K$ | $n \times g$ | Kernel represented by the reduction: $K = S + B_0 A_0^\top$ |
| $A_0, B_0$ | $g \times p$, $n \times p$ | Perturbation history (`varm[key_A]`, `obsm[key_B]`). For `reduce_kernel`, $A_0 = [a_1, 1_g]$ and $B_0 = [-s, \bar{a}_1 s - r]$ with $a_1 = \mu / \lVert\mu\rVert$, $s = S a_1$, $r = S 1_g / g$ |
| $U\Sigma V^\top$ | rank $k$ | Reduction of $K$: `obsm[key]` $= U\Sigma$, `varm[key_U]` $= V$, `uns[key_reduction_params]["sigma"]` $= \operatorname{diag}\Sigma$ |
| $D$ | $n \times q$ | Design matrix (cells × covariates) |
| $Z$ | $g \times r$ | Orthonormal correction basis, $r \le q$ |

For the basal variant the gene-side design is given directly and $S' D$ is
replaced by that $g \times q$ matrix.

---

## Algorithm

```
Algorithm: orthogonalize(S, reduction {UΣ, V, A0, B0}, Z_raw)
─────────────────────────────────────────────────────────────
1. Z_raw ← S' D                                   // g × q, by the caller
2. W     ← orth([A0, 1_g])                        // directions K no longer carries
3. Z     ← (I − W W') Z_raw, applied twice
4. Z     ← orth(Z) with rank detection            // drop dependent directions
           (re-project, re-orthonormalize with Gram-Schmidt, fix the signs)
5. if Z has no columns: return reduction unchanged
6. B     ← −S Z                                   // = −K Z, see below
           check that B0 = S C0 in the same pass  // else: S is not the reduction's matrix
7. A ← [A0, Z],  B ← [B0, B],  C ← [C0, −Z]       // extend the history
8. {U', Σ', V'} ← rank-k SVD of S (I + C A')      // = S + B A' = K (I − Z Z')
```

### The matrix that is solved

Every column of $B$ is $S$ times a gene-space vector, so $B = S C$ with

$$
C = [\, -a_1 \mid \bar{a}_1 a_1 - 1_g / g \mid -Z \,], \qquad S + B A^\top = S (I + C A^\top) .
$$

`historyFilter(A)` builds $C$ and `RightFilteredOperator` applies the product
and its transpose with one product by $S$ each, plus small dense terms. $S$
can be dense, sparse or backed, and the dense matrix $S + B A^\top$ is never
formed. `reduce_kernel` solves the same form with $Z$ empty.

Block Lanczos (`ALG_LANCZOS`, PI) solves for $k$ components directly: its
guarded thick restarts ($r \ge k + \max(8, b)$ with cluster-split protection)
natively retain guard Ritz vectors across restarts, so the earlier `k + 2`
headroom workaround needed by single-vector IRLB has been removed. Halko
oversamples by itself.

### The history check

Step 6 also multiplies $S$ by a weighted sum of the columns of $C_0$ and
compares the result with the same sum of $B_0$, relative to the column norms.
A difference above $10^{-3}$ throws `std::invalid_argument`: the reduction came
from another layer, transform or version of the data. On 25k cells, float32
storage differs by $4 \cdot 10^{-8}$, a lazy instead of eager log transform by
$1.2 \cdot 10^{-4}$, and one zeroed cell by $5 \cdot 10^{-3}$.

### Why Z is projected off $[A_0, 1_g]$

$K = S + B_0 A_0^\top$, so for $Z \perp A_0$ we get $K Z = S Z$. Appending $Z$
and $-S Z$ to the history therefore gives exactly $K (I - Z Z^\top)$, whatever
the history. Without the projection, a design correlated with the gene-mean
direction $a_1$ (every one-hot batch design is) removed $a_1$ a second time.
That reflects $s = S a_1$ back into the embedding as a depth-correlated axis.

The all-ones gene vector is included in $W$ because row-centering removed it
from $K$. With $Z \perp 1_g$ the former intercept augmentation
($A \leftarrow [1 \mid Z]$, $B \leftarrow [-B\bar{Z} \mid B]$) is identically
zero and has been removed.

### Rank detection

`orthonormal_basis` (`utils_decomp`) keeps left singular vectors with
singular value above $10^{-10}$ times the largest column norm of $Z_{raw}$.
Designs may be rank deficient, for example batch one-hots centred within
groups (each row sums to zero) plus an extra covariate. Only dependent
directions are dropped, so a dependent column never removes the columns after
it.

### Reproducible columns

The columns of $Z$ are the left singular vectors of the projected $Z_{raw}$, in
decreasing order, each with the sign that puts more of its norm on positive
entries. The last re-orthonormalization uses `gram_schmidt` (team-parallel
iterated classical Gram-Schmidt in `utils_decomp`), which stays next to the
basis it is given without waking a separate BLAS thread pool. An SVD there
would return any rotation: its singular values would all be 1. Until 2026-12-27
it was an SVD, and a change in the last digit of the data moved the stored
columns by up to 0.5. The span, and so the corrected reduction, was the same.

### Low-rank update (R)

`orthogonalizeBatchEffect`, `orthogonalizeBatchEffect_sparse_labels` and
`orthogonalizeBasal` (on `arma::field`) replace step 8 with a Brand (2006) update
of $U \Sigma V^\top + B Z^\top$. With $M = U^\top B$, $N = V^\top Z$:

$$
P R_P = (I - UU^\top) B, \qquad Q R_Q = (I - VV^\top) Z
$$

$$
C = \begin{bmatrix} \Sigma + M N^\top & M R_Q^\top \\ R_P N^\top & R_P R_Q^\top \end{bmatrix}
= U_c \Sigma_c V_c^\top
$$

$$
U' = [U \mid P]\, U_c[:, 1{:}k], \quad \Sigma' = \Sigma_c[1{:}k], \quad V' = [V \mid Q]\, V_c[:, 1{:}k]
$$

`orthonormal_factor` computes $P, R_P$ and $Q, R_Q$. It uses classical
Gram-Schmidt for at most 16 columns and Householder QR (`qr_econ`) above
that. If a residual column is numerically dependent, it falls back to an SVD
factorization that drops only that direction. In the well-conditioned case the
results match the plain Gram-Schmidt / QR path bit for bit.

The updated matrix is

$$
K_k - K Z Z^\top = K_k (I - Z Z^\top) - (K - K_k) Z Z^\top .
$$

The second term is the part of the residual outside the top $k$ components that
lies along the removed directions. It should cancel against the same part of
$K - K_k$, which the rank-k reduction no longer has. So the removed directions
reappear in the trailing components, about one per direction. On 25k cells with
26 batches, the worst singular value was 30% off. The direct solve has no such term.

---

## Within-group designs (Python)

`actionet.build_batch_design` builds $D$ for
`correct_batch_effect(design=...)`. `correct_batch_effect` builds it
internally when given `groups`, `strata_key` or `depth`:

1. Groups: user labels, or `estimate_batch_groups` (kNN with $k = 30$ on the
   reduction, Leiden at resolution 0.05; the graph is not stored).
2. Clusters where one batch exceeds `max_batch_frac` of the cells, and 1.5 times its
   share of all cells (up to 0.95), are merged into
   the nearest remaining centroid of the reduction.
3. Groups become cluster × stratum (`strata_key`).
4. $D = $ batch one-hots centred within groups, plus an optional depth column
   centred within groups.
5. Only with `decorrelate_from_reduction=True` (off by default):
   $D \leftarrow (I - CC^\top) D$ with $C = \operatorname{orth}([1_n, B_0])$.
   For a fresh reduction this is $\operatorname{span}(1, s, r)$.

`correct_batch_effect` never forms the $n \times b$ matrix of step 4. With the
one-hot matrices $E_b$ of the batches and $E_g$ of the groups, and $P$ the share of
each batch in each group, $D = E_b - E_g P$ and

$$
S^\top D = S^\top E_b - (S^\top E_g) P ,
$$

two label products and a small dense one. Depth and $C$ enter as dense columns:
$S^\top (I - CC^\top) D = S^\top D - (S^\top C)(C^\top D)$. The subtraction leaves noise
of up to $1.4 \cdot 10^{-13}$ of the largest column (200k cells), far below the
$10^{-10}$ of the rank detection.

---

## Computational Complexity

| Operation | Complexity | Notes |
|-----------|------------|-------|
| $Z_{raw} = S^\top D$ | $O(\mathrm{nnz} \cdot q)$ | $O(\mathrm{nnz} + g q)$ for labels on sparse $S$, in memory or backed |
| Prior projection, `orth(Z)` | $O(g (p + q)^2)$ | Small dense |
| $B = -S Z$ | $O(\mathrm{nnz} \cdot r)$ | Second data pass |
| SVD of $S (I + C A^\top)$ | $O((\mathrm{nnz} + (n + g)(k + p + r)) \cdot t)$ | $t$ vector products: ~256–272 (~16 block passes of width $b = 8$) for Block Lanczos at $k = 30$; 12 blocks of $k + 10$ for Halko |
| Low-rank update (R only) | $O((n + g)(k + r)(k + r) + (k + r)^3)$ | Instead of the SVD |

---

## Implementation Notes

### Python Interface

```python
import actionet as an

an.correct_batch_effect(adata, batch_key="batch")
an.correct_batch_effect(adata, design=my_design)              # (n_cells, n_covariates)
an.correct_batch_effect(adata, batch_key="Donor", groups="auto", strata_key="Region")
```

### Storage Convention

- `obsm[corrected_key]`: corrected $U'\Sigma'$, not rounded
- `varm[f"{corrected_key}_U"]`: gene loadings $V'$
- `varm[f"{corrected_key}_A"]`: gene-side history $[A_0, Z]$
- `obsm[f"{corrected_key}_B"]`: cell-side history $[B_0, -SZ]$
- `uns[f"{corrected_key}_reduction_params"]`: `sigma`, `correction_rank` ($r$), the solver,
  its settings and diagnostics, `layer`, and for within-group designs a
  `grouped_design` provenance record

### Numerical Notes

- `reduce_kernel` rounds $U\Sigma$ to a $0.01/\sqrt{n}$ grid, so
  $U = U\Sigma / \sigma$ is orthonormal only to about $10^{-4}$. The direct solve
  does not use $U$. Brand's update (R) assumes orthonormal $U$. Compared with an exact SVD of $K_k - KZZ^\top$, this
  shifts $\Sigma'$ by about $10^{-4} \lVert K \rVert$ and can rotate trailing
  components with near-degenerate singular values.
- For sparse $S$ and labels, `rmatmat_indicator` fills $S^\top D$ in one pass over the
  nonzeros, or over the file, for all factors.

---

## References

1. Brand, M. (2006). "Fast low-rank modifications of the thin singular value decomposition." *Linear Algebra and its Applications*, 415(1), 20-30.

2. Bunch, J. R., & Nielsen, C. P. (1978). "Updating the singular value decomposition." *Numerische Mathematik*, 31(2), 111-129.

3. Mohammadi, S., et al. (2020). "A geometric approach to characterize the functional identity of single cells." *Nature Communications*, 11, 5890.
