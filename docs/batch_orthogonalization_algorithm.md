# Batch Orthogonalization Algorithm in ACTIONet

## Overview

`orthogonalizeBatchEffect` / `orthogonalizeBasal` (Python:
`correct_batch_effect`, `correct_basal_expression`) remove covariate-associated
gene-space directions from a low-rank kernel reduction. They work on the rank-k
SVD returned by `reduce_kernel` and update it with a Brand (2006) low-rank SVD
modification, so the full SVD is never recomputed. The data matrix is read
twice: once for `S' D` and once for `S Z`.

---

## Notation

| Symbol | Dimension | Description |
|--------|-----------|-------------|
| $S$ | $n \times g$ | Expression matrix (cells × genes), as passed to the reduction (possibly lazily transformed) |
| $K$ | $n \times g$ | Kernel represented by the reduction: $K = S + B_0 A_0^\top$ |
| $A_0, B_0$ | $g \times p$, $n \times p$ | Perturbation history (`varm[key_A]`, `obsm[key_B]`). For `reduce_kernel`, $A_0 = [a_1, 1_g]$ and $B_0 = [-s, \bar{a}_1 s - r]$ with $a_1 = \mu / \lVert\mu\rVert$, $s = S a_1$, $r = S 1_g / g$ |
| $U\Sigma V^\top$ | rank $k$ | Reduction of $K$: `obsm[key]` $= U\Sigma$, `varm[key_U]` $= V$, `uns[key_params]["sigma"]` $= \operatorname{diag}\Sigma$ |
| $D$ | $n \times q$ | Design matrix (cells × covariates) |
| $Z$ | $g \times r$ | Orthonormal correction basis, $r \le q$ |

For the basal variant the gene-side design is given directly and $S' D$ is
replaced by that $g \times q$ matrix.

---

## Algorithm

```
Algorithm: orthogonalize(S, reduction {UΣ, V, A0, B0}, D)
──────────────────────────────────────────────────────────
1. Z_raw ← S' D                                   // g × q
2. W     ← orth([A0, 1_g])                        // directions K no longer carries
3. Z     ← (I − W W') Z_raw, applied twice
4. Z     ← orth(Z) with rank detection            // drop dependent directions
           (re-project and re-orthonormalize once more)
5. if Z has no columns: return reduction unchanged
6. B     ← −S Z                                   // = −K Z, see below
7. {U', Σ', V'} ← perturbedSVD({U, Σ, V}, B, Z)   // rank-k Brand update of UΣV' + B Z'
8. A ← [A0, Z],  B ← [B0, B]                      // extend the history
```

### Why Z is projected off $[A_0, 1_g]$

$K = S + B_0 A_0^\top$, so for $Z \perp A_0$ we get $K Z = S Z$. The update in
step 7 is therefore exactly $K_k - K Z Z^\top$ for the current kernel, whatever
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

### Perturbed SVD (Brand 2006)

With $M = U^\top B$, $N = V^\top Z$:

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

### What the update represents

The matrix updated in step 7 is

$$
K_k - K Z Z^\top = K_k (I - Z Z^\top) - (K - K_k) Z Z^\top .
$$

The second term is the part of the residual outside the top $k$ components
that lies along the correction directions. It is kept: this is the update
validated on the multi-region brain atlas. The projected alternative
$K_k (I - Z Z^\top)$ needs one data pass instead of two and has no residual
term. It is a candidate under evaluation, not implemented.

---

## Within-group designs (Python)

`actionet.build_batch_design` builds $D$ for
`correct_batch_effect(design=...)`. `correct_batch_effect` builds it
internally when given `groups`, `strata_key` or `depth`:

1. Groups: user labels, or `estimate_batch_groups` (kNN with $k = 30$ on the
   reduction, Leiden at resolution 0.05; the graph is not stored).
2. Clusters where one batch exceeds `max_batch_frac` of cells are merged into
   the nearest remaining centroid of the reduction.
3. Groups become cluster × stratum (`strata_key`).
4. $D = $ batch one-hots centred within groups, plus an optional depth column
   centred within groups.
5. $D \leftarrow (I - CC^\top) D$ with $C = \operatorname{orth}([1_n, B_0])$.
   For a fresh reduction this is $\operatorname{span}(1, s, r)$.

---

## Computational Complexity

| Operation | Complexity | Notes |
|-----------|------------|-------|
| $Z_{raw} = S^\top D$ | $O(\mathrm{nnz} \cdot q)$ | $O(\mathrm{nnz} + g q)$ for sparse one-hot labels |
| Prior projection, `orth(Z)` | $O(g (p + q)^2)$ | Small dense |
| $B = -S Z$ | $O(\mathrm{nnz} \cdot r)$ | Second data pass |
| Residuals $P, Q$ | $O((n + g)(k + r) r)$ | |
| Core SVD | $O((k + r)^3)$ | Dense, small |
| Factor expansion | $O((n + g)(k + r) k)$ | Two narrow GEMMs for large $r$ |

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

- `obsm[corrected_key]`: corrected $U'\Sigma'$
- `varm[f"{corrected_key}_U"]`: gene loadings $V'$
- `varm[f"{corrected_key}_A"]`: gene-side history $[A_0, Z]$
- `obsm[f"{corrected_key}_B"]`: cell-side history $[B_0, -SZ]$
- `uns[f"{corrected_key}_params"]`: `sigma`, `correction_rank` ($r$), and for
  within-group designs a `grouped_design` provenance record

### Numerical Notes

- `reduce_kernel` rounds $U\Sigma$ to a $0.01/\sqrt{n}$ grid, so
  $U = U\Sigma / \sigma$ is orthonormal only to about $10^{-4}$. Brand's update
  assumes orthonormal $U$. Compared with an exact SVD of $K_k - KZZ^\top$, this
  shifts $\Sigma'$ by about $10^{-4} \lVert K \rVert$ and can rotate trailing
  components with near-degenerate singular values.
- For sparse $S$ with one-hot labels, `orthogonalize_batch_effect_sparse_labels`
  fills $S^\top D$ in a single sparse pass.

---

## References

1. Brand, M. (2006). "Fast low-rank modifications of the thin singular value decomposition." *Linear Algebra and its Applications*, 415(1), 20-30.

2. Bunch, J. R., & Nielsen, C. P. (1978). "Updating the singular value decomposition." *Numerische Mathematik*, 31(2), 111-129.

3. Mohammadi, S., et al. (2020). "A geometric approach to characterize the functional identity of single cells." *Nature Communications*, 11, 5890.
