#include "annotation/specificity.hpp"
#ifndef LIBACTIONET_NO_HDF5
#include "io/backed_h5ad/backed_sparse_matrix_operator.hpp"
#include "io/backed_h5ad/backed_dense_matrix_operator.hpp"
#endif
#include "core/parallel.hpp"
#include "core/views_arma.hpp"
#include "kernels/sparse_kernels.hpp"
#include "utils_internal/utils_parallel.hpp"
#include <algorithm>
#include <cmath>

namespace {

// Policy of a loop over k columns, each computed on its own: the calling thread for one
// column, else at most one thread per column.
//
// whole_team: with GNU OpenMP, the whole team of `thread_no` instead.  For callers whose
// other regions use the whole team (the backed sparse scans): libgomp ends the surplus
// threads of a team that shrinks and creates them again for the next full one.  The dense
// and the in-memory callers keep k threads: their products run in BLAS, and a whole-team
// region next to threaded BLAS calls competes with the BLAS thread pool.
actionet::ExecutionPolicy column_policy(arma::uword k, int thread_no, bool whole_team) {
    actionet::ExecutionPolicy pol = actionet::policy_from_thread_no(std::max(thread_no, 0));
    if (k <= 1) {
        pol.n_threads = 1;
        return pol;
    }
#if defined(ACTIONET_OPENMP_RUNTIME_LLVM) || defined(ACTIONET_OPENMP_RUNTIME_INTEL)
    whole_team = false;
#endif
    if (!whole_team) pol.n_threads = pol.resolved_threads(static_cast<int64_t>(k));
    return pol;
}

// Shared Bernstein tail-bound computation used by all paths.
// Inputs:
//   Obs        — genes x k observed co-occurrence
//   row_p      — genes-length gene density
//   row_factor — genes-length mean of nonzero per gene
//   col_p      — cells-length cell density
//   H_norm     — cells x k normalised membership matrix
//   n_obs      — number of observations (cells)
//   whole_team — team of the two loops over the k columns (column_policy)
// Outputs via res field(3): average_profile, upper_significance, lower_significance
arma::field<arma::mat> bernstein_tail_bounds(
        const arma::mat& Obs,
        const arma::vec& row_p,
        const arma::vec& row_factor,
        const arma::vec& col_p,
        const arma::mat& H_norm,
        arma::uword n_obs,
        int thread_no,
        bool whole_team = false) {

    const arma::uword k = H_norm.n_cols;
    const double rho = arma::mean(col_p);
    const double log10_e = std::log(10.0);
    arma::vec beta = (rho == 0.0) ? arma::zeros(n_obs) : arma::vec(col_p / rho);

    // Compute per-group Gamma summary statistics without materialising Gamma.
    // This avoids an additional n_obs x k dense matrix allocation.
    arma::rowvec gamma_sum(k, arma::fill::zeros);
    arma::rowvec gamma_sq_sum(k, arma::fill::zeros);
    arma::rowvec a(k, arma::fill::zeros);

    // Every column j is computed on its own, so the results do not depend on the team.
    actionet::parallel_for_safe(0, static_cast<std::ptrdiff_t>(k), column_policy(k, thread_no, whole_team),
                                actionet::Schedule::Static(), [&](std::ptrdiff_t js) {
        const arma::uword j = static_cast<arma::uword>(js);
        const arma::vec h_col = H_norm.col(j);
        const arma::vec g_col = h_col % beta;
        gamma_sum(j) = arma::accu(g_col);
        gamma_sq_sum(j) = arma::dot(g_col, g_col);
        a(j) = g_col.max();
    });

    const arma::vec rp_rf = row_p % row_factor;
    const arma::vec rp_rf2 = row_p % arma::square(row_factor);

    arma::mat logPvals_upper(Obs.n_rows, Obs.n_cols, arma::fill::zeros);
    arma::mat logPvals_lower(Obs.n_rows, Obs.n_cols, arma::fill::zeros);

    actionet::parallel_for_safe(0, static_cast<std::ptrdiff_t>(k), column_policy(k, thread_no, whole_team),
                                actionet::Schedule::Static(), [&](std::ptrdiff_t js) {
        const arma::uword j = static_cast<arma::uword>(js);
        const double gs = gamma_sum(j);
        const double gs2 = gamma_sq_sum(j);
        const double aj = a(j);

        for (arma::uword i = 0; i < Obs.n_rows; ++i) {
            const double exp_ij = rp_rf(i) * gs;
            const double nu_ij = rp_rf2(i) * gs2;
            const double lambda_ij = Obs(i, j) - exp_ij;

            if (lambda_ij < 0.0 && nu_ij > 0.0) {
                const double lower = (lambda_ij * lambda_ij) / (2.0 * nu_ij);
                if (std::isfinite(lower)) {
                    logPvals_lower(i, j) = lower / log10_e;
                }
            }

            if (lambda_ij > 0.0) {
                const double A_ij = row_factor(i) * aj;
                const double denom = 2.0 * (nu_ij + (lambda_ij * A_ij / 3.0));
                if (denom > 0.0) {
                    const double upper = (lambda_ij * lambda_ij) / denom;
                    if (std::isfinite(upper)) {
                        logPvals_upper(i, j) = upper / log10_e;
                    }
                }
            }
        }
    });

    arma::field<arma::mat> res(3);
    res(0) = Obs / static_cast<double>(n_obs);
    res(1) = logPvals_upper;
    res(2) = logPvals_lower;
    return res;
}

// Normalise H column-wise: divide each column by its mean.
arma::mat normalise_H(const arma::mat& H) {
    arma::mat H_norm = H;
    for (arma::uword j = 0; j < H_norm.n_cols; ++j) {
        double mu = arma::mean(H_norm.col(j));
        if (mu != 0.0) H_norm.col(j) /= mu;
    }
    return H_norm;
}

// Finalise the min-shift correction shared by every specificity path.
// After the caller has added the per-gene support contribution to @p Obs,
// this helper applies the identical row_factor / row_p / col_p updates.
void apply_min_shift_finalize(double shift,
                              arma::vec& row_factor,
                              arma::vec& row_p,
                              arma::vec& col_p) {
    // row_factor = mean nonzero value; after shifting all values > 0 so
    // the new mean is (gene_sum + shift * n_rows) / n_rows = old + shift.
    row_factor += shift;
    row_p.ones();
    col_p.ones();
}

// Build a one-hot cell x max(labels) H matrix from a length-n_rows labels
// vector (1-based; label 0 = unassigned). Shared by every label-based
// computeFeatureSpecificity overload.
arma::mat build_H_from_labels(arma::uword n_rows, const arma::uvec& labels) {
    const arma::uword max_label = arma::max(labels);
    arma::mat H(n_rows, max_label, arma::fill::zeros);
    for (arma::uword j = 0; j < n_rows; ++j) {
        if (labels(j) > 0) H(j, labels(j) - 1) = 1.0;
    }
    return H;
}

} // anon namespace

// Dense getProbsObs: no full copy for binarization — count > 0 directly.
static void getProbsObs_dense(const arma::mat& S, const arma::mat& Ht,
                               arma::vec& row_factor, arma::vec& row_p,
                               arma::vec& col_p, arma::mat& Obs) {
    const arma::uword n_rows = S.n_rows;
    const arma::uword n_cols = S.n_cols;

    arma::vec gene_nnz  = arma::zeros(n_cols);
    arma::vec gene_sum  = arma::zeros(n_cols);
    arma::vec cell_nnz  = arma::zeros(n_rows);

    for (arma::uword c = 0; c < n_cols; ++c) {
        for (arma::uword r = 0; r < n_rows; ++r) {
            double v = S(r, c);
            if (v > 0.0) {
                gene_nnz(c) += 1.0;
                cell_nnz(r) += 1.0;
            }
            gene_sum(c) += v;
        }
    }

    row_factor = gene_sum / gene_nnz;
    row_factor.replace(arma::datum::nan, 0.0);
    row_p = gene_nnz / n_rows;
    col_p = cell_nnz / n_cols;
    Obs = S.t() * Ht;
}

// Sparse getProbsObs: iterate nonzeros only (no copy, no densification).
// Optionally accumulates support_obs(g, j) = sum of Ht(r, j) over stored
// nonzeros for gene g, needed only when min-shift correction is required.
static void getProbsObs_sparse(const arma::sp_mat& S, const arma::mat& Ht, int thread_no,
                                arma::vec& row_factor, arma::vec& row_p,
                                arma::vec& col_p, arma::mat& Obs,
                                arma::mat* support_obs) {
    const arma::uword n_rows = S.n_rows;
    const arma::uword n_cols = S.n_cols;
    const arma::uword k = Ht.n_cols;

    arma::vec gene_nnz = arma::zeros(n_cols);
    arma::vec cell_nnz = arma::zeros(n_rows);
    arma::vec gene_sum = arma::zeros(n_cols);
    if (support_obs != nullptr) {
        support_obs->zeros(n_cols, k);
    }

    for (auto it = S.begin(); it != S.end(); ++it) {
        double v = (*it);
        arma::uword r = it.row();
        arma::uword c = it.col();
        if (v > 0.0) {
            gene_nnz(c) += 1.0;
            cell_nnz(r) += 1.0;
        }
        gene_sum(c) += v;
        if (support_obs != nullptr) {
            support_obs->row(c) += Ht.row(r);
        }
    }

    row_factor = gene_sum / gene_nnz;
    row_factor.replace(arma::datum::nan, 0.0);
    row_p = gene_nnz / n_rows;
    col_p = cell_nnz / n_cols;
    actionet::kernels::spmm_t(actionet::view_of(S), Ht, Obs, actionet::policy_from_thread_no(thread_no));
}

namespace actionet {

    // In-memory dense path
    template <>
    arma::field<arma::mat> computeFeatureSpecificity<arma::mat>(
            const arma::mat& S, const arma::mat& H, int thread_no) {
        stdout_printf("Computing feature specificity ... ");

        double min_val = S.min();
        arma::mat H_norm = normalise_H(H);

        arma::vec row_factor, row_p, col_p;
        arma::mat Obs;

        getProbsObs_dense(S, H_norm, row_factor, row_p, col_p, Obs);

        // Apply min-shift analytically: for a dense matrix every cell contributes
        // to every gene's support, so support_obs == sum(H_norm, 0) broadcast over
        // genes.  This avoids a full O(n_cells * n_genes) matrix copy.
        if (min_val != 0.0) {
            const double shift = -min_val;
            // Obs correction: each gene gets shift * (sum of H_norm rows) = shift * H_norm_colsums
            arma::rowvec H_norm_colsums = arma::sum(H_norm, 0);
            Obs += shift * arma::ones(S.n_cols, 1) * H_norm_colsums;
            apply_min_shift_finalize(shift, row_factor, row_p, col_p);
        }

        stdout_printf("done\n");
        FLUSH;
        return bernstein_tail_bounds(Obs, row_p, row_factor, col_p, H_norm, S.n_rows, thread_no);
    }

    // In-memory sparse path: no copy, no densification.
    // Apply shift analytically using per-gene support_obs (matching backed sparse path).
    template <>
    arma::field<arma::mat> computeFeatureSpecificity<arma::sp_mat>(
            const arma::sp_mat& S, const arma::mat& H, int thread_no) {
        stdout_printf("Computing feature specificity ... ");

        double min_val = S.min();
        arma::mat H_norm = normalise_H(H);

        arma::vec row_factor, row_p, col_p;
        arma::mat Obs, support_obs;
        arma::mat* support_obs_ptr = nullptr;

        if (min_val < 0.0) {
            support_obs_ptr = &support_obs;
        }

        getProbsObs_sparse(S, H_norm, thread_no, row_factor, row_p, col_p, Obs, support_obs_ptr);

        if (min_val < 0.0) {
            double shift = -min_val;
            Obs += shift * support_obs;
            apply_min_shift_finalize(shift, row_factor, row_p, col_p);
        }

        stdout_printf("done\n");
        FLUSH;
        return bernstein_tail_bounds(Obs, row_p, row_factor, col_p, H_norm, S.n_rows, thread_no);
    }

    // Label-based overloads: build H from labels and delegate.
    template <typename T>
    arma::field<arma::mat> computeFeatureSpecificity(const T& S, const arma::uvec& labels, int thread_no) {
        arma::mat H = build_H_from_labels(S.n_rows, labels);
        return computeFeatureSpecificity(S, H, thread_no);
    }

    template arma::field<arma::mat> computeFeatureSpecificity<arma::mat>(
        const arma::mat& S, const arma::uvec& labels, int thread_no);
    template arma::field<arma::mat> computeFeatureSpecificity<arma::sp_mat>(
        const arma::sp_mat& S, const arma::uvec& labels, int thread_no);

} // namespace actionet

#ifndef LIBACTIONET_NO_HDF5
// ============================================================================
// Backed sparse overloads
// ============================================================================

namespace actionet {

    // The scans below visit the decoded blocks of the operator in file order
    // (BackedSparseMatrixOperator::for_each_block).  Per block:
    //
    //   - the support statistics (counts, sums, minimum) are one scalar pass on the
    //     calling thread, in stored order;
    //   - Obs = S' H is the transposed product of the block with the rows of H,
    //     through kernels::spmm_block: each element of Obs receives its terms in
    //     increasing cell index, block after block, as the loops this replaces
    //     formed them.  The kernel runs on one thread or on the operator's whole
    //     team, and its result does not depend on the thread count.
    //
    // Obs is accumulated as its transpose (k x genes, stored by row) for a CSR file,
    // where a block adds to every gene, and directly for a CSC file, where a block
    // owns its genes.

    namespace {

        // Obs of the scans: k x n_var stored by row for a CSR file (transposed at the
        // end), n_var x k for a CSC file.
        struct ObsAccumulator {
            bool by_row;
            arma::uword n_var;
            arma::uword k;
            arma::mat store;

            ObsAccumulator(bool csr, arma::uword n_var_, arma::uword k_) : by_row(csr), n_var(n_var_), k(k_) {
                if (by_row) {
                    store.zeros(k, n_var);
                } else {
                    store.zeros(n_var, k);
                }
            }

            // Output of a cross-format block (CSR): the whole Obs, by row.
            kernels::BlockOutput rows() { return {store.memptr(), static_cast<int64_t>(k), 1}; }
            // Output of a same-format block (CSC) that starts at gene `first`.
            kernels::BlockOutput genes_from(arma::uword first) {
                return {store.memptr() + first, 1, static_cast<int64_t>(n_var)};
            }

            arma::mat take(const ExecutionPolicy& pol) {
                if (!by_row) return std::move(store);
                arma::mat obs(n_var, k, arma::fill::none);
                materialize_into(dense_view_c(store.memptr(), static_cast<int64_t>(n_var), static_cast<int64_t>(k)),
                                 obs.memptr(), pol);
                return obs;
            }
        };

    } // namespace

    // Support counts and sums, the minimum stored value, and Obs = S' H_norm of the
    // transformed matrix, in one pass.
    static void backed_specificity_scan_(
        const BackedSparseMatrixOperator& op,
        const arma::mat& H_norm_t,
        arma::vec& row_count,
        arma::vec& col_count,
        arma::vec& row_factor_sum_orig,
        ObsAccumulator& obs,
        double& min_stored)
    {
        const arma::uword n_obs = op.rows();
        const arma::uword n_var = op.cols();
        const auto k = static_cast<int64_t>(H_norm_t.n_cols);
        const bool csr = op.isCSR();
        const ExecutionPolicy pol = op.execution_policy();
        const ExecutionPolicy block_pol = op.block_execution_policy();

        row_count.zeros(n_var);
        col_count.zeros(n_obs);
        row_factor_sum_orig.zeros(n_var);
        min_stored = 0.0;

        // The rows of H_norm, packed once for all blocks.
        const kernels::PackedRows ht = kernels::pack_rows(view_of(H_norm_t), pol);

        op.for_each_block([&](const backed::DecodedBlock& block) {
            const SparseView& view = block.view();
            const arma::uword outer_start = block.outer_begin();

            // Pass 1: scalar scan for support counts/sums and min, in stored order.
            backed::visit_typed(view, [&](const auto* indptr, const auto* indices, const auto* values) {
                const int64_t n_outer = view.outer();
                if (csr) {
                    for (int64_t i = 0; i < n_outer; ++i) {
                        double row_pos = 0.0;
                        for (auto p = indptr[i]; p < indptr[i + 1]; ++p) {
                            const auto c = static_cast<arma::uword>(indices[p]);
                            const double v = static_cast<double>(values[p]);

                            if (v < min_stored) min_stored = v;
                            if (v > 0.0) {
                                row_count(c) += 1.0;
                                row_pos += 1.0;
                            }
                            row_factor_sum_orig(c) += v;
                        }
                        col_count(outer_start + static_cast<arma::uword>(i)) = row_pos;
                    }
                } else {
                    for (int64_t i = 0; i < n_outer; ++i) {
                        const arma::uword c = outer_start + static_cast<arma::uword>(i);
                        for (auto p = indptr[i]; p < indptr[i + 1]; ++p) {
                            const auto r = static_cast<arma::uword>(indices[p]);
                            const double v = static_cast<double>(values[p]);

                            if (v < min_stored) min_stored = v;
                            if (v > 0.0) {
                                row_count(c) += 1.0;
                                col_count(r) += 1.0;
                            }
                            row_factor_sum_orig(c) += v;
                        }
                    }
                }
            });

            // Pass 2: Obs += S_block' H_norm.
            if (k == 0) return;
            if (csr) {
                kernels::spmm_block(view, ht.data() + static_cast<int64_t>(outer_start) * k, k, true, obs.rows(),
                                    block_pol);
            } else {
                kernels::spmm_block(view, ht.data(), k, true, obs.genes_from(outer_start), block_pol);
            }
        }, backed::BlockContent::Values);
    }

    // Obs += shift * (pattern of S)' H_norm: the correction for a negative minimum.
    // Reads the pattern only.
    //
    // CSR: every stored entry (r, c) adds shift * H_norm(r, j) to Obs(c, j), in
    // increasing r: the transposed product of the pattern with the rows of
    // shift * H_norm.
    //
    // CSC: the result has two forms, as the loops this replaces had, and the choice
    // between them is unchanged:
    //   - more than one thread and more than one column: Obs(c, j) += shift * sum over
    //     the entries of column c of H_norm(r, j);
    //   - otherwise: Obs(c, j) += shift * H_norm(r, j), entry after entry.
    // They differ by rounding.
    static void backed_specificity_support_(
        const BackedSparseMatrixOperator& op,
        const arma::mat& H_norm_t,
        ObsAccumulator& obs,
        double shift,
        int thread_no)
    {
        const arma::uword k_cols = H_norm_t.n_cols;
        const auto k = static_cast<int64_t>(k_cols);
        if (shift == 0.0 || k == 0) return;
        const bool csr = op.isCSR();
        const ExecutionPolicy pol = op.execution_policy();
        const ExecutionPolicy block_pol = op.block_execution_policy();

        if (csr) {
            // The rows of shift * H_norm.
            arma::mat scaled(k_cols, H_norm_t.n_rows, arma::fill::none);
            materialize_into(view_of(H_norm_t).t(), scaled.memptr(), pol);
            scaled *= shift;
            op.for_each_block([&](const backed::DecodedBlock& block) {
                kernels::spmm_block(block.pattern(), scaled.memptr() + static_cast<int64_t>(block.outer_begin()) * k, k,
                                    true, obs.rows(), block_pol);
            }, backed::BlockContent::Indices);
            return;
        }

        const unsigned int threads_use_obs = actionet::get_num_threads(
            static_cast<unsigned int>(k_cols), static_cast<unsigned int>(std::max(thread_no, 0)));
        const bool sum_first = threads_use_obs > 1 && k_cols > 1;
        const arma::uword n_var = op.cols();

        if (sum_first) {
            const kernels::PackedRows ht = kernels::pack_rows(view_of(H_norm_t), pol);
            arma::mat sums;  // (columns of the block) x k, by row
            op.for_each_block([&](const backed::DecodedBlock& block) {
                const SparseView pattern = block.pattern();
                const arma::uword n_cols = static_cast<arma::uword>(pattern.cols);
                const arma::uword col_start = block.outer_begin();
                sums.set_size(k_cols, n_cols);
                kernels::spmm_block(pattern, ht.data(), k, true, kernels::BlockOutput{sums.memptr(), k, 1}, block_pol);
                for (arma::uword j = 0; j < k_cols; ++j) {
                    double* obs_col = obs.store.colptr(j) + col_start;
                    for (arma::uword i = 0; i < n_cols; ++i) obs_col[i] += shift * sums(j, i);
                }
            }, backed::BlockContent::Indices);
            return;
        }

        op.for_each_block([&](const backed::DecodedBlock& block) {
            const SparseView pattern = block.pattern();
            const arma::uword col_start = block.outer_begin();
            backed::visit_typed(pattern, [&](const auto* indptr, const auto* indices, const auto*) {
                const int64_t n_cols = pattern.cols;
                for (int64_t i = 0; i < n_cols; ++i) {
                    double* obs_base = obs.store.memptr() + col_start + static_cast<arma::uword>(i);
                    for (auto p = indptr[i]; p < indptr[i + 1]; ++p) {
                        const auto r = static_cast<arma::uword>(indices[p]);
                        for (arma::uword j = 0; j < k_cols; ++j) {
                            obs_base[j * n_var] += shift * H_norm_t(r, j);
                        }
                    }
                }
            });
        }, backed::BlockContent::Indices);
    }

    arma::field<arma::mat> computeFeatureSpecificity(BackedSparseMatrixOperator& op,
                                                     const arma::mat& H, int thread_no) {
        stdout_printf("Computing feature specificity (backed sparse) ... ");

        const arma::uword n_obs = op.rows();
        const arma::uword n_var = op.cols();

        arma::mat H_norm = normalise_H(H);

        arma::vec row_count, col_count, row_factor_sum_orig;
        ObsAccumulator obs(op.isCSR(), n_var, H_norm.n_cols);
        double min_stored;

        backed_specificity_scan_(op, H_norm, row_count, col_count, row_factor_sum_orig, obs, min_stored);

        const double shift = (min_stored < 0.0) ? -min_stored : 0.0;
        arma::vec row_factor_sum = row_factor_sum_orig + shift * row_count;

        if (shift > 0.0) {
            backed_specificity_support_(op, H_norm, obs, shift, thread_no);
        }
        arma::mat Obs = obs.take(op.execution_policy());

        arma::vec row_factor = arma::zeros(n_var);
        for (arma::uword i = 0; i < n_var; ++i) {
            if (row_count(i) > 0.0) row_factor(i) = row_factor_sum(i) / row_count(i);
        }
        arma::vec row_p = row_count / static_cast<double>(n_obs);
        arma::vec col_p = col_count / static_cast<double>(n_var);

        stdout_printf("done\n");
        FLUSH;
        return bernstein_tail_bounds(Obs, row_p, row_factor, col_p, H_norm, n_obs, thread_no, /*whole_team=*/true);
    }

    arma::field<arma::mat> computeFeatureSpecificity(BackedSparseMatrixOperator& op,
                                                     const arma::uvec& labels, int thread_no) {
        arma::mat H = build_H_from_labels(op.rows(), labels);
        return computeFeatureSpecificity(op, H, thread_no);
    }

} // namespace actionet

// ============================================================================
// Backed dense overloads
// ============================================================================

namespace actionet {

    static void backed_dense_specificity_scan_(
        BackedDenseMatrixOperator& op,
        arma::vec& row_count,
        arma::vec& col_count,
        arma::vec& row_factor_sum,
        double&    global_min)
    {
        const arma::uword n_obs = op.rows();
        const arma::uword n_var = op.cols();
        const arma::uword cs    = op.effectiveChunkSize();

        row_factor_sum.zeros(n_var);
        global_min = std::numeric_limits<double>::infinity();
        row_count.zeros(n_var);
        col_count.zeros(n_obs);

        arma::mat slab;
        for (arma::uword obs_start = 0; obs_start < n_obs; obs_start += cs) {
            const arma::uword obs_count = std::min(cs, n_obs - obs_start);
            cancellation_point();
            op.readSlab(obs_start, obs_count, slab);
            const double chunk_min = slab.min();
            if (chunk_min < global_min) global_min = chunk_min;

            row_factor_sum += arma::sum(slab, 0).t();

            for (arma::uword r = 0; r < obs_count; ++r) {
                for (arma::uword c = 0; c < n_var; ++c) {
                    if (slab(r, c) > 0.0) {
                        row_count(c) += 1.0;
                        col_count(obs_start + r) += 1.0;
                    }
                }
            }
        }

        if (!std::isfinite(global_min)) global_min = 0.0;
        if (global_min == 0.0) {
            return;
        }

        // Non-zero shift: recompute shifted row counts/sums exactly.
        row_factor_sum.zeros();
        row_count.zeros();
        col_count.zeros();

        for (arma::uword obs_start = 0; obs_start < n_obs; obs_start += cs) {
            const arma::uword obs_count = std::min(cs, n_obs - obs_start);
            cancellation_point();
            op.readSlab(obs_start, obs_count, slab);
            slab -= global_min;

            row_factor_sum += arma::sum(slab, 0).t();

            for (arma::uword r = 0; r < obs_count; ++r) {
                for (arma::uword c = 0; c < n_var; ++c) {
                    if (slab(r, c) > 0.0) {
                        row_count(c) += 1.0;
                        col_count(obs_start + r) += 1.0;
                    }
                }
            }
        }
    }

    arma::field<arma::mat> computeFeatureSpecificity(BackedDenseMatrixOperator& op,
                                                     const arma::mat& H, int thread_no) {
        stdout_printf("Computing feature specificity (backed dense) ... ");

        const arma::uword n_obs = op.rows();
        const arma::uword n_var = op.cols();

        arma::mat H_norm = normalise_H(H);

        arma::vec row_count, col_count, row_factor_sum;
        double global_min;
        backed_dense_specificity_scan_(op, row_count, col_count, row_factor_sum, global_min);

        arma::mat Obs;
        op.rmatmat(H_norm, Obs);

        if (global_min != 0.0) {
            arma::rowvec H_norm_colsums = arma::sum(H_norm, 0);
            Obs -= global_min * arma::ones(n_var, 1) * H_norm_colsums;
        }

        arma::vec row_factor = arma::zeros(n_var);
        for (arma::uword i = 0; i < n_var; ++i) {
            if (row_count(i) > 0.0) row_factor(i) = row_factor_sum(i) / row_count(i);
        }
        arma::vec row_p = row_count / static_cast<double>(n_obs);
        arma::vec col_p = col_count / static_cast<double>(n_var);

        stdout_printf("done\n");
        FLUSH;
        return bernstein_tail_bounds(Obs, row_p, row_factor, col_p, H_norm, n_obs, thread_no);
    }

    arma::field<arma::mat> computeFeatureSpecificity(BackedDenseMatrixOperator& op,
                                                     const arma::uvec& labels, int thread_no) {
        arma::mat H = build_H_from_labels(op.rows(), labels);
        return computeFeatureSpecificity(op, H, thread_no);
    }

} // namespace actionet
#endif // LIBACTIONET_NO_HDF5
