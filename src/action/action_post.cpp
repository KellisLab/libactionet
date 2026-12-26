#include "action/action_post.hpp"
#include "action/spa.hpp"
#include "action/simplex_regression.hpp"
#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "utils_internal/utils_action_numeric_policy.hpp"
#include "utils_internal/utils_small_dense.hpp"
#include "utils_internal/utils_stats.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace actionet {
    namespace numeric_policy = utils_internal::action_numeric_policy;

    namespace {
    // cor(X') without a centered copy of X: the covariance is summed over blocks of columns.
    // The blocks are fixed, so the result does not depend on the thread count. Constant rows
    // give NaN, as in arma::cor (including non-dyadic constants such as 1/3 whose row mean
    // differs from the stored entry by 1 ulp).
    arma::mat row_correlations(const arma::mat& X) {
        constexpr arma::uword kColumnsPerBlock = 4096;
        const arma::vec mean = arma::mean(X, 1);
        arma::mat cov(X.n_rows, X.n_rows, arma::fill::zeros);
        arma::mat centered;
        for (arma::uword begin = 0; begin < X.n_cols; begin += kColumnsPerBlock) {
            cancellation_point();
            centered = X.cols(begin, std::min(X.n_cols, begin + kColumnsPerBlock) - 1);
            centered.each_col() -= mean;
            cov += centered * centered.t();
        }
        arma::vec sd = arma::sqrt(cov.diag());
        const double noise_scale =
            8.0 * std::numeric_limits<double>::epsilon() * std::sqrt(static_cast<double>(X.n_cols));
        for (arma::uword r = 0; r < X.n_rows; ++r) {
            if (sd(r) <= noise_scale * std::abs(mean(r)) || X.row(r).min() == X.row(r).max()) {
                cov.row(r).zeros();
                cov.col(r).zeros();
                sd(r) = 0.0;
            }
        }
        return cov / (sd * sd.t());
    }

    // Indices of the archetypes that pass every filter.
    arma::uvec retained_archetypes(const arma::sp_mat& C_stacked, const arma::mat& H_stacked, double spec_th,
                                   int min_obs, const ExecutionPolicy& pol) {
        // row_correlations() checks the thread's token; pol may carry an explicit one.
        const CancellationScope scope(effective_token(pol));

        size_t total_archs = H_stacked.n_rows;
        throw_if(total_archs == 0 || H_stacked.n_cols == 0,
                 "collectArchetypes: H_stacked must be non-empty, got ", H_stacked.n_rows, " x ", H_stacked.n_cols);
        throw_if(C_stacked.n_cols != total_archs || C_stacked.n_rows != H_stacked.n_cols,
                 "collectArchetypes: C is ", C_stacked.n_rows, " x ", C_stacked.n_cols, " and H is ",
                 H_stacked.n_rows, " x ", H_stacked.n_cols, "; expected cells x archetypes and archetypes x cells");
        throw_if(std::isnan(spec_th), "collectArchetypes: specificity_threshold must not be NaN");
        throw_if(min_obs < 0, "collectArchetypes: min_observations must be non-negative, got ", min_obs);

        if (pol.verbose) {
            stdout_printf("Pruning %d archetypes:\n", (int)total_archs);
            FLUSH;
        }

        arma::mat backbone = row_correlations(H_stacked);
        // A constant H row has no variance, so its correlations are NaN. One such row
        // would make every row sum below NaN and switch the specificity test off.
        backbone.replace(arma::datum::nan, 0.0);
        backbone.diag().zeros();
        backbone.transform([](double val) { return (val < 0 ? 0 : val); });

        arma::vec pruned = arma::zeros(total_archs);

        // Barrat weighted transitivity via matrix operations.
        // For each node k: T(k) = sum_{i,j} [(w_ki + w_kj)/2] * [a_ik * a_kj * a_ji > 0] / [s(k)*(d(k)-1)]
        // where a = (backbone > 0) is the adjacency matrix.
        // The triangle indicator for node k over (i,j) is (A * A)(i,j) restricted to
        // pairs where a_ik and a_kj are nonzero. The full sum equals:
        //   sum_{i,j} w_ki * a_kj * t_ij  +  sum_{i,j} a_ki * w_kj * t_ij
        // where t_ij = a_ij (triangle closing edge), divided by 2.
        // This simplifies to: for each k, dot(backbone.row(k), (A * A).row(k)) * 2 / 2
        // which is backbone.row(k) * A * A.row(k)^T ... but we need to be more careful.
        //
        // Expanding: for fixed k, sum_{i,j} (w_ki + w_kj)/2 * a_ik * a_kj * a_ji
        //   = (1/2) * sum_{i,j} w_ki * a_ik * a_kj * a_ji  +  (1/2) * sum_{i,j} w_kj * a_ik * a_kj * a_ji
        //   = (1/2) * sum_i [w_ki * a_ik * sum_j(a_kj * a_ji)]  +  (1/2) * sum_j [w_kj * a_kj * sum_i(a_ik * a_ji)]
        //   = (1/2) * sum_i [w_ki * a_ik * (A * A^T)_{k,i}]      +  (1/2) * sum_j [w_kj * a_kj * (A^T * A)_{j,k}]
        //  Since A is symmetric (backbone is symmetric): A = A^T, so (A*A)_{k,i} = (A*A^T)_{k,i}
        //   = (1/2) * sum_i w_ki * a_ik * (A²)_{k,i}  +  (1/2) * sum_j w_kj * a_kj * (A²)_{j,k}
        //  And since backbone is symmetric: w_ki = w_ik, a_ik = a_ki, (A²)_{k,i} = (A²)_{i,k}
        //  Both terms are identical. So total = sum_i w_ki * a_ik * (A²)_{k,i}
        //  = sum_i backbone(k,i) * (A²)(k,i)  [since a_ik = (backbone(k,i)>0), and backbone already has the weight]
        //  But we need a_ik factor too. Since backbone(k,i) > 0 implies a_ik=1, and backbone(k,i)=0 implies the term vanishes:
        //  = sum_i backbone(k,i) * (A²)(k,i)  =  dot(backbone.row(k), (A²).row(k))

        arma::mat A_bin = arma::conv_to<arma::mat>::from(backbone > 0);
        arma::mat A2 = A_bin * A_bin;

        arma::vec s = arma::sum(backbone, 1);
        arma::vec d = arma::sum(A_bin, 1);
        arma::vec transitivity = arma::zeros(total_archs);
        for (size_t k = 0; k < total_archs; k++) {
            double denom = s(k) * (d(k) - 1);
            if (denom > 0)
                transitivity(k) = arma::dot(backbone.row(k), A2.row(k)) / denom;
        }

        // Without spread there are no z-scores, and nothing is less specific than the rest.
        arma::uvec nonspecific_idx;
        if (arma::stddev(transitivity) > 0.0) {
            nonspecific_idx = arma::find(zscore(transitivity) < spec_th);
            pruned(nonspecific_idx).ones();
        }
        if (pol.verbose) {
            stdout_printf("\tNon-specific archetypes: %d\n", (int)nonspecific_idx.n_elem);
            FLUSH;
        }
        // Release O(T^2) buffers before per-archetype checks to reduce peak RSS.
        A2.reset();
        A_bin.reset();
        backbone.reset();
        s.reset();
        d.reset();
        transitivity.reset();

        // One pass over the nonzero cells of each archetype: how many support it, and whether one of
        // them is a landmark, that is, among the closest cells to the archetype (its
        // projection on to the cell space).
        C_stacked.sync();
        std::vector<arma::uword> membership(total_archs);
        std::vector<unsigned char> has_landmark(total_archs);
        parallel_for_safe(0, static_cast<std::ptrdiff_t>(total_archs), pol, Schedule::Static(), [&](std::ptrdiff_t i) {
            const double* h = H_stacked.memptr() + i;
            const double h_max = H_stacked.row(i).max();
            arma::uword count = 0;
            bool landmark = false;
            for (arma::uword q = C_stacked.col_ptrs[i]; q < C_stacked.col_ptrs[i + 1]; ++q) {
                if (!(C_stacked.values[q] > numeric_policy::simplex_coefficient_support_tolerance)) continue;
                ++count;
                landmark = landmark ||
                           (h_max - h[C_stacked.row_indices[q] * total_archs]) < numeric_policy::landmark_proximity_tolerance;
            }
            membership[i] = count;
            has_landmark[i] = landmark;
        });

        int bad_archs = 0;
        int trivial_archs = 0;
        for (size_t i = 0; i < total_archs; i++) {
            if (!has_landmark[i]) { // Potentially noisy archetype
                pruned(i) = 1;
                bad_archs++;
            }
            if (membership[i] < (arma::uword)min_obs) {
                pruned(i) = 1;
                trivial_archs++;
            }
        }

        if (pol.verbose) {
            stdout_printf("\tUnreproducible archetypes: %d\n", bad_archs);
            stdout_printf("\tTrivial archetypes: %d\n", trivial_archs);
            FLUSH;
        }

        arma::uvec selected_archs = arma::find(pruned == 0);
        throw_if(selected_archs.is_empty(),
                 "ACTION: all archetypes were pruned; lower specificity_threshold or min_observations");
        return selected_archs;
    }
    } // namespace

    namespace {
    arma::sp_mat select_columns(const arma::sp_mat& X, const arma::uvec& columns) {
        X.sync();
        arma::uvec col_ptrs(columns.n_elem + 1, arma::fill::zeros);
        for (arma::uword i = 0; i < columns.n_elem; ++i)
            col_ptrs[i + 1] = col_ptrs[i] + (X.col_ptrs[columns[i] + 1] - X.col_ptrs[columns[i]]);
        arma::uvec rows(col_ptrs[columns.n_elem]);
        arma::vec values(rows.n_elem);
        for (arma::uword i = 0; i < columns.n_elem; ++i) {
            const arma::uword begin = X.col_ptrs[columns[i]], count = col_ptrs[i + 1] - col_ptrs[i];
            std::copy_n(X.row_indices + begin, count, rows.memptr() + col_ptrs[i]);
            std::copy_n(X.values + begin, count, values.memptr() + col_ptrs[i]);
        }
        return arma::sp_mat(rows, col_ptrs, values, X.n_rows, columns.n_elem);
    }

    // X * C. Each column of C mixes a few columns (cells) of X.
    arma::mat mix_columns(const arma::mat& X, const arma::sp_mat& C) {
        throw_if(X.n_cols != C.n_rows, "mix_columns: X has ", X.n_cols, " columns and C has ", C.n_rows, " rows");
        C.sync();
        arma::mat out(X.n_rows, C.n_cols, arma::fill::zeros);
        for (arma::uword i = 0; i < C.n_cols; ++i)
            for (arma::uword q = C.col_ptrs[i]; q < C.col_ptrs[i + 1]; ++q) {
                throw_if(C.row_indices[q] >= X.n_cols, "mix_columns: row index ", C.row_indices[q],
                         " out of range [0, ", X.n_cols, ")");
                utils_internal::small_dense::axpy(static_cast<int>(X.n_rows), C.values[q], X.colptr(C.row_indices[q]), 1,
                                                  out.colptr(i), 1, true);
            }
        return out;
    }
    } // namespace

    ResCollectArch collectArchetypes(const arma::mat& C_stacked, const arma::mat& H_stacked,
                                     double spec_th, int min_obs, const ExecutionPolicy& pol) {
        ResCollectArch results;
        results.selected_archs = retained_archetypes(arma::sp_mat(C_stacked), H_stacked, spec_th, min_obs, pol);
        results.C_stacked = C_stacked.cols(results.selected_archs);
        results.H_stacked = H_stacked.rows(results.selected_archs);
        return results;
    }

    ResCollectArchSparse collectArchetypes(const arma::sp_mat& C_stacked, arma::mat&& H_stacked,
                                           double spec_th, int min_obs, const ExecutionPolicy& pol) {
        ResCollectArchSparse results;
        results.selected_archs = retained_archetypes(C_stacked, H_stacked, spec_th, min_obs, pol);
        results.C_stacked = select_columns(C_stacked, results.selected_archs);
        if (results.selected_archs.n_elem == H_stacked.n_rows) {
            results.H_stacked = std::move(H_stacked);
            return results;
        }
        results.H_stacked = H_stacked.rows(results.selected_archs);
        H_stacked.reset();
        return results;
    }

    ResMergeArch
        mergeArchetypes(const arma::mat& S_r, const arma::mat& C_stacked, arma::mat& H_stacked,
                        const ExecutionPolicy& pol) {
        ResMergeArchSparse merged = mergeArchetypes(S_r, arma::sp_mat(C_stacked), H_stacked, pol);
        ResMergeArch output;
        output.selected_archetypes = std::move(merged.selected_archetypes);
        output.C_merged = arma::mat(merged.C_merged);
        output.H_merged = std::move(merged.H_merged);
        output.assigned_archetypes = std::move(merged.assigned_archetypes);
        return output;
    }

    ResMergeArchSparse
        mergeArchetypes(const arma::mat& S_r, const arma::sp_mat& C_stacked, arma::mat& H_stacked,
                        const ExecutionPolicy& pol) {
        throw_if(C_stacked.n_cols == 0, "mergeArchetypes: there are no archetypes to merge");
        throw_if(S_r.n_rows == 0 || S_r.n_cols == 0,
                 "mergeArchetypes: S_r must be non-empty, got ", S_r.n_rows, " x ", S_r.n_cols);
        throw_if(C_stacked.n_rows != S_r.n_cols,
                 "mergeArchetypes: C has ", C_stacked.n_rows, " rows (cells), expected ", S_r.n_cols);
        throw_if(H_stacked.n_rows != C_stacked.n_cols || H_stacked.n_cols != C_stacked.n_rows,
                 "mergeArchetypes: C is ", C_stacked.n_rows, " x ", C_stacked.n_cols, " and H is ",
                 H_stacked.n_rows, " x ", H_stacked.n_cols, "; expected cells x archetypes and archetypes x cells");
        if (pol.verbose) {
            stdout_printf("Merging %d archetypes:\n", (int)C_stacked.n_cols);
            FLUSH;
        }

        ResMergeArchSparse output;

        arma::rowvec col_sums = arma::sum(H_stacked, 0);
        col_sums.transform([](double val) { return (val > 0.0) ? val : 1.0; });
        H_stacked.each_row() /= col_sums;
        arma::mat H_arch = mix_columns(H_stacked, C_stacked);
        H_arch.replace(arma::datum::nan, 0); // replace each NaN with 0

        ResSPA SPA_out = runSPA(H_arch, (int)H_arch.n_cols);
        H_arch.reset(); // H_arch no longer needed; free before simplex regression
        arma::uvec candidates = SPA_out.selected_cols;
        arma::vec scores = SPA_out.column_norms;
        throw_if(candidates.is_empty() || !(arma::max(scores) > 0.0),
                 "mergeArchetypes: C and H have no archetype supported by a cell");
        double x1 = arma::sum(scores);
        double x2 = arma::sum(arma::square(scores));
        double ratio = (x1 * x1) / x2;
        if (x2 == 0.0 || !std::isfinite(ratio)) {
            const arma::vec scaled = scores / arma::max(scores);
            const double s1 = arma::sum(scaled);
            const double s2 = arma::sum(arma::square(scaled));
            ratio = (s1 * s1) / s2;
        }
        int arch_no = std::clamp<int>(static_cast<int>(std::llround(ratio)), 1, static_cast<int>(candidates.n_elem));
        candidates = candidates(arma::span(0, arch_no - 1));

        if (pol.verbose) {
            stdout_printf("Archetypes in merged set: %d\n", arch_no);
            FLUSH;
        }

        arma::sp_mat C_merged = select_columns(C_stacked, candidates);
        arma::mat W_r_merged = mix_columns(S_r, C_merged);
        arma::mat H_merged = runSimplexRegression(W_r_merged, S_r, false, pol);
        arma::uvec assigned_archetypes = arma::trans(arma::index_max(H_merged, 0));

        output.selected_archetypes = std::move(candidates);
        output.C_merged = std::move(C_merged);
        output.H_merged = std::move(H_merged);
        output.assigned_archetypes = std::move(assigned_archetypes);

        return (output);
    }

    ResMergeArch
        mergeArchetypes(const arma::mat& S_r, const arma::mat& C_stacked, arma::mat& H_stacked, int thread_no) {
        return mergeArchetypes(S_r, C_stacked, H_stacked, policy_from_thread_no(thread_no));
    }
} // namespace actionet
