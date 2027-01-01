#include "network/label_propagation.hpp"
#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "tools/enrichment.hpp"
#include "tools/matrix_transform.hpp"

namespace actionet {
    namespace {
    // Convert a label vector to a one-hot indicator matrix (columns = unique non-negative labels).
    arma::mat one_hot_encoding(const arma::vec& V) {
        int n = V.n_elem;

        arma::vec vals = arma::unique(V);

        arma::uvec idx = arma::find(0 <= vals);
        vals = vals(idx);

        int k = vals.n_elem;
        arma::mat M = arma::zeros(n, k);
        for (int i = 0; i < k; i++) {
            arma::uvec idx = arma::find(V == vals(i));
            for (int j = 0; j < idx.n_elem; j++) {
                M(idx(j), i) = 1;
            }
        }

        return M;
    }
    } // anonymous namespace

    arma::vec runLPA(const arma::sp_mat& G, const arma::vec& labels, double lambda, int iters, double sig_threshold,
                     arma::uvec fixed_labels, int thread_no) {
        return runLPA(G, labels, lambda, iters, sig_threshold, std::move(fixed_labels),
                      policy_from_thread_no(thread_no));
    }

    arma::vec runLPA(const arma::sp_mat& G, const arma::vec& labels, double lambda, int iters, double sig_threshold,
                     arma::uvec fixed_labels, const ExecutionPolicy& pol) {
        const CancellationScope scope(effective_token(pol));
        int n = G.n_rows;
        throw_if(!arma::any(labels >= 0), "runLPA: no cell has a label (all labels are negative)");

        arma::vec updated_labels = labels;

        arma::sp_mat H = G;
        // diag().fill() merges CSC arrays. Element-wise diagonal updates that
        // erase entries (lambda == 0) copy H into Armadillo's std::map cache.
        H.diag().fill(lambda); // add "inertia"
        normalizeGraph(H, 1); // row-normalize in-place
        H *= n;

        int it;
        for (it = 0; it < iters; it++) {
            cancellation_point();
            if (pol.verbose) {
                stdout_printf("\rLPA iteration %d/%d", it, iters);
                FLUSH;
            }

            arma::vec vals = arma::unique(updated_labels);
            arma::uvec idx = arma::find(0 <= vals);
            vals = vals(idx);

            arma::mat M = one_hot_encoding(updated_labels);

            arma::mat logPvals = computeGraphLabelEnrichment(H, M, pol);

            arma::vec max_sig = arma::max(logPvals, 1);
            arma::vec new_labels = vals(arma::index_max(logPvals, 1));

            // Only update vertices with significant enrichment in their neighborhood
            arma::uvec sig_idx = arma::find(sig_threshold < max_sig);
            updated_labels(sig_idx) = new_labels(sig_idx);

            // revert-back the vertices that need to be fixed
            updated_labels(fixed_labels) = labels(fixed_labels);
        }
        if (pol.verbose) {
            stdout_printf("\rLPA iteration %d/%d\n", it, iters);
            FLUSH;
        }

        return (updated_labels);
    }
} // namespace actionet
