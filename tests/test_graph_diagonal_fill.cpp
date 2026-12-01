// Diagonal handling on graphs with isolated nodes: normalizeGraph's fill of
// empty rows/columns and runLPA's inertia diagonal, each compared bitwise
// against an element-wise reference implementation. normalizeGraph must also
// return its result in the CSC arrays, which the Python bindings copy without
// calling sync().
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_graph_diagonal_fill

#include "network/label_propagation.hpp"
#include "tools/enrichment.hpp"
#include "tools/matrix_transform.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

int g_tests_run = 0;
int g_tests_failed = 0;

void report(bool ok, const std::string& name, const std::string& details = "") {
    ++g_tests_run;
    if (ok) {
        std::fprintf(stderr, "  PASS  %s\n", name.c_str());
    } else {
        ++g_tests_failed;
        std::fprintf(stderr, "  FAIL  %s\n", name.c_str());
        if (!details.empty()) {
            std::fprintf(stderr, "        %s\n", details.c_str());
        }
    }
}

// Same shape, same stored entries in the same order, bitwise-equal values.
std::string sparse_mismatch(const arma::sp_mat& a, const arma::sp_mat& b) {
    a.sync();
    b.sync();
    if (a.n_rows != b.n_rows || a.n_cols != b.n_cols) return "shape differs";
    if (a.n_nonzero != b.n_nonzero) {
        return "nnz " + std::to_string(a.n_nonzero) + " vs " + std::to_string(b.n_nonzero);
    }
    if (std::memcmp(a.col_ptrs, b.col_ptrs, (a.n_cols + 1) * sizeof(arma::uword)) != 0)
        return "col_ptrs differ";
    if (std::memcmp(a.row_indices, b.row_indices, a.n_nonzero * sizeof(arma::uword)) != 0)
        return "row_indices differ";
    if (std::memcmp(a.values, b.values, a.n_nonzero * sizeof(double)) != 0)
        return "values differ";
    return "";
}

// Pending element-wise edits live in Armadillo's std::map cache; n_nonzero
// already counts them, the CSC arrays do not until sync().
bool csc_holds_all_entries(const arma::sp_mat& X) {
    return X.col_ptrs[X.n_cols] == X.n_nonzero;
}

// Every 7th node is isolated. When directed, every 13th node is also a sink
// (empty column) and every 17th a source (empty row). A few other nodes keep a
// self-loop.
arma::sp_mat graph_with_isolated_nodes(arma::uword n, arma::uword seed, bool symmetric) {
    arma::arma_rng::set_seed(seed);
    arma::mat D(arma::sprandu<arma::sp_mat>(n, n, 0.05));
    if (symmetric) D = D + D.t();
    D.diag().zeros();
    for (arma::uword i = 0; i < n; ++i) {
        if (i % 7 == 0) {
            D.row(i).zeros();
            D.col(i).zeros();
        } else if (!symmetric && i % 13 == 5) {
            D.col(i).zeros();
        } else if (!symmetric && i % 17 == 3) {
            D.row(i).zeros();
        } else if (i % 11 == 4) {
            D(i, i) = 0.25;
        }
    }
    return arma::sp_mat(D);
}

// Unit-normalize columns (dim 0) or rows (dim 1), then set the diagonal of
// every empty column/row to 1 by element assignment.
arma::sp_mat reference_normalize(arma::sp_mat X, unsigned int dim) {
    arma::vec sums = arma::zeros(dim == 0 ? X.n_cols : X.n_rows);
    for (arma::sp_mat::const_iterator it = X.begin(); it != X.end(); ++it)
        sums[dim == 0 ? it.col() : it.row()] += std::abs(*it);

    const arma::uvec zidx = arma::find(sums == 0);
    sums.transform([](double val) { return (val == 0 ? 1 : val); });

    for (arma::sp_mat::iterator it = X.begin(); it != X.end(); ++it)
        (*it) /= sums[dim == 0 ? it.col() : it.row()];

    for (arma::uword i = 0; i < zidx.n_elem; ++i) X(zidx(i), zidx(i)) = 1.0;
    return X;
}

arma::mat one_hot_encoding(const arma::vec& V) {
    arma::vec vals = arma::unique(V);
    vals = vals(arma::find(0 <= vals));
    arma::mat M = arma::zeros(V.n_elem, vals.n_elem);
    for (arma::uword i = 0; i < vals.n_elem; ++i) {
        const arma::uvec idx = arma::find(V == vals(i));
        for (arma::uword j = 0; j < idx.n_elem; ++j) M(idx(j), i) = 1;
    }
    return M;
}

// runLPA with the inertia diagonal set by element-wise scaling.
arma::vec reference_lpa(const arma::sp_mat& G, const arma::vec& labels, double lambda,
                        int iters, double sig_threshold) {
    arma::vec updated_labels = labels;

    arma::sp_mat H = G;
    H.diag().ones();
    H.diag() *= lambda;
    H = reference_normalize(H, 1);
    H *= static_cast<double>(G.n_rows);

    for (int it = 0; it < iters; ++it) {
        arma::vec vals = arma::unique(updated_labels);
        vals = vals(arma::find(0 <= vals));

        const arma::mat logPvals =
            actionet::computeGraphLabelEnrichment(H, one_hot_encoding(updated_labels), 1);
        const arma::vec max_sig = arma::max(logPvals, 1);
        const arma::vec new_labels = vals(arma::index_max(logPvals, 1));

        const arma::uvec sig_idx = arma::find(sig_threshold < max_sig);
        updated_labels(sig_idx) = new_labels(sig_idx);
    }
    return updated_labels;
}

void test_normalize_graph_fill() {
    for (bool symmetric : {true, false}) {
        const arma::sp_mat G = graph_with_isolated_nodes(200, symmetric ? 11 : 12, symmetric);
        const std::string tag = symmetric ? "symmetric" : "directed";

        for (int norm_method : {0, 1}) {
            const arma::sp_mat expected = reference_normalize(G, norm_method);

            arma::sp_mat out = G;
            actionet::normalizeGraph(out, norm_method);
            report(csc_holds_all_entries(out),
                   "normalizeGraph(" + std::to_string(norm_method) + ") on " + tag +
                       " graph returns the fill in the CSC arrays");
            std::string failure = sparse_mismatch(out, expected);
            report(failure.empty(),
                   "normalizeGraph(" + std::to_string(norm_method) + ") on " + tag +
                       " graph with isolated nodes equals element-wise fill",
                   failure);

            arma::sp_mat fused = G;
            arma::vec col_sums;
            actionet::normalizeGraph(fused, norm_method, col_sums);
            report(csc_holds_all_entries(fused),
                   "fused normalizeGraph(" + std::to_string(norm_method) + ") on " + tag +
                       " graph returns the fill in the CSC arrays");
            failure = sparse_mismatch(fused, expected);
            report(failure.empty(),
                   "fused normalizeGraph(" + std::to_string(norm_method) + ") on " + tag +
                       " graph equals element-wise fill",
                   failure);
        }
    }

    arma::sp_mat stale = graph_with_isolated_nodes(60, 14, true);
    stale(7, 7) = 1.0;
    report(!csc_holds_all_entries(stale),
           "control: element-wise insertion leaves the CSC arrays behind");

    const arma::sp_mat connected = graph_with_isolated_nodes(60, 13, true) + arma::speye(60, 60);
    arma::sp_mat out = connected;
    actionet::normalizeGraph(out, 0);
    const std::string failure = sparse_mismatch(out, reference_normalize(connected, 0));
    report(failure.empty(), "normalizeGraph without empty columns is unchanged", failure);
}

void test_lpa_inertia_diagonal() {
    for (bool symmetric : {true, false}) {
        const arma::sp_mat G = graph_with_isolated_nodes(200, symmetric ? 21 : 22, symmetric);
        const std::string tag = symmetric ? "symmetric" : "directed";

        arma::arma_rng::set_seed(777);
        arma::vec labels = arma::floor(arma::randu(G.n_rows) * 5);
        for (arma::uword i = 1; i < labels.n_elem; i += 9) labels(i) = -1;

        for (double lambda : {0.0, 0.5, 1.0}) {
            const arma::vec expected = reference_lpa(G, labels, lambda, 3, 0.5);
            const arma::vec out = actionet::runLPA(G, labels, lambda, 3, 0.5, arma::uvec(), 1);
            const bool ok = out.n_elem == expected.n_elem &&
                            std::memcmp(out.memptr(), expected.memptr(),
                                        out.n_elem * sizeof(double)) == 0;
            const arma::uword changed = arma::accu(out != labels);
            report(ok,
                   "runLPA(lambda=" + std::to_string(lambda) + ") on " + tag +
                       " graph equals element-wise inertia diagonal (" +
                       std::to_string(changed) + " labels updated)");
        }
    }
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running graph diagonal fill tests\n");

    test_normalize_graph_fill();
    test_lpa_inertia_diagonal();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
