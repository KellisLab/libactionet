// collectArchetypes and mergeArchetypes: degenerate archetypes, empty results and
// the thread policy.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_action_post

#include "action/action_post.hpp"
#include "core/parallel.hpp"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

int g_tests_run = 0;
int g_tests_failed = 0;

void report(bool ok, const std::string& name, const std::string& details = "") {
    ++g_tests_run;
    if (!ok) ++g_tests_failed;
    std::fprintf(stderr, "  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok && !details.empty()) std::fprintf(stderr, "        %s\n", details.c_str());
}

bool equal(const arma::uvec& a, const arma::uvec& b) {
    return a.n_elem == b.n_elem && arma::accu(a != b) == 0;
}

std::string join(const arma::uvec& v) {
    std::string out;
    for (arma::uword x : v) out += std::to_string(x) + " ";
    return out;
}

struct Stacked {
    arma::mat C;  // cells x archetypes
    arma::mat H;  // archetypes x cells
};

// Ten archetypes with one common profile, and one with the opposite profile, which has no
// positive correlations and is therefore the only non-specific one.  Every archetype is
// supported by its own landmark cell.
Stacked similar_archetypes_and_one_outlier() {
    const arma::uword n_similar = 10, n_cells = 60;
    arma::arma_rng::set_seed(4);
    const arma::rowvec profile = arma::linspace<arma::rowvec>(0.2, 0.6, n_cells);
    Stacked s;
    s.H = arma::repmat(profile, n_similar + 1, 1) + 0.02 * arma::randu(n_similar + 1, n_cells);
    s.H.row(n_similar) = 0.8 - profile;
    s.C.zeros(n_cells, n_similar + 1);
    for (arma::uword i = 0; i <= n_similar; ++i) s.C(s.H.row(i).index_max(), i) = 1.0;
    return s;
}

Stacked with_constant_row(const Stacked& s) {
    Stacked out;
    out.H = arma::join_cols(s.H, arma::rowvec(s.H.n_cols).fill(0.5));
    out.C = arma::join_rows(s.C, arma::vec(s.C.n_rows, arma::fill::zeros));
    out.C(0, out.C.n_cols - 1) = 1.0;
    return out;
}

void test_constant_row_does_not_disable_pruning() {
    const double spec_th = -1.5;
    Stacked s = similar_archetypes_and_one_outlier();
    const arma::uvec expected = arma::regspace<arma::uvec>(0, 9);

    const arma::uvec reference = actionet::collectArchetypes(s.C, s.H, spec_th, 1).selected_archs;
    report(equal(reference, expected), "the outlier is pruned", "kept " + join(reference));

    Stacked c = with_constant_row(s);
    const arma::uvec kept = actionet::collectArchetypes(c.C, c.H, spec_th, 1).selected_archs;
    report(equal(kept, expected), "a constant H row does not switch the specificity test off", "kept " + join(kept));

    Stacked non_dyadic = s;
    non_dyadic.H = arma::join_cols(s.H, arma::rowvec(s.H.n_cols).fill(1.0 / 3.0));
    non_dyadic.C = arma::join_rows(s.C, arma::vec(s.C.n_rows, arma::fill::zeros));
    non_dyadic.C(0, non_dyadic.C.n_cols - 1) = 1.0;
    const arma::uvec kept_third = actionet::collectArchetypes(non_dyadic.C, non_dyadic.H, spec_th, 1).selected_archs;
    report(equal(kept_third, expected), "a non-dyadic constant H row (1/3) is also uncorrelated",
           "kept " + join(kept_third));
}

// The dense and sparse overloads and every thread count give the same bits; the sparse one
// frees H.
void test_overloads_agree() {
    const Stacked s = with_constant_row(similar_archetypes_and_one_outlier());
    for (double spec_th : {-1.5, -100.0}) {  // prunes the outlier, prunes nothing
        const actionet::ResCollectArch expected = actionet::collectArchetypes(s.C, s.H, spec_th, 1);
        for (int threads : {1, 4}) {
            Stacked m = s;
            const actionet::ResCollectArchSparse got = actionet::collectArchetypes(
                arma::sp_mat(m.C), std::move(m.H), spec_th, 1, actionet::policy_from_thread_no(threads));
            report(equal(got.selected_archs, expected.selected_archs) &&
                       arma::approx_equal(arma::mat(got.C_stacked), expected.C_stacked, "absdiff", 0.0) &&
                       arma::approx_equal(got.H_stacked, expected.H_stacked, "absdiff", 0.0) && m.H.is_empty(),
                   "the sparse overload agrees and frees H: kept " + std::to_string(got.selected_archs.n_elem) + ", " +
                       std::to_string(threads) + " threads");
        }
    }
    Stacked bad = s;
    bad.C.shed_col(0);
    bool threw = false;
    try {
        actionet::collectArchetypes(bad.C, bad.H);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    report(threw, "mismatched C and H are rejected");
}

void test_equal_transitivity_prunes_nothing() {
    // Two identical profiles: both transitivities are 0, so there is no spread to score.
    arma::mat H = {{0.1, 0.5, 0.9}, {0.1, 0.5, 0.9}};
    arma::mat C(3, 2, arma::fill::zeros);
    C.row(2).ones();
    const arma::uvec kept = actionet::collectArchetypes(C, H, 1.0, 1).selected_archs;
    report(kept.n_elem == 2, "no archetype is non-specific without spread, at any threshold", "kept " + join(kept));
}

template <class F>
void expect_invalid_argument(F&& f, const std::string& needle, const std::string& name) {
    std::string what = "nothing was thrown";
    bool ok = false;
    try {
        f();
    } catch (const std::invalid_argument& e) {
        what = e.what();
        ok = what.find(needle) != std::string::npos;
    }
    report(ok, name, what);
}

void test_empty_results_throw() {
    Stacked s = similar_archetypes_and_one_outlier();
    expect_invalid_argument([&] { actionet::collectArchetypes(s.C, s.H, -3.0, 1000); },
                            "all archetypes were pruned", "an all-pruned input throws");

    const arma::mat S_r(4, s.C.n_rows, arma::fill::randu);
    arma::mat no_C(s.C.n_rows, 0), no_H(0, s.C.n_rows);
    expect_invalid_argument([&] { actionet::mergeArchetypes(S_r, no_C, no_H); }, "no archetypes",
                            "merging nothing throws");
    arma::mat zero_C(arma::size(s.C), arma::fill::zeros);
    expect_invalid_argument([&] { actionet::mergeArchetypes(S_r, zero_C, s.H); }, "no archetype supported",
                            "merging archetypes without cells throws");

    expect_invalid_argument([&] { actionet::collectArchetypes(s.C, s.H, arma::datum::nan, 1); }, "NaN",
                            "collectArchetypes rejects NaN specificity_threshold");
    expect_invalid_argument([&] { actionet::collectArchetypes(s.C, s.H, -3.0, -1); }, "non-negative",
                            "collectArchetypes rejects negative min_observations");
    arma::mat H_transposed = s.H.t();
    expect_invalid_argument([&] { actionet::mergeArchetypes(S_r, s.C, H_transposed); }, "expected cells x archetypes",
                            "mergeArchetypes rejects transposed H_stacked");
    arma::mat H_tiny = s.H;
    arma::mat C_tiny = s.C * 1e-60;
    const actionet::ResMergeArch tiny_out = actionet::mergeArchetypes(S_r, C_tiny, H_tiny, 1);
    report(!tiny_out.selected_archetypes.is_empty(), "mergeArchetypes handles sub-1e-100 score squares without NaN");
}

void test_merge_policy() {
    const Stacked s = similar_archetypes_and_one_outlier();
    const arma::mat S_r(4, s.C.n_rows, arma::fill::randu);
    arma::mat H1 = s.H, H4 = s.H, H_int = s.H;
    const actionet::ResMergeArch one = actionet::mergeArchetypes(S_r, s.C, H1, actionet::policy_from_thread_no(1));
    const actionet::ResMergeArch four = actionet::mergeArchetypes(S_r, s.C, H4, actionet::policy_from_thread_no(4));
    const actionet::ResMergeArch shim = actionet::mergeArchetypes(S_r, s.C, H_int, 1);
    report(arma::approx_equal(one.H_merged, four.H_merged, "absdiff", 0.0) &&
               arma::approx_equal(one.H_merged, shim.H_merged, "absdiff", 0.0) &&
               equal(one.assigned_archetypes, four.assigned_archetypes),
           "1 thread, 4 threads and the int overload agree bitwise");
    report(arma::approx_equal(arma::sum(H1, 0), arma::rowvec(H1.n_cols, arma::fill::ones), "absdiff", 1e-12),
           "H_stacked is normalized in place");
}

// The token in the policy reaches every step of collectArchetypes, the correlations included.
void test_collect_cancellation() {
    const Stacked s = similar_archetypes_and_one_outlier();
    const actionet::CancellationToken cancelled;
    cancelled.request();
    actionet::ExecutionPolicy pol = actionet::policy_from_thread_no(1);
    pol.cancel = &cancelled;
    bool stopped = false;
    try {
        actionet::collectArchetypes(s.C, s.H, -1.5, 1, pol);
    } catch (const actionet::Cancelled&) {
        stopped = true;
    }
    report(stopped, "a cancelled token stops collectArchetypes");

    // The correlations are summed over 20 blocks of 4096 cells, with a check before each. The
    // rest checks about once per archetype, which is far fewer.
    const arma::uword n_blocks = 20;
    Stacked wide;
    wide.H = arma::repmat(s.H, 1, n_blocks * 4096 / s.H.n_cols + 1).eval().head_cols(n_blocks * 4096);
    wide.C.zeros(wide.H.n_cols, s.C.n_cols);
    wide.C.head_rows(s.C.n_rows) = s.C;
    int polls = 0;
    const actionet::CancellationToken counting([&] { ++polls; return false; }, std::chrono::milliseconds(0));
    pol.cancel = &counting;
    actionet::collectArchetypes(wide.C, wide.H, -1.5, 1, pol);
    report(polls >= static_cast<int>(n_blocks), "the correlations check the policy's token",
           std::to_string(polls) + " polls");
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running ACTION post-processing tests\n");

    test_constant_row_does_not_disable_pruning();
    test_equal_transitivity_prunes_nothing();
    test_overloads_agree();
    test_empty_results_throw();
    test_merge_policy();
    test_collect_cancellation();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
