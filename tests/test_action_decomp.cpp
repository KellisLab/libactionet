// decompACTION: the clamped k-range and per-k block offsets it reports, and
// per-k results that do not depend on loop order or thread count.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_action_decomp

#include "action/aa.hpp"
#include "action/action_decomp.hpp"
#include "action/spa.hpp"
#include "utils_internal/utils_parallel.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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

bool bitwise_equal(const arma::mat& a, const arma::mat& b) {
    return a.n_rows == b.n_rows && a.n_cols == b.n_cols &&
           std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0;
}

bool equal(const arma::uvec& a, const arma::uvec& b) {
    return a.n_elem == b.n_elem &&
           std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(arma::uword)) == 0;
}

// k x cells, nonnegative, unit L1 columns.
arma::mat reduced_input(arma::uword dims, arma::uword cells, arma::uword seed) {
    arma::arma_rng::set_seed(seed);
    return arma::normalise(arma::abs(arma::randn(dims, cells)), 1, 0);
}

std::string check_layout(const actionet::ResACTION& trace, int k_min, int k_max,
                         arma::uword n_cells) {
    if (trace.k_min != k_min || trace.k_max != k_max) {
        return "k range " + std::to_string(trace.k_min) + ".." + std::to_string(trace.k_max) +
               ", expected " + std::to_string(k_min) + ".." + std::to_string(k_max);
    }
    if (trace.col_offset.size() != static_cast<size_t>(k_max) + 1) {
        return "col_offset has " + std::to_string(trace.col_offset.size()) + " entries";
    }
    size_t expected = 0;
    for (int k = k_min; k <= k_max; ++k) {
        if (trace.col_offset[k] != expected) {
            return "col_offset[" + std::to_string(k) + "] = " +
                   std::to_string(trace.col_offset[k]) + ", expected " + std::to_string(expected);
        }
        if (trace.selected_cols(k).n_elem != static_cast<arma::uword>(k)) {
            return "selected_cols[" + std::to_string(k) + "] has " +
                   std::to_string(trace.selected_cols(k).n_elem) + " entries";
        }
        expected += k;
    }
    if (trace.C_stacked.n_rows != n_cells || trace.C_stacked.n_cols != expected ||
        trace.H_stacked.n_rows != expected || trace.H_stacked.n_cols != n_cells) {
        return "stacked shapes do not match sum(k_min..k_max) = " + std::to_string(expected);
    }
    return "";
}

void test_clamped_range() {
    // More dimensions than cells, so SPA can select up to n_cells columns.
    const arma::uword n_cells = 10;
    const arma::mat S_r = reduced_input(12, n_cells, 11);

    actionet::ResACTION trace = actionet::decompACTION(S_r, 1, n_cells + 5, 20, 1e-16, 1);
    std::string failure = check_layout(trace, 2, n_cells, n_cells);
    report(failure.empty(), "k_min=1, k_max=n+5 is reported as 2..n with matching offsets", failure);

    trace = actionet::decompACTION(S_r, 2, -1, 20, 1e-16, 1);
    failure = check_layout(trace, 2, n_cells, n_cells);
    report(failure.empty(), "k_max=-1 is reported as n_cells", failure);

    trace = actionet::decompACTION(S_r, 3, 6, 20, 1e-16, 1);
    failure = check_layout(trace, 3, 6, n_cells);
    report(failure.empty(), "an in-range request is reported unchanged", failure);
}

void test_clamp_to_rank() {
    const arma::uword n_cells = 40;
    const arma::mat S_r = reduced_input(6, n_cells, 12);
    for (int k_max : {-1, 6, 7, 40, 100}) {
        const std::string failure =
            check_layout(actionet::decompACTION(S_r, 2, k_max, 5, 1e-16, 2), 2, 6, n_cells);
        report(failure.empty(), "k_max = " + std::to_string(k_max) + " with 6 dimensions runs 2..6", failure);
    }

    // Cells are multiples of 3 basis vectors, so the residual is exactly 0 after 3 picks.
    arma::mat low_rank(6, n_cells, arma::fill::zeros);
    for (arma::uword j = 0; j < n_cells; ++j) low_rank(j % 3, j) = 1.0 + 0.01 * static_cast<double>(j);
    const std::string failure =
        check_layout(actionet::decompACTION(low_rank, 2, 6, 5, 1e-16, 2), 2, 3, n_cells);
    report(failure.empty(), "an exhausted residual lowers k_max to the rank", failure);

    // Generic low-rank input: rounding leaves a residual of about 1e-16 past the rank, never exactly 0.
    for (int rank : {2, 5, 9}) {
        const arma::mat mixed =
            arma::normalise(arma::mat(arma::randn(12, rank) * arma::randn(rank, 200)), 1, 0);
        const arma::vec residuals = actionet::runSPA(mixed, 12).column_norms;
        const std::string generic_failure =
            check_layout(actionet::decompACTION(mixed, 2, 12, 5, 1e-16, 2), 2, rank, mixed.n_cols);
        report(generic_failure.empty(), "generic input of rank " + std::to_string(rank) + " runs 2.." + std::to_string(rank),
               generic_failure + "; runSPA picked " + std::to_string(residuals.n_elem));
    }

    // A weak but real direction is kept: relative squared residual about 1e-8.
    arma::mat weak = reduced_input(6, 200, 13);
    weak.row(5) *= 1e-4;
    const std::string weak_failure =
        check_layout(actionet::decompACTION(weak, 2, 6, 5, 1e-16, 2), 2, 6, weak.n_cols);
    report(weak_failure.empty(), "a weak direction still counts towards the rank", weak_failure);

    for (const arma::mat* input : {&S_r, static_cast<const arma::mat*>(&low_rank)}) {
        bool threw = false;
        try {
            actionet::decompACTION(*input, 7, 9, 5, 1e-16, 1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        report(threw, "k_min above the clamped k_max throws");
    }
}

// Each level must equal SPA + AA run on its own, so neither the descending
// dynamic schedule nor the thread count can change the stacked outputs.
void test_levels_match_standalone() {
    const arma::mat S_r = reduced_input(15, 250, 90210);
    const int k_min = 2;
    const int k_max = 14;
    const int max_it = 40;
    const double tol = 1e-16;

    const actionet::ResACTION serial = actionet::decompACTION(S_r, k_min, k_max, max_it, tol, 1);
    const actionet::ResACTION threaded = actionet::decompACTION(S_r, k_min, k_max, max_it, tol, 4);

    std::string serial_failure;
    std::string threaded_failure;
    for (int k = k_min; k <= k_max; ++k) {
        arma::uvec selected;
        arma::field<arma::mat> aa;
        {
            actionet::OuterParallelRegionScope outer_parallel_scope;
            selected = actionet::runSPA(S_r, k).selected_cols;
            aa = actionet::runAA(S_r, S_r.cols(selected), max_it, tol);
        }
        for (const actionet::ResACTION* trace : {&serial, &threaded}) {
            const size_t off = trace->col_offset[k];
            const bool ok = equal(trace->selected_cols(k), selected) &&
                            bitwise_equal(trace->C_stacked.cols(off, off + k - 1), aa(0)) &&
                            bitwise_equal(trace->H_stacked.rows(off, off + k - 1), aa(1));
            std::string& failure = (trace == &serial) ? serial_failure : threaded_failure;
            if (!ok && failure.empty()) failure = "first mismatch at k = " + std::to_string(k);
        }
    }
    report(serial_failure.empty(), "1 thread: every level equals standalone SPA + AA", serial_failure);
    report(threaded_failure.empty(), "4 threads: every level equals standalone SPA + AA",
           threaded_failure);
    report(bitwise_equal(serial.C_stacked, threaded.C_stacked) &&
               bitwise_equal(serial.H_stacked, threaded.H_stacked),
           "1 and 4 threads give bitwise-identical stacked C and H");
}

// run_aa_job writes exactly its k columns and rows, whatever the leading dimensions and
// whatever an earlier job left in the workspace.
void test_aa_job() {
    const arma::mat S_r = reduced_input(9, 120, 77);
    const arma::uword n = S_r.n_cols, ldh = 17;
    const double fill = -7.0;
    actionet::AAWorkspace ws;
    bool results_ok = true, padding_ok = true;
    for (int k : {8, 3, 6}) {
        const arma::uvec init = actionet::runSPA(S_r, k).selected_cols;
        const arma::field<arma::mat> expected = actionet::runAA(S_r, S_r.cols(init), 25, 1e-16);

        // Stale output columns must be replaced.
        std::vector<actionet::SparseColumn> columns(k, actionet::SparseColumn{{0, 119}, {9.0, 9.0}});
        arma::mat C(n, k, arma::fill::zeros), H(ldh, n, arma::fill::value(fill));
        actionet::run_aa_job({S_r, init, 25, 1e-16, columns.data(), H.memptr(), ldh}, ws);
        for (int i = 0; i < k; ++i) {
            results_ok &= std::is_sorted(columns[i].rows.begin(), columns[i].rows.end()) && columns[i].rows.size() <= 10;
            for (std::size_t q = 0; q < columns[i].rows.size(); ++q) C(columns[i].rows[q], i) = columns[i].values[q];
        }
        results_ok &= bitwise_equal(C, expected(0)) && bitwise_equal(H.head_rows(k), expected(1));
        padding_ok &= arma::all(arma::vectorise(H.tail_rows(ldh - k)) == fill);
    }
    report(results_ok, "run_aa_job equals runAA with padded output and a reused workspace");
    report(padding_ok, "run_aa_job leaves the padding untouched");

    std::vector<actionet::SparseColumn> columns(3);
    arma::mat H(3, n);
    bool rejected = false;
    try {
        actionet::run_aa_job({S_r, arma::uvec{0, 1, 2}, 5, 1e-16, columns.data(), H.memptr(), 2}, ws);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    report(rejected, "run_aa_job rejects a leading dimension of H below k");
}

// Without an iteration the output would be all zeros, and a NaN tolerance never stops early.
void test_bad_settings_throw() {
    const arma::mat S_r = reduced_input(6, 40, 3);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::pair<int, double> settings[] = {{0, 1e-6}, {-1, 1e-6}, {5, nan}};
    int rejected = 0;
    for (const auto& [max_it, tol] : settings) {
        try {
            actionet::runAA(S_r, S_r.head_cols(3), max_it, tol);
        } catch (const std::invalid_argument&) {
            ++rejected;
        }
        for (int threads : {1, 4}) {  // from inside the k-loop
            try {
                actionet::decompACTION(S_r, 2, 5, max_it, tol, threads);
            } catch (const std::invalid_argument&) {
                ++rejected;
            }
        }
    }
    report(rejected == 9, "max_it < 1 and a NaN tolerance throw", std::to_string(rejected) + " of 9 calls threw");
}

// Enough cells for idle threads to help with the running levels: more threads than levels,
// fewer, and one must give the same bits.
void test_shared_levels() {
    const arma::mat S_r = reduced_input(8, 9000, 5);
    const actionet::ResACTION serial = actionet::decompACTION(S_r, 2, 5, 8, 1e-100, 1);
    for (int threads : {2, 3, 16}) {
        const actionet::ResACTION shared = actionet::decompACTION(S_r, 2, 5, 8, 1e-100, threads);
        report(bitwise_equal(serial.C_stacked, shared.C_stacked) && bitwise_equal(serial.H_stacked, shared.H_stacked),
               "4 levels on " + std::to_string(threads) + " threads equal 1 thread bitwise");
    }
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running decompACTION tests\n");

    test_clamped_range();
    test_clamp_to_rank();
    test_levels_match_standalone();
    test_aa_job();
    test_bad_settings_throw();
    test_shared_levels();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
