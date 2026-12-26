// Active-set solvers and runSimplexRegression with reused workspaces: a solve reads nothing
// an earlier one left behind, and results do not depend on the overload or thread count.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_active_set

#include "action/simplex_regression.hpp"
#include "core/parallel.hpp"
#include "utils_internal/utils_active_set.hpp"
#include "utils_internal/utils_small_dense.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using actionet::ActiveSetWorkspace;
namespace policy = actionet::utils_internal::action_numeric_policy;

constexpr double kLambda = policy::simplex_l2_regularization;
constexpr double kEpsilon = policy::simplex_optimality_tolerance;

int g_tests_run = 0;
int g_tests_failed = 0;

void report(bool ok, const std::string& name) {
    ++g_tests_run;
    if (!ok) ++g_tests_failed;
    std::fprintf(stderr, "  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
}

bool bitwise_equal(const arma::mat& a, const arma::mat& b) {
    return a.n_rows == b.n_rows && a.n_cols == b.n_cols &&
           std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0;
}

// Oversized for every problem below, with every value poisoned.
ActiveSetWorkspace poisoned_workspace() {
    ActiveSetWorkspace ws;
    ws.reserve(200, 700);
    ws.Gplus.resize(700);
    ws.MRed.resize(200 * 201);
    ws.MTMRed.resize(700 * 201);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (std::vector<double>* v : {&ws.Gplus, &ws.r, &ws.A, &ws.xRed, &ws.gRed, &ws.GinvA,
                                   &ws.Ginvg, &ws.PRed, &ws.UB, &ws.UAiB, &ws.GRedinv, &ws.MRed, &ws.MTMRed}) {
        std::fill(v->begin(), v->end(), nan);
    }
    std::fill(ws.NASet.begin(), ws.NASet.end(), 1 << 20);
    std::fill(ws.NAMask.begin(), ws.NAMask.end(), static_cast<unsigned char>(255));
    return ws;
}

struct Problem {
    arma::mat A;  // unit-norm-ish design
    arma::mat B;  // targets: mixtures of columns of A plus noise, so several columns are active
};

Problem make_problem(arma::uword rows, arma::uword cols, arma::uword targets) {
    arma::arma_rng::set_seed(rows * 1000 + cols);
    Problem p;
    p.A = arma::normalise(arma::randn(rows, cols), 2, 0);
    const arma::mat weights = arma::normalise(arma::pow(arma::randu(cols, targets), 8), 1, 0);
    p.B = p.A * weights + 0.05 * arma::randn(rows, targets);
    return p;
}

void test_poisoned_workspace() {
    // Skinny, wide and square designs, and one above the inline-kernel limit (BLAS paths).
    const arma::uword shapes[][2] = {{12, 7}, {8, 600}, {20, 20}, {130, 140}, {3, 40}};
    ActiveSetWorkspace reused = poisoned_workspace();
    int max_active = 0;
    for (const auto& shape : shapes) {
        const Problem p = make_problem(shape[0], shape[1], 25);
        const arma::mat G = actionet::utils_internal::small_dense::gram(p.A, kLambda * kLambda);
        bool plain_ok = true, gram_ok = true;
        for (arma::uword i = 0; i < p.B.n_cols; ++i) {
            const arma::vec b = p.B.col(i);
            arma::vec x(p.A.n_cols);
            x.fill(arma::datum::nan);
            ActiveSetWorkspace poisoned = poisoned_workspace();
            for (ActiveSetWorkspace* ws : {&poisoned, &reused}) {
                actionet::activeSet_arma(p.A, b.memptr(), kLambda, kEpsilon, *ws, x.memptr());
                plain_ok &= bitwise_equal(x, actionet::activeSet_arma(p.A, b, kLambda, kEpsilon));
                actionet::activeSetS_arma(p.A, b.memptr(), G, kLambda, kEpsilon, *ws, x.memptr());
                gram_ok &= bitwise_equal(x, actionet::activeSetS_arma(p.A, b, G, kLambda, kEpsilon));
            }
            max_active = std::max(max_active, static_cast<int>(arma::accu(x > 1e-6)));
        }
        const std::string name = std::to_string(shape[0]) + " x " + std::to_string(shape[1]);
        report(plain_ok, name + ": activeSet_arma ignores the workspace's old contents");
        report(gram_ok, name + ": activeSetS_arma ignores the workspace's old contents");
    }
    report(max_active >= 5, "the problems have several active columns (" + std::to_string(max_active) + ")");
}

void test_regression_overloads() {
    const Problem p = make_problem(10, 15, 300);
    for (bool gram : {false, true}) {
        const std::string kind = gram ? "Gram" : "no Gram";
        const arma::mat expected = actionet::runSimplexRegression(p.A, p.B, gram);
        actionet::SimplexWorkspace ws;
        ws.solvers.push_back(poisoned_workspace());
        for (int threads : {1, 4}) {
            const actionet::ExecutionPolicy pol = actionet::policy_from_thread_no(threads);
            report(bitwise_equal(actionet::runSimplexRegression(p.A, p.B, gram, pol), expected),
                   kind + ": policy overload, " + std::to_string(threads) + " threads");
            arma::mat X(15, 300, arma::fill::value(arma::datum::nan));
            const double* memory = X.memptr();
            actionet::runSimplexRegression(p.A, p.B, gram, pol, ws, X);
            report(bitwise_equal(X, expected) && X.memptr() == memory,
                   kind + ": workspace overload writes in place, " + std::to_string(threads) + " threads");
        }
    }
}

// However the columns are split into blocks, the result is that of a loop over the columns
// followed by one normalization of the whole matrix.
void test_regression_blocks() {
    // Few and many columns, on both sides of the inline-kernel limit of 128.
    const arma::uword shapes[][3] = {{10, 15, 3}, {10, 15, 50}, {10, 15, 5000}, {150, 140, 60}, {150, 140, 1200}};
    for (const auto& shape : shapes) {
        const Problem p = make_problem(shape[0], shape[1], shape[2]);
        const arma::mat G = actionet::utils_internal::small_dense::gram(p.A, kLambda * kLambda);
        for (bool gram : {false, true}) {
            arma::mat expected(shape[1], shape[2]);
            for (arma::uword j = 0; j < shape[2]; ++j) {
                const arma::vec b = p.B.col(j);
                expected.col(j) = gram ? actionet::activeSetS_arma(p.A, b, G, kLambda, kEpsilon)
                                       : actionet::activeSet_arma(p.A, b, kLambda, kEpsilon);
            }
            actionet::utils_internal::small_dense::clamp_and_normalize_columns(expected);

            bool same = true;
            for (int threads : {1, 4, 8}) {
                const actionet::ExecutionPolicy pol = actionet::policy_from_thread_no(threads);
                same &= bitwise_equal(actionet::runSimplexRegression(p.A, p.B, gram, pol), expected);

                // Inside a region, on one of its threads, with and without help from the others.
                for (bool share : {false, true}) {
                    actionet::SimplexWorkspace ws;
                    arma::mat X;
                    actionet::ParallelGuard guard(pol);
                    #pragma omp parallel num_threads(threads)
                    {
                        actionet::ParallelGuard::Worker worker(guard);
                        #pragma omp for nowait schedule(static, 1)
                        for (int i = 0; i < threads; ++i) {
                            if (i == threads - 1)
                                worker.run([&] { actionet::runSimplexRegression(p.A, p.B, gram, pol, ws, X, share); });
                        }
                        worker.finish(/*help=*/share);
                    }
                    guard.rethrow();
                    same &= bitwise_equal(X, expected);
                }
            }
            report(same, std::to_string(shape[0]) + " x " + std::to_string(shape[1]) + ", " + std::to_string(shape[2]) +
                             " columns, " + (gram ? "Gram" : "no Gram") + ": the same bits for every split");
        }
    }
}

void test_failure_leaves_workspace_usable() {
    const Problem p = make_problem(3, 60, 50);
    for (int threads : {1, 4}) {
        const actionet::ExecutionPolicy pol = actionet::policy_from_thread_no(threads);
        actionet::SimplexWorkspace ws;
        arma::mat X;
        bool threw = false;
        try {
            actionet::runSimplexRegression(1e4 * p.A, 1e3 * p.B, false, pol, ws, X);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        actionet::runSimplexRegression(p.A, p.B, false, pol, ws, X);
        report(threw && bitwise_equal(X, actionet::runSimplexRegression(p.A, p.B, false)),
               "a full active set throws and the workspace stays usable, " + std::to_string(threads) + " threads");
    }
}

// A series of slowly changing targets, as one archetype sees across AA iterations: solves with
// a screen equal solves without one, and most full scans are skipped.
void test_screen_does_not_change_results() {
    for (const arma::uword p : {1100, 6000}) {
        const arma::uword m = 12;
        arma::arma_rng::set_seed(p);
        const arma::mat M = arma::normalise(arma::randn(m, p) + 0.5, 1, 0);
        arma::vec norms = arma::sqrt(arma::sum(arma::square(M), 0).t());
        const arma::vec start = 1.5 * M.col(3) + 0.05 * arma::randn(m), end = 1.5 * M.col(3) + 0.05 * arma::randn(m);

        actionet::GradientScreen screen;
        screen.reset(norms.max());
        ActiveSetWorkspace ws;
        arma::vec x(p), expected(p);
        bool same = true;
        for (int it = 0; it < 60; ++it) {
            const double weight = std::pow(0.8, it);
            const arma::vec b = weight * start + (1 - weight) * end;
            actionet::activeSet_arma(M, b.memptr(), kLambda, kEpsilon, ws, x.memptr(), &screen);
            actionet::activeSet_arma(M, b.memptr(), kLambda, kEpsilon, ws, expected.memptr());
            same &= bitwise_equal(x, expected);
        }
        const std::string counts = std::to_string(screen.n_scans) + " scans, " + std::to_string(screen.n_skipped) + " skipped";
        report(same, "p = " + std::to_string(p) + ": a screened solve equals an unscreened one");
        report(screen.n_skipped > 2 * screen.n_scans, "p = " + std::to_string(p) + ": most scans are skipped (" + counts + ")");

        // Unrelated targets: the screen is useless, and still harmless.
        same = true;
        for (int it = 0; it < 20; ++it) {
            const arma::vec b = arma::randn(m);
            actionet::activeSet_arma(M, b.memptr(), kLambda, kEpsilon, ws, x.memptr(), &screen);
            actionet::activeSet_arma(M, b.memptr(), kLambda, kEpsilon, ws, expected.memptr());
            same &= bitwise_equal(x, expected);
        }
        report(same, "p = " + std::to_string(p) + ": the same for unrelated targets");
    }
}

// Above the inline limit, normalizing column by column in place equals Armadillo's
// whole-matrix expressions.
void test_normalize_large_columns() {
    arma::arma_rng::set_seed(5);
    arma::mat M = arma::randn(135, 140);
    M.col(3).fill(-1.0);
    arma::mat expected = arma::clamp(M, 0.0, 1.0);
    expected = arma::normalise(expected, 1);
    actionet::utils_internal::small_dense::clamp_and_normalize_columns(M);
    report(bitwise_equal(M, expected), "clamp_and_normalize_columns equals clamp and normalise");
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running active-set workspace tests\n");

    test_poisoned_workspace();
    test_regression_overloads();
    test_regression_blocks();
    test_failure_leaves_workspace_usable();
    test_screen_does_not_change_results();
    test_normalize_large_columns();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
