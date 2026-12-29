// Kernels for tall, narrow matrices (kernels/dense_kernels.hpp), against Armadillo.
//
// Engine::Team must also be bitwise identical for every thread count, with full teams
// (min_parallel_work = 1) and with the default rule. Lanczos is built on these kernels, so its
// result on sparse input must be bitwise identical for every thread count too.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_dense_kernels

#include "decomposition/matrix_operator.hpp"
#include "decomposition/right_filtered_operator.hpp"
#include "decomposition/svd_halko.hpp"
#include "kernels/dense_kernels.hpp"
#include "utils_internal/utils_decomp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

namespace {

namespace kn = actionet::kernels;
using kn::Engine;

int g_tests_run = 0;
int g_tests_failed = 0;

void report(bool ok, const std::string& name, const std::string& details = "") {
    ++g_tests_run;
    if (!ok) ++g_tests_failed;
    std::fprintf(stderr, "  %s  %s%s\n", ok ? "PASS" : "FAIL", name.c_str(),
                 ok || details.empty() ? "" : ("  [" + details + "]").c_str());
}

std::string num(double x) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3e", x);
    return buf;
}

double max_abs(const arma::mat& X) { return X.is_empty() ? 0.0 : arma::abs(X).max(); }

bool bitwise(const arma::mat& a, const arma::mat& b) {
    return arma::size(a) == arma::size(b) &&
           (a.is_empty() || std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0);
}

// 0: the default rule. Otherwise a team of n for every operation.
actionet::ExecutionPolicy threads(int n) {
    actionet::ExecutionPolicy pol;
    pol.n_threads = n;
    if (n > 0) pol.min_parallel_work = 1;
    return pol;
}
const int kThreadCounts[] = {0, 1, 2, 7, 16};

// f(out, engine, policy) must be close to want, and the same bits on every team.
void check(const std::string& name, const arma::mat& want, double tol,
           const std::function<void(arma::mat&, Engine, const actionet::ExecutionPolicy&)>& f, bool blas = true) {
    arma::mat first;
    bool same = true;
    for (const int t : kThreadCounts) {
        arma::mat out;
        f(out, Engine::Team, threads(t));
        if (t == 0) first = out;
        same = same && bitwise(out, first);
    }
    double err = max_abs(first - want);
    if (blas) {
        arma::mat out;
        f(out, Engine::Blas, {});
        err = std::max(err, max_abs(out - want));
    }
    report(same && err <= tol, name, same ? num(err) : "depends on the thread count");
}

void test_kernels() {
    // Below, at and above one block of 1024 rows, and several blocks.
    for (const arma::uword m : {arma::uword(1), arma::uword(5), arma::uword(1023), arma::uword(1024), arma::uword(1025),
                                arma::uword(20001)}) {
        for (const arma::uword k : {arma::uword(0), arma::uword(1), arma::uword(3), arma::uword(4), arma::uword(37)}) {
            const std::string shape = std::to_string(m) + " x " + std::to_string(k);
            const arma::mat A = actionet::randNorm(m, k, 1 + m + k);
            const arma::vec y = actionet::randNorm(m, 1, 2), x = actionet::randNorm(k, 1, 3);
            const arma::mat W = actionet::randNorm(k, 5, 5);
            const double tol = 1e-13 * static_cast<double>(m + k + 1);

            check("gemv_add " + shape, y + A * x, tol, [&](arma::mat& out, Engine, const auto& pol) {
                out = y;
                kn::gemv_add(A, x.memptr(), out.memptr(), pol);
            }, false);
            check("gemm_small " + shape, k == 0 ? arma::mat(m, 5, arma::fill::zeros) : arma::mat(A * W), tol,
                  [&](arma::mat& out, Engine engine, const auto& pol) {
                      out.set_size(m, 5);
                      kn::gemm_small(A, W, out.memptr(), engine, pol);
                  });
            check("norm2, scaled_copy " + shape, arma::join_cols(arma::vec{arma::norm(y)}, -2.5 * y), tol,
                  [&](arma::mat& out, Engine engine, const auto& pol) {
                      out.set_size(m + 1, 1);
                      out(0) = kn::norm2(y.memptr(), static_cast<std::int64_t>(m), engine, pol);
                      kn::scaled_copy(y.memptr(), static_cast<std::int64_t>(m), -2.5, out.memptr() + 1, engine, pol);
                  });
            const arma::vec t = A.t() * y;
            const arma::vec rest = y - A * t;
            check("project_out " + shape, arma::join_cols(arma::join_cols(arma::vec{arma::norm(rest)}, t), rest), 40 * tol * (1 + max_abs(t)),
                  [&](arma::mat& out, Engine engine, const auto& pol) {
                      out.set_size(1 + k + m, 1);
                      std::copy_n(y.memptr(), m, out.memptr() + 1 + k);
                      out(0) = kn::project_out(A, out.memptr() + 1 + k, out.memptr() + 1, engine, pol);
                  });
        }
    }

    // Multi-tile gemm_small (A.cols > 48 and W.cols > 64, including column remainders 4/2/1 and ColumnMajor sub-views).
    struct GemmShape {
        arma::uword m, k, n;
    };
    for (const GemmShape shape_dim : std::vector<GemmShape>{{1300, 73, 70}, {2050, 100, 67}}) {
        const arma::uword m = shape_dim.m, k = shape_dim.k, n = shape_dim.n;
        const arma::mat A = actionet::randNorm(m, k, 101 + m + k);
        const arma::mat W = actionet::randNorm(k, n + 3, 202 + k + n);
        const arma::mat W_sub = W.head_cols(n);
        const double tol = 1e-12 * static_cast<double>(k + 1);
        const std::string shape = std::to_string(m) + " x " + std::to_string(k) + " x " + std::to_string(n);
        check("gemm_small multi-tile " + shape, A * W_sub, tol, [&](arma::mat& out, Engine engine, const auto& pol) {
            out.set_size(m, n);
            kn::gemm_small(A, kn::ColumnMajor(W.memptr(), static_cast<std::int64_t>(k), static_cast<std::int64_t>(n)),
                           out.memptr(), engine, pol);
        });
    }

    // gemm_small inner-dimension mismatch throws std::invalid_argument.
    {
        const arma::mat A = actionet::randNorm(10, 4, 1);
        const arma::mat W = actionet::randNorm(5, 3, 2);
        arma::mat Y(10, 3);
        bool threw = false;
        try {
            kn::gemm_small(A, W, Y.memptr(), Engine::Team);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        report(threw, "gemm_small rejects mismatched inner dimensions");
    }

    // project_out with X.rows == 0 and X.cols == 5 zeroes t and returns 0.0 for both engines.
    for (const Engine engine : {Engine::Team, Engine::Blas}) {
        arma::vec t(5, arma::fill::value(3.25));
        const double norm = kn::project_out(kn::ColumnMajor(nullptr, 0, 5), nullptr, t.memptr(), engine);
        const std::string ename = engine == Engine::Team ? "Team" : "Blas";
        report(norm == 0.0 && max_abs(t) == 0.0, "project_out with 0 rows zeroes t (" + ename + ")");
    }
}

void test_divided_copy_and_right_solve() {
    const arma::vec x = actionet::randNorm(3000, 1, 31);
    // 1 / 1e-310 overflows, so the second case must divide.
    for (const double s : {-2.5, 1e-310}) {
        const arma::vec scaled = x * s;
        check("divided_copy by " + num(s), x, s == 1e-310 ? 1e-12 : 1e-15, [&](arma::mat& out, Engine engine, const auto& pol) {
            out.set_size(3000, 1);
            kn::divided_copy(scaled.memptr(), 3000, s, out.memptr(), engine, pol);
        });
    }

    for (const arma::uword l : {arma::uword(1), arma::uword(6), arma::uword(13)}) {
        const arma::mat Y = actionet::randNorm(3000, l, 32 + l);
        arma::mat R = arma::trimatu(actionet::randNorm(l, l, 33)) + 4.0 * arma::eye<arma::mat>(l, l);
        const arma::mat product = Y * R;
        if (l > 1) R(l - 1, 0) = std::numeric_limits<double>::quiet_NaN();  // below the diagonal: not read
        check("right_solve_upper, " + std::to_string(l) + " columns", Y, 1e-12, [&](arma::mat& out, Engine engine, const auto& pol) {
            out = product;
            kn::right_solve_upper(out, R, engine, pol);
        });
    }
    arma::mat Y(5, 3, arma::fill::ones);
    bool threw = false;
    try {
        kn::right_solve_upper(Y, arma::mat(4, 4, arma::fill::eye));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    report(threw, "right_solve_upper rejects mismatched dimensions");
}

void test_rotate_columns() {
    for (const arma::uword m : {arma::uword(1), arma::uword(16), arma::uword(37), arma::uword(200)}) {
        const arma::mat M = actionet::randNorm(m, 9, m);
        const arma::vec angle = actionet::randNorm(50, 1, 2);
        std::vector<kn::Rotation> rotations;
        arma::mat want = M;
        for (arma::uword i = 0; i < angle.n_elem; ++i) {
            const arma::uword p = (5 * i) % 8;
            const double c = std::cos(angle(i)), s = std::sin(angle(i));
            rotations.push_back({static_cast<std::int64_t>(p), c, s});
            want.cols(p, p + 1) = arma::mat(want.cols(p, p + 1) * arma::mat{{c, -s}, {s, c}});
        }
        check("rotate_columns, " + std::to_string(m) + " rows", want, 1e-13, [&](arma::mat& out, Engine, const auto& pol) {
            out = M;
            kn::rotate_columns(rotations, out, pol);
        }, false);
    }

    // Empty rotations leave M unchanged; out-of-bounds col throws std::invalid_argument.
    arma::mat M = actionet::randNorm(20, 4, 17);
    const arma::mat orig = M;
    kn::rotate_columns({}, M);
    report(bitwise(M, orig), "rotate_columns with empty rotations leaves M unchanged");

    bool oob_ok = true;
    for (const std::int64_t bad_col : {std::int64_t(-1), std::int64_t(3), std::int64_t(4)}) {
        bool threw = false;
        try {
            kn::rotate_columns({{bad_col, 1.0, 0.0}}, M);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        oob_ok = oob_ok && threw;
    }
    report(oob_ok, "rotate_columns rejects out-of-bounds column indices");
}

void test_norm_range() {
    const arma::vec y = actionet::randNorm(9000, 1, 7);
    const double norm = arma::norm(y);
    for (const double scale : {1e-300, 1e-170, 1e170, 1e300}) {
        const arma::vec z = scale * y;
        const double got = kn::norm2(z.memptr(), 9000);
        report(std::abs(got / scale / norm - 1.0) < 1e-12, "norm2 of values around " + num(scale), num(got));
    }
    arma::vec bad(9000, arma::fill::zeros);
    report(kn::norm2(bad.memptr(), 9000) == 0.0 && kn::norm2(bad.memptr(), 0) == 0.0, "norm2 of zeros and of nothing is 0");
    for (const Engine engine : {Engine::Team, Engine::Blas}) {
        const std::string ename = engine == Engine::Team ? "Team" : "Blas";
        bad.zeros();
        bad(8000) = std::numeric_limits<double>::quiet_NaN();
        report(std::isnan(kn::norm2(bad.memptr(), 9000, engine)), "norm2 with a NaN is NaN (" + ename + ")");

        bad.zeros();
        bad(8000) = std::numeric_limits<double>::infinity();
        const double got_inf = kn::norm2(bad.memptr(), 9000, engine);
        report(std::isinf(got_inf) && got_inf > 0.0, "norm2 with +Inf is +Inf (" + ename + ")");

        bad.zeros();
        bad(1000) = std::numeric_limits<double>::infinity();
        bad(8000) = std::numeric_limits<double>::quiet_NaN();
        report(std::isnan(kn::norm2(bad.memptr(), 9000, engine)), "norm2 with [+Inf, NaN] is NaN (" + ename + ")");
    }
}

void test_gram_cross() {
    for (const arma::uword m : {arma::uword(0), arma::uword(1), arma::uword(5), arma::uword(1023),
                                arma::uword(1024), arma::uword(1025), arma::uword(4500)}) {
        for (const arma::uword p : {arma::uword(0), arma::uword(1), arma::uword(3), arma::uword(4), arma::uword(13)}) {
            for (const arma::uword q : {arma::uword(0), arma::uword(1), arma::uword(2), arma::uword(5), arma::uword(9)}) {
                const arma::mat X = actionet::randNorm(m, p, 100 + m + 7 * p);
                const arma::mat Y = actionet::randNorm(m, q, 200 + m + 11 * q);
                const arma::mat want = (m == 0 || p == 0 || q == 0) ? arma::mat(p, q, arma::fill::zeros) : arma::mat(X.t() * Y);
                const double tol = 1e-12 * static_cast<double>(m + p + q + 1);
                const std::string shape = std::to_string(m) + " x " + std::to_string(p) + " x " + std::to_string(q);
                check("gram_cross " + shape, want, tol, [&](arma::mat& out, Engine engine, const auto& pol) {
                    out.set_size(p, q);
                    out.fill(arma::datum::nan);
                    kn::gram_cross(X, Y, out.memptr(), engine, pol);
                });
            }
            // Symmetric path (X.data == Y.data && p == q): exact symmetry + bitwise thread invariance.
            const arma::mat X = actionet::randNorm(m, p, 300 + m + 13 * p);
            const arma::mat want = (m == 0 || p == 0) ? arma::mat(p, p, arma::fill::zeros) : arma::mat(X.t() * X);
            const double tol = 1e-12 * static_cast<double>(m + p + 1);
            const std::string sym_name = "gram_cross symmetric " + std::to_string(m) + " x " + std::to_string(p);
            check(sym_name, want, tol, [&](arma::mat& out, Engine engine, const auto& pol) {
                out.set_size(p, p);
                out.fill(arma::datum::nan);
                kn::gram_cross(X, X, out.memptr(), engine, pol);
            });
            if (p > 0) {
                arma::mat G(p, p, arma::fill::none);
                kn::gram_cross(X, X, G.memptr(), Engine::Team, threads(4));
                report(bitwise(G, arma::mat(G.t())), sym_name + " is bitwise symmetric");
            }
        }
    }

    // Row mismatch throws std::invalid_argument.
    {
        const arma::mat X = actionet::randNorm(10, 3, 1);
        const arma::mat Y = actionet::randNorm(11, 3, 2);
        arma::mat G(3, 3);
        bool threw = false;
        try {
            kn::gram_cross(X, Y, G.memptr(), Engine::Team);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        report(threw, "gram_cross rejects mismatched row counts");
    }
}

void test_gemm_small_alpha_beta() {
    struct AlphaBeta {
        double alpha;
        double beta;
        const char* label;
    };
    const std::vector<AlphaBeta> cases = {
        {1.0, 0.0, "(1, 0)"},
        {-1.0, 1.0, "(-1, 1)"},
        {1.0, 1.0, "(1, 1)"},
        {2.5, -0.75, "(2.5, -0.75)"},
        {0.0, 0.0, "(0, 0)"},
        {0.0, 1.0, "(0, 1)"},
        {0.0, -2.0, "(0, -2)"},
    };
    for (const arma::uword m : {arma::uword(1), arma::uword(64), arma::uword(2050)}) {
        for (const arma::uword k : {arma::uword(0), arma::uword(1), arma::uword(13)}) {
            for (const arma::uword n : {arma::uword(1), arma::uword(2), arma::uword(3), arma::uword(7)}) {
                const arma::mat A = actionet::randNorm(m, k, 400 + m + k);
                const arma::mat W = actionet::randNorm(k, n, 500 + k + n);
                const arma::mat Y0 = actionet::randNorm(m, n, 600 + m + n);
                const double tol = 1e-12 * static_cast<double>(k + 1) * 4.0;
                for (const AlphaBeta& ab : cases) {
                    arma::mat want = (ab.beta == 0.0) ? arma::mat(m, n, arma::fill::zeros) : arma::mat(ab.beta * Y0);
                    if (k > 0 && ab.alpha != 0.0) want += ab.alpha * (A * W);
                    const std::string tag = "gemm_small " + std::string(ab.label) + " " + std::to_string(m) +
                                            "x" + std::to_string(k) + "x" + std::to_string(n);
                    check(tag, want, tol, [&](arma::mat& out, Engine engine, const auto& pol) {
                        out = Y0;
                        if (ab.beta == 0.0) out.fill(arma::datum::nan);  // verify NaN-safe overwrite
                        kn::gemm_small(A, W, out.memptr(), ab.alpha, ab.beta, engine, pol);
                    });
                }
            }
        }
    }
}

void test_compact_columns() {
    for (const arma::uword m : {arma::uword(0), arma::uword(1), arma::uword(63), arma::uword(64),
                                arma::uword(65), arma::uword(257), arma::uword(2500)}) {
        const arma::uword total_cols = 18;
        const arma::uword active_cols = 13;
        const arma::mat Q0 = actionet::randNorm(m, total_cols, 700 + m);
        for (const arma::uword r : {arma::uword(0), arma::uword(1), arma::uword(2), arma::uword(3),
                                    arma::uword(4), arma::uword(7), arma::uword(13)}) {
            const arma::mat T = actionet::randNorm(active_cols, r, 800 + r);
            arma::mat want = Q0;
            if (m > 0 && r > 0) {
                want.head_cols(r) = Q0.head_cols(active_cols) * T;
            }
            const double tol = 1e-12 * static_cast<double>(active_cols + 1);
            const std::string name = "compact_columns " + std::to_string(m) + " x (" +
                                     std::to_string(active_cols) + " -> " + std::to_string(r) + ")";
            check(name, want, tol, [&](arma::mat& out, Engine engine, const auto& pol) {
                out = Q0;
                kn::compact_columns(out, active_cols, T, engine, pol);
            });
            // Untouched tail columns past active_cols must be bitwise preserved.
            arma::mat out = Q0;
            kn::compact_columns(out, active_cols, T, Engine::Team, threads(4));
            report(bitwise(out.tail_cols(total_cols - active_cols), Q0.tail_cols(total_cols - active_cols)),
                   name + " preserves tail columns");
        }
    }

    // Invalid dimensions throw std::invalid_argument.
    arma::mat Q = actionet::randNorm(20, 6, 901);
    int rejected = 0;
    try { kn::compact_columns(Q, 7, arma::eye<arma::mat>(7, 3)); } catch (const std::invalid_argument&) { ++rejected; }
    try { kn::compact_columns(Q, 5, arma::eye<arma::mat>(4, 3)); } catch (const std::invalid_argument&) { ++rejected; }
    try { kn::compact_columns(Q, 4, arma::eye<arma::mat>(4, 5)); } catch (const std::invalid_argument&) { ++rejected; }
    report(rejected == 3, "compact_columns rejects invalid dimensions");
}

void test_halko_thread_counts() {
    // 9000 x 600: the block operations need several blocks, and exceed the serial limit.
    arma::sp_mat S = arma::sprandu<arma::sp_mat>(9000, 600, 0.05);
    const arma::mat program = arma::abs(actionet::randNorm(9000, 3, 1)) * arma::abs(actionet::randNorm(3, 600, 2));
    S = arma::sp_mat(S % program);
    const actionet::SparseMatrixOperator op(S);
    const actionet::kernels::OwnedSparse csr_owned = actionet::kernels::other_format(actionet::view_of(S));
    const actionet::SparseMatrixOperator op_csr(csr_owned.view);
    const arma::mat A = actionet::orthonormal_basis(actionet::randNorm(600, 4, 9));
    const actionet::RightFilteredOperator filtered(op, A, -A);
    report(!op.products_use_blas() && !filtered.products_use_blas(), "sparse products run on the OpenMP team");

    const int max_threads = omp_get_max_threads();
    const auto solve = [&](const actionet::MatrixOperator& M, const std::string& name) {
        actionet::SVDResult first;
        bool same = true;
        for (const int t : {1, 2, 5, 16}) {
            omp_set_num_threads(t);
            const actionet::SVDResult r = actionet::svdHalko(M, 10, 5, 0, false);
            if (t == 1) first = r;
            same = same && bitwise(r.U, first.U) && bitwise(r.V, first.V) && bitwise(r.sigma, first.sigma) &&
                   r.diagnostics.n_matvec == first.diagnostics.n_matvec;
        }
        omp_set_num_threads(max_threads);
        report(same, "Halko, " + name + ": same bits for 1, 2, 5 and 16 threads");
        return first;
    };
    const actionet::SVDResult r = solve(op, "sparse CSC");
    const actionet::SVDResult r_csr = solve(op_csr, "sparse CSR");
    report(bitwise(r.U, r_csr.U) && bitwise(r.V, r_csr.V) && bitwise(r.sigma, r_csr.sigma),
           "Halko, sparse: CSC and CSR give identical bits");
    solve(filtered, "filtered sparse");

    const arma::mat D(S);
    const actionet::DenseMatrixOperator dense(D);
    report(dense.products_use_blas(), "dense products run in BLAS");
    const actionet::SVDResult d = actionet::svdHalko(dense, 10, 5, 0, false);
    report(max_abs(d.sigma / r.sigma - 1.0) < 1e-10 && max_abs(d.V - r.V) < 1e-9,
           "Halko: dense and sparse agree", num(max_abs(d.V - r.V)));
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running dense kernel tests\n");
    arma::arma_rng::set_seed(1);
    test_kernels();
    test_gram_cross();
    test_gemm_small_alpha_beta();
    test_compact_columns();
    test_divided_copy_and_right_solve();
    test_rotate_columns();
    test_norm_range();
    test_halko_thread_counts();
    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
