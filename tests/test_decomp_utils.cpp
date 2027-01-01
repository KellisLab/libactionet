// Decomposition utilities: the portable sketch RNG, CholeskyQR2 and Gram-Schmidt
// orthonormalization, the small SVD and SVD and column sign orientation (utils_decomp.hpp), the orientation of perturbedSVD outputs, the
// Halko driver (halko_driver.hpp), RightFilteredOperator, SideProductOperator and the choice of
// Halko's fused variant by the operator.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_decomp_utils

#include "action/reduce_kernel.hpp"
#include "decomposition/halko_driver.hpp"
#include "decomposition/right_filtered_operator.hpp"
#include "decomposition/side_product_operator.hpp"
#include "decomposition/svd_backend.hpp"
#include "decomposition/svd_halko.hpp"
#include "decomposition/svd_lanczos.hpp"
#include "decomposition/svd_main.hpp"
#include "utils_internal/utils_decomp.hpp"

#include "probe_operator.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

std::string num(double x) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3e", x);
    return buf;
}

// First 8 draws of std::mt19937_64(seed) through aarand::standard_normal, from an
// independent implementation of both (validated against the standard's mt19937_64 check
// value). Box-Muller calls log/sin/cos, which may round differently in another libm, hence
// the tolerance below instead of bitwise equality.
struct SeedValues {
    std::uint64_t seed;
    double values[8];
};

const SeedValues kReference[] = {
    {0, {-0.094479561125843076, 1.9128045292843208, -1.4613281781652767, -2.0794079062393949,
         0.38884055466971029, 1.035726945040683, 0.44292391017699739, -0.85031948251683231}},
    {1, {1.5159465040060627, 1.3128515289855618, 0.16617138105239226, 1.2506039211781217,
         -0.7650179338846097, 1.2285219999610564, 0.55333528665250276, 1.0957496171508987}},
    {42, {-0.57453687389830577, -0.48121769980184498, 0.57012155220737426, 0.49458385623521345,
          0.2513541765508352, 0.37455426884981369, 0.75421479838146943, -0.73445603504191925}},
};

void test_rand_norm_reference_values() {
    for (const SeedValues& ref : kReference) {
        const arma::mat R = actionet::randNorm(5, 3, ref.seed);
        double worst = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double err = std::abs(R(i) - ref.values[i]) / std::max(1.0, std::abs(ref.values[i]));
            worst = std::max(worst, err);
        }
        report(worst <= 1e-14, "randNorm seed " + std::to_string(ref.seed) + " matches the reference draws",
               "max relative error " + num(worst));
    }
}

void test_rand_norm_fill_order_and_seeds() {
    const arma::mat wide = actionet::randNorm(3, 5, 7);
    const arma::mat tall = actionet::randNorm(5, 3, 7);
    const arma::mat col = actionet::randNorm(15, 1, 7);
    report(arma::approx_equal(arma::vectorise(wide), arma::vectorise(tall), "absdiff", 0.0) &&
               arma::approx_equal(arma::vectorise(wide), col, "absdiff", 0.0),
           "randNorm fills one stream in column-major order, independent of the shape");

    const arma::mat r0 = actionet::randNorm(40, 6, 0);
    const arma::mat r1 = actionet::randNorm(40, 6, 1);
    report(arma::accu(r0 == r1) == 0, "randNorm seeds 0 and 1 give different sketches");

    const arma::mat again = actionet::randNorm(40, 6, 0);
    report(arma::approx_equal(r0, again, "absdiff", 0.0), "randNorm is deterministic for a seed");

    double untouched = 3.0;
    std::mt19937_64 engine(0);
    actionet::fill_standard_normal(&untouched, 0, engine);
    report(untouched == 3.0, "fill_standard_normal with n = 0 writes nothing");
}

double orthonormality_error(const arma::mat& Q) {
    return arma::abs(Q.t() * Q - arma::eye(Q.n_cols, Q.n_cols)).max();
}

double relative_residual(const arma::mat& Y, const arma::mat& Q) {
    const double scale = arma::norm(Y, "fro");
    return scale == 0.0 ? 0.0 : arma::norm(Y - Q * (Q.t() * Y), "fro") / scale;
}

arma::mat with_singular_values(arma::uword m, const arma::vec& s, std::uint64_t seed) {
    arma::mat U, V, R;
    arma::qr_econ(U, R, actionet::randNorm(m, s.n_elem, seed));
    arma::qr_econ(V, R, actionet::randNorm(s.n_elem, s.n_elem, seed + 1));
    return U * arma::diagmat(s) * V.t();
}

void test_orthonormalize_well_conditioned() {
    const arma::mat Y = actionet::randNorm(300, 12, 11);
    arma::mat Q = Y;
    const bool fallback = actionet::orthonormalize(Q);
    const arma::mat R = Q.t() * Y;
    const double lower = arma::abs(arma::trimatl(R, -1)).max() / arma::abs(R).max();
    report(!fallback, "orthonormalize uses CholeskyQR2 on a well-conditioned block");
    report(orthonormality_error(Q) < 1e-13, "orthonormalize: Q'Q = I (well conditioned)",
           num(orthonormality_error(Q)));
    report(lower < 1e-13 && R.diag().min() > 0.0, "orthonormalize: Q'Y is upper triangular with a positive diagonal",
           "strict lower " + num(lower) + ", min diagonal " + num(R.diag().min()));
    report(relative_residual(Y, Q) < 1e-13, "orthonormalize: span(Q) = span(Y)", num(relative_residual(Y, Q)));

    arma::mat H, Rh;
    arma::qr_econ(H, Rh, Y);
    for (arma::uword i = 0; i < H.n_cols; ++i) {
        if (Rh(i, i) < 0.0) {
            H.col(i) *= -1.0;
        }
    }
    const double diff = arma::abs(Q - H).max();
    report(diff < 1e-12, "orthonormalize matches sign-fixed Householder QR", num(diff));

    arma::mat Qs = 1e-8 * Y;
    actionet::orthonormalize(Qs);
    const double scale_diff = arma::abs(Qs - Q).max();
    report(scale_diff < 1e-12, "orthonormalize is scale invariant (1e-8 * Y)", num(scale_diff));

    arma::mat Qc = with_singular_values(400, arma::logspace<arma::vec>(0, -5, 10), 21);
    const bool fallback_c = actionet::orthonormalize(Qc);
    report(!fallback_c && orthonormality_error(Qc) < 1e-13,
           "orthonormalize: CholeskyQR2 at condition number 1e5", num(orthonormality_error(Qc)));
}

void test_orthonormalize_fallback() {
    const arma::mat Y = actionet::randNorm(300, 3, 5) * actionet::randNorm(3, 12, 6);
    arma::mat Q = Y;
    const bool fallback = actionet::orthonormalize(Q);
    report(fallback, "orthonormalize falls back to Householder QR on a rank-3 block");
    report(Q.n_rows == 300 && Q.n_cols == 12 && orthonormality_error(Q) < 1e-13,
           "orthonormalize: rank-deficient input gives an orthonormal Q", num(orthonormality_error(Q)));
    report(relative_residual(Y, Q) < 1e-13, "orthonormalize: rank-deficient span(Y) is inside span(Q)",
           num(relative_residual(Y, Q)));

    arma::mat Qi = with_singular_values(300, arma::logspace<arma::vec>(0, -10, 12), 31);
    const arma::mat Yi = Qi;
    const bool fallback_i = actionet::orthonormalize(Qi);
    report(fallback_i && orthonormality_error(Qi) < 1e-13 && relative_residual(Yi, Qi) < 1e-13,
           "orthonormalize falls back at condition number 1e10",
           num(orthonormality_error(Qi)) + ", residual " + num(relative_residual(Yi, Qi)));

    arma::mat Z(50, 5, arma::fill::zeros);
    actionet::orthonormalize(Z);
    report(orthonormality_error(Z) < 1e-14, "orthonormalize: zero block gives an orthonormal Q");

    bool threw = false;
    arma::mat wide(3, 5, arma::fill::ones);
    try {
        actionet::orthonormalize(wide);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    report(threw, "orthonormalize rejects more columns than rows");
}

// Elementwise division avoiding 1.0 / scale overflow for subnormal scales.
template <typename MatT>
MatT scale_down(const MatT& M, double scale) {
    MatT out = M;
    for (arma::uword i = 0; i < out.n_elem; ++i) out[i] /= scale;
    return out;
}

// A = U diag(s) V' with orthogonal U and V, and the singular values of LAPACK.
void check_svd_small(const arma::mat& A, const std::string& name, double custom_tol = 0.0) {
    arma::mat U, V;
    arma::vec s;
    const bool ok = actionet::svd_small(A, U, s, V);
    const double raw_scale = A.is_empty() ? 0.0 : arma::abs(A).max();
    const double scale = raw_scale > 0.0 ? raw_scale : 1.0;
    const double n = static_cast<double>(std::max<arma::uword>(A.n_cols, 1));
    const arma::mat A_scaled = scale_down(A, scale);
    const arma::vec s_scaled = scale_down(s, scale);
    const arma::vec exact = arma::svd(A_scaled);
    const double rebuilt = arma::abs(U * arma::diagmat(s_scaled) * V.t() - A_scaled).max();
    const double values = arma::abs(s_scaled - exact).max();
    const double orth_bound = 1e-14 * (10 + n);
    const double val_bound = custom_tol > 0.0 ? custom_tol : 1e-14 * n * n;
    report(ok && s.is_finite() && orthonormality_error(U) < orth_bound && orthonormality_error(V) < orth_bound &&
               rebuilt < val_bound && values < val_bound && s.is_sorted("descend"),
           "svd_small: " + name, "U " + num(orthonormality_error(U)) + ", V " + num(orthonormality_error(V)) +
               ", A " + num(rebuilt) + ", s " + num(values));
}

void test_svd_small() {
    for (const arma::uword n : {arma::uword(1), arma::uword(2), arma::uword(5), arma::uword(37), arma::uword(130)}) {
        check_svd_small(actionet::randNorm(n, n, n), "random " + std::to_string(n));
        check_svd_small(arma::trimatu(actionet::randNorm(n, n, n)), "upper triangular " + std::to_string(n));
    }
    const arma::mat G = actionet::randNorm(20, 20, 3);
    check_svd_small(G.head_cols(3) * G.head_rows(3), "rank 3 of 20");
    check_svd_small(arma::mat(6, 6, arma::fill::zeros), "zero matrix");
    check_svd_small(arma::mat(6, 6, arma::fill::eye), "identity");
    check_svd_small(with_singular_values(12, arma::logspace<arma::vec>(0, -18, 12), 4), "singular values 1 to 1e-18");
    check_svd_small(1e-200 * G, "entries around 1e-200");
    check_svd_small(1e200 * G, "entries around 1e200");
    check_svd_small(1e-310 * G, "entries around 1e-310", 1e-11);
    check_svd_small(1e305 * G, "entries around 1e305");
    arma::mat zero_column = G;
    zero_column.col(4).zeros();
    zero_column.col(9) = zero_column.col(2);
    check_svd_small(zero_column, "a zero and a repeated column");

    // Large n = 150 with tightly clustered, repeated, and zero singular values.
    {
        arma::vec clustered(150, arma::fill::zeros);
        for (arma::uword i = 0; i < 30; ++i) clustered(i) = 10.0 - 1e-9 * static_cast<double>(i);
        for (arma::uword i = 0; i < 30; ++i) clustered(30 + i) = 1.0 - 1e-8 * static_cast<double>(i);
        for (arma::uword i = 0; i < 30; ++i) clustered(60 + i) = 1e-3 * (1.0 - 1e-6 * static_cast<double>(i));
        for (arma::uword i = 0; i < 30; ++i) clustered(90 + i) = 1e-6;
        check_svd_small(with_singular_values(150, clustered, 99), "clustered spectrum 150");
    }

    // 0 x 0 matrix.
    {
        arma::mat U, V;
        arma::vec s;
        const bool ok = actionet::svd_small(arma::mat(0, 0), U, s, V);
        report(ok && U.is_empty() && V.is_empty() && s.is_empty(), "svd_small handles 0 x 0 matrix");
    }

    // Non-square rejection.
    {
        arma::mat U, V;
        arma::vec s;
        bool threw = false;
        try {
            actionet::svd_small(arma::mat(3, 4, arma::fill::ones), U, s, V);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        report(threw, "svd_small rejects non-square matrix");
    }

    arma::mat U, V, bad = G;
    arma::vec s;
    bad(3, 3) = arma::datum::nan;
    report(!actionet::svd_small(bad, U, s, V), "svd_small reports NaN input");
    bad(3, 3) = arma::datum::inf;
    report(!actionet::svd_small(bad, U, s, V), "svd_small reports Inf input");
}

void test_engine_orthonormalize_and_solve() {
    using actionet::kernels::Engine;

    for (const Engine eng : {Engine::Blas, Engine::Team}) {
        const std::string tag = eng == Engine::Blas ? "Blas" : "Team";

        // Well-conditioned with R_out.
        const arma::mat Y = actionet::randNorm(3000, 12, 111);
        arma::mat Q = Y, R;
        const bool fb = actionet::orthonormalize(Q, eng, {}, &R);
        const double lower = arma::abs(arma::trimatl(R, -1)).max();
        const double rec = arma::norm(Q * R - Y, "fro") / arma::norm(Y, "fro");
        report(!fb && orthonormality_error(Q) < 1e-13 && lower == 0.0 && R.diag().min() > 0.0 && rec < 1e-13,
               "orthonormalize(" + tag + ", R_out): well-conditioned CholeskyQR2",
               "orth " + num(orthonormality_error(Q)) + ", rec " + num(rec));

        // Condition number 1e5 still stays on CholeskyQR2.
        arma::mat Qc = with_singular_values(400, arma::logspace<arma::vec>(0, -5, 10), 121);
        const arma::mat Yc = Qc;
        arma::mat Rc;
        const bool fb_c = actionet::orthonormalize(Qc, eng, {}, &Rc);
        const double rec_c = arma::norm(Qc * Rc - Yc, "fro") / arma::norm(Yc, "fro");
        report(!fb_c && orthonormality_error(Qc) < 1e-13 && rec_c < 1e-13,
               "orthonormalize(" + tag + ", R_out): condition number 1e5",
               "orth " + num(orthonormality_error(Qc)) + ", rec " + num(rec_c));

        // Condition number 1e10 triggers fallback and still reconstructs Y = Q * R.
        arma::mat Qi = with_singular_values(400, arma::logspace<arma::vec>(0, -10, 12), 131);
        const arma::mat Yi = Qi;
        arma::mat Ri;
        const bool fb_i = actionet::orthonormalize(Qi, eng, {}, &Ri);
        const double rec_i = arma::norm(Qi * Ri - Yi, "fro") / arma::norm(Yi, "fro");
        report(fb_i && orthonormality_error(Qi) < 1e-13 && Ri.diag().min() >= 0.0 && rec_i < 1e-12,
               "orthonormalize(" + tag + ", R_out): condition number 1e10 fallback",
               "orth " + num(orthonormality_error(Qi)) + ", rec " + num(rec_i));

        // Rank-deficient (rank 3 of 12).
        const arma::mat Yd = actionet::randNorm(300, 3, 141) * actionet::randNorm(3, 12, 142);
        arma::mat Qd = Yd, Rd;
        const bool fb_d = actionet::orthonormalize(Qd, eng, {}, &Rd);
        const double rec_d = arma::norm(Qd * Rd - Yd, "fro") / arma::norm(Yd, "fro");
        report(fb_d && orthonormality_error(Qd) < 1e-13 && Rd.diag().min() >= 0.0 && rec_d < 1e-12,
               "orthonormalize(" + tag + ", R_out): rank-deficient block",
               "orth " + num(orthonormality_error(Qd)) + ", rec " + num(rec_d));

        // Leading zero column + independent trailing columns.
        arma::mat Yz = actionet::randNorm(120, 5, 145);
        Yz.col(0).zeros();
        Yz.col(3) = 2.0 * Yz.col(1) - Yz.col(2);
        arma::mat Qz = Yz, Rz;
        const bool fb_z = actionet::orthonormalize(Qz, eng, {}, &Rz);
        const double rec_z = arma::norm(Qz * Rz - Yz, "fro") / arma::norm(Yz, "fro");
        report(fb_z && orthonormality_error(Qz) < 1e-13 && Rz.diag().min() >= 0.0 && rec_z < 1e-12,
               "orthonormalize(" + tag + ", R_out): leading zero + dependent columns",
               "orth " + num(orthonormality_error(Qz)) + ", rec " + num(rec_z));

        // Zero matrix and square rank-deficient matrix (5 x 5 rank 2).
        arma::mat Z0(50, 5, arma::fill::zeros), R0;
        const bool fb_0 = actionet::orthonormalize(Z0, eng, {}, &R0);
        report(fb_0 && orthonormality_error(Z0) < 1e-14 && arma::abs(R0).max() == 0.0,
               "orthonormalize(" + tag + ", R_out): zero matrix");

        const arma::mat Ysq = actionet::randNorm(5, 2, 147) * actionet::randNorm(2, 5, 148);
        arma::mat Qsq = Ysq, Rsq;
        const bool fb_sq = actionet::orthonormalize(Qsq, eng, {}, &Rsq);
        const double rec_sq = arma::norm(Qsq * Rsq - Ysq, "fro") / arma::norm(Ysq, "fro");
        report(fb_sq && orthonormality_error(Qsq) < 1e-13 && rec_sq < 1e-12,
               "orthonormalize(" + tag + ", R_out): square rank-deficient 5x5",
               "orth " + num(orthonormality_error(Qsq)) + ", rec " + num(rec_sq));

        // right_solve_triangular: well-conditioned, ill-conditioned, singular.
        arma::mat Rtri = arma::trimatu(actionet::randNorm(10, 10, 151));
        Rtri.diag() = arma::linspace<arma::vec>(2.0, 1.0, 10);
        const arma::mat Z = actionet::randNorm(2500, 10, 152);
        arma::mat X = Z;
        const bool ok_s = actionet::right_solve_triangular(X, Rtri, eng);
        const double solve_err = arma::norm(X * Rtri - Z, "fro") / arma::norm(Z, "fro");
        report(ok_s && solve_err < 1e-13, "right_solve_triangular(" + tag + "): well-conditioned", num(solve_err));

        arma::mat Rbad = arma::diagmat(arma::logspace<arma::vec>(0, -10, 10));
        arma::mat Zbad = Z;
        const bool ok_bad = actionet::right_solve_triangular(Zbad, Rbad, eng);
        report(!ok_bad && bitwise(Zbad, Z),
               "right_solve_triangular(" + tag + "): ill-conditioned leaves Z untouched");

        arma::mat Rsing = Rtri;
        Rsing(4, 4) = 0.0;
        arma::mat Zsing = Z;
        const bool ok_sing = actionet::right_solve_triangular(Zsing, Rsing, eng);
        report(!ok_sing && bitwise(Zsing, Z),
               "right_solve_triangular(" + tag + "): singular leaves Z untouched");
    }

    // Engine::Team bitwise 1t == 2t == 4t == 8t for orthonormalize (CholeskyQR2 + fallback) & right_solve_triangular.
    {
        const arma::mat Y_good = actionet::randNorm(3000, 12, 161);
        const arma::mat Y_dep = actionet::randNorm(3000, 3, 162) * actionet::randNorm(3, 10, 163);
        arma::mat Rtri = arma::trimatu(actionet::randNorm(12, 12, 164));
        Rtri.diag() = arma::linspace<arma::vec>(2.5, 1.0, 12);

        arma::mat Qg1, Rg1, Qd1, Rd1, Zs1;
        bool same_good = true, same_dep = true, same_solve = true;
        for (const int nt : {1, 2, 4, 8}) {
            actionet::ExecutionPolicy pol;
            pol.n_threads = nt;
            pol.min_parallel_work = 1;

            arma::mat Qg = Y_good, Rg;
            actionet::orthonormalize(Qg, Engine::Team, pol, &Rg);
            arma::mat Qd = Y_dep, Rd;
            actionet::orthonormalize(Qd, Engine::Team, pol, &Rd);
            arma::mat Zs = Y_good;
            actionet::right_solve_triangular(Zs, Rtri, Engine::Team, pol);

            if (nt == 1) {
                Qg1 = Qg; Rg1 = Rg;
                Qd1 = Qd; Rd1 = Rd;
                Zs1 = Zs;
            }
            same_good = same_good && bitwise(Qg, Qg1) && bitwise(Rg, Rg1);
            same_dep = same_dep && bitwise(Qd, Qd1) && bitwise(Rd, Rd1);
            same_solve = same_solve && bitwise(Zs, Zs1);
        }
        report(same_good, "orthonormalize(Team, CholeskyQR2): bitwise identical across 1/2/4/8 threads");
        report(same_dep, "orthonormalize(Team, fallback): bitwise identical across 1/2/4/8 threads");
        report(same_solve, "right_solve_triangular(Team): bitwise identical across 1/2/4/8 threads");
    }
}

void test_cpu_operator_backend() {
    // Exercise CpuOperatorBackend on both Engine::Blas (dense) and Engine::Team (sparse).
    arma::mat D = actionet::randNorm(60, 40, 201);
    D.elem(arma::find(D < 0.3)).zeros();
    const arma::sp_mat S(D);
    const actionet::DenseMatrixOperator dense_op(D);
    const actionet::SparseMatrixOperator sparse_op(S);

    const auto check_backend = [&](const actionet::MatrixOperator& op, const std::string& tag) {
        actionet::CpuOperatorBackend be(op);
        // project_out_block: normal + near-collinear (triggers 2nd DGKS pass) + empty edges.
        arma::mat Q = actionet::randNorm(2500, 10, 211);
        be.orthonormalize(Q);
        const arma::mat W_base = actionet::randNorm(2500, 4, 212);
        // Make W nearly in span(Q(:, 0..5)) so 2nd DGKS pass is triggered.
        const arma::mat W_near = Q.head_cols(6) * actionet::randNorm(6, 4, 213) + 1e-6 * W_base;
        arma::mat W = W_near, H;
        be.project_out_block(Q, 6, W, &H);
        const double orth_err = arma::abs(Q.head_cols(6).t() * W).max();
        const double recon_err = arma::norm(Q.head_cols(6) * H + W - W_near, "fro") / arma::norm(W_near, "fro");
        report(orth_err < 1e-13 && recon_err < 1e-13,
               "CpuOperatorBackend::project_out_block(" + tag + "): DGKS 2-pass orthogonality",
               "orth " + num(orth_err) + ", recon " + num(recon_err));

        arma::mat W_empty = W_base, H_empty;
        be.project_out_block(Q, 0, W_empty, &H_empty);
        report(bitwise(W_empty, W_base) && H_empty.n_rows == 0 && H_empty.n_cols == 4,
               "CpuOperatorBackend::project_out_block(" + tag + "): q_cols == 0");

        // svd_projected on square, tall, wide, and rank-deficient matrices.
        for (const auto& [rm, rn, label] : std::vector<std::tuple<arma::uword, arma::uword, std::string>>{
                 {15, 15, "square 15x15"},
                 {40, 12, "tall 40x12"},
                 {12, 40, "wide 12x40"}}) {
            const arma::mat M = actionet::randNorm(rm, rn, 220 + rm + rn);
            arma::mat U, V;
            arma::vec s;
            const bool ok = be.svd_projected(M, U, s, V);
            const arma::vec exact = arma::svd(M);
            const double rec = arma::norm(U * arma::diagmat(s) * V.t() - M, "fro") / arma::norm(M, "fro");
            const double serr = arma::abs(s - exact).max() / exact(0);
            report(ok && orthonormality_error(U) < 1e-12 && orthonormality_error(V) < 1e-12 &&
                       rec < 1e-12 && serr < 1e-12,
                   "CpuOperatorBackend::svd_projected(" + tag + ", " + label + ")",
                   "rec " + num(rec) + ", s " + num(serr));
        }

        // compact_basis and expand(Q, active_cols, small).
        arma::mat B = Q;
        const arma::mat T = actionet::randNorm(8, 5, 231);
        const arma::mat expected = Q.head_cols(8) * T;
        be.compact_basis(B, 8, T);
        report(arma::norm(B.head_cols(5) - expected, "fro") / arma::norm(expected, "fro") < 1e-13,
               "CpuOperatorBackend::compact_basis(" + tag + ")");

        arma::mat B2 = Q;
        const arma::mat expanded = be.expand(std::move(B2), 8, T);
        report(arma::norm(expanded - expected, "fro") / arma::norm(expected, "fro") < 1e-13,
               "CpuOperatorBackend::expand(" + tag + ", active_cols)");
    };

    check_backend(dense_op, "Blas");
    check_backend(sparse_op, "Team");

    // Bitwise thread invariance for Team project_out_block and svd_projected.
    {
        arma::mat Q0 = actionet::randNorm(2500, 10, 241);
        actionet::orthonormalize(Q0, actionet::kernels::Engine::Team);
        const arma::mat W0 = Q0.head_cols(6) * actionet::randNorm(6, 4, 242) + 1e-6 * actionet::randNorm(2500, 4, 243);
        const arma::mat Mtall = actionet::randNorm(2500, 12, 244);

        arma::mat W1, H1, U1, V1;
        arma::vec s1;
        bool same = true;
        for (const int nt : {1, 4}) {
            actionet::ExecutionPolicy pol;
            pol.n_threads = nt;
            pol.min_parallel_work = 1;
            const actionet::SparseMatrixOperator op(actionet::view_of(S), pol);
            actionet::CpuOperatorBackend be(op);
            arma::mat W = W0, H;
            be.project_out_block(Q0, 6, W, &H);
            arma::mat U, V;
            arma::vec s;
            be.svd_projected(Mtall, U, s, V);
            if (nt == 1) {
                W1 = W; H1 = H; U1 = U; V1 = V; s1 = s;
            }
            same = same && bitwise(W, W1) && bitwise(H, H1) &&
                   bitwise(U, U1) && bitwise(V, V1) && bitwise(s, s1);
        }
        report(same, "CpuOperatorBackend(Team): project_out_block & svd_projected bitwise 1t == 4t");
    }
}

void test_gram_schmidt_basis() {
    const arma::mat Y = actionet::randNorm(5000, 12, 11);
    arma::mat Q = Y, H = Y;
    const arma::mat R = actionet::gram_schmidt(Q);
    actionet::orthonormalize(H);
    report(orthonormality_error(Q) < 1e-13 && arma::abs(Q * R - Y).max() < 1e-12 && arma::abs(Q - H).max() < 1e-12,
           "gram_schmidt equals CholeskyQR2 on a well-conditioned block",
           num(orthonormality_error(Q)) + ", " + num(arma::abs(Q - H).max()));

    arma::mat Qi = with_singular_values(300, arma::logspace<arma::vec>(0, -10, 12), 31);
    actionet::gram_schmidt(Qi);
    report(orthonormality_error(Qi) < 1e-13, "gram_schmidt: condition number 1e10", num(orthonormality_error(Qi)));

    arma::mat D = Y.head_cols(4);
    D.col(1) = 2.0 * D.col(0);
    D.col(3).zeros();
    arma::mat Qd = D;
    const arma::mat Rd = actionet::gram_schmidt(Qd);
    report(arma::norm(Qd.col(1)) == 0.0 && arma::norm(Qd.col(3)) == 0.0 && arma::abs(Qd * Rd - D).max() < 1e-12,
           "gram_schmidt: dependent and zero columns become zero");

    // The left singular vectors, up to sign, without the dependent directions.
    const arma::vec s = {5.0, 3.0, 2.0, 1.0, 1e-3, 1e-13, 0.0};
    const arma::mat X = with_singular_values(700, s, 8);
    arma::mat U, V;
    arma::vec sx;
    arma::svd_econ(U, sx, V, X, "left");
    const arma::mat basis = actionet::orthonormal_basis(X);
    double diff = basis.n_cols == 5 ? 0.0 : 1.0;
    for (arma::uword i = 0; i < std::min<arma::uword>(5, basis.n_cols); ++i) {
        const double sign = arma::dot(basis.col(i), U.col(i)) < 0.0 ? -1.0 : 1.0;
        diff = std::max(diff, arma::abs(sign * basis.col(i) - U.col(i)).max());
    }
    report(diff < 1e-10 && orthonormality_error(basis) < 1e-13, "orthonormal_basis: leading left singular vectors", num(diff));

    // More columns than rows, as with more batches than genes.
    const arma::mat wide = actionet::orthonormal_basis(actionet::randNorm(20, 33, 5));
    report(wide.n_cols == 20 && orthonormality_error(wide) < 1e-12, "orthonormal_basis: 20 x 33 has rank 20",
           std::to_string(wide.n_cols) + ", " + num(orthonormality_error(wide)));
    report(actionet::orthonormal_basis(arma::mat(9, 3, arma::fill::zeros)).n_cols == 0, "orthonormal_basis of zeros is empty");

    arma::mat bad = Y;
    bad(7, 7) = arma::datum::inf;
    bool threw = false;
    try {
        actionet::orthonormal_basis(bad);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    report(threw, "orthonormal_basis rejects infinite input");

    // Extreme scales (1e-310 subnormal and 1e307 near-overflow) for gram_schmidt and orthonormal_basis.
    {
        const arma::mat X_gs = with_singular_values(40, arma::vec{1.0, 0.5, 0.25, 0.1, 0.05}, 77);
        const arma::mat X_rank = with_singular_values(100, arma::vec{1.0, 0.5, 0.2, 0.05, 1e-13}, 78);
        for (const double sc : {1e-310, 1e307}) {
            const arma::mat X_sc = sc * X_gs;
            arma::mat Q_sc = X_sc;
            const arma::mat R_sc = actionet::gram_schmidt(Q_sc);
            const double rec = arma::abs(Q_sc * scale_down(R_sc, sc) - scale_down(X_sc, sc)).max();
            const double tol = sc < 1.0 ? 1e-11 : 1e-12;
            report(Q_sc.is_finite() && R_sc.is_finite() && orthonormality_error(Q_sc) < 1e-13 && rec < tol,
                   "gram_schmidt at scale " + num(sc),
                   "orth " + num(orthonormality_error(Q_sc)) + ", rec " + num(rec));

            const arma::mat basis_sc = actionet::orthonormal_basis(sc * X_rank);
            report(basis_sc.is_finite() && basis_sc.n_rows == 100 && basis_sc.n_cols == 4 &&
                       orthonormality_error(basis_sc) < 1e-13,
                   "orthonormal_basis at scale " + num(sc),
                   "rank " + std::to_string(basis_sc.n_cols) + ", orth " + num(orthonormality_error(basis_sc)));
        }
    }
}

bool is_oriented(const arma::mat& U, const arma::mat& V) {
    for (arma::uword i = 0; i < U.n_cols; ++i) {
        const double up = arma::norm(arma::clamp(U.col(i), 0.0, arma::datum::inf));
        const double un = arma::norm(arma::clamp(U.col(i), -arma::datum::inf, 0.0));
        const double vp = arma::norm(arma::clamp(V.col(i), 0.0, arma::datum::inf));
        const double vn = arma::norm(arma::clamp(V.col(i), -arma::datum::inf, 0.0));
        if (up * vp < un * vn) {
            return false;
        }
    }
    return true;
}

void test_orient_svd() {
    arma::mat U = actionet::randNorm(30, 4, 3);
    arma::mat V = actionet::randNorm(20, 4, 4);
    U.col(1) = -arma::abs(U.col(1));
    V.col(1) = -arma::abs(V.col(1));
    const arma::mat product = U * V.t();

    actionet::orient_svd(U, V);
    report(is_oriented(U, V), "orient_svd orients every column pair");
    report(arma::all(U.col(1) >= 0.0), "orient_svd flips a negative column pair");
    report(arma::approx_equal(U * V.t(), product, "absdiff", 1e-13), "orient_svd keeps U V'");
}

void test_orient_columns() {
    arma::mat U = actionet::randNorm(40, 5, 5);
    U.col(2) = -arma::abs(U.col(2));
    arma::mat oriented = U;
    actionet::orient_columns(oriented);

    bool positive_major = true;
    for (arma::uword i = 0; i < oriented.n_cols; ++i) {
        const double up = arma::norm(arma::clamp(oriented.col(i), 0.0, arma::datum::inf));
        const double un = arma::norm(arma::clamp(oriented.col(i), -arma::datum::inf, 0.0));
        positive_major = positive_major && up >= un;
    }
    report(positive_major, "orient_columns leaves the larger part of every column's norm positive");
    report(arma::all(oriented.col(2) >= 0.0), "orient_columns flips a negative column");
    bool sign_only = true;
    for (arma::uword i = 0; i < U.n_cols; ++i) {
        sign_only = sign_only && (arma::approx_equal(oriented.col(i), U.col(i), "absdiff", 0.0) ||
                                  arma::approx_equal(oriented.col(i), -U.col(i), "absdiff", 0.0));
    }
    report(sign_only, "orient_columns changes only signs");

    // Every sign pattern of the input gives the same output.
    bool same = true;
    for (unsigned mask = 1; mask < (1u << U.n_cols); ++mask) {
        arma::mat flipped = U;
        for (arma::uword i = 0; i < U.n_cols; ++i) {
            if (mask & (1u << i)) flipped.col(i) *= -1.0;
        }
        actionet::orient_columns(flipped);
        same = same && arma::approx_equal(flipped, oriented, "absdiff", 0.0);
    }
    report(same, "orient_columns does not depend on the input's signs");
}

void test_perturbed_svd_orientation() {
    const arma::mat S = with_singular_values(60, arma::linspace<arma::vec>(10, 1, 8), 41) +
                        1e-3 * actionet::randNorm(60, 8, 43) * actionet::randNorm(8, 8, 44);
    arma::mat U, V;
    arma::vec s;
    arma::svd_econ(U, s, V, S);
    actionet::SVDResult svd{U.cols(0, 4), s.head(5), V.cols(0, 4)};

    const arma::mat A = actionet::randNorm(60, 2, 45);
    const arma::mat B = actionet::randNorm(8, 2, 46);
    const actionet::PerturbedSVDResult out = actionet::perturbedSVD(svd, A, B);
    report(is_oriented(out.U, out.V), "perturbedSVD output columns are oriented");

    actionet::SVDResult flipped = svd;
    flipped.U.cols(0, 1) *= -1.0;
    flipped.V.cols(0, 1) *= -1.0;
    const actionet::PerturbedSVDResult out_f = actionet::perturbedSVD(flipped, A, B);
    const double diff = std::max(arma::abs(out.U - out_f.U).max(), arma::abs(out.V - out_f.V).max());
    report(diff < 1e-10, "perturbedSVD output signs do not depend on the input signs", num(diff));
}

double max_sigma_error(const arma::vec& sigma, const arma::vec& exact) {
    return arma::max(arma::abs(sigma - exact.head(sigma.n_elem)) / exact.head(sigma.n_elem));
}

double reconstruction_diff(const actionet::SVDResult& a, const actionet::SVDResult& b) {
    const arma::mat A = a.U * arma::diagmat(a.sigma) * a.V.t();
    const arma::mat B = b.U * arma::diagmat(b.sigma) * b.V.t();
    return arma::norm(A - B, "fro") / arma::norm(B, "fro");
}

// Counts products so that the pass model of both Halko variants can be checked.
class CountingOperator final : public actionet::MatrixOperator {
public:
    explicit CountingOperator(const arma::mat& A) : op_(A) {}
    arma::uword rows() const override { return op_.rows(); }
    arma::uword cols() const override { return op_.cols(); }
    void matmat(const arma::mat& X, arma::mat& Y) const override { ++single; op_.matmat(X, Y); }
    void rmatmat(const arma::mat& X, arma::mat& Y) const override { ++single; op_.rmatmat(X, Y); }
    void normal_matmat(const arma::mat& P, arma::mat& Y, arma::mat& Z) const override {
        ++fused;
        op_.matmat(P, Y);
        op_.rmatmat(Y, Z);
    }
    mutable int single = 0;
    mutable int fused = 0;

private:
    actionet::DenseMatrixOperator op_;
};

void test_halko_driver() {
    const arma::vec spectrum = arma::logspace<arma::vec>(2, -1, 40);
    const arma::mat tall = with_singular_values(200, spectrum, 51);
    const arma::mat wide = tall.t();

    for (const bool is_wide : {false, true}) {
        const std::string shape = is_wide ? " (wide)" : " (tall)";
        const arma::mat& X = is_wide ? wide : tall;
        CountingOperator op(X);
        actionet::CpuOperatorBackend be(op);
        actionet::HalkoOptions opt;
        opt.k = 10;

        const actionet::SVDResult plain = actionet::halko(be, opt);
        report(op.single == 12 && op.fused == 0, "halko makes 2 * (iters + 1) passes" + shape);
        report(plain.U.n_rows == X.n_rows && plain.V.n_rows == X.n_cols && plain.U.n_cols == 10 &&
                   plain.V.n_cols == 10 && orthonormality_error(plain.U) < 1e-12 &&
                   orthonormality_error(plain.V) < 1e-12 && is_oriented(plain.U, plain.V),
               "halko returns oriented orthonormal factors" + shape);
        report(max_sigma_error(plain.sigma, spectrum) < 1e-3, "halko sigma" + shape,
               num(max_sigma_error(plain.sigma, spectrum)));

        op.single = op.fused = 0;
        opt.fused_power = true;
        const actionet::SVDResult fused = actionet::halko(be, opt);
        report(op.single == 0 && op.fused == 6, "fused halko makes iters + 1 passes" + shape);
        report(max_sigma_error(fused.sigma, spectrum) < 1e-3, "fused halko sigma" + shape,
               num(max_sigma_error(fused.sigma, spectrum)));
        if (!is_wide) {
            report(reconstruction_diff(fused, plain) < 1e-9, "fused halko equals the separate passes (tall)",
                   num(reconstruction_diff(fused, plain)));
        }
    }

    // Rank 4 < l: R is singular, so A' Q has to come from one extra pass.
    const arma::mat low_rank = with_singular_values(100, arma::vec{8, 4, 2, 1}, 53) * actionet::randNorm(4, 30, 54);
    CountingOperator op(low_rank);
    actionet::CpuOperatorBackend be(op);
    actionet::HalkoOptions opt;
    opt.k = 6;
    opt.fused_power = true;
    const actionet::SVDResult res = actionet::halko(be, opt);
    const arma::vec exact = arma::svd(low_rank);
    report(op.single == 1 && std::abs(res.sigma(3) / exact(3) - 1.0) < 1e-10 && res.sigma(4) < 1e-10 * exact(0),
           "fused halko recovers on a rank-deficient matrix", std::to_string(op.single) + " extra passes");

    const arma::sp_mat sparse(low_rank);
    report(reconstruction_diff(actionet::svdHalko(sparse, 4, 5, 0, false),
                               actionet::svdHalko(low_rank, 4, 5, 0, false)) < 1e-10,
           "svdHalko: sparse and dense input agree");

    // The oversampling is limited by the matrix, not taken from the requested components.
    const arma::mat small = with_singular_values(30, arma::linspace<arma::vec>(12, 1, 12), 55);
    const arma::vec small_exact = arma::svd(small);
    for (const int k : {4, 10, 50}) {
        const actionet::SVDResult s = actionet::svdHalko(small, k, 5, 0, false);
        const arma::uword expected = std::min(k, 10);
        report(s.sigma.n_elem == expected && s.diagnostics.n_matvec == 12 * std::min(k + 10, 12) &&
                   max_sigma_error(s.sigma, small_exact) < 1e-12,
               "svdHalko keeps k = " + std::to_string(k) + " up to min(m, n) - 2 and is exact with a full sketch",
               std::to_string(s.sigma.n_elem) + " components, error " + num(max_sigma_error(s.sigma, small_exact)));
    }

    bool threw = false;
    try {
        actionet::svdHalko(arma::mat(1, 5, arma::fill::ones), 1, 5, 0, false);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    report(threw, "svdHalko rejects a dimension below 2");
    const actionet::SVDResult tiny = actionet::svdHalko(arma::mat(arma::diagmat(arma::vec{3, 1})), 5, 5, 0, false);
    report(tiny.sigma.n_elem == 1 && std::abs(tiny.sigma(0) - 3.0) < 1e-10, "svdHalko handles a 2 x 2 matrix");
}

template <class F>
bool rejects(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// other_format keeps values, value type and implicit ones, for every input dtype, and narrows
// the indices.
void test_other_format() {
    arma::mat S = actionet::randNorm(70, 40, 93);
    S.elem(arma::find(S < 0.8)).zeros();
    const arma::sp_mat csc(S), csc_t(arma::mat(S.t()));
    const actionet::SparseView wide = actionet::view_of(csc);
    const arma::uword nnz = csc.n_nonzero;
    const std::vector<int32_t> ptr32(csc.col_ptrs, csc.col_ptrs + 41), idx32(csc.row_indices, csc.row_indices + nnz);
    const std::vector<int64_t> ptr64(csc.col_ptrs, csc.col_ptrs + 41), idx64(csc.row_indices, csc.row_indices + nnz);
    const std::vector<float> val32(csc.values, csc.values + nnz);
    using actionet::SparseFormat;
    const std::vector<actionet::SparseView> views = {
        wide,
        actionet::sparse_view(SparseFormat::CSC, 70, 40, nnz, ptr32.data(), idx32.data(), csc.values, true),
        actionet::sparse_view(SparseFormat::CSC, 70, 40, nnz, ptr64.data(), idx64.data(), val32.data(), true),
        actionet::sparse_view<int32_t, double>(SparseFormat::CSC, 70, 40, nnz, ptr32.data(), idx32.data(), nullptr,
                                               true)};
    for (const actionet::SparseView& A : views) {
        const actionet::kernels::OwnedSparse B = actionet::kernels::other_format(A);
        const auto* indptr = static_cast<const int32_t*>(B.view.indptr);
        const auto* indices = static_cast<const int32_t*>(B.view.indices);
        bool ok = B.view.fmt == SparseFormat::CSR && B.view.rows == 70 && B.view.cols == 40 && B.view.canonical &&
                  B.view.index_t == actionet::DType::I32 && B.view.indptr_t == actionet::DType::I32 &&
                  B.view.value_t == A.value_t && B.view.implicit_ones() == A.implicit_ones();
        for (arma::uword i = 0; ok && i <= 70; ++i) ok = indptr[i] == static_cast<int32_t>(csc_t.col_ptrs[i]);
        for (arma::uword p = 0; ok && p < nnz; ++p) {
            ok = indices[p] == static_cast<int32_t>(csc_t.row_indices[p]);
            if (ok && !A.implicit_ones()) {
                ok = A.value_t == actionet::DType::F32
                         ? static_cast<const float*>(B.view.values)[p] == static_cast<float>(csc_t.values[p])
                         : static_cast<const double*>(B.view.values)[p] == csc_t.values[p];
            }
        }
        report(ok, std::string("other_format: ") + actionet::dtype_name(A.index_t) + " indices, " +
                       (A.implicit_ones() ? "implicit ones" : actionet::dtype_name(A.value_t)));
    }
}

void test_svd_request_validation() {
    const arma::mat X = actionet::randNorm(12, 9, 91);
    const arma::mat row = actionet::randNorm(1, 9, 92);
    const actionet::DenseMatrixOperator op(X), row_op(row);
    for (const int alg : {actionet::ALG_LANCZOS, actionet::ALG_HALKO}) {
        const std::string name = alg == actionet::ALG_LANCZOS ? " (Lanczos)" : " (Halko)";
        bool all = true;
        for (const int k : {0, -1}) {
            all = all && rejects([&] { actionet::runSVD(X, k, 0, 0, alg, false); }) &&
                  rejects([&] { actionet::runSVD_Operator(op, k, 0, 0, alg, false); }) &&
                  rejects([&] { actionet::reduceKernel(X, k, alg, 0, 0, false); }) &&
                  rejects([&] { actionet::reduceKernel_Operator(op, k, alg, 0, 0, false); });
        }
        report(all, "SVD and kernel entry points reject k < 1" + name);
        report(rejects([&] { actionet::runSVD(row, 1, 0, 0, alg, false); }) &&
                   rejects([&] { actionet::runSVD_Operator(row_op, 1, 0, 0, alg, false); }),
               "SVD entry points reject a dimension below 2" + name);
        if (alg == actionet::ALG_HALKO) {
            report(actionet::runSVD_Operator(op, 50, 0, 0, alg, false).sigma.n_elem < 9,
                   "k above the limit is clamped" + name);
        }
    }
}

double max_abs(const arma::mat& X) { return arma::abs(X).max(); }

void check_filtered(const actionet::MatrixOperator& op, const arma::mat& dense, const std::string& name) {
    const arma::mat P = actionet::randNorm(dense.n_cols, 3, 71);
    const arma::mat Q = actionet::randNorm(dense.n_rows, 3, 72);
    arma::mat Y, W, Yn, Zn;
    op.matmat(P, Y);
    op.rmatmat(Q, W);
    op.normal_matmat(P, Yn, Zn);
    arma::vec y(dense.n_rows), w(dense.n_cols);
    op.matvec(P.col(1), y);
    op.rmatvec(Q.col(1), w);

    const double scale = std::max(1.0, max_abs(dense)) * static_cast<double>(dense.n_elem);
    const double err = std::max({max_abs(Y - dense * P), max_abs(W - dense.t() * Q), max_abs(Yn - dense * P),
                                 max_abs(Zn - dense.t() * dense * P) / scale, max_abs(y - dense * P.col(1)),
                                 max_abs(w - dense.t() * Q.col(1))});
    report(err < 1e-10, "RightFilteredOperator products: " + name, num(err));
    const double adjoint = max_abs(Q.t() * Y - W.t() * P);
    report(adjoint < 1e-9, "RightFilteredOperator adjoint: " + name, num(adjoint));
}

void test_right_filtered_operator() {
    for (const bool is_wide : {false, true}) {
        const std::string shape = is_wide ? "wide" : "tall";
        const arma::uword m = is_wide ? 25 : 80;
        const arma::uword n = is_wide ? 80 : 25;
        arma::mat S = actionet::randNorm(m, n, 61);
        S.elem(arma::find(S < 0.5)).zeros();
        const arma::sp_mat S_sp(S);
        const actionet::DenseMatrixOperator dense_op(S);
        const actionet::SparseMatrixOperator sparse_op(S_sp);

        const arma::mat A = actionet::randNorm(n, 3, 62);
        const arma::mat C = actionet::randNorm(n, 3, 63) / static_cast<double>(n);
        const arma::mat T = S + (S * C) * A.t();
        check_filtered(actionet::RightFilteredOperator(dense_op, A, C), T, shape + ", dense");
        check_filtered(actionet::RightFilteredOperator(sparse_op, A, C), T, shape + ", sparse");
        check_filtered(actionet::RightFilteredOperator(sparse_op, arma::mat(), arma::mat()), S,
                       shape + ", empty filter");

        // A second filter on top of the first equals one filter with both updates.
        arma::mat Z, R;
        arma::qr_econ(Z, R, actionet::randNorm(n, 2, 64));
        const actionet::RightFilteredOperator inner(sparse_op, A, C);
        const actionet::RightFilteredOperator outer(inner, Z, -Z);
        const arma::mat T2 = T - (T * Z) * Z.t();
        check_filtered(outer, T2, shape + ", nested");
    }

    const arma::mat S = with_singular_values(120, arma::linspace<arma::vec>(20, 1, 30), 65) + 0.5;
    const actionet::DenseMatrixOperator op(S);
    // Row centering: A = 1, C = -1/n.
    const actionet::RightFilteredOperator centered(op, arma::ones<arma::mat>(30, 1),
                                                   -arma::ones<arma::mat>(30, 1) / 30.0);
    const arma::mat T = S.each_col() - arma::mean(S, 1);
    const arma::vec exact = arma::svd(T);
    const actionet::SVDResult res = actionet::svdHalko(centered, 20, 5, 0, false);
    report(res.diagnostics.converged && max_sigma_error(res.sigma, exact) < 1e-10,
           "Halko on a RightFilteredOperator matches the dense SVD", num(max_sigma_error(res.sigma, exact)));

    int rejected = 0;
    for (int which = 0; which < 2; ++which) {
        try {
            actionet::RightFilteredOperator bad(op, arma::ones<arma::mat>(which == 0 ? 30 : 29, 1),
                                                arma::ones<arma::mat>(which == 0 ? 30 : 29, which == 0 ? 2 : 1));
        } catch (const std::invalid_argument&) {
            ++rejected;
        }
    }
    report(rejected == 2, "RightFilteredOperator rejects mismatched A and C");

    arma::mat nonfinite = arma::eye<arma::mat>(8, 3);
    nonfinite(2, 1) = arma::datum::nan;
    bool threw_nan = false;
    try {
        actionet::orthonormalize(nonfinite);
    } catch (const std::runtime_error&) {
        threw_nan = true;
    }
    report(threw_nan, "orthonormalize rejects NaN input");
}

// A sparse matrix with a decaying spectrum, so that Halko's variants can be compared.
arma::sp_mat sparse_test_matrix(arma::uword m, arma::uword n, std::uint64_t seed) {
    arma::mat dense = actionet::randNorm(m, 6, seed) * arma::diagmat(arma::vec{9, 7, 5, 4, 3, 2}) *
                      actionet::randNorm(6, n, seed + 1) + actionet::randNorm(m, n, seed + 2);
    dense.elem(arma::find(arma::abs(dense) < 1.2)).zeros();
    return arma::sp_mat(dense);
}

// SideProductOperator: S R rides on the first forward product, with the bits of a product of
// its own, and every other call is the call of S.
void test_side_product_operator() {
    const arma::uword m = 300, n = 90;
    const arma::sp_mat S = sparse_test_matrix(m, n, 81);
    const arma::mat X = actionet::randNorm(n, 5, 85);
    const arma::mat R = actionet::randNorm(n, 2, 86);
    const arma::mat P = actionet::randNorm(n, 7, 87);
    const arma::mat Q = actionet::randNorm(m, 3, 88);
    const actionet::SparseMatrixOperator plain(S);
    arma::mat want_Y, want_R, want_Yn, want_Zn, want_W;
    plain.matmat(X, want_Y);
    plain.matmat(R, want_R);
    plain.normal_matmat(P, want_Yn, want_Zn);
    plain.rmatmat(Q, want_W);
    using Widths = std::vector<arma::uword>;

    {
        // The first matmat.
        const ProbeOperator op(S, false, true);
        int calls = 0;
        arma::mat seen;
        const actionet::SideProductOperator side(op, R, [&](const arma::mat& SR) {
            ++calls;
            seen = SR;
        });
        report(!side.has_side() && side.rows() == m && side.cols() == n && !side.products_use_blas() &&
                   side.reads_storage_per_pass() && !side.normal_matmat_is_fused() && op.passes() == 0,
               "SideProductOperator has the shape and the traits of S and makes no product when built");
        arma::mat Y;
        side.matmat(X, Y);
        report(op.forward == 1 && op.forward_widths == Widths{7} && op.passes() == 1,
               "SideProductOperator: the first matmat is one product of S with [X, R]");
        report(bitwise(Y, want_Y) && side.has_side() && bitwise(side.side(), want_R),
               "SideProductOperator: S X and S R have the bits of separate products");
        report(calls == 1 && bitwise(seen, want_R), "SideProductOperator calls the callback once, with S R");

        arma::mat Y2, W, Yn, Zn;
        side.matmat(X, Y2);
        side.rmatmat(Q, W);
        side.normal_matmat(P, Yn, Zn);
        report(op.forward == 3 && op.transpose == 2 && op.forward_widths == Widths{7, 5, 7} && calls == 1 &&
                   bitwise(Y2, want_Y) && bitwise(W, want_W) && bitwise(Yn, want_Yn) &&
                   bitwise(Zn, want_Zn) && bitwise(side.side(), want_R) && op.passes() == 5,
               "SideProductOperator: later products are those of S");

        arma::imat labels(m, 1);
        for (arma::uword i = 0; i < m; ++i) labels(i, 0) = static_cast<arma::sword>(i % 3);
        arma::mat G, want_G;
        side.rmatmat_indicator(labels, arma::uvec{3}, G);
        plain.rmatmat_indicator(labels, arma::uvec{3}, want_G);
        report(op.indicator == 1 && bitwise(G, want_G), "SideProductOperator forwards rmatmat_indicator");
    }
    {
        // The first normal product of an operator without a fused pass: the default, and only
        // its forward product carries R.
        const ProbeOperator op(S, false, true);
        const actionet::SideProductOperator side(op, R);
        arma::mat Yn, Zn;
        side.normal_matmat(P, Yn, Zn);
        report(op.forward == 1 && op.transpose == 1 && op.normal == 0 && op.forward_widths == Widths{9} &&
                   bitwise(Yn, want_Yn) && bitwise(Zn, want_Zn) && bitwise(side.side(), want_R),
               "SideProductOperator: an unfused normal product carries R on its forward product only");
    }
    {
        // A fused operator: one normal product with [P, R]; Z loses the side columns.
        const ProbeOperator op(S, true, true);
        int calls = 0;
        const actionet::SideProductOperator side(op, R, [&](const arma::mat&) { ++calls; });
        arma::mat Yn, Zn;
        side.normal_matmat(P, Yn, Zn);
        report(side.normal_matmat_is_fused() && op.normal == 1 && op.normal_widths == Widths{9} && op.passes() == 1,
               "SideProductOperator: a fused normal product is one call of S with [P, R]");
        report(bitwise(Yn, want_Yn) && bitwise(Zn, want_Zn) && bitwise(side.side(), want_R) &&
                   calls == 1,
               "SideProductOperator: fused Y, Z and S R have the bits of separate products");
        side.normal_matmat(P, Yn, Zn);
        report(op.normal == 2 && op.normal_widths == Widths{9, 7} && bitwise(Zn, want_Zn) && calls == 1,
               "SideProductOperator: later fused products are those of S");
    }
    {
        // No forward product: side() makes it.
        const ProbeOperator op(S, true, true);
        int calls = 0;
        const actionet::SideProductOperator side(op, R, [&](const arma::mat&) { ++calls; });
        arma::mat W;
        side.rmatmat(Q, W);
        report(!side.has_side() && op.forward == 0, "SideProductOperator: a transposed product does not carry R");
        const bool same = bitwise(side.side(), want_R);
        report(same && op.forward == 1 && op.forward_widths == Widths{2} && calls == 1 && side.has_side(),
               "SideProductOperator: side() computes S R when no forward product was made");
        arma::mat Y;
        side.matmat(X, Y);
        report(op.forward_widths == Widths{2, 5} && bitwise(Y, want_Y),
               "SideProductOperator: products after side() are those of S");
    }
    {
        // A callback that throws ends the product; S R stays, and later calls pass through.
        const ProbeOperator op(S, false, true);
        actionet::SideProductOperator side(op, R, [](const arma::mat&) { throw std::invalid_argument("checked"); });
        arma::mat Y;
        bool threw = false;
        try {
            side.matmat(X, Y);
        } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()) == "checked";
        }
        report(threw && side.has_side() && bitwise(side.side(), want_R),
               "SideProductOperator: an exception of the callback leaves the product, S R is kept");
        side.matmat(X, Y);
        report(op.forward_widths == Widths{7, 5} && bitwise(Y, want_Y),
               "SideProductOperator: the operator works after the exception");
        const arma::mat taken = side.take_side();
        report(bitwise(taken, want_R), "SideProductOperator::take_side moves S R out");
    }
    {
        // No side columns: S itself, and the callback still runs once.
        const ProbeOperator op(S, true, true);
        int calls = 0;
        const actionet::SideProductOperator side(op, arma::mat(n, 0), [&](const arma::mat& SR) {
            calls += SR.n_rows == m && SR.n_cols == 0 ? 1 : 100;
        });
        arma::mat Yn, Zn, Y;
        side.normal_matmat(P, Yn, Zn);
        side.matmat(X, Y);
        report(op.normal_widths == Widths{7} && op.forward_widths == Widths{5} && bitwise(Yn, want_Yn) &&
                   bitwise(Zn, want_Zn) && bitwise(Y, want_Y) && calls == 1 && side.side().n_cols == 0,
               "SideProductOperator without side columns is S");
    }
    {
        const ProbeOperator op(S, false, false);
        bool threw = false;
        try {
            const actionet::SideProductOperator bad(op, arma::mat(n + 1, 2, arma::fill::zeros));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        const actionet::SideProductOperator side(op, R);
        report(threw && !side.reads_storage_per_pass(),
               "SideProductOperator rejects side columns of the wrong length and forwards reads_storage_per_pass");
    }
}

// svdHalko takes its variant from the operator: the fused one where a normal product is one
// pass, also through the wrappers.
void test_halko_follows_the_operator() {
    for (const bool is_wide : {false, true}) {
        const std::string shape = is_wide ? " (wide)" : " (tall)";
        const arma::sp_mat S = is_wide ? sparse_test_matrix(80, 200, 91) : sparse_test_matrix(200, 80, 91);
        const arma::vec exact = arma::svd(arma::mat(S));

        const ProbeOperator separate(S, false, true);
        const actionet::SVDResult plain = actionet::svdHalko(separate, 6, 5, 0, false);
        report(separate.forward == 6 && separate.transpose == 6 && separate.normal == 0,
               "svdHalko makes 2 * (iters + 1) passes over an operator without a fused pass" + shape);

        const ProbeOperator one_pass(S, true, true);
        const actionet::SVDResult fused = actionet::svdHalko(one_pass, 6, 5, 0, false);
        report(one_pass.normal == 6 && one_pass.forward == 0 && one_pass.transpose == 0 &&
                   one_pass.normal_widths == std::vector<arma::uword>(6, 16),
               "svdHalko makes iters + 1 passes over an operator with a fused pass" + shape,
               std::to_string(one_pass.normal) + " fused, " + std::to_string(one_pass.forward + one_pass.transpose) +
                   " single");
        report(fused.diagnostics.n_matvec == plain.diagnostics.n_matvec && is_oriented(fused.U, fused.V) &&
                   orthonormality_error(fused.U) < 1e-12 && orthonormality_error(fused.V) < 1e-12,
               "fused svdHalko returns oriented orthonormal factors and the same product count" + shape);
        report(max_sigma_error(fused.sigma, exact) < 1e-6 && max_sigma_error(plain.sigma, exact) < 1e-6,
               "fused and separate svdHalko sigma" + shape,
               num(max_sigma_error(fused.sigma, exact)) + " fused, " + num(max_sigma_error(plain.sigma, exact)));
        if (!is_wide) {
            // Both sketch the columns of a tall matrix: the same polynomial of it, up to rounding.
            report(arma::abs(fused.sigma / plain.sigma - 1.0).max() < 1e-12,
                   "fused svdHalko equals the separate passes on a tall matrix",
                   num(arma::abs(fused.sigma / plain.sigma - 1.0).max()));
        }

        // Through a filter, and through the side-product wrapper under it.
        const arma::mat A = arma::ones<arma::mat>(S.n_cols, 1);
        const arma::mat C = -A / static_cast<double>(S.n_cols);
        const arma::mat T = arma::mat(S).each_col() - arma::mean(arma::mat(S), 1);
        const arma::vec exact_T = arma::svd(T);
        one_pass.reset();
        const actionet::RightFilteredOperator filtered(one_pass, A, C);
        const actionet::SVDResult centered = actionet::svdHalko(filtered, 6, 5, 0, false);
        report(filtered.normal_matmat_is_fused() && filtered.reads_storage_per_pass() && one_pass.normal == 6 &&
                   one_pass.passes() == 6 && max_sigma_error(centered.sigma, exact_T) < 1e-6,
               "RightFilteredOperator forwards the fused pass" + shape, num(max_sigma_error(centered.sigma, exact_T)));

        one_pass.reset();
        const arma::mat R = actionet::randNorm(S.n_cols, 3, 95);
        arma::mat want_R;
        actionet::SparseMatrixOperator(S).matmat(R, want_R);
        const actionet::SideProductOperator with_side(one_pass, R);
        const actionet::RightFilteredOperator filtered_side(with_side, A, C);
        const actionet::SVDResult centered_side = actionet::svdHalko(filtered_side, 6, 5, 0, false);
        std::vector<arma::uword> widths(6, 16);
        widths[0] = 19;
        report(one_pass.passes() == 6 && one_pass.normal_widths == widths && bitwise(with_side.side(), want_R),
               "fused svdHalko with side columns makes iters + 1 passes, the first one wider" + shape);
        report(bitwise(centered_side.U, centered.U) && bitwise(centered_side.V, centered.V) &&
                   bitwise(centered_side.sigma, centered.sigma),
               "side columns do not change a bit of the fused solve" + shape);

        // Lanczos cannot fuse: the same products on both operators, and the same bits.
        separate.reset();
        one_pass.reset();
        const actionet::SVDResult l1 = actionet::svdLanczos(separate, 6, 1000, 0, false);
        const actionet::SVDResult l2 = actionet::svdLanczos(one_pass, 6, 1000, 0, false);
        report(one_pass.normal == 0 && one_pass.forward == separate.forward && one_pass.transpose == separate.transpose &&
                   bitwise(l1.U, l2.U) && bitwise(l1.V, l2.V) && bitwise(l1.sigma, l2.sigma),
               "svdLanczos does not use the fused pass" + shape);
    }

    const arma::sp_mat S = sparse_test_matrix(60, 40, 97);
    const arma::mat dense(S);
    report(!actionet::SparseMatrixOperator(S).normal_matmat_is_fused() &&
               !actionet::SparseMatrixOperator(S).reads_storage_per_pass() &&
               !actionet::DenseMatrixOperator(dense).normal_matmat_is_fused() &&
               !actionet::DenseMatrixOperator(dense).reads_storage_per_pass(),
           "in-memory operators report no fused pass and no storage passes");
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running decomposition utility tests\n");

    test_rand_norm_reference_values();
    test_rand_norm_fill_order_and_seeds();
    test_orthonormalize_well_conditioned();
    test_orthonormalize_fallback();
    test_svd_small();
    test_engine_orthonormalize_and_solve();
    test_cpu_operator_backend();
    test_gram_schmidt_basis();
    test_orient_svd();
    test_orient_columns();
    test_perturbed_svd_orientation();
    test_halko_driver();
    test_svd_request_validation();
    test_other_format();
    test_right_filtered_operator();
    test_side_product_operator();
    test_halko_follows_the_operator();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
