// Decomposition utilities: the portable sketch RNG, CholeskyQR2 orthonormalization and
// SVD sign orientation (utils_decomp.hpp), and the orientation of perturbedSVD outputs.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_decomp_utils

#include "decomposition/svd_main.hpp"
#include "utils_internal/utils_decomp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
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

    arma::field<arma::mat> field(3);
    field(0) = U;
    field(1) = arma::ones<arma::vec>(4);
    field(2) = V;

    actionet::orient_svd(U, V);
    actionet::orient_SVD(field);
    report(is_oriented(U, V), "orient_svd orients every column pair");
    report(arma::all(U.col(1) >= 0.0), "orient_svd flips a negative column pair");
    report(arma::approx_equal(U * V.t(), product, "absdiff", 1e-13), "orient_svd keeps U V'");
    report(arma::approx_equal(field(0), U, "absdiff", 0.0) && arma::approx_equal(field(2), V, "absdiff", 0.0),
           "orient_SVD (field) equals orient_svd (struct)");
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

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running decomposition utility tests\n");

    test_rand_norm_reference_values();
    test_rand_norm_fill_order_and_seeds();
    test_orthonormalize_well_conditioned();
    test_orthonormalize_fallback();
    test_orient_svd();
    test_perturbed_svd_orientation();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
