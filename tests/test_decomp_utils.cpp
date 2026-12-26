// Decomposition utilities: the portable sketch RNG, CholeskyQR2 orthonormalization and
// SVD sign orientation (utils_decomp.hpp), the orientation of perturbedSVD outputs, the
// Halko driver (halko_driver.hpp) and RightFilteredOperator.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_decomp_utils

#include "action/reduce_kernel.hpp"
#include "decomposition/halko_driver.hpp"
#include "decomposition/right_filtered_operator.hpp"
#include "decomposition/svd_halko.hpp"
#include "decomposition/svd_irbla.hpp"
#include "decomposition/svd_main.hpp"
#include "utils_internal/utils_decomp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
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

    actionet::orient_svd(U, V);
    report(is_oriented(U, V), "orient_svd orients every column pair");
    report(arma::all(U.col(1) >= 0.0), "orient_svd flips a negative column pair");
    report(arma::approx_equal(U * V.t(), product, "absdiff", 1e-13), "orient_svd keeps U V'");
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
    void matvec(const arma::vec& x, arma::vec& y) const override { op_.matvec(x, y); }
    void rmatvec(const arma::vec& x, arma::vec& y) const override { op_.rmatvec(x, y); }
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
    for (const int alg : {actionet::ALG_IRLB, actionet::ALG_HALKO}) {
        const std::string name = alg == actionet::ALG_IRLB ? " (IRLB)" : " (Halko)";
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
        report(actionet::runSVD_Operator(op, 50, 0, 0, alg, false).sigma.n_elem < 9,
               "k above the limit is clamped" + name);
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

void test_cache_transpose() {
    arma::mat S = actionet::randNorm(70, 40, 81);
    S.elem(arma::find(S < 0.8)).zeros();
    const arma::sp_mat csc(S);
    const arma::sp_mat csc_t(arma::mat(S.t()));
    actionet::SparseView csr_view = actionet::view_of(csc_t);  // CSC of S' read as CSR of S
    std::swap(csr_view.rows, csr_view.cols);
    csr_view.fmt = actionet::SparseFormat::CSR;

    const arma::mat P = actionet::randNorm(40, 4, 82);
    const arma::mat Q = actionet::randNorm(70, 4, 83);
    for (const actionet::SparseView& view : {actionet::view_of(csc), csr_view}) {
        actionet::SparseMatrixOperator plain(view), cached(view);
        cached.cache_transpose();
        cached.cache_transpose();
        const actionet::SparseMatrixOperator copy = cached;
        arma::mat Y0, Y1, W0, W1;
        arma::vec y0, y1, w0, w1;
        plain.matmat(P, Y0);
        copy.matmat(P, Y1);
        plain.rmatmat(Q, W0);
        copy.rmatmat(Q, W1);
        plain.matvec(P.col(0), y0);
        copy.matvec(P.col(0), y1);
        plain.rmatvec(Q.col(0), w0);
        copy.rmatvec(Q.col(0), w1);
        report(arma::approx_equal(Y0, Y1, "absdiff", 0.0) && arma::approx_equal(W0, W1, "absdiff", 0.0) &&
                   arma::approx_equal(y0, y1, "absdiff", 0.0) && arma::approx_equal(w0, w1, "absdiff", 0.0) &&
                   max_abs(Y0 - S * P) < 1e-12,
               std::string("cache_transpose keeps products bitwise equal: ") +
                   (view.fmt == actionet::SparseFormat::CSR ? "CSR" : "CSC"));
    }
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
    const actionet::SVDResult res = actionet::svdIRLB(centered, 8, 1000, 0, false);
    report(res.diagnostics.converged && max_sigma_error(res.sigma, exact) < 1e-8,
           "IRLB on a RightFilteredOperator matches the dense SVD", num(max_sigma_error(res.sigma, exact)));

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

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running decomposition utility tests\n");

    test_rand_norm_reference_values();
    test_rand_norm_fill_order_and_seeds();
    test_orthonormalize_well_conditioned();
    test_orthonormalize_fallback();
    test_orient_svd();
    test_perturbed_svd_orientation();
    test_halko_driver();
    test_svd_request_validation();
    test_cache_transpose();
    test_other_format();
    test_right_filtered_operator();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
