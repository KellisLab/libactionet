// Comprehensive unit tests for Thick-Restart Block Golub-Kahan-Lanczos SVD
// (lanczos_driver.hpp, svd_lanczos.hpp, svd_lanczos.cpp).
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_svd_lanczos

#include "core/parallel.hpp"
#include "decomposition/lanczos_driver.hpp"
#include "decomposition/right_filtered_operator.hpp"
#include "decomposition/svd_lanczos.hpp"
#include "decomposition/svd_main.hpp"
#include "utils_internal/utils_decomp.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_tests_run = 0;
int g_tests_failed = 0;

void report(bool ok, const std::string& name, const std::string& details = "") {
    ++g_tests_run;
    if (!ok) {
        ++g_tests_failed;
    }
    std::fprintf(stderr, "  %s  %s%s\n", ok ? "PASS" : "FAIL", name.c_str(),
                 ok || details.empty() ? "" : ("  [" + details + "]").c_str());
}

void check_small(double value, double tol, const std::string& name) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%.3e > %.1e", value, tol);
    report(std::isfinite(value) && value <= tol, name, buf);
}

template <class Ex>
void check_throws(const std::function<void()>& f, const std::string& name) {
    try {
        f();
        report(false, name, "did not throw");
    } catch (const Ex&) {
        report(true, name);
    } catch (const std::exception& e) {
        report(false, name, std::string("wrong exception: ") + e.what());
    }
}

double max_abs(const arma::mat& X) {
    return X.is_empty() ? 0.0 : arma::abs(X).max();
}

double fro_norm(const arma::mat& X) {
    return X.is_empty() ? 0.0 : arma::norm(X, "fro");
}

bool bitwise_equal(const arma::mat& a, const arma::mat& b) {
    return arma::size(a) == arma::size(b) &&
           (a.is_empty() || std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0);
}

bool bitwise_equal_vec(const arma::vec& a, const arma::vec& b) {
    return a.n_elem == b.n_elem &&
           (a.is_empty() || std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0);
}

// Construct a matrix A (m x n) with exact prescribed singular values `spec`.
arma::mat make_matrix_with_spectrum(arma::uword m, arma::uword n, const arma::vec& spec, std::uint64_t seed) {
    const arma::uword r = spec.n_elem;
    arma::mat U = actionet::randNorm(m, r, seed);
    arma::mat V = actionet::randNorm(n, r, seed + 1000);
    actionet::orthonormalize(U);
    actionet::orthonormalize(V);
    return U * arma::diagmat(spec) * V.t();
}

// Sparse random matrix (m x n) with roughly `density` nonzeros.
arma::sp_mat make_sparse_matrix(arma::uword m, arma::uword n, double density, std::uint64_t seed) {
    arma::mat X = actionet::randNorm(m, n, seed);
    arma::mat mask = arma::abs(actionet::randNorm(m, n, seed + 777));
    // Keep entries whose mask exceeds threshold roughly matching `density`.
    const double cutoff = (density >= 0.5) ? 0.67 : ((density >= 0.2) ? 1.28 : 1.65);
    X.elem(arma::find(mask < cutoff)).zeros();
    return arma::sp_mat(X);
}

void verify_orientation(const actionet::SVDResult& res, const std::string& label) {
    bool ok = true;
    for (arma::uword i = 0; i < res.sigma.n_elem; ++i) {
        double n_up = 0, n_un = 0, n_vp = 0, n_vn = 0;
        for (arma::uword r = 0; r < res.U.n_rows; ++r) {
            const double val = res.U(r, i);
            if (val > 0.0) n_up += val * val;
            else n_un += val * val;
        }
        for (arma::uword r = 0; r < res.V.n_rows; ++r) {
            const double val = res.V(r, i);
            if (val > 0.0) n_vp += val * val;
            else n_vn += val * val;
        }
        if (std::sqrt(n_up) * std::sqrt(n_vp) + 1e-14 < std::sqrt(n_un) * std::sqrt(n_vn)) {
            ok = false;
            break;
        }
    }
    report(ok, label + ": orient_svd invariant");
}

void verify_svd_against_lapack(const arma::mat& A, const actionet::SVDResult& res,
                               double tol, const std::string& label, double sigma_rel_tol = 1e-8) {
    const arma::uword m = A.n_rows;
    const arma::uword n = A.n_cols;
    const arma::uword k = res.sigma.n_elem;

    report(res.U.n_rows == m && res.U.n_cols == k && res.V.n_rows == n && res.V.n_cols == k,
           label + ": output shapes");
    report(res.diagnostics.converged, label + ": converged");

    const arma::mat I_k = arma::eye<arma::mat>(k, k);
    check_small(fro_norm(res.U.t() * res.U - I_k), 1e-12, label + ": ||U'U - I||_F");
    check_small(fro_norm(res.V.t() * res.V - I_k), 1e-12, label + ": ||V'V - I||_F");

    arma::mat U_ref, V_ref;
    arma::vec s_ref;
    const bool ok = arma::svd_econ(U_ref, s_ref, V_ref, A);
    report(ok, label + ": reference svd_econ succeeded");
    if (!ok) return;

    const double s0 = s_ref.is_empty() ? 0.0 : s_ref(0);
    const double denom = (s0 > 0.0) ? s0 : 1.0;

    // Non-increasing non-negative singular values.
    bool mono = true;
    for (arma::uword i = 0; i < k; ++i) {
        if (res.sigma(i) < 0.0 || (i > 0 && res.sigma(i) > res.sigma(i - 1) + 1e-15 * denom)) {
            mono = false;
            break;
        }
    }
    report(mono, label + ": sigma non-negative non-increasing");

    check_small(max_abs(res.sigma - s_ref.head(k)) / denom, sigma_rel_tol, label + ": sigma vs LAPACK");
    check_small(fro_norm(res.U.t() * A * res.V - arma::diagmat(res.sigma)) / denom, 1e-11,
                label + ": ||U'AV - diag(sigma)||_F / s0");

    const double res_bound = std::sqrt(static_cast<double>(k)) * std::max(tol, 1e-12) * 2.0;
    check_small(fro_norm(A * res.V - res.U * arma::diagmat(res.sigma)) / denom, res_bound,
                label + ": ||AV - U diag(sigma)||_F / s0");
    check_small(fro_norm(A.t() * res.U - res.V * arma::diagmat(res.sigma)) / denom, res_bound,
                label + ": ||A'U - V diag(sigma)||_F / s0");
    verify_orientation(res, label);
}

class ShapeOnlyOperator : public actionet::MatrixOperator {
public:
    ShapeOnlyOperator(arma::uword rows, arma::uword cols) : rows_(rows), cols_(cols) {}
    arma::uword rows() const override { return rows_; }
    arma::uword cols() const override { return cols_; }
    void matmat(const arma::mat&, arma::mat&) const override {
        throw std::logic_error("ShapeOnlyOperator::matmat called");
    }
    void rmatmat(const arma::mat&, arma::mat&) const override {
        throw std::logic_error("ShapeOnlyOperator::rmatmat called");
    }
private:
    arma::uword rows_;
    arma::uword cols_;
};

class CancellingOperator : public actionet::MatrixOperator {
public:
    CancellingOperator(const arma::sp_mat& S, const actionet::CancellationToken* tok, int cancel_after)
        : inner_(S), token_(tok), cancel_after_(cancel_after) {}

    arma::uword rows() const override { return inner_.rows(); }
    arma::uword cols() const override { return inner_.cols(); }
    actionet::ExecutionPolicy execution_policy() const override {
        actionet::ExecutionPolicy pol;
        pol.cancel = token_;
        return pol;
    }

    void matmat(const arma::mat& X, arma::mat& Y) const override {
        if (++calls_ >= cancel_after_) token_->request();
        inner_.matmat(X, Y);
    }
    void rmatmat(const arma::mat& X, arma::mat& Y) const override {
        if (++calls_ >= cancel_after_) token_->request();
        inner_.rmatmat(X, Y);
    }

    int calls() const { return calls_.load(); }

private:
    actionet::SparseMatrixOperator inner_;
    const actionet::CancellationToken* token_;
    int cancel_after_;
    mutable std::atomic<int> calls_{0};
};

// ---- Test Suites ---------------------------------------------------------------------------

void test_invalid_requests() {
    const arma::mat A = actionet::randNorm(10, 8, 1);
    const actionet::DenseMatrixOperator op(A);

    check_throws<std::invalid_argument>([&] { actionet::svdLanczos(op, 0, 10, 0, false); }, "k = 0 throws invalid_argument");
    check_throws<std::invalid_argument>([&] { actionet::svdLanczos(op, -3, 10, 0, false); }, "k < 0 throws invalid_argument");

    const arma::mat row1 = actionet::randNorm(1, 8, 2);
    const arma::mat col1 = actionet::randNorm(8, 1, 3);
    check_throws<std::invalid_argument>([&] { actionet::svdLanczos(row1, 1, 10, 0, false); }, "m < 2 throws invalid_argument");
    check_throws<std::invalid_argument>([&] { actionet::svdLanczos(col1, 1, 10, 0, false); }, "n < 2 throws invalid_argument");

    {
        actionet::LanczosOptions opt;
        opt.k = 3;
        opt.block_size = 0;
        check_throws<std::invalid_argument>([&] { actionet::svdLanczos(op, opt); }, "block_size = 0 throws invalid_argument");
    }
    {
        actionet::LanczosOptions opt;
        opt.k = 3;
        opt.work = -1;
        check_throws<std::invalid_argument>([&] { actionet::svdLanczos(op, opt); }, "work < 0 throws invalid_argument");
    }
    {
        actionet::LanczosOptions opt;
        opt.k = 3;
        opt.tol = -1e-5;
        check_throws<std::invalid_argument>([&] { actionet::svdLanczos(op, opt); }, "tol < 0 throws invalid_argument");
    }
    {
        actionet::LanczosOptions opt;
        opt.k = 3;
        opt.tol = std::numeric_limits<double>::quiet_NaN();
        check_throws<std::invalid_argument>([&] { actionet::svdLanczos(op, opt); }, "NaN tol throws invalid_argument");
    }
    {
        actionet::LanczosOptions opt;
        opt.k = 3;
        opt.tol = std::numeric_limits<double>::infinity();
        check_throws<std::invalid_argument>([&] { actionet::svdLanczos(op, opt); }, "Inf tol throws invalid_argument");
    }

    const arma::uword big = static_cast<arma::uword>(INT_MAX) + 1;
    const ShapeOnlyOperator over_rows(big, 10);
    const ShapeOnlyOperator over_cols(10, big);
    check_throws<std::overflow_error>([&] { actionet::svdLanczos(over_rows, 5, 1, 0, false); },
                                      "rows > INT_MAX throws overflow_error");
    check_throws<std::overflow_error>([&] { actionet::svdLanczos(over_cols, 5, 1, 0, false); },
                                      "cols > INT_MAX throws overflow_error");

    const ShapeOnlyOperator huge_ws(INT_MAX, INT_MAX);
    check_throws<std::length_error>([&] { actionet::svdLanczos(huge_ws, 1 << 30, 1, 0, false); },
                                    "unaddressable workspace throws length_error");

    arma::mat nan_mat = actionet::randNorm(10, 8, 17);
    nan_mat(3, 4) = std::numeric_limits<double>::quiet_NaN();
    check_throws<std::runtime_error>([&] { actionet::svdLanczos(nan_mat, 3, 10, 0, false); },
                                     "NaN matrix throws runtime_error");
    arma::mat inf_mat = actionet::randNorm(10, 8, 18);
    inf_mat(2, 5) = std::numeric_limits<double>::infinity();
    check_throws<std::runtime_error>([&] { actionet::svdLanczos(inf_mat, 3, 10, 0, false); },
                                     "Inf matrix throws runtime_error");
}

void test_zero_matrices() {
    const auto check_zero = [](const arma::mat& Z_dense, const std::string& label) {
        const arma::sp_mat Z_sparse(Z_dense);
        const actionet::SVDResult rd = actionet::svdLanczos(Z_dense, 6, 100, 0, false);
        const actionet::SVDResult rs = actionet::svdLanczos(Z_sparse, 6, 100, 0, false);
        for (const auto& [res, tag] : std::vector<std::pair<actionet::SVDResult, std::string>>{{rd, label + " dense"}, {rs, label + " sparse"}}) {
            report(res.diagnostics.converged && res.diagnostics.n_restarts == 0,
                   tag + ": converged in 0 restarts");
            check_small(max_abs(res.sigma), 0.0, tag + ": sigma == 0");
            const arma::mat I_k = arma::eye<arma::mat>(res.sigma.n_elem, res.sigma.n_elem);
            check_small(max_abs(res.U.t() * res.U - I_k), 1e-12, tag + ": U orthonormal");
            check_small(max_abs(res.V.t() * res.V - I_k), 1e-12, tag + ": V orthonormal");
        }
    };
    check_zero(arma::zeros<arma::mat>(80, 40), "zero tall 80x40");
    check_zero(arma::zeros<arma::mat>(40, 80), "zero wide 40x80");
}

void test_rank_deficient() {
    for (const arma::uword rank : std::vector<arma::uword>{1, 3, 5}) {
        arma::vec spec(rank);
        for (arma::uword i = 0; i < rank; ++i) spec(i) = 10.0 / static_cast<double>(i + 1);
        const arma::mat A = make_matrix_with_spectrum(120, 60, spec, 100 + rank);
        const arma::sp_mat S(A);

        const int k = 8;
        const actionet::SVDResult rd = actionet::svdLanczos(A, k, 200, 0, false);
        const actionet::SVDResult rs = actionet::svdLanczos(S, k, 200, 0, false);

        for (const auto& [res, tag] : std::vector<std::pair<actionet::SVDResult, std::string>>{
                 {rd, "rank=" + std::to_string(rank) + " dense"},
                 {rs, "rank=" + std::to_string(rank) + " sparse"}}) {
            report(res.diagnostics.converged, tag + ": converged");
            check_small(max_abs(res.sigma.head(rank) - spec) / spec(0), 1e-10, tag + ": nonzero singular values");
            check_small(max_abs(res.sigma.tail(k - rank)) / spec(0), 1e-12, tag + ": zero singular values");
            const arma::mat I_k = arma::eye<arma::mat>(k, k);
            check_small(max_abs(res.U.t() * res.U - I_k), 1e-12, tag + ": U orthonormal");
            check_small(max_abs(res.V.t() * res.V - I_k), 1e-12, tag + ": V orthonormal");
            check_small(max_abs(res.U.t() * A * res.V - arma::diagmat(res.sigma)) / spec(0), 1e-11,
                        tag + ": U'AV == diag(sigma)");
        }
    }

    // Larger rank-deficient matrix with k = 15, rank = 10.
    arma::vec spec10 = arma::linspace<arma::vec>(20.0, 2.0, 10);
    const arma::mat A10 = make_matrix_with_spectrum(180, 90, spec10, 501);
    const actionet::SVDResult r10 = actionet::svdLanczos(A10, 15, 200, 0, false);
    report(r10.diagnostics.converged, "rank=10 k=15: converged");
    check_small(max_abs(r10.sigma.head(10) - spec10) / spec10(0), 1e-10, "rank=10 k=15: top 10 exact");
    check_small(max_abs(r10.sigma.tail(5)) / spec10(0), 1e-12, "rank=10 k=15: trailing 5 zero");
}

void test_extreme_scaling() {
    const arma::sp_mat S_base = make_sparse_matrix(200, 80, 0.25, 42);
    const arma::mat A_base(S_base);
    const int k = 10;

    const actionet::SVDResult base_d = actionet::svdLanczos(A_base, k, 1000, 0, false);
    const actionet::SVDResult base_s = actionet::svdLanczos(S_base, k, 1000, 0, false);

    const std::vector<std::pair<double, std::string>> scales = {
        {1e-30, "1e-30"},
        {1e30, "1e30"},
        {std::ldexp(1.0, -100), "2^-100"},
        {std::ldexp(1.0, 100), "2^100"},
        {1e-200, "1e-200"},
        {1e200, "1e200"},
    };

    for (const auto& [scale, tag] : scales) {
        const arma::mat A_sc = A_base * scale;
        const arma::sp_mat S_sc = S_base * scale;
        const actionet::SVDResult rd = actionet::svdLanczos(A_sc, k, 1000, 0, false);
        const actionet::SVDResult rs = actionet::svdLanczos(S_sc, k, 1000, 0, false);

        report(rd.diagnostics.converged, "scale " + tag + " dense: converged");
        report(rs.diagnostics.converged, "scale " + tag + " sparse: converged");
        check_small(max_abs(rd.sigma / scale - base_d.sigma) / base_d.sigma(0), 1e-10,
                    "scale " + tag + " dense: sigma/scale matches");
        check_small(max_abs(rs.sigma / scale - base_s.sigma) / base_s.sigma(0), 1e-10,
                    "scale " + tag + " sparse: sigma/scale matches");

        // Subspace agreement: ||U_sc' * U_base - diag(+-1)|| or sin(theta) via I - U_sc' U_base U_base' U_sc.
        const arma::mat I_k = arma::eye<arma::mat>(k, k);
        const arma::mat M_d = rd.U.t() * base_d.U;
        const arma::mat M_s = rs.U.t() * base_s.U;
        check_small(max_abs(M_d.t() * M_d - I_k), 1e-9, "scale " + tag + " dense: U subspace matches");
        check_small(max_abs(M_s.t() * M_s - I_k), 1e-9, "scale " + tag + " sparse: U subspace matches");

        // Exact power-of-two scaling preserves restart and matvec counts.
        if (tag == "2^-100" || tag == "2^100") {
            report(rs.diagnostics.n_restarts == base_s.diagnostics.n_restarts &&
                       rs.diagnostics.n_matvec == base_s.diagnostics.n_matvec,
                   "scale " + tag + " sparse: identical restart/matvec counts");
        }
    }
}

void test_shapes_and_lapack_parity() {
    // Tall (300 x 80), wide (80 x 300), and square (150 x 150), both dense and sparse.
    const std::vector<std::tuple<arma::uword, arma::uword, int, std::string>> cases = {
        {300, 80, 12, "tall 300x80"},
        {80, 300, 12, "wide 80x300"},
        {150, 150, 12, "square 150x150"},
    };

    for (const auto& [m, n, k, label] : cases) {
        const arma::sp_mat S = make_sparse_matrix(m, n, 0.2, 1000 + m + n);
        const arma::mat A(S);

        const actionet::SVDResult rd = actionet::svdLanczos(A, k, 1000, 0, false);
        const actionet::SVDResult rs = actionet::svdLanczos(S, k, 1000, 0, false);

        verify_svd_against_lapack(A, rd, 1e-5, label + " dense");
        verify_svd_against_lapack(A, rs, 1e-5, label + " sparse");

        // Transpose parity: svdLanczos(A) and svdLanczos(A.t()) match singular values.
        const actionet::SVDResult rt = actionet::svdLanczos(arma::mat(A.t()), k, 1000, 0, false);
        check_small(max_abs(rt.sigma - rd.sigma) / rd.sigma(0), 1e-10, label + ": transpose sigma parity");

        // CSR vs CSC format invariance: bitwise identical on SparseMatrixOperator.
        const actionet::kernels::OwnedSparse S_csr = actionet::kernels::other_format(actionet::view_of(S));
        const actionet::SparseMatrixOperator op_csc(S);
        const actionet::SparseMatrixOperator op_csr(S_csr.view);
        const actionet::SVDResult r_csc = actionet::svdLanczos(op_csc, k, 1000, 0, false);
        const actionet::SVDResult r_csr = actionet::svdLanczos(op_csr, k, 1000, 0, false);
        report(bitwise_equal(r_csc.U, r_csr.U) &&
                   bitwise_equal(r_csc.V, r_csr.V) &&
                   bitwise_equal_vec(r_csc.sigma, r_csr.sigma) &&
                   r_csc.diagnostics.n_restarts == r_csr.diagnostics.n_restarts &&
                   r_csc.diagnostics.n_matvec == r_csr.diagnostics.n_matvec,
               label + ": CSR vs CSC bitwise identical");
    }
}

void test_small_matrices() {
    const std::vector<std::tuple<arma::uword, arma::uword, int, arma::uword, std::string>> cases = {
        {2, 2, 1, 1, "2x2 k=1"},
        {2, 2, 5, 1, "2x2 k=5 clamped"},
        {3, 5, 2, 2, "3x5 k=2"},
        {3, 5, 10, 2, "3x5 k=10 clamped"},
        {10, 8, 5, 5, "10x8 k=5"},
        {8, 10, 5, 5, "8x10 k=5"},
        {50, 100, 30, 30, "50x100 k=30"},
    };

    for (const auto& [m, n, k_req, k_exp, label] : cases) {
        const arma::mat A = actionet::randNorm(m, n, 2000 + m * 31 + n);
        const arma::sp_mat S(A);

        const actionet::SVDResult rd = actionet::svdLanczos(A, k_req, 100, 0, false);
        const actionet::SVDResult rs = actionet::svdLanczos(S, k_req, 100, 0, false);

        for (const auto& [res, tag] : std::vector<std::pair<actionet::SVDResult, std::string>>{
                 {rd, label + " dense"}, {rs, label + " sparse"}}) {
            report(res.sigma.n_elem == k_exp, tag + ": effective k matches");
            report(res.diagnostics.converged && res.diagnostics.n_restarts == 0,
                   tag + ": exact full-space exit in 0 restarts");
            verify_svd_against_lapack(A, res, 1e-12, tag, 1e-11);
        }
    }

    // tol == 0.0 and block_size > d_small on a small full-space matrix (10 x 8).
    {
        const arma::mat A = actionet::randNorm(10, 8, 2555);
        const actionet::DenseMatrixOperator op(A);
        actionet::LanczosOptions opt;
        opt.k = 5;
        opt.block_size = 32;
        opt.tol = 0.0;
        const actionet::SVDResult res = actionet::svdLanczos(op, opt);
        report(res.diagnostics.converged && res.diagnostics.n_restarts == 0,
               "10x8 tol=0 block_size=32: exact full-space exit");
        verify_svd_against_lapack(A, res, 1e-12, "10x8 tol=0 block_size=32", 1e-11);
    }
}

void test_flat_and_clustered_spectra() {
    // 1. Flat geometric spectrum 0.99^i on 200 x 100 -> forces multiple thick restarts.
    {
        const arma::uword m = 200, n = 100;
        arma::vec spec(n);
        for (arma::uword i = 0; i < n; ++i) spec(i) = std::pow(0.99, static_cast<double>(i));
        const arma::mat A = make_matrix_with_spectrum(m, n, spec, 3001);
        const actionet::DenseMatrixOperator op(A);

        actionet::LanczosOptions opt;
        opt.k = 10;
        opt.block_size = 8;
        opt.work = 32;  // tight enough to guarantee multiple restarts
        opt.tol = 1e-5;
        opt.max_restarts = 500;
        const actionet::SVDResult res = actionet::svdLanczos(op, opt);
        report(res.diagnostics.converged && res.diagnostics.n_restarts > 0,
               "flat geometric 0.99^i: converged with n_restarts > 0 (n_restarts=" +
                   std::to_string(res.diagnostics.n_restarts) + ")");
        verify_svd_against_lapack(A, res, opt.tol, "flat geometric 0.99^i");
    }

    // 2. Tightly clustered plateau separated by 1e-3 on 200 x 100.
    {
        const arma::uword m = 200, n = 100;
        arma::vec spec(n);
        for (arma::uword i = 0; i < n; ++i) spec(i) = 1.0 - 1e-3 * static_cast<double>(i);
        const arma::mat A = make_matrix_with_spectrum(m, n, spec, 3002);
        const actionet::DenseMatrixOperator op(A);

        actionet::LanczosOptions opt;
        opt.k = 12;
        opt.block_size = 8;
        opt.work = 40;
        opt.tol = 1e-5;
        opt.max_restarts = 500;
        const actionet::SVDResult res = actionet::svdLanczos(op, opt);
        report(res.diagnostics.converged && res.diagnostics.n_restarts > 0,
               "plateau 1-1e-3*i: converged with n_restarts > 0 (n_restarts=" +
                   std::to_string(res.diagnostics.n_restarts) + ")");
        verify_svd_against_lapack(A, res, opt.tol, "plateau 1-1e-3*i");
    }

    // 3. Exact repeated singular value multiplicities up to b (= 8): mult-4 at 10.0 and mult-8 at 5.0.
    {
        const arma::uword m = 200, n = 100;
        arma::vec spec(n);
        for (arma::uword i = 0; i < 4; ++i) spec(i) = 10.0;
        for (arma::uword i = 4; i < 12; ++i) spec(i) = 5.0;
        for (arma::uword i = 12; i < n; ++i) spec(i) = 2.0 * std::pow(0.95, static_cast<double>(i - 12));
        const arma::mat A = make_matrix_with_spectrum(m, n, spec, 3003);
        const actionet::DenseMatrixOperator op(A);

        actionet::LanczosOptions opt;
        opt.k = 16;
        opt.block_size = 8;
        opt.work = 56;
        opt.tol = 1e-6;
        opt.max_restarts = 500;
        const actionet::SVDResult res = actionet::svdLanczos(op, opt);
        report(res.diagnostics.converged, "exact multiplicity 4 & 8 (b=8): converged");
        verify_svd_against_lapack(A, res, opt.tol, "exact multiplicity 4 & 8 (b=8)");
    }

    // 4. Tight cluster of 12 singular values (> b = 8) separated by 1e-4, plus exact mult-12 with b=12.
    {
        const arma::uword m = 200, n = 100;
        arma::vec spec_cluster(n);
        for (arma::uword i = 0; i < 4; ++i) spec_cluster(i) = 10.0;
        for (arma::uword i = 4; i < 16; ++i) {
            spec_cluster(i) = 5.0 * (1.0 - 1e-4 * static_cast<double>(i - 4));
        }
        for (arma::uword i = 16; i < n; ++i) {
            spec_cluster(i) = 2.0 * std::pow(0.95, static_cast<double>(i - 16));
        }
        const arma::mat A_cl = make_matrix_with_spectrum(m, n, spec_cluster, 3004);
        const actionet::DenseMatrixOperator op_cl(A_cl);

        actionet::LanczosOptions opt_cl;
        opt_cl.k = 18;
        opt_cl.block_size = 8;
        opt_cl.work = 56;
        opt_cl.tol = 1e-6;
        opt_cl.max_restarts = 500;
        const actionet::SVDResult res_cl = actionet::svdLanczos(op_cl, opt_cl);
        report(res_cl.diagnostics.converged, "tight 12-cluster (> b=8): converged");
        verify_svd_against_lapack(A_cl, res_cl, opt_cl.tol, "tight 12-cluster (> b=8)");

        // Exact multiplicity-12 resolved completely when block_size >= 12.
        arma::vec spec_m12(n);
        for (arma::uword i = 0; i < 4; ++i) spec_m12(i) = 10.0;
        for (arma::uword i = 4; i < 16; ++i) spec_m12(i) = 5.0;
        for (arma::uword i = 16; i < n; ++i) spec_m12(i) = 2.0 * std::pow(0.95, static_cast<double>(i - 16));
        const arma::mat A_m12 = make_matrix_with_spectrum(m, n, spec_m12, 3005);
        const actionet::DenseMatrixOperator op_m12(A_m12);

        actionet::LanczosOptions opt_m12;
        opt_m12.k = 18;
        opt_m12.block_size = 12;
        opt_m12.work = 60;
        opt_m12.tol = 1e-6;
        opt_m12.max_restarts = 500;
        const actionet::SVDResult res_m12 = actionet::svdLanczos(op_m12, opt_m12);
        report(res_m12.diagnostics.converged, "exact multiplicity 12 (b=12): converged");
        verify_svd_against_lapack(A_m12, res_m12, opt_m12.tol, "exact multiplicity 12 (b=12)");
    }
}

void test_block_sizes_and_custom_work() {
    const arma::sp_mat S = make_sparse_matrix(200, 90, 0.2, 4001);
    const arma::mat A(S);
    const actionet::SparseMatrixOperator sp_op(S);
    const actionet::DenseMatrixOperator dn_op(A);

    for (const int bs : std::vector<int>{1, 4, 8, 16}) {
        actionet::LanczosOptions opt;
        opt.k = 8;
        opt.block_size = bs;
        opt.work = 0;
        opt.tol = 1e-6;
        const actionet::SVDResult rs = actionet::svdLanczos(sp_op, opt);
        const actionet::SVDResult rd = actionet::svdLanczos(dn_op, opt);
        verify_svd_against_lapack(A, rs, opt.tol, "block_size=" + std::to_string(bs) + " sparse");
        verify_svd_against_lapack(A, rd, opt.tol, "block_size=" + std::to_string(bs) + " dense");
    }

    // Custom tight work values, including work = k + 1, k + 3, and d_small - 1 (rectangular adjoint).
    for (const int work : std::vector<int>{9, 11, 20, 89}) {
        actionet::LanczosOptions opt;
        opt.k = 8;
        opt.block_size = 8;
        opt.work = work;
        opt.tol = 1e-5;
        opt.max_restarts = 500;
        const actionet::SVDResult rs = actionet::svdLanczos(sp_op, opt);
        const actionet::SVDResult rd = actionet::svdLanczos(dn_op, opt);
        verify_svd_against_lapack(A, rs, opt.tol, "work=" + std::to_string(work) + " sparse");
        verify_svd_against_lapack(A, rd, opt.tol, "work=" + std::to_string(work) + " dense");
    }
}

void test_max_restarts_non_convergence() {
    const arma::uword m = 250, n = 150;
    arma::vec spec(n);
    for (arma::uword i = 0; i < n; ++i) spec(i) = 1.0 - 5e-4 * static_cast<double>(i);
    const arma::mat A = make_matrix_with_spectrum(m, n, spec, 5001);
    const arma::sp_mat S(A);
    const actionet::DenseMatrixOperator dn_op(A);
    const actionet::SparseMatrixOperator sp_op(S);

    for (const int max_r : std::vector<int>{1, 2, 3}) {
        actionet::LanczosOptions opt;
        opt.k = 10;
        opt.block_size = 8;
        opt.work = 32;
        opt.max_restarts = max_r;
        opt.tol = 1e-10;
        opt.verbose = false;

        for (const auto& [op_ptr, tag] : std::vector<std::pair<const actionet::MatrixOperator*, std::string>>{
                 {&dn_op, "max_restarts=" + std::to_string(max_r) + " dense"},
                 {&sp_op, "max_restarts=" + std::to_string(max_r) + " sparse"}}) {
            const actionet::SVDResult res = actionet::svdLanczos(*op_ptr, opt);
            report(!res.diagnostics.converged, tag + ": converged == false");
            report(res.diagnostics.n_restarts == max_r, tag + ": n_restarts == max_restarts");
            const arma::mat I_k = arma::eye<arma::mat>(opt.k, opt.k);
            check_small(max_abs(res.U.t() * res.U - I_k), 1e-12, tag + ": U orthonormal");
            check_small(max_abs(res.V.t() * res.V - I_k), 1e-12, tag + ": V orthonormal");
            check_small(max_abs(res.U.t() * A * res.V - arma::diagmat(res.sigma)) / spec(0), 1e-10,
                        tag + ": valid partial SVD U'AV == diag(sigma)");
        }
    }
}

void test_per_column_dgks_stress() {
    // 7 columns orthogonal to Q, 1 column almost in span(Q) with residual norm drop 1e-10.
    const arma::uword d = 200, q = 20, b = 8;
    arma::mat Q = actionet::randNorm(d, q, 6001);
    actionet::orthonormalize(Q);

    arma::mat W = actionet::randNorm(d, b, 6002);
    // Make all columns of W orthogonal to Q first.
    W -= Q * (Q.t() * W);
    for (arma::uword c = 0; c < b; ++c) W.col(c) /= arma::norm(W.col(c), 2);
    // Corrupt column 3 with a huge component in span(Q) so its orthogonal residual is 1e-10.
    W.col(3) = Q.col(0) + 1e-10 * W.col(3);

    const arma::mat dummy_dense = arma::eye<arma::mat>(d, 4);
    const arma::sp_mat dummy_sparse = arma::speye<arma::sp_mat>(d, 4);
    const actionet::DenseMatrixOperator dn_op(dummy_dense);
    const actionet::SparseMatrixOperator sp_op(dummy_sparse);

    for (const auto& [op_ptr, tag] : std::vector<std::pair<const actionet::MatrixOperator*, std::string>>{
             {&dn_op, "Engine::Blas"}, {&sp_op, "Engine::Team"}}) {
        actionet::CpuOperatorBackend be(*op_ptr);
        arma::mat W_copy = W;
        arma::mat H;
        be.project_out_block(Q, q, W_copy, &H);
        // Normalize column 3 and verify it remains orthogonal to Q to machine precision.
        W_copy.col(3) /= arma::norm(W_copy.col(3), 2);
        check_small(max_abs(Q.t() * W_copy.col(3)), 1e-14, "per-column DGKS (" + tag + "): ||Q' w3||_max");
        // Verify projection reconstruction W_in == Q * H + W_out (before normalizing col 3).
        arma::mat W_copy2 = W;
        arma::mat H2;
        be.project_out_block(Q, q, W_copy2, &H2);
        check_small(max_abs(W - (Q * H2 + W_copy2)), 1e-14, "per-column DGKS (" + tag + "): W = Q*H + W_out");
    }
}

void test_cancellation() {
    const arma::sp_mat S = make_sparse_matrix(300, 120, 0.2, 7001);

    // 1. Pre-cancelled token throws Cancelled immediately with 0 matvecs.
    {
        actionet::CancellationToken tok;
        tok.request();
        CancellingOperator op(S, &tok, 999999);
        check_throws<actionet::Cancelled>([&] { actionet::svdLanczos(op, 10, 100, 0, false); },
                                          "pre-cancelled token throws Cancelled");
        report(op.calls() == 0, "pre-cancelled token performs 0 operator calls");
    }

    // 2. Mid-solve cancellation throws Cancelled promptly after 2 operator calls.
    {
        actionet::CancellationToken tok;
        CancellingOperator op(S, &tok, 2);
        check_throws<actionet::Cancelled>([&] { actionet::svdLanczos(op, 10, 100, 0, false); },
                                          "mid-solve cancellation throws Cancelled");
        report(op.calls() == 2, "mid-solve cancellation stops right after triggering call (calls=" +
                                    std::to_string(op.calls()) + ")");
    }
}

void test_bitwise_thread_determinism() {
    // Medium (300 x 80) and tall (2500 x 80, spanning > 2 * 1024-row blocks) sparse matrices,
    // plus RightFilteredOperator.
    const std::vector<std::tuple<arma::uword, arma::uword, std::string>> shapes = {
        {300, 80, "300x80"},
        {2500, 80, "2500x80"},
    };

    for (const auto& [m, n, label] : shapes) {
        const arma::sp_mat S = make_sparse_matrix(m, n, 0.15, 8000 + m);
        const arma::mat A_filt = actionet::randNorm(n, 3, 8100 + m);
        const arma::mat C_filt = actionet::randNorm(n, 3, 8200 + m);

        actionet::ExecutionPolicy pol1;
        pol1.n_threads = 1;
        pol1.min_parallel_work = 1;

        const actionet::SparseMatrixOperator op1(actionet::view_of(S), pol1);
        const actionet::RightFilteredOperator rf1(op1, A_filt, C_filt);

        actionet::LanczosOptions opt;
        opt.k = 10;
        opt.block_size = 8;
        opt.work = 32;  // forces restarts so compact_basis is exercised too
        opt.tol = 1e-6;

        const actionet::SVDResult ref_sp = actionet::svdLanczos(op1, opt);
        const actionet::SVDResult ref_rf = actionet::svdLanczos(rf1, opt);

        for (const int nt : std::vector<int>{2, 4, 8}) {
            actionet::ExecutionPolicy pol;
            pol.n_threads = nt;
            pol.min_parallel_work = 1;

            const actionet::SparseMatrixOperator op_t(actionet::view_of(S), pol);
            const actionet::RightFilteredOperator rf_t(op_t, A_filt, C_filt);

            const actionet::SVDResult res_sp = actionet::svdLanczos(op_t, opt);
            const actionet::SVDResult res_rf = actionet::svdLanczos(rf_t, opt);

            report(bitwise_equal(ref_sp.U, res_sp.U) &&
                       bitwise_equal(ref_sp.V, res_sp.V) &&
                       bitwise_equal_vec(ref_sp.sigma, res_sp.sigma) &&
                       ref_sp.diagnostics.converged == res_sp.diagnostics.converged &&
                       ref_sp.diagnostics.n_restarts == res_sp.diagnostics.n_restarts &&
                       ref_sp.diagnostics.n_matvec == res_sp.diagnostics.n_matvec,
                   "sparse " + label + ": 1t == " + std::to_string(nt) + "t bitwise identical");

            report(bitwise_equal(ref_rf.U, res_rf.U) &&
                       bitwise_equal(ref_rf.V, res_rf.V) &&
                       bitwise_equal_vec(ref_rf.sigma, res_rf.sigma) &&
                       ref_rf.diagnostics.converged == res_rf.diagnostics.converged &&
                       ref_rf.diagnostics.n_restarts == res_rf.diagnostics.n_restarts &&
                       ref_rf.diagnostics.n_matvec == res_rf.diagnostics.n_matvec,
                   "RightFiltered " + label + ": 1t == " + std::to_string(nt) + "t bitwise identical");
        }
    }
}

void test_seeds_and_reproducibility() {
    const arma::sp_mat S = make_sparse_matrix(200, 80, 0.2, 9001);
    const actionet::SVDResult r0a = actionet::svdLanczos(S, 10, 1000, 0, false);
    const actionet::SVDResult r0b = actionet::svdLanczos(S, 10, 1000, 0, false);
    const actionet::SVDResult r1  = actionet::svdLanczos(S, 10, 1000, 1, false);

    report(bitwise_equal(r0a.U, r0b.U) && bitwise_equal(r0a.V, r0b.V) &&
               bitwise_equal_vec(r0a.sigma, r0b.sigma),
           "same seed reproduces bitwise identical result");
    check_small(max_abs(r0a.sigma - r1.sigma) / r0a.sigma(0), 1e-10,
                "seed 0 and seed 1 converge to identical singular values");
}

// Largest sine of the angles between span(U) and the first k columns of U_ref.
double subspace_error(const arma::mat& U, const arma::mat& U_ref) {
    const arma::mat Uk = U_ref.head_cols(U.n_cols);
    return arma::norm(U - Uk * (Uk.t() * U), 2);
}

bool same_svd(const actionet::SVDResult& a, const actionet::SVDResult& b) {
    return bitwise_equal(a.U, b.U) && bitwise_equal(a.V, b.V) && bitwise_equal_vec(a.sigma, b.sigma) &&
           a.diagnostics.n_restarts == b.diagnostics.n_restarts && a.diagnostics.n_matvec == b.diagnostics.n_matvec;
}

void test_tolerance() {
    // The convergence bound is relative to sigma_1, so a dominant sigma_1 leaves the trailing
    // vectors inaccurate at the default; a tighter tolerance fixes them.
    const arma::uword m = 600, n = 300;
    const int k = 10;
    arma::mat U = actionet::randNorm(m, n, 9101), V = actionet::randNorm(n, n, 9102);
    actionet::orthonormalize(U);
    actionet::orthonormalize(V);
    arma::vec spec = arma::linspace<arma::vec>(1.0, 0.4, n);
    spec(0) = 1000.0;
    const arma::mat A = U * arma::diagmat(spec) * V.t();
    const arma::sp_mat S(A);
    const actionet::DenseMatrixOperator dense(A);
    const actionet::SparseMatrixOperator sparse(S);

    const actionet::SVDResult loose = actionet::svdLanczos(dense, k, 1000, 0, false);
    const actionet::SVDResult tight = actionet::svdLanczos(dense, k, 1000, 0, false, 1e-10);
    report(loose.diagnostics.converged && tight.diagnostics.converged, "tol: both solves converge");
    report(subspace_error(loose.U, U) > 1e-3, "tol: a dominant sigma_1 limits the vectors at the default",
           std::to_string(subspace_error(loose.U, U)));
    check_small(subspace_error(tight.U, U), 1e-5, "tol = 1e-10: subspace error");
    check_small(max_abs(tight.sigma / spec.head(k) - 1.0), 1e-10, "tol = 1e-10: relative sigma error");

    // The dispatchers pass tol on, and their default is the solver's.
    const auto lanczos = actionet::ALG_LANCZOS;
    report(same_svd(actionet::runSVD_Operator(sparse, k, 0, 0, lanczos, false), actionet::svdLanczos(S, k, 1000, 0, false)) &&
               same_svd(actionet::runSVD_InMemory(S, k, 0, 0, lanczos, false), actionet::svdLanczos(S, k, 1000, 0, false)) &&
               same_svd(actionet::runSVD_InMemory(A, k, 0, 0, lanczos, false), loose),
           "tol: the default of runSVD_* is that of svdLanczos");
    report(same_svd(actionet::runSVD_Operator(dense, k, 0, 0, lanczos, false, 1e-10), tight) &&
               same_svd(actionet::runSVD_InMemory(A, k, 0, 0, lanczos, false, 1e-10), tight) &&
               same_svd(actionet::svdLanczos(A, k, 1000, 0, false, 1e-10), tight) &&
               same_svd(actionet::runSVD_InMemory(S, k, 0, 0, lanczos, false, 1e-10),
                        actionet::svdLanczos(S, k, 1000, 0, false, 1e-10)),
           "tol: runSVD_* pass it to Lanczos");
    for (const double bad : {-1e-5, std::numeric_limits<double>::quiet_NaN()}) {
        check_throws<std::invalid_argument>([&] { actionet::runSVD_Operator(dense, k, 0, 0, lanczos, false, bad); },
                                            "tol: runSVD_Operator rejects " + std::to_string(bad));
        check_throws<std::invalid_argument>([&] { actionet::runSVD_InMemory(S, k, 0, 0, lanczos, false, bad); },
                                            "tol: runSVD_InMemory rejects " + std::to_string(bad));
    }
    const auto halko = actionet::ALG_HALKO;
    report(same_svd(actionet::runSVD_Operator(sparse, k, 0, 0, halko, false),
                    actionet::runSVD_Operator(sparse, k, 0, 0, halko, false, 1e-12)),
           "tol: Halko ignores it");
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running Thick-Restart Block Lanczos SVD tests\n");

    test_invalid_requests();
    test_zero_matrices();
    test_rank_deficient();
    test_extreme_scaling();
    test_shapes_and_lapack_parity();
    test_small_matrices();
    test_flat_and_clustered_spectra();
    test_block_sizes_and_custom_work();
    test_max_restarts_non_convergence();
    test_per_column_dgks_stress();
    test_cancellation();
    test_bitwise_thread_determinism();
    test_seeds_and_reproducibility();
    test_tolerance();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
