// Kernel reduction and orthogonalization (reduce_kernel.hpp, orthogonalization.hpp).
//
// The operator entry points must return the truncated SVD of the matrix their history
// describes, checked against a dense SVD. The field-returning entry points used by R must
// keep the low-rank update of the truncated SVD, checked against an explicit perturbedSVD.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_kernel_correction

#include "action/reduce_kernel.hpp"
#include "decomposition/orthogonalization.hpp"
#include "decomposition/svd_lanczos.hpp"
#include "decomposition/svd_main.hpp"
#include "utils_internal/utils_decomp.hpp"

#include "probe_operator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>

namespace {

using actionet::KernelReductionResult;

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
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3e > %.1e", value, tol);
    report(value <= tol, name, buf);
}

double max_abs(const arma::mat& X) { return X.is_empty() ? 0.0 : arma::abs(X).max(); }

constexpr arma::uword kCells = 150;
constexpr arma::uword kGenes = 60;
constexpr int kK = 6;

struct Data {
    arma::mat dense;
    arma::sp_mat sparse;
    arma::mat design;                // one-hot batches
    arma::Col<arma::sword> labels;
    arma::mat basal;
};

// Nonnegative sparse counts with a few programs, and gene shifts per batch.
Data make_data() {
    Data d;
    const arma::uword n_batches = 4;
    arma::mat X = arma::abs(actionet::randNorm(kCells, 5, 1)) * arma::abs(actionet::randNorm(5, kGenes, 2));
    d.labels.set_size(kCells);
    d.design.zeros(kCells, n_batches);
    const arma::mat shift = 2.0 * arma::abs(actionet::randNorm(n_batches, kGenes, 3));
    for (arma::uword i = 0; i < kCells; ++i) {
        const arma::uword b = (i * 7) % n_batches;
        d.labels(i) = static_cast<arma::sword>(b);
        d.design(i, b) = 1.0;
        X.row(i) += shift.row(b);
    }
    X += arma::abs(actionet::randNorm(kCells, kGenes, 4));
    X.elem(arma::find(X < 2.0)).zeros();
    d.dense = X;
    d.sparse = arma::sp_mat(X);
    d.basal.zeros(kGenes, 1);
    d.basal.rows(3, 9).ones();
    return d;
}

// The output must be the exact top-k SVD of S + B A'.
void check_direct(const arma::mat& S, const KernelReductionResult& r, bool rounded, const std::string& name) {
    arma::mat U, V;
    arma::vec s;
    const arma::mat target = S + r.B * r.A.t();
    if (!arma::svd_econ(U, s, V, target)) {
        if (!arma::svd_econ(U, s, V, target, "both", "std")) {
            report(false, name + ": reference svd_econ failed");
            return;
        }
    }
    const arma::uword k = r.sigma.n_elem;
    check_small(max_abs(r.sigma / s.head(k) - 1.0), 1e-8, name + ": sigma matches the dense SVD");
    double vectors = 0.0;
    for (arma::uword i = 0; i < k; ++i) {
        const double sign = arma::dot(V.col(i), r.U.col(i)) < 0.0 ? -1.0 : 1.0;
        vectors = std::max(vectors, max_abs(sign * V.col(i) - r.U.col(i)));
        const double cell = max_abs(sign * U.col(i) - r.S_r.col(i) / r.sigma(i));
        vectors = std::max(vectors, rounded ? std::max(0.0, cell - 0.5 * 0.01 / std::sqrt(double(S.n_rows))) : cell);
    }
    check_small(vectors, 1e-4, name + ": singular vectors match the dense SVD");
    check_small(max_abs(S * actionet::historyFilter(r.A) - r.B), 1e-10, name + ": B = S * historyFilter(A)");
}

void check_same(const KernelReductionResult& a, const KernelReductionResult& b, double tol, const std::string& name) {
    const bool shapes = arma::size(a.S_r) == arma::size(b.S_r) && arma::size(a.U) == arma::size(b.U) &&
                        arma::size(a.A) == arma::size(b.A) && arma::size(a.B) == arma::size(b.B);
    if (!shapes) {
        report(false, name, "shapes differ");
        return;
    }
    check_small(std::max({max_abs(a.S_r - b.S_r), max_abs(a.sigma - b.sigma), max_abs(a.U - b.U),
                          max_abs(a.A - b.A), max_abs(a.B - b.B)}), tol, name);
}

void check_throws(const std::function<void()>& f, const std::string& name) {
    bool threw = false;
    try {
        f();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    report(threw, name);
}

// S' D for a dense design.
arma::mat directions(const actionet::MatrixOperator& S, const arma::mat& design) {
    arma::mat Z;
    S.rmatmat(design, Z);
    return Z;
}

// rmatmat_indicator must equal the product with the one-hot matrix, bit for bit on sparse input.
void test_indicator(const Data& d) {
    const actionet::DenseMatrixOperator dense(d.dense);
    const actionet::SparseMatrixOperator sparse(d.sparse);
    const actionet::kernels::OwnedSparse csr_owned = actionet::kernels::other_format(actionet::view_of(d.sparse));
    const actionet::SparseMatrixOperator sparse_csr(csr_owned.view);

    // Two factors, the second with cells that have no level and an empty last level.
    const arma::uvec n_levels{4, 3};
    arma::imat labels(kCells, 2);
    labels.col(0) = d.labels;
    arma::mat one_hot(kCells, 7, arma::fill::zeros);
    one_hot.head_cols(4) = d.design;
    for (arma::uword i = 0; i < kCells; ++i) {
        labels(i, 1) = static_cast<arma::sword>(i % 3) - 1;
        if (labels(i, 1) >= 0) one_hot(i, 4 + static_cast<arma::uword>(labels(i, 1))) = 1.0;
    }
    const arma::mat expected = directions(sparse, one_hot);
    arma::mat Y;
    sparse.rmatmat_indicator(labels, n_levels, Y);
    report(arma::approx_equal(Y, expected, "absdiff", 0.0), "indicator product, sparse (CSC)");
    sparse_csr.rmatmat_indicator(labels, n_levels, Y);
    report(arma::approx_equal(Y, expected, "absdiff", 0.0), "indicator product, sparse (CSR)");
    dense.rmatmat_indicator(labels, n_levels, Y);
    check_small(max_abs(Y - expected), 1e-10, "indicator product, dense");
    sparse.rmatmat_indicator(arma::imat(kCells, 0), arma::uvec(), Y);
    report(Y.n_rows == kGenes && Y.n_cols == 0, "indicator product without factors is empty (sparse)");
    dense.rmatmat_indicator(arma::imat(kCells, 0), arma::uvec(), Y);
    report(Y.n_rows == kGenes && Y.n_cols == 0, "indicator product without factors is empty (dense)");
    const arma::imat all_missing(kCells, 2, arma::fill::value(-1));
    sparse.rmatmat_indicator(all_missing, arma::uvec{0, 0}, Y);
    report(Y.n_rows == kGenes && Y.n_cols == 0, "indicator product with 0 total levels is empty (sparse)");
    dense.rmatmat_indicator(all_missing, arma::uvec{0, 0}, Y);
    report(Y.n_rows == kGenes && Y.n_cols == 0, "indicator product with 0 total levels is empty (dense)");

    const actionet::MatrixOperator* const ops[] = {&dense, &sparse};
    for (const actionet::MatrixOperator* op : ops) {
        check_throws([&] { op->rmatmat_indicator(labels, arma::uvec{3, 3}, Y); }, "a label past the last level throws");
        check_throws([&] { op->rmatmat_indicator(labels, arma::uvec{4}, Y); }, "a missing level count throws");
        check_throws([&] { op->rmatmat_indicator(labels.head_rows(9), n_levels, Y); }, "too few labels throw");
    }
}

void test_direct_kernel(const Data& d) {
    const actionet::DenseMatrixOperator dense(d.dense);
    const actionet::SparseMatrixOperator sparse(d.sparse);
    const KernelReductionResult r = actionet::reduceKernel_Operator(sparse, kK, actionet::ALG_LANCZOS, 0, 0, false);
    check_direct(d.dense, r, true, "kernel, sparse");
    check_direct(d.dense, actionet::reduceKernel_Operator(dense, kK, actionet::ALG_LANCZOS, 0, 0, false), true,
                 "kernel, dense");
    report(r.svd_diagnostics.converged && r.svd_diagnostics.n_matvec > 0, "kernel reports its diagnostics");

    const arma::mat T = d.dense + r.B * r.A.t();
    check_small(max_abs(arma::sum(T, 1)), 1e-9, "kernel: the described matrix has zero cell means");
}

void test_direct_corrections(const Data& d) {
    const actionet::DenseMatrixOperator dense(d.dense);
    const actionet::SparseMatrixOperator sparse(d.sparse);
    const int lanczos = actionet::ALG_LANCZOS;
    const KernelReductionResult r = actionet::reduceKernel_Operator(sparse, kK, lanczos, 0, 0, false);

    const KernelReductionResult batch = actionet::orthogonalize(sparse, r, directions(sparse, d.design), lanczos);
    check_direct(d.dense, batch, false, "batch");
    // Four one-hot columns span the gene-mean direction, which the kernel already excludes.
    report(batch.A.n_cols == 5, "batch: three directions are appended to the history");
    // For a removed nullspace Z (K Z = 0), |Z' v_i| <= ||r_i|| / sigma_i <= tol * (sigma_0 / sigma_i).
    // At tol = 1e-5 with sigma_0 / sigma_5 ~ 3.25, the theoretical upper bound is ~3.3e-5 (matching 5e-5 in Python).
    check_small(max_abs(batch.A.tail_cols(3).t() * batch.U), 5e-5, "batch: no removed direction is left in U");
    report(batch.svd_diagnostics.converged && batch.svd_diagnostics.n_matvec > 0, "batch reports its diagnostics");

    arma::mat Z_labels;
    sparse.rmatmat_indicator(d.labels, arma::uvec{4}, Z_labels);
    check_same(actionet::orthogonalize(sparse, r, Z_labels, lanczos), batch, 0.0, "batch: labels equal the one-hot design");
    // The removed directions are the same columns, not only the same subspace, on other storage.
    const KernelReductionResult batch_dense = actionet::orthogonalize(dense, r, directions(dense, d.design), lanczos);
    check_same(batch_dense, batch, 1e-6, "batch: dense equals sparse");
    check_small(std::max(max_abs(batch_dense.A - batch.A), max_abs(batch_dense.B - batch.B)), 1e-10,
                "batch: dense and sparse give the same history columns");
    const KernelReductionResult scaled = actionet::orthogonalize(sparse, r, -3.0 * directions(sparse, d.design), lanczos);
    check_small(max_abs(scaled.A - batch.A), 1e-10, "batch: the history does not depend on the sign or scale of Z");

    const KernelReductionResult basal = actionet::orthogonalize(sparse, r, d.basal, lanczos);
    check_direct(d.dense, basal, false, "basal");
    const KernelReductionResult batch_basal = actionet::orthogonalize(sparse, batch, d.basal, lanczos);
    const KernelReductionResult basal_batch = actionet::orthogonalize(sparse, basal, directions(sparse, d.design), lanczos);
    check_direct(d.dense, batch_basal, false, "batch, then basal");
    check_small(max_abs(batch_basal.sigma / basal_batch.sigma - 1.0), 1e-8, "corrections commute");

    const KernelReductionResult again = actionet::orthogonalize(sparse, batch, directions(sparse, d.design), lanczos);
    check_same(again, batch, 0.0, "batch: correcting twice returns the input");
    report(again.svd_diagnostics.n_matvec == 0, "batch: a rank-0 correction runs no SVD");
}

void test_history_check(const Data& d) {
    const actionet::SparseMatrixOperator sparse(d.sparse);
    const KernelReductionResult r = actionet::reduceKernel_Operator(sparse, kK, actionet::ALG_LANCZOS, 0, 0, false);

    const arma::sp_mat log_data(arma::mat(arma::log1p(d.dense)));
    const actionet::SparseMatrixOperator other(log_data);
    check_throws([&] { actionet::orthogonalize(other, r, directions(other, d.design), actionet::ALG_HALKO); },
                 "correcting another matrix throws");

    KernelReductionResult no_ones = r;
    no_ones.A.shed_col(1);
    no_ones.B.shed_col(1);
    check_throws([&] { actionet::orthogonalize(sparse, no_ones, d.basal, actionet::ALG_HALKO); },
                 "a history without the centering columns throws");

    // float32 storage of the same data is accepted.
    const arma::sp_mat single(arma::conv_to<arma::mat>::from(arma::conv_to<arma::fmat>::from(d.dense * 1.1)) / 1.1);
    const actionet::SparseMatrixOperator rounded(single);
    const KernelReductionResult ok = actionet::orthogonalize(rounded, r, d.basal, actionet::ALG_LANCZOS);
    report(ok.A.n_cols == 3, "float32 rounding passes the history check");

    // A rank-0 correction on a mismatched matrix still fails the history check.
    const KernelReductionResult batch = actionet::orthogonalize(sparse, r, directions(sparse, d.design), actionet::ALG_LANCZOS);
    check_throws([&] { actionet::orthogonalize(other, batch, directions(other, d.design), actionet::ALG_LANCZOS); },
                 "rank-0 correction on another matrix still throws");

    // Row-centered dense input (B(:, 1) ~ 1e-16 roundoff) passes on the same matrix and throws on another.
    arma::mat row_centered = d.dense;
    row_centered.each_col() -= arma::mean(row_centered, 1);
    const actionet::DenseMatrixOperator rc_op(row_centered);
    const KernelReductionResult rc_red = actionet::reduceKernel_Operator(rc_op, kK, actionet::ALG_LANCZOS, 0, 0, false);
    const KernelReductionResult rc_batch = actionet::orthogonalize(rc_op, rc_red, directions(rc_op, d.design), actionet::ALG_LANCZOS);
    check_direct(row_centered, rc_batch, false, "row-centered batch");
    check_throws([&] { actionet::orthogonalize(other, rc_red, directions(other, d.design), actionet::ALG_LANCZOS); },
                 "row-centered reduction rejects another matrix");
}

// ---- Field-returning entry points (R) ------------------------------------------------------

KernelReductionResult brand_update(const KernelReductionResult& r, const arma::mat& B, const arma::mat& Z) {
    actionet::SVDResult svd;
    svd.U = r.S_r * arma::diagmat(1.0 / r.sigma);
    svd.sigma = r.sigma;
    svd.V = r.U;
    const actionet::PerturbedSVDResult p = actionet::perturbedSVD(svd, B, Z);
    KernelReductionResult out;
    out.S_r = p.U * arma::diagmat(p.sigma);
    out.sigma = p.sigma;
    out.U = p.V;
    out.A = arma::join_rows(r.A, Z);
    out.B = arma::join_rows(r.B, B);
    return out;
}

template <typename T>
void test_field_entry_points(const Data& d, const T& S, const std::string& storage) {
    const actionet::DenseMatrixOperator dense(d.dense);
    const actionet::SVDResult svd = actionet::runSVD_InMemory(S, kK, 0, 0, actionet::ALG_LANCZOS, false);
    const KernelReductionResult direct = actionet::reduceKernel_Operator(dense, kK, actionet::ALG_LANCZOS, 0, 0, false);
    const actionet::PerturbedSVDResult p = actionet::perturbedSVD(svd, direct.B, direct.A);
    KernelReductionResult expected;
    const double eps = 0.01 / std::sqrt(static_cast<double>(kCells));
    expected.S_r = arma::round(p.U / eps) * eps * arma::diagmat(p.sigma);
    expected.sigma = p.sigma;
    expected.U = p.V;
    expected.A = direct.A;
    expected.B = direct.B;

    const arma::field<arma::mat> field = actionet::reduceKernel(S, kK, actionet::ALG_LANCZOS, 0, 0, false);
    const KernelReductionResult r = actionet::kernelResultFromField(field);
    check_same(r, expected, 1e-9, "R reduceKernel keeps the low-rank update, " + storage);
    report(max_abs(r.sigma / direct.sigma - 1.0) > 1e-4, "R reduceKernel differs from the direct solve, " + storage);

    const auto check = [&](const arma::field<arma::mat>& out, const std::string& name) {
        const KernelReductionResult got = actionet::kernelResultFromField(out);
        const arma::mat Z = got.A.tail_cols(got.A.n_cols - 2);
        check_small(max_abs(got.B.tail_cols(Z.n_cols) + d.dense * Z), 1e-10, name + ": B = -S Z, " + storage);
        check_same(got, brand_update(r, -d.dense * Z, Z), 1e-8, name + " keeps the low-rank update, " + storage);
    };
    check(actionet::orthogonalizeBatchEffect(S, field, d.design), "R orthogonalizeBatchEffect");
    check(actionet::orthogonalizeBasal(S, field, d.basal), "R orthogonalizeBasal");
    if constexpr (std::is_same_v<T, arma::sp_mat>) {
        check(actionet::orthogonalizeBatchEffect_sparse_labels(S, field, d.labels, 4),
              "R orthogonalizeBatchEffect_sparse_labels");
    }
}

bool bitwise(const arma::mat& a, const arma::mat& b) {
    return arma::size(a) == arma::size(b) &&
           (a.is_empty() || std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0);
}

void test_operator_policy_determinism(const Data& d) {
    actionet::ExecutionPolicy pol1;
    pol1.n_threads = 1;
    actionet::ExecutionPolicy pol2;
    pol2.n_threads = 2;
    pol2.min_parallel_work = 1;

    // Exercise multi-block parallel paths (> 2 * kBlockRows = 2048 rows) as well as d.sparse.
    const arma::uword tall_cells = 2500;
    arma::mat X_tall = arma::abs(actionet::randNorm(tall_cells, 4, 11)) * arma::abs(actionet::randNorm(4, kGenes, 12));
    arma::Col<arma::sword> tall_labels(tall_cells);
    for (arma::uword i = 0; i < tall_cells; ++i) tall_labels(i) = static_cast<arma::sword>(i % 4);
    X_tall.elem(arma::find(X_tall < 1.5)).zeros();
    const arma::sp_mat S_tall(X_tall);

    const auto check_pair = [&](const arma::sp_mat& S, const arma::Col<arma::sword>& labels, const std::string& tag) {
        const actionet::SparseMatrixOperator op1(actionet::view_of(S), pol1);
        const actionet::SparseMatrixOperator op2(actionet::view_of(S), pol2);
        report(op1.execution_policy().n_threads == 1 && op2.execution_policy().n_threads == 2,
               "SparseMatrixOperator exposes execution_policy (" + tag + ")");

        const actionet::SVDResult svd1 = actionet::svdLanczos(op1, kK, 1000, 0, false);
        const actionet::SVDResult svd2 = actionet::svdLanczos(op2, kK, 1000, 0, false);
        report(bitwise(svd1.U, svd2.U) && bitwise(svd1.V, svd2.V) && bitwise(svd1.sigma, svd2.sigma) &&
                   svd1.diagnostics.n_matvec == svd2.diagnostics.n_matvec,
               "svdLanczos bitwise matches n_threads=1 vs n_threads=2 (" + tag + ")");

        const KernelReductionResult r1 = actionet::reduceKernel_Operator(op1, kK, actionet::ALG_LANCZOS, 0, 0, false);
        const KernelReductionResult r2 = actionet::reduceKernel_Operator(op2, kK, actionet::ALG_LANCZOS, 0, 0, false);
        arma::mat Z1, Z2;
        op1.rmatmat_indicator(labels, arma::uvec{4}, Z1);
        op2.rmatmat_indicator(labels, arma::uvec{4}, Z2);
        const KernelReductionResult b1 = actionet::orthogonalize(op1, r1, Z1, actionet::ALG_LANCZOS);
        const KernelReductionResult b2 = actionet::orthogonalize(op2, r2, Z2, actionet::ALG_LANCZOS);
        report(bitwise(b1.S_r, b2.S_r) && bitwise(b1.sigma, b2.sigma) && bitwise(b1.U, b2.U) &&
                   bitwise(b1.A, b2.A) && bitwise(b1.B, b2.B) &&
                   b1.svd_diagnostics.n_matvec == b2.svd_diagnostics.n_matvec,
               "orthogonalize bitwise matches n_threads=1 vs n_threads=2 (" + tag + ")");
    };

    check_pair(d.sparse, d.labels, "150x60");
    check_pair(S_tall, tall_labels, "2500x60");
}

// A tighter Lanczos tolerance must reach the solves inside the kernel and the correction.
void test_tolerance(const Data& d) {
    const auto lanczos = actionet::ALG_LANCZOS;
    const auto halko = actionet::ALG_HALKO;
    const actionet::SparseMatrixOperator S(d.sparse);
    const arma::mat Z = directions(S, d.design);
    const KernelReductionResult r = actionet::reduceKernel_Operator(S, kK, lanczos, 0, 0, false);
    const KernelReductionResult r_tight = actionet::reduceKernel_Operator(S, kK, lanczos, 0, 0, false, 1e-12);
    report(r_tight.svd_diagnostics.n_matvec > r.svd_diagnostics.n_matvec, "reduceKernel_Operator passes tol to Lanczos");
    check_direct(d.dense, r_tight, true, "kernel, tol = 1e-12");

    const KernelReductionResult c = actionet::orthogonalize(S, r, Z, lanczos);
    const KernelReductionResult c_tight = actionet::orthogonalize(S, r, Z, lanczos, 0, 0, 1e-12);
    report(c_tight.svd_diagnostics.n_matvec > c.svd_diagnostics.n_matvec, "orthogonalize passes tol to Lanczos");
    check_direct(d.dense, c_tight, false, "batch, tol = 1e-12");

    check_throws([&] { actionet::reduceKernel_Operator(S, kK, lanczos, 0, 0, false, -1.0); },
                 "reduceKernel_Operator rejects a negative tol");
    check_throws([&] { actionet::orthogonalize(S, r, Z, lanczos, 0, 0, -1.0); }, "orthogonalize rejects a negative tol");
    check_same(actionet::reduceKernel_Operator(S, kK, halko, 0, 0, false),
               actionet::reduceKernel_Operator(S, kK, halko, 0, 0, false, 1e-12), 0.0, "Halko kernel ignores tol");
}

bool same_bits(const arma::mat& a, const arma::mat& b) {
    return arma::size(a) == arma::size(b) && (a.n_elem == 0 || std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0);
}

bool same_bits(const KernelReductionResult& a, const KernelReductionResult& b) {
    return same_bits(a.S_r, b.S_r) && same_bits(a.sigma, b.sigma) && same_bits(a.U, b.U) && same_bits(a.A, b.A) &&
           same_bits(a.B, b.B) && a.svd_diagnostics.n_matvec == b.svd_diagnostics.n_matvec &&
           a.svd_diagnostics.converged == b.svd_diagnostics.converged;
}

// An operator whose products read storage (a backed sparse file) gets the setup products of
// the kernel and of a correction as side columns of the first forward product of the solve:
// one pass fewer, and not a bit of difference.  With a fused normal product on top, Halko
// needs iters + 1 passes for the solve.
void test_side_products(const Data& d) {
    const arma::mat Z = directions(actionet::SparseMatrixOperator(d.sparse), d.design);
    using Widths = std::vector<arma::uword>;

    for (const int alg : {actionet::ALG_LANCZOS, actionet::ALG_HALKO}) {
        const std::string name = alg == actionet::ALG_LANCZOS ? ", Lanczos" : ", Halko";
        const ProbeOperator memory(d.sparse, false, false);   // as an in-memory operator
        const ProbeOperator storage(d.sparse, false, true);   // as a backed CSC file, or Lanczos on any
        const KernelReductionResult r0 = actionet::reduceKernel_Operator(memory, kK, alg, 0, 0, false);
        const KernelReductionResult r1 = actionet::reduceKernel_Operator(storage, kK, alg, 0, 0, false);
        report(same_bits(r0, r1), "kernel with side products has the bits of the separate products" + name);
        report(storage.passes() == memory.passes() - 1 && memory.forward_widths.front() == 2,
               "kernel with side products makes one pass fewer" + name,
               std::to_string(storage.passes()) + " against " + std::to_string(memory.passes()));
        if (alg == actionet::ALG_HALKO) {
            // 150 cells and 60 genes: the sketch A * Omega of 16 columns, first by itself and
            // then with [a1, 1].
            report(memory.passes() == 14 && storage.passes() == 13 && storage.forward_widths.front() == 18 &&
                       memory.forward_widths[1] == 16,
                   "Halko kernel: 14 passes with separate setup products, 13 with side products");
        }

        memory.reset();
        storage.reset();
        const KernelReductionResult b0 = actionet::orthogonalize(memory, r0, Z, alg);
        const KernelReductionResult b1 = actionet::orthogonalize(storage, r1, Z, alg);
        report(same_bits(b0, b1) && storage.passes() == memory.passes() - 1,
               "batch correction with side products: same bits, one pass fewer" + name,
               std::to_string(storage.passes()) + " against " + std::to_string(memory.passes()));
        // Three new directions and the history check ride along.
        report(memory.forward_widths.front() == 4 && (alg != actionet::ALG_HALKO || storage.forward_widths.front() == 20),
               "batch correction: S [Z, C w] has 4 columns" + name);

        memory.reset();
        storage.reset();
        const KernelReductionResult c0 = actionet::orthogonalize(memory, b0, d.basal, alg);
        const KernelReductionResult c1 = actionet::orthogonalize(storage, b1, d.basal, alg);
        report(same_bits(c0, c1) && storage.passes() == memory.passes() - 1,
               "basal correction on top with side products: same bits, one pass fewer" + name);

        // A rank-0 correction has no solve: the check is a product of its own, as before.
        memory.reset();
        storage.reset();
        const KernelReductionResult again0 = actionet::orthogonalize(memory, b0, Z, alg);
        const KernelReductionResult again1 = actionet::orthogonalize(storage, b1, Z, alg);
        report(same_bits(again0, again1) && storage.passes() == 1 && memory.passes() == 1,
               "rank-0 correction: one product for the history check on both operators" + name);

        // A reduction without a history (the plain SVD): nothing to check, S Z rides alone.
        KernelReductionResult bare;
        {
            const actionet::SVDResult svd = actionet::svdLanczos(actionet::SparseMatrixOperator(d.sparse), kK, 1000, 0, false);
            bare.S_r = svd.U * arma::diagmat(svd.sigma);
            bare.sigma = svd.sigma;
            bare.U = svd.V;
        }
        memory.reset();
        storage.reset();
        const KernelReductionResult n0 = actionet::orthogonalize(memory, bare, d.basal, alg);
        const KernelReductionResult n1 = actionet::orthogonalize(storage, bare, d.basal, alg);
        report(same_bits(n0, n1) && storage.passes() == memory.passes() - 1 && n1.A.n_cols == 1,
               "correction of a reduction without history with side products: same bits" + name);

        // The history check now runs inside the solve, after its first forward product, with
        // the same exception and message.
        const arma::sp_mat log_data(arma::mat(arma::log1p(d.dense)));
        const ProbeOperator other_memory(log_data, false, false);
        const ProbeOperator other_storage(log_data, false, true);
        const arma::mat Z_other = directions(actionet::SparseMatrixOperator(log_data), d.design);
        std::string what_memory, what_storage;
        try {
            actionet::orthogonalize(other_memory, r0, Z_other, alg);
        } catch (const std::invalid_argument& e) {
            what_memory = e.what();
        }
        try {
            actionet::orthogonalize(other_storage, r0, Z_other, alg);
        } catch (const std::invalid_argument& e) {
            what_storage = e.what();
        }
        report(!what_memory.empty() && what_memory == what_storage &&
                   what_memory.find("does not match this matrix") != std::string::npos,
               "a mismatched history throws the same error from inside the solve" + name, what_storage);
        report(other_memory.passes() == 1 && other_storage.forward == 1 && other_storage.forward_widths.front() > 4,
               "the mismatch is found in the first forward product of the solve" + name,
               std::to_string(other_storage.passes()) + " passes");
    }

    // A fused normal product: one pass for the gene means, then iters + 1 for the solve.
    const ProbeOperator separate(d.sparse, false, true);
    const ProbeOperator fused(d.sparse, true, true);
    const int halko = actionet::ALG_HALKO;
    const KernelReductionResult r_separate = actionet::reduceKernel_Operator(separate, kK, halko, 0, 0, false);
    const KernelReductionResult r_fused = actionet::reduceKernel_Operator(fused, kK, halko, 0, 0, false);
    Widths expected(6, 16);
    expected[0] = 18;
    report(fused.passes() == 7 && fused.transpose == 1 && fused.normal == 6 && fused.normal_widths == expected,
           "fused Halko kernel: 7 passes, the first fused one with the two side columns",
           std::to_string(fused.passes()) + " passes");
    report(same_bits(r_fused.A, r_separate.A) && same_bits(r_fused.B, r_separate.B),
           "fused Halko kernel: the centering terms have the bits of the separate products");
    // 150 cells and 60 genes: both variants sketch the genes, so they agree up to rounding.
    check_small(max_abs(r_fused.sigma / r_separate.sigma - 1.0), 1e-12, "fused Halko kernel sigma equals unfused (cells >= genes)");
    check_small(max_abs(d.sparse * actionet::historyFilter(r_fused.A) - r_fused.B), 1e-10, "fused kernel: B = S * historyFilter(A)");

    separate.reset();
    fused.reset();
    const KernelReductionResult b_separate = actionet::orthogonalize(separate, r_separate, Z, halko);
    const KernelReductionResult b_fused = actionet::orthogonalize(fused, r_separate, Z, halko);
    expected[0] = 20;
    report(separate.passes() == 12 && fused.passes() == 6 && fused.normal_widths == expected,
           "fused Halko correction: iters + 1 passes (12 unfused), the first one with S [Z, C w]",
           std::to_string(fused.passes()) + " and " + std::to_string(separate.passes()) + " passes");
    report(same_bits(b_fused.A, b_separate.A) && same_bits(b_fused.B, b_separate.B),
           "fused Halko correction: the history has the bits of the separate products");
    check_small(max_abs(b_fused.sigma / b_separate.sigma - 1.0), 1e-12, "fused Halko correction sigma equals unfused (cells >= genes)");

    const arma::sp_mat log_data(arma::mat(arma::log1p(d.dense)));
    const ProbeOperator other(log_data, true, true);
    check_throws([&] { actionet::orthogonalize(other, r_separate, directions(actionet::SparseMatrixOperator(log_data), d.design), halko); },
                 "fused correction of another matrix throws");
    report(other.normal == 1 && other.passes() == 1, "fused correction: the mismatch is found after the first pass");
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running kernel and correction tests\n");
    const Data d = make_data();

    test_indicator(d);
    test_direct_kernel(d);
    test_direct_corrections(d);
    test_history_check(d);
    test_field_entry_points(d, d.dense, "dense");
    test_field_entry_points(d, d.sparse, "sparse");
    test_operator_policy_determinism(d);
    test_tolerance(d);
    test_side_products(d);

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
