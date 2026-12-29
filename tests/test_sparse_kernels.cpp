// Sparse kernels against Armadillo 15.8.1 (the vendored copy).
//
// Tiers:
//   - float64 values and implicit ones: bitwise (T0) against sp_mat * mat,
//     sp_mat.t() * mat and their vector forms, except the T2 cases below;
//   - T2 (rtol 1e-12): k >= 2 with k == (inner dimension of the product) / 100.
//     There glue_times_sparse_dense takes its transpose-based path and then
//     glue_times_dense_sparse's OpenMP branch, which computes each output row
//     with BLAS gemv, whose summation order is the BLAS library's;
//   - float32 values: rtol 1e-5 against the float64 data (and bitwise against
//     Armadillo on the float32 values widened to float64, outside T2).
// Every kernel must also be bitwise identical for n_threads 1, 2, 7 and 16, with full teams
// (min_parallel_work = 1) also for small matrices, and with the default rule.
// A matrix processed in consecutive blocks of its outer slices (spmm_block, group_sum_block,
// sums_block) must give the bits of the whole-matrix kernels for every partition into blocks,
// for n_threads 1, 2, 8 and 48 and for column-major and row-major outputs.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_sparse_kernels

#include "core/views.hpp"
#include "core/views_arma.hpp"
#include "decomposition/matrix_operator.hpp"
#include "kernels/sparse_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using actionet::DenseView;
using actionet::DType;
using actionet::ExecutionPolicy;
using actionet::SparseFormat;
using actionet::SparseView;
namespace kn = actionet::kernels;

int g_tests_run = 0;
int g_tests_failed = 0;
int g_t2_cases = 0;
int g_t2_bitwise = 0;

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

template <class F>
bool throws_invalid_argument(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

bool bitwise(const arma::mat& a, const arma::mat& b) {
    return a.n_rows == b.n_rows && a.n_cols == b.n_cols &&
           (a.n_elem == 0 || std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0);
}

// max |a - b| / max |b| (0 when b is all zero and a equals it).
double rel_err(const arma::mat& a, const arma::mat& b) {
    if (a.n_rows != b.n_rows || a.n_cols != b.n_cols) return INFINITY;
    if (a.n_elem == 0) return 0.0;
    const double diff = arma::abs(a - b).max();
    const double scale = arma::abs(b).max();
    return scale > 0.0 ? diff / scale : diff;
}

// 0: the default policy, whose team size depends on the work.
ExecutionPolicy threads(int n) {
    ExecutionPolicy pol;
    pol.n_threads = n;
    if (n > 0) pol.min_parallel_work = 1;
    return pol;
}

const int kThreadCounts[] = {0, 1, 2, 7, 16};
const arma::uword kWidths[] = {1, 2, 31, 128};

bool is_t2(arma::uword k, arma::uword inner) { return k >= 2 && k == inner / 100; }

// ---- Test matrices -----------------------------------------------------------

struct Shape {
    std::string name;
    arma::uword rows, cols;
    double density;
    uint64_t seed;
    arma::uword empty_row_begin = 0, empty_row_end = 0;  // rows with no entries
    arma::uword empty_col_begin = 0, empty_col_end = 0;  // columns with no entries
    long long dense_row = -1;                            // a row with every entry set
    long long dense_col = -1;                            // a column with every entry set
};

arma::sp_mat make_matrix(const Shape& s) {
    std::mt19937_64 rng(s.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> value(-1.0, 1.0);
    std::vector<arma::uword> rows_out, cols_out;
    std::vector<double> vals;
    std::vector<uint8_t> present(s.rows);
    for (arma::uword j = 0; j < s.cols; ++j) {
        std::fill(present.begin(), present.end(), 0);
        if (s.density > 0.0) {
            const double log_q = std::log1p(-s.density);
            double r = std::floor(std::log(1.0 - u01(rng)) / log_q);
            while (r < static_cast<double>(s.rows)) {
                present[static_cast<size_t>(r)] = 1;
                r += 1.0 + std::floor(std::log(1.0 - u01(rng)) / log_q);
            }
        }
        if (s.dense_row >= 0) present[static_cast<size_t>(s.dense_row)] = 1;
        if (static_cast<long long>(j) == s.dense_col) std::fill(present.begin(), present.end(), 1);
        for (arma::uword i = s.empty_row_begin; i < s.empty_row_end; ++i) present[i] = 0;
        if (j >= s.empty_col_begin && j < s.empty_col_end) std::fill(present.begin(), present.end(), 0);
        for (arma::uword i = 0; i < s.rows; ++i) {
            if (!present[i]) continue;
            double v = value(rng);
            if (v == 0.0) v = 0.5;
            rows_out.push_back(i);
            cols_out.push_back(j);
            vals.push_back(v);
        }
    }
    arma::umat locations(2, vals.size());
    for (size_t p = 0; p < vals.size(); ++p) {
        locations(0, p) = rows_out[p];
        locations(1, p) = cols_out[p];
    }
    return arma::sp_mat(locations, arma::vec(vals), s.rows, s.cols);
}

arma::mat random_dense(arma::uword rows, arma::uword cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> value(-1.0, 1.0);
    arma::mat X(rows, cols);
    for (arma::uword i = 0; i < X.n_elem; ++i) X[i] = value(rng);
    return X;
}

arma::sp_mat with_values(const arma::sp_mat& S, bool ones, bool round_to_float) {
    arma::sp_mat R = S;
    R.sync();
    for (arma::uword p = 0; p < R.n_nonzero; ++p) {
        double& v = arma::access::rw(R.values[p]);
        v = ones ? 1.0 : (round_to_float ? static_cast<double>(static_cast<float>(v)) : v);
    }
    return R;
}

enum class Vals { F64, F32, Ones };
const char* vals_name(Vals v) { return v == Vals::F64 ? "f64" : (v == Vals::F32 ? "f32" : "ones"); }

// Owned compressed arrays of S in one format and index type.
template <class I>
struct Csx {
    SparseFormat fmt;
    arma::uword rows, cols, nnz;
    std::vector<I> indptr, indices;
    std::vector<double> f64;
    std::vector<float> f32;

    SparseView view(Vals vals) const {
        SparseView v = actionet::sparse_view<I, double>(fmt, static_cast<int64_t>(rows), static_cast<int64_t>(cols),
                                                        static_cast<int64_t>(nnz), indptr.data(), indices.data(),
                                                        nullptr, true);
        if (vals == Vals::F64) v.values = f64.data();
        if (vals == Vals::F32) {
            v.values = f32.data();
            v.value_t = DType::F32;
        }
        return v;
    }
};

template <class I>
Csx<I> to_csx(const arma::sp_mat& S, SparseFormat fmt) {
    const arma::sp_mat M = fmt == SparseFormat::CSC ? S : arma::sp_mat(S.t());
    M.sync();
    Csx<I> c{fmt, S.n_rows, S.n_cols, S.n_nonzero, {}, {}, {}, {}};
    for (arma::uword q = 0; q <= M.n_cols; ++q) c.indptr.push_back(static_cast<I>(M.col_ptrs[q]));
    for (arma::uword p = 0; p < M.n_nonzero; ++p) {
        c.indices.push_back(static_cast<I>(M.row_indices[p]));
        c.f64.push_back(M.values[p]);
        c.f32.push_back(static_cast<float>(M.values[p]));
    }
    return c;
}

// ---- Products ----------------------------------------------------------------

struct Refs {
    arma::sp_mat S, S32, S1;  // float64 data, float32-rounded values, implicit ones
    const arma::sp_mat& exact(Vals v) const { return v == Vals::F64 ? S : (v == Vals::F32 ? S32 : S1); }
};

// Checks spmm or spmm_t of one view for every width and thread count.
std::string check_product(const SparseView& A, const Refs& refs, Vals vals, bool transpose, uint64_t seed) {
    const arma::sp_mat& S = refs.S;
    const arma::uword n_src = transpose ? S.n_rows : S.n_cols;
    for (const arma::uword k : kWidths) {
        const arma::mat X = random_dense(n_src, k, seed + k);
        const arma::mat want = transpose ? arma::mat(refs.exact(vals).t() * X) : arma::mat(refs.exact(vals) * X);
        arma::mat first;
        for (const int t : kThreadCounts) {
            arma::mat Y;
            if (transpose) {
                kn::spmm_t(A, X, Y, threads(t));
            } else {
                kn::spmm(A, X, Y, threads(t));
                arma::mat Yt;
                kn::spmm_rows(A, arma::mat(X.t()), Yt, threads(t));
                if (!bitwise(arma::mat(Yt.t()), Y)) return "k=" + std::to_string(k) + ": spmm_rows differs from spmm";
            }
            if (t == kThreadCounts[0]) {
                first = Y;
            } else if (!bitwise(Y, first)) {
                return "k=" + std::to_string(k) + ": n_threads=" + std::to_string(t) + " differs from the default policy";
            }
        }
        const bool t2 = is_t2(k, n_src);
        if (t2) {
            ++g_t2_cases;
            if (bitwise(first, want)) ++g_t2_bitwise;
        }
        if (vals == Vals::F32) {
            const arma::mat loose = transpose ? arma::mat(S.t() * X) : arma::mat(S * X);
            const double err = rel_err(first, loose);
            if (err > 1e-5) return "k=" + std::to_string(k) + ": float32 rel err " + std::to_string(err) + " > 1e-5";
        }
        if (t2) {
            const double err = rel_err(first, want);
            if (err > 1e-12) return "k=" + std::to_string(k) + " (T2): rel err " + std::to_string(err) + " > 1e-12";
        } else if (!bitwise(first, want)) {
            return "k=" + std::to_string(k) + ": not bitwise equal to Armadillo (rel err " +
                   std::to_string(rel_err(first, want)) + ")";
        }
    }

    // One column against sp_mat * vec and sp_mat.t() * vec.
    const arma::vec x = random_dense(n_src, 1, seed + 999);
    const arma::vec want = transpose ? arma::vec(refs.exact(vals).t() * x) : arma::vec(refs.exact(vals) * x);
    arma::mat first;
    for (const int t : kThreadCounts) {
        arma::mat y;
        if (transpose) {
            kn::spmm_t(A, arma::mat(x), y, threads(t));
        } else {
            kn::spmm(A, arma::mat(x), y, threads(t));
        }
        if (t == kThreadCounts[0]) {
            first = y;
        } else if (!bitwise(y, first)) {
            return std::string("one column: n_threads=") + std::to_string(t) + " differs";
        }
    }
    if (!bitwise(first, want)) return "one column: not bitwise equal to Armadillo";
    return "";
}

std::string check_group_sum(const SparseView& A, const Refs& refs, Vals vals, uint64_t seed) {
    const arma::sp_mat& R = refs.exact(vals);
    const arma::uword n_levels = 5;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> label(-1, static_cast<int>(n_levels) - 1);
    for (const int axis : {0, 1}) {
        const arma::uword n_src = axis == 0 ? R.n_rows : R.n_cols;
        arma::Col<arma::sword> labels(n_src);
        arma::mat D(n_src, n_levels, arma::fill::zeros);
        for (arma::uword i = 0; i < n_src; ++i) {
            labels[i] = label(rng);
            if (labels[i] >= 0) D(i, static_cast<arma::uword>(labels[i])) = 1.0;
        }
        const arma::mat want = axis == 0 ? arma::mat(R.t() * D) : arma::mat(R * D);
        arma::mat first;
        for (const int t : kThreadCounts) {
            const arma::mat G = kn::group_sum(A, labels, n_levels, axis, threads(t));
            if (t == kThreadCounts[0]) {
                first = G;
            } else if (!bitwise(G, first)) {
                return "axis " + std::to_string(axis) + ": n_threads=" + std::to_string(t) + " differs";
            }
        }
        if (is_t2(n_levels, n_src) ? rel_err(first, want) > 1e-12 : !bitwise(first, want)) {
            return "axis " + std::to_string(axis) + ": differs from Armadillo on the one-hot design (rel err " +
                   std::to_string(rel_err(first, want)) + ")";
        }
    }
    return "";
}

std::string check_sums(const SparseView& A, const Refs& refs, Vals vals) {
    const arma::sp_mat& R = refs.exact(vals);
    R.sync();
    // Serial references in increasing inner index.
    arma::vec col_ref(R.n_cols, arma::fill::zeros), col_sq_ref(R.n_cols, arma::fill::zeros);
    for (arma::uword j = 0; j < R.n_cols; ++j) {
        double s = 0.0, sq = 0.0;
        for (arma::uword p = R.col_ptrs[j]; p < R.col_ptrs[j + 1]; ++p) {
            const double a = R.values[p];
            s += a;
            sq += a * a;
        }
        col_ref[j] = s;
        col_sq_ref[j] = sq;
    }
    const arma::vec row_want = arma::vec(arma::sum(R, 1));
    const arma::vec row_sq_want = arma::vec(arma::sum(arma::square(R), 1));
    const arma::vec col_via_product = arma::vec(R.t() * arma::vec(R.n_rows, arma::fill::ones));

    arma::vec rs1, cs1, rq1, cq1;
    for (const int t : kThreadCounts) {
        const arma::vec rs = kn::row_sums(A, threads(t));
        const arma::vec cs = kn::col_sums(A, threads(t));
        const arma::vec rq = kn::row_sum_sq(A, threads(t));
        const arma::vec cq = kn::col_sum_sq(A, threads(t));
        if (t == kThreadCounts[0]) {
            rs1 = rs;
            cs1 = cs;
            rq1 = rq;
            cq1 = cq;
        } else if (!bitwise(rs, rs1) || !bitwise(cs, cs1) || !bitwise(rq, rq1) || !bitwise(cq, cq1)) {
            return "n_threads=" + std::to_string(t) + " differs";
        }
    }
    if (!bitwise(rs1, row_want)) return "row_sums differs from sum(S, 1)";
    if (!bitwise(rq1, row_sq_want)) return "row_sum_sq differs from sum(square(S), 1)";
    if (!bitwise(cs1, col_ref) || !bitwise(cs1, col_via_product)) return "col_sums differs from the serial loop or S.t() * 1";
    if (!bitwise(cq1, col_sq_ref)) return "col_sum_sq differs from the serial loop";
    if (rel_err(cs1, arma::vec(arma::sum(R, 0).t())) > 1e-12) return "col_sums vs sum(S, 0) beyond 1e-12";
    if (rel_err(cq1, arma::vec(arma::sum(arma::square(R), 0).t())) > 1e-12) {
        return "col_sum_sq vs sum(square(S), 0) beyond 1e-12";
    }
    return "";
}

template <class I>
void check_all(const Shape& shape, const Refs& refs, const char* index_name) {
    for (const SparseFormat fmt : {SparseFormat::CSR, SparseFormat::CSC}) {
        const Csx<I> c = to_csx<I>(refs.S, fmt);
        for (const Vals vals : {Vals::F64, Vals::F32, Vals::Ones}) {
            const SparseView A = c.view(vals);
            std::string failure = check_product(A, refs, vals, false, shape.seed + 11);
            if (failure.empty()) failure = check_product(A, refs, vals, true, shape.seed + 23);
            if (failure.empty()) failure = check_group_sum(A, refs, vals, shape.seed + 37);
            if (failure.empty()) failure = check_sums(A, refs, vals);
            report(failure.empty(),
                   shape.name + " " + (fmt == SparseFormat::CSR ? "CSR" : "CSC") + " " + index_name + " " +
                       vals_name(vals) + ": products, group sums, sums",
                   failure);
        }
    }
}

void test_shapes() {
    const std::vector<Shape> shapes = {
        // spmm and spmm_t both hit T2 at k = 31 (inner dimension 3100).
        {"square 3100x3100", 3100, 3100, 0.004, 101},
        // Row tiles with no nonzeros, one dense row and one dense column; spmm is T2 at k = 2.
        {"tall 5200x230", 5200, 230, 0.02, 202, 1000, 2600, 0, 0, 3000, 7},
        // Column tiles with no nonzeros.
        {"wide 120x9000", 120, 9000, 0.01, 303, 0, 0, 2000, 6500},
        // Several tiles per chunk at 2 threads.
        {"large 20000x2500", 20000, 2500, 0.003, 404},
        {"nnz=0 50x40", 50, 40, 0.0, 505},
        {"empty 0x7", 0, 7, 0.0, 606},
        {"empty 7x0", 7, 0, 0.0, 707},
        {"single 1x1", 1, 1, 1.0, 808},
    };
    for (const Shape& shape : shapes) {
        Refs refs;
        refs.S = make_matrix(shape);
        refs.S32 = with_values(refs.S, false, true);
        refs.S1 = with_values(refs.S, true, false);
        check_all<int32_t>(shape, refs, "i32");
        check_all<int64_t>(shape, refs, "i64");
        check_all<arma::uword>(shape, refs, "u64");
    }
}

// ---- Blocks --------------------------------------------------------------------
//
// A matrix processed in consecutive blocks of its outer slices must give the bits of the
// whole-matrix kernel, for every partition, thread count and output layout.

const arma::uword kBlockWidths[] = {1, 3, 8, 40};
const int kBlockThreadCounts[] = {1, 2, 8, 48};
long long g_block_sequences = 0;
long long g_block_calls = 0;

// Slices [q0, q1) of c as a block: indptr (copied, from 0) lives in `indptr`; indices and values
// alias c's arrays.
template <class I>
SparseView block_view(const Csx<I>& c, Vals vals, size_t q0, size_t q1, std::vector<I>& indptr) {
    const I base = c.indptr[q0];
    indptr.resize(q1 - q0 + 1);
    for (size_t q = q0; q <= q1; ++q) indptr[q - q0] = static_cast<I>(c.indptr[q] - base);
    SparseView v = c.view(vals);
    (c.fmt == SparseFormat::CSR ? v.rows : v.cols) = static_cast<int64_t>(q1 - q0);
    v.nnz = static_cast<int64_t>(indptr.back());
    v.indptr = indptr.data();
    v.indices = c.indices.data() + base;
    if (vals == Vals::F64) v.values = c.f64.data() + base;
    if (vals == Vals::F32) v.values = c.f32.data() + base;
    return v;
}

struct Partition {
    std::string name;
    std::vector<size_t> cuts;  // block b is slices [cuts[b], cuts[b + 1])
    bool single_slices = false;
    size_t n_blocks() const { return cuts.size() - 1; }
};

// Every slice its own block; random cut points with empty blocks at both ends and inside (a few
// large blocks, and many small ones); one block.
std::vector<Partition> make_partitions(size_t n_outer, uint64_t seed) {
    std::vector<Partition> parts;
    Partition each{"every slice", {}, true};
    for (size_t q = 0; q <= n_outer; ++q) each.cuts.push_back(q);
    parts.push_back(each);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<size_t> cut(0, n_outer);
    for (const size_t n_cuts : {size_t{5}, n_outer / 9 + 2}) {
        Partition random{"random cuts (" + std::to_string(n_cuts) + ")", {0, 0, n_outer, n_outer}};
        for (size_t i = 0; i < n_cuts; ++i) random.cuts.push_back(cut(rng));
        random.cuts.push_back(random.cuts.back());
        std::sort(random.cuts.begin(), random.cuts.end());
        parts.push_back(random);
    }
    parts.push_back({"one block", {0, n_outer}});
    return parts;
}

// Every thread count with full teams for every block (min_parallel_work = 1), and with the default
// rule, under which blocks below 32768 multiply-adds run on the calling thread and larger ones on
// the team.
std::vector<ExecutionPolicy> block_policies() {
    std::vector<ExecutionPolicy> pols;
    for (const int t : kBlockThreadCounts) pols.push_back(threads(t));
    for (const int t : kBlockThreadCounts) {
        ExecutionPolicy by_work;
        by_work.n_threads = t;
        if (t > 1) pols.push_back(by_work);
    }
    return pols;
}

// A team per tiny block takes long, so partitions with many blocks skip the larger full teams,
// and single slices, which the default rule runs on the calling thread, use it at 48 threads only.
bool uses_policy(const Partition& part, const ExecutionPolicy& pol) {
    if (part.n_blocks() <= 16) return true;
    if (pol.min_parallel_work == 1) return pol.n_threads == 1 || (pol.n_threads == 2 && part.n_blocks() <= 1000);
    return pol.n_threads == 48 || !part.single_slices;
}

std::string policy_name(const ExecutionPolicy& pol) {
    return "n_threads=" + std::to_string(pol.n_threads) + (pol.min_parallel_work == 1 ? " (full teams)" : "");
}

// A whole-matrix result and the call that adds one block to an output of its shape.
struct BlockCase {
    std::string name;
    arma::mat want;
    bool same_format;
    bool both_layouts;
    // B: the block; q0: its first slice; out: row 0 of the whole output.
    std::function<void(const SparseView& B, int64_t q0, const kn::BlockOutput& out, const ExecutionPolicy& pol)> run;
};

// Runs the blocks of a partition in order into a column-major and a row-major output.
template <class I>
std::string run_block_case(const Csx<I>& c, Vals vals, const BlockCase& bc, const Partition& part,
                           const ExecutionPolicy& pol) {
    const auto n = static_cast<int64_t>(bc.want.n_rows);
    const auto w = static_cast<int64_t>(bc.want.n_cols);
    std::vector<I> indptr;
    for (const bool by_row : {false, true}) {
        if (by_row && !bc.both_layouts) continue;
        const int64_t rs = by_row ? w : 1;
        const int64_t cs = by_row ? 1 : n;
        // Same-format blocks must write every element of their rows; cross-format blocks add to zeros.
        arma::mat Y(by_row ? bc.want.n_cols : bc.want.n_rows, by_row ? bc.want.n_rows : bc.want.n_cols,
                    arma::fill::value(bc.same_format ? 123.0 : 0.0));
        for (size_t b = 0; b + 1 < part.cuts.size(); ++b) {
            const SparseView B = block_view(c, vals, part.cuts[b], part.cuts[b + 1], indptr);
            const auto q0 = static_cast<int64_t>(part.cuts[b]);
            bc.run(B, q0, {Y.memptr() + (bc.same_format ? q0 * rs : 0), rs, cs}, pol);
            ++g_block_calls;
        }
        ++g_block_sequences;
        if (!bitwise(by_row ? arma::mat(Y.t()) : Y, bc.want)) {
            return bc.name + ", " + part.name + ", " + policy_name(pol) + ": " +
                   (by_row ? "row-major" : "column-major") + " output differs from the whole matrix";
        }
    }
    return "";
}

// Products in both directions, group sums on both axes (with negative labels) and the four sums
// of one view, each as a whole-matrix reference with its block call.
template <class I>
std::vector<BlockCase> block_cases(const Csx<I>& c, Vals vals, uint64_t seed) {
    const SparseView A = c.view(vals);
    const bool csr = c.fmt == SparseFormat::CSR;
    std::vector<BlockCase> cases;

    for (const bool transpose : {false, true}) {
        const bool same_format = csr != transpose;
        for (const arma::uword ku : kBlockWidths) {
            const auto k = static_cast<int64_t>(ku);
            const auto X = std::make_shared<const arma::mat>(random_dense(transpose ? c.rows : c.cols, ku, seed + ku));
            BlockCase bc{std::string(transpose ? "A' X" : "A X") + " k=" + std::to_string(k), {}, same_format, true,
                         {}};
            if (transpose) {
                kn::spmm_t(A, *X, bc.want);
            } else {
                kn::spmm(A, *X, bc.want);
            }
            // One column is used in place, so X lives as long as its packed rows.
            const auto xt = std::make_shared<const kn::PackedRows>(kn::pack_rows(actionet::view_of(*X)));
            bc.run = [=](const SparseView& B, int64_t q0, const kn::BlockOutput& out, const ExecutionPolicy& pol) {
                const double* rows = X->n_elem == 0 ? nullptr : xt->data();
                kn::spmm_block(B, same_format ? rows : rows + q0 * k, k, transpose, out, pol);
            };
            cases.push_back(std::move(bc));
        }
    }

    const arma::uword n_levels = 5;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> label(-2, static_cast<int>(n_levels) - 1);
    for (const int axis : {0, 1}) {
        const bool same_format = csr != (axis == 0);
        const auto labels = std::make_shared<arma::Col<arma::sword>>(axis == 0 ? c.rows : c.cols);
        for (arma::sword& l : *labels) l = label(rng);
        BlockCase bc{"group sums axis " + std::to_string(axis), kn::group_sum(A, *labels, n_levels, axis),
                     same_format, true, {}};
        bc.run = [=](const SparseView& B, int64_t q0, const kn::BlockOutput& out, const ExecutionPolicy& pol) {
            kn::group_sum_block(B, same_format ? labels->memptr() : labels->memptr() + q0,
                                static_cast<int64_t>(n_levels), axis, out, pol);
        };
        cases.push_back(std::move(bc));
    }

    for (const bool over_cols : {false, true}) {
        for (const bool square : {false, true}) {
            const bool same_format = csr != over_cols;
            BlockCase bc{std::string(over_cols ? "column" : "row") + (square ? " sums of squares" : " sums"),
                         over_cols ? (square ? kn::col_sum_sq(A) : kn::col_sums(A))
                                   : (square ? kn::row_sum_sq(A) : kn::row_sums(A)),
                         same_format, false, {}};
            bc.run = [=](const SparseView& B, int64_t, const kn::BlockOutput& out, const ExecutionPolicy& pol) {
                kn::sums_block(B, over_cols, square, out.y, pol);
            };
            cases.push_back(std::move(bc));
        }
    }
    return cases;
}

template <class I>
void check_blocks(const Shape& shape, const arma::sp_mat& S, const char* index_name) {
    for (const SparseFormat fmt : {SparseFormat::CSR, SparseFormat::CSC}) {
        const Csx<I> c = to_csx<I>(S, fmt);
        const std::vector<Partition> parts =
            make_partitions(fmt == SparseFormat::CSR ? c.rows : c.cols, shape.seed + 5);
        for (const Vals vals : {Vals::F64, Vals::F32, Vals::Ones}) {
            const std::vector<BlockCase> cases = block_cases(c, vals, shape.seed + 41);
            std::string failure;
            // The policy is the outer loop: libgomp takes milliseconds to change the team size.
            for (const ExecutionPolicy& pol : block_policies()) {
                for (const BlockCase& bc : cases) {
                    for (const Partition& part : parts) {
                        if (failure.empty() && uses_policy(part, pol)) failure = run_block_case(c, vals, bc, part, pol);
                    }
                }
            }
            report(failure.empty(),
                   shape.name + " " + (fmt == SparseFormat::CSR ? "CSR" : "CSC") + " " + index_name + " " +
                       vals_name(vals) + ": blocks give the bits of the whole matrix",
                   failure);
        }
    }
}

void test_blocks() {
    // Both index types on the first shape, one on each of the others.
    struct Case {
        Shape shape;
        bool i32, i64;
    };
    const std::vector<Case> cases = {
        // Below the parallel threshold at k = 1, above it as one block from k = 3; empty rows and columns.
        {{"blocks 700x500", 700, 500, 0.05, 1301, 100, 260, 50, 130}, true, true},
        // Three tiles of output rows at k = 40 in the CSR cross-format product; empty column tiles.
        {{"blocks 300x7000", 300, 7000, 0.02, 1302, 0, 0, 2000, 5000}, false, true},
        // Above the threshold for the sums as one block; a dense row and column.
        {{"blocks 2400x1500", 2400, 1500, 0.02, 1303, 1800, 2000, 0, 0, 10, 20}, true, false},
        {{"blocks nnz=0 50x40", 50, 40, 0.0, 1304}, true, false},
        {{"blocks empty 0x7", 0, 7, 0.0, 1305}, false, true},
        {{"blocks single 1x1", 1, 1, 1.0, 1306}, true, false},
    };
    for (const Case& c : cases) {
        const arma::sp_mat S = make_matrix(c.shape);
        if (c.i32) check_blocks<int32_t>(c.shape, S, "i32");
        if (c.i64) check_blocks<int64_t>(c.shape, S, "i64");
    }
    std::fprintf(stderr, "block sequences compared bitwise: %lld (%lld block calls)\n", g_block_sequences,
                 g_block_calls);
}

void test_block_inputs() {
    const arma::sp_mat S = make_matrix({"blk", 40, 30, 0.1, 1311});
    const Csx<int32_t> csr = to_csx<int32_t>(S, SparseFormat::CSR);
    const SparseView A = csr.view(Vals::F64);
    SparseView non_canonical = A;
    non_canonical.canonical = false;
    const arma::mat X = random_dense(30, 3, 1);
    const arma::mat X2 = random_dense(40, 3, 2);
    const arma::Col<arma::sword> labels(40, arma::fill::zeros);
    arma::mat Y(40, 3), Y2(30, 3, arma::fill::zeros), want;
    arma::vec y(40);

    const kn::BlockOutput out2{Y2.memptr(), 1, 30};
    report(throws_invalid_argument([&] { kn::spmm_block(non_canonical, X2.memptr(), 1, true, out2); }) &&
               throws_invalid_argument([&] { kn::group_sum_block(non_canonical, labels.memptr(), 1, 0, out2); }) &&
               throws_invalid_argument([&] { kn::sums_block(non_canonical, true, false, Y2.memptr()); }) &&
               !throws_invalid_argument([&] { kn::sums_block(non_canonical, false, false, y.memptr()); }),
           "blocks: cross-format products, group sums and sums need canonical input");
    report(throws_invalid_argument([&] { kn::spmm_block(A, X.memptr(), -1, false, {Y.memptr(), 1, 40}); }) &&
               throws_invalid_argument([&] { kn::spmm_block(A, nullptr, 3, false, {Y.memptr(), 1, 40}); }) &&
               throws_invalid_argument([&] { kn::spmm_block(A, X.memptr(), 3, false, {nullptr, 1, 40}); }) &&
               throws_invalid_argument([&] { kn::group_sum_block(A, labels.memptr(), 1, 2, {Y.memptr(), 1, 40}); }) &&
               throws_invalid_argument([&] { kn::group_sum_block(A, labels.memptr(), -1, 1, {Y.memptr(), 1, 40}); }) &&
               throws_invalid_argument([&] { kn::sums_block(A, false, false, nullptr); }),
           "blocks: negative widths, a bad axis and null pointers throw std::invalid_argument");

    // Corrupt blocks throw as corrupt matrices do: an index out of range in both directions, and
    // an unsorted slice marked canonical in the cross-format one.
    Csx<int32_t> hi_idx = csr;
    hi_idx.indices[0] = 30;
    Csx<int32_t> unsorted = csr;
    for (size_t q = 0; q < 40; ++q) {
        if (unsorted.indptr[q + 1] - unsorted.indptr[q] >= 2) {
            std::swap(unsorted.indices[unsorted.indptr[q]], unsorted.indices[unsorted.indptr[q] + 1]);
            break;
        }
    }
    std::vector<int32_t> indptr;
    const SparseView hi_block = block_view(hi_idx, Vals::F64, 0, 20, indptr);
    std::vector<int32_t> indptr2;
    const SparseView unsorted_block = block_view(unsorted, Vals::F64, 0, 20, indptr2);
    report(throws_invalid_argument([&] { kn::spmm_block(hi_block, X.memptr(), 1, false, {Y.memptr(), 1, 40}); }) &&
               throws_invalid_argument([&] { kn::spmm_block(hi_block, X2.memptr(), 1, true, {Y2.memptr(), 1, 30}); }) &&
               throws_invalid_argument(
                   [&] { kn::spmm_block(unsorted_block, X2.memptr(), 1, true, {Y2.memptr(), 1, 30}); }) &&
               throws_invalid_argument([&] { kn::sums_block(hi_block, false, false, y.memptr()); }),
           "blocks: corrupt indices and falsely-canonical unsorted slices throw std::invalid_argument");

    // pack_rows: a copy by rows for a column-major X, X itself when its rows are contiguous.
    const kn::PackedRows packed = kn::pack_rows(actionet::view_of(X));
    const arma::mat Xt = X.t();
    const kn::PackedRows in_place = kn::pack_rows(actionet::dense_view_c(Xt.memptr(), 30, 3));
    const kn::PackedRows moved = kn::PackedRows(kn::pack_rows(actionet::view_of(X)));
    kn::spmm(A, X, want);
    kn::spmm_block(A, moved.data(), moved.k, false, {Y.memptr(), 1, 40});
    report(packed.k == 3 && packed.borrowed == nullptr && in_place.data() == Xt.memptr() &&
               reinterpret_cast<std::uintptr_t>(packed.data()) % 64 == 0 &&
               std::memcmp(packed.data(), Xt.memptr(), Xt.n_elem * sizeof(double)) == 0 && bitwise(Y, want),
           "pack_rows: rows of X as the block products read them, from a cache line boundary; X itself when it "
           "is stored by row");
}

// ---- Inputs, aliasing, nesting and errors -----------------------------------

void test_dense_inputs() {
    const arma::sp_mat S = make_matrix({"in", 300, 200, 0.05, 909});
    const SparseView A = actionet::view_of(S);
    const arma::mat X = random_dense(200, 9, 1);
    const arma::mat want = S * X;

    std::vector<double> c_order(200 * 9);
    std::vector<float> f32(200 * 9);
    for (arma::uword i = 0; i < 200; ++i) {
        for (arma::uword j = 0; j < 9; ++j) {
            c_order[i * 9 + j] = X(i, j);
            f32[i + j * 200] = static_cast<float>(X(i, j));
        }
    }
    arma::mat Y_c, Y_f32, Y_strided;
    kn::spmm(A, actionet::dense_view_c(c_order.data(), 200, 9), Y_c);
    kn::spmm(A, actionet::dense_view_f(f32.data(), 200, 9), Y_f32);
    const arma::mat big = random_dense(400, 18, 2);
    arma::mat X_strided(200, 9);
    for (arma::uword i = 0; i < 200; ++i) {
        for (arma::uword j = 0; j < 9; ++j) X_strided(i, j) = big(2 * i, 2 * j);
    }
    kn::spmm(A, actionet::dense_view(big.memptr(), 200, 9, 2, 2 * 400), Y_strided);
    report(bitwise(Y_c, want) && bitwise(Y_strided, arma::mat(S * X_strided)) &&
               rel_err(Y_f32, want) < 1e-6,
           "DenseView X: C-order float64 (in place), strided float64 and float32 inputs");

    const arma::sp_mat Sq = make_matrix({"sq", 150, 150, 0.05, 910});
    arma::mat Z = random_dense(150, 4, 3);
    const arma::mat Z_want = Sq * Z;
    kn::spmm(actionet::view_of(Sq), Z, Z);
    arma::mat z = random_dense(150, 1, 4);
    const arma::mat z_want = Sq.t() * z;
    kn::spmm_t(actionet::view_of(Sq), z, z);
    report(bitwise(Z, Z_want) && bitwise(z, z_want), "output may alias the input (Y is X)");

    arma::mat inner;
    bool all_same = true;
    #pragma omp parallel num_threads(2)
    {
        arma::mat Y;
        kn::spmm(A, X, Y);
        #pragma omp critical(test_sparse_kernels_nested)
        all_same = all_same && bitwise(Y, want);
    }
    report(all_same, "default policy inside a parallel region runs serially with identical results");
}

void test_errors() {
    const arma::sp_mat S = make_matrix({"err", 40, 30, 0.1, 911});
    const Csx<int32_t> c = to_csx<int32_t>(S, SparseFormat::CSR);
    const SparseView A = c.view(Vals::F64);
    const arma::mat X = random_dense(30, 3, 5);
    arma::mat Y;

    std::vector<int64_t> wide_indptr(c.indptr.begin(), c.indptr.end());
    SparseView mixed = A;
    mixed.indptr = wide_indptr.data();
    mixed.indptr_t = DType::I64;
    SparseView u32 = A;
    u32.indptr_t = DType::U32;
    u32.index_t = DType::U32;
    SparseView non_canonical = A;
    non_canonical.canonical = false;
    SparseView bad_nnz = A;
    bad_nnz.nnz = A.nnz + 1;

    report(throws_invalid_argument([&] { kn::spmm(mixed, X, Y); }) &&
               throws_invalid_argument([&] { kn::spmm(u32, X, Y); }),
           "mixed indptr/indices dtypes and uint32 indices throw std::invalid_argument");
    report(throws_invalid_argument([&] { kn::spmm(A, random_dense(31, 3, 6), Y); }) &&
               throws_invalid_argument([&] { kn::spmm_t(A, X, Y); }),
           "shape mismatches throw std::invalid_argument");
    report(!throws_invalid_argument([&] { kn::spmm(non_canonical, X, Y); }) &&
               throws_invalid_argument([&] { kn::spmm_t(non_canonical, random_dense(40, 3, 7), Y); }),
           "non-canonical input: same-format gathers accept it, cross-format tiles throw");
    report(throws_invalid_argument([&] { kn::spmm(bad_nnz, X, Y); }), "indptr not ending at nnz throws");

    arma::Col<arma::sword> labels(40, arma::fill::zeros);
    labels[7] = 3;
    report(throws_invalid_argument([&] { kn::group_sum(A, labels, 3, 0); }) &&
               throws_invalid_argument([&] { kn::group_sum(A, labels, 4, 2); }) &&
               throws_invalid_argument([&] { kn::group_sum(A, arma::Col<arma::sword>(39, arma::fill::zeros), 4, 0); }),
           "group_sum: out-of-range label, bad axis and label count throw");
    const arma::mat none = kn::group_sum(A, arma::Col<arma::sword>(40, arma::fill::value(-1)), 0, 0);
    report(none.n_rows == 30 && none.n_cols == 0, "group_sum with n_levels = 0 and all labels negative is empty");

    // Corrupt indptr / indices on views marked canonical must throw std::invalid_argument, never OOB.
    Csx<int32_t> dec = c;
    dec.indptr[5] = dec.indptr[6] + 1;
    Csx<int32_t> neg_idx = c;
    neg_idx.indices[0] = -1;
    Csx<int32_t> hi_idx = c;
    hi_idx.indices[0] = 30;
    const arma::mat Xt = random_dense(40, 3, 8);
    Csx<int32_t> unsorted = c;
    for (size_t q = 0; q < 40; ++q) {
        if (unsorted.indptr[q + 1] - unsorted.indptr[q] >= 2) {
            std::swap(unsorted.indices[unsorted.indptr[q]], unsorted.indices[unsorted.indptr[q] + 1]);
            break;
        }
    }
    report(throws_invalid_argument([&] { kn::spmm(dec.view(Vals::F64), X, Y); }) &&
               throws_invalid_argument([&] { kn::spmm(neg_idx.view(Vals::F64), X, Y); }) &&
               throws_invalid_argument([&] { kn::spmm(hi_idx.view(Vals::F64), X, Y); }) &&
               throws_invalid_argument([&] { kn::spmm_t(neg_idx.view(Vals::F64), Xt, Y); }) &&
               throws_invalid_argument([&] { kn::spmm_t(hi_idx.view(Vals::F64), Xt, Y); }) &&
               throws_invalid_argument([&] { kn::spmm_t(unsorted.view(Vals::F64), Xt, Y); }) &&
               throws_invalid_argument([&] { kn::row_sums(hi_idx.view(Vals::F64)); }),
           "corrupt indptr/indices and falsely-canonical unsorted slices throw std::invalid_argument");
}

// ---- Operators -----------------------------------------------------------------

std::string check_operator(const actionet::MatrixOperator& op, const arma::sp_mat& S) {
    if (op.rows() != S.n_rows || op.cols() != S.n_cols) return "shape";
    for (const arma::uword k : kWidths) {
        const arma::mat X = random_dense(S.n_cols, k, 40 + k);
        const arma::mat X2 = random_dense(S.n_rows, k, 50 + k);
        arma::mat Y, Yt, P, Z;
        op.matmat(X, Y);
        op.rmatmat(X2, Yt);
        op.normal_matmat(X, P, Z);
        const arma::mat want_Y = S * X;
        const arma::mat want_Yt = S.t() * X2;
        const arma::mat want_Z = S.t() * want_Y;
        const auto ok = [](const arma::mat& got, const arma::mat& want, bool t2) {
            return t2 ? rel_err(got, want) <= 1e-12 : bitwise(got, want);
        };
        const bool t2_mm = is_t2(k, S.n_cols);
        const bool t2_t = is_t2(k, S.n_rows);
        if (!ok(Y, want_Y, t2_mm)) return "matmat k=" + std::to_string(k);
        if (!ok(Yt, want_Yt, t2_t)) return "rmatmat k=" + std::to_string(k);
        if (!ok(P, want_Y, t2_mm) || !ok(Z, want_Z, t2_mm || t2_t)) return "normal_matmat k=" + std::to_string(k);
    }
    const arma::vec x = random_dense(S.n_cols, 1, 60);
    const arma::vec x2 = random_dense(S.n_rows, 1, 61);
    arma::vec y, yt;
    op.matvec(x, y);
    op.rmatvec(x2, yt);
    if (!bitwise(y, arma::vec(S * x))) return "matvec";
    if (!bitwise(yt, arma::vec(S.t() * x2))) return "rmatvec";
    return "";
}

void test_operators() {
    for (const Shape& shape : {Shape{"op 900x3100", 900, 3100, 0.01, 1201}, Shape{"op 4000x700", 4000, 700, 0.01, 1202}}) {
        const arma::sp_mat S = make_matrix(shape);
        const actionet::SparseMatrixOperator from_sp(S);
        std::string failure = check_operator(from_sp, S);
        report(failure.empty(),
               "SparseMatrixOperator(sp_mat) " + shape.name + ": matvec/rmatvec/matmat/rmatmat/normal_matmat", failure);
        report(from_sp.view().indices == S.row_indices, "SparseMatrixOperator(sp_mat) aliases the CSC arrays");

        const Csx<int32_t> csr = to_csx<int32_t>(S, SparseFormat::CSR);
        const actionet::SparseMatrixOperator from_view(csr.view(Vals::F64), threads(7));
        failure = check_operator(from_view, S);
        report(failure.empty(), "SparseMatrixOperator(CSR SparseView) " + shape.name + ": all products", failure);
    }

    // C-order dense operator: BLAS transpose flags, no copy.
    const arma::uword r = 70, c = 45;
    const arma::mat M = random_dense(r, c, 70);
    std::vector<double> buf(r * c);
    for (arma::uword i = 0; i < r; ++i) {
        for (arma::uword j = 0; j < c; ++j) buf[i * c + j] = M(i, j);
    }
    const actionet::OrientedDense o = actionet::alias_oriented(actionet::dense_view_c(buf.data(), r, c));
    const actionet::DenseMatrixOperator op(o);
    const arma::mat X = random_dense(c, 6, 71);
    const arma::mat X2 = random_dense(r, 6, 72);
    const arma::vec x = random_dense(c, 1, 73);
    const arma::vec x2 = random_dense(r, 1, 74);
    arma::mat Y, Yt, P, Z;
    arma::vec y, yt;
    op.matmat(X, Y);
    op.rmatmat(X2, Yt);
    op.normal_matmat(X, P, Z);
    op.matvec(x, y);
    op.rmatvec(x2, yt);
    report(o.m.memptr() == buf.data() && op.rows() == r && op.cols() == c && rel_err(Y, M * X) < 1e-12 &&
               rel_err(Yt, M.t() * X2) < 1e-12 && rel_err(Z, M.t() * (M * X)) < 1e-12 &&
               rel_err(y, M * x) < 1e-12 && rel_err(yt, M.t() * x2) < 1e-12,
           "DenseMatrixOperator(OrientedDense) on a C-order buffer matches A * X and A' * X");
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running sparse kernel tests (%u threads available)\n", actionet::get_max_threads());

    test_shapes();
    test_blocks();
    test_block_inputs();
    test_dense_inputs();
    test_errors();
    test_operators();

    std::fprintf(stderr, "\nT2 cases (Armadillo gemv path): %d, of which bitwise equal anyway: %d\n", g_t2_cases,
                 g_t2_bitwise);
    std::fprintf(stderr, "%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
