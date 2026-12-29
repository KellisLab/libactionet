// Zero-copy views: aliases share memory with the viewed buffer, strict aliases
// refuse to resize, C-order float64 aliases as its transpose, materialize()
// converts any dtype and strides exactly, and view_of(sp_mat) sees element
// writes made before it (it syncs the CSC arrays).  to_sp_mat() builds the same
// storage as Armadillo's batch constructor for every index, value and format
// combination and thread count.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_views

#include "core/views.hpp"
#include "core/views_arma.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using actionet::DenseView;
using actionet::DType;
using actionet::ExecutionPolicy;
using actionet::SparseFormat;
using actionet::SparseView;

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

bool same_bits(const arma::mat& a, const arma::mat& b) {
    if (a.n_rows != b.n_rows || a.n_cols != b.n_cols) return false;
    for (arma::uword i = 0; i < a.n_elem; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

// expected(i, j) = 100 i + j + 0.25, exact in float32 and float64.
arma::mat expected_matrix(arma::uword rows, arma::uword cols) {
    arma::mat m(rows, cols);
    for (arma::uword j = 0; j < cols; ++j) {
        for (arma::uword i = 0; i < rows; ++i) m(i, j) = 100.0 * static_cast<double>(i) + static_cast<double>(j) + 0.25;
    }
    return m;
}

void test_dtypes() {
    static_assert(actionet::dtype_of<float>() == DType::F32);
    static_assert(actionet::dtype_of<const double>() == DType::F64);
    static_assert(actionet::dtype_of<int32_t>() == DType::I32);
    static_assert(actionet::dtype_of<long>() == DType::I64 || sizeof(long) == 4);
    static_assert(actionet::dtype_of<long long>() == DType::I64);
    static_assert(actionet::dtype_of<unsigned long long>() == DType::U64);
    static_assert(actionet::dtype_of<arma::uword>() == DType::U64);
    static_assert(actionet::dtype_size(DType::F32) == 4 && actionet::dtype_size(DType::U64) == 8);
    report(true, "dtype_of maps by size and signedness (compile-time)");
}

void test_alias_const() {
    arma::mat M = expected_matrix(37, 11);
    const DenseView v = actionet::view_of(M);
    const arma::mat A = actionet::alias_const(v);
    report(A.memptr() == M.memptr() && A.n_rows == 37 && A.n_cols == 11 && same_bits(A, M) && !v.writable,
           "alias_const of an F-order float64 view shares memory (no copy)");

    M(3, 4) = -7.5;
    report(A(3, 4) == -7.5, "alias_const sees later writes to the buffer");

    bool resize_threw = false;
    try {
        const_cast<arma::mat&>(A).set_size(38, 11);
    } catch (const std::logic_error&) {
        resize_threw = true;
    }
    report(resize_threw && A.memptr() == M.memptr(), "alias_const is strict: resizing throws and keeps the alias");

    std::vector<double> c_buf(6 * 5, 1.0);
    std::vector<float> f32(6 * 5, 1.0f);
    std::vector<double> big(12 * 5, 1.0);
    const bool c_rejected = throws_invalid_argument([&] { actionet::alias_const(actionet::dense_view_c(c_buf.data(), 6, 5)); });
    const bool f32_rejected = throws_invalid_argument([&] { actionet::alias_const(actionet::dense_view_f(f32.data(), 6, 5)); });
    const bool strided_rejected =
        throws_invalid_argument([&] { actionet::alias_const(actionet::dense_view(big.data(), 6, 5, 2, 12)); });
    report(c_rejected && f32_rejected && strided_rejected,
           "alias_const rejects C-order, float32 and strided views with std::invalid_argument");

    const arma::mat E = actionet::alias_const(actionet::dense_view_f<double>(nullptr, 0, 4));
    report(E.n_rows == 0 && E.n_cols == 4, "alias_const of an empty view keeps the shape");
}

void test_alias_oriented() {
    const arma::uword rows = 9, cols = 4;
    const arma::mat expected = expected_matrix(rows, cols);
    std::vector<double> c_buf(rows * cols);
    for (arma::uword i = 0; i < rows; ++i) {
        for (arma::uword j = 0; j < cols; ++j) c_buf[i * cols + j] = expected(i, j);
    }
    const actionet::OrientedDense o = actionet::alias_oriented(actionet::dense_view_c(c_buf.data(), rows, cols));
    report(o.transposed && o.m.n_rows == cols && o.m.n_cols == rows && o.m.memptr() == c_buf.data() &&
               same_bits(arma::mat(o.m.t()), expected),
           "alias_oriented of C-order float64 aliases the transpose (cols x rows), no copy");

    arma::mat F = expected;
    const actionet::OrientedDense f = actionet::alias_oriented(actionet::view_of(F));
    report(!f.transposed && f.m.memptr() == F.memptr() && same_bits(f.m, expected),
           "alias_oriented of F-order float64 aliases it untransposed");

    std::vector<double> vec(5, 2.0);
    const actionet::OrientedDense row = actionet::alias_oriented(actionet::dense_view_c(vec.data(), 1, 5));
    report(!row.transposed && row.m.n_rows == 1 && row.m.n_cols == 5 && row.m.memptr() == vec.data(),
           "a 1 x n C-order view is also F-contiguous and aliases untransposed");

    std::vector<float> f32(rows * cols, 1.0f);
    report(throws_invalid_argument([&] { actionet::alias_oriented(actionet::dense_view_c(f32.data(), rows, cols)); }),
           "alias_oriented rejects float32");
}

void test_materialize() {
    const arma::uword rows = 131, cols = 70;
    const arma::mat expected = expected_matrix(rows, cols);
    ExecutionPolicy pol;
    pol.n_threads = 4;

    std::vector<float> f32(rows * cols);
    for (arma::uword i = 0; i < expected.n_elem; ++i) f32[i] = static_cast<float>(expected[i]);
    report(same_bits(actionet::materialize(actionet::dense_view_f(f32.data(), rows, cols), pol), expected),
           "materialize: float32 F-order converts exactly");

    std::vector<double> c_buf(rows * cols);
    for (arma::uword i = 0; i < rows; ++i) {
        for (arma::uword j = 0; j < cols; ++j) c_buf[i * cols + j] = expected(i, j);
    }
    report(same_bits(actionet::materialize(actionet::dense_view_c(c_buf.data(), rows, cols), pol), expected),
           "materialize: float64 C-order transposes exactly");

    // Every other row and every third column of a larger F-order buffer.
    const arma::uword big_rows = 2 * rows, big_cols = 3 * cols;
    std::vector<double> big(big_rows * big_cols, -1.0);
    for (arma::uword i = 0; i < rows; ++i) {
        for (arma::uword j = 0; j < cols; ++j) big[(2 * i) + (3 * j) * big_rows] = expected(i, j);
    }
    report(same_bits(actionet::materialize(actionet::dense_view(big.data(), rows, cols, 2, 3 * big_rows), pol), expected),
           "materialize: strided float64 copies exactly");

    // Rows reversed: negative row stride from the last row.
    std::vector<double> rev(rows * cols);
    for (arma::uword i = 0; i < rows; ++i) {
        for (arma::uword j = 0; j < cols; ++j) rev[(rows - 1 - i) + j * rows] = expected(i, j);
    }
    report(same_bits(actionet::materialize(
                         actionet::dense_view(rev.data() + (rows - 1), rows, cols, -1, static_cast<int64_t>(rows)), pol),
                     expected),
           "materialize: negative strides copy exactly");

    std::vector<int32_t> i32(rows * cols);
    std::vector<uint64_t> u64(rows * cols);
    arma::mat ints(rows, cols);
    for (arma::uword i = 0; i < rows; ++i) {
        for (arma::uword j = 0; j < cols; ++j) {
            i32[i * cols + j] = static_cast<int32_t>(i * 1000 + j) - 5000;
            u64[i + j * rows] = i * 1000 + j;
            ints(i, j) = static_cast<double>(i * 1000 + j);
        }
    }
    report(same_bits(actionet::materialize(actionet::dense_view_c(i32.data(), rows, cols), pol), ints - 5000.0) &&
               same_bits(actionet::materialize(actionet::dense_view_f(u64.data(), rows, cols), pol), ints),
           "materialize: int32 C-order and uint64 F-order convert exactly");

    std::vector<double> col(rows);
    for (arma::uword i = 0; i < rows; ++i) col[i] = expected(i, 0);
    report(same_bits(actionet::materialize(actionet::dense_view(col.data(), 1, rows, 0, 1), pol),
                     arma::mat(expected.col(0).t())),
           "materialize: a 1 x n row view copies exactly");

    const arma::mat empty = actionet::materialize(actionet::dense_view_f<double>(nullptr, 0, 3), pol);
    report(empty.n_rows == 0 && empty.n_cols == 3, "materialize of an empty view keeps the shape");
}

// One task runs on the calling thread.  With libgomp more tasks get the whole team, because
// a smaller one would end threads that the next region creates again.
void test_team_size() {
    ExecutionPolicy pol;
    pol.n_threads = 4;
    const int team = pol.resolved_threads();
#if defined(ACTIONET_OPENMP_RUNTIME_LLVM) || defined(ACTIONET_OPENMP_RUNTIME_INTEL)
    const int two_tasks = std::min(team, 2);
#else
    const int two_tasks = team;
#endif
    const auto threads = [&](int64_t tasks) { return actionet::detail::capped_policy_(pol, tasks).resolved_threads(); };
    report(threads(0) == 1 && threads(1) == 1, "team size: one task runs on the calling thread");
    report(threads(2) == two_tasks && threads(100) == team, "team size: libgomp never gets a partial team");
    pol.n_threads = 1;
    report(actionet::detail::capped_policy_(pol, 100).resolved_threads() == 1, "team size: a serial policy stays serial");
}

void test_view_of_dense() {
    const arma::mat M = expected_matrix(5, 3);
    const DenseView v = actionet::view_of(M);
    report(v.data == M.memptr() && v.dtype == DType::F64 && v.rows == 5 && v.cols == 3 && v.rs == 1 && v.cs == 5 &&
               !v.writable && v.f_contiguous() && !v.c_contiguous(),
           "view_of(arma::mat) is a read-only F-order float64 view");
}

void test_view_of_sparse() {
    arma::sp_mat S(6, 4);
    S(1, 2) = 3.0;
    S(4, 0) = 1.5;
    S(0, 2) = -2.0;
    S(5, 3) = 4.25;
    const SparseView v = actionet::view_of(S);

    // Canonical CSC of the four writes, read from the synced arrays.
    const std::vector<arma::uword> col_ptrs = {0, 1, 1, 3, 4};
    const std::vector<arma::uword> row_indices = {4, 0, 1, 5};
    const std::vector<double> values = {1.5, -2.0, 3.0, 4.25};
    const auto* vp = static_cast<const arma::uword*>(v.indptr);
    const auto* vi = static_cast<const arma::uword*>(v.indices);
    const auto* vv = static_cast<const double*>(v.values);
    bool arrays_ok = v.nnz == 4;
    for (size_t c = 0; arrays_ok && c < col_ptrs.size(); ++c) arrays_ok = vp[c] == col_ptrs[c];
    for (size_t p = 0; arrays_ok && p < row_indices.size(); ++p) arrays_ok = vi[p] == row_indices[p] && vv[p] == values[p];
    report(arrays_ok && v.fmt == SparseFormat::CSC && v.rows == 6 && v.cols == 4 && v.canonical &&
               v.indptr_t == DType::U64 && v.index_t == DType::U64 && v.value_t == DType::F64,
           "view_of(sp_mat) after element writes reflects the synced CSC arrays");
    report(vp == S.col_ptrs && vi == S.row_indices && vv == S.values,
           "view_of(sp_mat) aliases col_ptrs, row_indices and values (no copy)");

    arma::sp_mat empty(3, 2);
    const SparseView e = actionet::view_of(empty);
    report(e.nnz == 0 && e.indptr != nullptr && static_cast<const arma::uword*>(e.indptr)[2] == 0,
           "view_of an empty sp_mat has nnz 0 and a valid indptr");
}

void test_validate() {
    const std::vector<int32_t> indptr = {0, 1, 2};
    const std::vector<int32_t> indices = {0, 1};
    const std::vector<double> values = {1.0, 2.0};
    SparseView ok = actionet::sparse_view(SparseFormat::CSR, 2, 2, 2, indptr.data(), indices.data(), values.data(), true);
    const bool ok_passes = !throws_invalid_argument([&] { actionet::validate(ok, "ok"); });

    SparseView negative = ok;
    negative.rows = -1;
    SparseView float_index = ok;
    float_index.index_t = DType::F64;
    SparseView int_values = ok;
    int_values.value_t = DType::I32;
    SparseView no_indices = ok;
    no_indices.indices = nullptr;
    SparseView pattern = actionet::sparse_view<int32_t, double>(SparseFormat::CSR, 2, 2, 2, indptr.data(),
                                                                indices.data(), nullptr, true);
    report(ok_passes && throws_invalid_argument([&] { actionet::validate(negative, "v"); }) &&
               throws_invalid_argument([&] { actionet::validate(float_index, "v"); }) &&
               throws_invalid_argument([&] { actionet::validate(int_values, "v"); }) &&
               throws_invalid_argument([&] { actionet::validate(no_indices, "v"); }) &&
               !throws_invalid_argument([&] { actionet::validate(pattern, "v"); }) && pattern.implicit_ones(),
           "validate(SparseView) rejects bad shapes and dtypes, accepts index-only views");

    report(throws_invalid_argument([&] { actionet::validate(actionet::dense_view_f<double>(nullptr, 2, 2), "d"); }) &&
               throws_invalid_argument([&] { actionet::validate(DenseView{nullptr, DType::F64, -1, 2, 1, 1, false}, "d"); }),
           "validate(DenseView) rejects null data and negative shapes");
}

// to_sp_mat ===========================================================================================================

// Row-sorted CSR arrays of a pseudo-random pattern, with explicit zeros and
// values exact in float32.
struct Csr {
    int64_t rows = 0, cols = 0;
    std::vector<int64_t> indptr, indices;
    std::vector<double> values;
};

Csr random_csr(int64_t rows, int64_t cols, uint64_t density_per_mille, uint64_t seed) {
    Csr a;
    a.rows = rows;
    a.cols = cols;
    a.indptr.push_back(0);
    uint64_t state = seed;
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            if ((state >> 33) % 1000 >= density_per_mille) continue;
            a.indices.push_back(j);
            const auto k = static_cast<int64_t>((state >> 20) % 41);
            a.values.push_back(k % 7 == 0 ? 0.0 : static_cast<double>(k - 20) * 0.25);
        }
        a.indptr.push_back(static_cast<int64_t>(a.indices.size()));
    }
    return a;
}

// Serial counting transpose: the CSC arrays of a (or a's arrays read as CSC of
// the transpose).
Csr transpose_reference(const Csr& a) {
    Csr t;
    t.rows = a.cols;
    t.cols = a.rows;
    t.indptr.assign(static_cast<size_t>(a.cols) + 1, 0);
    for (int64_t c : a.indices) ++t.indptr[static_cast<size_t>(c) + 1];
    for (int64_t j = 0; j < a.cols; ++j) t.indptr[static_cast<size_t>(j) + 1] += t.indptr[static_cast<size_t>(j)];
    std::vector<int64_t> next(t.indptr.begin(), t.indptr.end() - 1);
    t.indices.resize(a.indices.size());
    t.values.resize(a.values.size());
    for (int64_t i = 0; i < a.rows; ++i) {
        for (int64_t p = a.indptr[static_cast<size_t>(i)]; p < a.indptr[static_cast<size_t>(i) + 1]; ++p) {
            const auto dst = static_cast<size_t>(next[static_cast<size_t>(a.indices[static_cast<size_t>(p)])]++);
            t.indices[dst] = i;
            t.values[dst] = a.values[static_cast<size_t>(p)];
        }
    }
    return t;
}

// Armadillo's batch CSC constructor, keeping explicit zeros.
arma::sp_mat batch_reference(const Csr& csc_arrays, int64_t rows, int64_t cols) {
    arma::uvec rowind(csc_arrays.indices.size());
    arma::uvec colptr(csc_arrays.indptr.size());
    arma::vec vals(csc_arrays.values.size());
    for (size_t p = 0; p < rowind.n_elem; ++p) {
        rowind[p] = static_cast<arma::uword>(csc_arrays.indices[p]);
        vals[p] = csc_arrays.values[p];
    }
    for (size_t j = 0; j < colptr.n_elem; ++j) colptr[j] = static_cast<arma::uword>(csc_arrays.indptr[j]);
    return arma::sp_mat(rowind, colptr, vals, static_cast<arma::uword>(rows), static_cast<arma::uword>(cols),
                        /*check_for_zeros=*/false);
}

// Same storage, including the col_ptrs sentinel and the zeroed trailing entries.
bool same_storage(const arma::sp_mat& a, const arma::sp_mat& b) {
    if (a.n_rows != b.n_rows || a.n_cols != b.n_cols || a.n_nonzero != b.n_nonzero) return false;
    for (arma::uword j = 0; j <= a.n_cols + 1; ++j) {
        if (a.col_ptrs[j] != b.col_ptrs[j]) return false;
    }
    for (arma::uword p = 0; p <= a.n_nonzero; ++p) {
        if (a.row_indices[p] != b.row_indices[p] || a.values[p] != b.values[p]) return false;
    }
    return true;
}

// Typed copies of a's arrays, viewed as fmt.
template <class Index, class Value>
struct TypedSparse {
    std::vector<Index> indptr, indices;
    std::vector<Value> values;
    SparseView view;

    TypedSparse(const Csr& a, SparseFormat fmt, bool implicit_ones = false)
        : indptr(a.indptr.begin(), a.indptr.end()), indices(a.indices.begin(), a.indices.end()),
          values(a.values.begin(), a.values.end()) {
        const int64_t rows = fmt == SparseFormat::CSR ? a.rows : a.cols;
        const int64_t cols = fmt == SparseFormat::CSR ? a.cols : a.rows;
        view = actionet::sparse_view<Index, Value>(fmt, rows, cols, static_cast<int64_t>(indices.size()), indptr.data(),
                                                   indices.data(), implicit_ones ? nullptr : values.data(), true);
    }
};

template <class Index, class Value>
void check_to_sp_mat_types(const std::string& types) {
    const Csr a = random_csr(37, 23, 200, 7);
    const Csr t = transpose_reference(a);
    ExecutionPolicy pol;
    pol.n_threads = 4;

    // a's arrays as CSR: an a.rows x a.cols matrix whose CSC arrays are t's.
    const TypedSparse<Index, Value> csr(a, SparseFormat::CSR);
    const arma::sp_mat from_csr = actionet::to_sp_mat(csr.view, pol);
    // t's arrays as CSC: the same matrix.
    const TypedSparse<Index, Value> csc(t, SparseFormat::CSC);
    const arma::sp_mat from_csc = actionet::to_sp_mat(csc.view, pol);
    const arma::sp_mat expected = batch_reference(t, a.rows, a.cols);
    report(same_storage(from_csr, expected) && same_storage(from_csc, expected),
           "to_sp_mat: CSR and CSC (" + types + ") match the batch constructor, explicit zeros kept");

    const TypedSparse<Index, Value> ones(a, SparseFormat::CSR, /*implicit_ones=*/true);
    Csr t_ones = t;
    std::fill(t_ones.values.begin(), t_ones.values.end(), 1.0);
    report(same_storage(actionet::to_sp_mat(ones.view, pol), batch_reference(t_ones, a.rows, a.cols)),
           "to_sp_mat: implicit-ones CSR (" + types + ") stores ones");
}

void test_to_sp_mat_types() {
    check_to_sp_mat_types<int32_t, double>("int32, float64");
    check_to_sp_mat_types<int64_t, double>("int64, float64");
    check_to_sp_mat_types<arma::uword, double>("uint64, float64");
    check_to_sp_mat_types<int32_t, float>("int32, float32");
    check_to_sp_mat_types<int64_t, float>("int64, float32");
    check_to_sp_mat_types<arma::uword, float>("uint64, float32");
}

void test_to_sp_mat_threads() {
    // Several CSC copy tasks and up to 16 histogram tasks.
    const Csr a = random_csr(1500, 300, 400, 11);
    const Csr t = transpose_reference(a);
    const arma::sp_mat expected = batch_reference(t, a.rows, a.cols);
    const TypedSparse<int32_t, double> csr(a, SparseFormat::CSR);
    const TypedSparse<int64_t, double> csc(t, SparseFormat::CSC);
    bool ok = true;
    for (int n : {1, 2, 7, 16}) {
        ExecutionPolicy pol;
        pol.n_threads = n;
        ok = ok && same_storage(actionet::to_sp_mat(csr.view, pol), expected) &&
             same_storage(actionet::to_sp_mat(csc.view, pol), expected);
    }
    report(ok, "to_sp_mat: identical storage for n_threads 1, 2, 7, 16 (nnz " + std::to_string(t.indices.size()) + ")");

    arma::sp_mat m = actionet::to_sp_mat(csr.view);
    const arma::mat X = expected_matrix(300, 3);
    const arma::mat dense_before(m);
    m(5, 7) = 2.5;
    m(1499, 0) = -1.0;
    arma::mat dense_after = dense_before;
    dense_after(5, 7) = 2.5;
    dense_after(1499, 0) = -1.0;
    report(same_bits(arma::mat(expected * X), arma::mat(actionet::to_sp_mat(csc.view) * X)) &&
               same_bits(arma::mat(m), dense_after) && actionet::view_of(m).nnz == static_cast<int64_t>(m.n_nonzero),
           "to_sp_mat: the result multiplies like the batch matrix and accepts element writes");
}

void test_to_sp_mat_shapes() {
    bool ok = true;
    for (const auto& shape : std::vector<std::pair<int64_t, int64_t>>{{0, 0}, {0, 5}, {5, 0}, {4, 6}}) {
        Csr empty;
        empty.rows = shape.first;
        empty.cols = shape.second;
        empty.indptr.assign(static_cast<size_t>(shape.first) + 1, 0);
        const Csr t = transpose_reference(empty);
        const arma::sp_mat expected = batch_reference(t, empty.rows, empty.cols);
        const TypedSparse<int32_t, double> csr(empty, SparseFormat::CSR);
        const TypedSparse<arma::uword, float> csc(t, SparseFormat::CSC);
        ok = ok && same_storage(actionet::to_sp_mat(csr.view), expected) &&
             same_storage(actionet::to_sp_mat(csc.view), expected);
    }
    report(ok, "to_sp_mat: empty shapes and nnz = 0 (CSR and CSC)");

    // A non-canonical CSC view (unsorted rows, a duplicate) is copied as stored;
    // the same arrays read as CSR come out with sorted rows within each column.
    Csr unsorted;
    unsorted.rows = 2;
    unsorted.cols = 3;
    unsorted.indptr = {0, 3, 5};
    unsorted.indices = {2, 0, 2, 1, 0};
    unsorted.values = {1.0, 2.0, 3.0, 4.0, 0.0};
    TypedSparse<int64_t, double> as_csc(unsorted, SparseFormat::CSC);
    as_csc.view.canonical = false;
    const arma::sp_mat copied = actionet::to_sp_mat(as_csc.view);
    TypedSparse<int64_t, double> as_csr(unsorted, SparseFormat::CSR);
    as_csr.view.canonical = false;
    const arma::sp_mat transposed = actionet::to_sp_mat(as_csr.view);
    const std::vector<arma::uword> t_rows = {0, 1, 1, 0, 0};
    const std::vector<double> t_vals = {2.0, 0.0, 4.0, 1.0, 3.0};
    bool t_ok = transposed.n_nonzero == 5 && transposed.col_ptrs[1] == 2 && transposed.col_ptrs[2] == 3;
    for (size_t p = 0; t_ok && p < 5; ++p) t_ok = transposed.row_indices[p] == t_rows[p] && transposed.values[p] == t_vals[p];
    report(same_storage(copied, batch_reference(unsorted, 3, 2)) && t_ok,
           "to_sp_mat: non-canonical CSC is copied as stored, CSR is transposed with sorted rows");
}

void test_to_sp_mat_errors() {
    const Csr a = random_csr(9, 6, 300, 3);
    TypedSparse<int32_t, double> bad_index(a, SparseFormat::CSR);
    bad_index.indices[2] = 6;
    TypedSparse<int32_t, double> negative(a, SparseFormat::CSC);
    negative.indices[1] = -1;
    TypedSparse<int64_t, double> bad_end(a, SparseFormat::CSR);
    bad_end.indptr.back() += 1;
    TypedSparse<int64_t, double> decreasing(a, SparseFormat::CSC);
    decreasing.indptr[3] = decreasing.indptr[4] + 1;
    TypedSparse<int64_t, double> mixed(a, SparseFormat::CSR);
    mixed.view.indptr_t = DType::I32;
    TypedSparse<int64_t, double> csr_decreasing(a, SparseFormat::CSR);
    csr_decreasing.indptr[3] = csr_decreasing.indptr[4] + 1;
    report(throws_invalid_argument([&] { actionet::to_sp_mat(bad_index.view); }) &&
               throws_invalid_argument([&] { actionet::to_sp_mat(negative.view); }) &&
               throws_invalid_argument([&] { actionet::to_sp_mat(bad_end.view); }) &&
               throws_invalid_argument([&] { actionet::to_sp_mat(decreasing.view); }) &&
               throws_invalid_argument([&] { actionet::to_sp_mat(csr_decreasing.view); }) &&
               throws_invalid_argument([&] { actionet::to_sp_mat(mixed.view); }),
           "to_sp_mat: rejects out-of-range indices, bad indptr and mixed index dtypes");
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running view tests\n");

    test_dtypes();
    test_alias_const();
    test_alias_oriented();
    test_materialize();
    test_team_size();
    test_view_of_dense();
    test_view_of_sparse();
    test_validate();
    test_to_sp_mat_types();
    test_to_sp_mat_threads();
    test_to_sp_mat_shapes();
    test_to_sp_mat_errors();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
