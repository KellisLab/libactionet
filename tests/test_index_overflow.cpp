// 64-bit index arithmetic in ACTION's active-set solvers, the inline dense
// kernels, and the IRLB workspace guard.
//
// The sizes involved (tens of millions of cells) cannot be allocated in a unit
// test, so the shared helpers are checked directly and the IRLB guard is driven
// through an operator that only reports a shape.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_index_overflow

#include "decomposition/svd_irbla.hpp"
#include "utils_internal/utils_action_numeric_policy.hpp"
#include "utils_internal/utils_small_dense.hpp"

#include <climits>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

namespace numeric_policy = actionet::utils_internal::action_numeric_policy;
namespace small_dense = actionet::utils_internal::small_dense;

static_assert(numeric_policy::active_set_max_iterations(30'000'000) == 3'000'000'000LL,
              "active-set iteration cap must be computed in 64-bit");
static_assert(small_dense::offset(INT_MAX, INT_MAX) ==
                  static_cast<std::ptrdiff_t>(INT_MAX) * INT_MAX,
              "small-dense offsets must be computed in 64-bit");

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

// With 30M cells, `100 * p` in int wraps negative and the solver loop never
// runs, leaving every C column at its cold start.
void test_active_set_iteration_cap() {
    const long long cap = numeric_policy::active_set_max_iterations(30'000'000);
    report(cap == 3'000'000'000LL,
           "active-set iteration cap with p = 30,000,000 is 3e9",
           "cap=" + std::to_string(cap));
    report(numeric_policy::active_set_max_iterations(INT_MAX) == 100LL * INT_MAX,
           "active-set iteration cap with p = INT_MAX does not wrap");
    report(numeric_policy::active_set_max_iterations(37) == 3700,
           "active-set iteration cap is unchanged for small p");
}

void test_small_dense_offset() {
    // Column 43M of a 50-row column-major matrix starts past 2^31 elements.
    const std::ptrdiff_t column = small_dense::offset(43'000'000, 50);
    report(column == 2'150'000'000LL,
           "small_dense::offset(43,000,000, 50) == 2,150,000,000",
           "offset=" + std::to_string(column));
    report(small_dense::offset(INT_MAX, INT_MAX) == 4'611'686'014'132'420'609LL,
           "small_dense::offset(INT_MAX, INT_MAX) is exact");
    report(small_dense::offset(7, 11) == 77, "small_dense::offset is exact for small values");
}

class ShapeOnlyOperator : public actionet::MatrixOperator {
public:
    ShapeOnlyOperator(arma::uword rows, arma::uword cols) : rows_(rows), cols_(cols) {}

    arma::uword rows() const override { return rows_; }
    arma::uword cols() const override { return cols_; }

    void matvec(const arma::vec&, arma::vec&) const override { fail(); }
    void rmatvec(const arma::vec&, arma::vec&) const override { fail(); }
    void matmat(const arma::mat&, arma::mat&) const override { fail(); }
    void rmatmat(const arma::mat&, arma::mat&) const override { fail(); }

private:
    [[noreturn]] static void fail() {
        throw std::logic_error("ShapeOnlyOperator has no data");
    }

    arma::uword rows_;
    arma::uword cols_;
};

std::string irlb_failure(const ShapeOnlyOperator& op, int dim) {
    try {
        actionet::svdIRLB(op, dim, 1, 0, false);
        return "no exception";
    } catch (const std::length_error&) {
        return "";
    } catch (const std::exception& e) {
        return std::string("unexpected exception: ") + e.what();
    }
}

// The guard runs before any workspace is allocated.
void test_irlb_workspace_guard() {
    const ShapeOnlyOperator op(INT_MAX, INT_MAX);

    // INT_MAX x (2^30 + 7) doubles exceeds PTRDIFF_MAX bytes.
    std::string failure = irlb_failure(op, 1 << 30);
    report(failure.empty(), "svdIRLB rejects an unaddressable Lanczos workspace", failure);

    // dim is clamped to INT_MAX - 1 and the basis width to INT_MAX columns.
    failure = irlb_failure(op, INT_MAX);
    report(failure.empty(), "svdIRLB rejects an INT_MAX-wide Lanczos workspace", failure);
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running 64-bit index arithmetic tests\n");

    test_active_set_iteration_cap();
    test_small_dense_offset();
    test_irlb_workspace_guard();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
