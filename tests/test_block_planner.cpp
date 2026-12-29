// Block planner of the backed operators: blocks of a sparse matrix sized by nonzeros, slabs of a
// dense matrix sized by bytes.
//
// The sparse plan without a hard limit must equal the partition that BackedSparseMatrixOperator
// produced before the planner (its constructor's target and next_block_end_, copied below), and
// the slab height must equal BackedDenseMatrixOperator's effective chunk size.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_block_planner

#include "io/backed_h5ad/block_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using actionet::backed::Block;
using actionet::backed::BlockPlanOptions;
namespace bk = actionet::backed;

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

bool same(const Block& a, const Block& b) {
    return a.outer_begin == b.outer_begin && a.outer_end == b.outer_end && a.nnz_begin == b.nnz_begin &&
           a.nnz_end == b.nnz_end;
}

bool same(const std::vector<Block>& a, const std::vector<Block>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!same(a[i], b[i])) return false;
    }
    return true;
}

// ---- The rules of the operators before the planner, copied --------------------------------

// BackedSparseMatrixOperator: the constructor's target_chunk_nnz_ and next_block_end_.
struct LegacySparse {
    using uword = unsigned long long;
    static constexpr size_t kAutoTargetChunkByteCap = 256ULL * 1024 * 1024;

    std::vector<unsigned long long> indptr_;
    uword chunk_size_;
    unsigned long long target_chunk_nnz_ = 0;

    LegacySparse(std::vector<unsigned long long> indptr, uword chunk_size, uword n_obs_, size_t io_target_chunk_bytes,
                 double io_target_chunk_fraction_of_cap)
        : indptr_(std::move(indptr)), chunk_size_(std::max<uword>(1, chunk_size)) {
        const size_t bytes_per_nnz = sizeof(double) + sizeof(unsigned long long);
        if (io_target_chunk_bytes > 0) {
            target_chunk_nnz_ = static_cast<unsigned long long>(
                std::max<size_t>(1, io_target_chunk_bytes / bytes_per_nnz));
        } else {
            const unsigned long long total_nnz = indptr_.empty() ? 0ULL : indptr_.back();
            if (total_nnz > 0ULL && n_obs_ > 0) {
                const double mean_nnz_per_obs =
                    static_cast<double>(total_nnz) / static_cast<double>(n_obs_);
                const double estimated_full_chunk_nnz =
                    static_cast<double>(chunk_size_) * mean_nnz_per_obs;
                const double auto_target_nnz =
                    std::max<double>(1.0, std::ceil(
                        io_target_chunk_fraction_of_cap * estimated_full_chunk_nnz));
                const double cap_nnz =
                    static_cast<double>(kAutoTargetChunkByteCap / bytes_per_nnz);
                target_chunk_nnz_ = static_cast<unsigned long long>(
                    std::min(auto_target_nnz, cap_nnz));
            }
        }
    }

    uword next_block_end_(uword start, uword limit) const {
        const uword hard_end = std::min<uword>(limit, start + chunk_size_);
        if (target_chunk_nnz_ == 0 || hard_end <= start + 1) {
            return hard_end;
        }

        const unsigned long long base = indptr_[start];
        uword end = start + 1;
        while (end < hard_end) {
            const unsigned long long nnz = indptr_[end] - base;
            if (nnz >= target_chunk_nnz_) {
                break;
            }
            ++end;
        }
        return std::max<uword>(start + 1, end);
    }

    // The blocks of the operators' loops: for (start = 0; start < n; start = end).
    std::vector<Block> blocks() const {
        std::vector<Block> out;
        const uword n = indptr_.size() - 1;
        for (uword start = 0; start < n;) {
            const uword end = next_block_end_(start, n);
            out.push_back({start, end, indptr_[start], indptr_[end]});
            start = end;
        }
        return out;
    }
};

// BackedDenseMatrixOperator: the constructor's effective_chunk_size_.
unsigned long long legacy_dense_rows(unsigned long long n_var_, unsigned long long chunk_size,
                                     size_t slab_byte_budget) {
    const unsigned long long chunk_size_ = std::max<unsigned long long>(1, chunk_size);
    unsigned long long max_rows_by_budget = 1;
    if (n_var_ > 0) {
        size_t bytes_per_row = static_cast<size_t>(n_var_) * sizeof(double);
        max_rows_by_budget = static_cast<unsigned long long>(
            std::max<size_t>(1, slab_byte_budget / bytes_per_row));
    }
    return std::min(chunk_size_, max_rows_by_budget);
}

// ---- Matrices -------------------------------------------------------------------------------

// Offsets of n_outer slices: a share of empty slices, the rest with up to max_nnz nonzeros, and
// now and then a slice of many times that.
std::vector<unsigned long long> random_indptr(std::mt19937_64& rng, size_t n_outer, unsigned long long max_nnz,
                                              double empty_share) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<unsigned long long> nnz(0, max_nnz);
    std::vector<unsigned long long> indptr(n_outer + 1, 0);
    for (size_t q = 0; q < n_outer; ++q) {
        unsigned long long n = u01(rng) < empty_share ? 0 : nnz(rng);
        if (u01(rng) < 0.02) n *= 50;
        indptr[q + 1] = indptr[q] + n;
    }
    return indptr;
}

// The properties of every plan: the blocks cover the slices once and in order, their nonzeros
// tile the offsets, and each block is the shortest run that reaches the target within chunk_size
// slices and, past its first slice, within the hard limit.
std::string check_plan(const std::vector<Block>& blocks, const std::vector<unsigned long long>& indptr,
                       const BlockPlanOptions& opt) {
    const std::uint64_t n_outer = indptr.size() - 1;
    const std::uint64_t target = bk::target_block_nnz(opt, indptr.back() - indptr.front());
    std::uint64_t next = 0;
    for (size_t i = 0; i < blocks.size(); ++i) {
        const Block& b = blocks[i];
        const std::string at = "block " + std::to_string(i) + ": ";
        if (b.outer_begin != next) return at + "does not start where the previous one ends";
        if (b.outer_end <= b.outer_begin || b.outer_end > n_outer) return at + "empty or past the end";
        if (b.nnz_begin != indptr[b.outer_begin] || b.nnz_end != indptr[b.outer_end]) return at + "nnz range";
        if (b.slices() != b.outer_end - b.outer_begin || b.nnz() != b.nnz_end - b.nnz_begin) return at + "sizes";
        if (b.slices() > opt.chunk_size) return at + "more than chunk_size slices";
        if (opt.max_block_nnz > 0 && b.slices() > 1 && b.nnz() > opt.max_block_nnz) return at + "above max_block_nnz";
        const bool last_slices = b.outer_end == n_outer || b.slices() == opt.chunk_size;
        // It would grow by its next slice unless the target is reached or the limit forbids it.
        if (!last_slices) {
            const bool reached = target > 0 && b.nnz() >= target;
            const bool limited = opt.max_block_nnz > 0 && indptr[b.outer_end + 1] - b.nnz_begin > opt.max_block_nnz;
            if (!reached && !limited) return at + "stops before the target, chunk_size or the limit";
        }
        // It is the shortest run: without its last slice it is below the target.
        if (target > 0 && b.slices() > 1 && indptr[b.outer_end - 1] - b.nnz_begin >= target) {
            return at + "longer than the shortest run that reaches the target";
        }
        next = b.outer_end;
    }
    if (next != n_outer) return "the blocks end at slice " + std::to_string(next) + " of " + std::to_string(n_outer);
    return "";
}

// ---- Tests ----------------------------------------------------------------------------------

void test_target() {
    BlockPlanOptions opt;
    opt.chunk_size = 4096;
    opt.bytes_per_nnz = 16;
    opt.n_obs = 1000;

    opt.target_bytes = 1 << 20;
    const bool explicit_bytes = bk::target_block_nnz(opt, 123456) == (1u << 20) / 16;
    opt.target_bytes = 7;
    const bool at_least_one = bk::target_block_nnz(opt, 123456) == 1;
    opt.target_bytes = std::uint64_t{1} << 40;
    const bool not_capped = bk::target_block_nnz(opt, 123456) == (std::uint64_t{1} << 40) / 16;
    opt.bytes_per_nnz = 12;
    opt.target_bytes = 1200;
    const bool other_width = bk::target_block_nnz(opt, 123456) == 100;
    report(explicit_bytes && at_least_one && not_capped && other_width,
           "target: explicit bytes give max(1, bytes / bytes_per_nnz), without a cap");

    // CSR-like (n_obs outer slices) and CSC-like (n_obs inner rows): the same target, from the
    // mean nonzeros per observation row.
    opt = BlockPlanOptions{};
    opt.chunk_size = 100;
    opt.fraction_of_cap = 0.5;
    opt.n_obs = 1000;
    const std::uint64_t total = 2500000;  // 2500 per observation row
    const bool mean_per_obs = bk::target_block_nnz(opt, total) == 125000;
    opt.fraction_of_cap = 0.3;
    opt.chunk_size = 7;
    const bool rounded_up = bk::target_block_nnz(opt, 1001) == 3;  // ceil(0.3 * 7 * 1.001) = ceil(2.1021)
    opt.fraction_of_cap = 1e-9;
    const bool auto_at_least_one = bk::target_block_nnz(opt, 1001) == 1;
    opt.fraction_of_cap = 0.5;
    opt.chunk_size = 1 << 20;
    const bool capped = bk::target_block_nnz(opt, std::uint64_t{1} << 40) == bk::kAutoTargetByteCap / 16;
    opt.bytes_per_nnz = 24;
    const bool capped_by_width = bk::target_block_nnz(opt, std::uint64_t{1} << 40) == bk::kAutoTargetByteCap / 24;
    report(mean_per_obs && rounded_up && auto_at_least_one && capped && capped_by_width,
           "target: automatic case is ceil(fraction * chunk_size * nnz / n_obs), at least 1, capped at 256 MiB");

    opt = BlockPlanOptions{};
    opt.chunk_size = 10;
    opt.n_obs = 50;
    const bool no_nnz = bk::target_block_nnz(opt, 0) == 0;
    opt.n_obs = 0;
    const bool no_obs = bk::target_block_nnz(opt, 100) == 0;
    report(no_nnz && no_obs, "target: none (0) for a matrix without nonzeros or without observation rows");

    opt = BlockPlanOptions{};
    opt.chunk_size = 10;
    opt.n_obs = 50;
    bool bad_fraction = true;
    for (const double f : {0.0, -0.5, std::numeric_limits<double>::infinity(), std::nan("")}) {
        opt.fraction_of_cap = f;
        opt.target_bytes = 0;
        bad_fraction = bad_fraction && throws_invalid_argument([&] { bk::target_block_nnz(opt, 100); }) &&
                       throws_invalid_argument([&] { bk::target_block_nnz(opt, 0); });
        opt.target_bytes = 1024;
        bad_fraction = bad_fraction && bk::target_block_nnz(opt, 100) == 64;
    }
    opt = BlockPlanOptions{};
    opt.chunk_size = 0;
    const bool bad_chunk = throws_invalid_argument([&] { bk::target_block_nnz(opt, 100); });
    opt.chunk_size = 1;
    opt.bytes_per_nnz = 0;
    const bool bad_width = throws_invalid_argument([&] { bk::target_block_nnz(opt, 100); });
    report(bad_fraction && bad_chunk && bad_width,
           "target: a fraction that is not finite and > 0 throws in the automatic case only; chunk_size 0 and "
           "bytes_per_nnz 0 throw");
}

// Random matrices against the rules copied from the operator, for explicit and automatic targets.
void test_legacy_partition() {
    std::mt19937_64 rng(20261229);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    int n_plans = 0;
    long long n_blocks = 0;
    std::string failure;
    for (int trial = 0; trial < 4000 && failure.empty(); ++trial) {
        const size_t n_outer = trial < 40 ? static_cast<size_t>(trial % 4) : static_cast<size_t>(rng() % 400);
        const unsigned long long max_nnz = (trial % 5 == 0) ? 3 : (1ULL << (rng() % 14));
        const std::vector<unsigned long long> indptr =
            random_indptr(rng, n_outer, max_nnz, trial % 7 == 0 ? 0.0 : u01(rng));
        // CSR-like: the observation rows are the slices.  CSC-like: they are the inner dimension.
        const unsigned long long n_obs = (trial % 2 == 0) ? n_outer : rng() % 5000;
        const unsigned long long chunk_sizes[] = {1, 2, 7, 64, 1000, rng() % 50 + 1};
        const unsigned long long chunk_size = chunk_sizes[rng() % 6];
        const unsigned long long total = indptr.back();
        // Explicit targets from below one nonzero to above the whole matrix; else automatic.
        const bool automatic = trial % 3 == 0;
        const double target_nnz = u01(rng) * 1.2 * static_cast<double>(total) + 0.5 * u01(rng);
        const size_t bytes = automatic ? 0 : static_cast<size_t>(16.0 * target_nnz);
        const double fraction = automatic ? std::exp(8.0 * u01(rng) - 6.0) : 0.5;
        if (!automatic && bytes == 0) continue;

        const LegacySparse legacy(indptr, chunk_size, n_obs, bytes, fraction);
        BlockPlanOptions opt;
        opt.chunk_size = chunk_size;
        opt.target_bytes = bytes;
        opt.fraction_of_cap = fraction;
        opt.bytes_per_nnz = 16;
        opt.n_obs = n_obs;
        const std::string at = "trial " + std::to_string(trial) + ": ";
        if (bk::target_block_nnz(opt, total) != legacy.target_chunk_nnz_) {
            failure = at + "target differs from the operator's";
            break;
        }
        const std::vector<Block> plan = bk::plan_blocks(indptr, opt);
        const std::vector<Block> from_pointer =
            bk::plan_blocks(indptr.data(), static_cast<std::uint64_t>(n_outer), opt);
        if (!same(plan, legacy.blocks())) failure = at + "partition differs from next_block_end_";
        if (failure.empty() && !same(plan, from_pointer)) failure = at + "vector and pointer overloads differ";
        if (failure.empty()) failure = check_plan(plan, indptr, opt);
        if (!failure.empty()) failure = at + failure;
        ++n_plans;
        n_blocks += static_cast<long long>(plan.size());
    }
    report(failure.empty(),
           "plan_blocks without a hard limit equals repeated next_block_end_ (" + std::to_string(n_plans) +
               " random matrices, " + std::to_string(n_blocks) + " blocks)",
           failure);

    // std::uint64_t offsets (unsigned long on Linux) give the same plan as unsigned long long.
    const std::vector<unsigned long long> indptr = random_indptr(rng, 300, 100, 0.2);
    const std::vector<std::uint64_t> as_u64(indptr.begin(), indptr.end());
    BlockPlanOptions opt;
    opt.chunk_size = 16;
    opt.target_bytes = 16 * 400;
    report(same(bk::plan_blocks(indptr, opt), bk::plan_blocks(as_u64, opt)) &&
               same(bk::plan_blocks(as_u64.data(), 300, opt), bk::plan_blocks(indptr, opt)),
           "plan_blocks takes std::uint64_t and unsigned long long offsets");
}

void test_budgets() {
    // 10 slices of 100 nonzeros.
    std::vector<unsigned long long> indptr(11);
    for (size_t q = 0; q <= 10; ++q) indptr[q] = 100 * q;
    BlockPlanOptions opt;
    opt.chunk_size = 4;
    opt.bytes_per_nnz = 16;
    opt.n_obs = 10;

    // CSR-like, automatic: 0.5 * 4 * 100 = 200 nonzeros, so blocks of 2 slices.
    const std::vector<Block> csr = bk::plan_blocks(indptr, opt);
    bool ok = csr.size() == 5;
    for (size_t i = 0; ok && i < csr.size(); ++i) ok = same(csr[i], Block{2 * i, 2 * i + 2, 200 * i, 200 * i + 200});
    report(ok && check_plan(csr, indptr, opt).empty(),
           "CSR-like automatic budget: half of chunk_size mean rows per block");

    // CSC-like: the same offsets are 10 feature columns of a matrix with 500 observation rows.
    // 0.5 * 4 * (1000 / 500) = 4 nonzeros: every column reaches it, so one column per block.
    opt.n_obs = 500;
    const std::vector<Block> csc = bk::plan_blocks(indptr, opt);
    ok = csc.size() == 10 && check_plan(csc, indptr, opt).empty();
    for (size_t i = 0; ok && i < csc.size(); ++i) ok = csc[i].slices() == 1 && csc[i].nnz() == 100;
    // With chunk_size 4096 the target is 0.5 * 4096 * 2 = 4096 nonzeros: the 10 columns (1000
    // nonzeros) stay below it and are one block.
    opt.chunk_size = 4096;
    const std::vector<Block> csc_wide = bk::plan_blocks(indptr, opt);
    report(ok && csc_wide.size() == 1 && same(csc_wide[0], Block{0, 10, 0, 1000}),
           "CSC-like automatic budget: the mean is per observation row, not per column");

    // Explicit bytes: 16 * 250 bytes hold 250 nonzeros, reached after 3 slices.
    opt = BlockPlanOptions{};
    opt.chunk_size = 8;
    opt.target_bytes = 16 * 250;
    const std::vector<Block> by_bytes = bk::plan_blocks(indptr, opt);
    report(by_bytes.size() == 4 && same(by_bytes[0], Block{0, 3, 0, 300}) &&
               same(by_bytes[3], Block{9, 10, 900, 1000}) && check_plan(by_bytes, indptr, opt).empty(),
           "explicit byte budget: the shortest run of slices that reaches it");

    // chunk_size bounds a block whose slices stay below the target.
    opt.target_bytes = 16 * 100000;
    opt.chunk_size = 3;
    const std::vector<Block> by_chunk = bk::plan_blocks(indptr, opt);
    report(by_chunk.size() == 4 && same(by_chunk[0], Block{0, 3, 0, 300}) && same(by_chunk[3], Block{9, 10, 900, 1000}),
           "chunk_size bounds the slices of a block below the target");

    opt.chunk_size = 1;
    opt.target_bytes = 0;
    opt.n_obs = 10;
    const std::vector<Block> single = bk::plan_blocks(indptr, opt);
    ok = single.size() == 10;
    for (size_t i = 0; ok && i < single.size(); ++i) ok = same(single[i], Block{i, i + 1, 100 * i, 100 * i + 100});
    report(ok, "chunk_size 1: one slice per block");
}

void test_edge_matrices() {
    BlockPlanOptions opt;
    opt.chunk_size = 3;
    opt.n_obs = 7;

    // No nonzeros: no target in the automatic case, and an explicit one is never reached.
    const std::vector<unsigned long long> zeros(8, 0);
    const std::vector<Block> auto_plan = bk::plan_blocks(zeros, opt);
    opt.target_bytes = 1024;
    const std::vector<Block> explicit_plan = bk::plan_blocks(zeros, opt);
    report(auto_plan.size() == 3 && same(auto_plan, explicit_plan) && same(auto_plan[0], Block{0, 3, 0, 0}) &&
               same(auto_plan[2], Block{6, 7, 0, 0}) && check_plan(auto_plan, zeros, opt).empty(),
           "a matrix without nonzeros is planned in blocks of chunk_size slices");

    // No slices.
    const std::vector<unsigned long long> none(1, 0);
    report(bk::plan_blocks(none, opt).empty() && bk::plan_blocks(none.data(), 0, opt).empty(),
           "a matrix without slices has no blocks");

    // Empty slices around one slice far above the target: they join the block before the target is
    // reached, and the huge slice ends its block.
    const std::vector<unsigned long long> huge = {0, 0, 0, 5, 5, 1000000, 1000000, 1000000, 1000003, 1000003};
    opt = BlockPlanOptions{};
    opt.chunk_size = 100;
    opt.target_bytes = 16 * 50;
    const std::vector<Block> plan = bk::plan_blocks(huge, opt);
    report(plan.size() == 2 && same(plan[0], Block{0, 5, 0, 1000000}) && same(plan[1], Block{5, 9, 1000000, 1000003}) &&
               check_plan(plan, huge, opt).empty(),
           "empty slices and a single huge slice");

    // Offsets that do not start at 0 are kept as they are.
    const std::vector<unsigned long long> shifted = {40, 50, 60, 70};
    opt.target_bytes = 16 * 20;
    const std::vector<Block> from_40 = bk::plan_blocks(shifted, opt);
    report(from_40.size() == 2 && same(from_40[0], Block{0, 2, 40, 60}) && same(from_40[1], Block{2, 3, 60, 70}),
           "nnz ranges are the offsets of the slices");

    opt = BlockPlanOptions{};
    const std::vector<unsigned long long> decreasing = {0, 5, 4, 9};
    const unsigned long long* null = nullptr;
    BlockPlanOptions no_chunk;
    no_chunk.chunk_size = 0;
    report(throws_invalid_argument([&] { bk::plan_blocks(decreasing, opt); }) &&
               throws_invalid_argument([&] { bk::plan_blocks(null, 3, opt); }) &&
               throws_invalid_argument([&] { bk::plan_blocks(std::vector<unsigned long long>{}, opt); }) &&
               throws_invalid_argument([&] { bk::plan_blocks(huge, no_chunk); }),
           "a decreasing, null or empty indptr and chunk_size 0 throw std::invalid_argument");
}

void test_hard_limit() {
    // Slices of 30, 30, 30, 500, 30, 30 nonzeros.
    const std::vector<unsigned long long> indptr = {0, 30, 60, 90, 590, 620, 650};
    BlockPlanOptions opt;
    opt.chunk_size = 100;
    opt.target_bytes = 16 * 1000;  // never reached: one block without a limit
    const std::vector<Block> unlimited = bk::plan_blocks(indptr, opt);
    opt.max_block_nnz = 100;
    const std::vector<Block> limited = bk::plan_blocks(indptr, opt);
    report(unlimited.size() == 1 && limited.size() == 3 && same(limited[0], Block{0, 3, 0, 90}) &&
               same(limited[1], Block{3, 4, 90, 590}) && same(limited[2], Block{4, 6, 590, 650}) &&
               check_plan(limited, indptr, opt).empty(),
           "max_block_nnz: a block stops before the slice that exceeds it; a slice above it is alone");

    opt.max_block_nnz = 650;
    const bool at_limit = same(bk::plan_blocks(indptr, opt), unlimited);
    opt.max_block_nnz = 649;
    const std::vector<Block> below = bk::plan_blocks(indptr, opt);
    report(at_limit && below.size() == 2 && same(below[0], Block{0, 5, 0, 620}) &&
               same(below[1], Block{5, 6, 620, 650}),
           "max_block_nnz: a block of exactly the limit is kept whole");

    // Random matrices: with the limit every block is the unlimited block from the same start, cut
    // back to the longest run within the limit.
    std::mt19937_64 rng(77);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::string failure;
    int n_plans = 0;
    int n_cut = 0;
    for (int trial = 0; trial < 2000 && failure.empty(); ++trial) {
        const size_t n_outer = rng() % 300;
        const std::vector<unsigned long long> offsets = random_indptr(rng, n_outer, 1ULL << (rng() % 10), u01(rng));
        BlockPlanOptions o;
        o.chunk_size = rng() % 40 + 1;
        o.n_obs = n_outer;
        o.fraction_of_cap = trial % 2 == 0 ? 0.5 : 4.0;
        if (trial % 3 == 0) o.target_bytes = 16 * (rng() % 5000 + 1);
        BlockPlanOptions with_limit = o;
        with_limit.max_block_nnz = rng() % 3000 + 1;
        const std::vector<Block> plan = bk::plan_blocks(offsets, with_limit);
        failure = check_plan(plan, offsets, with_limit);
        for (size_t i = 0; failure.empty() && i < plan.size(); ++i) {
            // The unlimited block from this start: plan the rest of the matrix without the limit.
            // The automatic target depends on the whole matrix, so it is passed as explicit bytes.
            BlockPlanOptions rest = o;
            const std::uint64_t target = bk::target_block_nnz(o, offsets.back());
            if (target > 0) rest.target_bytes = 16 * target;
            const Block whole =
                bk::plan_blocks(offsets.data() + plan[i].outer_begin, n_outer - plan[i].outer_begin, rest)[0];
            const std::uint64_t free_end = plan[i].outer_begin + whole.outer_end;
            if (target == 0 && whole.slices() != std::min<std::uint64_t>(o.chunk_size, n_outer - plan[i].outer_begin)) {
                failure = "the block without a target is not chunk_size slices";
            } else if (plan[i].outer_end > free_end) {
                failure = "a limited block is longer than the unlimited one";
            } else if (plan[i].outer_end < free_end) {
                ++n_cut;
                const bool next_fits = offsets[plan[i].outer_end + 1] - plan[i].nnz_begin <= with_limit.max_block_nnz;
                if (next_fits) failure = "a limited block is cut although its next slice fits";
            }
        }
        if (!failure.empty()) failure = "trial " + std::to_string(trial) + ": " + failure;
        ++n_plans;
    }
    report(failure.empty() && n_cut > 100,
           "max_block_nnz on " + std::to_string(n_plans) +
               " random matrices: the unlimited blocks, cut back to the limit (" + std::to_string(n_cut) + " cut)",
           failure);

    // Block-local int32 offsets: four slices of 2^29 nonzeros (three fit), one of 5 * 2^30, one of 1.
    const std::uint64_t h = std::uint64_t{1} << 29;
    const std::vector<std::uint64_t> big = {0, h, 2 * h, 3 * h, 4 * h, 14 * h, 14 * h + 1};
    opt = BlockPlanOptions{};
    opt.chunk_size = 10;
    opt.target_bytes = std::uint64_t{1} << 50;
    opt.max_block_nnz = (std::uint64_t{1} << 31) - 1;
    const std::vector<Block> int32_blocks = bk::plan_blocks(big, opt);
    report(int32_blocks.size() == 4 && same(int32_blocks[0], Block{0, 3, 0, 3 * h}) &&
               same(int32_blocks[1], Block{3, 4, 3 * h, 4 * h}) && same(int32_blocks[2], Block{4, 5, 4 * h, 14 * h}) &&
               same(int32_blocks[3], Block{5, 6, 14 * h, 14 * h + 1}) &&
               check_plan(int32_blocks, {big.begin(), big.end()}, opt).empty(),
           "max_block_nnz = 2^31 - 1: blocks fit int32 offsets, except a single slice above it");
}

void test_decode_bytes() {
    report(bk::decode_bytes_per_nnz(8, 8, 8, 8) == 16 && bk::decode_bytes_per_nnz(4, 4, 4, 4) == 8 &&
               bk::decode_bytes_per_nnz(4, 4, 8, 4) == 16 && bk::decode_bytes_per_nnz(8, 8, 8, 4) == 20 &&
               bk::decode_bytes_per_nnz(4, 8, 8, 4) == 24 && bk::decode_bytes_per_nnz(2, 4, 8, 4) == 14 &&
               bk::decode_bytes_per_nnz(0, 4, 0, 4) == 4 && bk::decode_bytes_per_nnz(0, 8, 0, 4) == 12,
           "decode_bytes_per_nnz: an array decoded at its file width counts once, else raw plus decoded");
}

void test_dense_slabs() {
    const std::uint64_t mib = 1024 * 1024;
    // The operator's rule: min(chunk_size, max(1, budget / (n_cols * 8))).
    std::mt19937_64 rng(5);
    bool legacy = true;
    for (int trial = 0; trial < 5000 && legacy; ++trial) {
        const unsigned long long n_cols = trial % 50 == 0 ? 0 : rng() % 40000;
        const unsigned long long chunk_size = rng() % 5000 + 1;
        const size_t budget = trial % 10 == 0 ? rng() % 1000 : rng() % (256 * mib);
        legacy = bk::dense_slab_rows(n_cols, chunk_size, 8, budget, 0) == legacy_dense_rows(n_cols, chunk_size, budget);
    }
    report(legacy && bk::dense_slab_rows(30000, 4096, 8, 256 * mib, 0) == 1118 &&
               bk::dense_slab_rows(2000, 4096, 8, 256 * mib, 0) == 4096 &&
               bk::dense_slab_rows(30000, 4096, 8, 100, 0) == 1 && bk::dense_slab_rows(0, 4096, 8, 256 * mib, 0) == 1 &&
               bk::dense_slab_rows(30000, 4096, 4, 256 * mib, 0) == 2236,
           "dense slab rows: the operator's rule, min(chunk_size, max(1, budget / bytes per row))");

    // Chunk height 100: 1118 rows round down to 1100; fewer rows than a chunk become one chunk.
    report(bk::dense_slab_rows(30000, 4096, 8, 256 * mib, 100) == 1100 &&
               bk::dense_slab_rows(30000, 4096, 8, 256 * mib, 1118) == 1118 &&
               bk::dense_slab_rows(30000, 4096, 8, 256 * mib, 2000) == 2000 &&
               bk::dense_slab_rows(30000, 50, 8, 256 * mib, 64) == 64 &&
               bk::dense_slab_rows(30000, 4096, 8, 100, 64) == 64 &&
               bk::dense_slab_rows(2000, 4096, 8, 256 * mib, 1) == 4096 &&
               bk::dense_slab_rows(2000, 4097, 8, 256 * mib, 4096) == 4096,
           "dense slab rows: a multiple of the HDF5 chunk height, at least one chunk");

    const std::vector<Block> slabs = bk::plan_dense_slabs(2500, 30000, 4096, 8, 256 * mib, 100);
    bool ok = slabs.size() == 3 && same(slabs[0], Block{0, 1100, 0, 1100ull * 30000}) &&
              same(slabs[1], Block{1100, 2200, 1100ull * 30000, 2200ull * 30000}) &&
              same(slabs[2], Block{2200, 2500, 2200ull * 30000, 2500ull * 30000});
    const std::vector<Block> exact = bk::plan_dense_slabs(2200, 30000, 4096, 8, 256 * mib, 100);
    const std::vector<Block> one_row = bk::plan_dense_slabs(5, 30000, 4096, 8, 100, 0);
    ok = ok && exact.size() == 2 && exact[1].outer_end == 2200 && one_row.size() == 5 && one_row[4].slices() == 1 &&
         one_row[4].nnz() == 30000;
    report(ok && bk::plan_dense_slabs(0, 30000, 4096, 8, 256 * mib, 0).empty() &&
               bk::plan_dense_slabs(3, 0, 4096, 8, 256 * mib, 0).size() == 3,
           "dense slabs cover the rows in order, the last one shorter; elements in row-major order");

    const std::uint64_t max = std::numeric_limits<std::uint64_t>::max();
    report(throws_invalid_argument([&] { bk::dense_slab_rows(10, 0, 8, 100, 0); }) &&
               throws_invalid_argument([&] { bk::dense_slab_rows(10, 10, 0, 100, 0); }) &&
               throws_invalid_argument([&] { bk::plan_dense_slabs(max / 2, 4, 10, 8, 100, 0); }) &&
               bk::dense_slab_rows(max / 2, 10, 8, max, 0) == 1,
           "dense slabs: chunk_size 0, bytes_per_value 0 and an element count above 64 bits throw; a row wider "
           "than 64 bits of bytes is one slab");
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running block planner tests\n");

    test_target();
    test_legacy_partition();
    test_budgets();
    test_edge_matrices();
    test_hard_limit();
    test_decode_bytes();
    test_dense_slabs();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
