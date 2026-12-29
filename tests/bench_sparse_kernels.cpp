// Sparse kernel benchmark: the four products (CSR/CSC x A X / A^T X) against
// Armadillo, with a STREAM triad measured at the same thread counts.
//
// Armadillo baselines: CSC A X = A * X, CSC A^T X = A.t() * X, and for CSR the
// same products on At, the CSC matrix of A^T (whose arrays are A's CSR arrays):
// CSR A X = At.t() * X, CSR A^T X = At * X.  Armadillo's sparse-dense products
// are serial for k > 1, so they are timed once; at k = 1 the transposed form
// uses OpenMP, so it is timed at every thread count.  --arma-reps applies to
// k > 1; k = 1 is cheap and uses at least --reps.
//
// GB/s counts the minimum traffic: indptr, indices and values once, X read
// once, Y written once.
//
// --blocks N,M,... adds the cross-format product of a backed operator: CSR A^T X
// as one spmm_t call against N (then M, ...) equal blocks of rows through
// spmm_block into a row-major output.  blocks_s covers pack_rows, zeroing the
// output and the block calls; total_s adds the transpose into the n x k matrix
// spmm_t returns; ratio is total_s / whole_s.  The output starts --out-offset
// doubles after a cache line boundary: 0 keeps a row of 8 columns in one line,
// 4 is the other alignment an arma::mat can have.
//
// Usage: bench_sparse_kernels [--threads 1,4,8,14] [--rows 200000] [--cols 30000]
//        [--nnz 100000000] [--k 1,30,60,128] [--reps 3] [--arma-reps N (0: skip)]
//        [--index u64|i32] [--seed 1] [--blocks 8,64] [--out-offset 0] [--skip-products]

#include "core/parallel.hpp"
#include "core/views.hpp"
#include "core/views_arma.hpp"
#include "kernels/sparse_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

using actionet::ExecutionPolicy;
using actionet::Schedule;
using actionet::SparseFormat;
using actionet::SparseView;
using Clock = std::chrono::steady_clock;

struct Options {
    std::vector<int> threads = {1, 4, 8, 14};
    long long rows = 200000;
    long long cols = 30000;
    long long nnz = 100000000;
    std::vector<int> k = {1, 30, 60, 128};
    int reps = 3;
    int arma_reps = -1;  // -1: same as reps
    std::string index = "u64";
    uint64_t seed = 1;
    std::vector<int> blocks;     // block counts of the whole-against-blocks section
    int out_offset = 0;          // doubles from a cache line boundary to the output of that section
    bool skip_products = false;  // only the --blocks section
};

std::vector<int> parse_list(const char* s) {
    std::vector<int> out;
    std::string item;
    for (const char* p = s;; ++p) {
        if (*p == ',' || *p == '\0') {
            if (!item.empty()) out.push_back(std::atoi(item.c_str()));
            item.clear();
            if (*p == '\0') break;
        } else {
            item.push_back(*p);
        }
    }
    return out;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const char* v = i + 1 < argc ? argv[i + 1] : "";
        if (a == "--threads") { o.threads = parse_list(v); ++i; }
        else if (a == "--rows") { o.rows = std::atoll(v); ++i; }
        else if (a == "--cols") { o.cols = std::atoll(v); ++i; }
        else if (a == "--nnz") { o.nnz = static_cast<long long>(std::atof(v)); ++i; }
        else if (a == "--k") { o.k = parse_list(v); ++i; }
        else if (a == "--reps") { o.reps = std::atoi(v); ++i; }
        else if (a == "--arma-reps") { o.arma_reps = std::atoi(v); ++i; }
        else if (a == "--index") { o.index = v; ++i; }
        else if (a == "--seed") { o.seed = static_cast<uint64_t>(std::atoll(v)); ++i; }
        else if (a == "--blocks") { o.blocks = parse_list(v); ++i; }
        else if (a == "--out-offset") { o.out_offset = std::atoi(v) & 7; ++i; }
        else if (a == "--skip-products") { o.skip_products = true; }
        else {
            std::fprintf(stderr,
                         "usage: %s [--threads 1,4,8,14] [--rows N] [--cols N] [--nnz N] [--k 1,30,60,128] "
                         "[--reps N] [--arma-reps N] [--index u64|i32] [--seed N] [--blocks 8,64] "
                         "[--out-offset N] [--skip-products]\n",
                         argv[0]);
            std::exit(a == "--help" ? 0 : 2);
        }
    }
    if (o.arma_reps < 0) o.arma_reps = o.reps;
    return o;
}

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

template <class F>
double best_of(int reps, F&& f) {
    double best = INFINITY;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        f();
        best = std::min(best, seconds_since(t0));
    }
    return best;
}

ExecutionPolicy threads_policy(int n) {
    ExecutionPolicy pol;
    pol.n_threads = n;
    return pol;
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double uniform01(uint64_t& state) { return static_cast<double>(splitmix64(state) >> 11) * 0x1.0p-53; }

// Uniformly random CSC matrix with about nnz entries (per-column geometric skips,
// a deterministic stream per column).
arma::sp_mat random_csc(long long rows, long long cols, long long nnz, uint64_t seed, int n_threads) {
    const double density = std::min(1.0, static_cast<double>(nnz) / (static_cast<double>(rows) * cols));
    const double log_q = std::log1p(-density);
    const ExecutionPolicy pol = threads_policy(n_threads);
    arma::uvec colptr(static_cast<arma::uword>(cols) + 1, arma::fill::zeros);

    const auto walk = [&](long long j, auto&& emit) {
        uint64_t state = seed * 0x100000001B3ULL + static_cast<uint64_t>(j);
        double r = std::floor(std::log(1.0 - uniform01(state)) / log_q);
        while (r < static_cast<double>(rows)) {
            emit(static_cast<arma::uword>(r), uniform01(state) + 0.25);
            r += 1.0 + std::floor(std::log(1.0 - uniform01(state)) / log_q);
        }
    };
    actionet::parallel_for_safe(0, cols, pol, Schedule::Dynamic(64), [&](std::ptrdiff_t j) {
        arma::uword count = 0;
        walk(j, [&](arma::uword, double) { ++count; });
        colptr[static_cast<arma::uword>(j) + 1] = count;
    });
    for (arma::uword j = 0; j < static_cast<arma::uword>(cols); ++j) colptr[j + 1] += colptr[j];
    arma::uvec rowind(colptr[static_cast<arma::uword>(cols)], arma::fill::none);
    arma::vec values(rowind.n_elem, arma::fill::none);
    actionet::parallel_for_safe(0, cols, pol, Schedule::Dynamic(64), [&](std::ptrdiff_t j) {
        arma::uword p = colptr[static_cast<arma::uword>(j)];
        walk(j, [&](arma::uword r, double v) {
            rowind[p] = r;
            values[p] = v;
            ++p;
        });
    });
    return arma::sp_mat(rowind, colptr, values, static_cast<arma::uword>(rows), static_cast<arma::uword>(cols),
                        /*check_for_zeros=*/false);
}

arma::mat random_dense(arma::uword rows, arma::uword cols, uint64_t seed) {
    arma::mat X(rows, cols, arma::fill::none);
    uint64_t state = seed;
    for (arma::uword i = 0; i < X.n_elem; ++i) X[i] = 2.0 * uniform01(state) - 1.0;
    return X;
}

// STREAM triad a = b + s c over arrays far larger than the caches; GB/s counts 24 bytes per element.
double stream_triad(int n_threads, int reps) {
    const int64_t n = int64_t(1) << 26;
    constexpr int64_t kBlock = int64_t(1) << 16;
    const int64_t n_blocks = n / kBlock;
    const ExecutionPolicy pol = threads_policy(n_threads);
    std::unique_ptr<double[]> a(new double[n]), b(new double[n]), c(new double[n]);
    actionet::parallel_for_safe(0, n_blocks, pol, Schedule::Static(), [&](std::ptrdiff_t blk) {
        for (int64_t i = blk * kBlock; i < (blk + 1) * kBlock; ++i) {
            a[i] = 0.0;
            b[i] = 1.0;
            c[i] = 2.0;
        }
    });
    const double s = 3.0;
    const double t = best_of(std::max(reps, 5), [&] {
        actionet::parallel_for_safe(0, n_blocks, pol, Schedule::Static(), [&](std::ptrdiff_t blk) {
            double* ap = a.get();
            const double* bp = b.get();
            const double* cp = c.get();
            for (int64_t i = blk * kBlock; i < (blk + 1) * kBlock; ++i) ap[i] = bp[i] + s * cp[i];
        });
    });
    return 24.0 * static_cast<double>(n) / t / 1e9;
}

struct Op {
    const char* name;
    bool csr;
    bool transpose;
};

const Op kOps[] = {{"CSR_AX", true, false}, {"CSR_ATX", true, true}, {"CSC_AX", false, false}, {"CSC_ATX", false, true}};

bool bitwise(const arma::mat& a, const arma::mat& b) {
    return a.n_rows == b.n_rows && a.n_cols == b.n_cols &&
           std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0;
}

// Rows [q0, q1) of a CSR matrix as a block: its own indptr from 0; indices and values alias A's.
template <class I>
struct RowBlock {
    std::vector<I> indptr;
    SparseView view;
    int64_t q0 = 0;
};

template <class I>
std::vector<RowBlock<I>> row_blocks(const SparseView& A, int n_blocks) {
    const I* indptr = static_cast<const I*>(A.indptr);
    std::vector<RowBlock<I>> blocks(static_cast<size_t>(n_blocks));
    for (int b = 0; b < n_blocks; ++b) {
        RowBlock<I>& blk = blocks[static_cast<size_t>(b)];
        const int64_t q0 = A.rows * b / n_blocks;
        const int64_t q1 = A.rows * (b + 1) / n_blocks;
        const I base = indptr[q0];
        for (int64_t q = q0; q <= q1; ++q) blk.indptr.push_back(static_cast<I>(indptr[q] - base));
        blk.q0 = q0;
        blk.view = A;
        blk.view.rows = q1 - q0;
        blk.view.nnz = static_cast<int64_t>(blk.indptr.back());
        blk.view.indptr = blk.indptr.data();
        blk.view.indices = static_cast<const I*>(A.indices) + base;
        blk.view.values = static_cast<const double*>(A.values) + base;
    }
    return blocks;
}

// CSR A^T X: one spmm_t call against n_blocks equal blocks of rows added into a row-major output.
template <class I>
void bench_blocks(const SparseView& csr, const Options& opt, int n_blocks) {
    const std::vector<RowBlock<I>> blocks = row_blocks<I>(csr, n_blocks);
    for (const int k : opt.k) {
        const auto ku = static_cast<arma::uword>(k);
        const arma::mat X = random_dense(static_cast<arma::uword>(csr.rows), ku, opt.seed + 20 + ku);
        for (const int t : opt.threads) {
            const ExecutionPolicy pol = threads_policy(t);
            arma::mat whole, Y;
            const double whole_s = best_of(opt.reps, [&] { actionet::kernels::spmm_t(csr, X, whole, pol); });
            // k x n by row, from out_offset doubles after a cache line boundary.
            const size_t n_out = static_cast<size_t>(k) * static_cast<size_t>(csr.cols);
            std::vector<double> storage(n_out + 16);
            const size_t to_line = (64 - reinterpret_cast<std::uintptr_t>(storage.data()) % 64) % 64 / sizeof(double);
            double* const yt = storage.data() + to_line + opt.out_offset;
            double blocks_s = INFINITY;
            const double total_s = best_of(opt.reps, [&] {
                const auto t0 = Clock::now();
                const actionet::kernels::PackedRows xt = actionet::kernels::pack_rows(actionet::view_of(X), pol);
                std::fill(yt, yt + n_out, 0.0);
                for (const RowBlock<I>& blk : blocks) {
                    actionet::kernels::spmm_block(blk.view, xt.data() + blk.q0 * k, k, true, {yt, k, 1}, pol);
                }
                blocks_s = std::min(blocks_s, seconds_since(t0));
                Y = arma::mat(yt, ku, static_cast<arma::uword>(csr.cols), false, true).t();
            });
            std::printf("%-8s %4d %7d %7d %9.4f %9.4f %9.4f %7.2f %5s\n", "CSR_ATX", k, t, n_blocks, whole_s, blocks_s,
                        total_s, total_s / whole_s, bitwise(Y, whole) ? "yes" : "no");
            std::fflush(stdout);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    const int max_threads = *std::max_element(opt.threads.begin(), opt.threads.end());

    std::printf("# bench_sparse_kernels rows=%lld cols=%lld nnz~%lld index=%s reps=%d arma_reps=%d max_threads=%u\n",
                opt.rows, opt.cols, opt.nnz, opt.index.c_str(), opt.reps, opt.arma_reps, actionet::get_max_threads());
    const auto t_gen = Clock::now();
    const arma::sp_mat A = random_csc(opt.rows, opt.cols, opt.nnz, opt.seed, max_threads);
    const arma::sp_mat At = A.t();
    std::printf("# generated nnz=%llu in %.1f s\n", static_cast<unsigned long long>(A.n_nonzero), seconds_since(t_gen));

    SparseView csc = actionet::view_of(A);
    SparseView csr = actionet::view_of(At);
    csr.fmt = SparseFormat::CSR;
    csr.rows = csc.rows;
    csr.cols = csc.cols;

    std::vector<int32_t> csc_ptr32, csc_idx32, csr_ptr32, csr_idx32;
    size_t index_bytes = sizeof(arma::uword);
    if (opt.index == "i32") {
        const auto narrow = [](const arma::uword* p, size_t n, std::vector<int32_t>& out) {
            out.resize(n);
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(p[i]);
        };
        narrow(A.col_ptrs, A.n_cols + 1, csc_ptr32);
        narrow(A.row_indices, A.n_nonzero, csc_idx32);
        narrow(At.col_ptrs, At.n_cols + 1, csr_ptr32);
        narrow(At.row_indices, At.n_nonzero, csr_idx32);
        csc = actionet::sparse_view(SparseFormat::CSC, csc.rows, csc.cols, csc.nnz, csc_ptr32.data(), csc_idx32.data(),
                                    A.values, true);
        csr = actionet::sparse_view(SparseFormat::CSR, csr.rows, csr.cols, csr.nnz, csr_ptr32.data(), csr_idx32.data(),
                                    At.values, true);
        index_bytes = sizeof(int32_t);
    }

    std::map<int, double> stream;
    for (const int t : opt.threads) {
        stream[t] = stream_triad(t, opt.reps);
        std::printf("# STREAM triad threads=%d: %.1f GB/s\n", t, stream[t]);
    }
    std::fflush(stdout);

    if (!opt.skip_products) {
        std::printf("%-8s %4s %7s %9s %8s %8s %9s %8s %8s %7s\n", "op", "k", "threads", "time_s", "GB/s", "%STREAM",
                    "arma_s", "speedup", "eff", "T0");
    }
    for (const int k : opt.k) {
        if (opt.skip_products) break;
        const auto ku = static_cast<arma::uword>(k);
        const arma::mat X_cols = random_dense(A.n_cols, ku, opt.seed + 10 + ku);
        const arma::mat X_rows = random_dense(A.n_rows, ku, opt.seed + 20 + ku);
        for (const Op& op : kOps) {
            const arma::mat& X = op.transpose ? X_rows : X_cols;
            const SparseView& V = op.csr ? csr : csc;
            const arma::uword n_out = op.transpose ? A.n_cols : A.n_rows;
            const double bytes = static_cast<double>(A.n_nonzero) * (index_bytes + sizeof(double)) +
                                 static_cast<double>(V.outer() + 1) * index_bytes +
                                 static_cast<double>(X.n_elem + n_out * ku) * sizeof(double);

            const auto armadillo = [&](arma::mat& R) {
                if (op.csr) {
                    R = op.transpose ? arma::mat(At * X) : arma::mat(At.t() * X);
                } else {
                    R = op.transpose ? arma::mat(A.t() * X) : arma::mat(A * X);
                }
            };
            const bool arma_threaded = (k == 1) && (op.csr != op.transpose);
            const int arma_reps = (k == 1 && opt.arma_reps > 0) ? std::max(opt.reps, opt.arma_reps) : opt.arma_reps;
            arma::mat R;
            double arma_serial = NAN;
            if (!arma_threaded && arma_reps > 0) {
                omp_set_num_threads(max_threads);
                arma_serial = best_of(arma_reps, [&] { armadillo(R); });
            }

            for (const int t : opt.threads) {
                double arma_t = arma_serial;
                if (arma_threaded && arma_reps > 0) {
                    omp_set_num_threads(t);
                    arma_t = best_of(arma_reps, [&] { armadillo(R); });
                    omp_set_num_threads(max_threads);
                }
                arma::mat Y;
                const ExecutionPolicy pol = threads_policy(t);
                const double time = best_of(opt.reps, [&] {
                    if (op.transpose) {
                        actionet::kernels::spmm_t(V, X, Y, pol);
                    } else {
                        actionet::kernels::spmm(V, X, Y, pol);
                    }
                });
                const double gbs = bytes / time / 1e9;
                const double speedup = arma_t / time;
                std::printf("%-8s %4d %7d %9.4f %8.1f %7.0f%% %9.3f %8.2f %8.2f %7s\n", op.name, k, t, time, gbs,
                            100.0 * gbs / stream[t], arma_t, speedup, speedup / t,
                            R.is_empty() ? "-" : bitwise(Y, R) ? "yes" : "no");
                std::fflush(stdout);
            }
        }
    }

    if (!opt.blocks.empty()) {
        std::printf("# blocks: CSR A^T X, one spmm_t call against equal blocks of rows through spmm_block "
                    "(out-offset %d)\n",
                    opt.out_offset);
        std::printf("%-8s %4s %7s %7s %9s %9s %9s %7s %5s\n", "op", "k", "threads", "blocks", "whole_s", "blocks_s",
                    "total_s", "ratio", "T0");
        for (const int n_blocks : opt.blocks) {
            if (n_blocks < 1 || n_blocks > csr.rows) continue;
            if (opt.index == "i32") {
                bench_blocks<int32_t>(csr, opt, n_blocks);
            } else {
                bench_blocks<arma::uword>(csr, opt, n_blocks);
            }
        }
    }
    return 0;
}
