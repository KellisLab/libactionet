// Lanczos block size: truncated SVDs of a sparse matrix in an .h5ad file, for a list of block sizes.
//
// The peak resident memory is that of the process since the solve began (Linux:
// /proc/self/clear_refs; elsewhere peak_rss_mb is -1).  For timings to report, run one
// configuration per process and alternate them; the lists are for a first look.
//
// --storage memory    the matrix in memory in the format of the file (CSR or CSC), with int32
//                     indices and the value type of the file: SparseMatrixOperator
//           streamed  the backed operator, which reads the file on every pass
//           resident  the backed operator, which keeps the matrix after its first pass
//
// Prints one JSON object per solve:
//   wall_s, product_s    the solve, and the part of it inside the products
//   products, columns    products with A or A' (each a pass over a backed file), and the vectors
//                        multiplied (SVDDiagnostics::n_matvec)
//   restarts, converged
//   peak_rss_mb          peak of the process during the solve; rss_before_mb: before it
//   max_residual         largest ||A v - s u|| or ||A' u - s v|| over the triplets, relative to s_1
//   sigma_error          with --reference: largest relative error of a singular value; worst: which
// --reference is a text file of singular values, largest first (tests/benchmark_backed_resident.py
// `reference` of actionet-python writes one from ARPACK).
//
// Usage: bench_lanczos_block_size FILE [--group /X] [--storage memory|streamed|resident]
//        [--block-size 1,4,8,16,24] [--threads 0,...] [--k 30] [--seed 0] [--work 0] [--reps 1]
//        [--chunk-size 8192] [--reference sigma.txt]

#include "decomposition/svd_lanczos.hpp"
#include "io/backed_h5ad/backed_sparse_matrix_operator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using actionet::BackedSparseMatrixOperator;
using actionet::MatrixOperator;
using actionet::SparseView;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

struct Options {
    std::string file;
    std::string group = "/X";
    std::string storage = "memory";
    std::string reference;
    std::vector<int> block_sizes = {actionet::LanczosOptions{}.block_size};
    std::vector<int> threads = {0};
    int k = 30;
    int seed = 0;
    int work = 0;
    int reps = 1;
    int chunk_size = 8192;
};

std::vector<int> parse_list(const std::string& s) {
    std::vector<int> out;
    std::istringstream in(s);
    for (std::string item; std::getline(in, item, ',');) out.push_back(std::atoi(item.c_str()));
    return out;
}

[[noreturn]] void usage(const char* program, int status) {
    std::fprintf(stderr,
                 "usage: %s FILE [--group /X] [--storage memory|streamed|resident] [--block-size N,...]\n"
                 "       [--threads N,...] [--k N] [--seed N] [--work N] [--reps N] [--chunk-size N]\n"
                 "       [--reference sigma.txt]\n",
                 program);
    std::exit(status);
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help") usage(argv[0], 0);
        if (a.rfind("--", 0) != 0) {
            if (!o.file.empty()) usage(argv[0], 2);
            o.file = a;
            continue;
        }
        if (i + 1 >= argc) usage(argv[0], 2);
        const char* v = argv[++i];
        if (a == "--group") o.group = v;
        else if (a == "--storage") o.storage = v;
        else if (a == "--reference") o.reference = v;
        else if (a == "--block-size") o.block_sizes = parse_list(v);
        else if (a == "--threads") o.threads = parse_list(v);
        else if (a == "--k") o.k = std::atoi(v);
        else if (a == "--seed") o.seed = std::atoi(v);
        else if (a == "--work") o.work = std::atoi(v);
        else if (a == "--reps") o.reps = std::atoi(v);
        else if (a == "--chunk-size") o.chunk_size = std::atoi(v);
        else usage(argv[0], 2);
    }
    const bool storage_known = o.storage == "memory" || o.storage == "streamed" || o.storage == "resident";
    if (o.file.empty() || o.block_sizes.empty() || o.threads.empty() || !storage_known) usage(argv[0], 2);
    return o;
}

// A field of /proc/self/status in MB, or -1.
double status_mb(const char* field) {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind(field, 0) == 0) return std::atof(line.c_str() + std::strlen(field)) / 1024.0;
    }
    return -1.0;
}

// The peak starts again from the current resident memory. False where the system cannot do it.
bool reset_peak_rss() {
    std::ofstream clear("/proc/self/clear_refs");
    clear << "5";
    clear.flush();
    return static_cast<bool>(clear);
}

// Forwards to another operator, and counts and times its products.
class CountingOperator final : public MatrixOperator {
public:
    explicit CountingOperator(const MatrixOperator& op) : op_(op) {}

    arma::uword rows() const override { return op_.rows(); }
    arma::uword cols() const override { return op_.cols(); }
    bool normal_matmat_is_fused() const override { return op_.normal_matmat_is_fused(); }
    bool reads_storage_per_pass() const override { return op_.reads_storage_per_pass(); }
    bool products_use_blas() const override { return op_.products_use_blas(); }
    actionet::ExecutionPolicy execution_policy() const override { return op_.execution_policy(); }

    void matmat(const arma::mat& X, arma::mat& Y) const override {
        const auto t0 = Clock::now();
        op_.matmat(X, Y);
        count(t0);
    }
    void rmatmat(const arma::mat& X, arma::mat& Y) const override {
        const auto t0 = Clock::now();
        op_.rmatmat(X, Y);
        count(t0);
    }

    mutable int products = 0;
    mutable double seconds = 0.0;

private:
    void count(Clock::time_point t0) const {
        ++products;
        seconds += seconds_since(t0);
    }

    const MatrixOperator& op_;
};

// The matrix of a backed operator as one compressed matrix in memory.
struct MemoryMatrix {
    std::vector<std::int32_t> indptr;
    std::unique_ptr<std::int32_t[]> indices;
    std::unique_ptr<double[]> f64;
    std::unique_ptr<float[]> f32;
    SparseView view;
};

MemoryMatrix load(const BackedSparseMatrixOperator& op) {
    const std::uint64_t nnz = op.blocks().empty() ? 0 : op.blocks().back().nnz_end;
    if (nnz > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::runtime_error("--storage memory holds the offsets as int32: too many stored values");
    }
    MemoryMatrix m;
    m.indices.reset(new std::int32_t[nnz]);
    m.indptr.push_back(0);
    const bool csr = op.isCSR();
    op.for_each_block([&](const actionet::backed::DecodedBlock& block) {
        const SparseView& v = block.view();
        if (v.index_t != actionet::DType::I32) throw std::runtime_error("--storage memory needs int32 indices");
        const auto at = static_cast<std::size_t>(m.indptr.back());
        const auto n = static_cast<std::size_t>(v.nnz);
        const auto* ptr = static_cast<const std::int32_t*>(v.indptr);
        std::copy_n(static_cast<const std::int32_t*>(v.indices), n, m.indices.get() + at);
        if (v.value_t == actionet::DType::F32) {
            if (!m.f32) m.f32.reset(new float[nnz]);
            std::copy_n(static_cast<const float*>(v.values), n, m.f32.get() + at);
        } else {
            if (!m.f64) m.f64.reset(new double[nnz]);
            std::copy_n(static_cast<const double*>(v.values), n, m.f64.get() + at);
        }
        for (std::int64_t q = 1; q <= v.outer(); ++q) m.indptr.push_back(static_cast<std::int32_t>(at) + ptr[q]);
    });
    const auto fmt = csr ? actionet::SparseFormat::CSR : actionet::SparseFormat::CSC;
    const auto rows = static_cast<std::int64_t>(op.rows()), cols = static_cast<std::int64_t>(op.cols());
    const auto stored = static_cast<std::int64_t>(m.indptr.back());
    const std::int32_t* ptr = m.indptr.data();
    const std::int32_t* idx = m.indices.get();
    m.view = m.f32 ? actionet::sparse_view(fmt, rows, cols, stored, ptr, idx, m.f32.get(), true)
                   : actionet::sparse_view(fmt, rows, cols, stored, ptr, idx, m.f64.get(), true);
    return m;
}

double max_residual(const MatrixOperator& A, const actionet::SVDResult& r) {
    arma::mat AV, AtU;
    A.matmat(r.V, AV);
    A.rmatmat(r.U, AtU);
    double worst = 0.0;
    for (arma::uword i = 0; i < r.sigma.n_elem; ++i) {
        worst = std::max(worst, arma::norm(AV.col(i) - r.sigma(i) * r.U.col(i)));
        worst = std::max(worst, arma::norm(AtU.col(i) - r.sigma(i) * r.V.col(i)));
    }
    return worst / r.sigma(0);
}

int run(const Options& opt) {
    std::vector<double> reference;
    if (!opt.reference.empty()) {
        std::ifstream in(opt.reference);
        for (double s; in >> s;) reference.push_back(s);
        if (reference.size() < static_cast<std::size_t>(opt.k)) {
            throw std::runtime_error("--reference holds fewer than k singular values");
        }
    }

    actionet::LanczosOptions lanczos;
    lanczos.k = opt.k;
    lanczos.seed = static_cast<std::uint64_t>(opt.seed);
    lanczos.work = opt.work;

    const auto open = [&](std::size_t budget, int threads) {
        return std::make_unique<BackedSparseMatrixOperator>(
            opt.file, opt.group, static_cast<arma::uword>(opt.chunk_size), std::vector<double>{}, false, 1.0, 0, 0.5,
            threads, budget);
    };
    const bool in_memory = opt.storage == "memory";
    const std::size_t budget = opt.storage == "resident" ? std::numeric_limits<std::size_t>::max() : 0;
    MemoryMatrix matrix;
    if (in_memory) matrix = load(*open(0, 0));

    const auto solve = [&](int block_size, int threads, int rep) {
        lanczos.block_size = block_size;
        actionet::ExecutionPolicy policy;
        policy.n_threads = threads;
        const double before = status_mb("VmRSS:");
        const bool peak_known = reset_peak_rss();
        const auto t0 = Clock::now();
        // Opening the file is part of a backed solve, as in run_svd.
        std::unique_ptr<MatrixOperator> op;
        bool csr = false;
        if (in_memory) {
            op = std::make_unique<actionet::SparseMatrixOperator>(matrix.view, policy);
            csr = matrix.view.fmt == actionet::SparseFormat::CSR;
        } else {
            auto backed = open(budget, threads);
            csr = backed->isCSR();
            op = std::move(backed);
        }
        const CountingOperator counted(*op);
        const actionet::SVDResult r = actionet::svdLanczos(counted, lanczos);
        const double wall = seconds_since(t0);
        const double peak = peak_known ? status_mb("VmHWM:") : -1.0;

        std::printf("{\"file\": \"%s\", \"format\": \"%s\", \"storage\": \"%s\", \"block_size\": %d, \"threads\": %d, "
                    "\"k\": %d, \"seed\": %d, \"work\": %d, \"rep\": %d, \"wall_s\": %.4f, \"product_s\": %.4f, "
                    "\"products\": %d, \"columns\": %lld, \"restarts\": %d, \"converged\": %s, "
                    "\"rss_before_mb\": %.1f, \"peak_rss_mb\": %.1f, \"max_residual\": %.3e",
                    opt.file.substr(opt.file.find_last_of('/') + 1).c_str(), csr ? "csr" : "csc", opt.storage.c_str(),
                    block_size, threads, opt.k, opt.seed, opt.work, rep, wall, counted.seconds, counted.products,
                    static_cast<long long>(r.diagnostics.n_matvec), r.diagnostics.n_restarts,
                    r.diagnostics.converged ? "true" : "false", before, peak, max_residual(*op, r));
        if (!reference.empty()) {
            double error = 0.0;
            arma::uword worst = 0;
            for (arma::uword i = 0; i < r.sigma.n_elem; ++i) {
                const double e = std::abs(r.sigma(i) - reference[i]) / reference[i];
                if (e > error) {
                    error = e;
                    worst = i;
                }
            }
            std::printf(", \"sigma_error\": %.3e, \"worst\": %d", error, static_cast<int>(worst) + 1);
        }
        std::printf("}\n");
        std::fflush(stdout);
    };
    for (const int threads : opt.threads) {
        for (int rep = 0; rep < opt.reps; ++rep) {
            for (const int block_size : opt.block_sizes) solve(block_size, threads, rep);
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bench_lanczos_block_size: %s\n", e.what());
        return 1;
    }
}
