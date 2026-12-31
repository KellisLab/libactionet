// The resident store of the backed sparse operator
// (io/backed_h5ad/backed_sparse_matrix_operator.hpp, "Resident mode"): the
// budget boundary, the fill, later passes that read nothing, results that are
// bitwise those of streaming, patterns kept before values, partial stores
// after a pass that ended early, close() and moves, requests that are not
// planned blocks, and an allocation that fails while the store is filled.
// Also the fused normal product ("Fused normal product"): its bits, and the
// rule by which an operator fuses (CSR, rows >= columns, fuse_normal), which
// must not depend on the store.  And the row statistics, against the in-memory
// kernels, and the statistics of a filter, against a plain loop.
//
// All of it runs twice: without and with read-ahead ("Prefetch"), which must not change what a
// pass hands out, reads, keeps or counts.

#include "decomposition/svd_halko.hpp"
#include "io/backed_h5ad/backed_dense_matrix_operator.hpp"
#include "io/backed_h5ad/backed_sparse_matrix_operator.hpp"
#include "io/backed_h5ad/create_backed_operator.hpp"
#include "io/h5_guard.hpp"

#include "core/parallel.hpp"
#include "core/views.hpp"
#include "kernels/sparse_kernels.hpp"

#include "h5_fixtures.hpp"

#include <hdf5.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// ---- aligned allocations that fail on request -----------------------------------
//
// The block buffers of the operator are the aligned allocations of this program
// (BlockBuffer, decoded_block.hpp).  Replacing the aligned operator new lets a test
// make the n-th of them fail, once.

namespace alloc_fault {
// -1: off.  n >= 0: the aligned allocation after n more fails, and the fault is off again.
std::atomic<long> countdown{-1};
std::atomic<long> fired{0};
} // namespace alloc_fault

void* operator new(std::size_t size, std::align_val_t alignment) {
    const long left = alloc_fault::countdown.load();
    if (left >= 0) {
        alloc_fault::countdown.store(left - 1);
        if (left == 0) {
            ++alloc_fault::fired;
            throw std::bad_alloc();
        }
    }
    const auto align = static_cast<std::size_t>(alignment);
    // aligned_alloc takes a multiple of the alignment.
    const std::size_t bytes = std::max<std::size_t>(1, (size + align - 1) / align) * align;
    void* p = std::aligned_alloc(align, bytes);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

namespace {

using actionet::DType;
using actionet::backed::Block;
using actionet::backed::BlockContent;
using actionet::backed::DecodedBlock;
using Sparse = actionet::BackedSparseMatrixOperator;

constexpr std::size_t kKeep = std::numeric_limits<std::size_t>::max();

// The prefetch option of the operators that open() makes; they read every block ahead.
bool g_prefetch = false;

std::uint64_t sections() { return actionet::h5::guard_counters().guarded_sections; }

// ---- fixture ------------------------------------------------------------------------

constexpr std::size_t kRows = 37;
constexpr std::size_t kCols = 29;

// The matrix of every group: small positive integers, rows 5, 6 and 20 and column 3 empty.
const arma::mat& fixture() {
    static const arma::mat dense = [] {
        arma::mat m(kRows, kCols, arma::fill::zeros);
        std::uint64_t state = 20261229;
        for (std::size_t r = 0; r < kRows; ++r) {
            for (std::size_t c = 0; c < kCols; ++c) {
                state = state * 6364136223846793005ULL + 1442695040888963407ULL;
                const bool empty = r == 5 || r == 6 || r == 20 || c == 3;
                if (!empty && (state >> 33) % 10 < 3) m(r, c) = static_cast<double>(2 + (state >> 40) % 11);
            }
        }
        return m;
    }();
    return dense;
}

// `messy`: every slice stored in decreasing index order, and its first entry (of value v)
// split into the duplicates v - 1 and 1.
Compressed<double> compress(bool csr, bool messy) {
    const arma::mat& dense = fixture();
    Compressed<double> out;
    const std::size_t major = csr ? kRows : kCols;
    const std::size_t minor = csr ? kCols : kRows;
    out.indptr.push_back(0);
    for (std::size_t a = 0; a < major; ++a) {
        std::vector<std::pair<long long, double>> slice;
        for (std::size_t b = 0; b < minor; ++b) {
            const double value = csr ? dense(a, b) : dense(b, a);
            if (value != 0.0) slice.emplace_back(static_cast<long long>(b), value);
        }
        if (messy && !slice.empty()) {
            const auto first = slice.front();
            slice.front().second = first.second - 1.0;
            slice.emplace_back(first.first, 1.0);
            std::reverse(slice.begin(), slice.end());
        }
        for (const auto& [index, value] : slice) {
            out.indices.push_back(index);
            out.data.push_back(value);
        }
        out.indptr.push_back(static_cast<long long>(out.data.size()));
    }
    return out;
}

// Row of the CSR fixture that holds the index out of range of "/bad".
constexpr std::size_t kBadRow = 17;

void write_fixture(const std::string& path) {
    const hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    require(file >= 0, "failed to create the fixture file");
    const Compressed<double> csr = compress(true, false);
    const Compressed<double> csc = compress(false, false);
    // Both arrays decoded in the buffers of the read.
    write_sparse(file, "/csr", true, kRows, kCols, csr);
    // float32 values stay float32 without a transform; int64 indices are converted.
    SparseLayout float_values;
    float_values.data_type = H5T_IEEE_F32LE;
    float_values.indices_type = H5T_STD_I64LE;
    write_sparse(file, "/csc", false, kRows, kCols, csc, float_values);
    // Neither array is decoded in place.
    SparseLayout narrow;
    narrow.data_type = H5T_STD_I16LE;
    narrow.indices_type = H5T_STD_U16LE;
    write_sparse(file, "/csr_int16", true, kRows, kCols, csr, narrow);
    write_sparse(file, "/messy", true, kRows, kCols, compress(true, true));
    write_sparse(file, "/messy_csc", false, kRows, kCols, compress(false, true));
    // Other shapes, for the rule of the fused pass.  The transpose (29 x 37, fewer rows than
    // columns): its CSR arrays are the CSC arrays of the fixture, and the reverse.  And the
    // fixture with 8 more empty columns (37 x 37).
    write_sparse(file, "/wide", true, kCols, kRows, csc);
    write_sparse(file, "/wide_csc", false, kCols, kRows, csr);
    write_sparse(file, "/square", true, kRows, kRows, csr);
    Compressed<double> bad = csr;
    require(csr.indptr[kBadRow + 1] > csr.indptr[kBadRow], "the fixture row of the bad index is empty");
    bad.indices[static_cast<std::size_t>(csr.indptr[kBadRow])] = static_cast<long long>(kCols);
    write_sparse(file, "/bad", true, kRows, kCols, bad);
    {
        const hsize_t dims[2] = {kRows, kCols};
        const hid_t space = H5Screate_simple(2, dims, nullptr);
        const hid_t dataset = H5Dcreate2(file, "/dense", H5T_IEEE_F64LE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        const arma::mat row_major = fixture().t();
        require(dataset >= 0 && H5Dwrite(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, row_major.memptr()) >= 0,
                "failed to write the dense matrix");
        write_string_attr(dataset, "encoding-type", "array");
        write_string_attr(dataset, "encoding-version", "0.2.0");
        H5Dclose(dataset);
        H5Sclose(space);
    }
    H5Fclose(file);
}

// ---- helpers ------------------------------------------------------------------------

struct Matrix {
    const char* group;
    std::uint64_t value_bytes;  // decoded value width without a transform
};
const Matrix kMatrices[] = {{"/csr", 8}, {"/csc", 4}, {"/csr_int16", 8}, {"/messy", 8}, {"/messy_csc", 8}};
const arma::uword kChunks[] = {1, 5, 1000};

// What a full store holds, from the plan alone: per block its offsets, and at least one
// index and value.  The fixture decodes to int32 indices.
std::uint64_t expected_decoded_bytes(const Sparse& op, std::uint64_t value_bytes) {
    std::uint64_t total = 0;
    for (const Block& block : op.blocks()) {
        const std::uint64_t entries = std::max<std::uint64_t>(block.nnz(), 1);
        total += (block.slices() + 1) * 4 + entries * (4 + value_bytes);
    }
    return total;
}

std::uint64_t expected_pattern_bytes(const Sparse& op) {
    std::uint64_t total = 0;
    for (const Block& block : op.blocks()) {
        total += (block.slices() + 1) * 4 + std::max<std::uint64_t>(block.nnz(), 1) * 4;
    }
    return total;
}

// Dense copy of what a pass hands to its visitor; checks the order and the coverage.
arma::mat collect(const Sparse& op, BlockContent content, const std::function<void(std::size_t)>& after_block = {}) {
    arma::mat dense(kRows, kCols, arma::fill::zeros);
    std::uint64_t next_outer = 0;
    std::size_t visited = 0;
    op.for_each_block(
        [&](const DecodedBlock& block) {
            const bool values = content == BlockContent::Values;
            const actionet::SparseView view = values ? block.view() : block.pattern();
            require(block.valid() && block.outer_begin() == next_outer && visited < op.blocks().size() &&
                        block.outer_end() == op.blocks()[visited].outer_end,
                    "a pass did not hand out the planned blocks in order, each once");
            require(!values || block.has_values(), "a pass with values handed out a pattern");
            actionet::backed::visit_typed(view, [&](const auto* indptr, const auto* indices, const auto* data) {
                for (std::int64_t o = 0; o < view.outer(); ++o) {
                    for (auto p = indptr[o]; p < indptr[o + 1]; ++p) {
                        const auto outer = static_cast<arma::uword>(block.outer_begin()) + static_cast<arma::uword>(o);
                        const auto inner = static_cast<arma::uword>(indices[p]);
                        double& cell = op.isCSR() ? dense(outer, inner) : dense(inner, outer);
                        require(cell == 0.0, "a decoded block has a duplicate entry");
                        cell = values ? static_cast<double>(data[p]) : 1.0;
                    }
                }
            });
            next_outer = block.outer_end();
            ++visited;
            if (after_block) after_block(visited);
        },
        content);
    require(visited == op.blocks().size() && next_outer == (op.isCSR() ? kRows : kCols),
            "a pass did not cover the matrix");
    return dense;
}

struct Results {
    arma::mat forward, transpose, indicator, take_dense, take_rows;
    arma::mat take_sparse;
    arma::vec sum, sum_sq, count;
};

Results all_results(const Sparse& op) {
    static const arma::mat x_cols = [] {
        arma::arma_rng::set_seed(7);
        return arma::mat(arma::randn<arma::mat>(kCols, 3));
    }();
    static const arma::mat x_rows = arma::randn<arma::mat>(kRows, 9);
    Results r;
    op.matmat(x_cols, r.forward);
    op.rmatmat(x_rows, r.transpose);
    arma::imat labels(kRows, 2);
    for (std::size_t i = 0; i < kRows; ++i) {
        labels(i, 0) = static_cast<arma::sword>(i % 4) - 1;  // -1: unassigned
        labels(i, 1) = static_cast<arma::sword>(i % 3);
    }
    op.rmatmat_indicator(labels, arma::uvec{3, 3}, r.indicator);
    op.rowStats(r.sum, r.sum_sq, r.count);
    const arma::uvec cols = {4, 0, 28, 4, 11};
    const arma::uvec rows = {30, 2, 2, 17, 5};
    r.take_dense = op.takeColumnsDense(cols);
    r.take_rows = op.takeColumnsDense(cols, rows);
    r.take_sparse = arma::mat(op.takeColumnsSparse(cols, rows));
    return r;
}

void require_same(const Results& a, const Results& b, const std::string& what) {
    require(bitwise(a.forward, b.forward), what + ": matmat differs");
    require(bitwise(a.transpose, b.transpose), what + ": rmatmat differs");
    require(bitwise(a.indicator, b.indicator), what + ": rmatmat_indicator differs");
    require(bitwise(a.sum, b.sum) && bitwise(a.sum_sq, b.sum_sq) && bitwise(a.count, b.count),
            what + ": rowStats differs");
    require(bitwise(a.take_dense, b.take_dense) && bitwise(a.take_rows, b.take_rows) &&
                bitwise(a.take_sparse, b.take_sparse),
            what + ": a column take differs");
}

Sparse open(const std::string& path, const char* group, arma::uword chunk, std::size_t budget, bool transform = false,
            int n_threads = 2, bool fuse_normal = actionet::backed::kFuseNormalDefault) {
    std::vector<double> scale;
    if (transform) {
        for (std::size_t r = 0; r < kRows; ++r) scale.push_back(0.5 + 0.125 * static_cast<double>(r % 7));
    }
    Sparse op(path, group, chunk, scale, transform, transform ? 1.4426950408889634 : 1.0, 0, 0.5, n_threads, budget,
              fuse_normal, g_prefetch);
    op.setPrefetchMinBytes(0);
    return op;
}

std::string label(const char* group, arma::uword chunk, bool transform = false) {
    return std::string(group) + ", chunk " + std::to_string(chunk) + (transform ? ", transformed" : "");
}

// ---- the budget ---------------------------------------------------------------------

void check_budget_boundary(const std::string& path) {
    for (const Matrix& m : kMatrices) {
        for (const arma::uword chunk : kChunks) {
            for (const bool transform : {false, true}) {
                const std::string what = label(m.group, chunk, transform);
                const Sparse streaming = open(path, m.group, chunk, 0, transform);
                const std::uint64_t total = streaming.residentDecodedBytes();
                // A transform decodes to float64.
                require(total == expected_decoded_bytes(streaming, transform ? 8 : m.value_bytes),
                        what + ": residentDecodedBytes is not what the plan and the widths give");
                require(!streaming.residentCapable() && streaming.residentBytes() == 0,
                        what + ": an operator without a budget is resident");

                const Sparse exact = open(path, m.group, chunk, static_cast<std::size_t>(total), transform);
                const Sparse below = open(path, m.group, chunk, static_cast<std::size_t>(total - 1), transform);
                const Sparse one = open(path, m.group, chunk, 1, transform);
                const Sparse all = open(path, m.group, chunk, kKeep, transform);
                require(exact.residentCapable(), what + ": a budget of the decoded size does not keep the blocks");
                require(!below.residentCapable(), what + ": a budget one byte short keeps the blocks");
                require(!one.residentCapable() && all.residentCapable(), what + ": budgets of 1 byte and of everything");
                for (const Sparse* op : {&exact, &below, &one, &all}) {
                    require(op->residentDecodedBytes() == total && op->residentBytes() == 0,
                            what + ": the budget changed the decoded size, or blocks are kept before a pass");
                    require(op->blocks().size() == streaming.blocks().size(), what + ": the budget changed the plan");
                }

                // Over budget: nothing is ever kept, and every pass reads.
                const auto before = sections();
                collect(below, BlockContent::Values);
                collect(below, BlockContent::Values);
                const auto profile = below.blockProfile();
                require(below.residentBytes() == 0 && profile.resident_blocks == 0 && profile.blocks_from_store == 0 &&
                            !profile.resident_capable && profile.resident_decoded_bytes == total,
                        what + ": an operator over budget kept blocks");
                if (below.blocks().size() > 1) {
                    require(profile.blocks_read == 2 * below.blocks().size() && sections() > before,
                            what + ": an operator over budget did not read every pass");
                }
            }
        }
    }

    // The factory passes the budget on, and ignores it for a dense matrix.
    {
        const auto sparse = actionet::createBackedOperator(path, "/csr", 5, {}, false, 1.0, 0, 0.5, 1, kKeep);
        const auto* concrete = dynamic_cast<const Sparse*>(sparse.get());
        require(concrete != nullptr && concrete->residentCapable(), "createBackedOperator dropped the budget");
        const auto defaulted = actionet::createBackedOperator(path, "/csr", 5);
        require(!dynamic_cast<const Sparse*>(defaulted.get())->residentCapable(),
                "createBackedOperator keeps blocks by default");
        const auto dense_kept = actionet::createBackedOperator(path, "/dense", 5, {}, false, 1.0, 0, 0.5, 1, kKeep);
        const auto dense = actionet::createBackedOperator(path, "/dense", 5);
        require(dynamic_cast<const actionet::BackedDenseMatrixOperator*>(dense_kept.get()) != nullptr,
                "a dense matrix with a budget is not a dense operator");
        const arma::mat x = arma::randn<arma::mat>(kCols, 4);
        arma::mat a, b;
        dense_kept->matmat(x, a);
        dense->matmat(x, b);
        require(bitwise(a, b), "the budget changed a dense product");
        const auto before = sections();
        dense_kept->matmat(x, a);
        require(sections() > before && bitwise(a, b), "a dense operator with a budget stopped reading");
    }
}

// ---- fill, later passes, the bits of streaming -----------------------------------------

void check_store_fill(const std::string& path) {
    for (const Matrix& m : kMatrices) {
        for (const arma::uword chunk : kChunks) {
            for (const bool transform : {false, true}) {
                const std::string what = label(m.group, chunk, transform);
                const Sparse streaming = open(path, m.group, chunk, 0, transform);
                const arma::mat reference = collect(streaming, BlockContent::Values);
                const Results expected = all_results(streaming);
                if (!transform) {
                    require(arma::approx_equal(reference, fixture(), "absdiff", 0.0), what + ": the streamed values");
                }

                const Sparse op = open(path, m.group, chunk, kKeep, transform);
                const std::size_t n_blocks = op.blocks().size();
                std::size_t with_entries = 0;
                for (const Block& block : op.blocks()) with_entries += block.nnz() > 0 ? 1 : 0;
                const std::uint64_t total = op.residentDecodedBytes();

                // The first pass reads every block once, in one guarded section each, and
                // keeps it: a block more after each visit.
                auto before = sections();
                const arma::mat first = collect(op, BlockContent::Values, [&](std::size_t visited) {
                    require(op.blockProfile().resident_blocks == visited, what + ": a visited block was not kept");
                });
                require(sections() == before + with_entries, what + ": the filling pass is not one section per block");
                require(bitwise(first, reference), what + ": the filling pass differs from streaming");
                auto profile = op.blockProfile();
                require(profile.blocks_loaded == n_blocks && profile.blocks_read == n_blocks &&
                            profile.value_reads == n_blocks && profile.blocks_from_store == 0,
                        what + ": profile of the filling pass");
                require(profile.resident_capable && profile.resident_blocks == n_blocks &&
                            profile.resident_value_blocks == n_blocks,
                        what + ": the store is not complete after one pass");
                // Every buffer was allocated for its block: the bytes held are the bytes
                // that were announced, also for a block that lost duplicates.
                require(op.residentBytes() == total && profile.resident_bytes == total,
                        what + ": the store holds " + std::to_string(op.residentBytes()) + " bytes, announced " +
                            std::to_string(total));
                const bool messy = std::string(m.group).find("messy") != std::string::npos;
                require((profile.blocks_canonicalized > 0) == messy, what + ": canonicalized blocks");

                // Later passes and every product: no HDF5 section, no read, the same bits.
                before = sections();
                std::uint64_t held = 0, decoded = 0;
                op.for_each_block([&](const DecodedBlock& block) {
                    held += block.capacity_bytes();
                    decoded += block.decoded_bytes();
                    require(block.view().canonical, what + ": a kept block is not canonical");
                });
                require(held == total, what + ": the kept blocks do not add up to residentBytes");
                require(messy ? decoded < held : decoded <= held, what + ": decoded bytes of the kept blocks");
                const arma::mat second = collect(op, BlockContent::Values);
                const arma::mat pattern = collect(op, BlockContent::Indices);
                require(bitwise(second, reference), what + ": a pass over the store differs from streaming");
                require(arma::approx_equal(pattern, arma::conv_to<arma::mat>::from(reference != 0.0), "absdiff", 0.0) ||
                            transform || messy,
                        what + ": the pattern of the store");
                op.resetBlockProfile();
                for (int round = 0; round < 2; ++round) require_same(all_results(op), expected, what);
                profile = op.blockProfile();
                // Products, the indicator product, the row statistics and the sparse take of a
                // CSR file come from the store.  The other takes read the file: single
                // slices are not planned blocks (unless every block is one slice).
                require(profile.blocks_from_store >= 2 * 4 * n_blocks, what + ": products did not use the store");
                if (op.isCSR() && !messy) {
                    require(profile.blocks_read == 0, what + ": a product or a sparse take read a kept block again");
                }
                require(op.residentBytes() == total && op.blockProfile().resident_blocks == n_blocks,
                        what + ": the store changed after it was complete");

                // A fresh operator that starts with the products fills the store the same way.
                const Sparse products_first = open(path, m.group, chunk, kKeep, transform);
                require_same(all_results(products_first), expected, what + ", products first");
                require(products_first.residentBytes() == total, what + ": products did not fill the store");
                require(bitwise(collect(products_first, BlockContent::Values), reference),
                        what + ": values after products");
            }
        }
    }
}

// ---- the pattern first, the values later ---------------------------------------------

void check_pattern_then_values(const std::string& path) {
    for (const Matrix& m : kMatrices) {
        for (const arma::uword chunk : kChunks) {
            const std::string what = label(m.group, chunk);
            const Sparse streaming = open(path, m.group, chunk, 0);
            const arma::mat reference = collect(streaming, BlockContent::Values);
            const arma::mat reference_pattern = collect(streaming, BlockContent::Indices);
            const Results expected = all_results(streaming);

            const Sparse op = open(path, m.group, chunk, kKeep);
            const std::size_t n_blocks = op.blocks().size();
            const std::uint64_t total = op.residentDecodedBytes();

            // A pattern pass keeps patterns: no `data` is read, and no values are held.
            require(bitwise(collect(op, BlockContent::Indices), reference_pattern), what + ": first pattern pass");
            auto profile = op.blockProfile();
            require(profile.blocks_read == n_blocks && profile.value_reads == 0 && profile.resident_blocks == n_blocks &&
                        profile.resident_value_blocks == 0,
                    what + ": a pattern pass read values or kept no patterns");
            require(op.residentBytes() == expected_pattern_bytes(op) && op.residentBytes() < total,
                    what + ": bytes of a store of patterns");
            auto before = sections();
            require(bitwise(collect(op, BlockContent::Indices), reference_pattern), what + ": second pattern pass");
            require(sections() == before && op.blockProfile().blocks_read == n_blocks,
                    what + ": a kept pattern was read again for a pattern pass");

            // The first request for values reads the block again and replaces the pattern;
            // stop in the middle to see both kinds side by side.
            const std::size_t half = n_blocks / 2;
            if (half > 0) {
                std::size_t visited = 0;
                try {
                    op.for_each_block([&](const DecodedBlock& block) {
                        require(block.has_values(), what + ": a value request got a pattern");
                        if (++visited == half) throw std::runtime_error("half");
                    });
                } catch (const std::runtime_error& e) {
                    require(std::string(e.what()) == "half", what + ": " + e.what());
                }
                profile = op.blockProfile();
                require(profile.resident_blocks == n_blocks && profile.resident_value_blocks == half &&
                            profile.value_reads == half,
                        what + ": patterns were not replaced one by one");
                // Patterns for all blocks still come from the store, with or without values.
                before = sections();
                require(bitwise(collect(op, BlockContent::Indices), reference_pattern), what + ": mixed pattern pass");
                require(sections() == before, what + ": a mixed store read for a pattern pass");
            }
            require(bitwise(collect(op, BlockContent::Values), reference), what + ": values after patterns");
            profile = op.blockProfile();
            require(profile.value_reads == n_blocks && profile.blocks_read == 2 * n_blocks &&
                        profile.resident_value_blocks == n_blocks && op.residentBytes() == total,
                    what + ": the store after the values replaced the patterns");
            before = sections();
            require(bitwise(collect(op, BlockContent::Indices), reference_pattern), what + ": last pattern pass");
            arma::mat y;
            arma::vec sum, sum_sq, count;
            op.rmatmat(arma::ones<arma::mat>(kRows, 2), y);
            op.rowStats(sum, sum_sq, count);
            require(sections() == before, what + ": the complete store read the file");
            // (The column takes of all_results read the file: they are not planned blocks.)
            require_same(all_results(op), expected, what + ", after patterns");
        }
    }
}

// ---- a pass that ends early leaves a valid partial store -------------------------------

void check_partial_store(const std::string& path) {
    for (const Matrix& m : kMatrices) {
        for (const arma::uword chunk : {arma::uword{1}, arma::uword{5}}) {
            const std::string what = label(m.group, chunk);
            const Sparse streaming = open(path, m.group, chunk, 0);
            const arma::mat reference = collect(streaming, BlockContent::Values);
            const Results expected = all_results(streaming);
            const std::size_t n_blocks = streaming.blocks().size();
            require(n_blocks >= 4, what + ": the fixture has too few blocks for this test");
            const std::size_t stop = n_blocks / 2;

            // An exception of the visitor, in block `stop` (counted from 1).
            {
                const Sparse op = open(path, m.group, chunk, kKeep);
                std::size_t visited = 0;
                bool thrown = false;
                try {
                    op.for_each_block([&](const DecodedBlock&) {
                        if (++visited == stop) throw std::runtime_error("stop here");
                    });
                } catch (const std::runtime_error& e) {
                    thrown = std::string(e.what()) == "stop here";
                }
                auto profile = op.blockProfile();
                require(thrown && visited == stop && profile.resident_blocks == stop && profile.blocks_read == stop,
                        what + ": the blocks before the exception are not the store");
                require(profile.resident_capable && op.residentBytes() > 0 && op.residentBytes() < op.residentDecodedBytes(),
                        what + ": bytes of a partial store");
                // The next pass takes the kept blocks from the store and reads the others, once.
                require(bitwise(collect(op, BlockContent::Values), reference), what + ": pass after an exception");
                profile = op.blockProfile();
                require(profile.blocks_read == n_blocks && profile.blocks_from_store == stop &&
                            profile.resident_blocks == n_blocks && op.residentBytes() == op.residentDecodedBytes(),
                        what + ": the pass after an exception read a kept block again, or did not finish the store");
                require_same(all_results(op), expected, what + ", after an exception");
            }

            // A cancellation that is requested during block `stop`: the pass ends before the next block.
            {
                const Sparse op = open(path, m.group, chunk, kKeep);
                const actionet::CancellationToken token;
                std::size_t visited = 0;
                bool cancelled = false;
                {
                    const actionet::CancellationScope scope(&token);
                    try {
                        op.for_each_block([&](const DecodedBlock&) {
                            if (++visited == stop) token.request();
                        });
                    } catch (const actionet::Cancelled&) {
                        cancelled = true;
                    }
                }
                require(cancelled && visited == stop && op.blockProfile().resident_blocks == stop,
                        what + ": a cancelled pass did not stop at the next block, or lost its blocks");
                require_same(all_results(op), expected, what + ", after a cancellation");
                if (op.isCSR() && std::string(m.group).find("messy") == std::string::npos) {
                    require(op.blockProfile().blocks_read == n_blocks,
                            what + ": blocks were read twice after a cancellation");
                }
                require(op.residentBytes() == op.residentDecodedBytes(), what + ": the store after a cancellation");
            }

            // Some blocks only: a consumer that stops after the first block, then products.
            {
                const Sparse op = open(path, m.group, chunk, kKeep);
                arma::mat y;
                try {
                    op.for_each_block([&](const DecodedBlock&) { throw std::runtime_error("first"); });
                } catch (const std::runtime_error&) {
                }
                require(op.blockProfile().resident_blocks == 1, what + ": one visited block is not one kept block");
                require_same(all_results(op), expected, what + ", after one block");
            }
        }
    }

    // A block that fails its index checks is not kept; the blocks before it are.
    for (const arma::uword chunk : {arma::uword{1}, arma::uword{5}}) {
        const std::string what = label("/bad", chunk);
        const Sparse op = open(path, "/bad", chunk, kKeep);
        std::size_t bad_block = 0;
        while (op.blocks()[bad_block].outer_end <= kBadRow) ++bad_block;
        const arma::mat x = arma::randn<arma::mat>(kCols, 2);
        arma::mat y;
        for (int attempt = 0; attempt < 3; ++attempt) {
            std::string message;
            try {
                op.matmat(x, y);
            } catch (const std::runtime_error& e) {
                message = e.what();
            }
            const auto profile = op.blockProfile();
            require(message.find("Sparse index exceeds minor-axis bounds") != std::string::npos,
                    what + ": unexpected error '" + message + "'");
            require(profile.resident_blocks == bad_block && profile.resident_capable,
                    what + ": the block with the bad index was kept, or the blocks before it were lost");
            // Each attempt takes the blocks before the failing one from the store. (A read
            // whose decode fails is not counted as a block that was read.)
            require(profile.blocks_read == bad_block &&
                        profile.blocks_from_store == static_cast<std::size_t>(attempt) * bad_block,
                    what + ": a kept block was read again before the failing one");
        }
    }
}

// ---- close() and moves ------------------------------------------------------------------

template <class Call>
void expect_closed(const std::string& what, const Call& call) {
    try {
        call();
    } catch (const std::invalid_argument& e) {
        require(std::string(e.what()).find("operator is closed") != std::string::npos,
                what + ": unexpected message: " + e.what());
        return;
    }
    throw std::runtime_error(what + " did not throw std::invalid_argument");
}

void check_close_and_move(const std::string& path) {
    const arma::mat x = arma::randn<arma::mat>(kCols, 3);
    arma::mat reference, y;
    open(path, "/csr", 5, 0).matmat(x, reference);

    Sparse source = open(path, "/csr", 5, kKeep);
    const std::uint64_t total = source.residentDecodedBytes();
    source.matmat(x, y);
    require(source.residentBytes() == total, "the store is not complete before the move");

    // Move construction takes the store along.
    Sparse moved(std::move(source));
    require(moved.residentCapable() && moved.residentBytes() == total, "move construction lost the store");
    require(source.isClosed() && !source.residentCapable() && source.residentBytes() == 0,
            "a moved-from operator still reports a store");
    expect_closed("moved-from matmat", [&] { source.matmat(x, y); });
    expect_closed("moved-from for_each_block", [&] { source.for_each_block([](const DecodedBlock&) {}); });
    source.close();  // allowed, and does nothing
    auto before = sections();
    moved.matmat(x, y);
    require(sections() == before && bitwise(y, reference), "the moved-to operator read the file or other values");

    // Move assignment frees the store of the target and brings the other one.
    Sparse target = open(path, "/csc", 5, kKeep);
    target.matmat(x, y);
    require(target.residentBytes() == target.residentDecodedBytes() && target.residentBytes() != total,
            "the target has no store of its own");
    target = std::move(moved);
    require(target.isCSR() && target.residentBytes() == total && target.residentCapable() && moved.isClosed() &&
                moved.residentBytes() == 0,
            "move assignment did not transfer the store");
    before = sections();
    target.matmat(x, y);
    require(sections() == before && bitwise(y, reference), "the assigned operator read the file or other values");

    // A partial store moves too.
    Sparse partial = open(path, "/csr", 5, kKeep);
    try {
        partial.for_each_block([](const DecodedBlock&) { throw std::runtime_error("one block"); });
    } catch (const std::runtime_error&) {
    }
    const std::uint64_t partial_bytes = partial.residentBytes();
    Sparse partial_moved(std::move(partial));
    require(partial_bytes > 0 && partial_moved.residentBytes() == partial_bytes, "a partial store did not move");
    partial_moved.matmat(x, y);
    require(bitwise(y, reference) && partial_moved.residentBytes() == total, "a moved partial store is not completed");

    // close() frees the store; the numbers of a closed operator stay readable.
    target.close();
    target.close();
    require(target.isClosed() && !target.residentCapable() && target.residentBytes() == 0 &&
                target.residentDecodedBytes() == total,
            "a closed operator still reports a store, or lost its decoded size");
    const auto profile = target.blockProfile();
    require(!profile.resident_capable && profile.resident_blocks == 0 && profile.resident_bytes == 0 &&
                profile.resident_decoded_bytes == total && profile.blocks_loaded > 0,
            "the profile of a closed operator");
    expect_closed("closed matmat", [&] { target.matmat(x, y); });
    expect_closed("closed for_each_block", [&] { target.for_each_block([](const DecodedBlock&) {}); });
}

// ---- an allocation for the store fails ---------------------------------------------------

// Whether a pass of `op`, on one thread, reads blocks ahead.
bool reads_ahead(const Sparse& op) {
    std::uint64_t later_entries = 0;
    for (std::size_t slot = 1; slot < op.blocks().size(); ++slot) later_entries += op.blocks()[slot].nnz();
    return op.prefetch() && omp_get_num_procs() > 1 && later_entries > 0;
}

void check_allocation_failure(const std::string& path) {
    for (const Matrix& m : kMatrices) {
        for (const arma::uword chunk : {arma::uword{5}, arma::uword{1000}}) {
            const std::string what = label(m.group, chunk);
            const Sparse streaming = open(path, m.group, chunk, 0, false, 1);
            const arma::mat reference = collect(streaming, BlockContent::Values);
            const Results expected = all_results(streaming);

            // Fail the n-th aligned allocation of a filling pass, for every n that the pass has.
            long covered = 0;
            long ahead_faults = 0;
            for (long n = 0;; ++n) {
                const Sparse op = open(path, m.group, chunk, kKeep, false, 1);
                require(op.residentCapable(), what + ": not resident before the fault");
                const long fired_before = alloc_fault::fired.load();
                alloc_fault::countdown.store(n);
                arma::mat got;
                std::string error;
                try {
                    // The visitor sees every block once and in order, or collect() throws.
                    got = collect(op, BlockContent::Values);
                } catch (const std::exception& e) {
                    error = e.what();
                }
                alloc_fault::countdown.store(-1);
                const bool fired = alloc_fault::fired.load() != fired_before;
                require(error.empty(), what + ": a failed allocation (number " + std::to_string(n) +
                                           ") ended the pass: " + error);
                require(bitwise(got, reference), what + ": the pass with a failed allocation differs");
                if (!fired) {
                    // The pass has fewer allocations than n: the store is complete and untouched.
                    require(op.residentCapable() && op.residentBytes() == op.residentDecodedBytes(),
                            what + ": a pass without a fault did not fill the store");
                    break;
                }
                if (g_prefetch && op.residentCapable()) {
                    // The buffer of a read-ahead: the block was read when it was due, and kept.
                    require(op.residentBytes() == op.residentDecodedBytes(),
                            what + ": a failed read-ahead left the store incomplete");
                    require_same(all_results(op), expected, what + ", after a failed read-ahead");
                    ++ahead_faults;
                    continue;
                }
                ++covered;
                // The store is gone for good, and the operator streams.
                auto profile = op.blockProfile();
                require(!op.residentCapable() && op.residentBytes() == 0 && profile.resident_blocks == 0,
                        what + ": the store survived a failed allocation (number " + std::to_string(n) + ")");
                const auto read_before = profile.blocks_read;
                require(bitwise(collect(op, BlockContent::Values), reference), what + ": pass after the fault");
                require_same(all_results(op), expected, what + ", after a failed allocation");
                profile = op.blockProfile();
                require(!profile.resident_capable && profile.resident_blocks == 0 && profile.blocks_from_store == 0,
                        what + ": blocks were kept again after a failed allocation");
                if (op.blocks().size() > 1) {
                    require(profile.blocks_read >= read_before + op.blocks().size(),
                            what + ": the operator does not stream after a failed allocation");
                }
            }
            require(covered >= 2, what + ": the filling pass made fewer aligned allocations than expected");
            require(!reads_ahead(streaming) || ahead_faults >= 2, what + ": no allocation of a read-ahead failed");
        }
    }

    // A fault while a pattern is replaced by its values.
    {
        const Sparse streaming = open(path, "/csr_int16", 5, 0, false, 1);
        const arma::mat reference = collect(streaming, BlockContent::Values);
        for (long n = 0;; ++n) {
            const Sparse op = open(path, "/csr_int16", 5, kKeep, false, 1);
            collect(op, BlockContent::Indices);
            const long fired_before = alloc_fault::fired.load();
            alloc_fault::countdown.store(n);
            const arma::mat got = collect(op, BlockContent::Values);
            alloc_fault::countdown.store(-1);
            require(bitwise(got, reference), "a fault while values replace patterns changed the pass");
            if (alloc_fault::fired.load() == fired_before) break;
            require(g_prefetch && op.residentCapable() ? op.residentBytes() == op.residentDecodedBytes()
                                                       : !op.residentCapable() && op.residentBytes() == 0,
                    "patterns survived a failed allocation");
        }
    }
}

// ---- the read-ahead ---------------------------------------------------------------------

// The plan of the read-ahead, and that passes follow it: which blocks are read ahead, and the
// team that gives up a CPU for it when it would run on all of them.
void check_prefetch_plan(const std::string& path) {
    const int procs = omp_get_num_procs();
    const int all = actionet::ExecutionPolicy{}.resolved_threads();
    const auto team = [](const Sparse& op) { return op.execution_policy().resolved_threads(); };
    const auto prefetched = [](const Sparse& op) {
        op.resetBlockProfile();
        collect(op, BlockContent::Values);
        const auto profile = op.blockProfile();
        require(profile.blocks_prefetched == 0 ||
                    (profile.prefetch_read_seconds > 0.0 && profile.prefetch_read_seconds <= profile.read_seconds),
                "the seconds of the read-ahead");
        return profile.blocks_prefetched;
    };
    for (const std::size_t budget : {std::size_t{0}, kKeep}) {
        const std::string what = budget > 0 ? "with a store" : "streamed";
        const Sparse serial = open(path, "/csr", 5, budget, false, 1);
        std::uint64_t with_entries = 0;
        for (const Block& block : serial.blocks()) with_entries += block.nnz() > 0 ? 1 : 0;
        const bool expect = g_prefetch && procs > 1;
        require(serial.prefetch() == g_prefetch && team(serial) == 1, what + ": the option or the team of one");
        require(serial.blocks().front().nnz() > 0 && prefetched(serial) == (expect ? with_entries - 1 : 0),
                what + ": every block but the first is read ahead");
        if (budget > 0) require(prefetched(serial) == 0, "a pass over the store read ahead");

        const Sparse full = open(path, "/csr", 5, budget, false, 0);
        const bool gives_up =
            g_prefetch && budget == 0 && all >= procs && procs >= actionet::backed::kPrefetchMinFullTeam;
        require(team(full) == (gives_up ? procs - 1 : all), what + ": the team on every CPU");
        const bool spare = all < procs;
        require((prefetched(full) > 0) == (g_prefetch && (gives_up || spare)), what + ": the read-ahead next to a full team");

        const Sparse one_block = open(path, "/csr", 1000, budget, false, 0);
        require(prefetched(one_block) == 0 && team(one_block) == all, what + ": one block was read ahead");
        Sparse small = open(path, "/csr", 5, budget, false, 0);
        small.setPrefetchMinBytes(actionet::backed::kPrefetchMinBytes);
        require(prefetched(small) == 0 && team(small) == all, what + ": small blocks were read ahead");
    }
    const Sparse by_default(path, "/csr", 5);
    require(by_default.prefetch() == actionet::backed::kPrefetchDefault, "the default of the option");
    const auto made = actionet::createBackedOperator(path, "/csr", 5, {}, false, 1.0, 0, 0.5, 1, 0, true, g_prefetch);
    require(dynamic_cast<const Sparse&>(*made).prefetch() == g_prefetch, "createBackedOperator: prefetch");
}

// An outer lock whose acquisition takes a while, so that every read of the operator does.
struct SlowReads {
    static constexpr std::chrono::milliseconds kDelay{50};
    static void acquire(void*) { std::this_thread::sleep_for(kDelay); }
    static void release(void*) {}
    SlowReads() { actionet::h5::set_outer_lock(actionet::h5::OuterLock{&acquire, &release, nullptr}); }
    ~SlowReads() { actionet::h5::clear_outer_lock(); }
    SlowReads(const SlowReads&) = delete;
    SlowReads& operator=(const SlowReads&) = delete;
};

// Next to a team that gave up a CPU for it, a pass reads ahead only while its own work is at
// least kPrefetchMinWorkShare of its reads.  Reads of 50 ms make both sides of that rule certain:
// the work of a pass without a visitor takes microseconds, and that of one whose visitor also
// waits 50 ms is far above the share.
void check_prefetch_work_rule(const std::string& path) {
    const int procs = omp_get_num_procs();
    if (!g_prefetch || procs < 2) return;
    const auto prefetched = [](const Sparse& op, std::chrono::milliseconds work) {
        op.resetBlockProfile();
        op.for_each_block([&](const DecodedBlock&) { std::this_thread::sleep_for(work); });
        return op.blockProfile().blocks_prefetched;
    };
    const std::chrono::milliseconds none{0};

    // A team on every CPU, also when OMP_NUM_THREADS asks for less.
    struct AllCpus {
        int before = omp_get_max_threads();
        AllCpus() { omp_set_num_threads(omp_get_num_procs()); }
        ~AllCpus() { omp_set_num_threads(before); }
    } const all_cpus;
    const Sparse serial = open(path, "/csr", 5, 0, false, 1);
    const Sparse full = open(path, "/csr", 5, 0, false, 0);
    std::uint64_t later = 0;
    for (std::size_t slot = 1; slot < full.blocks().size(); ++slot) later += full.blocks()[slot].nnz() > 0 ? 1 : 0;
    require(later >= 5, "the fixture has too few blocks for the work rule");

    const SlowReads slow;
    // With a CPU to spare there is nothing to weigh.
    require(prefetched(serial, none) == later, "one thread and a spare CPU: every block but the first is read ahead");
    if (procs < actionet::backed::kPrefetchMinFullTeam) {
        std::cout << "skipped: the work rule of the read-ahead needs " << actionet::backed::kPrefetchMinFullTeam << " CPUs\n";
        return;
    }
    require(full.execution_policy().resolved_threads() == procs - 1, "the full team did not give up a CPU");
    // The second block is asked for before anything is measured; then the reads outweigh the work.
    require(prefetched(full, none) == 1, "a pass without work went on reading ahead next to a full team");
    require(prefetched(full, SlowReads::kDelay) == later, "a pass with enough work stopped reading ahead");
}

// ---- the row statistics ------------------------------------------------------------------

// rowStats has the bits of the in-memory kernels, for every blocking and team, from the file and
// from the store.  A matrix of its own: its sums depend on the order of the additions, and its
// one-block passes are above the kernels' threshold for a team.
void check_row_stats_are_the_kernels(const std::string& path) {
    namespace kernels = actionet::kernels;
    constexpr std::size_t rows = 1200;
    constexpr std::size_t cols = 700;
    arma::arma_rng::set_seed(11);
    arma::mat dense = arma::exp(4.0 * arma::randn<arma::mat>(rows, cols));
    dense %= arma::sign(arma::randn<arma::mat>(rows, cols));
    dense.elem(arma::find(arma::randu<arma::mat>(rows, cols) > 0.12)).zeros();
    dense.row(3).zeros();

    const std::string file_path = path + ".row_stats";
    for (const bool csr : {true, false}) {
        const std::string format = csr ? "CSR" : "CSC";
        // The CSC arrays of the matrix are the CSR arrays of its transpose.
        const arma::sp_mat arrays(csr ? arma::mat(dense.t()) : dense);
        Compressed<double> m;
        m.data.assign(arrays.values, arrays.values + arrays.n_nonzero);
        m.indices.assign(arrays.row_indices, arrays.row_indices + arrays.n_nonzero);
        m.indptr.assign(arrays.col_ptrs, arrays.col_ptrs + arrays.n_cols + 1);
        const hid_t file = H5Fcreate(file_path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        require(file >= 0, "failed to create the file of the row statistics");
        write_sparse(file, "/X", csr, rows, cols, m);
        H5Fclose(file);

        const std::vector<std::int64_t> indices(m.indices.begin(), m.indices.end());
        const std::vector<std::int64_t> indptr(m.indptr.begin(), m.indptr.end());
        const actionet::SparseView view = actionet::sparse_view(
            csr ? actionet::SparseFormat::CSR : actionet::SparseFormat::CSC, static_cast<std::int64_t>(rows),
            static_cast<std::int64_t>(cols), static_cast<std::int64_t>(m.data.size()), indptr.data(), indices.data(),
            m.data.data(), true);
        const arma::vec sum = kernels::row_sums(view);
        const arma::vec sum_sq = kernels::row_sum_sq(view);
        const arma::vec count = arma::conv_to<arma::vec>::from(arma::sum(dense != 0.0, 1));
        require(!bitwise(sum, arma::sum(arma::fliplr(dense), 1)), "the sums of the fixture do not depend on the order");

        for (const arma::uword chunk : {arma::uword{1}, arma::uword{77}, arma::uword{100000}}) {
            for (const int n_threads : {1, 3, 0}) {
                for (const std::size_t budget : {std::size_t{0}, kKeep}) {
                    Sparse op(file_path, "/X", chunk, {}, false, 1.0, 1u << 30, 0.5, n_threads, budget, true, g_prefetch);
                    op.setPrefetchMinBytes(0);
                    arma::vec got_sum, got_sum_sq, got_count;
                    for (int pass = 0; pass < 2; ++pass) {
                        op.rowStats(got_sum, got_sum_sq, got_count);
                        require(bitwise(got_sum, sum) && bitwise(got_sum_sq, sum_sq) && bitwise(got_count, count),
                                "rowStats of a " + format + " file differs from the kernels: chunk " + std::to_string(chunk) +
                                    ", " + std::to_string(n_threads) + " threads, pass " + std::to_string(pass) +
                                    (budget > 0 ? ", with a store" : ""));
                    }
                }
            }
        }
    }
    std::filesystem::remove(file_path);
}

// ---- the statistics of a filter ----------------------------------------------------------

// filterStats against a plain loop over the selected rows and columns: explicit zeros, slices
// stored backwards, sums that depend on the order of the additions, an infinite value in a
// column that is not selected, empty selections; for every blocking and team, from the file and
// from the store.  A file with duplicates is reported.
void check_filter_stats(const std::string& path) {
    constexpr std::size_t rows = 1200;
    constexpr std::size_t cols = 700;
    arma::arma_rng::set_seed(13);
    arma::mat dense = arma::exp(4.0 * arma::randn<arma::mat>(rows, cols)) % arma::sign(arma::randn<arma::mat>(rows, cols));
    arma::umat stored = arma::randu<arma::mat>(rows, cols) < 0.2;
    stored.row(3).zeros();
    stored.col(8).zeros();
    dense.elem(arma::find(arma::randu<arma::mat>(rows, cols) < 0.1)).zeros();  // half of them explicit
    dense(6, 4) = arma::datum::inf;
    stored(6, 4) = 1;

    arma::uvec some_rows(rows), some_cols(cols);
    for (std::size_t r = 0; r < rows; ++r) some_rows(r) = r % 5 != 2 ? 1 + r : 0;  // any nonzero element selects
    for (std::size_t c = 0; c < cols; ++c) some_cols(c) = c % 4 != 0 ? 1 : 0;
    const arma::uvec all_rows(rows, arma::fill::ones), all_cols(cols, arma::fill::ones);
    const arma::uvec no_rows(rows, arma::fill::zeros), no_cols(cols, arma::fill::zeros);
    const std::pair<const arma::uvec*, const arma::uvec*> selections[] = {
        {&all_rows, &all_cols}, {&some_rows, &some_cols}, {&all_rows, &some_cols},
        {&some_rows, &all_cols}, {&no_rows, &all_cols},   {&some_rows, &no_cols}};
    std::vector<Sparse::FilterStats> expected;
    for (const auto& [row_mask, col_mask] : selections) {
        Sparse::FilterStats want;
        want.row_sum.zeros(rows);
        want.row_count.zeros(rows);
        want.col_count.zeros(cols);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                if (!stored(r, c) || (*row_mask)(r) == 0 || (*col_mask)(c) == 0) continue;
                want.row_sum(r) += dense(r, c);
                want.row_count(r) += 1.0;
                want.col_count(c) += 1.0;
            }
        }
        expected.push_back(want);
    }
    require(std::isinf(expected[0].row_sum(6)) && std::isfinite(expected[1].row_sum(6)), "the infinite value of the fixture");

    const std::string file_path = path + ".filter_stats";
    for (const bool csr : {true, false}) {
        Compressed<double> m;
        m.indptr.push_back(0);
        for (std::size_t a = 0; a < (csr ? rows : cols); ++a) {
            for (std::size_t b = csr ? cols : rows; b-- > 0;) {
                const std::size_t r = csr ? a : b;
                const std::size_t c = csr ? b : a;
                if (!stored(r, c)) continue;
                m.indices.push_back(static_cast<long long>(b));
                m.data.push_back(dense(r, c));
            }
            m.indptr.push_back(static_cast<long long>(m.data.size()));
        }
        const hid_t file = H5Fcreate(file_path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        require(file >= 0, "failed to create the file of the filter statistics");
        write_sparse(file, "/X", csr, rows, cols, m);
        H5Fclose(file);

        for (const arma::uword chunk : {arma::uword{1}, arma::uword{77}, arma::uword{100000}}) {
            for (const int n_threads : {1, 3, 0}) {
                for (const std::size_t budget : {std::size_t{0}, kKeep}) {
                    const std::string what = std::string("filterStats of a ") + (csr ? "CSR" : "CSC") + " file, chunk " +
                                             std::to_string(chunk) + ", " + std::to_string(n_threads) + " threads" +
                                             (budget > 0 ? ", with a store" : "");
                    Sparse op(file_path, "/X", chunk, {}, false, 1.0, 1u << 30, 0.5, n_threads, budget, true, g_prefetch);
                    op.setPrefetchMinBytes(0);
                    for (const bool with_sums : {false, true}) {
                        op.resetBlockProfile();
                        for (std::size_t i = 0; i < expected.size(); ++i) {
                            const auto got = op.filterStats(*selections[i].first, *selections[i].second, with_sums);
                            require(!got.has_duplicates && bitwise(got.row_count, expected[i].row_count) &&
                                        bitwise(got.col_count, expected[i].col_count) &&
                                        (with_sums ? bitwise(got.row_sum, expected[i].row_sum) : got.row_sum.is_empty()),
                                    what + ": selection " + std::to_string(i) + " differs from the plain loop");
                        }
                        // One pass each; values are read only for the sums, and nothing twice with a store.
                        const auto profile = op.blockProfile();
                        const std::uint64_t n_blocks = op.blocks().size();
                        require(profile.blocks_loaded == expected.size() * n_blocks &&
                                    profile.value_reads == (with_sums ? profile.blocks_read : 0) &&
                                    (budget == 0 || profile.blocks_read == n_blocks),
                                what + ": the passes over the file");
                    }
                }
            }
        }
    }
    std::filesystem::remove(file_path);

    const arma::uvec row_mask(kRows, arma::fill::ones), col_mask(kCols, arma::fill::ones);
    for (const char* group : {"/messy", "/messy_csc"}) {
        for (const arma::uword chunk : kChunks) {
            for (const std::size_t budget : {std::size_t{0}, kKeep}) {
                const Sparse op = open(path, group, chunk, budget);
                for (const bool with_sums : {false, true, true}) {
                    const auto got = op.filterStats(row_mask, col_mask, with_sums);
                    require(got.has_duplicates && got.row_sum.is_empty() && got.row_count.is_empty() && got.col_count.is_empty(),
                            label(group, chunk) + ": filterStats did not report the duplicates");
                }
            }
        }
    }

    Sparse op = open(path, "/csr", 5, 0);
    for (const auto& [n_row_mask, n_col_mask] : {std::pair{kRows - 1, kCols}, std::pair{kRows, kCols + 1}, std::pair{kCols, kRows}}) {
        bool threw = false;
        try {
            op.filterStats(arma::uvec(n_row_mask, arma::fill::ones), arma::uvec(n_col_mask, arma::fill::ones));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "filterStats took a mask of the wrong length");
    }
    op.close();
    expect_closed("filterStats", [&] { op.filterStats(row_mask, col_mask); });
}

// ---- the fused normal product -----------------------------------------------------------

// normal_matmat of a CSR file with rows >= columns and fuse_normal (the default) is one pass
// over the blocks and has the bits of matmat followed by rmatmat, streamed or from the store;
// a CSC file, a CSR file with fewer rows than columns, and any file without the option, make
// the two passes.  normal_matmat_is_fused() follows the format, the shape and the option, not
// the store, the blocks or the threads, and svdHalko follows it.
void check_fused_normal(const std::string& path) {
    arma::mat P(kCols, 3);
    for (arma::uword i = 0; i < P.n_elem; ++i) {
        P(i) = std::sin(0.37 * static_cast<double>(i + 1)) + 0.01 * static_cast<double>(i % 5);
    }
    const arma::mat p1 = P.col(0);
    for (const Matrix& m : kMatrices) {
        for (const arma::uword chunk : kChunks) {
            for (const bool transform : {false, true}) {
                arma::mat first_Y, first_Z;
                for (const std::size_t budget : {std::size_t{0}, kKeep}) {
                    for (const bool fuse : {true, false}) {
                        const std::string what = label(m.group, chunk, transform) + (budget > 0 ? ", store" : ", streamed") +
                                                 (fuse ? ", fuse_normal" : ", no fuse_normal");
                        const Sparse op = open(path, m.group, chunk, budget, transform, 2, fuse);
                        const bool fused = fuse && op.isCSR();  // every matrix here is 37 x 29
                        require(op.normal_matmat_is_fused() == fused && op.fuseNormal() == fuse &&
                                    op.reads_storage_per_pass() && op.residentCapable() == (budget > 0),
                                what + ": the flags of the operator");

                        arma::mat Y, Z, Y_two, Z_two;
                        op.resetBlockProfile();
                        op.normal_matmat(P, Y, Z);
                        const std::uint64_t loaded = op.blockProfile().blocks_loaded;
                        op.matmat(P, Y_two);
                        op.rmatmat(Y_two, Z_two);
                        require(bitwise(Y, Y_two) && bitwise(Z, Z_two),
                                what + ": normal_matmat differs from matmat then rmatmat");
                        // Every block once when fused, twice otherwise.
                        require(loaded == (fused ? 1 : 2) * op.blocks().size(), what + ": passes of the normal product");
                        require(op.normal_matmat_is_fused() == fused, what + ": the flag changed with the store");
                        if (first_Y.is_empty()) {
                            first_Y = Y;
                            first_Z = Z;
                        }
                        require(bitwise(Y, first_Y) && bitwise(Z, first_Z),
                                what + ": the normal product depends on the store or the option");

                        // An output that is the input, for a block of columns and for one column
                        // (which the kernels read in place).
                        const arma::mat& block = P;
                        for (const arma::mat* input : {&block, &p1}) {
                            arma::mat want_Y, want_Z;
                            op.matmat(*input, want_Y);
                            op.rmatmat(want_Y, want_Z);
                            arma::mat in_place = *input, other;
                            op.normal_matmat(in_place, in_place, other);
                            require(bitwise(in_place, want_Y) && bitwise(other, want_Z), what + ": Y is P");
                            in_place = *input;
                            op.normal_matmat(in_place, other, in_place);
                            require(bitwise(other, want_Y) && bitwise(in_place, want_Z), what + ": Z is P");
                        }

                        op.normal_matmat(arma::mat(kCols, 0), Y, Z);
                        require(Y.n_rows == kRows && Y.n_cols == 0 && Z.n_rows == kCols && Z.n_cols == 0,
                                what + ": a product without columns");
                    }
                }
            }
        }
    }

    Sparse closed = open(path, "/csr", 5, 0, false, 2, true);
    closed.close();
    expect_closed("normal_matmat", [&] {
        arma::mat Y, Z;
        closed.normal_matmat(P, Y, Z);
    });
    require(closed.normal_matmat_is_fused(), "a closed CSR operator keeps normal_matmat_is_fused()");

    // createBackedOperator passes the option on; a dense matrix ignores it.
    const auto make = [&](const char* group, bool fuse) {
        return actionet::createBackedOperator(path, group, 5, {}, false, 1.0, 0, 0.5, 1, 0, fuse);
    };
    require(make("/csr", true)->normal_matmat_is_fused() && !make("/csr", false)->normal_matmat_is_fused() &&
                !make("/csc", true)->normal_matmat_is_fused() && make("/csc", true)->reads_storage_per_pass(),
            "createBackedOperator: fuse_normal of a sparse matrix");
    require(!make("/dense", true)->normal_matmat_is_fused() && !make("/dense", true)->reads_storage_per_pass(),
            "createBackedOperator: a dense matrix has no fused pass");
    require(actionet::backed::kFuseNormalDefault && actionet::createBackedOperator(path, "/csr", 5)->normal_matmat_is_fused() &&
                Sparse(path, "/csr", 5).normal_matmat_is_fused() && Sparse(path, "/csr", 5).fuseNormal(),
            "the fused pass is on by default");
    require(!actionet::createBackedOperator(path, "/wide", 5)->normal_matmat_is_fused() &&
                !actionet::createBackedOperator(path, "/csc", 5)->normal_matmat_is_fused() &&
                actionet::createBackedOperator(path, "/square", 5)->normal_matmat_is_fused(),
            "createBackedOperator: the default follows the format and the shape");
}

// The rule: an operator fuses exactly when its file is CSR, it has at least as many rows as
// columns, and fuse_normal is on.  Nothing else enters: not the store, the block size or the
// thread count.  svdHalko then makes iters + 1 passes instead of 2 * (iters + 1), with results
// that equal the unfused ones up to rounding; where the operator does not fuse, the default
// gives the bits of fuse_normal = false.
void check_fuse_rule(const std::string& path) {
    struct Shape {
        const char* group;
        std::size_t rows, cols;
        bool csr;
    };
    const Shape shapes[] = {{"/csr", kRows, kCols, true},      {"/square", kRows, kRows, true},
                            {"/wide", kCols, kRows, true},     {"/csc", kRows, kCols, false},
                            {"/wide_csc", kCols, kRows, false}};
    const auto same_svd = [](const actionet::SVDResult& a, const actionet::SVDResult& b) {
        return bitwise(a.U, b.U) && bitwise(a.sigma, b.sigma) && bitwise(a.V, b.V);
    };
    for (const Shape& m : shapes) {
        const bool can_fuse = m.csr && m.rows >= m.cols;
        arma::mat P(m.cols, 4);
        for (arma::uword i = 0; i < P.n_elem; ++i) P(i) = std::cos(0.61 * static_cast<double>(i + 2));

        actionet::SVDResult first_default, first_unfused;
        for (const arma::uword chunk : {arma::uword{3}, arma::uword{5}, arma::uword{1000}}) {
            for (const std::size_t budget : {std::size_t{0}, std::size_t{1}, kKeep}) {
                for (const int threads : {1, 2}) {
                    const std::string what = std::string(m.group) + ", chunk " + std::to_string(chunk) + ", budget " +
                                             (budget == kKeep ? std::string("all") : std::to_string(budget)) + ", " +
                                             std::to_string(threads) + " threads";
                    const Sparse by_default(path, m.group, chunk, {}, false, 1.0, 0, 0.5, threads, budget);
                    const Sparse on = open(path, m.group, chunk, budget, false, threads, true);
                    const Sparse off = open(path, m.group, chunk, budget, false, threads, false);
                    require(by_default.rows() == m.rows && by_default.cols() == m.cols && by_default.isCSR() == m.csr,
                            what + ": the fixture");
                    require(by_default.normal_matmat_is_fused() == can_fuse && on.normal_matmat_is_fused() == can_fuse &&
                                !off.normal_matmat_is_fused(),
                            what + ": normal_matmat_is_fused() is not (CSR and rows >= cols and fuse_normal)");

                    // The product: one pass where the operator reports it, and the same bits.
                    arma::mat Y, Z, Y_off, Z_off;
                    by_default.normal_matmat(P, Y, Z);
                    const std::uint64_t loaded = by_default.blockProfile().blocks_loaded;
                    off.normal_matmat(P, Y_off, Z_off);
                    require(bitwise(Y, Y_off) && bitwise(Z, Z_off), what + ": the normal product depends on the option");
                    require(loaded == (can_fuse ? 1 : 2) * by_default.blocks().size() &&
                                off.blockProfile().blocks_loaded == 2 * off.blocks().size(),
                            what + ": passes of the normal product");

                    // Halko: 6 or 12 passes of the file.
                    by_default.resetBlockProfile();
                    off.resetBlockProfile();
                    const actionet::SVDResult fused = actionet::svdHalko(by_default, 5, 5, 0, false);
                    const actionet::SVDResult unfused = actionet::svdHalko(off, 5, 5, 0, false);
                    require(by_default.blockProfile().blocks_loaded == (can_fuse ? 6 : 12) * by_default.blocks().size() &&
                                off.blockProfile().blocks_loaded == 12 * off.blocks().size(),
                            what + ": passes of svdHalko");
                    require(by_default.normal_matmat_is_fused() == can_fuse, what + ": the flag changed during the solve");
                    if (can_fuse) {
                        // The same polynomial of the same sketch, in another order of operations.
                        const double sigma = arma::abs(fused.sigma / unfused.sigma - 1.0).max();
                        const double left = arma::norm(fused.U * (fused.U.t() * unfused.U) - unfused.U, 2);
                        require(sigma < 1e-10 && left < 1e-8,
                                what + ": fused svdHalko is not the unfused one up to rounding (sigma " +
                                    std::to_string(sigma) + ", subspace " + std::to_string(left) + ")");
                    } else {
                        require(same_svd(fused, unfused), what + ": the default differs from fuse_normal = false");
                    }
                    // Neither result depends on the blocks, the store or the threads.
                    if (first_default.sigma.is_empty()) {
                        first_default = fused;
                        first_unfused = unfused;
                    }
                    require(same_svd(fused, first_default) && same_svd(unfused, first_unfused),
                            what + ": svdHalko depends on the blocks, the store or the threads");
                }
            }
        }
    }
}

} // namespace

int main() {
    const auto path = (std::filesystem::temp_directory_path() / "actionet_backed_resident.h5").string();
    std::filesystem::remove(path);
    write_fixture(path);
    // The failing cases would each print HDF5's error stack.
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);

    for (const bool prefetch : {false, true}) {
        g_prefetch = prefetch;
        try {
            check_budget_boundary(path);
            check_store_fill(path);
            check_pattern_then_values(path);
            check_partial_store(path);
            check_close_and_move(path);
            check_prefetch_plan(path);
            check_prefetch_work_rule(path);
            check_row_stats_are_the_kernels(path);
            check_filter_stats(path);
            check_fused_normal(path);
            check_fuse_rule(path);
            check_allocation_failure(path);
        } catch (const std::exception& e) {
            std::cerr << (prefetch ? "with" : "without") << " prefetch: " << e.what() << "\n";
            return 1;
        }
    }

    require(H5Fget_obj_count(static_cast<hid_t>(H5F_OBJ_ALL), H5F_OBJ_ALL) == 0, "identifiers are open at the end");
    std::filesystem::remove(path);
    std::cout << "backed resident store tests passed\n";
    return 0;
}
