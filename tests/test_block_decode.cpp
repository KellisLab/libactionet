// Decode of one block of a backed sparse matrix (src/io/backed_h5ad/block_decode.hpp), on raw
// buffers made here: no file is read.
//
// Every decoded block is compared with a reference built entry by entry: indices checked and
// converted, slices that are not canonical sorted (ties in stored order) with their duplicates
// summed in that order before the transform, values converted and transformed with
// lazy_transform_value.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON (and HDF5, as the decode lives in the backed
// sources). Run: ./test_block_decode

#include "block_decode.hpp"

#include "core/parallel.hpp"
#include "io/backed_h5ad/lazy_transform.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

namespace {

using actionet::DType;
using actionet::ExecutionPolicy;
using actionet::SparseFormat;
using actionet::SparseView;
using actionet::backed::Block;
using actionet::backed::BlockContent;
using actionet::backed::DecodedBlock;
namespace bd = actionet::backed::detail;
using bd::RawType;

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

std::string thrown_by(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::exception& e) {
        return std::string(typeid(e) == typeid(std::invalid_argument) ? "invalid_argument: " : "") + e.what();
    }
    return {};
}

// A whole matrix in compressed form, as a file would hold it: entries in stored order.
struct Stored {
    SparseFormat fmt = SparseFormat::CSR;
    std::uint64_t n_outer = 0;
    std::uint64_t n_inner = 0;
    std::vector<std::uint64_t> indptr;
    std::vector<long long> indices;
    std::vector<double> values;  // exactly representable in the value type under test
};

struct Transform {
    std::vector<double> row_scale;  // empty: none
    bool apply_log1p = false;
    double log_scale = 1.0;
};

bd::DecodeSpec spec_of(const Stored& m, const Transform& t) {
    bd::DecodeSpec spec;
    spec.fmt = m.fmt;
    spec.n_outer = m.n_outer;
    spec.n_inner = m.n_inner;
    spec.indptr = m.indptr.data();
    spec.row_scale = t.row_scale.empty() ? nullptr : t.row_scale.data();
    spec.apply_log1p = t.apply_log1p;
    spec.log_scale = t.log_scale;
    return spec;
}

template <class T>
void fill(actionet::backed::BlockBuffer& buffer, const std::vector<T>& values) {
    void* data = buffer.reserve(std::max<std::size_t>(1, values.size()) * sizeof(T));
    if (!values.empty()) std::memcpy(data, values.data(), values.size() * sizeof(T));
}

template <class F>
void with_type(RawType t, F&& f) {
    switch (t) {
        case RawType::I8: f(std::int8_t{}); break;
        case RawType::U8: f(std::uint8_t{}); break;
        case RawType::I16: f(std::int16_t{}); break;
        case RawType::U16: f(std::uint16_t{}); break;
        case RawType::I32: f(std::int32_t{}); break;
        case RawType::U32: f(std::uint32_t{}); break;
        case RawType::I64: f(std::int64_t{}); break;
        case RawType::U64: f(std::uint64_t{}); break;
        case RawType::F32: f(float{}); break;
        case RawType::F64: f(double{}); break;
    }
}

// The raw block a read of `range` would deliver, in the given types.
bd::RawBlock raw_of(const Stored& m, const Block& range, RawType index_type, RawType value_type, bool with_values) {
    bd::RawBlock raw;
    raw.range = range;
    raw.has_values = with_values;
    raw.index_type = index_type;
    raw.value_type = value_type;
    const auto begin = static_cast<std::ptrdiff_t>(range.nnz_begin);
    const auto end = static_cast<std::ptrdiff_t>(range.nnz_end);
    with_type(index_type, [&](auto tag) {
        using T = decltype(tag);
        std::vector<T> typed;
        for (auto p = begin; p < end; ++p) typed.push_back(static_cast<T>(m.indices[static_cast<std::size_t>(p)]));
        fill(raw.indices, typed);
    });
    if (with_values) {
        with_type(value_type, [&](auto tag) {
            using T = decltype(tag);
            std::vector<T> typed;
            for (auto p = begin; p < end; ++p) typed.push_back(static_cast<T>(m.values[static_cast<std::size_t>(p)]));
            fill(raw.values, typed);
        });
    }
    return raw;
}

Block block_of(const Stored& m, std::uint64_t begin, std::uint64_t end) {
    return Block{begin, end, m.indptr[begin], m.indptr[end]};
}

// What the decode must produce for `range`, built entry by entry.
struct Reference {
    std::vector<long long> indptr;
    std::vector<long long> indices;
    std::vector<double> values;
    bool canonicalized = false;
};

Reference reference_of(const Stored& m, const Block& range, const Transform& t, bool float_values, bool with_values) {
    Reference ref;
    ref.indptr.push_back(0);
    for (std::uint64_t o = range.outer_begin; o < range.outer_end; ++o) {
        const std::size_t p0 = m.indptr[o], p1 = m.indptr[o + 1];
        std::vector<std::size_t> order;
        bool canonical = true;
        for (std::size_t p = p0; p < p1; ++p) {
            order.push_back(p);
            if (p > p0 && m.indices[p] <= m.indices[p - 1]) canonical = false;
        }
        if (!canonical) {
            ref.canonicalized = true;
            std::stable_sort(order.begin(), order.end(),
                             [&](std::size_t a, std::size_t b) { return m.indices[a] < m.indices[b]; });
        }
        for (std::size_t k = 0; k < order.size();) {
            const long long idx = m.indices[order[k]];
            double sum = 0.0;
            if (float_values) {
                float s = static_cast<float>(m.values[order[k]]);
                for (++k; k < order.size() && m.indices[order[k]] == idx; ++k) s += static_cast<float>(m.values[order[k]]);
                sum = static_cast<double>(s);
            } else {
                double s = m.values[order[k]];
                for (++k; k < order.size() && m.indices[order[k]] == idx; ++k) s += m.values[order[k]];
                sum = s;
            }
            ref.indices.push_back(idx);
            if (!with_values) continue;
            const bool has_transform = !t.row_scale.empty() || t.apply_log1p;
            if (has_transform) {
                const double scale = t.row_scale.empty()
                                         ? 1.0
                                         : t.row_scale[m.fmt == SparseFormat::CSR ? o : static_cast<std::uint64_t>(idx)];
                sum = actionet::lazy_transform_value(sum, scale, t.apply_log1p, t.log_scale);
            }
            ref.values.push_back(sum);
        }
        ref.indptr.push_back(static_cast<long long>(ref.indices.size()));
    }
    return ref;
}

// Empty if `block` is the reference; else what differs.
std::string compare(const DecodedBlock& block, const Stored& m, const Block& range, const Reference& ref,
                    DType index_t, DType value_t, bool with_values) {
    if (!block.valid()) return "block is not valid";
    const SparseView& v = block.view();
    const auto n_slices = static_cast<std::int64_t>(range.slices());
    const auto n_inner = static_cast<std::int64_t>(m.n_inner);
    if (v.fmt != m.fmt) return "format";
    if (v.outer() != n_slices || v.inner() != n_inner) return "shape";
    if (!v.canonical) return "canonical flag";
    if (v.indptr_t != index_t || v.index_t != index_t) return std::string("index dtype ") + actionet::dtype_name(v.index_t);
    if (with_values != block.has_values()) return "has_values";
    if (with_values && v.value_t != value_t) return std::string("value dtype ") + actionet::dtype_name(v.value_t);
    if (block.outer_begin() != range.outer_begin || block.outer_end() != range.outer_end ||
        block.nnz_begin() != range.nnz_begin || block.nnz_end() != range.nnz_end) {
        return "range";
    }
    if (block.canonicalized() != ref.canonicalized) return "canonicalized flag";
    if (v.nnz != static_cast<std::int64_t>(ref.indices.size())) {
        return "nnz " + std::to_string(v.nnz) + ", expected " + std::to_string(ref.indices.size());
    }
    if (block.pattern().values != nullptr || block.pattern().nnz != v.nnz) return "pattern()";
    return actionet::backed::visit_typed(v, [&](const auto* indptr, const auto* indices, const auto* values) -> std::string {
        for (std::int64_t o = 0; o <= n_slices; ++o) {
            if (static_cast<long long>(indptr[o]) != ref.indptr[static_cast<std::size_t>(o)]) {
                return "indptr[" + std::to_string(o) + "]";
            }
        }
        for (std::size_t p = 0; p < ref.indices.size(); ++p) {
            if (static_cast<long long>(indices[p]) != ref.indices[p]) return "indices[" + std::to_string(p) + "]";
            if (!with_values) continue;
            const double got = static_cast<double>(values[p]);
            // Bit for bit (the values under test are never NaN).
            if (std::memcmp(&got, &ref.values[p], sizeof(double)) != 0) {
                return "values[" + std::to_string(p) + "] = " + std::to_string(got) + ", expected " +
                       std::to_string(ref.values[p]);
            }
        }
        return {};
    });
}

// `density` of the entries of each slice; with `messy`, slices are shuffled and some entries
// repeated. Values are integers in [lo, hi], plus a fraction with `fractional`.
Stored random_matrix(SparseFormat fmt, std::uint64_t n_outer, std::uint64_t n_inner, double density, bool messy,
                     double lo, double hi, bool fractional, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    Stored m;
    m.fmt = fmt;
    m.n_outer = n_outer;
    m.n_inner = n_inner;
    m.indptr.push_back(0);
    for (std::uint64_t o = 0; o < n_outer; ++o) {
        std::vector<long long> slice;
        if (unit(rng) > 0.1) {  // one slice in ten is empty
            for (std::uint64_t i = 0; i < n_inner; ++i) {
                if (unit(rng) < density) slice.push_back(static_cast<long long>(i));
            }
        }
        if (messy && !slice.empty()) {
            const std::size_t extra = slice.size() / 3 + (o % 2);
            for (std::size_t e = 0; e < extra; ++e) slice.push_back(slice[rng() % slice.size()]);
            if (o % 4 != 3) std::shuffle(slice.begin(), slice.end(), rng);  // one slice in four stays as it is
        }
        for (long long idx : slice) {
            m.indices.push_back(idx);
            double v = std::floor(lo + unit(rng) * (hi - lo + 1.0));
            if (fractional) v += std::floor(unit(rng) * 64.0) / 64.0;
            m.values.push_back(v);
        }
        m.indptr.push_back(m.indices.size());
    }
    return m;
}

Transform make_transform(const Stored& m, int kind) {
    Transform t;
    const std::uint64_t n_obs = m.fmt == SparseFormat::CSR ? m.n_outer : m.n_inner;
    if (kind == 1 || kind == 3) {
        for (std::uint64_t i = 0; i < n_obs; ++i) t.row_scale.push_back(0.5 + 0.01 * static_cast<double>(i % 97));
    }
    if (kind >= 2) {
        t.apply_log1p = true;
        t.log_scale = 1.0 / std::log(2.0);
    }
    return t;
}

constexpr RawType kIndexTypes[] = {RawType::I8,  RawType::U8,  RawType::I16, RawType::U16,
                                   RawType::I32, RawType::U32, RawType::I64, RawType::U64};
constexpr RawType kValueTypes[] = {RawType::I8,  RawType::U8,  RawType::I16, RawType::U16, RawType::I32,
                                   RawType::U32, RawType::I64, RawType::U64, RawType::F32, RawType::F64};

bool is_signed(RawType t) {
    return t == RawType::I8 || t == RawType::I16 || t == RawType::I32 || t == RawType::I64 || t == RawType::F32 ||
           t == RawType::F64;
}

ExecutionPolicy policy(int threads, bool force_team) {
    ExecutionPolicy pol;
    pol.n_threads = threads;
    if (force_team) pol.min_parallel_work = 1;
    return pol;
}

// ---- Tests ---------------------------------------------------------------------------------

// Every index type and value type, three transforms and none, CSR and CSC, on one thread and on
// a team, for blocks that are the whole matrix, its middle and one slice.
void test_widths_and_transforms(bool messy) {
    std::string failures;
    int cases = 0;
    for (SparseFormat fmt : {SparseFormat::CSR, SparseFormat::CSC}) {
        for (RawType value_type : kValueTypes) {
            const bool floating = bd::raw_is_float(value_type);
            // Values every type under test can hold (not negative: log1p is applied to them);
            // int8 and uint8 indices need a small extent.
            const Stored m = random_matrix(fmt, 37, 100, 0.2, messy, 0.0, 30.0, floating,
                                           11 + static_cast<unsigned>(value_type));
            for (RawType index_type : kIndexTypes) {
                for (int kind = 0; kind < 4; ++kind) {
                    const Transform t = make_transform(m, kind);
                    const bd::DecodeSpec spec = spec_of(m, t);
                    for (const Block& range : {block_of(m, 0, m.n_outer), block_of(m, 5, 29), block_of(m, 8, 9)}) {
                        for (BlockContent content : {BlockContent::Values, BlockContent::Indices}) {
                            const bool with_values = content == BlockContent::Values;
                            const bool float_sum = value_type == RawType::F32;
                            const Reference ref = reference_of(m, range, t, float_sum, with_values);
                            const DType value_t = bd::decoded_value_dtype(value_type, spec.has_transform());
                            for (int threads : {1, 4}) {
                                bd::RawBlock raw = raw_of(m, range, index_type, value_type, with_values);
                                DecodedBlock block;
                                bd::decode_block(raw, spec, content, block, policy(threads, threads > 1));
                                const std::string diff = compare(block, m, range, ref, DType::I32, value_t, with_values);
                                ++cases;
                                if (!diff.empty() && failures.size() < 600) {
                                    failures += "[" + std::string(fmt == SparseFormat::CSR ? "csr" : "csc") + " index " +
                                                std::to_string(static_cast<int>(index_type)) + " value " +
                                                std::to_string(static_cast<int>(value_type)) + " transform " +
                                                std::to_string(kind) + " threads " + std::to_string(threads) + ": " +
                                                diff + "] ";
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    report(failures.empty(),
           std::string(messy ? "non-canonical" : "canonical") + " blocks: " + std::to_string(cases) +
               " decodes (8 index types, 10 value types, 4 transforms, CSR and CSC, values and pattern, 1 and 4 "
               "threads) equal the reference bit for bit",
           failures);
}

// float32 values stay float32 without a transform, and are summed in float32.
void test_value_types() {
    report(bd::decoded_value_dtype(RawType::F32, false) == DType::F32 &&
               bd::decoded_value_dtype(RawType::F32, true) == DType::F64 &&
               bd::decoded_value_dtype(RawType::F64, false) == DType::F64 &&
               bd::decoded_value_dtype(RawType::I32, false) == DType::F64 &&
               bd::decoded_value_dtype(RawType::U8, true) == DType::F64,
           "decoded values: float32 only for float32 without a transform");

    // Three duplicates whose float32 sum depends on the order and differs from the float64 sum.
    Stored m;
    m.n_outer = 1;
    m.n_inner = 10;
    m.indptr = {0, 4};
    m.indices = {7, 7, 2, 7};
    m.values = {16777216.0, 1.0, 5.0, 1.0};  // 2^24 + 1 + 1: float32 gives 2^24, float64 2^24 + 2
    const Block range = block_of(m, 0, 1);
    const Transform none;
    bd::RawBlock raw32 = raw_of(m, range, RawType::I32, RawType::F32, true);
    DecodedBlock b32;
    bd::decode_block(raw32, spec_of(m, none), BlockContent::Values, b32, policy(1, false));
    bd::RawBlock raw64 = raw_of(m, range, RawType::I32, RawType::F64, true);
    DecodedBlock b64;
    bd::decode_block(raw64, spec_of(m, none), BlockContent::Values, b64, policy(1, false));
    const bool ok32 = b32.valid() && b32.view().value_t == DType::F32 && b32.view().nnz == 2 &&
                      static_cast<const float*>(b32.view().values)[0] == 5.0f &&
                      static_cast<const float*>(b32.view().values)[1] == 16777216.0f;
    const bool ok64 = b64.valid() && b64.view().value_t == DType::F64 && b64.view().nnz == 2 &&
                      static_cast<const double*>(b64.view().values)[1] == 16777218.0;
    report(ok32 && ok64 && b32.canonicalized() && b64.canonicalized(),
           "duplicates are summed in stored order, in float32 for float32 values and in float64 otherwise");

    // The sum comes before the transform: log1p(a + b), not log1p(a) + log1p(b).
    Transform log;
    log.apply_log1p = true;
    bd::RawBlock raw_log = raw_of(m, range, RawType::I32, RawType::F64, true);
    DecodedBlock b_log;
    bd::decode_block(raw_log, spec_of(m, log), BlockContent::Values, b_log, policy(1, false));
    report(b_log.valid() && static_cast<const double*>(b_log.view().values)[1] == std::log1p(16777218.0) &&
               static_cast<const double*>(b_log.view().values)[0] == std::log1p(5.0),
           "duplicates are summed before the lazy transform");
}

// Explicit zeros are kept, also when they are the sum of duplicates.
void test_explicit_zeros() {
    Stored m;
    m.n_outer = 2;
    m.n_inner = 6;
    m.indptr = {0, 3, 6};
    m.indices = {1, 3, 4, 5, 2, 5};
    m.values = {0.0, 2.0, 0.0, 3.0, 0.0, -3.0};
    const Block range = block_of(m, 0, 2);
    const Transform none;
    bd::RawBlock raw = raw_of(m, range, RawType::I64, RawType::F64, true);
    DecodedBlock block;
    bd::decode_block(raw, spec_of(m, none), BlockContent::Values, block, policy(1, false));
    const Reference ref = reference_of(m, range, none, false, true);
    const std::string diff = compare(block, m, range, ref, DType::I32, DType::F64, true);
    report(diff.empty() && block.view().nnz == 5 && ref.values[4] == 0.0,
           "explicit zeros stay, and duplicates that cancel leave an explicit zero", diff);
}

// Index types of the decoded block, and the arrays that are decoded in the buffers of the read.
void test_index_types_and_buffers() {
    constexpr std::uint64_t int32_max = std::numeric_limits<std::int32_t>::max();
    report(bd::decoded_index_dtype(int32_max, int32_max) == DType::I32 &&
               bd::decoded_index_dtype(int32_max + 1, 10) == DType::I64 &&
               bd::decoded_index_dtype(10, int32_max + 1) == DType::I64,
           "decoded indices: int32 when the inner extent and the block's nonzeros fit, else int64");

    // An inner extent above int32: int32 indices in the file are widened, int64 ones used in place.
    Stored wide = random_matrix(SparseFormat::CSR, 20, 50, 0.3, false, 0.0, 9.0, false, 5);
    wide.n_inner = int32_max + 11;
    wide.indices[3] = static_cast<long long>(int32_max) + 5;  // the largest entry of its slice
    {
        // Keep the slice sorted: move the large index to the end of its slice.
        std::size_t o = 0;
        while (wide.indptr[o + 1] <= 3) ++o;
        std::sort(wide.indices.begin() + static_cast<std::ptrdiff_t>(wide.indptr[o]),
                  wide.indices.begin() + static_cast<std::ptrdiff_t>(wide.indptr[o + 1]));
    }
    const Transform none;
    const Block all = block_of(wide, 0, wide.n_outer);
    const Reference ref = reference_of(wide, all, none, false, true);
    bd::RawBlock raw64 = raw_of(wide, all, RawType::I64, RawType::F64, true);
    const void* read_indices = raw64.indices.data();
    const void* read_values = raw64.values.data();
    DecodedBlock block64;
    bd::decode_block(raw64, spec_of(wide, none), BlockContent::Values, block64, policy(1, false));
    std::string diff = compare(block64, wide, all, ref, DType::I64, DType::F64, true);
    const bool in_place = block64.view().indices == read_indices && block64.view().values == read_values &&
                          raw64.indices.data() != read_indices && raw64.values.data() != read_values;
    report(diff.empty() && in_place, "int64 indices and float64 values are decoded in the buffers of the read", diff);

    // Recycling hands the buffers back and leaves the block empty.
    bd::recycle_buffers(block64, raw64);
    report(!block64.valid() && raw64.indices.data() == read_indices && raw64.values.data() == read_values,
           "recycle_buffers returns the buffers of the read and invalidates the block");

    // uint32 in the file, extent above int32: widened to int64 in a buffer of the block.
    Stored u32 = wide;
    u32.n_inner = int32_max + 11;
    for (long long& idx : u32.indices) idx = std::min<long long>(idx, 4000000000LL);
    const Reference ref_u = reference_of(u32, all, none, false, true);
    bd::RawBlock raw_u = raw_of(u32, all, RawType::U32, RawType::I16, true);
    const void* read_u = raw_u.indices.data();
    DecodedBlock block_u;
    bd::decode_block(raw_u, spec_of(u32, none), BlockContent::Values, block_u, policy(1, false));
    diff = compare(block_u, u32, all, ref_u, DType::I64, DType::F64, true);
    report(diff.empty() && block_u.view().indices != read_u && raw_u.indices.data() == read_u,
           "uint32 indices are widened to int64 when the inner extent needs it, outside the buffer of the read", diff);

    // int64 values have the width of float64: converted in the buffer of the read.
    const Stored ints = random_matrix(SparseFormat::CSC, 12, 40, 0.3, false, -9.0, 9.0, false, 8);
    const Block ints_all = block_of(ints, 0, ints.n_outer);
    bd::RawBlock raw_i = raw_of(ints, ints_all, RawType::I32, RawType::I64, true);
    const void* read_i = raw_i.values.data();
    DecodedBlock block_i;
    bd::decode_block(raw_i, spec_of(ints, none), BlockContent::Values, block_i, policy(1, false));
    diff = compare(block_i, ints, ints_all, reference_of(ints, ints_all, none, false, true), DType::I32, DType::F64, true);
    report(diff.empty() && block_i.view().values == read_i, "int64 values are converted to float64 in place", diff);

    // A second decode into the same block reuses its buffers.
    bd::recycle_buffers(block_i, raw_i);
    const void* indptr_before = nullptr;
    {
        bd::RawBlock again = raw_of(ints, ints_all, RawType::I32, RawType::I64, true);
        bd::decode_block(again, spec_of(ints, none), BlockContent::Values, block_i, policy(1, false));
        indptr_before = block_i.view().indptr;
        bd::recycle_buffers(block_i, again);
        bd::RawBlock third = raw_of(ints, block_of(ints, 2, 7), RawType::I32, RawType::I64, true);
        bd::decode_block(third, spec_of(ints, none), BlockContent::Values, block_i, policy(1, false));
    }
    report(block_i.valid() && block_i.view().indptr == indptr_before && block_i.outer_begin() == 2,
           "a block keeps its buffers for the next decode");

    // Moving a block leaves the source empty.
    DecodedBlock moved = std::move(block_i);
    report(moved.valid() && !block_i.valid() && block_i.view().indptr == nullptr && moved.decoded_bytes() > 0 &&
               moved.capacity_bytes() >= moved.decoded_bytes(),
           "a moved-from block is empty");
}

// Invalid indices: the messages of the operators, for every index type and on a team.
void test_index_errors() {
    const Transform none;
    std::string failures;
    for (RawType index_type : kIndexTypes) {
        for (int threads : {1, 4}) {
            const Stored good = random_matrix(SparseFormat::CSR, 300, 100, 0.2, false, 0.0, 9.0, false, 3);
            const Block all = block_of(good, 0, good.n_outer);
            const auto decode = [&](const Stored& m) {
                return thrown_by([&] {
                    bd::RawBlock raw = raw_of(m, all, index_type, RawType::F64, true);
                    DecodedBlock block;
                    bd::decode_block(raw, spec_of(m, none), BlockContent::Values, block, policy(threads, threads > 1));
                });
            };
            const std::size_t mid = good.indices.size() / 2;
            Stored large = good;
            large.indices[mid] = 100;  // the inner extent
            Stored negative = good;
            negative.indices[mid + 50] = -1;
            Stored both = large;
            both.indices[7] = -3;
            const std::string name = " (index type " + std::to_string(static_cast<int>(index_type)) + ", threads " +
                                     std::to_string(threads) + ") ";
            if (!decode(good).empty()) failures += "valid block throws" + name;
            if (decode(large) != "Sparse index exceeds minor-axis bounds") failures += "too large: '" + decode(large) + "'" + name;
            if (is_signed(index_type)) {
                if (decode(negative) != "Sparse indices contain a negative value") failures += "negative" + name;
                if (decode(both) != "Sparse indices contain a negative value") failures += "negative and too large" + name;
            }
        }
    }
    report(failures.empty(), "a negative index and an index outside the inner extent throw, the negative one first",
           failures);

    // The largest value of a narrow unsigned type is valid when the extent allows it.
    Stored edge;
    edge.n_outer = 1;
    edge.n_inner = 300;
    edge.indptr = {0, 2};
    edge.indices = {3, 255};
    edge.values = {1.0, 2.0};
    const Block one = block_of(edge, 0, 1);
    bd::RawBlock raw = raw_of(edge, one, RawType::U8, RawType::F64, true);
    DecodedBlock block;
    const std::string message = thrown_by([&] {
        bd::decode_block(raw, spec_of(edge, none), BlockContent::Values, block, policy(1, false));
    });
    report(message.empty() && block.valid() && static_cast<const std::int32_t*>(block.view().indices)[1] == 255,
           "uint8 index 255 is valid for an inner extent of 300", message);

    // A block left by a decode that threw is not valid, and its buffers can be recycled.
    Stored bad = edge;
    bad.indices[1] = 400;
    bd::RawBlock raw_bad = raw_of(bad, one, RawType::I32, RawType::F64, true);
    const void* read = raw_bad.indices.data();
    const std::string thrown = thrown_by([&] {
        bd::decode_block(raw_bad, spec_of(bad, none), BlockContent::Values, block, policy(1, false));
    });
    bd::recycle_buffers(block, raw_bad);
    report(thrown == "Sparse index exceeds minor-axis bounds" && !block.valid() && raw_bad.indices.data() == read,
           "a decode that throws leaves no block, and the buffers of the read go back");
}

// Arguments that do not fit together.
void test_arguments() {
    const Stored m = random_matrix(SparseFormat::CSR, 10, 20, 0.3, false, 0.0, 9.0, false, 2);
    const Transform none;
    const bd::DecodeSpec spec = spec_of(m, none);
    const auto decode = [&](Block range, bool read_values, BlockContent content) {
        return thrown_by([&] {
            bd::RawBlock raw = raw_of(m, block_of(m, 2, 6), RawType::I32, RawType::F64, read_values);
            raw.range = range;
            DecodedBlock block;
            bd::decode_block(raw, spec, content, block, policy(1, false));
        });
    };
    Block shifted = block_of(m, 2, 6);
    shifted.nnz_begin += 1;
    Block beyond = block_of(m, 2, 6);
    beyond.outer_end = 11;
    report(decode(block_of(m, 2, 6), true, BlockContent::Values).empty() &&
               decode(block_of(m, 2, 6), false, BlockContent::Indices).empty() &&
               decode(block_of(m, 2, 6), true, BlockContent::Indices).empty() &&
               decode(shifted, true, BlockContent::Values).rfind("invalid_argument", 0) == 0 &&
               decode(beyond, true, BlockContent::Values).rfind("invalid_argument", 0) == 0 &&
               decode(block_of(m, 2, 6), false, BlockContent::Values).rfind("invalid_argument", 0) == 0,
           "a range that does not match the offsets, and values asked of a pattern read, throw invalid_argument");

    // Empty blocks and empty slices.
    DecodedBlock block;
    bd::RawBlock empty = raw_of(m, block_of(m, 4, 4), RawType::I32, RawType::F64, true);
    bd::decode_block(empty, spec, BlockContent::Values, block, policy(4, true));
    const bool ok_empty = block.valid() && block.view().nnz == 0 && block.view().outer() == 0 && block.has_values() &&
                          static_cast<const std::int32_t*>(block.view().indptr)[0] == 0;
    report(ok_empty, "a block without slices decodes to an empty view that still has values");
}

// Large blocks: the team gives the bits of one thread, for canonical and non-canonical input.
void test_team_equals_serial() {
    std::string failures;
    for (bool messy : {false, true}) {
        for (SparseFormat fmt : {SparseFormat::CSR, SparseFormat::CSC}) {
            const Stored m = random_matrix(fmt, 4000, 500, 0.08, messy, 0.0, 40.0, true, 17);
            const Transform t = make_transform(m, 3);
            const bd::DecodeSpec spec = spec_of(m, t);
            const Block all = block_of(m, 0, m.n_outer);
            const Reference ref = reference_of(m, all, t, false, true);
            for (int threads : {1, 2, 7, 16}) {
                bd::RawBlock raw = raw_of(m, all, RawType::I32, RawType::F64, true);
                DecodedBlock block;
                // Default threshold: log1p runs on the team from 10,923 nonzeros on.
                bd::decode_block(raw, spec, BlockContent::Values, block, policy(threads, false));
                const std::string diff = compare(block, m, all, ref, DType::I32, DType::F64, true);
                if (!diff.empty()) failures += "[" + std::to_string(threads) + " threads: " + diff + "] ";
            }
        }
    }
    report(failures.empty(), "blocks of 160,000 nonzeros: 1, 2, 7 and 16 threads give the same bits", failures);

    ExecutionPolicy pol;
    bd::RawBlock probe;
    probe.index_type = RawType::I32;
    probe.value_type = RawType::F64;
    bd::DecodeSpec plain;
    plain.n_inner = 1000;
    bd::DecodeSpec log = plain;
    log.apply_log1p = true;
    bd::RawBlock converted;
    converted.index_type = RawType::I32;
    converted.value_type = RawType::I32;
    report(bd::decode_units_per_entry(probe, plain, BlockContent::Values) == 1 &&
               bd::decode_units_per_entry(probe, log, BlockContent::Values) == 24 &&
               bd::decode_units_per_entry(probe, log, BlockContent::Indices) == 1 &&
               bd::decode_units_per_entry(converted, plain, BlockContent::Values) == 4 &&
               bd::decode_min_parallel_nnz(1, pol) == 262144 && bd::decode_min_parallel_nnz(4, pol) == 65536 &&
               bd::decode_min_parallel_nnz(24, pol) == 10923,
           "team threshold: 262144 nonzeros for checks alone, 65536 with a conversion, 10923 with log1p");
}

// A cancelled decode throws Cancelled and leaves no block.
void test_cancellation() {
    const Stored m = random_matrix(SparseFormat::CSR, 4000, 500, 0.08, false, 0.0, 40.0, true, 19);
    const Transform t = make_transform(m, 2);
    const Block all = block_of(m, 0, m.n_outer);
    const actionet::CancellationToken token([] { return true; }, std::chrono::milliseconds(0));
    ExecutionPolicy pol = policy(4, true);
    pol.cancel = &token;
    bd::RawBlock raw = raw_of(m, all, RawType::I32, RawType::F64, true);
    DecodedBlock block;
    bool cancelled = false;
    try {
        bd::decode_block(raw, spec_of(m, t), BlockContent::Values, block, pol);
    } catch (const actionet::Cancelled&) {
        cancelled = true;
    }
    report(cancelled && !block.valid(), "a cancelled decode throws Cancelled and leaves no block");
}

} // anonymous namespace

int main() {
    std::fprintf(stderr, "Running block decode tests\n");

    test_widths_and_transforms(false);
    test_widths_and_transforms(true);
    test_value_types();
    test_explicit_zeros();
    test_index_types_and_buffers();
    test_index_errors();
    test_arguments();
    test_team_equals_serial();
    test_cancellation();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
