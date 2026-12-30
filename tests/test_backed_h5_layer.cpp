// The HDF5 layer of the backed operators: guarded sections and the outer
// lock (io/h5_guard.hpp), the readers that own the HDF5 identifiers
// (src/io/backed_h5ad/chunk_reader.hpp), one file open per operator,
// constructors that leave no identifier open when they throw, and the block
// source of the sparse operator with its visitor (for_each_block).

#include "io/backed_h5ad/backed_dense_matrix_operator.hpp"
#include "io/backed_h5ad/backed_sparse_matrix_operator.hpp"
#include "io/backed_h5ad/create_backed_operator.hpp"
#include "io/backed_h5ad/h5ad_matrix_io.hpp"
#include "io/h5_guard.hpp"

// Private header of the library (see tests/CMakeLists.txt).
#include "chunk_reader.hpp"

#include <hdf5.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using actionet::h5::H5Guard;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// ---- fixture ----------------------------------------------------------

constexpr std::size_t kRows = 6;
constexpr std::size_t kCols = 5;

// Row-major values of the fixture matrix.
const std::vector<float>& fixture_dense() {
    static const std::vector<float> values = {
        0.0f, 1.5f,  0.0f, 2.5f, 0.0f,
        0.0f, 0.0f,  0.0f, 0.0f, 0.0f,
        -1.0f, 0.0f, 4.0f, 0.0f, 0.25f,
        0.0f, 0.0f,  0.0f, 0.0f, 8.0f,
        3.0f, 7.0f,  0.0f, 0.0f, 0.0f,
        0.0f, 0.0f,  9.0f, 0.0f, 0.0f,
    };
    return values;
}

struct Compressed {
    std::vector<float> data;
    std::vector<long long> indices;
    std::vector<long long> indptr;
};

Compressed compress(bool csr) {
    const auto& dense = fixture_dense();
    Compressed out;
    const std::size_t major = csr ? kRows : kCols;
    const std::size_t minor = csr ? kCols : kRows;
    out.indptr.push_back(0);
    for (std::size_t a = 0; a < major; ++a) {
        for (std::size_t b = 0; b < minor; ++b) {
            const float value = csr ? dense[a * kCols + b] : dense[b * kCols + a];
            if (value != 0.0f) {
                out.data.push_back(value);
                out.indices.push_back(static_cast<long long>(b));
            }
        }
        out.indptr.push_back(static_cast<long long>(out.data.size()));
    }
    return out;
}

void write_string_attr(hid_t object, const char* name, const char* value) {
    const hid_t type = H5Tcopy(H5T_C_S1);
    H5Tset_size(type, H5T_VARIABLE);
    H5Tset_cset(type, H5T_CSET_UTF8);
    const hid_t space = H5Screate(H5S_SCALAR);
    const hid_t attr = H5Acreate2(object, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
    require(attr >= 0 && H5Awrite(attr, type, &value) >= 0, "failed to write a string attribute");
    H5Aclose(attr);
    H5Sclose(space);
    H5Tclose(type);
}

void write_1d(hid_t parent, const char* name, hid_t file_type, hid_t memory_type, const void* values,
              std::size_t count, hsize_t chunk) {
    const hsize_t dims[1] = {count};
    const hid_t space = H5Screate_simple(1, dims, nullptr);
    hid_t dcpl = H5P_DEFAULT;
    if (chunk > 0 && count > 0) {
        dcpl = H5Pcreate(H5P_DATASET_CREATE);
        const hsize_t chunks[1] = {chunk};
        H5Pset_chunk(dcpl, 1, chunks);
    }
    const hid_t dataset = H5Dcreate2(parent, name, file_type, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    require(dataset >= 0, std::string("failed to create dataset ") + name);
    if (count > 0) {
        require(H5Dwrite(dataset, memory_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) >= 0,
                std::string("failed to write dataset ") + name);
    }
    H5Dclose(dataset);
    if (dcpl != H5P_DEFAULT) {
        H5Pclose(dcpl);
    }
    H5Sclose(space);
}

struct SparseLayout {
    hid_t data_type = H5T_IEEE_F32LE;
    hid_t indices_type = H5T_STD_I32LE;
    hid_t indptr_type = H5T_STD_I64LE;
    hsize_t chunk = 4;                        // 0: contiguous
    const char* encoding = nullptr;           // default: by orientation
    bool with_indices = true;
};

void write_sparse(hid_t file, const char* path, bool csr, const Compressed& m, const SparseLayout& layout = {}) {
    const hid_t group = H5Gcreate2(file, path, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    require(group >= 0, std::string("failed to create group ") + path);
    write_string_attr(group, "encoding-type", layout.encoding != nullptr ? layout.encoding
                                                  : (csr ? "csr_matrix" : "csc_matrix"));
    write_string_attr(group, "encoding-version", "0.1.0");
    const long long shape[2] = {static_cast<long long>(kRows), static_cast<long long>(kCols)};
    const hsize_t shape_dims[1] = {2};
    const hid_t shape_space = H5Screate_simple(1, shape_dims, nullptr);
    const hid_t shape_attr = H5Acreate2(group, "shape", H5T_STD_I64LE, shape_space, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(shape_attr, H5T_NATIVE_LLONG, shape);
    H5Aclose(shape_attr);
    H5Sclose(shape_space);
    write_1d(group, "data", layout.data_type, H5T_NATIVE_FLOAT, m.data.data(), m.data.size(), layout.chunk);
    if (layout.with_indices) {
        write_1d(group, "indices", layout.indices_type, H5T_NATIVE_LLONG, m.indices.data(), m.indices.size(),
                 layout.chunk);
    }
    write_1d(group, "indptr", layout.indptr_type, H5T_NATIVE_LLONG, m.indptr.data(), m.indptr.size(), 0);
    H5Gclose(group);
}

void write_dense(hid_t file, const char* path, hid_t file_type, bool chunked) {
    const hsize_t dims[2] = {kRows, kCols};
    const hid_t space = H5Screate_simple(2, dims, nullptr);
    hid_t dcpl = H5P_DEFAULT;
    if (chunked) {
        dcpl = H5Pcreate(H5P_DATASET_CREATE);
        const hsize_t chunks[2] = {2, 3};
        H5Pset_chunk(dcpl, 2, chunks);
    }
    const hid_t dataset = H5Dcreate2(file, path, file_type, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    require(dataset >= 0, std::string("failed to create dense matrix ") + path);
    require(H5Dwrite(dataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, fixture_dense().data()) >= 0,
            "failed to write a dense matrix");
    write_string_attr(dataset, "encoding-type", "array");
    write_string_attr(dataset, "encoding-version", "0.2.0");
    H5Dclose(dataset);
    if (dcpl != H5P_DEFAULT) {
        H5Pclose(dcpl);
    }
    H5Sclose(space);
}

void write_fixture(const std::string& path) {
    const hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    require(file >= 0, "failed to create the fixture file");
    const Compressed csr = compress(true);
    const Compressed csc = compress(false);
    write_sparse(file, "/csr", true, csr);
    SparseLayout wide;
    wide.data_type = H5T_IEEE_F64LE;
    wide.indices_type = H5T_STD_U64LE;
    wide.chunk = 0;
    write_sparse(file, "/csc", false, csc, wide);
    SparseLayout narrow;
    narrow.data_type = H5T_STD_I16LE;
    narrow.indices_type = H5T_STD_U16LE;
    write_sparse(file, "/csr_int16", true, csr, narrow);
    SparseLayout no_indices;
    no_indices.with_indices = false;
    write_sparse(file, "/missing_indices", true, csr, no_indices);
    SparseLayout coo;
    coo.encoding = "coo_matrix";
    write_sparse(file, "/wrong_encoding", true, csr, coo);
    Compressed negative = csr;
    negative.indices[3] = -1;
    SparseLayout signed64;
    signed64.indices_type = H5T_STD_I64LE;
    write_sparse(file, "/negative_index", true, negative, signed64);
    Compressed large = csr;
    large.indices[3] = static_cast<long long>(kCols);
    write_sparse(file, "/large_index", true, large);
    write_dense(file, "/dense", H5T_IEEE_F32LE, true);
    write_dense(file, "/dense_f64", H5T_IEEE_F64LE, false);
    write_dense(file, "/dense_i32", H5T_STD_I32LE, false);
    H5Fclose(file);
}

// Identifiers that are open in the whole library, for every file.
long long open_objects() {
    const ssize_t count = H5Fget_obj_count(static_cast<hid_t>(H5F_OBJ_ALL), H5F_OBJ_ALL);
    require(count >= 0, "H5Fget_obj_count failed");
    return static_cast<long long>(count);
}

std::string thrown_by(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

void expect_throw(const std::string& what, const std::string& fragment, const std::function<void()>& call) {
    const std::string message = thrown_by(call);
    require(!message.empty(), what + ": did not throw");
    require(message.find(fragment) != std::string::npos,
            what + ": unexpected message '" + message + "', expected '" + fragment + "'");
}

// ---- guarded sections and the outer lock --------------------------------

// True if no thread holds the mutex. Asked from another thread, because the
// mutex is recursive.
bool mutex_is_free() {
    bool free = false;
    std::thread probe([&] {
        std::recursive_mutex& mutex = actionet::h5::h5_global_mutex();
        free = mutex.try_lock();
        if (free) {
            mutex.unlock();
        }
    });
    probe.join();
    return free;
}

struct RecordingLock {
    std::string name;
    int held = 0;
    int acquired = 0;
    int released = 0;
    bool mutex_free_at_acquire = true;
    bool mutex_free_at_release = true;
    std::vector<std::string>* log = nullptr;

    static void acquire(void* context) {
        auto& self = *static_cast<RecordingLock*>(context);
        self.mutex_free_at_acquire = self.mutex_free_at_acquire && mutex_is_free();
        ++self.held;
        ++self.acquired;
        if (self.log != nullptr) {
            self.log->push_back(self.name + ":acquire");
        }
    }
    static void release(void* context) {
        auto& self = *static_cast<RecordingLock*>(context);
        self.mutex_free_at_release = self.mutex_free_at_release && mutex_is_free();
        --self.held;
        ++self.released;
        if (self.log != nullptr) {
            self.log->push_back(self.name + ":release");
        }
    }
    actionet::h5::OuterLock outer() { return actionet::h5::OuterLock{&acquire, &release, this}; }
};

void check_guard_and_outer_lock(const std::string& path) {
    using actionet::h5::guard_counters;

    require(!actionet::h5::has_outer_lock(), "an outer lock is installed at the start");
    require(mutex_is_free(), "the mutex is held at the start");

    // Without an outer lock: the guard holds the mutex, and guards nest.
    {
        const auto before = guard_counters();
        {
            const H5Guard guard;
            require(!mutex_is_free(), "a guard does not hold the mutex");
            {
                const H5Guard nested;
                const H5Guard nested_again;
                require(!mutex_is_free(), "a nested guard released the mutex");
            }
            require(!mutex_is_free(), "the end of a nested guard released the mutex");
        }
        require(mutex_is_free(), "the mutex is still held after the guard");
        const auto after = guard_counters();
        require(after.guarded_sections == before.guarded_sections + 1,
                "nested guards were counted as sections of their own");
        require(after.outer_lock_sections == before.outer_lock_sections,
                "a section without an outer lock was counted as one with it");
    }

    bool rejected = false;
    try {
        actionet::h5::set_outer_lock(actionet::h5::OuterLock{});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && !actionet::h5::has_outer_lock(), "an outer lock without functions was accepted");

    // With an outer lock: acquired before the mutex, released after it, once
    // per outermost guard.
    std::vector<std::string> log;
    RecordingLock first;
    first.name = "first";
    first.log = &log;
    actionet::h5::set_outer_lock(first.outer());
    require(actionet::h5::has_outer_lock(), "set_outer_lock did not install the lock");
    {
        const auto before = guard_counters();
        {
            const H5Guard guard;
            require(first.held == 1 && !mutex_is_free(), "the guard holds the outer lock and the mutex");
            {
                const H5Guard nested;
                require(first.acquired == 1, "a nested guard took the outer lock again");
            }
            require(first.released == 0 && !mutex_is_free(), "a nested guard released the outer lock or the mutex");
        }
        {
            const H5Guard guard;
        }
        const auto after = guard_counters();
        require(after.guarded_sections == before.guarded_sections + 2 &&
                    after.outer_lock_sections == before.outer_lock_sections + 2,
                "two sections with the outer lock were not counted as two");
    }
    require(first.acquired == 2 && first.released == 2 && first.held == 0, "the outer lock is not balanced");
    require(first.mutex_free_at_acquire, "the outer lock was acquired while the mutex was held");
    require(first.mutex_free_at_release, "the outer lock was released while the mutex was held");
    require(log == std::vector<std::string>({"first:acquire", "first:release", "first:acquire", "first:release"}),
            "unexpected order of outer lock calls");

    // Library calls take it: one open is several sections, each balanced.
    {
        const int acquired_before = first.acquired;
        const auto op = actionet::createBackedOperator(path, "/csr", 2);
        arma::vec y;
        op->matvec(arma::ones<arma::vec>(kCols), y);
        require(first.acquired > acquired_before, "opening and reading an operator took no outer lock");
        require(first.held == 0, "the outer lock is held between the calls of an operator");
    }
    require(first.acquired == first.released && first.held == 0, "the outer lock is not balanced after an operator");

    // Released when a guarded call throws: a check inside the section, and a
    // read that HDF5 refuses.
    {
        const int acquired_before = first.acquired;
        expect_throw("inspect_matrix of a missing path", "H5AD matrix path does not exist",
                     [&] { actionet::h5ad::inspect_matrix(path, "/no_such_matrix"); });
        const auto reader = actionet::detail::h5::SparseChunkReader::open(path, "/csr", "test");
        std::vector<float> buffer(64, 0.0f);
        expect_throw("a read beyond the dataset", "Failed to read sparse data slice",
                     [&] { reader->read_data_native(1000, 8, buffer.data()); });
        require(first.acquired > acquired_before, "the failing calls took no outer lock");
        require(first.held == 0 && mutex_is_free(), "a throwing guarded call left a lock held");
    }
    require(first.acquired == first.released, "the outer lock is not balanced after the failing calls");
    require(first.mutex_free_at_acquire && first.mutex_free_at_release, "lock order broken in library calls");

    // A section that is open keeps the lock it started with.
    RecordingLock second;
    second.name = "second";
    second.log = &log;
    log.clear();
    {
        const H5Guard guard;
        actionet::h5::set_outer_lock(second.outer());
        {
            const H5Guard nested;
        }
    }
    require(log == std::vector<std::string>({"first:acquire", "first:release"}),
            "a section did not release the outer lock it started with");
    {
        const H5Guard guard;
        actionet::h5::clear_outer_lock();
    }
    require(second.acquired == 1 && second.released == 1 && second.held == 0,
            "the replaced outer lock is not balanced");
    require(!actionet::h5::has_outer_lock(), "clear_outer_lock left a lock installed");
    {
        const H5Guard guard;
    }
    require(second.acquired == 1, "a cleared outer lock was taken");

    // Contention: the outer lock is a real mutex, taken first. Sections of
    // different threads never overlap, and nothing deadlocks.
    struct Contended {
        std::mutex outer;
        static void acquire(void* context) { static_cast<Contended*>(context)->outer.lock(); }
        static void release(void* context) { static_cast<Contended*>(context)->outer.unlock(); }
    } contended;
    actionet::h5::set_outer_lock(actionet::h5::OuterLock{&Contended::acquire, &Contended::release, &contended});
    std::atomic<int> inside{0};
    std::atomic<bool> overlap{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            for (int i = 0; i < 300; ++i) {
                if ((i + t) % 3 == 0) {
                    const H5Guard guard;
                    if (inside.fetch_add(1) != 0) {
                        overlap = true;
                    }
                    {
                        const H5Guard nested;
                    }
                    inside.fetch_sub(1);
                } else {
                    // The same through the library: each of its sections is exclusive too.
                    actionet::h5ad::inspect_matrix(path, (i % 2 == 0) ? "/csr" : "/dense");
                }
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    actionet::h5::clear_outer_lock();
    require(!overlap, "two threads were inside a guarded section at the same time");
    require(mutex_is_free() && contended.outer.try_lock(), "a lock is held after the threads ended");
    contended.outer.unlock();
}

// ---- readers ------------------------------------------------------------

void check_readers(const std::string& path) {
    using actionet::detail::h5::DenseSlabReader;
    using actionet::detail::h5::NumericType;
    using actionet::detail::h5::SparseChunkReader;

    const Compressed csr = compress(true);
    const Compressed csc = compress(false);
    const std::size_t nnz = csr.data.size();

    {
        const auto reader = SparseChunkReader::open(path, "/csr", "test");
        require(reader->is_csr() && reader->info().rows == kRows && reader->info().cols == kCols &&
                    reader->info().nnz == nnz,
                "csr reader: wrong description");
        require(reader->data_type().kind == NumericType::Kind::Float && reader->data_type().bytes == 4,
                "csr reader: data is not reported as float32");
        require(reader->indices_type().kind == NumericType::Kind::Integer && reader->indices_type().bytes == 4 &&
                    reader->indices_type().is_signed && reader->indices_are_signed(),
                "csr reader: indices are not reported as int32");
        require(reader->data_item_size() == 4 && reader->indices_item_size() == 4, "csr reader: stored widths");
        require(reader->data_layout() == H5D_CHUNKED && reader->data_io_block_elements() == 4,
                "csr reader: layout of data");
        require(reader->indptr().size() == kRows + 1, "csr reader: indptr length");
        for (std::size_t i = 0; i <= kRows; ++i) {
            require(reader->indptr()[i] == static_cast<std::uint64_t>(csr.indptr[i]), "csr reader: indptr values");
        }

        // Native width, into the caller's buffers, for every range.
        for (std::size_t start = 0; start <= nnz; ++start) {
            for (std::size_t count = 0; start + count <= nnz; ++count) {
                std::vector<float> data(count + 1, -7.0f);
                std::vector<std::int32_t> indices(count + 1, -7);
                reader->read_data_native(start, count, data.data());
                reader->read_indices_native(start, count, indices.data());
                require(data[count] == -7.0f && indices[count] == -7, "a native read wrote past its range");
                for (std::size_t i = 0; i < count; ++i) {
                    require(data[i] == csr.data[start + i] && indices[i] == csr.indices[start + i],
                            "csr reader: native read differs from the file");
                }
            }
        }

        // Both in one guarded section.
        {
            std::vector<float> data(nnz, 0.0f);
            std::vector<std::int32_t> indices(nnz, 0);
            const auto before = actionet::h5::guard_counters().guarded_sections;
            reader->read_chunk_native(1, nnz - 1, data.data(), indices.data());
            require(actionet::h5::guard_counters().guarded_sections == before + 1,
                    "read_chunk_native is not one guarded section");
            for (std::size_t i = 0; i + 1 < nnz; ++i) {
                require(data[i] == csr.data[1 + i] && indices[i] == csr.indices[1 + i],
                        "csr reader: read_chunk_native differs from the file");
            }
            reader->read_data_native(1, nnz - 1, data.data());
            reader->read_indices_native(1, nnz - 1, indices.data());
            require(actionet::h5::guard_counters().guarded_sections == before + 3,
                    "a native read is not one guarded section");
        }

        // Converting reads: what the operators use.
        std::vector<double> as_double;
        reader->read_data_double(2, 5, as_double);
        const auto as_u64 = reader->read_indices(2, 5);
        const auto as_i32 = reader->read_indices_as<std::int32_t>(2, 5, "test");
        const auto as_u64_raw = reader->read_indices_as<std::uint64_t>(2, 5, "test");
        require(as_double.size() == 5 && as_u64.size() == 5 && as_i32.size() == 5 && as_u64_raw.size() == 5,
                "csr reader: converting reads have the wrong length");
        for (std::size_t i = 0; i < 5; ++i) {
            require(as_double[i] == static_cast<double>(csr.data[2 + i]), "csr reader: read_data_double");
            require(as_u64[i] == static_cast<std::uint64_t>(csr.indices[2 + i]) &&
                        as_i32[i] == csr.indices[2 + i] && as_u64_raw[i] == as_u64[i],
                    "csr reader: converted indices");
        }
        std::vector<double> points;
        reader->read_data_points_double({0, 4, 8}, points);
        require(points.size() == 3 && points[0] == csr.data[0] && points[1] == csr.data[4] &&
                    points[2] == csr.data[8],
                "csr reader: point read");
        reader->read_data_double(3, 0, as_double);
        require(as_double.empty() && reader->read_indices(3, 0).empty(), "csr reader: empty reads");
    }

    {
        const auto reader = SparseChunkReader::open(path, "/csc", "test");
        require(!reader->is_csr(), "csc reader: orientation");
        require(reader->data_type().kind == NumericType::Kind::Float && reader->data_type().bytes == 8,
                "csc reader: data is not reported as float64");
        require(reader->indices_type().bytes == 8 && !reader->indices_type().is_signed,
                "csc reader: indices are not reported as uint64");
        require(reader->data_layout() == H5D_CONTIGUOUS &&
                    reader->data_io_block_elements() == actionet::detail::h5::kOperatorSieveBytes / 8,
                "csc reader: layout of data");
        std::vector<double> data(nnz);
        std::vector<std::uint64_t> indices(nnz);
        reader->read_data_native(0, nnz, data.data());
        reader->read_indices_native(0, nnz, indices.data());
        for (std::size_t i = 0; i < nnz; ++i) {
            require(data[i] == static_cast<double>(csc.data[i]) &&
                        indices[i] == static_cast<std::uint64_t>(csc.indices[i]),
                    "csc reader: native read differs from the file");
        }
        auto taken = reader->take_indptr();
        require(taken.size() == kCols + 1 && reader->indptr().empty(), "csc reader: take_indptr");
    }

    {
        const auto reader = SparseChunkReader::open(path, "/csr_int16", "test");
        require(reader->data_type().kind == NumericType::Kind::Integer && reader->data_type().bytes == 2 &&
                    reader->data_type().is_signed,
                "int16 reader: data type");
        require(reader->indices_type().bytes == 2 && !reader->indices_type().is_signed, "int16 reader: index type");
        std::vector<std::int16_t> data(nnz);
        std::vector<std::uint16_t> indices(nnz);
        reader->read_data_native(0, nnz, data.data());
        reader->read_indices_native(0, nnz, indices.data());
        for (std::size_t i = 0; i < nnz; ++i) {
            // The fixture was written through a float-to-int16 conversion.
            require(data[i] == static_cast<std::int16_t>(csr.data[i]) && indices[i] == csr.indices[i],
                    "int16 reader: native read differs from the file");
        }
    }

    // Errors of bad stored indices are those of before the readers were shared.
    {
        const auto reader = SparseChunkReader::open(path, "/negative_index", "test");
        expect_throw("negative index, converting read", "Sparse indices contain a negative value",
                     [&] { reader->read_indices(0, nnz); });
        std::vector<std::int64_t> raw(nnz);
        reader->read_indices_native(0, nnz, raw.data());
        require(raw[3] == -1, "a native read changed a stored index");
    }
    {
        actionet::BackedSparseMatrixOperator op(path, "/negative_index", 2);
        arma::mat y;
        expect_throw("negative index, product", "Sparse indices contain a negative value",
                     [&] { op.matmat(arma::ones<arma::mat>(kCols, 1), y); });
        expect_throw("negative index, column take", "Sparse column index is negative or exceeds matrix shape",
                     [&] { op.takeColumnsDense(arma::uvec{0, 1}); });
        actionet::BackedSparseMatrixOperator large(path, "/large_index", 2);
        expect_throw("index out of range, product", "Sparse index exceeds minor-axis bounds",
                     [&] { large.matmat(arma::ones<arma::mat>(kCols, 1), y); });
        expect_throw("index out of range, column take", "Sparse column index is negative or exceeds matrix shape",
                     [&] { large.takeColumnsDense(arma::uvec{0, 1}); });
        // The sparse take reports it as the products do.
        expect_throw("negative index, sparse column take", "Sparse indices contain a negative value",
                     [&] { op.takeColumnsSparse(arma::uvec{0, 1}); });
        expect_throw("index out of range, sparse column take", "Sparse index exceeds minor-axis bounds",
                     [&] { large.takeColumnsSparse(arma::uvec{0, 1}); });
    }
    {
        const auto negative = actionet::h5ad::validate_matrix(path, "/negative_index",
                                                             actionet::h5ad::ValidationLevel::Full);
        require(!negative.valid && negative.error == "H5AD sparse index dataset contains a negative value",
                "full validation of a negative index: " + negative.error);
        const auto large = actionet::h5ad::validate_matrix(path, "/large_index",
                                                          actionet::h5ad::ValidationLevel::Full);
        require(!large.valid && large.error == "H5AD sparse index exceeds minor-axis bounds",
                "full validation of an index out of range: " + large.error);
        const std::string destination = path + ".destination";
        {
            const hid_t file = H5Fcreate(destination.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
            H5Fclose(file);
        }
        // A column selection makes the transfer convert the indices.
        const auto columns = actionet::h5ad::AxisSelection::from_indices({0, 2});
        expect_throw("transfer of a negative index", "Sparse indices contain a negative value", [&] {
            actionet::h5ad::subset_matrix(path, "/negative_index", destination, "/out",
                                          actionet::h5ad::AxisSelection::all(), columns);
        });
        expect_throw("transfer of an index out of range", "H5AD sparse index exceeds minor-axis bounds", [&] {
            actionet::h5ad::subset_matrix(path, "/large_index", destination, "/out",
                                          actionet::h5ad::AxisSelection::all(), columns);
        });
        std::filesystem::remove(destination);
    }

    // Dense: row slabs and selected columns.
    const auto& dense = fixture_dense();
    {
        const auto reader = DenseSlabReader::open(path, "/dense", "test");
        require(reader->rows() == kRows && reader->cols() == kCols, "dense reader: shape");
        require(reader->value_type().kind == NumericType::Kind::Float && reader->value_type().bytes == 4,
                "dense reader: value type");
        require(reader->chunk_shape() == std::vector<std::uint64_t>({2, 3}), "dense reader: chunk shape");
        for (std::size_t start = 0; start <= kRows; ++start) {
            for (std::size_t count = 0; start + count <= kRows; ++count) {
                std::vector<double> as_double(count * kCols + 1, -7.0);
                std::vector<float> native(count * kCols + 1, -7.0f);
                reader->read_rows_double(start, count, as_double.data());
                reader->read_rows_native(start, count, native.data());
                require(as_double[count * kCols] == -7.0 && native[count * kCols] == -7.0f,
                        "a dense read wrote past its range");
                for (std::size_t i = 0; i < count * kCols; ++i) {
                    require(native[i] == dense[start * kCols + i] &&
                                as_double[i] == static_cast<double>(dense[start * kCols + i]),
                            "dense reader: row slab differs from the file");
                }
            }
        }
        const std::vector<std::vector<std::uint64_t>> selections = {{0}, {4}, {1, 2}, {0, 2, 4}, {0, 1, 3, 4},
                                                                     {0, 1, 2, 3, 4}, {}};
        for (const auto& columns : selections) {
            for (std::size_t start = 0; start < kRows; start += 2) {
                const std::size_t count = std::min<std::size_t>(3, kRows - start);
                std::vector<double> as_double(count * columns.size() + 1, -7.0);
                std::vector<float> native(count * columns.size() + 1, -7.0f);
                reader->read_columns_double(start, count, columns, as_double.data());
                reader->read_columns_native(start, count, columns, native.data());
                require(as_double[count * columns.size()] == -7.0, "a column read wrote past its range");
                for (std::size_t r = 0; r < count; ++r) {
                    for (std::size_t j = 0; j < columns.size(); ++j) {
                        const float expected = dense[(start + r) * kCols + columns[j]];
                        require(native[r * columns.size() + j] == expected &&
                                    as_double[r * columns.size() + j] == static_cast<double>(expected),
                                "dense reader: selected columns differ from the file");
                    }
                }
            }
        }
        std::vector<double> sink(64);
        bool rejected = false;
        try {
            reader->read_columns_double(0, 2, {2, 1}, sink.data());
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "dense reader: unsorted columns were accepted");
        rejected = false;
        try {
            reader->read_columns_double(0, 2, {1, kCols}, sink.data());
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "dense reader: a column outside the matrix was accepted");
    }
    {
        const auto reader = DenseSlabReader::open(path, "/dense_i32", "test");
        require(reader->value_type().kind == NumericType::Kind::Integer && reader->value_type().bytes == 4 &&
                    reader->value_type().is_signed && reader->chunk_shape().empty(),
                "dense int32 reader: value type or layout");
        std::vector<std::int32_t> native(kRows * kCols);
        reader->read_rows_native(0, kRows, native.data());
        for (std::size_t i = 0; i < native.size(); ++i) {
            require(native[i] == static_cast<std::int32_t>(dense[i]), "dense int32 reader: values");
        }
    }
    expect_throw("sparse reader on a dense matrix", "BackedSparseMatrixOperator requires a sparse H5AD matrix",
                 [&] { SparseChunkReader::open(path, "/dense", "test"); });
    expect_throw("dense reader on a sparse matrix", "BackedDenseMatrixOperator requires a dense H5AD matrix",
                 [&] { DenseSlabReader::open(path, "/csr", "test"); });
}

// ---- one open per operator, and no identifier left by a constructor that throws

std::uint64_t opens() { return actionet::h5::guard_counters().readonly_opens; }

void check_one_open_per_operator(const std::string& path) {
    const std::vector<double> scale(kRows, 2.0);
    const long long baseline = open_objects();
    require(baseline == 0, "identifiers are open before the test");

    for (const std::string matrix : {"/csr", "/csc", "/dense", "/dense_f64"}) {
        std::uint64_t before = opens();
        {
            const auto op = actionet::createBackedOperator(path, matrix, 2, scale, true, 1.5);
            require(opens() == before + 1, matrix + ": createBackedOperator did not open the file exactly once");
            require(open_objects() > baseline, matrix + ": the operator holds no identifier");
            arma::mat y;
            op->matmat(arma::ones<arma::mat>(kCols, 2), y);
            op->rmatmat(arma::ones<arma::mat>(kRows, 2), y);
            require(opens() == before + 1, matrix + ": a product opened the file again");
        }
        require(open_objects() == baseline, matrix + ": the destroyed operator left identifiers open");
    }

    {
        const std::uint64_t before = opens();
        actionet::BackedSparseMatrixOperator sparse(path, "/csr", 2, scale, true, 1.5);
        require(opens() == before + 1, "the sparse constructor did not open the file exactly once");
        actionet::BackedDenseMatrixOperator dense(path, "/dense", 2, scale, true, 1.5);
        require(opens() == before + 2, "the dense constructor did not open the file exactly once");
        arma::vec a, b, c;
        sparse.rowStats(a, b, c);
        dense.rowStats(a, b, c);
        sparse.takeColumnsDense(arma::uvec{1, 3});
        dense.takeColumnsDense(arma::uvec{1, 3});
        require(opens() == before + 2, "a read opened the file again");
        sparse.close();
        dense.close();
        require(open_objects() == baseline, "close() left identifiers open");
    }

    {
        const std::uint64_t before = opens();
        actionet::h5ad::inspect_matrix(path, "/csr");
        require(opens() == before + 1 && open_objects() == baseline, "inspect_matrix: opens or identifiers");
    }
}

void check_throwing_constructors_leak_nothing(const std::string& path) {
    const std::vector<double> good_scale(kRows, 1.0);
    const std::vector<double> short_scale(kRows - 1, 1.0);
    const double nan = std::nan("");
    const long long baseline = open_objects();
    require(baseline == 0, "identifiers are open before the test");

    struct Case {
        std::string what;
        std::string fragment;
        std::function<void()> call;
    };
    using Sparse = actionet::BackedSparseMatrixOperator;
    using Dense = actionet::BackedDenseMatrixOperator;
    const std::vector<Case> cases = {
        {"sparse: missing dataset", "Missing H5AD matrix dataset 'indices'",
         [&] { Sparse op(path, "/missing_indices", 2); }},
        {"sparse: wrong encoding", "Unsupported sparse H5AD encoding", [&] { Sparse op(path, "/wrong_encoding", 2); }},
        {"sparse: a dense matrix", "requires a sparse H5AD matrix", [&] { Sparse op(path, "/dense", 2); }},
        {"sparse: missing path", "H5AD matrix path does not exist", [&] { Sparse op(path, "/nowhere", 2); }},
        {"sparse: log_scale 0", "log_scale must be finite and > 0", [&] { Sparse op(path, "/csr", 2, {}, true, 0.0); }},
        {"sparse: log_scale NaN", "log_scale must be finite and > 0", [&] { Sparse op(path, "/csc", 2, {}, true, nan); }},
        {"sparse: row_scale_factors length", "row_scale_factors length must equal n_obs",
         [&] { Sparse op(path, "/csr", 2, short_scale); }},
        {"sparse: chunk fraction", "io_target_chunk_fraction_of_cap must be finite and > 0",
         [&] { Sparse op(path, "/csr", 2, good_scale, false, 1.0, 0, 0.0); }},
        {"dense: a sparse matrix", "requires a dense H5AD matrix", [&] { Dense op(path, "/csr", 2); }},
        {"dense: missing path", "H5AD matrix path does not exist", [&] { Dense op(path, "/nowhere", 2); }},
        {"dense: log_scale negative", "log_scale must be finite and > 0",
         [&] { Dense op(path, "/dense", 2, {}, true, -1.0); }},
        {"dense: row_scale_factors length", "row_scale_factors length must equal n_obs",
         [&] { Dense op(path, "/dense_f64", 2, short_scale); }},
        {"factory: missing dataset", "Missing H5AD matrix dataset 'indices'",
         [&] { actionet::createBackedOperator(path, "/missing_indices", 2); }},
        {"factory: wrong encoding", "Unsupported sparse H5AD encoding",
         [&] { actionet::createBackedOperator(path, "/wrong_encoding", 2); }},
        {"factory: missing path", "createBackedOperator: path not found: /nowhere",
         [&] { actionet::createBackedOperator(path, "/nowhere", 2); }},
        {"factory: sparse log_scale", "log_scale must be finite and > 0",
         [&] { actionet::createBackedOperator(path, "/csr", 2, {}, true, 0.0); }},
        {"factory: dense log_scale", "log_scale must be finite and > 0",
         [&] { actionet::createBackedOperator(path, "/dense", 2, {}, true, nan); }},
        {"factory: sparse row_scale_factors length", "row_scale_factors length must equal n_obs",
         [&] { actionet::createBackedOperator(path, "/csc", 2, short_scale); }},
        {"factory: dense row_scale_factors length", "row_scale_factors length must equal n_obs",
         [&] { actionet::createBackedOperator(path, "/dense", 2, short_scale); }},
    };
    for (const auto& c : cases) {
        const std::uint64_t opens_before = opens();
        expect_throw(c.what, c.fragment, c.call);
        require(open_objects() == baseline,
                c.what + ": " + std::to_string(open_objects() - baseline) + " identifiers left open");
        require(opens() == opens_before + 1, c.what + ": the file was not opened exactly once");
    }

    // A file that does not open leaves nothing either.
    H5E_auto2_t printer = nullptr;
    void* printer_data = nullptr;
    H5Eget_auto2(H5E_DEFAULT, &printer, &printer_data);
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    expect_throw("sparse: missing file", "BackedSparseMatrixOperator: failed to open h5ad file",
                 [&] { Sparse op(path + ".missing", "/csr", 2); });
    expect_throw("dense: missing file", "BackedDenseMatrixOperator: failed to open h5ad file",
                 [&] { Dense op(path + ".missing", "/dense", 2); });
    expect_throw("factory: missing file", "createBackedOperator: failed to open h5ad file",
                 [&] { actionet::createBackedOperator(path + ".missing", "/csr", 2); });
    H5Eset_auto2(H5E_DEFAULT, printer, printer_data);
    require(open_objects() == baseline, "a failed open left identifiers open");
}

// ---- moved-from and closed operators -----------------------------------------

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

void check_moved_and_closed_operators(const std::string& path) {
    const long long baseline = open_objects();
    const arma::mat x_cols(kCols, 2, arma::fill::ones);
    arma::mat y, reference;
    arma::vec a, b, c;

    {
        actionet::BackedSparseMatrixOperator source(path, "/csr", 2);
        source.matmat(x_cols, reference);
        const long long held = open_objects() - baseline;
        require(held > 0, "a sparse operator holds no identifier");

        actionet::BackedSparseMatrixOperator moved(std::move(source));
        require(source.isClosed() && !moved.isClosed(), "move construction did not transfer the reader");
        require(open_objects() - baseline == held, "move construction changed the open identifiers");
        expect_closed("moved-from sparse matmat", [&] { source.matmat(x_cols, y); });
        expect_closed("moved-from sparse rowStats", [&] { source.rowStats(a, b, c); });
        expect_closed("moved-from sparse takeColumnsDense", [&] { source.takeColumnsDense(arma::uvec{0}); });
        source.close();  // allowed, and does nothing
        moved.matmat(x_cols, y);
        require(arma::approx_equal(y, reference, "absdiff", 0.0), "the moved-to sparse operator reads other values");

        // Move assignment closes what the target held.
        actionet::BackedSparseMatrixOperator target(path, "/csc", 2);
        require(open_objects() - baseline == 2 * held, "two sparse operators do not hold two sets of identifiers");
        target = std::move(moved);
        require(open_objects() - baseline == held, "move assignment left the target's identifiers open");
        require(moved.isClosed() && !target.isClosed() && target.isCSR(), "move assignment did not transfer");
        target.matmat(x_cols, y);
        require(arma::approx_equal(y, reference, "absdiff", 0.0), "the assigned sparse operator reads other values");

        target.close();
        target.close();
        require(target.isClosed() && target.rows() == kRows && target.cols() == kCols && target.filePath() == path,
                "a closed sparse operator lost its shape or path");
        expect_closed("closed sparse rmatmat", [&] { target.rmatmat(arma::ones<arma::mat>(kRows, 1), y); });
        require(open_objects() == baseline, "closing left identifiers open");
    }

    {
        actionet::BackedDenseMatrixOperator source(path, "/dense", 2);
        source.matmat(x_cols, reference);
        const long long held = open_objects() - baseline;
        actionet::BackedDenseMatrixOperator moved(std::move(source));
        require(source.isClosed() && !moved.isClosed(), "dense move construction did not transfer the reader");
        arma::mat slab;
        expect_closed("moved-from dense matmat", [&] { source.matmat(x_cols, y); });
        expect_closed("moved-from dense readSlab", [&] { source.readSlab(0, 2, slab); });
        moved.matmat(x_cols, y);
        require(arma::approx_equal(y, reference, "absdiff", 0.0), "the moved-to dense operator reads other values");

        actionet::BackedDenseMatrixOperator target(path, "/dense_f64", 2);
        target = std::move(moved);
        require(open_objects() - baseline == held, "dense move assignment left the target's identifiers open");
        target.matmat(x_cols, y);
        require(arma::approx_equal(y, reference, "absdiff", 0.0), "the assigned dense operator reads other values");
        target.close();
        expect_closed("closed dense rowStats", [&] { target.rowStats(a, b, c); });
        require(target.isClosed() && target.rows() == kRows && target.effectiveChunkSize() == 2,
                "a closed dense operator lost its shape");
    }
    require(open_objects() == baseline, "destroyed operators left identifiers open");
}

// ---- the block visitor and the block source ------------------------------------

// Dense copy of what a visitor sees, and the checks every block must pass.
arma::mat collect_blocks(const actionet::BackedSparseMatrixOperator& op, actionet::backed::BlockContent content,
                         actionet::DType expect_values, std::size_t& visited) {
    using actionet::SparseFormat;
    arma::mat dense(kRows, kCols, arma::fill::zeros);
    std::uint64_t next_outer = 0;
    visited = 0;
    op.for_each_block(
        [&](const actionet::backed::DecodedBlock& block) {
            const bool values = content == actionet::backed::BlockContent::Values;
            const actionet::SparseView view = values ? block.view() : block.pattern();
            require(block.valid() && block.outer_begin() == next_outer && block.outer_end() > next_outer,
                    "blocks are not visited in file order");
            require(block.range().outer_begin == op.blocks()[visited].outer_begin &&
                        block.nnz_begin() == op.blocks()[visited].nnz_begin &&
                        block.nnz_end() == op.blocks()[visited].nnz_end,
                    "a visited block is not the planned one");
            require(view.fmt == (op.isCSR() ? SparseFormat::CSR : SparseFormat::CSC) && view.canonical &&
                        view.outer() == static_cast<std::int64_t>(block.outer_end() - block.outer_begin()) &&
                        view.inner() == static_cast<std::int64_t>(op.isCSR() ? kCols : kRows) &&
                        view.index_t == actionet::DType::I32 && view.indptr_t == actionet::DType::I32,
                    "a decoded block has the wrong shape or index type");
            require(values == (view.values != nullptr) && (!values || view.value_t == expect_values),
                    "a decoded block has the wrong values");
            actionet::backed::visit_typed(view, [&](const auto* indptr, const auto* indices, const auto* data) {
                require(indptr[0] == 0 && indptr[view.outer()] == view.nnz, "block-local indptr");
                for (std::int64_t o = 0; o < view.outer(); ++o) {
                    for (auto p = indptr[o]; p < indptr[o + 1]; ++p) {
                        const auto outer = static_cast<arma::uword>(block.outer_begin()) + static_cast<arma::uword>(o);
                        const auto inner = static_cast<arma::uword>(indices[p]);
                        const double value = values ? static_cast<double>(data[p]) : 1.0;
                        (op.isCSR() ? dense(outer, inner) : dense(inner, outer)) = value;
                    }
                }
            });
            next_outer = block.outer_end();
            ++visited;
        },
        content);
    require(next_outer == (op.isCSR() ? kRows : kCols) && visited == op.blocks().size(),
            "the visited blocks do not cover the matrix");
    return dense;
}

void check_block_visitor(const std::string& path) {
    using actionet::backed::BlockContent;
    using actionet::DType;
    using Sparse = actionet::BackedSparseMatrixOperator;
    const auto sections = [] { return actionet::h5::guard_counters().guarded_sections; };

    arma::mat expected(kRows, kCols);
    for (std::size_t r = 0; r < kRows; ++r) {
        for (std::size_t c = 0; c < kCols; ++c) expected(r, c) = static_cast<double>(fixture_dense()[r * kCols + c]);
    }
    const arma::mat pattern = arma::conv_to<arma::mat>::from(expected != 0.0);
    const arma::mat x_cols = arma::randu<arma::mat>(kCols, 3);
    const arma::mat x_rows = arma::randu<arma::mat>(kRows, 3);

    struct Case {
        const char* group;
        DType values;      // decoded value type without a transform
        bool truncated;    // the fixture was written through a conversion to int16
    };
    for (const Case& c : {Case{"/csr", DType::F32, false}, Case{"/csc", DType::F64, false},
                          Case{"/csr_int16", DType::F64, true}}) {
        arma::mat stored = expected;
        if (c.truncated) stored = arma::trunc(expected);
        for (arma::uword chunk : {arma::uword{1}, arma::uword{2}, arma::uword{100}}) {
            Sparse op(path, c.group, chunk, {}, false, 1.0, 0, 0.5, 2);
            const std::string what = std::string(c.group) + ", chunk " + std::to_string(chunk);
            std::size_t visited = 0;

            // One guarded section per block that has entries; values and pattern.
            std::size_t with_entries = 0;
            for (const auto& block : op.blocks()) with_entries += block.nnz() > 0 ? 1 : 0;
            auto before = sections();
            const arma::mat values = collect_blocks(op, BlockContent::Values, c.values, visited);
            require(sections() == before + with_entries, what + ": a block read is not one guarded section");
            require(arma::approx_equal(values, stored, "absdiff", 0.0), what + ": the visited values differ");
            const auto profile = op.blockProfile();
            require(profile.blocks_loaded == visited && profile.blocks_read == visited &&
                        profile.value_reads == visited && profile.blocks_canonicalized == 0,
                    what + ": profile after a pass with values");

            // The pattern alone: `data` is not read. (A matrix of one block is still in the
            // buffers with its values, and is not read at all.)
            op.resetBlockProfile();
            const arma::mat ones = collect_blocks(op, BlockContent::Indices, c.values, visited);
            require(arma::approx_equal(ones, pattern, "absdiff", 0.0) || c.truncated, what + ": the visited pattern differs");
            const auto index_profile = op.blockProfile();
            require(index_profile.value_reads == 0 && index_profile.blocks_loaded == visited &&
                        index_profile.blocks_read == (visited == 1 ? 0u : visited),
                    what + ": a pattern pass read values, or did not use the block in the buffers");

            // Products through the kernels: the dense product of the stored values.
            arma::mat y;
            op.matmat(x_cols, y);
            require(arma::approx_equal(y, stored * x_cols, "absdiff", 1e-12), what + ": matmat");
            op.rmatmat(x_rows, y);
            require(arma::approx_equal(y, stored.t() * x_rows, "absdiff", 1e-12), what + ": rmatmat");
            arma::vec sum, sum_sq, count;
            op.rowStats(sum, sum_sq, count);
            require(arma::approx_equal(sum, arma::sum(stored, 1), "absdiff", 1e-12) &&
                        arma::approx_equal(sum_sq, arma::sum(arma::square(stored), 1), "absdiff", 1e-12),
                    what + ": rowStats sums");
            // The int16 fixture keeps explicit zeros where the float value was truncated to 0.
            require(arma::approx_equal(count, arma::sum(pattern, 1), "absdiff", 0.0), what + ": rowStats counts");

            // An exception of the visitor ends the pass and comes out unchanged.
            std::size_t calls = 0;
            expect_throw(what + ": visitor exception", "stop here", [&] {
                op.for_each_block([&](const actionet::backed::DecodedBlock&) {
                    ++calls;
                    throw std::runtime_error("stop here");
                });
            });
            require(calls == 1, what + ": the pass went on after the visitor threw");

            // One block: the matrix is read once for any number of calls.
            if (op.blocks().size() == 1) {
                op.resetBlockProfile();
                before = sections();
                op.matmat(x_cols, y);
                op.rmatmat(x_rows, y);
                op.rowStats(sum, sum_sq, count);
                require(sections() == before && op.blockProfile().blocks_read == 0 &&
                            op.blockProfile().blocks_loaded == 3,
                        what + ": a matrix of one block was read again");
            }

            op.close();
            expect_closed(what + ": closed for_each_block",
                          [&] { op.for_each_block([](const actionet::backed::DecodedBlock&) {}); });
            require(!op.blocks().empty() && op.blockProfile().blocks_loaded > 0,
                    what + ": a closed operator lost its plan or its profile");
        }
    }

    // An empty visitor is rejected before anything is read.
    Sparse op(path, "/csr", 2, {}, false, 1.0, 0, 0.5, 3);
    expect_throw("empty visitor", "empty visitor", [&] { op.for_each_block(Sparse::BlockVisitor{}); });

    // Kernels called per block get the operator's team, with their own parallel threshold
    // where the team is all or nothing.
    const actionet::ExecutionPolicy block_policy = op.block_execution_policy();
    require(op.execution_policy().n_threads == 3 && op.execution_policy().min_parallel_work == 0 &&
                block_policy.n_threads == 3,
            "the policies of a sparse operator do not carry its thread count");
#if defined(ACTIONET_OPENMP_RUNTIME_LLVM) || defined(ACTIONET_OPENMP_RUNTIME_INTEL)
    require(block_policy.min_parallel_work == 0, "block policy: the kernels' default with LLVM and Intel OpenMP");
#else
    require(block_policy.min_parallel_work == Sparse::kBlockMinParallelWork && Sparse::kBlockMinParallelWork == 131072,
            "block policy: parallel threshold of a block");
#endif

    // With a lazy transform a float32 file decodes to float64, transformed.
    const std::vector<double> scale = {1.0, 2.0, 0.5, 4.0, 1.0, 3.0};
    Sparse scaled(path, "/csr", 2, scale);
    std::size_t visited = 0;
    arma::mat expected_scaled = expected;
    for (std::size_t r = 0; r < kRows; ++r) expected_scaled.row(r) *= scale[r];
    require(arma::approx_equal(collect_blocks(scaled, BlockContent::Values, DType::F64, visited), expected_scaled,
                               "absdiff", 0.0),
            "row scaling: the visited values differ");
}

} // namespace

int main() {
    const auto path =
        (std::filesystem::temp_directory_path() / "actionet_backed_h5_layer.h5").string();
    std::filesystem::remove(path);
    write_fixture(path);
    // The failing cases below would each print HDF5's error stack.
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);

    check_one_open_per_operator(path);
    check_throwing_constructors_leak_nothing(path);
    check_moved_and_closed_operators(path);
    check_readers(path);
    check_block_visitor(path);
    // Last: it installs outer locks and runs threads.
    check_guard_and_outer_lock(path);

    require(open_objects() == 0, "identifiers are open at the end");
    std::filesystem::remove(path);
    std::cout << "backed HDF5 layer tests passed\n";
    return 0;
}
