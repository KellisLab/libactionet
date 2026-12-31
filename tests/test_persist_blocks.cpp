// The building blocks of the writers of persisted H5AD matrices (src/io/backed_h5ad/persist_blocks.hpp),
// and what a transfer does when a write to disk fails.
//
// On Linux this program replaces fsync, sync_file_range and pwrite, to make them fail.
// Elsewhere those checks do not run, and the program says so.

#include "persist_blocks.hpp"

#include "io/backed_h5ad/h5ad_matrix_io.hpp"

#include <hdf5.h>

#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

std::atomic<int> fsync_error{0};       // errno of every fsync, or 0 for the real call
std::atomic<int> fsync_calls{0};
std::atomic<int> range_error{0};       // the same for sync_file_range
std::atomic<int> range_error_after{0}; // calls that succeed first
std::atomic<int> range_calls{0};
std::atomic<int> write_fails_at{-1};   // the pwrite that fails, once, with ENOSPC; -1: none
std::atomic<int> write_calls{0};

} // namespace

#if defined(__linux__)
extern "C" int fsync(int fd) {
    ++fsync_calls;
    if (fsync_error != 0) {
        errno = fsync_error;
        return -1;
    }
    return static_cast<int>(syscall(SYS_fsync, fd));
}

// HDF5 writes files with these.
extern "C" ssize_t pwrite64(int fd, const void* buffer, size_t bytes, off64_t offset) {
    if (write_calls++ == write_fails_at) {
        errno = ENOSPC;
        return -1;
    }
    return static_cast<ssize_t>(syscall(SYS_pwrite64, fd, buffer, bytes, offset));
}

// The symbol is named explicitly: with _FILE_OFFSET_BITS=64 (the flags of conda-forge's HDF5) glibc's
// headers turn a function called pwrite into a second definition of pwrite64.
extern "C" ssize_t replaced_pwrite(int fd, const void* buffer, size_t bytes, off64_t offset) __asm__("pwrite");
extern "C" ssize_t replaced_pwrite(int fd, const void* buffer, size_t bytes, off64_t offset) {
    return pwrite64(fd, buffer, bytes, offset);
}

extern "C" int sync_file_range(int fd, off64_t offset, off64_t bytes, unsigned int flags) {
    const int call = range_calls++;
    if (range_error != 0 && call >= range_error_after) {
        errno = range_error;
        return -1;
    }
#if defined(SYS_sync_file_range)
    return static_cast<int>(syscall(SYS_sync_file_range, fd, offset, bytes, flags));
#else
    (void)fd;
    (void)offset;
    (void)bytes;
    (void)flags;
    return 0;
#endif
}
#endif

namespace {

using actionet::detail::h5::flush_and_fsync_file;
using actionet::detail::h5::for_value_blocks;
using actionet::detail::h5::kMinParallelValues;
using actionet::detail::h5::kValueBlock;
using actionet::detail::h5::narrow_like_hdf5;
using actionet::detail::h5::WritebackPacer;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

template <class F>
std::string error_of(F&& f) {
    try {
        f();
    } catch (const std::exception& error) {
        return error.what();
    }
    return "";
}

void reset_failures() {
    fsync_error = 0;
    fsync_calls = 0;
    write_fails_at = -1;
    write_calls = 0;
    range_error = 0;
    range_error_after = 0;
    range_calls = 0;
}

// Every value has the bits HDF5 stores when it converts the double itself.
void check_narrowing() {
    const double top = static_cast<double>(std::numeric_limits<float>::max());
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> values = {
        0.0, -0.0, 1.0, inf, -inf, std::nan(""), top, -top, std::nextafter(top, inf), -std::nextafter(top, inf),
        top * (1 + 0x1p-25), top * (1 + 0x1p-24), 1e300, -1e300, 1e-45, 7e-46, 7.1e-46, 1e-46, 5e-324,
        1.1754943508222875e-38, 1.17549429e-38, 1 + 0x1p-24, 1 + 3 * 0x1p-24};
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> mantissa(-1, 1);
    std::uniform_int_distribution<int> exponent(-160, 135);
    for (int i = 0; i < 200000; ++i) values.push_back(std::ldexp(mantissa(rng), exponent(rng)));

    std::vector<double> converted = values;
    require(H5Tconvert(H5T_NATIVE_DOUBLE, H5T_NATIVE_FLOAT, converted.size(), converted.data(), nullptr,
                       H5P_DEFAULT) >= 0, "H5Tconvert failed");
    const auto* expected = reinterpret_cast<const unsigned char*>(converted.data());
    for (std::size_t i = 0; i < values.size(); ++i) {
        const float ours = narrow_like_hdf5(values[i]);
        require(std::memcmp(&ours, expected + i * sizeof(float), sizeof(float)) == 0,
                "narrow_like_hdf5 differs from HDF5 for " + std::to_string(values[i]));
    }
}

void check_value_blocks() {
    for (const int threads : {1, 2, 0}) {
        actionet::ExecutionPolicy pol;
        pol.n_threads = threads;
        for (const std::uint64_t n : {std::uint64_t{0}, std::uint64_t{1}, kMinParallelValues - 1, kMinParallelValues,
                                      5 * kValueBlock, 5 * kValueBlock + 1}) {
            std::vector<int> seen(n, 0);
            for_value_blocks(n, pol, [&](std::uint64_t begin, std::uint64_t end) {
                for (std::uint64_t i = begin; i < end; ++i) ++seen[i];
            });
            for (const int count : seen) require(count == 1, "for_value_blocks must visit every value once");
        }
        const std::string error = error_of([&] {
            for_value_blocks(4 * kValueBlock, pol, [](std::uint64_t, std::uint64_t) { throw std::runtime_error("body"); });
        });
        require(error == "body", "an exception of the body must reach the caller");
    }
}

struct TemporaryFile {
    std::string path;
    explicit TemporaryFile(const std::string& name)
        : path((std::filesystem::temp_directory_path() / name).string()) {
        std::filesystem::remove(path);
    }
    ~TemporaryFile() { std::filesystem::remove(path); }
};

struct OpenFile {
    hid_t id;
    explicit OpenFile(const std::string& path)
        : id(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)) {
        require(id >= 0, "cannot create " + path);
    }
    ~OpenFile() { H5Fclose(id); }
};

#if defined(__linux__)
const std::string kDiskError = "Failed to write the destination HDF5 file to disk: ";

void check_fsync_errors() {
    TemporaryFile temporary("actionet_persist_fsync.h5");
    OpenFile file(temporary.path);
    reset_failures();
    require(flush_and_fsync_file(file.id, true) && fsync_calls == 1, "a plain fsync must succeed");
    for (const int error : {EIO, ENOSPC, EDQUOT}) {
        fsync_error = error;
        require(error_of([&] { flush_and_fsync_file(file.id, false); }) == kDiskError + std::strerror(error),
                "a failed fsync must be thrown");
    }
    for (const int error : {EINVAL, ENOSYS, EOPNOTSUPP}) {
        fsync_error = error;
        require(!flush_and_fsync_file(file.id, false), "an unsupported fsync is not a failure");
    }
    reset_failures();
}

void check_pacer() {
    TemporaryFile temporary("actionet_persist_pacer.h5");
    OpenFile file(temporary.path);

    reset_failures();
    {
        WritebackPacer pacer(file.id, 100, 1000);
        require(pacer.starts_early(), "the pacer must start the writeback early on Linux");
        for (int i = 0; i < 10; ++i) pacer.wrote(50);
        // One start per write, and a wait for each of the 5 windows but the first.
        require(range_calls == 14 && fsync_calls == 0,
                "unexpected calls of the pacer: " + std::to_string(range_calls));
    }

    // Not supported: fsync at its own distance, for the rest of the write.
    reset_failures();
    range_error = ENOSYS;
    {
        WritebackPacer pacer(file.id, 100, 1000);
        for (int i = 0; i < 45; ++i) pacer.wrote(50);
        require(!pacer.starts_early() && range_calls == 1, "an unsupported call must not be repeated");
        require(fsync_calls == 2, "the pacer must fall back to fsync: " + std::to_string(fsync_calls));
    }

    // A failed write, when it is started and when it is waited for.
    for (const int after : {0, 2, 4}) {
        reset_failures();
        range_error = EIO;
        range_error_after = after;
        const std::string error = error_of([&] {
            WritebackPacer pacer(file.id, 100, 1000);
            for (int i = 0; i < 10; ++i) pacer.wrote(50);
        });
        require(error == kDiskError + std::strerror(EIO), "a failed write must be thrown by the pacer");
    }
    reset_failures();
}

void write_text(hid_t object, const char* name, const char* value) {
    const hid_t type = H5Tcopy(H5T_C_S1);
    H5Tset_size(type, H5T_VARIABLE);
    H5Tset_cset(type, H5T_CSET_UTF8);
    const hid_t space = H5Screate(H5S_SCALAR);
    const hid_t attribute = H5Acreate2(object, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
    require(attribute >= 0 && H5Awrite(attribute, type, &value) >= 0, "cannot write an attribute");
    H5Aclose(attribute);
    H5Sclose(space);
    H5Tclose(type);
}

template <class T>
void write_array(hid_t parent, const char* name, hid_t type, const std::vector<hsize_t>& dims, const std::vector<T>& v) {
    const hid_t space = H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr);
    const hid_t dataset = H5Dcreate2(parent, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    require(dataset >= 0 && H5Dwrite(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()) >= 0, "cannot write an array");
    H5Dclose(dataset);
    H5Sclose(space);
}

void write_matrices(const std::string& path) {
    OpenFile file(path);
    for (const char* format : {"csr", "csc"}) {
        const hid_t group = H5Gcreate2(file.id, format, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        write_text(group, "encoding-type", (std::string(format) + "_matrix").c_str());
        write_text(group, "encoding-version", "0.1.0");
        const long long shape[2] = {3, 3};
        const hsize_t two = 2;
        const hid_t space = H5Screate_simple(1, &two, nullptr);
        const hid_t attribute = H5Acreate2(group, "shape", H5T_NATIVE_LLONG, space, H5P_DEFAULT, H5P_DEFAULT);
        H5Awrite(attribute, H5T_NATIVE_LLONG, shape);
        H5Aclose(attribute);
        H5Sclose(space);
        write_array<double>(group, "data", H5T_NATIVE_DOUBLE, {4}, {1, 2, 3, 4});
        write_array<int>(group, "indices", H5T_NATIVE_INT, {4}, {0, 2, 1, 2});
        write_array<int>(group, "indptr", H5T_NATIVE_INT, {4}, {0, 2, 3, 4});
        H5Gclose(group);
    }
    const hsize_t dims[2] = {3, 3};
    const hid_t space = H5Screate_simple(2, dims, nullptr);
    const hid_t dataset = H5Dcreate2(file.id, "dense", H5T_NATIVE_DOUBLE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    const std::vector<double> values(9, 1.5);
    H5Dwrite(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
    write_text(dataset, "encoding-type", "array");
    write_text(dataset, "encoding-version", "0.2.0");
    H5Dclose(dataset);
    H5Sclose(space);
}

// Every writer reports a write that failed instead of leaving it to the caller's fsync.
void check_transfers_report_failures() {
    TemporaryFile source("actionet_persist_source.h5");
    TemporaryFile destination("actionet_persist_destination.h5");
    write_matrices(source.path);
    { OpenFile file(destination.path); }

    actionet::h5ad::TransformOptions transform;
    transform.row_scale = {1, 2, 3};
    transform.apply_log = true;
    for (const std::string matrix : {"/csr", "/csc", "/dense"}) {
        const auto run_transform = [&] {
            actionet::h5ad::transform_matrix(source.path, matrix, destination.path, "/out", transform);
        };
        const auto run_copy = [&] {
            actionet::h5ad::subset_matrix(source.path, matrix, destination.path, "/copy",
                                          actionet::h5ad::AxisSelection::all(), actionet::h5ad::AxisSelection::all(), {});
        };
        reset_failures();
        run_transform();
        run_copy();
        require(fsync_calls >= 2, "every transfer must end with an fsync");
        fsync_error = EIO;
        require(error_of(run_transform) == kDiskError + std::strerror(EIO), "transform " + matrix + " hides a failed fsync");
        require(error_of(run_copy) == kDiskError + std::strerror(EIO), "copy of " + matrix + " hides a failed fsync");
        reset_failures();
        range_error = ENOSPC;
        require(error_of(run_transform) == kDiskError + std::strerror(ENOSPC),
                "transform " + matrix + " hides a failed writeback");
        reset_failures();
    }
}

// A compressed CSR or CSC matrix of 60 x 60 with chunks that stay in HDF5's cache.
void write_compressed(const std::string& path, const std::string& format) {
    OpenFile file(path);
    const hid_t group = H5Gcreate2(file.id, format.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    write_text(group, "encoding-type", (format + "_matrix").c_str());
    write_text(group, "encoding-version", "0.1.0");
    const long long shape[2] = {60, 60};
    const hsize_t two = 2;
    const hid_t space = H5Screate_simple(1, &two, nullptr);
    const hid_t attribute = H5Acreate2(group, "shape", H5T_NATIVE_LLONG, space, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(attribute, H5T_NATIVE_LLONG, shape);
    H5Aclose(attribute);
    H5Sclose(space);
    std::vector<int> indptr{0}, indices;
    std::vector<double> data;
    for (int row = 0; row < 60; ++row) {
        for (int col = row % 3; col < 60; col += 3) {
            indices.push_back(col);
            data.push_back(1.0 + row * 60 + col);
        }
        indptr.push_back(static_cast<int>(indices.size()));
    }
    const auto compressed = [&](const char* name, hid_t type, const void* values, hsize_t n) {
        const hsize_t chunk = 100;
        const hid_t extent = H5Screate_simple(1, &n, nullptr);
        const hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
        H5Pset_chunk(dcpl, 1, &chunk);
        H5Pset_deflate(dcpl, 1);
        const hid_t dataset = H5Dcreate2(group, name, type, extent, H5P_DEFAULT, dcpl, H5P_DEFAULT);
        require(H5Dwrite(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) >= 0, "cannot write a compressed array");
        H5Dclose(dataset);
        H5Pclose(dcpl);
        H5Sclose(extent);
    };
    compressed("data", H5T_NATIVE_DOUBLE, data.data(), data.size());
    compressed("indices", H5T_NATIVE_INT, indices.data(), indices.size());
    write_array<int>(group, "indptr", H5T_NATIVE_INT, {61}, indptr);
    H5Gclose(group);
}

std::vector<int> read_indices(const std::string& path, const std::string& name) {
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    require(file >= 0, "cannot open the output");
    const hid_t dataset = H5Dopen2(file, name.c_str(), H5P_DEFAULT);
    const hid_t space = H5Dget_space(dataset);
    std::vector<int> values(static_cast<std::size_t>(H5Sget_simple_extent_npoints(space)));
    require(H5Dread(dataset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0, "cannot read the output");
    H5Sclose(space);
    H5Dclose(dataset);
    H5Fclose(file);
    return values;
}

// One write of the output fails and the next ones succeed, as on a quota or a network file
// system for a moment.  Closing a dataset writes its compressed chunks; a failure there must
// not be lost: the transfer throws, or the output is complete.
void check_one_failed_write() {
    for (const std::string format : {"csr", "csc"}) {
        TemporaryFile source("actionet_persist_gz_" + format + ".h5");
        write_compressed(source.path, format);
        const std::vector<int> expected = read_indices(source.path, "/" + format + "/indices");
        actionet::h5ad::TransformOptions transform;
        transform.row_scale.assign(60, 2.0);
        for (const bool copy : {false, true}) {
            int failures = 0;
            for (int at = 0;; ++at) {
                require(at < 1000, "the transfer never ends without a failed write");
                TemporaryFile destination("actionet_persist_gz_out.h5");
                { OpenFile file(destination.path); }
                reset_failures();
                write_fails_at = at;
                std::string error;
                try {
                    if (copy) {
                        actionet::h5ad::copy_matrix(source.path, "/" + format, destination.path, "/out", {});
                    } else {
                        actionet::h5ad::transform_matrix(source.path, "/" + format, destination.path, "/out", transform);
                    }
                } catch (const std::exception& e) {
                    error = e.what();
                }
                const bool reached = write_calls > at;
                reset_failures();
                require(!reached || !error.empty(),
                        (copy ? "copy of " : "transform of ") + format + " hides failed write " + std::to_string(at));
                if (!reached) {
                    require(error.empty() && read_indices(destination.path, "/out/indices") == expected,
                            "a transfer without a failed write");
                    break;
                }
                ++failures;
            }
            require(failures > 3, "no write of the output failed");
        }
    }
}
#endif

} // namespace

int main() {
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    check_narrowing();
    check_value_blocks();
#if defined(__linux__)
    check_fsync_errors();
    check_pacer();
    check_transfers_report_failures();
#else
    std::cout << "not run on this platform: failed fsync, writeback and pwrite\n";
#endif
    require(H5Fget_obj_count(H5F_OBJ_ALL, H5F_OBJ_ALL) == 0, "identifiers are open at the end");
#if defined(__linux__)
    // Last: HDF5 keeps identifiers open whose close failed.
    check_one_failed_write();
#endif
    std::cout << "persisted block tests passed" << std::endl;
    // Not through exit(): after a file whose close failed, HDF5 1.10 crashes in its exit handler.
    std::_Exit(0);
}
