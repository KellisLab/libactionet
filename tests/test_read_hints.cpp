// The hints that let the disk read a batch ahead (src/io/backed_h5ad/read_hints.hpp): the bytes
// they name are those of the requested values, every transfer and block reader asks for what it
// reads before it reads it, and nothing else changes.
//
// On Linux this program replaces posix_fadvise and pread, to see the order of the calls, and
// preadv2, which tells the hints what is in the page cache.
// Elsewhere no hints are given, and the program says so.

#include "chunk_reader.hpp"
#include "read_hints.hpp"

#include "io/backed_h5ad/h5ad_matrix_io.hpp"

#include "h5_fixtures.hpp"
#include "test_common.hpp"

#include <hdf5.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

namespace {

// What happens to one file, byte by byte.
struct Watch {
    ino_t file = 0;                   // 0: none
    std::vector<unsigned char> kind;  // 0: not of a matrix, else the number of its dataset
    std::vector<bool> asked;
    std::vector<bool> read;
    std::uint64_t unasked[8] = {};  // bytes of each dataset that had not been asked for when they were first read
    std::uint64_t waiting = 0;      // bytes that were asked for and not read yet
    std::uint64_t most_waiting = 0;
    int hints = 0;
    bool cached = false;            // what preadv2 says
    int fails_after = -1;           // hints that succeed first; -1: all do
};
Watch watch;

bool watched(int fd) {
    struct stat info {};
    return watch.file != 0 && fstat(fd, &info) == 0 && info.st_ino == watch.file;
}

} // namespace

// The symbols are named explicitly: which of the two names a caller uses depends on its flags.
extern "C" int replaced_fadvise(int fd, off64_t offset, off64_t bytes, int advice) __asm__("posix_fadvise");
extern "C" int replaced_fadvise64(int fd, off64_t offset, off64_t bytes, int advice) __asm__("posix_fadvise64");
extern "C" ssize_t replaced_pread(int fd, void* buffer, size_t bytes, off64_t offset) __asm__("pread");
extern "C" ssize_t replaced_pread64(int fd, void* buffer, size_t bytes, off64_t offset) __asm__("pread64");
extern "C" ssize_t replaced_preadv2(int fd, const iovec* into, int count, off64_t offset, int flags) __asm__("preadv2");
extern "C" ssize_t replaced_preadv64v2(int fd, const iovec* into, int count, off64_t offset, int flags) __asm__("preadv64v2");

extern "C" int replaced_fadvise(int fd, off64_t offset, off64_t bytes, int advice) {
    if (advice != POSIX_FADV_WILLNEED || !watched(fd)) return 0;
    if (watch.hints++ == watch.fails_after) return EINVAL;
    for (auto at = static_cast<std::size_t>(offset); at < std::min<std::size_t>(offset + bytes, watch.asked.size()); ++at) {
        watch.waiting += !watch.asked[at] && !watch.read[at];
        watch.asked[at] = true;
    }
    watch.most_waiting = std::max(watch.most_waiting, watch.waiting);
    return 0;
}

extern "C" int replaced_fadvise64(int fd, off64_t offset, off64_t bytes, int advice) {
    return replaced_fadvise(fd, offset, bytes, advice);
}

extern "C" ssize_t replaced_pread(int fd, void* buffer, size_t bytes, off64_t offset) {
    if (watched(fd)) {
        for (auto at = static_cast<std::size_t>(offset); at < std::min<std::size_t>(offset + bytes, watch.asked.size()); ++at) {
            if (watch.kind[at] != 0 && !watch.asked[at] && !watch.read[at]) ++watch.unasked[watch.kind[at]];
            watch.waiting -= watch.asked[at] && !watch.read[at];
            watch.read[at] = true;
        }
    }
    return static_cast<ssize_t>(syscall(SYS_pread64, fd, buffer, bytes, offset));
}

extern "C" ssize_t replaced_pread64(int fd, void* buffer, size_t bytes, off64_t offset) {
    return replaced_pread(fd, buffer, bytes, offset);
}

extern "C" ssize_t replaced_preadv2(int, const iovec*, int, off64_t, int) {
    if (watch.cached) return 1;
    errno = EAGAIN;
    return -1;
}

extern "C" ssize_t replaced_preadv64v2(int fd, const iovec* into, int count, off64_t offset, int flags) {
    return replaced_preadv2(fd, into, count, offset, flags);
}

namespace {

namespace h5 = actionet::detail::h5;
using actionet::h5ad::AxisSelection;
using h5::ReadHints;

struct TemporaryFile {
    std::string path;
    explicit TemporaryFile(const std::string& name) : path((std::filesystem::temp_directory_path() / name).string()) {
        std::filesystem::remove(path);
    }
    ~TemporaryFile() { std::filesystem::remove(path); }
};

h5::Dataset create(hid_t file, const char* name, const std::vector<hsize_t>& dims, const std::vector<hsize_t>& chunk,
                   bool gzip, const std::vector<double>& values) {
    const h5::Space space(H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr));
    const h5::Property dcpl(H5Pcreate(H5P_DATASET_CREATE));
    if (!chunk.empty()) H5Pset_chunk(dcpl.get(), static_cast<int>(chunk.size()), chunk.data());
    if (gzip) H5Pset_deflate(dcpl.get(), 1);
    h5::Dataset dataset(H5Dcreate2(file, name, H5T_IEEE_F64LE, space.get(), H5P_DEFAULT, dcpl.get(), H5P_DEFAULT));
    require(dataset && H5Dwrite(dataset.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0,
            std::string("failed to write ") + name);
    return dataset;
}

std::vector<double> numbers(std::size_t n) {
    std::vector<double> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = 1.0 + static_cast<double>(i);
    return out;
}

// The doubles in some ranges of a file, read without HDF5.
std::vector<double> doubles_at(const std::string& path, const std::vector<ReadHints::ByteRange>& ranges) {
    std::vector<double> out;
    const int fd = ::open(path.c_str(), O_RDONLY);
    for (const auto& range : ranges) {
        const std::size_t before = out.size();
        require(range.bytes > 0 && range.bytes % sizeof(double) == 0, "a range must hold whole values");
        out.resize(before + range.bytes / sizeof(double));
        require(::pread(fd, out.data() + before, range.bytes, static_cast<off_t>(range.offset)) ==
                    static_cast<ssize_t>(range.bytes), "a range must be inside the file");
    }
    ::close(fd);
    return out;
}

void check_ranges() {
    TemporaryFile temporary("actionet_read_hints_ranges.h5");
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> requests = {
        {0, 1}, {0, 7}, {6, 2}, {7, 7}, {3, 40}, {49, 1}, {0, 50}, {13, 1000}, {49, 1000}};
    {
        const h5::File file(H5Fcreate(temporary.path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
        const auto flat = numbers(50);
        const auto table = numbers(50 * 9);
        create(file.get(), "contiguous", {50}, {}, false, flat);
        create(file.get(), "chunked", {50}, {7}, false, flat);
        create(file.get(), "gzip", {50}, {7}, true, flat);
        create(file.get(), "rows", {50, 9}, {}, false, table);
        create(file.get(), "tiles", {50, 9}, {7, 4}, false, table);
        create(file.get(), "tiles_gzip", {50, 9}, {7, 4}, true, table);
    }
    {
        // Eight values fill the sieve buffer.
        const h5::Property sieve(H5Pcreate(H5P_FILE_ACCESS));
        H5Pset_sieve_buf_size(sieve.get(), 64);
        const h5::File file(H5Fopen(temporary.path.c_str(), H5F_ACC_RDONLY, sieve.get()));
        const h5::Property access(H5Pcreate(H5P_DATASET_ACCESS));
        H5Pset_chunk_cache(access.get(), 1, 0, 1.0);
        const auto bytes = [&](const char* name, std::uint64_t start, std::uint64_t count) {
            const h5::Dataset dataset(H5Dopen2(file.get(), name, access.get()));
            std::uint64_t total = 0;
            for (const auto& range : ReadHints(dataset.get(), 0).byte_ranges(start, count)) total += range.bytes;
            return total;
        };
        require(bytes("contiguous", 3, 1) == 64 && bytes("contiguous", 3, 20) == 160 && bytes("contiguous", 48, 1) == 16,
                "the sieve buffer of contiguous data");
        if (ReadHints::supported(true)) {
            const bool sieved = H5_VERSION_GE(2, 1, 0);
            require(bytes("chunked", 15, 2) == (sieved ? 48 : 16), "the sieve buffer of a chunk");
        }
    }
    // Without a sieve buffer, the ranges hold the requested rows and nothing else.
    const h5::Property no_sieve(H5Pcreate(H5P_FILE_ACCESS));
    H5Pset_sieve_buf_size(no_sieve.get(), 1);
    const h5::File file(H5Fopen(temporary.path.c_str(), H5F_ACC_RDONLY, no_sieve.get()));
    for (const auto& [name, cached] : std::vector<std::pair<std::string, bool>>{
             {"contiguous", true}, {"rows", true}, {"chunked", true}, {"chunked", false}, {"tiles", true}, {"tiles", false},
             {"gzip", true}, {"gzip", false}, {"tiles_gzip", true}, {"tiles_gzip", false}}) {
        // HDF5 loads whole chunks if they fit its cache.
        const h5::Property access(H5Pcreate(H5P_DATASET_ACCESS));
        if (!cached) H5Pset_chunk_cache(access.get(), 1, 0, 1.0);
        const h5::Dataset dataset(H5Dopen2(file.get(), name.c_str(), access.get()));
        const bool chunked = name != "contiguous" && name != "rows";
        ReadHints hints(dataset.get(), 0);
        require(hints.active() == ReadHints::supported(chunked), name + ": the hints are off");
        if (!hints.active()) continue;
        require(hints.byte_ranges(50, 1).empty() && hints.byte_ranges(0, 0).empty(), name + ": bytes of no rows");
        const std::uint64_t cols = name == "rows" || name.rfind("tiles", 0) == 0 ? 9 : 1;
        const std::uint64_t tile = name.rfind("tiles", 0) == 0 ? 4 : cols;
        for (const auto& [start, count] : requests) {
            const std::uint64_t stop = std::min<std::uint64_t>(50, start + count);
            const auto ranges = hints.byte_ranges(start, count);
            for (std::size_t i = 1; i < ranges.size(); ++i) {
                require(ranges[i - 1].offset + ranges[i - 1].bytes != ranges[i].offset, name + ": neighbors must be joined");
            }
            std::vector<double> expected;
            std::vector<std::pair<std::uint64_t, std::uint64_t>> stored;
            const std::uint64_t height = chunked ? 7 : 50;
            for (std::uint64_t row = start / height * height; row < stop; row += height) {
                for (std::uint64_t col = 0; col < cols; col += tile) {
                    if (name == "gzip" || name == "tiles_gzip") {
                        const hsize_t position[2] = {row, col};
                        unsigned mask = 0;
                        haddr_t address = 0;
                        hsize_t bytes = 0;
                        H5Dget_chunk_info_by_coord(dataset.get(), position, &mask, &address, &bytes);
                        stored.emplace_back(address, bytes);
                        continue;
                    }
                    // Tiles at the edges are stored whole; what is outside of the matrix is 0.
                    const bool whole = chunked && cached;
                    for (std::uint64_t r = whole ? row : std::max(row, start); r < (whole ? row + height : std::min(stop, row + height)); ++r) {
                        for (std::uint64_t c = col; c < col + tile; ++c) {
                            expected.push_back(r < 50 && c < cols ? 1.0 + static_cast<double>(r * cols + c) : 0.0);
                        }
                    }
                }
            }
            if (stored.empty()) {
                require(doubles_at(temporary.path, ranges) == expected, name + ": the ranges hold other values");
            } else {
                std::vector<bool> found(std::filesystem::file_size(temporary.path), false), wanted = found;
                for (const auto& range : ranges) std::fill_n(found.begin() + static_cast<long>(range.offset), range.bytes, true);
                for (const auto& [at, bytes] : stored) std::fill_n(wanted.begin() + static_cast<long>(at), bytes, true);
                require(found == wanted, name + ": the ranges are not the stored chunks");
            }
        }
    }
}

// Files and datasets without hints: nothing is asked for, and nothing fails.
void check_no_hints() {
    ReadHints none;
    none.will_read(0, 10);
    require(!none.active() && none.byte_ranges(0, 10).empty(), "a default object must give no hints");
    require(!ReadHints(-1).active(), "an invalid dataset must give no hints");

    TemporaryFile temporary("actionet_read_hints_none.h5");
    const auto values = numbers(20);
    const auto check = [&](const std::string& what, hid_t fcpl, hid_t fapl, H5D_layout_t layout, hsize_t n, bool active) {
        const h5::File file(H5Fcreate(temporary.path.c_str(), H5F_ACC_TRUNC, fcpl, fapl));
        const h5::Space space(H5Screate_simple(1, &n, nullptr));
        const h5::Property dcpl(H5Pcreate(H5P_DATASET_CREATE));
        H5Pset_layout(dcpl.get(), layout);
        const h5::Dataset dataset(H5Dcreate2(file.get(), "x", H5T_IEEE_F64LE, space.get(), H5P_DEFAULT, dcpl.get(), H5P_DEFAULT));
        require(static_cast<bool>(dataset), what + ": no dataset");
        if (n > 0) H5Dwrite(dataset.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
        ReadHints hints(dataset.get(), 0);
        hints.will_read(0, n);
        require(hints.active() == active && hints.byte_ranges(0, n).empty() == !active, what + ": wrong hints");
    };
    const h5::Property block(H5Pcreate(H5P_FILE_CREATE));
    H5Pset_userblock(block.get(), 512);
    const h5::Property core(H5Pcreate(H5P_FILE_ACCESS));
    H5Pset_fapl_core(core.get(), 1 << 16, false);
    check("plain", H5P_DEFAULT, H5P_DEFAULT, H5D_CONTIGUOUS, 20, true);
    check("compact", H5P_DEFAULT, H5P_DEFAULT, H5D_COMPACT, 20, false);
    check("empty", H5P_DEFAULT, H5P_DEFAULT, H5D_CONTIGUOUS, 0, false);
    check("user block", block.get(), H5P_DEFAULT, H5D_CONTIGUOUS, 20, false);
    check("in memory", H5P_DEFAULT, core.get(), H5D_CONTIGUOUS, 20, false);
}

constexpr std::size_t kRows = 6000;
constexpr std::size_t kCols = 1000;

// A matrix with 300 values per slice, as CSR or CSC: 14.4 MB of values and 7.2 MB of indices.
Compressed<double> sparse_matrix() {
    Compressed<double> m;
    m.indptr.push_back(0);
    for (std::size_t row = 0; row < kRows; ++row) {
        for (std::size_t i = 0; i < 300; ++i) {
            m.indices.push_back(static_cast<long long>((row % 3) + 3 * i));
            m.data.push_back(1.0 + static_cast<double>((row * 7 + i) % 50));
        }
        m.indptr.push_back(static_cast<long long>(m.data.size()));
    }
    return m;
}

void write_source(const std::string& path) {
    const h5::File file(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
    const auto m = sparse_matrix();
    SparseLayout chunked;
    chunked.chunk = 5000;
    write_sparse(file.get(), "csr", true, kRows, kCols, m);
    write_sparse(file.get(), "csr_chunked", true, kRows, kCols, m, chunked);
    write_sparse(file.get(), "csc_chunked", false, kCols, kRows, m, chunked);
    for (const auto& [name, chunk] : {std::pair<const char*, std::vector<hsize_t>>{"dense", {}}, {"dense_chunked", {64, 300}}}) {
        const h5::Dataset dense = create(file.get(), name, {2000, kCols}, chunk, false, numbers(2000 * kCols));
        write_string_attr(dense.get(), "encoding-type", "array");
        write_string_attr(dense.get(), "encoding-version", "0.2.0");
    }
}

// Watch the bytes of the datasets of one matrix.
void start_watch(const std::string& path, const std::string& matrix, int fails_after = -1) {
    watch = Watch();
    struct stat info {};
    require(::stat(path.c_str(), &info) == 0, "no source file");
    watch.kind.assign(static_cast<std::size_t>(info.st_size), 0);
    watch.asked.assign(watch.kind.size(), false);
    watch.read = watch.asked;
    watch.fails_after = fails_after;
    const h5::File file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
    const bool dense = matrix.rfind("dense", 0) == 0;
    unsigned char kind = 0;
    for (const std::string name : dense ? std::vector<std::string>{matrix}
                                        : std::vector<std::string>{matrix + "/data", matrix + "/indices"}) {
        const h5::Dataset dataset(H5Dopen2(file.get(), name.c_str(), H5P_DEFAULT));
        ++kind;
        for (const auto& range : ReadHints(dataset.get(), 0).byte_ranges(0, kRows * 300)) {
            std::fill_n(watch.kind.begin() + static_cast<long>(range.offset), range.bytes, kind);
        }
    }
    watch.file = info.st_ino;
}

std::vector<double> stored_values(const std::string& path, const std::string& name) {
    const h5::File file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
    const h5::Dataset dataset(H5Dopen2(file.get(), name.c_str(), H5P_DEFAULT));
    std::size_t n = 1;
    for (const auto length : h5::dataset_shape(dataset.get())) n *= length;
    std::vector<double> out(n);
    require(H5Dread(dataset.get(), H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()) >= 0, "no output " + name);
    return out;
}

// Every transfer asks for what it reads, a batch ahead of the reads and not much more, and
// stores the same with hints, without them, and when the system stops taking them.
void check_transfers() {
    TemporaryFile source("actionet_read_hints_source.h5");
    TemporaryFile destination("actionet_read_hints_destination.h5");
    write_source(source.path);

    constexpr std::size_t kBuffer = std::size_t{2} << 20;
    actionet::h5ad::TransferOptions options;
    options.max_buffer_bytes = kBuffer;
    const auto run = [&](const std::string& matrix, const std::string& operation) {
        const bool dense = matrix.rfind("dense", 0) == 0;
        const bool csc = matrix.rfind("csc", 0) == 0;
        AxisSelection majors, minors;
        if (operation == "half" || operation == "shuffled") {
            majors.indices.emplace();
            for (std::uint64_t i = 0; i < (dense ? 2000 : kRows); ++i) {
                if (i % 5 < 3) majors.indices->push_back(i);
            }
            if (operation == "shuffled") {
                std::mt19937 rng(3);
                std::shuffle(majors.indices->begin(), majors.indices->end(), rng);
            }
        } else if (operation == "minor") {
            minors.indices.emplace();
            for (std::uint64_t i = 0; i < kCols; ++i) {
                if (i % 7 < 4) minors.indices->push_back(i);
            }
        }
        if (operation == "copy" || operation == "shared") {
            actionet::h5ad::copy_matrix(source.path, matrix, destination.path, "out", options, std::nullopt, false);
            // Another copy with the indices of the first one, which are compared with the source.
            if (operation == "shared") {
                actionet::h5ad::copy_matrix(source.path, matrix, destination.path, "again", options, "out", false);
            }
        } else if (operation == "transform") {
            actionet::h5ad::TransformOptions transform;
            transform.transfer = options;
            transform.row_scale.assign(csc ? kCols : dense ? 2000 : kRows, 0.5);
            transform.apply_log = true;
            actionet::h5ad::transform_matrix(source.path, matrix, destination.path, "out", transform);
        } else {
            actionet::h5ad::subset_matrix(source.path, matrix, destination.path, "out", csc ? minors : majors,
                                          csc ? majors : minors, options);
        }
    };
    const auto output = [&](const std::string& matrix) {
        if (matrix.rfind("dense", 0) == 0) return stored_values(destination.path, "out");
        auto values = stored_values(destination.path, "out/data");
        for (const char* name : {"out/indices", "out/indptr"}) {
            const auto more = stored_values(destination.path, name);
            values.insert(values.end(), more.begin(), more.end());
        }
        return values;
    };
    const auto new_destination = [&] {
        const h5::File file(H5Fcreate(destination.path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
        require(static_cast<bool>(file), "no destination file");
    };

    for (const std::string matrix : {"csr", "csr_chunked", "csc_chunked", "dense", "dense_chunked"}) {
        const bool chunked = matrix.find("chunked") != std::string::npos;
        for (const std::string operation : {"half", "shuffled", "minor", "copy", "shared", "transform"}) {
            if (operation == "shared" && matrix.rfind("dense", 0) == 0) continue;
            const std::string what = operation + " of " + matrix;
            new_destination();
            start_watch(source.path, matrix);
            run(matrix, operation);
            watch.file = 0;
            const Watch seen = watch;
            const auto expected = output(matrix);
            if (ReadHints::supported(chunked)) {
                require(seen.hints > 0, what + ": no hint was given");
                // Chunks are looked up after some megabytes, whose reads come without a hint.
                const std::uint64_t first = chunked ? h5::kHintLookupBytes : 0;
                for (const int dataset : {1, 2}) {
                    require(seen.unasked[dataset] <= first, what + ": " + std::to_string(seen.unasked[dataset]) +
                                                                " bytes were read before they were asked for");
                }
                require(seen.waiting <= kBuffer, what + ": " + std::to_string(seen.waiting) +
                                                     " bytes were asked for and never read");
                require(seen.most_waiting > kBuffer / 8, what + ": nothing was asked for ahead");
                // Stored chunks are asked for in windows of 32 MB, which hold these datasets.
                const bool sections = chunked && (operation == "copy" || operation == "shared");
                require(sections || seen.most_waiting <= 3 * kBuffer, what + ": too much was asked for: " + std::to_string(seen.most_waiting));
            }
            for (const int fails_after : {0, 20}) {
                new_destination();
                start_watch(source.path, matrix, fails_after);
                run(matrix, operation);
                watch.file = 0;
                // The datasets of a matrix have hints of their own.
                require(!ReadHints::supported(chunked) || watch.hints > fails_after, what + ": the failure was not reached");
                require(output(matrix) == expected, what + ": other values without hints");
            }
        }
    }
}

// The readers of the compute operators ask for a block before they read it.
void check_readers() {
    TemporaryFile source("actionet_read_hints_blocks.h5");
    write_source(source.path);
    for (const std::string matrix : {"csr", "csr_chunked"}) {
        const auto reader = h5::SparseChunkReader::open(source.path, matrix, "test");
        const std::uint64_t nnz = reader->info().nnz;
        const std::uint64_t block = nnz / 9 + 1;
        std::vector<double> values(block);
        std::vector<std::int32_t> indices(block);
        start_watch(source.path, matrix);
        for (std::uint64_t at = 0; at < nnz; at += block) {
            reader->read_block(at, std::min(block, nnz - at), indices.data(), values.data(), false);
        }
        const int hints = watch.hints;
        // Of a file in the page cache only short ranges are asked for: here at most the ends of the two datasets.
        watch.cached = true;
        reader->read_block(0, block, indices.data(), values.data(), false);
#if defined(RWF_NOWAIT)
        require(watch.hints <= hints + 2, matrix + ": hints for a cached file");
#endif
        watch.file = 0;
        if (!ReadHints::supported(matrix != "csr")) continue;
        const std::uint64_t first = matrix == "csr" ? 0 : h5::kHintLookupBytes;
        require(watch.hints > 0 && watch.unasked[1] <= first && watch.unasked[2] <= first,
                matrix + ": a block was read before it was asked for");
        require(watch.waiting == 0, matrix + ": bytes were asked for and never read");
    }
    for (const std::string matrix : {"dense", "dense_chunked"}) {
        const auto reader = h5::DenseSlabReader::open(source.path, matrix, "test");
        std::vector<double> values(250 * kCols);
        start_watch(source.path, matrix);
        for (std::uint64_t row = 0; row < 2000; row += 250) reader->read_rows_double(row, 250, values.data());
        watch.file = 0;
        if (!ReadHints::supported(matrix != "dense")) continue;
        require(watch.hints > 0 && watch.unasked[1] <= (matrix == "dense" ? 0 : h5::kHintLookupBytes),
                matrix + ": rows were read before they were asked for");
    }
}

// The whole matrix is asked for without a read, and the thread ends with its object.
void check_matrix_read_ahead() {
    TemporaryFile source("actionet_read_hints_matrix.h5");
    write_source(source.path);
    for (const std::string matrix : {"csr", "csr_chunked", "dense", "dense_chunked"}) {
        start_watch(source.path, matrix);
        const std::uint64_t stored = static_cast<std::uint64_t>(
            watch.kind.size() - static_cast<std::size_t>(std::count(watch.kind.begin(), watch.kind.end(), 0)));
        const bool supported = ReadHints::supported(matrix.find("chunked") != std::string::npos);
        {
            actionet::h5ad::MatrixReadAhead ahead(source.path, matrix);
            for (int i = 0; supported && i < 2000 && ahead.bytes_asked() < stored; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            require(!supported || ahead.bytes_asked() == stored, matrix + ": not all bytes were asked for");
        }
        watch.file = 0;
        for (std::size_t at = 0; supported && at < watch.kind.size(); ++at) {
            require(watch.kind[at] == 0 || (watch.asked[at] && !watch.read[at]), matrix + ": a byte was left out, or read");
        }
        // Dropped at once: nothing hangs.
        for (int i = 0; i < 20; ++i) actionet::h5ad::MatrixReadAhead(source.path, matrix);
        // close() ends the thread and closes the file; a second call and the destructor do nothing.
        actionet::h5ad::MatrixReadAhead ahead(source.path, matrix);
        ahead.close();
        const std::uint64_t asked = ahead.bytes_asked();
        ahead.close();
        require(H5Fget_obj_count(H5F_OBJ_ALL, H5F_OBJ_ALL) == 0 && ahead.bytes_asked() == asked,
                matrix + ": close() left an identifier open");
    }
    bool failed = false;
    try {
        actionet::h5ad::MatrixReadAhead(source.path, "nothing");
    } catch (const std::runtime_error&) {
        failed = true;
    }
    require(failed, "a missing matrix must be an error");
}

} // namespace

int main() {
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    check_ranges();
    check_no_hints();
    check_transfers();
    check_readers();
    check_matrix_read_ahead();
    require(H5Fget_obj_count(H5F_OBJ_ALL, H5F_OBJ_ALL) == 0, "identifiers are open at the end");
    if (!ReadHints::supported(true)) std::cout << "not run with this HDF5: hints for chunked datasets\n";
    std::cout << "read hint tests passed" << std::endl;
    return 0;
}
#else
int main() {
    actionet::detail::h5::ReadHints hints;
    hints.will_read(0, 1);
    require(!hints.active() && !actionet::detail::h5::ReadHints::supported(false), "hints on this platform");
    std::cout << "not run on this platform: read hints\n";
    return 0;
}
#endif
