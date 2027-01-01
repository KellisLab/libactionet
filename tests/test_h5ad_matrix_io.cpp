#include "io/backed_h5ad/backed_dense_matrix_operator.hpp"
#include "io/backed_h5ad/backed_sparse_matrix_operator.hpp"
#include "io/backed_h5ad/create_backed_operator.hpp"
#include "io/backed_h5ad/file_lock_error.hpp"
#include "io/backed_h5ad/h5ad_matrix_io.hpp"
#include "io/backed_h5ad/lazy_transform.hpp"

#include "core/parallel.hpp"
#include "h5_fixtures.hpp"

#include <hdf5.h>
#include <omp.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

hid_t create_dcpl(const std::vector<hsize_t>& chunks, bool gzip) {
    hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
    require(dcpl >= 0, "failed to create dcpl");
    if (!chunks.empty()) {
        require(H5Pset_chunk(
                    dcpl, static_cast<int>(chunks.size()), chunks.data()) >= 0,
                "failed to set chunks");
    }
    if (gzip) {
        require(H5Pset_shuffle(dcpl) >= 0, "failed to set shuffle");
        require(H5Pset_deflate(dcpl, 1) >= 0, "failed to set gzip");
        require(H5Pset_fletcher32(dcpl) >= 0, "failed to set checksum");
    }
    return dcpl;
}

template<class T>
hid_t create_1d(hid_t parent, const char* name, hid_t file_type, hid_t mem_type,
                const std::vector<T>& values, bool gzip) {
    const hsize_t dims[1] = {values.size()};
    hid_t space = H5Screate_simple(1, dims, nullptr);
    hid_t dcpl = create_dcpl(
        {std::max<hsize_t>(1, std::min<hsize_t>(4, dims[0]))}, gzip);
    hid_t dataset = H5Dcreate2(
        parent, name, file_type, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    require(dataset >= 0, "failed to create 1d dataset");
    if (!values.empty()) {
        require(H5Dwrite(
                    dataset, mem_type, H5S_ALL, H5S_ALL,
                    H5P_DEFAULT, values.data()) >= 0,
                "failed to write 1d dataset");
    }
    H5Pclose(dcpl);
    H5Sclose(space);
    return dataset;
}

void create_dense(hid_t file, const std::vector<long long>& dense,
                  std::uint64_t rows, std::uint64_t cols) {
    const hsize_t dims[2] = {rows, cols};
    hid_t space = H5Screate_simple(2, dims, nullptr);
    hid_t dcpl = create_dcpl({2, 2}, true);
    hid_t dataset = H5Dcreate2(
        file, "/dense", H5T_STD_I64LE, space,
        H5P_DEFAULT, dcpl, H5P_DEFAULT);
    require(dataset >= 0, "failed to create dense matrix");
    require(H5Dwrite(dataset, H5T_NATIVE_LLONG, H5S_ALL, H5S_ALL,
                     H5P_DEFAULT, dense.data()) >= 0,
            "failed to write dense matrix");
    write_string_attr(dataset, "encoding-type", "array");
    write_string_attr(dataset, "encoding-version", "0.2.0");
    H5Dclose(dataset);
    H5Pclose(dcpl);
    H5Sclose(space);
}

void create_contiguous_dense(
    hid_t file,
    const char* path,
    const std::vector<long long>& dense,
    std::uint64_t rows,
    std::uint64_t cols,
    bool unavailable_filter = false) {
    const hsize_t dims[2] = {rows, cols};
    hid_t space = H5Screate_simple(2, dims, nullptr);
    hid_t dcpl = H5P_DEFAULT;
    hid_t owned_dcpl = -1;
    if (unavailable_filter) {
        owned_dcpl = create_dcpl({2, 2}, false);
        require(H5Pset_filter(
                    owned_dcpl, static_cast<H5Z_filter_t>(32001),
                    H5Z_FLAG_OPTIONAL, 0, nullptr) >= 0,
                "failed to set unavailable optional filter");
        dcpl = owned_dcpl;
    }
    hid_t dataset = H5Dcreate2(
        file, path, H5T_STD_I64LE, space,
        H5P_DEFAULT, dcpl, H5P_DEFAULT);
    require(dataset >= 0, "failed to create dense fixture");
    require(H5Dwrite(dataset, H5T_NATIVE_LLONG, H5S_ALL, H5S_ALL,
                     H5P_DEFAULT, dense.data()) >= 0,
            "failed to write dense fixture");
    write_string_attr(dataset, "encoding-type", "array");
    write_string_attr(dataset, "encoding-version", "0.2.0");
    H5Dclose(dataset);
    if (owned_dcpl >= 0) {
        H5Pclose(owned_dcpl);
    }
    H5Sclose(space);
}

void create_sparse(
    hid_t file,
    const char* path,
    bool csr,
    const std::vector<long long>& data,
    const std::vector<unsigned int>& indices,
    const std::vector<unsigned long long>& indptr,
    std::uint64_t rows,
    std::uint64_t cols) {
    hid_t group = H5Gcreate2(
        file, path, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    require(group >= 0, "failed to create sparse group");
    write_string_attr(group, "encoding-type", csr ? "csr_matrix" : "csc_matrix");
    write_string_attr(group, "encoding-version", "0.1.0");
    write_shape_attr(group, rows, cols);
    H5Dclose(create_1d(
        group, "data", H5T_STD_I64LE, H5T_NATIVE_LLONG, data, true));
    H5Dclose(create_1d(
        group, "indices", H5T_STD_U32LE, H5T_NATIVE_UINT, indices, true));
    H5Dclose(create_1d(
        group, "indptr", H5T_STD_U64LE, H5T_NATIVE_ULLONG, indptr, true));
    H5Gclose(group);
}

void create_signed_sparse(
    hid_t file,
    const char* path,
    const std::vector<long long>& data,
    const std::vector<long long>& indices,
    const std::vector<long long>& indptr,
    std::uint64_t rows,
    std::uint64_t cols) {
    hid_t group = H5Gcreate2(
        file, path, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    write_string_attr(group, "encoding-type", "csr_matrix");
    write_string_attr(group, "encoding-version", "0.1.0");
    write_shape_attr(group, rows, cols);
    H5Dclose(create_1d(
        group, "data", H5T_STD_I64LE, H5T_NATIVE_LLONG, data, false));
    H5Dclose(create_1d(
        group, "indices", H5T_STD_I64LE, H5T_NATIVE_LLONG, indices, false));
    H5Dclose(create_1d(
        group, "indptr", H5T_STD_I64LE, H5T_NATIVE_LLONG, indptr, false));
    H5Gclose(group);
}

std::vector<long long> read_dense(hid_t file, const std::string& path) {
    hid_t dataset = H5Dopen2(file, path.c_str(), H5P_DEFAULT);
    require(dataset >= 0, "failed to open dense result");
    hid_t space = H5Dget_space(dataset);
    hsize_t dims[2] = {0, 0};
    H5Sget_simple_extent_dims(space, dims, nullptr);
    std::vector<long long> values(
        static_cast<std::size_t>(dims[0] * dims[1]), 0);
    if (!values.empty()) {
        require(H5Dread(dataset, H5T_NATIVE_LLONG, H5S_ALL, H5S_ALL,
                        H5P_DEFAULT, values.data()) >= 0,
                "failed to read dense result");
    }
    H5Sclose(space);
    H5Dclose(dataset);
    return values;
}

std::vector<unsigned long long> read_u64_1d(hid_t parent, const char* name) {
    hid_t dataset = H5Dopen2(parent, name, H5P_DEFAULT);
    hid_t space = H5Dget_space(dataset);
    hsize_t dims[1] = {0};
    H5Sget_simple_extent_dims(space, dims, nullptr);
    std::vector<unsigned long long> values(dims[0], 0);
    if (!values.empty()) {
        require(H5Dread(dataset, H5T_NATIVE_ULLONG, H5S_ALL, H5S_ALL,
                        H5P_DEFAULT, values.data()) >= 0,
                "failed to read integer result");
    }
    H5Sclose(space);
    H5Dclose(dataset);
    return values;
}

std::vector<long long> sparse_to_dense(
    hid_t file, const std::string& path, bool csr,
    std::uint64_t rows, std::uint64_t cols) {
    hid_t group = H5Gopen2(file, path.c_str(), H5P_DEFAULT);
    const auto data_unsigned = read_u64_1d(group, "data");
    const auto indices = read_u64_1d(group, "indices");
    const auto indptr = read_u64_1d(group, "indptr");
    std::vector<long long> out(rows * cols, 0);
    for (std::size_t major = 0; major + 1 < indptr.size(); ++major) {
        for (auto position = indptr[major]; position < indptr[major + 1]; ++position) {
            const auto minor = indices[position];
            const auto row = csr ? major : minor;
            const auto col = csr ? minor : major;
            out[row * cols + col] = static_cast<long long>(data_unsigned[position]);
        }
    }
    H5Gclose(group);
    return out;
}

std::vector<long long> dense_reference(
    const std::vector<long long>& source,
    std::uint64_t source_cols,
    const std::vector<std::uint64_t>& rows,
    const std::vector<std::uint64_t>& cols) {
    std::vector<long long> out;
    for (const auto row : rows) {
        for (const auto col : cols) {
            out.push_back(source[row * source_cols + col]);
        }
    }
    return out;
}

struct HeldFile {
    hid_t id = -1;
    ~HeldFile() {
        if (id >= 0) {
            H5Fclose(id);
        }
    }
};

// Keeps HDF5 from printing the error stacks of calls that are expected to fail.
class QuietErrors {
public:
    QuietErrors() {
        H5Eget_auto2(H5E_DEFAULT, &printer_, &data_);
        H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    }
    ~QuietErrors() { H5Eset_auto2(H5E_DEFAULT, printer_, data_); }

private:
    H5E_auto2_t printer_ = nullptr;
    void* data_ = nullptr;
};

// Native reads of a file that another handle in this process already holds
// open, as AnnData does through h5py. With a single libhdf5, HDF5 refuses a
// second open whose file-locking flags differ from the holder's.
void check_native_reads_while_held(
    const std::string& source_path,
    const std::string& destination_path,
    const std::vector<long long>& dense,
    const actionet::h5ad::TransferOptions& options,
    const std::string& label,
    unsigned holder_flags,
    bool holder_disables_locking) {
    hid_t holder_fapl = H5Pcreate(H5P_FILE_ACCESS);
    require(holder_fapl >= 0, label + ": failed to create holder fapl");
    if (holder_disables_locking) {
        require(H5Pset_file_locking(holder_fapl, false, true) >= 0,
                label + ": failed to disable holder file locking");
    }
    HeldFile holder;
    holder.id = H5Fopen(source_path.c_str(), holder_flags, holder_fapl);
    H5Pclose(holder_fapl);
    require(holder.id >= 0, label + ": failed to open holder handle");

    require(actionet::h5ad::inspect_matrix(source_path, "/csr").nnz == 11,
            label + ": inspection of a held file failed");

    const std::vector<std::uint64_t> rows = {4, 0, 2};
    const std::vector<std::uint64_t> cols = {3, 1};
    const auto expected = dense_reference(dense, 4, rows, cols);
    for (const std::string encoding : {"dense", "csr"}) {
        const std::string output = "/held_" + label + "_" + encoding;
        actionet::h5ad::subset_matrix(
            source_path, "/" + encoding, destination_path, output,
            actionet::h5ad::AxisSelection::from_indices(rows),
            actionet::h5ad::AxisSelection::from_indices(cols),
            options);
        hid_t file = H5Fopen(
            destination_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        require(file >= 0, label + ": failed to reopen destination");
        const auto observed = encoding == "dense"
            ? read_dense(file, output)
            : sparse_to_dense(file, output, true, rows.size(), cols.size());
        H5Fclose(file);
        require(observed == expected,
                label + ": subset of a held file differs from reference");
    }

    const std::string copy_output = "/held_" + label + "_copy";
    actionet::h5ad::copy_matrix(
        source_path, "/csc", destination_path, copy_output, options);
    require(actionet::h5ad::validate_matrix(
                destination_path, copy_output,
                actionet::h5ad::ValidationLevel::Full).valid,
            label + ": copy of a held file is invalid");

    std::vector<double> row_sums(5, 0.0);
    for (std::size_t row = 0; row < 5; ++row) {
        for (std::size_t col = 0; col < 4; ++col) {
            row_sums[row] += static_cast<double>(dense[row * 4 + col]);
        }
    }
    for (const std::string encoding : {"dense", "csr"}) {
        const auto op = actionet::createBackedOperator(
            source_path, "/" + encoding, 2);
        require(op->rows() == 5 && op->cols() == 4,
                label + ": backed operator shape mismatch");
        arma::vec y;
        op->matvec(arma::ones<arma::vec>(4), y);
        for (std::size_t row = 0; row < 5; ++row) {
            require(std::abs(y[row] - row_sums[row]) <=
                        1e-12 * std::max(1.0, std::abs(row_sums[row])),
                    label + ": backed operator matvec differs from reference");
        }
    }
}

// Dense float64 values of a matrix written by transform_matrix.
std::vector<double> read_dense_f64(const std::string& path, const std::string& name, std::size_t n) {
    std::vector<double> values(n, 0.0);
    hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    hid_t dataset = H5Dopen2(file, name.c_str(), H5P_DEFAULT);
    require(dataset >= 0, "failed to open transformed dense matrix");
    require(H5Dread(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0,
            "failed to read transformed dense matrix");
    H5Dclose(dataset);
    H5Fclose(file);
    return values;
}

// The lazy transform of the backed operators and the persisted transform at
// pseudocount 1 are one function, the exact log1p: the same doubles, and
// zeros stay zero.
void check_exact_log1p_transform(
    const std::string& source_path,
    const std::string& destination_path,
    const std::vector<long long>& dense,
    const actionet::h5ad::TransferOptions& options) {
    const std::vector<double> row_scale = {0.0, 0.5, 1.0, 3.0, 1e-9};
    const double log_scale = 1.0 / std::log(2.0);
    const auto expected = [&](std::size_t row, std::size_t col) {
        return std::log1p(static_cast<double>(dense[row * 4 + col]) * row_scale[row]) * log_scale;
    };

    const arma::uvec all_cols = arma::regspace<arma::uvec>(0, 3);
    for (const std::string encoding : {"dense", "csr", "csc"}) {
        const auto op = actionet::createBackedOperator(
            source_path, "/" + encoding, 2, row_scale, true, log_scale);
        arma::mat values;
        arma::vec row_sum, row_sum_sq, nnz;
        if (auto* sparse = dynamic_cast<actionet::BackedSparseMatrixOperator*>(op.get())) {
            values = sparse->takeColumnsDense(all_cols);
            sparse->rowStats(row_sum, row_sum_sq, nnz);
        } else {
            auto& dense_op = dynamic_cast<actionet::BackedDenseMatrixOperator&>(*op);
            values = dense_op.takeColumnsDense(all_cols);
            dense_op.rowStats(row_sum, row_sum_sq, nnz);
        }
        for (std::size_t row = 0; row < 5; ++row) {
            double nonzero = 0.0;
            for (std::size_t col = 0; col < 4; ++col) {
                require(values(row, col) == expected(row, col),
                        encoding + ": lazy transform differs from std::log1p");
                if (dense[row * 4 + col] == 0) {
                    require(values(row, col) == 0.0, encoding + ": a zero did not stay zero");
                }
                nonzero += expected(row, col) != 0.0 ? 1.0 : 0.0;
            }
            // Row 0 is scaled by 0: its stored entries are transformed zeros.
            require(encoding != "dense" || nnz(row) == nonzero,
                    "dense rowStats counted a transformed zero");
        }
    }

    // Persisted: log1p at pseudocount 1, otherwise log(x + pseudocount), and 0 for zeros.
    actionet::h5ad::TransformOptions transform;
    transform.row_scale = row_scale;
    transform.apply_log = true;
    transform.log_scale = log_scale;
    transform.output_dtype = actionet::h5ad::TransformDType::Float64;
    transform.transfer = options;
    actionet::h5ad::transform_matrix(source_path, "/dense", destination_path, "/log1p", transform);
    const auto persisted = read_dense_f64(destination_path, "/log1p", 20);
    transform.pseudocount = 0.5;
    actionet::h5ad::transform_matrix(source_path, "/dense", destination_path, "/log_half", transform);
    const auto shifted = read_dense_f64(destination_path, "/log_half", 20);
    for (std::size_t row = 0; row < 5; ++row) {
        for (std::size_t col = 0; col < 4; ++col) {
            const double scaled = static_cast<double>(dense[row * 4 + col]) * row_scale[row];
            require(persisted[row * 4 + col] == actionet::lazy_log1p(scaled, log_scale) &&
                        persisted[row * 4 + col] == expected(row, col),
                    "persisted transform at pseudocount 1 differs from the lazy transform");
            require(shifted[row * 4 + col] == (scaled == 0.0 ? 0.0 : std::log(scaled + 0.5) * log_scale),
                    "persisted transform at pseudocount 0.5 is not log(x + 0.5), and 0 for zeros");
        }
    }
    // Row 4 is scaled by 1e-9: log(1 + x) would lose most digits there.
    require(persisted[4 * 4 + 0] != std::log(1.0 + 12.0 * 1e-9) * log_scale,
            "the fixture does not separate log1p from log(1 + x)");
}

// close() releases everything; a closed operator throws std::invalid_argument
// from every method that reads the matrix and still reports its shape.
void check_closed_operators(const std::string& source_path) {
    const auto expect_closed = [](const std::string& what, const auto& call) {
        try {
            call();
        } catch (const std::invalid_argument& e) {
            require(std::string(e.what()).find("operator is closed") != std::string::npos,
                    what + ": unexpected message: " + e.what());
            return;
        }
        throw std::runtime_error(what + " on a closed operator did not throw std::invalid_argument");
    };
    const arma::mat x_cols(4, 2, arma::fill::ones);
    const arma::mat x_rows(5, 2, arma::fill::ones);
    const arma::uvec cols = {1, 3};
    const arma::imat labels(5, 1, arma::fill::zeros);
    const arma::uvec levels = {1};
    arma::mat y;
    arma::vec a, b, c;

    for (const std::string encoding : {"csr", "csc"}) {
        actionet::BackedSparseMatrixOperator op(source_path, "/" + encoding, 2);
        op.rowStats(a, b, c);  // fills the block buffers
        require(!op.isClosed(), encoding + ": a new operator reports closed");
        op.close();
        op.close();
        require(op.isClosed() && op.rows() == 5 && op.cols() == 4 && op.filePath() == source_path &&
                    op.groupPath() == "/" + encoding,
                encoding + ": a closed operator lost its shape or paths");
        expect_closed(encoding + " matmat", [&] { op.matmat(x_cols, y); });
        expect_closed(encoding + " rmatmat", [&] { op.rmatmat(x_rows, y); });
        expect_closed(encoding + " matvec", [&] { op.matvec(arma::ones<arma::vec>(4), a); });
        expect_closed(encoding + " rmatmat_indicator", [&] { op.rmatmat_indicator(labels, levels, y); });
        expect_closed(encoding + " rowStats", [&] { op.rowStats(a, b, c); });
        expect_closed(encoding + " takeColumnsDense", [&] { op.takeColumnsDense(cols); });
        expect_closed(encoding + " takeColumnsSparse", [&] { op.takeColumnsSparse(cols); });

        actionet::BackedSparseMatrixOperator moved(source_path, "/" + encoding, 2);
        actionet::BackedSparseMatrixOperator target(std::move(moved));
        require(moved.isClosed() && !target.isClosed(), encoding + ": move did not transfer the handles");
        expect_closed(encoding + " moved-from matmat", [&] { moved.matmat(x_cols, y); });
        target.matmat(x_cols, y);
        require(y.n_rows == 5, encoding + ": moved-to operator does not work");
    }

    actionet::BackedDenseMatrixOperator op(source_path, "/dense", 2);
    op.close();
    op.close();
    require(op.isClosed() && op.rows() == 5 && op.cols() == 4, "dense: a closed operator lost its shape");
    arma::mat slab;
    expect_closed("dense matmat", [&] { op.matmat(x_cols, y); });
    expect_closed("dense rmatmat", [&] { op.rmatmat(x_rows, y); });
    expect_closed("dense rowStats", [&] { op.rowStats(a, b, c); });
    expect_closed("dense readSlab", [&] { op.readSlab(0, 2, slab); });
    expect_closed("dense takeColumnsDense", [&] { op.takeColumnsDense(cols); });
    expect_closed("dense takeColumnsSparse", [&] { op.takeColumnsSparse(cols); });
}

// A failed read-only open carries HDF5's reason. Only a failure caused by
// another handle is a FileLockError.
void check_open_errors(const std::string& source_path) {
    const QuietErrors quiet;

    const auto open_error = [](const std::string& path, bool& is_lock_error) {
        is_lock_error = false;
        try {
            actionet::createBackedOperator(path, "/csr", 2);
        } catch (const actionet::h5::FileLockError& e) {
            is_lock_error = true;
            return std::string(e.what());
        } catch (const std::runtime_error& e) {
            return std::string(e.what());
        }
        return std::string();
    };

    bool is_lock_error = false;
    const std::string missing = source_path + ".missing";
    std::string message = open_error(missing, is_lock_error);
    require(!is_lock_error, "a missing file was reported as a lock error");
    require(message.rfind("createBackedOperator: failed to open h5ad file: " + missing + " (HDF5: ", 0) == 0,
            "unexpected message for a missing file: " + message);

    const std::string junk = source_path + ".junk";
    {
        FILE* f = std::fopen(junk.c_str(), "wb");
        require(f != nullptr, "failed to write the junk file");
        std::fputs("this is not an HDF5 file, but it is long enough to be read", f);
        std::fclose(f);
    }
    message = open_error(junk, is_lock_error);
    std::filesystem::remove(junk);
    require(!is_lock_error, "a file that is not HDF5 was reported as a lock error");
    require(message.find("(HDF5: ") != std::string::npos, "no HDF5 reason for a file that is not HDF5: " + message);

    bool threw_path_error = false;
    try {
        actionet::createBackedOperator(source_path, "/no_such_matrix", 2);
    } catch (const actionet::h5::FileLockError&) {
    } catch (const std::runtime_error& e) {
        threw_path_error = std::string(e.what()).find("path not found: /no_such_matrix") != std::string::npos;
    }
    require(threw_path_error, "a missing matrix path did not raise the path error");

    // A holder in this library with other locking flags. HDF5 1.10 compares
    // only the "use locking" flag, which one of the two attempts always
    // matches, so the open succeeds there; HDF5 2.0 has a second comparison,
    // of "ignore disabled locks", that can refuse both attempts. Whenever
    // the open fails, it must be a lock error that names the flags.
    // HDF5_USE_FILE_LOCKING overrides all flags, so the case cannot be built
    // when it is set.
    hbool_t use_locking = 0, ignore_disabled = 0;
    hid_t holder_fapl = H5Pcreate(H5P_FILE_ACCESS);
    require(H5Pget_file_locking(holder_fapl, &use_locking, &ignore_disabled) >= 0,
            "failed to read the default file locking flags");
    if (std::getenv("HDF5_USE_FILE_LOCKING") == nullptr && use_locking) {
        require(H5Pset_file_locking(holder_fapl, true, !ignore_disabled) >= 0,
                "failed to set the holder's file locking flags");
        hid_t holder = H5Fopen(source_path.c_str(), H5F_ACC_RDONLY, holder_fapl);
        require(holder >= 0, "failed to open the holder handle");
        message = open_error(source_path, is_lock_error);
        H5Fclose(holder);
        if (!message.empty()) {
            require(is_lock_error, "mismatched locking flags were not reported as a lock error: " + message);
            require(message.find("flag values don't match") != std::string::npos,
                    "unexpected lock message: " + message);
        }
        // Released: the same open succeeds.
        require(open_error(source_path, is_lock_error).empty(), "the open still fails after the holder closed");
    }
    H5Pclose(holder_fapl);
}

// ---------------------------------------------------------------------------
// Transfers against a plain reference, array by array
// ---------------------------------------------------------------------------

template <class T>
hid_t native_type() {
    if constexpr (std::is_same_v<T, float>) return H5T_NATIVE_FLOAT;
    else if constexpr (std::is_same_v<T, double>) return H5T_NATIVE_DOUBLE;
    else if constexpr (std::is_same_v<T, std::int16_t>) return H5T_NATIVE_INT16;
    else if constexpr (std::is_same_v<T, std::uint8_t>) return H5T_NATIVE_UINT8;
    else if constexpr (std::is_same_v<T, std::int32_t>) return H5T_NATIVE_INT32;
    else if constexpr (std::is_same_v<T, std::uint32_t>) return H5T_NATIVE_UINT32;
    else if constexpr (std::is_same_v<T, std::int64_t>) return H5T_NATIVE_INT64;
    else return H5T_NATIVE_UINT64;
}

// How a dataset is stored. Chunk 0: contiguous. `unlimited`: as AnnData writes the arrays of a
// sparse matrix (maxshape=(None,)), which needs chunks.
struct Storage {
    hsize_t chunk = 0;
    bool gzip = false;
    bool unlimited = false;
};

template <class T>
void store(hid_t parent, const char* name, const std::vector<T>& values, Storage storage) {
    const hsize_t dims[1] = {values.size()};
    const hsize_t most[1] = {H5S_UNLIMITED};
    const hid_t space = H5Screate_simple(1, dims, storage.unlimited ? most : nullptr);
    const hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
    if (storage.chunk > 0) H5Pset_chunk(dcpl, 1, &storage.chunk);
    if (storage.gzip) {
        H5Pset_shuffle(dcpl);
        H5Pset_deflate(dcpl, 1);
    }
    const hid_t dataset = H5Dcreate2(parent, name, native_type<T>(), space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    require(dataset >= 0 && H5Dwrite(dataset, native_type<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0,
            std::string("failed to store ") + name);
    H5Dclose(dataset);
    H5Pclose(dcpl);
    H5Sclose(space);
}

template <class T>
std::vector<T> load(hid_t file, const std::string& path) {
    const hid_t dataset = H5Dopen2(file, path.c_str(), H5P_DEFAULT);
    require(dataset >= 0, "missing dataset " + path);
    const hid_t space = H5Dget_space(dataset);
    std::vector<T> values(static_cast<std::size_t>(H5Sget_simple_extent_npoints(space)));
    require(values.empty() || H5Dread(dataset, native_type<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0,
            "failed to load " + path);
    H5Sclose(space);
    H5Dclose(dataset);
    return values;
}

template <class Value, class Index>
struct Slices {
    std::vector<Value> data;
    std::vector<Index> indices;
    std::vector<std::int64_t> indptr{0};
};

// `n_major` slices, some empty and one full, with values that no conversion to another type keeps.
template <class Value, class Index>
Slices<Value, Index> random_slices(std::size_t n_major, std::size_t n_minor, double density, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform;
    Slices<Value, Index> out;
    for (std::size_t major = 0; major < n_major; ++major) {
        const double keep = major % 11 == 3 ? 0.0 : major == n_major / 2 ? 1.0 : density;
        for (std::size_t minor = 0; minor < n_minor; ++minor) {
            if (uniform(rng) >= keep) continue;
            out.data.push_back(std::is_same_v<Value, double> || std::is_same_v<Value, float>
                                   ? static_cast<Value>(uniform(rng))
                                   : static_cast<Value>(rng()));
            out.indices.push_back(static_cast<Index>(minor));
        }
        out.indptr.push_back(static_cast<std::int64_t>(out.indices.size()));
    }
    return out;
}

template <class Value, class Index>
void store_slices(hid_t file, const std::string& path, bool csr, std::size_t n_major, std::size_t n_minor,
                  const Slices<Value, Index>& m, Storage storage) {
    const hid_t group = H5Gcreate2(file, path.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    require(group >= 0, "failed to create " + path);
    write_string_attr(group, "encoding-type", csr ? "csr_matrix" : "csc_matrix");
    write_string_attr(group, "encoding-version", "0.1.0");
    write_shape_attr(group, csr ? n_major : n_minor, csr ? n_minor : n_major);
    store(group, "data", m.data, storage);
    store(group, "indices", m.indices, storage);
    store(group, "indptr", m.indptr, storage.unlimited ? Storage{16, false, true} : Storage{});
    H5Gclose(group);
}

// Slices in the order of `majors`; within a slice the stored order, and a repeated minor index
// gives its value once per position, in ascending order.
template <class Value, class Index>
Slices<Value, std::int32_t> reference_subset(const Slices<Value, Index>& m, std::size_t n_minor,
                                             const std::vector<std::uint64_t>& majors,
                                             const std::vector<std::uint64_t>& minors) {
    std::vector<std::vector<std::int32_t>> positions(n_minor);
    for (std::size_t i = 0; i < minors.size(); ++i) positions[minors[i]].push_back(static_cast<std::int32_t>(i));
    Slices<Value, std::int32_t> out;
    for (const auto major : majors) {
        for (std::int64_t p = m.indptr[major]; p < m.indptr[major + 1]; ++p) {
            for (const auto position : positions[static_cast<std::size_t>(m.indices[static_cast<std::size_t>(p)])]) {
                out.data.push_back(m.data[static_cast<std::size_t>(p)]);
                out.indices.push_back(position);
            }
        }
        out.indptr.push_back(static_cast<std::int64_t>(out.indices.size()));
    }
    return out;
}

std::vector<std::pair<std::string, std::vector<std::uint64_t>>> selections(std::size_t n, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<std::uint64_t> all(n);
    std::iota(all.begin(), all.end(), std::uint64_t{0});
    std::vector<std::uint64_t> half;
    for (const auto i : all) {
        if (rng() % 2 == 0) half.push_back(i);
    }
    auto shuffled = half;
    std::shuffle(shuffled.begin(), shuffled.end(), rng);
    std::vector<std::uint64_t> drawn(n);
    for (auto& i : drawn) i = rng() % n;
    auto ascending = drawn;
    std::sort(ascending.begin(), ascending.end());
    return {{"all", all}, {"ordered", half}, {"reversed", {half.rbegin(), half.rend()}}, {"shuffled", shuffled},
            {"drawn", drawn}, {"ascending with repeats", ascending}, {"one repeated", std::vector<std::uint64_t>(40, n / 2)},
            {"none", {}}};
}

struct TransferFiles {
    std::string source = (std::filesystem::temp_directory_path() / "actionet_h5ad_transfer_source.h5").string();
    std::string destination = (std::filesystem::temp_directory_path() / "actionet_h5ad_transfer_destination.h5").string();
    TransferFiles() {
        for (const auto& path : {source, destination}) {
            H5Fclose(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
        }
    }
    ~TransferFiles() {
        std::filesystem::remove(source);
        std::filesystem::remove(destination);
    }
};

template <class Value>
void require_slices(const std::string& file_path, const std::string& path, const Slices<Value, std::int32_t>& expected,
                    const std::string& what) {
    const HeldFile file{H5Fopen(file_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
    require(load<std::int64_t>(file.id, path + "/indptr") == expected.indptr, what + ": indptr differs");
    require(load<std::int64_t>(file.id, path + "/indices") ==
                std::vector<std::int64_t>(expected.indices.begin(), expected.indices.end()), what + ": indices differ");
    // Bytes: every value must be the stored one.
    require(load<Value>(file.id, path + "/data") == expected.data, what + ": data differ");
}

// Every selection on both axes of one matrix, under every thread count and budget given.
template <class Value, class Index>
void check_selections(const std::string& name, std::size_t n_major, std::size_t n_minor, double density, Storage storage,
                      const std::vector<int>& threads, const std::vector<std::size_t>& budgets,
                      const std::vector<std::size_t>& batch_rows) {
    const TransferFiles files;
    const auto m = random_slices<Value, Index>(n_major, n_minor, density, 7);
    const int team = omp_get_max_threads();
    for (const bool csr : {true, false}) {
        const std::string path = csr ? "/csr" : "/csc";
        {
            const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
            store_slices(file.id, path, csr, n_major, n_minor, m, storage);
        }
        for (const auto& [major_name, majors] : selections(n_major, 11)) {
            for (const auto& [minor_name, minors] : selections(n_minor, 13)) {
                const auto expected = reference_subset(m, n_minor, majors, minors);
                for (const int count : threads) {
                    for (const std::size_t budget : budgets) {
                        for (const std::size_t max_rows : batch_rows) {
                            omp_set_num_threads(count > 0 ? count : team);
                            actionet::h5ad::TransferOptions options;
                            options.max_buffer_bytes = budget;
                            options.max_rows_per_batch = max_rows;
                            options.gap_merge_bytes = std::min<std::size_t>(budget, 4096);
                            options.collect_span_stats = true;
                            const auto slices = actionet::h5ad::AxisSelection::from_indices(majors);
                            const auto others = actionet::h5ad::AxisSelection::from_indices(minors);
                            const auto stats = actionet::h5ad::subset_matrix(
                                files.source, path, files.destination, "/out", csr ? slices : others,
                                csr ? others : slices, options);
                            const std::string what = name + " " + path + ", slices " + major_name + ", others " + minor_name +
                                                     ", " + std::to_string(count) + " threads, " + std::to_string(budget) +
                                                     " bytes, " + std::to_string(max_rows) + " slices per batch";
                            require_slices(files.destination, "/out", expected, what);
                            require(stats.destination.nnz == expected.data.size() &&
                                        stats.destination.data_item_size == sizeof(Value) &&
                                        stats.destination.datasets[0].dtype == stats.source.datasets[0].dtype &&
                                        stats.destination.datasets[1].dtype == "int32" &&
                                        stats.destination.datasets[2].dtype == "int32",
                                    what + ": unexpected dtypes");
                            // Beyond the budget: a slice that does not fit its half, or one value with all its copies.
                            const std::size_t width = sizeof(Value) + sizeof(std::int64_t);
                            require(stats.peak_buffer_bytes <=
                                        std::max(budget / 2, n_minor * width) + std::max(budget / 2, minors.size() * width),
                                    what + ": the buffers exceed the budget");
                            std::uint64_t bytes = 0;
                            double packing = 0.0;
                            for (const auto& span : stats.spans) {
                                bytes += span.source_bytes;
                                packing += span.packing_seconds;
                                require(span.major_start < span.major_end && span.major_end <= n_major &&
                                            span.selected_major_entries <= max_rows, what + ": unexpected span");
                            }
                            require(stats.spans.size() == stats.span_count && bytes == stats.source_bytes_read &&
                                        2 * stats.span_count == stats.hdf5_read_calls &&
                                        std::abs(packing - stats.packing_seconds) <= 1e-6,
                                    what + ": the spans do not add up");
                        }
                    }
                }
            }
        }
    }
    omp_set_num_threads(team);
}

void check_transfers() {
    const std::vector<std::size_t> small = {1, 600, 5000, 128u << 20};
    // Value and index types, on few values.
    check_selections<float, std::int32_t>("float, int32, contiguous", 60, 45, 0.2, {}, {0}, small, {16384});
    check_selections<double, std::uint32_t>("double, uint32, chunks", 60, 45, 0.2, {37}, {0}, small, {3, 16384});
    check_selections<std::int64_t, std::int64_t>("int64, int64, gzip", 60, 45, 0.2, {37, true}, {0}, small, {16384});
    check_selections<std::uint8_t, std::uint64_t>("uint8, uint64, chunks", 60, 45, 0.2, {37}, {0}, small, {16384});
    check_selections<std::int16_t, std::int16_t>("int16, int16, gzip", 60, 45, 0.2, {37, true}, {0}, small, {16384});
    // Batches that the team works on: more than 65536 values.
    const std::vector<std::size_t> large = {300000, 5000000};
    check_selections<double, std::int32_t>("double, int32, chunks", 700, 400, 0.6, {1000}, {1, 2, 0}, large, {16384});
    check_selections<std::int32_t, std::int64_t>("int32, int64, gzip", 700, 400, 0.6, {20000, true}, {0}, large, {16384});
}

void store_dense(hid_t file, const char* path, const std::vector<double>& values, hsize_t rows, hsize_t cols,
                 const std::vector<hsize_t>& chunks, bool gzip, const hsize_t* most = nullptr) {
    const hsize_t dims[2] = {rows, cols};
    const hid_t space = H5Screate_simple(2, dims, most);
    const hid_t dcpl = create_dcpl(chunks, gzip);
    const hid_t dataset = H5Dcreate2(file, path, H5T_NATIVE_DOUBLE, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    require(dataset >= 0 && H5Dwrite(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0,
            "failed to store a dense matrix");
    write_string_attr(dataset, "encoding-type", "array");
    write_string_attr(dataset, "encoding-version", "0.2.0");
    H5Dclose(dataset);
    H5Pclose(dcpl);
    H5Sclose(space);
}

void check_dense_transfers() {
    const TransferFiles files;
    constexpr std::size_t kRows = 60;
    constexpr std::size_t kCols = 45;
    std::vector<double> values(kRows * kCols);
    std::iota(values.begin(), values.end(), 0.5);
    {
        const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
        store_dense(file.id, "/contiguous", values, kRows, kCols, {}, false);
        store_dense(file.id, "/chunks", values, kRows, kCols, {7, 11}, false);
        store_dense(file.id, "/gzip", values, kRows, kCols, {7, 45}, true);
    }
    for (const auto& [row_name, rows] : selections(kRows, 11)) {
        for (const auto& [col_name, cols] : selections(kCols, 13)) {
            std::vector<double> expected;
            for (const auto row : rows) {
                for (const auto col : cols) expected.push_back(values[row * kCols + col]);
            }
            const std::size_t one_row = (kCols + cols.size()) * sizeof(double);
            for (const std::string path : {"/contiguous", "/chunks", "/gzip"}) {
                for (const std::size_t budget : {one_row, 7 * one_row + 13, std::size_t{1} << 20}) {
                    actionet::h5ad::TransferOptions options;
                    options.max_buffer_bytes = budget;
                    options.gap_merge_bytes = kCols * sizeof(double);
                    const auto stats = actionet::h5ad::subset_matrix(
                        files.source, path, files.destination, "/out", actionet::h5ad::AxisSelection::from_indices(rows),
                        actionet::h5ad::AxisSelection::from_indices(cols), options);
                    const std::string what = "dense " + path + ", rows " + row_name + ", columns " + col_name + ", " +
                                             std::to_string(budget) + " bytes";
                    require(stats.peak_buffer_bytes <= budget, what + ": the buffers exceed the budget");
                    // Rows of one row of chunks are read together, or each read would load all its chunks.
                    require(path == "/contiguous" || budget < (std::size_t{1} << 20) || stats.span_count <= (kRows + 6) / 7,
                            what + ": " + std::to_string(stats.span_count) + " reads");
                    const HeldFile file{H5Fopen(files.destination.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
                    require(load<double>(file.id, "/out") == expected, what + ": values differ");
                }
            }
        }
    }
}

std::string error_of(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::exception& error) {
        return error.what();
    }
    return "";
}

std::uint64_t stored_bytes(const actionet::h5ad::MatrixInfo& info, std::size_t dataset) {
    return info.datasets[dataset].stored_bytes;
}

// Bad indices are errors, except where whole slices are copied in order and as they are. Indices of
// another width or sign than the output's are converted, and always checked: in subsets, copies and
// transforms. A transform checks the others for negative values only.
template <class Index>
void check_bad_index(Index bad, bool converted, std::int64_t stored, const std::string& message) {
    const TransferFiles files;
    Slices<double, Index> m;
    m.data = {1, 2, 3, 4};
    m.indices = {0, 1, bad, 2};
    m.indptr = {0, 2, 4};
    {
        const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
        store_slices(file.id, "/csr", true, 2, 3, m, {});
    }
    const auto subset = [&](std::vector<std::uint64_t> rows, std::vector<std::uint64_t> cols) {
        return error_of([&] {
            actionet::h5ad::subset_matrix(files.source, "/csr", files.destination, "/out",
                                          actionet::h5ad::AxisSelection::from_indices(std::move(rows)),
                                          actionet::h5ad::AxisSelection::from_indices(std::move(cols)));
        });
    };
    require(subset({1, 0}, {0, 1, 2}) == message, "a bad index in whole slices out of order: " + message);
    require(subset({0, 1}, {0, 2}) == message && subset({1}, {2, 2}) == message, "a bad index in a part of a slice: " + message);
    require(subset({0}, {0, 2}).empty(), "a slice without the bad index");
    const std::string ordered = subset({0, 1}, {0, 1, 2});
    require(ordered == (converted ? message : ""), "whole slices in order: " + ordered);
    if (!converted) {
        const HeldFile file{H5Fopen(files.destination.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        require(load<std::int64_t>(file.id, "/out/indices")[2] == stored, "whole slices are not copied as they are");
    }
    const std::string copied = error_of([&] {
        actionet::h5ad::copy_matrix(files.source, "/csr", files.destination, "/copy");
    });
    require(copied == (converted ? message : ""), "a copy: " + copied);
    actionet::h5ad::TransformOptions transform;
    transform.row_scale = {1.0, 2.0};
    const std::string transformed = error_of([&] {
        actionet::h5ad::transform_matrix(files.source, "/csr", files.destination, "/transformed", transform);
    });
    // Of a conversion, a transform rejects the indices that the output's type cannot hold.
    const bool negative = message == "Sparse indices contain a negative value";
    const bool beyond = !negative && static_cast<std::uint64_t>(bad) > std::uint64_t{0x7fffffff};
    require(transformed == (negative || (converted && beyond) ? message : ""), "a transform: " + transformed);
}

void check_bad_indices() {
    const std::string outside = "H5AD sparse index exceeds minor-axis bounds";
    const std::string negative = "Sparse indices contain a negative value";
    check_bad_index<std::int32_t>(3, false, 3, outside);
    check_bad_index<std::int32_t>(-1, false, -1, negative);
    check_bad_index<std::uint32_t>(3000000000u, true, 0, outside);
    check_bad_index<std::uint32_t>(3, true, 0, outside);
    check_bad_index<std::int64_t>(std::int64_t{1} << 32, true, 0, outside);
    check_bad_index<std::int64_t>(-1, true, 0, negative);
    check_bad_index<std::uint64_t>(std::uint64_t{1} << 63, true, 0, outside);
    check_bad_index<std::uint64_t>(std::uint64_t{1} << 32, true, 0, outside);
}

// Unsigned indices that fit the output are copied exactly, and those that do not are an error, also
// where the width stays: uint32 to int32, and uint64 to int64 for a minor axis beyond int32.
void check_unsigned_indices() {
    using actionet::h5ad::copy_matrix;
    const std::string outside = "H5AD sparse index exceeds minor-axis bounds";
    {
        const TransferFiles files;
        const auto narrow = random_slices<double, std::uint32_t>(60, 45, 0.2, 7);
        const auto wide = random_slices<double, std::uint64_t>(60, 45, 0.2, 7);
        for (const bool csr : {true, false}) {
            const std::string what = csr ? "csr" : "csc";
            {
                const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
                store_slices(file.id, "/" + what + "32", csr, 60, 45, narrow, {37, true});
                store_slices(file.id, "/" + what + "64", csr, 60, 45, wide, {37});
            }
            for (const std::string bits : {"32", "64"}) {
                const auto stats = copy_matrix(files.source, "/" + what + bits, files.destination, "/copy");
                const auto& m = bits == "32" ? narrow.data : wide.data;
                const HeldFile file{H5Fopen(files.destination.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
                const auto indices = load<std::int64_t>(file.id, "/copy/indices");
                require(load<double>(file.id, "/copy/data") == m && stats.destination.datasets[1].dtype == "int32" &&
                            stats.bytes_copied_raw == stored_bytes(stats.source, 0) &&
                            (bits == "32" ? std::vector<std::int64_t>(narrow.indices.begin(), narrow.indices.end())
                                          : std::vector<std::int64_t>(wide.indices.begin(), wide.indices.end())) == indices,
                        what + bits + ": unsigned indices were not copied exactly");
            }
        }
    }
    // A minor axis of 5e9: indices are int64 in the output, as wide as uint64.
    const TransferFiles files;
    const std::uint64_t cols = 5000000000ULL;
    Slices<double, std::uint64_t> m;
    m.data = {1.5, 2.5, 3.5, 4.5};
    m.indices = {0, (std::uint64_t{1} << 32) + 1, cols - 1, 7};
    m.indptr = {0, 2, 4};
    auto bad = m;
    bad.indices[2] = std::uint64_t{1} << 63;
    {
        const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
        for (const auto& [path, slices] : {std::pair<const char*, const Slices<double, std::uint64_t>*>{"/m", &m},
                                           {"/bad", &bad}}) {
            const hid_t group = H5Gcreate2(file.id, path, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            write_string_attr(group, "encoding-type", "csr_matrix");
            write_string_attr(group, "encoding-version", "0.1.0");
            write_shape_attr(group, 2, cols);
            store(group, "data", slices->data, {});
            store(group, "indices", slices->indices, {});
            store(group, "indptr", slices->indptr, {});
            H5Gclose(group);
        }
    }
    copy_matrix(files.source, "/m", files.destination, "/copy");
    {
        const HeldFile file{H5Fopen(files.destination.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        require(load<std::uint64_t>(file.id, "/copy/indices") == m.indices && load<double>(file.id, "/copy/data") == m.data,
                "uint64 indices beyond int32 were not copied exactly");
    }
    require(error_of([&] { copy_matrix(files.source, "/bad", files.destination, "/copy"); }) == outside,
            "a uint64 index beyond int64 was copied");
}

// ---------------------------------------------------------------------------
// Copies
// ---------------------------------------------------------------------------

// copy_matrix gives what subset_matrix gives for complete axes: the same arrays and layout.
template <class Value>
actionet::h5ad::TransferStats require_copy(const TransferFiles& files, const std::string& path, const std::string& what,
                                           actionet::h5ad::LayoutPolicy policy = actionet::h5ad::LayoutPolicy::Preserve,
                                           std::size_t budget = 128u << 20) {
    using actionet::h5ad::AxisSelection;
    actionet::h5ad::TransferOptions options;
    options.layout_policy = policy;
    options.max_buffer_bytes = budget;
    const auto stats = actionet::h5ad::copy_matrix(files.source, path, files.destination, "/copy", options);
    const auto whole = actionet::h5ad::subset_matrix(files.source, path, files.destination, "/whole",
                                                     AxisSelection::all(), AxisSelection::all(), options);
    require(stats.peak_buffer_bytes <= std::max<std::size_t>(budget, 1u << 20), what + ": the buffers exceed the budget");
    for (std::size_t i = 0; i < whole.destination.datasets.size(); ++i) {
        const auto& a = stats.destination.datasets[i];
        const auto& b = whole.destination.datasets[i];
        require(a.dtype == b.dtype && a.shape == b.shape && a.layout == b.layout && a.chunks == b.chunks &&
                    a.filters.size() == b.filters.size(), what + ": the layout of " + a.name + " differs");
        for (std::size_t f = 0; f < a.filters.size(); ++f) {
            require(a.filters[f].id == b.filters[f].id && a.filters[f].client_data == b.filters[f].client_data,
                    what + ": the filters of " + a.name + " differ");
        }
    }
    require(stats.destination_bytes_written == whole.destination_bytes_written &&
                stats.source_bytes_read == whole.source_bytes_read && stats.gap_bytes_read == 0,
            what + ": the byte counts differ");
    const HeldFile file{H5Fopen(files.destination.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
    if (whole.destination.datasets.size() == 1) {
        require(load<Value>(file.id, "/copy") == load<Value>(file.id, "/whole"), what + ": the values differ");
    } else {
        require(load<Value>(file.id, "/copy/data") == load<Value>(file.id, "/whole/data") &&
                    load<std::int64_t>(file.id, "/copy/indices") == load<std::int64_t>(file.id, "/whole/indices") &&
                    load<std::int64_t>(file.id, "/copy/indptr") == load<std::int64_t>(file.id, "/whole/indptr"),
                what + ": the arrays differ");
    }
    return stats;
}

// Replace a dataset of 1-D doubles in chunks of 37 behind shuffle and gzip: write(dataset, dcpl) fills it.
void replace_data(hid_t file, const std::string& path, hsize_t count, hid_t dcpl, const std::function<void(hid_t)>& write) {
    H5Ldelete(file, path.c_str(), H5P_DEFAULT);
    const hsize_t chunk = 37;
    if (H5Pget_layout(dcpl) != H5D_CHUNKED) H5Pset_chunk(dcpl, 1, &chunk);  // else it would reset the chunk options
    H5Pset_shuffle(dcpl);
    H5Pset_deflate(dcpl, 1);
    const hid_t space = H5Screate_simple(1, &count, nullptr);
    const hid_t dataset = H5Dcreate2(file, path.c_str(), H5T_NATIVE_DOUBLE, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    require(dataset >= 0, "failed to replace " + path);
    write(dataset);
    H5Dclose(dataset);
    H5Sclose(space);
    H5Pclose(dcpl);
}

std::uint32_t filter_mask(const std::string& file_path, const std::string& path, hsize_t offset) {
    const HeldFile file{H5Fopen(file_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
    const hid_t dataset = H5Dopen2(file.id, path.c_str(), H5P_DEFAULT);
    unsigned int mask = 0;
    haddr_t address = 0;
    hsize_t bytes = 0;
    require(H5Dget_chunk_info_by_coord(dataset, &offset, &mask, &address, &bytes) >= 0, "no chunk in " + path);
    H5Dclose(dataset);
    return mask;
}

void check_copies() {
    const auto uncompressed = actionet::h5ad::LayoutPolicy::Uncompressed;
    const auto small = random_slices<double, std::int32_t>(60, 45, 0.2, 7);  // the last chunk of 37 is not full
    const auto wide = random_slices<double, std::int64_t>(60, 45, 0.2, 7);
    const auto count = static_cast<hsize_t>(small.data.size());
    require(count % 37 != 0, "the fixture has no partial chunk");
    for (const bool csr : {true, false}) {
        for (const Storage storage : {Storage{}, Storage{37}, Storage{37, true}, Storage{std::size_t{1} << 20}}) {
            const TransferFiles files;
            {
                const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
                if (storage.chunk <= count) store_slices(file.id, "/m", csr, 60, 45, small, storage);
                if (storage.chunk <= count) store_slices(file.id, "/wide", csr, 60, 45, wide, storage);
                store_slices(file.id, "/empty", csr, 3, 45, Slices<double, std::int32_t>{{}, {}, {0, 0, 0, 0}}, {});
            }
            require_copy<double>(files, "/empty", "empty");
            if (storage.chunk > count) continue;
            const std::string what = std::string(csr ? "csr" : "csc") + ", chunks of " + std::to_string(storage.chunk) +
                                     (storage.gzip ? ", gzip" : "");
            for (const std::size_t budget : {std::size_t{1}, std::size_t{1000}, std::size_t{128} << 20}) {
                const auto preserve = actionet::h5ad::LayoutPolicy::Preserve;
                const auto raw = require_copy<double>(files, "/m", what, preserve, budget);
                require(raw.bytes_decoded == 0 &&
                            raw.bytes_copied_raw == stored_bytes(raw.source, 0) + stored_bytes(raw.source, 1),
                        what + ": not copied as it is stored");
                const auto narrowed = require_copy<double>(files, "/wide", what + ", int64 indices", preserve, budget);
                require(narrowed.bytes_decoded == 8 * count && narrowed.bytes_copied_raw == stored_bytes(narrowed.source, 0),
                        what + ": only the int64 indices need a conversion");
                const auto plain = require_copy<double>(files, "/m", what + ", uncompressed", uncompressed, budget);
                require((plain.bytes_decoded > 0) == storage.gzip && !plain.destination.filtered,
                        what + ": unexpected conversion without filters");
            }
        }
    }

    // Two guarded sections of chunks, and an unfiltered chunk of 40 MB, which is written as 32 MB.
    {
        const TransferFiles files;
        const std::size_t n = 5000001;
        Slices<double, std::int32_t> row;
        row.data.resize(n);
        std::iota(row.data.begin(), row.data.end(), 0.25);
        row.indices.resize(n);
        std::iota(row.indices.begin(), row.indices.end(), 0);
        row.indptr = {0, static_cast<std::int64_t>(n)};
        {
            const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
            store_slices(file.id, "/sections", true, 1, n, row, {100000});
            store_slices(file.id, "/large", true, 1, n, row, {5000000});
        }
        require(require_copy<double>(files, "/sections", "sections").bytes_decoded == 0, "chunks were converted");
        const auto large = require_copy<double>(files, "/large", "chunks above 32 MB");
        require(large.bytes_decoded == 8 * n && large.destination.datasets[0].chunks[0] == 4194304 &&
                    large.bytes_copied_raw == stored_bytes(large.source, 1), "unexpected copy of large chunks");
    }

    // Filter masks, chunks that were never written, and partial chunks that skip the filters.
    {
        const TransferFiles files;
        std::vector<double> values(small.data);
        {
            const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
            for (const char* path : {"/masked", "/missing"}) store_slices(file.id, path, true, 60, 45, small, {37, true});
            replace_data(file.id, "/masked/data", count, H5Pcreate(H5P_DATASET_CREATE), [&](hid_t dataset) {
                H5Dwrite(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
                const hsize_t offset = 37;  // the second chunk without both filters
                require(H5Dwrite_chunk(dataset, H5P_DEFAULT, 3, &offset, 37 * sizeof(double), values.data() + 37) >= 0,
                        "failed to write a chunk");
            });
            const hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
            const double fill = 7.0;
            H5Pset_fill_value(dcpl, H5T_NATIVE_DOUBLE, &fill);
            replace_data(file.id, "/missing/data", count, dcpl, [&](hid_t dataset) {
                const hsize_t offset = 37;
                require(H5Dwrite_chunk(dataset, H5P_DEFAULT, 3, &offset, 37 * sizeof(double), values.data() + 37) >= 0,
                        "failed to write a chunk");
            });
        }
        require(require_copy<double>(files, "/masked", "filter mask").bytes_decoded == 0, "a masked chunk was converted");
        require(filter_mask(files.destination, "/copy/data", 0) == 0 && filter_mask(files.destination, "/copy/data", 37) == 3,
                "the filter mask of a chunk is lost");
        require(require_copy<double>(files, "/missing", "missing chunks").bytes_decoded == 8 * count,
                "missing chunks were not read as fill values");
        const HeldFile file{H5Fopen(files.destination.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        const auto copied = load<double>(file.id, "/copy/data");
        require(copied[0] == 7.0 && copied[37] == values[37] && copied[74] == 7.0, "missing chunks lost their fill value");
    }
    {
        const TransferFiles files;
        const hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
        H5Pset_libver_bounds(fapl, H5F_LIBVER_V110, H5F_LIBVER_LATEST);
        const HeldFile file{H5Fcreate(files.source.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl)};
        H5Pclose(fapl);
        store_slices(file.id, "/edges", true, 60, 45, small, {37, true});
        const hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
        const hsize_t chunk = 37;
        H5Pset_chunk(dcpl, 1, &chunk);
        require(H5Pset_chunk_opts(dcpl, H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS) >= 0, "failed to set chunk options");
        replace_data(file.id, "/edges/data", count, dcpl, [&](hid_t dataset) {
            H5Dwrite(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, small.data.data());
        });
        H5Fflush(file.id, H5F_SCOPE_GLOBAL);
        require(require_copy<double>(files, "/edges", "unfiltered partial chunks").bytes_decoded == 8 * count,
                "a partial chunk without filters was copied as if it had them");
    }

    // Dense matrices.
    {
        const TransferFiles files;
        std::vector<double> values(60 * 45);
        std::iota(values.begin(), values.end(), 0.5);
        {
            const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
            store_dense(file.id, "/contiguous", values, 60, 45, {}, false);
            store_dense(file.id, "/chunks", values, 60, 45, {7, 11}, false);
            store_dense(file.id, "/gzip", values, 60, 45, {7, 11}, true);
        }
        for (const std::string path : {"/contiguous", "/chunks", "/gzip"}) {
            const auto raw = require_copy<double>(files, path, "dense " + path);
            require(raw.bytes_decoded == 0 && raw.bytes_copied_raw == stored_bytes(raw.source, 0),
                    "dense " + path + " was not copied as it is stored");
        }
        require(require_copy<double>(files, "/gzip", "dense, uncompressed", uncompressed).bytes_copied_raw == 0,
                "a dense copy without filters needs a conversion");
    }
}

// A copy that shares the indices of a matrix in the destination file.
void check_shared_indices() {
    using actionet::h5ad::copy_matrix;
    const TransferFiles files;
    const auto m = random_slices<double, std::int64_t>(60, 45, 0.2, 7);
    auto layer = m;
    for (auto& value : layer.data) value *= 0.5;
    auto other = m;
    std::swap(other.indices[0], other.indices[1]);
    {
        const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
        store_slices(file.id, "/X", true, 60, 45, m, {37});
        store_slices(file.id, "/layer", true, 60, 45, layer, {37, true});
        store_slices(file.id, "/other", true, 60, 45, other, {37});
        store_slices(file.id, "/columns", false, 60, 45, m, {37});
        store_dense(file.id, "/dense", std::vector<double>(6, 1.0), 2, 3, {}, false);
    }
    const std::uint64_t count = m.data.size();
    copy_matrix(files.source, "/X", files.destination, "/X");
    for (const bool exact : {false, true}) {
        const auto stats = copy_matrix(files.source, "/layer", files.destination, "/layer", {}, "/X", exact);
        require(stats.bytes_decoded == 0 && stats.bytes_copied_raw == stored_bytes(stats.source, 0) &&
                    stats.source_bytes_read == 8 * count && stats.destination.datasets.size() == 3,
                "a copy with shared indices read them");
        const HeldFile file{H5Fopen(files.destination.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
        require(load<double>(file.id, "/layer/data") == layer.data &&
                    load<std::int64_t>(file.id, "/layer/indices") == m.indices &&
                    load<std::int64_t>(file.id, "/layer/indptr") == m.indptr,
                "a copy with shared indices differs");
        for (const auto& [dataset, links] : {std::pair<const char*, unsigned>{"/layer/indices", 2}, {"/layer/indptr", 1}}) {
            H5O_info_t info;
#if H5_VERSION_GE(1, 12, 0)
            H5Oget_info_by_name(file.id, dataset, &info, H5O_INFO_BASIC, H5P_DEFAULT);
#else
            H5Oget_info_by_name(file.id, dataset, &info, H5P_DEFAULT);
#endif
            require(info.rc == links, std::string("unexpected number of links to ") + dataset);
        }
    }
    const QuietErrors quiet;
    const auto error = [&](const std::string& source, const std::string& destination, const std::string& structure) {
        return error_of([&] { copy_matrix(files.source, source, files.destination, destination, {}, structure); });
    };
    require(error("/other", "/new", "/X") == "The hard-link source has different indices", "different indices were linked");
    require(error("/columns", "/new", "/X") == "The hard-link source has an incompatible sparse structure",
            "another orientation was linked");
    require(!error("/layer", "/X", "/X").empty() && !error("/layer", "/new", "/none").empty() &&
                !error("/dense", "/new", "/X").empty(), "an impossible link was accepted");
    require(error_of([&] { actionet::h5ad::inspect_matrix(files.destination, "/new"); }) != "" &&
                actionet::h5ad::inspect_matrix(files.destination, "/X").nnz == count,
            "a rejected link changed the destination");
}

// Stored chunks are copied in guarded sections of at most 64 chunks, with a cancellation point
// before each. A chunk that is stored larger than its values (random bits behind gzip) ends its
// section, and the buffer grows before the next one.
void check_copy_sections() {
    const TransferFiles files;
    const std::size_t n = 100000;  // 100 chunks of 1000 values
    Slices<double, std::int32_t> plain;
    plain.data.resize(n);
    std::iota(plain.data.begin(), plain.data.end(), 0.25);
    plain.indices.resize(n);
    std::iota(plain.indices.begin(), plain.indices.end(), 0);
    plain.indptr = {0, static_cast<std::int64_t>(n)};
    auto noise = plain;
    std::mt19937_64 rng(5);
    for (auto& value : noise.data) {
        const std::uint64_t bits = rng();  // NaNs too: they are compared by their bits
        std::memcpy(&value, &bits, sizeof(value));
    }
    {
        const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
        store_slices(file.id, "/plain", true, 1, n, plain, {1000});
        store_slices(file.id, "/noise", true, 1, n, noise, {1000, true});
    }
    int polled = 0;
    {
        const actionet::CancellationToken token([&] { return ++polled < 0; }, std::chrono::milliseconds(0));
        const actionet::CancellationScope scope(&token);
        const auto stats = actionet::h5ad::copy_matrix(files.source, "/plain", files.destination, "/copy");
        require(stats.bytes_decoded == 0 && stats.hdf5_read_calls == 200, "small chunks were not copied as they are");
    }
    require(polled == 4, "copied chunks of " + std::to_string(polled) + " sections, not 2 of data and 2 of indices");
    const auto stats = actionet::h5ad::copy_matrix(files.source, "/noise", files.destination, "/noise");
    require(stats.bytes_decoded == 0 && stored_bytes(stats.source, 0) > 8 * n && stats.peak_buffer_bytes > 8000,
            "a chunk larger than its values did not grow the buffer");
    const HeldFile file{H5Fopen(files.destination.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
    const auto copied = load<double>(file.id, "/noise/data");
    require(copied.size() == n && std::memcmp(copied.data(), noise.data.data(), n * sizeof(double)) == 0 &&
                load<double>(file.id, "/copy/data") == plain.data,
            "chunks copied in sections differ");
}

// Scale-offset is converted, not copied as stored: the copy has another fill value, and its
// parameters come from it.
void check_scale_offset() {
    unsigned int config = 0;
    if (H5Zfilter_avail(H5Z_FILTER_SCALEOFFSET) <= 0 || H5Zget_filter_info(H5Z_FILTER_SCALEOFFSET, &config) < 0 ||
        (config & H5Z_FILTER_CONFIG_ENCODE_ENABLED) == 0) {
        std::cout << "not run with this HDF5: scale-offset\n";
        return;
    }
    const TransferFiles files;
    auto m = random_slices<std::int32_t, std::int32_t>(60, 45, 0.2, 7);
    for (std::size_t i = 0; i < m.data.size(); ++i) m.data[i] = i % 5 == 0 ? 7 : static_cast<std::int32_t>(i % 97);
    {
        const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
        store_slices(file.id, "/m", true, 60, 45, m, {37});
        H5Ldelete(file.id, "/m/data", H5P_DEFAULT);
        const hsize_t count = m.data.size();
        const hsize_t chunk = 37;
        const std::int32_t fill = 7;
        const hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
        H5Pset_chunk(dcpl, 1, &chunk);
        H5Pset_fill_value(dcpl, H5T_NATIVE_INT32, &fill);
        require(H5Pset_scaleoffset(dcpl, H5Z_SO_INT, H5Z_SO_INT_MINBITS_DEFAULT) >= 0, "no scale-offset");
        const hid_t space = H5Screate_simple(1, &count, nullptr);
        const hid_t dataset = H5Dcreate2(file.id, "/m/data", H5T_STD_I32LE, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
        require(dataset >= 0 && H5Dwrite(dataset, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, m.data.data()) >= 0,
                "failed to store scale-offset values");
        H5Dclose(dataset);
        H5Sclose(space);
        H5Pclose(dcpl);
    }
    const auto stats = actionet::h5ad::copy_matrix(files.source, "/m", files.destination, "/copy");
    require(stats.bytes_decoded == 4 * m.data.size() && stats.bytes_copied_raw == stored_bytes(stats.source, 1) &&
                stats.destination.datasets[0].filters.size() == 1 &&
                stats.destination.datasets[0].filters[0].id == H5Z_FILTER_SCALEOFFSET,
            "scale-offset values were copied as they are stored");
    const HeldFile file{H5Fopen(files.destination.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
    require(load<std::int32_t>(file.id, "/copy/data") == m.data, "scale-offset values changed in a copy");
}

// The largest dimensions of a dataset.
std::vector<hsize_t> max_dims(const std::string& file_path, const std::string& path) {
    const HeldFile file{H5Fopen(file_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
    const hid_t dataset = H5Dopen2(file.id, path.c_str(), H5P_DEFAULT);
    require(dataset >= 0, "missing dataset " + path);
    const hid_t space = H5Dget_space(dataset);
    std::vector<hsize_t> dims(static_cast<std::size_t>(H5Sget_simple_extent_ndims(space)));
    std::vector<hsize_t> most(dims.size());
    H5Sget_simple_extent_dims(space, dims.data(), most.data());
    H5Sclose(space);
    H5Dclose(dataset);
    return most;
}

// Outputs can grow on the axes on which their sources can, and only there, as AnnData appends to
// its sparse arrays. Chunks, filters, values and the raw copies stay.
void check_extendable() {
    using actionet::h5ad::AxisSelection;
    constexpr hsize_t kUnlimited = H5S_UNLIMITED;
    const auto m = random_slices<double, std::int32_t>(60, 45, 0.2, 7);
    std::vector<double> values(60 * 45);
    std::iota(values.begin(), values.end(), 0.5);
    const QuietErrors quiet;
    for (const bool unlimited : {false, true}) {
        const TransferFiles files;
        const hsize_t rows_open[2] = {kUnlimited, 45};
        const hsize_t all_open[2] = {kUnlimited, kUnlimited};
        {
            const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
            store_slices(file.id, "/csr", true, 60, 45, m, {37, false, unlimited});
            store_slices(file.id, "/csc", false, 60, 45, m, {37, false, unlimited});
            store_slices(file.id, "/gzip", true, 60, 45, m, {37, true, unlimited});
            store_dense(file.id, "/dense", values, 60, 45, {7, 11}, false, unlimited ? rows_open : nullptr);
            store_dense(file.id, "/dense_both", values, 60, 45, {7, 11}, true, unlimited ? all_open : nullptr);
        }
        const std::string kind = unlimited ? "unlimited " : "fixed ";
        // `grows`: data and indices grow as they are written, whatever the source.
        const auto expect = [&](const std::string& path, bool grows, const std::string& what) {
            for (const std::string name : {"data", "indices", "indptr"}) {
                const bool open = max_dims(files.destination, path + "/" + name)[0] == kUnlimited;
                require(open == (unlimited || (grows && name != "indptr")), kind + what + ": the " + name + " of " + path +
                                                                                 (open ? " can" : " cannot") + " grow");
            }
        };
        for (const std::string path : {"/csr", "/csc", "/gzip"}) {
            const bool csr = path != "/csc";
            const auto stats = actionet::h5ad::copy_matrix(files.source, path, files.destination, "/copy");
            require(stats.bytes_decoded == 0 &&
                        stats.bytes_copied_raw == stored_bytes(stats.source, 0) + stored_bytes(stats.source, 1),
                    kind + path + ": not copied as it is stored");
            expect("/copy", false, "copy of");
            actionet::h5ad::TransferOptions plain;
            plain.layout_policy = actionet::h5ad::LayoutPolicy::Uncompressed;
            actionet::h5ad::copy_matrix(files.source, path, files.destination, "/plain", plain);
            expect("/plain", false, "converting copy of");
            {
                const HeldFile file{H5Fopen(files.destination.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
                require(load<double>(file.id, "/copy/data") == m.data && load<double>(file.id, "/plain/data") == m.data,
                        kind + path + ": a copy differs");
                const hid_t data = H5Dopen2(file.id, "/plain/data", H5P_DEFAULT);
                const hsize_t more = m.data.size() + 10;
                require((H5Dset_extent(data, &more) >= 0) == unlimited, kind + path + ": appending to a copy");
                H5Dclose(data);
            }
            std::vector<std::uint64_t> odd;
            for (std::uint64_t i = 1; i < 60; i += 2) odd.push_back(i);
            const std::vector<std::uint64_t> some = {0, 4, 9, 44};
            const auto majors = AxisSelection::from_indices(odd);
            const auto minors = AxisSelection::from_indices(some);
            actionet::h5ad::subset_matrix(files.source, path, files.destination, "/slices", csr ? majors : AxisSelection::all(),
                                          csr ? AxisSelection::all() : majors);
            expect("/slices", false, "subset of slices of");
            actionet::h5ad::subset_matrix(files.source, path, files.destination, "/minor", csr ? AxisSelection::all() : minors,
                                          csr ? minors : AxisSelection::all());
            expect("/minor", true, "subset of the minor axis of");
            actionet::h5ad::TransformOptions transform;
            transform.row_scale.assign(csr ? 60 : 45, 0.5);
            transform.apply_log = true;
            actionet::h5ad::transform_matrix(files.source, path, files.destination, "/transformed", transform);
            expect("/transformed", false, "transform of");
            transform.destination_structure_path = "/copy";
            actionet::h5ad::transform_matrix(files.source, path, files.destination, "/linked", transform);
            expect("/linked", false, "transform with shared indices of");
        }
        for (const std::string path : {"/dense", "/dense_both"}) {
            const auto source = max_dims(files.source, path);
            const std::string what = kind + path;
            const auto stats = actionet::h5ad::copy_matrix(files.source, path, files.destination, "/copy");
            require(stats.bytes_decoded == 0 && stats.bytes_copied_raw == stored_bytes(stats.source, 0),
                    what + ": not copied as it is stored");
            require(max_dims(files.destination, "/copy") == source, what + ": a copy grows elsewhere");
            {
                const HeldFile file{H5Fopen(files.destination.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)};
                require(load<double>(file.id, "/copy") == values, what + ": a copy differs");
            }
            actionet::h5ad::TransferOptions plain;
            plain.layout_policy = actionet::h5ad::LayoutPolicy::Uncompressed;
            actionet::h5ad::copy_matrix(files.source, path, files.destination, "/plain", plain);
            actionet::h5ad::subset_matrix(files.source, path, files.destination, "/rows",
                                          AxisSelection::from_indices({1, 3, 5}), AxisSelection::from_indices({0, 2}));
            actionet::h5ad::TransformOptions transform;
            transform.row_scale.assign(60, 0.5);
            actionet::h5ad::transform_matrix(files.source, path, files.destination, "/transformed", transform);
            for (const std::string output : {"/plain", "/rows", "/transformed"}) {
                const auto most = max_dims(files.destination, output);
                require((most[0] == kUnlimited) == (source[0] == kUnlimited) &&
                            (most[1] == kUnlimited) == (source[1] == kUnlimited),
                        what + ": " + output + " grows elsewhere");
            }
        }
    }
}

// MatrixReadAhead::close() closes the file at once; a second call and the destructor do nothing.
void check_read_ahead_close() {
    const TransferFiles files;
    {
        const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
        store_slices(file.id, "/m", true, 60, 45, random_slices<double, std::int32_t>(60, 45, 0.2, 7), {37});
    }
    actionet::h5ad::MatrixReadAhead ahead(files.source, "/m");
    require(H5Fget_obj_count(static_cast<hid_t>(H5F_OBJ_ALL), H5F_OBJ_ALL) > 0, "the read-ahead has no file open");
    ahead.close();
    const std::uint64_t asked = ahead.bytes_asked();
    ahead.close();
    require(H5Fget_obj_count(static_cast<hid_t>(H5F_OBJ_ALL), H5F_OBJ_ALL) == 0 && ahead.bytes_asked() == asked,
            "close() left an identifier open");
}

// A transfer that is cancelled stops at the next read and leaves no HDF5 identifier open.
void check_interrupts() {
    const TransferFiles files;
    const auto m = random_slices<double, std::int32_t>(400, 50, 0.5, 3);
    {
        const HeldFile file{H5Fopen(files.source.c_str(), H5F_ACC_RDWR, H5P_DEFAULT)};
        store_slices(file.id, "/csr", true, 400, 50, m, {64, true});
        store_dense(file.id, "/dense", std::vector<double>(400 * 50, 1.5), 400, 50, {}, false);
    }
    actionet::h5ad::TransferOptions options;
    options.max_buffer_bytes = 4000;
    const auto odd = [] {
        std::vector<std::uint64_t> out;
        for (std::uint64_t i = 1; i < 400; i += 2) out.push_back(i);
        return actionet::h5ad::AxisSelection::from_indices(out);
    }();
    const auto subset = [&](const std::string& path) {
        return [&, path] {
            actionet::h5ad::subset_matrix(files.source, path, files.destination, "/out", odd,
                                          actionet::h5ad::AxisSelection::all(), options);
        };
    };
    const auto copy = [&](const std::string& path, const std::string& structure) {
        return [&, path, structure] {
            actionet::h5ad::copy_matrix(files.source, path, files.destination, "/out", options,
                                        structure.empty() ? std::nullopt : std::make_optional(structure));
        };
    };
    actionet::h5ad::TransformOptions transform;
    transform.row_scale.assign(400, 2.0);
    transform.transfer = options;
    const auto transformed = [&](const std::string& path) {
        return [&, path] { actionet::h5ad::transform_matrix(files.source, path, files.destination, "/out", transform); };
    };
    actionet::h5ad::copy_matrix(files.source, "/csr", files.destination, "/structure");
    // Stored chunks are copied in sections of at most 64, with a cancellation point before each: data and
    // indices have more than 128 chunks of 64 values.
    const std::vector<std::pair<std::function<void()>, std::vector<int>>> runs = {
        {subset("/csr"), {1, 5}}, {subset("/dense"), {1, 5}}, {copy("/dense", ""), {1, 5}},
        {copy("/csr", ""), {1, 5}}, {copy("/csr", "/structure"), {1, 5}},
        {transformed("/csr"), {1, 20}}, {transformed("/dense"), {1, 5}}};
    for (const auto& [run, stops] : runs) {
        for (const int polls : stops) {
            int polled = 0;
            const actionet::CancellationToken token([&] { return ++polled == polls; }, std::chrono::milliseconds(0));
            const actionet::CancellationScope scope(&token);
            bool cancelled = false;
            try {
                run();
            } catch (const actionet::Cancelled&) {
                cancelled = true;
            }
            require(cancelled && polled == polls, "a transfer did not stop at the next read");
            require(H5Fget_obj_count(static_cast<hid_t>(H5F_OBJ_ALL), H5F_OBJ_ALL) == 0,
                    "an interrupted transfer left HDF5 identifiers open");
        }
        run();  // no cancellation state is left, and the destination can be written
    }
}

} // namespace

int main() {
    const auto base = std::filesystem::temp_directory_path();
    const auto source_path = (base / "actionet_h5ad_native_source.h5").string();
    const auto destination_path = (base / "actionet_h5ad_native_destination.h5").string();
    std::filesystem::remove(source_path);
    std::filesystem::remove(destination_path);

    const std::vector<long long> dense = {
        0, 9007199254740995LL, 0, 4,
        5, 0, 6, 0,
        0, 7, 0, 8,
        9, 0, 10, 11,
        12, 13, 0, 0,
    };
    const std::vector<long long> csr_data = {
        9007199254740995LL, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    const std::vector<unsigned int> csr_indices = {
        1, 3, 0, 2, 1, 3, 0, 2, 3, 0, 1};
    const std::vector<unsigned long long> csr_indptr = {0, 2, 4, 6, 9, 11};
    const std::vector<long long> csc_data = {
        5, 9, 12, 9007199254740995LL, 7, 13, 6, 10, 4, 8, 11};
    const std::vector<unsigned int> csc_indices = {
        1, 3, 4, 0, 2, 4, 1, 3, 0, 2, 3};
    const std::vector<unsigned long long> csc_indptr = {0, 3, 6, 8, 11};

    hid_t source = H5Fcreate(
        source_path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    require(source >= 0, "failed to create source file");
    create_dense(source, dense, 5, 4);
    create_contiguous_dense(source, "/dense_contiguous", dense, 5, 4);
    create_contiguous_dense(
        source, "/unavailable_filter", dense, 5, 4, true);
    create_sparse(
        source, "/csr", true, csr_data, csr_indices, csr_indptr, 5, 4);
    create_sparse(
        source, "/csc", false, csc_data, csc_indices, csc_indptr, 5, 4);
    create_sparse(
        source, "/empty", true,
        std::vector<long long>{},
        std::vector<unsigned int>{},
        std::vector<unsigned long long>{0, 0, 0},
        2, 3);
    create_sparse(
        source, "/bad_indptr", true,
        std::vector<long long>{1},
        std::vector<unsigned int>{0},
        std::vector<unsigned long long>{0, 2},
        1, 2);
    create_sparse(
        source, "/bad_index", true,
        std::vector<long long>{1},
        std::vector<unsigned int>{5},
        std::vector<unsigned long long>{0, 1},
        1, 2);
    create_signed_sparse(
        source, "/signed_indices", csr_data,
        std::vector<long long>(csr_indices.begin(), csr_indices.end()),
        std::vector<long long>(csr_indptr.begin(), csr_indptr.end()),
        5, 4);
    require(H5Ocopy(
                source, "/dense_contiguous", source, "/unknown_encoding",
                H5P_DEFAULT, H5P_DEFAULT) >= 0,
            "failed to copy unknown-encoding fixture");
    hid_t unknown = H5Dopen2(source, "/unknown_encoding", H5P_DEFAULT);
    require(H5Adelete(unknown, "encoding-version") >= 0,
            "failed to replace encoding version");
    write_string_attr(unknown, "encoding-version", "9.9.9");
    H5Dclose(unknown);
    H5Fclose(source);
    hid_t destination = H5Fcreate(
        destination_path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    H5Fclose(destination);

    const auto info = actionet::h5ad::inspect_matrix(source_path, "/csr");
    require(info.rows == 5 && info.cols == 4 && info.nnz == 11,
            "sparse inspection mismatch");
    require(info.filtered, "gzip fixture was not detected as filtered");
    require(info.datasets.size() == 3 &&
                info.datasets[0].name == "data" &&
                info.datasets[0].dtype == "int64" &&
                info.datasets[0].layout == "chunked" &&
                info.datasets[0].chunks == std::vector<std::uint64_t>{4} &&
                info.datasets[0].filters.size() == 3 &&
                info.logical_bytes > 0 && info.stored_bytes > 0,
            "sparse storage inventory mismatch");
    require(actionet::h5ad::validate_matrix(
                source_path, "/csr", actionet::h5ad::ValidationLevel::Full).valid,
            "valid sparse fixture was rejected");
    require(actionet::h5ad::inspect_matrix(source_path, "/empty").nnz == 0,
            "empty sparse fixture inspection failed");
    require(!actionet::h5ad::validate_matrix(
                 source_path, "/bad_indptr",
                 actionet::h5ad::ValidationLevel::Structural).valid,
            "malformed sparse indptr was accepted");
    require(actionet::h5ad::validate_matrix(
                source_path, "/bad_index",
                actionet::h5ad::ValidationLevel::Structural).valid &&
                !actionet::h5ad::validate_matrix(
                     source_path, "/bad_index",
                     actionet::h5ad::ValidationLevel::Full).valid,
            "full validation did not reject an invalid sparse index");
    bool unknown_encoding_rejected = false;
    try {
        actionet::h5ad::inspect_matrix(source_path, "/unknown_encoding");
    } catch (const std::exception&) {
        unknown_encoding_rejected = true;
    }
    require(unknown_encoding_rejected, "unknown encoding version was accepted");

    const std::vector<std::vector<std::uint64_t>> row_cases = {
        {0, 1, 2, 3, 4}, {}, {2}, {1, 2, 3}, {0, 2, 4}, {4, 0, 4, 1},
        {4, 3, 2, 1, 0}};
    const std::vector<std::vector<std::uint64_t>> col_cases = {
        {0, 1, 2, 3}, {}, {3}, {1, 2}, {3, 1, 3, 0}, {3, 2, 1, 0}};
    actionet::h5ad::TransferOptions options;
    options.max_buffer_bytes = 1024;
    options.max_rows_per_batch = 2;
    options.collect_span_stats = true;

    actionet::h5ad::copy_matrix(
        source_path, "/signed_indices",
        destination_path, "/signed_indices_copy", options);
    require(actionet::h5ad::validate_matrix(
                destination_path, "/signed_indices_copy",
                actionet::h5ad::ValidationLevel::Full).valid,
            "signed sparse indices did not transfer");
    actionet::h5ad::copy_matrix(
        source_path, "/dense_contiguous",
        destination_path, "/dense_contiguous_copy", options);
    require(actionet::h5ad::inspect_matrix(
                destination_path, "/dense_contiguous_copy")
                .datasets[0].layout == "contiguous",
            "contiguous dense layout was not preserved");

    hid_t sentinel_file = H5Fopen(
        destination_path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    const hsize_t sentinel_dims[1] = {1};
    hid_t sentinel_space = H5Screate_simple(1, sentinel_dims, nullptr);
    hid_t sentinel = H5Dcreate2(
        sentinel_file, "/sentinel", H5T_STD_I64LE, sentinel_space,
        H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    const long long sentinel_value = 42;
    H5Dwrite(
        sentinel, H5T_NATIVE_LLONG, H5S_ALL, H5S_ALL,
        H5P_DEFAULT, &sentinel_value);
    H5Dclose(sentinel);
    H5Sclose(sentinel_space);
    H5Fclose(sentinel_file);
    bool unavailable_filter_rejected = false;
    try {
        actionet::h5ad::copy_matrix(
            source_path, "/unavailable_filter",
            destination_path, "/sentinel", options);
    } catch (const std::exception&) {
        unavailable_filter_rejected = true;
    }
    require(
        unavailable_filter_rejected,
        "unavailable filter encoder was accepted");
    sentinel_file = H5Fopen(
        destination_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    sentinel = H5Dopen2(sentinel_file, "/sentinel", H5P_DEFAULT);
    long long observed_sentinel = 0;
    H5Dread(
        sentinel, H5T_NATIVE_LLONG, H5S_ALL, H5S_ALL,
        H5P_DEFAULT, &observed_sentinel);
    H5Dclose(sentinel);
    H5Fclose(sentinel_file);
    require(
        observed_sentinel == sentinel_value,
        "capability rejection mutated the destination");

    std::size_t case_number = 0;
    for (const auto& rows : row_cases) {
        for (const auto& cols : col_cases) {
            const auto expected = dense_reference(dense, 4, rows, cols);
            for (const std::string encoding : {"dense", "csr", "csc"}) {
                const std::string output =
                    "/case_" + std::to_string(case_number++) + "_" + encoding;
                const auto stats = actionet::h5ad::subset_matrix(
                    source_path, "/" + encoding, destination_path, output,
                    actionet::h5ad::AxisSelection::from_indices(rows),
                    actionet::h5ad::AxisSelection::from_indices(cols),
                    options);
                require(stats.destination.rows == rows.size() &&
                            stats.destination.cols == cols.size(),
                        "destination shape mismatch");
                require(!stats.destination.datasets.empty(),
                        "destination storage inventory is empty");
                hid_t file = H5Fopen(
                    destination_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
                const auto observed = encoding == "dense"
                    ? read_dense(file, output)
                    : sparse_to_dense(
                          file, output, encoding == "csr",
                          rows.size(), cols.size());
                H5Fclose(file);
                require(observed == expected,
                        "native selector result differs from dense reference");
            }
        }
    }

    std::mt19937_64 rng(1729);
    for (std::size_t trial = 0; trial < 40; ++trial) {
        std::vector<std::uint64_t> rows(rng() % 8);
        std::vector<std::uint64_t> cols(rng() % 7);
        for (auto& row : rows) {
            row = rng() % 5;
        }
        for (auto& col : cols) {
            col = rng() % 4;
        }
        const auto expected = dense_reference(dense, 4, rows, cols);
        for (const std::string encoding : {"dense", "csr", "csc"}) {
            const std::string output =
                "/property_" + std::to_string(trial) + "_" + encoding;
            actionet::h5ad::subset_matrix(
                source_path, "/" + encoding, destination_path, output,
                actionet::h5ad::AxisSelection::from_indices(rows),
                actionet::h5ad::AxisSelection::from_indices(cols),
                options);
            hid_t file = H5Fopen(
                destination_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
            const auto observed = encoding == "dense"
                ? read_dense(file, output)
                : sparse_to_dense(
                      file, output, encoding == "csr",
                      rows.size(), cols.size());
            H5Fclose(file);
            require(observed == expected,
                    "random native selector differs from dense reference");
        }
    }

    actionet::h5ad::TransferOptions uncompressed = options;
    uncompressed.layout_policy = actionet::h5ad::LayoutPolicy::Uncompressed;
    actionet::h5ad::copy_matrix(
        source_path, "/csr", destination_path, "/uncompressed", uncompressed);
    const auto copied = actionet::h5ad::inspect_matrix(
        destination_path, "/uncompressed");
    require(!copied.filtered, "Uncompressed policy retained an HDF5 filter");

    actionet::h5ad::copy_matrix(
        source_path, "/csr", destination_path, "/structure", options);
    actionet::h5ad::TransformOptions transform;
    transform.row_scale = {0.0, 0.5, 1.0, 3.0, 0.25};
    transform.apply_log = false;
    transform.output_dtype = actionet::h5ad::TransformDType::Float64;
    transform.transfer = options;
    transform.destination_structure_path = "/structure";
    actionet::h5ad::transform_matrix(
        source_path, "/csr", destination_path, "/transformed", transform);
    hid_t transformed_file = H5Fopen(
        destination_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    const auto transformed = sparse_to_dense(
        transformed_file, "/transformed", true, 5, 4);
    H5Fclose(transformed_file);
    const std::vector<long long> transformed_expected = {
        0, 0, 0, 0,
        2, 0, 3, 0,
        0, 7, 0, 8,
        27, 0, 30, 33,
        3, 3, 0, 0,
    };
    require(transformed == transformed_expected,
            "native sparse transform differs from expected values");

    // Holder with HDF5's default flags, as h5py opens by default: native
    // read-only opens share it on the first attempt.
    check_native_reads_while_held(
        source_path, destination_path, dense, options,
        "default_ro", H5F_ACC_RDONLY, false);
    // Holder with locking disabled: the first attempt is refused and the
    // locking-disabled retry shares it.
    check_native_reads_while_held(
        source_path, destination_path, dense, options,
        "nolock_ro", H5F_ACC_RDONLY, true);
    // Read-write holder with default flags (AnnData backed="r+").
    check_native_reads_while_held(
        source_path, destination_path, dense, options,
        "default_rw", H5F_ACC_RDWR, false);

    check_exact_log1p_transform(source_path, destination_path, dense, options);
    check_closed_operators(source_path);
    check_open_errors(source_path);

    std::filesystem::remove(source_path);
    std::filesystem::remove(destination_path);

    check_transfers();
    check_dense_transfers();
    check_bad_indices();
    check_unsigned_indices();
    check_copies();
    check_copy_sections();
    check_scale_offset();
    check_extendable();
    check_shared_indices();
    check_read_ahead_close();
    check_interrupts();
    std::cout << "h5ad native matrix I/O tests passed\n";
    return 0;
}
