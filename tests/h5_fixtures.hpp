#ifndef ACTIONET_TESTS_H5_FIXTURES_HPP
#define ACTIONET_TESTS_H5_FIXTURES_HPP

// Writers of small AnnData matrices for the test programs of the HDF5 code.

#include "test_common.hpp"

#include <hdf5.h>

#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

inline void write_string_attr(hid_t object, const char* name, const char* value) {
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

/// @brief The attribute "shape" of a sparse matrix.
inline void write_shape_attr(hid_t group, std::size_t rows, std::size_t cols) {
    const long long shape[2] = {static_cast<long long>(rows), static_cast<long long>(cols)};
    const hsize_t dims[1] = {2};
    const hid_t space = H5Screate_simple(1, dims, nullptr);
    const hid_t attr = H5Acreate2(group, "shape", H5T_STD_I64LE, space, H5P_DEFAULT, H5P_DEFAULT);
    require(attr >= 0 && H5Awrite(attr, H5T_NATIVE_LLONG, shape) >= 0, "failed to write a shape attribute");
    H5Aclose(attr);
    H5Sclose(space);
}

/// @brief One dataset. @p chunk 0: contiguous.
inline void write_1d(hid_t parent, const char* name, hid_t file_type, hid_t memory_type, const void* values,
                     std::size_t count, hsize_t chunk = 0) {
    const hsize_t dims[1] = {count};
    const hid_t space = H5Screate_simple(1, dims, nullptr);
    hid_t dcpl = H5P_DEFAULT;
    if (chunk > 0 && count > 0) {
        dcpl = H5Pcreate(H5P_DATASET_CREATE);
        H5Pset_chunk(dcpl, 1, &chunk);
    }
    const hid_t dataset = H5Dcreate2(parent, name, file_type, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    require(dataset >= 0, std::string("failed to create dataset ") + name);
    if (count > 0) {
        require(H5Dwrite(dataset, memory_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) >= 0,
                std::string("failed to write dataset ") + name);
    }
    H5Dclose(dataset);
    if (dcpl != H5P_DEFAULT) H5Pclose(dcpl);
    H5Sclose(space);
}

/// @brief The arrays of a CSR or CSC matrix.
template <class Value>
struct Compressed {
    std::vector<Value> data;
    std::vector<long long> indices;
    std::vector<long long> indptr;
};

/// @brief How write_sparse() stores a matrix.
struct SparseLayout {
    hid_t data_type = H5T_IEEE_F64LE;
    hid_t indices_type = H5T_STD_I32LE;
    hid_t indptr_type = H5T_STD_I64LE;
    hsize_t chunk = 0;               // of data and indices; 0: contiguous
    const char* encoding = nullptr;  // default: by orientation
    bool with_indices = true;
};

template <class Value>
void write_sparse(hid_t file, const char* path, bool csr, std::size_t rows, std::size_t cols,
                  const Compressed<Value>& m, const SparseLayout& layout = {}) {
    static_assert(std::is_same_v<Value, float> || std::is_same_v<Value, double>);
    const hid_t group = H5Gcreate2(file, path, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    require(group >= 0, std::string("failed to create group ") + path);
    write_string_attr(group, "encoding-type",
                      layout.encoding != nullptr ? layout.encoding : (csr ? "csr_matrix" : "csc_matrix"));
    write_string_attr(group, "encoding-version", "0.1.0");
    write_shape_attr(group, rows, cols);
    write_1d(group, "data", layout.data_type, std::is_same_v<Value, float> ? H5T_NATIVE_FLOAT : H5T_NATIVE_DOUBLE,
             m.data.data(), m.data.size(), layout.chunk);
    if (layout.with_indices) {
        write_1d(group, "indices", layout.indices_type, H5T_NATIVE_LLONG, m.indices.data(), m.indices.size(), layout.chunk);
    }
    write_1d(group, "indptr", layout.indptr_type, H5T_NATIVE_LLONG, m.indptr.data(), m.indptr.size());
    H5Gclose(group);
}

#endif // ACTIONET_TESTS_H5_FIXTURES_HPP
