// SPDX-License-Identifier: MIT
//
// Internal HDF5 helpers shared across the backed_h5ad translation units.
// This header is intentionally private (kept under src/, not include/) so it
// does not participate in libactionet's public API.
//
// Every helper here that calls HDF5 takes an ``actionet::h5::H5Guard``
// (io/h5_guard.hpp) for its HDF5 calls, and so does the closing of a
// ``Handle``.  Guards nest, so a guarded caller may use them.  Allocation and
// conversion of the values read happen outside the guard of the helper.

#pragma once

#include "io/backed_h5ad/file_lock_error.hpp"
#include "io/h5_guard.hpp"

#include <hdf5.h>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// H5Pset_file_locking first shipped in HDF5 1.10.7 and 1.12.1; 1.12.0 lacks it.
#if !H5_VERSION_GE(1, 10, 7)
#error "libactionet requires HDF5 >= 1.10.7 (H5Pset_file_locking)"
#endif
#if H5_VERS_MAJOR == 1 && H5_VERS_MINOR == 12 && H5_VERS_RELEASE == 0
#error "libactionet does not support HDF5 1.12.0 (no H5Pset_file_locking); use 1.12.1 or newer"
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#include <fcntl.h>
#endif

namespace actionet::detail::h5 {

    using actionet::h5::H5Guard;

    /// Move-only owner for one HDF5 identifier. Closing it is a guarded
    /// section.
    template <herr_t (*Closer)(hid_t)>
    class Handle {
    public:
        Handle() = default;
        explicit Handle(hid_t id) : id_(id) {}
        ~Handle() { reset(); }

        Handle(const Handle&) = delete;
        Handle& operator=(const Handle&) = delete;
        Handle(Handle&& other) noexcept : id_(other.release()) {}
        Handle& operator=(Handle&& other) noexcept {
            if (this != &other) {
                reset(other.release());
            }
            return *this;
        }

        hid_t get() const { return id_; }
        explicit operator bool() const { return id_ >= 0; }
        hid_t release() {
            const hid_t value = id_;
            id_ = -1;
            return value;
        }
        void reset(hid_t next = -1) {
            if (id_ >= 0) {
                const H5Guard guard;
                Closer(id_);
            }
            id_ = next;
        }
        /// Close now and throw if that fails. For objects that were written: a
        /// close can write data that HDF5 still holds (a compressed chunk, the
        /// superblock), and the destructor cannot report that it failed.
        void close(const char* err_context) {
            if (id_ < 0) {
                return;
            }
            const H5Guard guard;
            if (Closer(release()) < 0) {
                throw std::runtime_error(err_context);
            }
        }

    private:
        hid_t id_ = -1;
    };

    using File = Handle<H5Fclose>;
    using Group = Handle<H5Gclose>;
    using Dataset = Handle<H5Dclose>;
    using Space = Handle<H5Sclose>;
    using Type = Handle<H5Tclose>;
    using Attribute = Handle<H5Aclose>;
    using Property = Handle<H5Pclose>;

    /// Throw ``std::runtime_error(msg)`` when ``ok`` is false.
    ///
    /// Centralises the tiny "assert-or-throw" pattern that the three
    /// backed_h5ad TUs previously duplicated as file-local ``check_h5``.
    inline void check_h5(bool ok, const char* msg) {
        if (!ok) {
            throw std::runtime_error(msg);
        }
    }

    /// What a failed ``H5Fopen`` left on HDF5's error stack.
    struct OpenFailure {
        /// Message of the innermost frame, the cause (for example "unable to
        /// open file: name = '...', errno = 2, error message = 'No such file
        /// or directory', ..."). Empty if the stack is empty.
        std::string reason;
        /// A frame reports a file lock that could not be taken, a writer that
        /// has marked the file, or mismatched locking or SWMR flags of a
        /// handle in this library.
        bool lock_condition = false;
        /// A frame carries errno EAGAIN or EWOULDBLOCK: another handle holds
        /// the lock, or the file system asks to try again.
        bool try_again = false;
        /// A lock failed because the file system has no locks: a retry fails too.
        bool no_lock_support = false;
        /// The path of the file in lower case. HDF5 quotes it in its messages,
        /// where it must not be taken for one of the texts below.
        std::string path;
    };

    inline std::string lower_case(std::string text) {
        std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return text;
    }

    /// ``H5Ewalk2`` callback that fills an ``OpenFailure``.
    ///
    /// The lock messages are those of HDF5 1.10.10 and 2.0 (``H5F_open``,
    /// ``H5FD_lock`` and the file drivers). The text is matched, not the
    /// minor codes, because the codes of these conditions differ: a lock
    /// that is held is ``H5E_CANTLOCKFILE``, a writer's mark is
    /// ``H5E_CANTOPENFILE`` and mismatched flags are ``H5E_CANTINIT``.
    inline herr_t collect_open_failure(unsigned /*n*/,
                                       const H5E_error2_t* frame,
                                       void* client_data) {
        auto& failure = *static_cast<OpenFailure*>(client_data);
        std::string text = frame->desc != nullptr ? frame->desc : "";
        if (failure.reason.empty()) {
            failure.reason = text;
        }
        text = lower_case(std::move(text));
        if (!failure.path.empty()) {
            for (auto at = text.find(failure.path); at != std::string::npos; at = text.find(failure.path)) {
                text.erase(at, failure.path.size());
            }
        }
        static const char* const kLockMessages[] = {
            "unable to lock",                // "unable to lock file", "unable to lock the file"
            "file lock failed",
            "file lock request failed",
            "flag values don't match",       // file locking flags of a same-library handle
            "already open for write",        // a writer's mark in a version 3 superblock
            "access flag not the same for file that is already open",  // SWMR, same library
        };
        for (const char* message : kLockMessages) {
            if (text.find(message) != std::string::npos) {
                failure.lock_condition = true;
            }
        }
        // The file drivers format the C errno as "errno = <n>".
        const std::string::size_type at = text.find("errno = ");
        if (at != std::string::npos) {
            const long code = std::strtol(text.c_str() + at + 8, nullptr, 10);
            if (code == EAGAIN || code == EWOULDBLOCK) {
                failure.try_again = true;
            }
            if ((code == ENOLCK || code == ENOSYS || code == ENOTSUP || code == EOPNOTSUPP) &&
                text.find("unable to lock") != std::string::npos) {
                failure.no_lock_support = true;
            }
        }
        return 0;
    }

    /// The error stack of the calling thread, from the innermost frame
    /// outward. Call it right after the failed HDF5 call, in the guarded
    /// section of that call: the next HDF5 API call, of any thread, clears
    /// the stack.
    inline OpenFailure read_open_failure(const std::string& file_path) {
        OpenFailure failure;
        failure.path = lower_case(file_path);
        {
            const H5Guard guard;
            H5Ewalk2(H5E_DEFAULT, H5E_WALK_UPWARD, collect_open_failure, &failure);
        }
        // Driver messages can hold a time stamp followed by a line break.
        std::replace(failure.reason.begin(), failure.reason.end(), '\n', ' ');
        constexpr std::size_t kMaxReason = 400;
        if (failure.reason.size() > kMaxReason) {
            failure.reason.resize(kMaxReason);
            failure.reason += "...";
        }
        return failure;
    }

    /// Open an HDF5 file read-only.
    ///
    /// The first attempt uses HDF5's default file-locking flags, exactly like
    /// h5py/AnnData, so ``HDF5_USE_FILE_LOCKING`` is honored. Within one
    /// libhdf5, HDF5 refuses a second open of an already-open file whose
    /// locking flags differ, so matching the defaults is what lets this reader
    /// share a file AnnData holds open. If the first attempt fails (an
    /// exclusive OS lock held through another libhdf5, a same-library holder
    /// that disabled locking, a filesystem without lock support), it retries
    /// once with locking disabled. HDF5's automatic error-stack printing is
    /// suppressed: the exception carries the reason. The two attempts and the
    /// reading of their error stacks are one guarded section.
    ///
    /// ``HDF5_USE_FILE_LOCKING=TRUE`` and ``BEST_EFFORT`` override the
    /// property list, so with them the retry locks too and a lock held by
    /// another handle fails both attempts.
    ///
    /// If both attempts fail, the error carries HDF5's reason, read from the
    /// error stack of each attempt:
    ///
    /// - ``actionet::h5::FileLockError`` if the unlocked attempt reports a
    ///   lock condition or errno EAGAIN/EWOULDBLOCK, or if the locked attempt
    ///   found the lock held (EAGAIN/EWOULDBLOCK) and the unlocked one could
    ///   not read the file either (a writer that has not flushed yet). The
    ///   caller may retry.
    /// - ``std::runtime_error`` for everything else (missing file, not an
    ///   HDF5 file, permissions, truncated file).
    ///
    /// Both messages are ``"<err_context>: failed to open h5ad file: <path>
    /// (HDF5: <reason>)"``.
    ///
    /// @param file_path           Path to the .h5ad file.
    /// @param err_context         Context prefix included in the exception
    ///                            message when opening fails (e.g.
    ///                            "createBackedOperator").
    /// @param sieve_buffer_bytes  HDF5 data sieve buffer size; 0 keeps the
    ///                            default. Ignored by HDF5 when the file is
    ///                            already open in this library.
    /// @returns                   A valid HDF5 file id that the caller must
    ///                            close via ``H5Fclose``.
    inline hid_t open_h5_readonly(const std::string& file_path,
                                  const char* err_context,
                                  size_t sieve_buffer_bytes = 0) {
        const H5Guard guard;
        Property fapl(H5Pcreate(H5P_FILE_ACCESS));
        check_h5(static_cast<bool>(fapl),
                 "Failed to create file access property list");
        if (sieve_buffer_bytes > 0) {
            check_h5(
                H5Pset_sieve_buf_size(fapl.get(), sieve_buffer_bytes) >= 0,
                "Failed to configure HDF5 data sieve buffer");
        }
        hid_t file_id = -1;
        OpenFailure locked;
        H5E_BEGIN_TRY {
            file_id = H5Fopen(file_path.c_str(), H5F_ACC_RDONLY, fapl.get());
            if (file_id < 0) {
                locked = read_open_failure(file_path);
            }
        } H5E_END_TRY
        if (file_id >= 0) {
            actionet::h5::detail::count_readonly_open();
            return file_id;
        }
        check_h5(H5Pset_file_locking(fapl.get(), false, true) >= 0,
                 "Failed to disable HDF5 file locking");
        OpenFailure unlocked;
        H5E_BEGIN_TRY {
            file_id = H5Fopen(file_path.c_str(), H5F_ACC_RDONLY, fapl.get());
            if (file_id < 0) {
                unlocked = read_open_failure(file_path);
            }
        } H5E_END_TRY
        if (file_id >= 0) {
            actionet::h5::detail::count_readonly_open();
            return file_id;
        }

        std::string message =
            std::string(err_context) + ": failed to open h5ad file: " + file_path;
        if (!unlocked.reason.empty()) {
            message += " (HDF5: " + unlocked.reason;
            if (!locked.reason.empty() && locked.reason != unlocked.reason) {
                message += "; with file locking: " + locked.reason;
            }
            message += ")";
        }
        const bool lock_error =
            !unlocked.no_lock_support &&
            (unlocked.lock_condition || unlocked.try_again ||
             (locked.lock_condition && locked.try_again));
        if (lock_error) {
            throw actionet::h5::FileLockError(message);
        }
        throw std::runtime_error(message);
    }

    /// Open an HDF5 file read-write with HDF5's default (strict) file
    /// locking and no fallback. Native writers only open the private
    /// destination file of a rewrite transaction.
    ///
    /// @param file_path    Path to the destination file.
    /// @param err_context  Context prefix included in the exception message
    ///                     when opening fails (e.g. "subset_matrix").
    /// @returns            A valid HDF5 file id that the caller must close
    ///                     via ``H5Fclose``.
    inline hid_t open_h5_readwrite(const std::string& file_path,
                                   const char* err_context) {
        const H5Guard guard;
        const hid_t file_id =
            H5Fopen(file_path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
        if (file_id < 0) {
            throw std::runtime_error(
                std::string(err_context) +
                ": failed to open destination HDF5 file: " + file_path);
        }
        return file_id;
    }

    /// True for the errors with which a file system says that it does not support ``fsync`` or
    /// ``sync_file_range``, as opposed to a write that failed.
    inline bool sync_is_unsupported(int error) noexcept {
        return error == EINVAL || error == ENOSYS || error == ENOTSUP ||
               error == EOPNOTSUPP || error == ESPIPE || error == EROFS;
    }

    [[noreturn]] inline void throw_sync_error(int error) {
        throw std::runtime_error(
            std::string("Failed to write the destination HDF5 file to disk: ") +
            std::strerror(error));
    }

    /// The POSIX descriptor of an open HDF5 file, or -1 if the platform or the file driver has
    /// none. One guarded section.
    inline int posix_descriptor(hid_t file_id) {
#if defined(__unix__) || defined(__APPLE__)
        const H5Guard guard;
        void* vfd_handle = nullptr;
        if (H5Fget_vfd_handle(file_id, H5P_DEFAULT, &vfd_handle) < 0 ||
            vfd_handle == nullptr) {
            return -1;
        }
        return *static_cast<int*>(vfd_handle);
#else
        (void)file_id;
        return -1;
#endif
    }

    /// Flush the HDF5 library cache, then ``fsync`` the file.
    ///
    /// ``H5Fflush`` only hands the library's cache to the operating system. Without this, a
    /// long transfer leaves its whole output in the page cache, and the one ``fsync`` before
    /// the file is published has to wait for all of it (minutes on atlas-scale files). With
    /// ``drop_cache`` the written pages also leave the page cache. That last ``fsync`` stays
    /// with the caller, also where this function returns false.
    ///
    /// Only the HDF5 calls are a guarded section. ``fsync`` can take seconds
    /// and runs after it, on the descriptor of a file that only the calling
    /// transfer writes.
    ///
    /// @param file_id     Open, writable HDF5 file identifier.
    /// @param drop_cache  When true, hint the kernel to evict clean pages.
    /// @returns           true if a POSIX ``fsync`` was issued; false when the
    ///                    platform, the driver or the file system does not support it.
    /// @throws            std::runtime_error if the flush or a write to disk failed. Do not
    ///                    ignore it: Linux reports a failed write once, so a later ``fsync``
    ///                    of the same file can succeed although data was lost.
    inline bool flush_and_fsync_file(hid_t file_id, bool drop_cache) {
        {
            const H5Guard guard;
            // Push the HDF5 library cache to the VFD (OS) first so the
            // descriptor sees every buffered byte. This is cheap and never
            // itself durable.
            check_h5(H5Fflush(file_id, H5F_SCOPE_LOCAL) >= 0,
                     "Failed to flush destination HDF5 file");
        }
#if defined(__unix__) || defined(__APPLE__)
        const int fd = posix_descriptor(file_id);
        if (fd < 0) {
            return false;
        }
        int status = 0;
        do {
            status = fsync(fd);
        } while (status != 0 && errno == EINTR);
        if (status != 0) {
            if (sync_is_unsupported(errno)) {
                return false;
            }
            throw_sync_error(errno);
        }
        if (drop_cache) {
#if defined(POSIX_FADV_DONTNEED)
            // Best-effort: after fsync the pages are clean, so dropping them
            // keeps periodic writeback from pinning the entire output in RAM.
            // Ignore the return value; failure only forfeits the memory hint.
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        }
        return true;
#else
        (void)drop_cache;
        return false;
#endif
    }

    /// Probe the HDF5 object type at ``group_path`` inside an open file.
    ///
    /// Returns ``H5O_TYPE_GROUP`` for sparse encodings (data/indices/indptr
    /// group layout) and ``H5O_TYPE_DATASET`` for dense 2D arrays.  The caller
    /// is responsible for closing ``file_id``.
    ///
    /// @throws std::runtime_error when the path does not exist.
    inline H5O_type_t probe_object_type(hid_t file_id,
                                        const std::string& group_path,
                                        const char* err_context) {
        const H5Guard guard;
        H5O_info_t info;
#if H5_VERSION_GE(1, 12, 0)
        herr_t status = H5Oget_info_by_name(file_id, group_path.c_str(), &info,
                                            H5O_INFO_BASIC, H5P_DEFAULT);
#else
        herr_t status = H5Oget_info_by_name(file_id, group_path.c_str(), &info,
                                            H5P_DEFAULT);
#endif
        if (status < 0) {
            throw std::runtime_error(
                std::string(err_context) + ": path not found: " + group_path);
        }
        return info.type;
    }

    // ------------------------------------------------------------------
    // Shared read helpers.
    //
    // The one set of readers of the backed_h5ad code: the compute operators
    // (through chunk_reader.hpp) and the transfer engine (h5ad_matrix_io.cpp)
    // both use them. All of them use RAII ``Space`` handles so they cannot
    // leak an HDF5 identifier when a read throws. Each HDF5 read is one
    // guarded section; buffers are allocated before it and values are
    // converted and checked after it.
    // ------------------------------------------------------------------

    /// Dimensions of a dataset (empty for a scalar).
    inline std::vector<hsize_t> dataset_shape(hid_t dataset) {
        const H5Guard guard;
        Space space(H5Dget_space(dataset));
        check_h5(static_cast<bool>(space), "Failed to open HDF5 dataset dataspace");
        const int rank = H5Sget_simple_extent_ndims(space.get());
        check_h5(rank >= 0, "Failed to inspect HDF5 dataset rank");
        std::vector<hsize_t> dims(static_cast<std::size_t>(rank), 0);
        if (rank > 0) {
            check_h5(H5Sget_simple_extent_dims(space.get(), dims.data(), nullptr) == rank,
                     "Failed to inspect HDF5 dataset dimensions");
        }
        return dims;
    }

    /// Read ``count`` contiguous elements starting at ``start`` from a 1-D
    /// dataset into ``destination`` using ``memory_type`` as the in-memory
    /// datatype. ``destination`` must have room for ``count`` elements.
    /// ``err_context`` is the message of a failed read.
    inline void read_1d_slice_raw(hid_t dataset,
                                  hid_t memory_type,
                                  unsigned long long start,
                                  unsigned long long count,
                                  void* destination,
                                  const char* err_context) {
        if (count == 0) {
            return;
        }
        const hsize_t offset[1] = {static_cast<hsize_t>(start)};
        const hsize_t extent[1] = {static_cast<hsize_t>(count)};
        const H5Guard guard;
        Space file_space(H5Dget_space(dataset));
        check_h5(static_cast<bool>(file_space),
                 "Failed to open 1-D source dataspace");
        check_h5(H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, offset,
                                     nullptr, extent, nullptr) >= 0,
                 "Failed to select 1-D source hyperslab");
        Space mem_space(H5Screate_simple(1, extent, nullptr));
        check_h5(static_cast<bool>(mem_space),
                 "Failed to create 1-D memory dataspace");
        check_h5(H5Dread(dataset, memory_type, mem_space.get(),
                         file_space.get(), H5P_DEFAULT, destination) >= 0,
                 err_context);
    }

    /// True if the integer dataset stores an unsigned type.
    inline bool indices_are_unsigned(hid_t dataset) {
        const H5Guard guard;
        Type type(H5Dget_type(dataset));
        check_h5(static_cast<bool>(type),
                 "Failed to inspect sparse indices dtype");
        return H5Tget_sign(type.get()) == H5T_SGN_NONE;
    }

    /// Read a contiguous slice of sparse indices into ``std::uint64_t`` values.
    /// ``is_unsigned`` is the stored sign (``indices_are_unsigned``), so
    /// int32/int64/uint32/uint64 sources are all handled. Signed sources are
    /// checked for negativity; a negative value throws.
    inline std::vector<std::uint64_t> read_indices_slice(
        hid_t dataset,
        bool is_unsigned,
        unsigned long long start,
        unsigned long long count) {
        std::vector<std::uint64_t> out(static_cast<std::size_t>(count), 0);
        if (count == 0) {
            return out;
        }
        if (is_unsigned) {
            std::vector<unsigned long long> values(
                static_cast<std::size_t>(count), 0);
            read_1d_slice_raw(dataset, H5T_NATIVE_ULLONG, start, count,
                              values.data(),
                              "Failed to read unsigned sparse indices slice");
            for (std::size_t i = 0; i < values.size(); ++i) {
                out[i] = static_cast<std::uint64_t>(values[i]);
            }
        } else {
            std::vector<long long> values(
                static_cast<std::size_t>(count), 0);
            read_1d_slice_raw(dataset, H5T_NATIVE_LLONG, start, count,
                              values.data(),
                              "Failed to read signed sparse indices slice");
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (values[i] < 0) {
                    throw std::runtime_error(
                        "Sparse indices contain a negative value");
                }
                out[i] = static_cast<std::uint64_t>(values[i]);
            }
        }
        return out;
    }

    /// ``read_indices_slice`` for a caller that has not looked up the sign.
    inline std::vector<std::uint64_t> read_indices_slice(
        hid_t dataset,
        unsigned long long start,
        unsigned long long count) {
        if (count == 0) {
            return {};
        }
        return read_indices_slice(dataset, indices_are_unsigned(dataset), start, count);
    }

    /// Read a whole 1-D integer dataset (``indptr``, or ``indices`` for a full
    /// validation) into ``std::uint64_t`` values, dispatching on the stored
    /// sign. A negative value throws.
    inline std::vector<std::uint64_t> read_integer_1d(hid_t dataset) {
        std::size_t count = 0;
        bool is_unsigned = false;
        {
            const H5Guard guard;
            const auto dims = dataset_shape(dataset);
            check_h5(dims.size() == 1, "H5AD sparse index datasets must be one-dimensional");
            count = static_cast<std::size_t>(dims[0]);
            Type type(H5Dget_type(dataset));
            check_h5(static_cast<bool>(type) && H5Tget_class(type.get()) == H5T_INTEGER,
                     "H5AD sparse index dataset must have an integer dtype");
            is_unsigned = H5Tget_sign(type.get()) == H5T_SGN_NONE;
        }

        std::vector<std::uint64_t> out(count, 0);
        if (count == 0) {
            return out;
        }
        if (is_unsigned) {
            std::vector<unsigned long long> values(count, 0);
            {
                const H5Guard guard;
                check_h5(H5Dread(dataset, H5T_NATIVE_ULLONG, H5S_ALL, H5S_ALL,
                                 H5P_DEFAULT, values.data()) >= 0,
                         "Failed to read unsigned HDF5 sparse index dataset");
            }
            std::copy(values.begin(), values.end(), out.begin());
        } else {
            std::vector<long long> values(count, 0);
            {
                const H5Guard guard;
                check_h5(H5Dread(dataset, H5T_NATIVE_LLONG, H5S_ALL, H5S_ALL,
                                 H5P_DEFAULT, values.data()) >= 0,
                         "Failed to read signed HDF5 sparse index dataset");
            }
            for (std::size_t i = 0; i < count; ++i) {
                if (values[i] < 0) {
                    throw std::runtime_error("H5AD sparse index dataset contains a negative value");
                }
                out[i] = static_cast<std::uint64_t>(values[i]);
            }
        }
        return out;
    }

    /// Read the individually selected element ``positions`` of a 1-D ``data``
    /// dataset as ``double``. ``values`` is resized to ``positions.size()``.
    inline void read_double_points(hid_t dataset,
                                    const std::vector<hsize_t>& positions,
                                    std::vector<double>& values) {
        values.assign(positions.size(), 0.0);
        if (positions.empty()) {
            return;
        }
        const H5Guard guard;
        Space file_space(H5Dget_space(dataset));
        check_h5(static_cast<bool>(file_space),
                 "Failed to open sparse data dataspace");
        check_h5(H5Sselect_elements(file_space.get(), H5S_SELECT_SET,
                                    positions.size(), positions.data()) >= 0,
                 "Failed to select sparse data points");
        const hsize_t extent[1] = {static_cast<hsize_t>(positions.size())};
        Space mem_space(H5Screate_simple(1, extent, nullptr));
        check_h5(static_cast<bool>(mem_space),
                 "Failed to create sparse point memory space");
        check_h5(H5Dread(dataset, H5T_NATIVE_DOUBLE, mem_space.get(),
                         file_space.get(), H5P_DEFAULT, values.data()) >= 0,
                 "Failed to read sparse data points");
    }

    /// Read the rows ``[row_start, row_start + row_count)`` of a 2-D dataset
    /// with ``cols`` columns into ``destination`` in row-major order, using
    /// ``memory_type`` as the in-memory datatype. ``destination`` must have
    /// room for ``row_count * cols`` elements. ``err_context`` is the message
    /// of a failed read.
    inline void read_2d_rows_raw(hid_t dataset,
                                 hid_t memory_type,
                                 unsigned long long row_start,
                                 unsigned long long row_count,
                                 unsigned long long cols,
                                 void* destination,
                                 const char* err_context) {
        if (row_count == 0 || cols == 0) {
            return;
        }
        const hsize_t offset[2] = {static_cast<hsize_t>(row_start), 0};
        const hsize_t extent[2] = {static_cast<hsize_t>(row_count),
                                   static_cast<hsize_t>(cols)};
        const H5Guard guard;
        Space file_space(H5Dget_space(dataset));
        check_h5(static_cast<bool>(file_space),
                 "Failed to get dense dataset dataspace");
        check_h5(H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, offset,
                                     nullptr, extent, nullptr) >= 0,
                 "Failed to select dense hyperslab");
        Space mem_space(H5Screate_simple(2, extent, nullptr));
        check_h5(static_cast<bool>(mem_space),
                 "Failed to create dense memory dataspace");
        check_h5(H5Dread(dataset, memory_type, mem_space.get(),
                         file_space.get(), H5P_DEFAULT, destination) >= 0,
                 err_context);
    }

} // namespace actionet::detail::h5
