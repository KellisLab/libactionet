#ifndef ACTIONET_H5_FILE_LOCK_ERROR_HPP
#define ACTIONET_H5_FILE_LOCK_ERROR_HPP

#include <stdexcept>

namespace actionet::h5 {

    /// @brief An H5AD file could not be opened for reading because another
    /// handle holds it.
    ///
    /// Thrown by every native read-only open (the backed operators,
    /// `createBackedOperator`, and the `actionet::h5ad` readers), after the
    /// open with HDF5's default locking and the retry without locking have
    /// both failed, when HDF5's error stack shows one of:
    ///
    /// - the file lock could not be taken ("unable to lock file"), which
    ///   reaches the caller only when `HDF5_USE_FILE_LOCKING` forces locking
    ///   (`TRUE` or `BEST_EFFORT` override the unlocked retry), or errno
    ///   `EAGAIN` / `EWOULDBLOCK` anywhere in the stack;
    /// - a writer has the file open and marked it ("file is already open for
    ///   write": files with superblock version 3, written with
    ///   `libver="latest"` or in SWMR mode; the mark also stays after a writer
    ///   crashed, until `h5clear -s`);
    /// - a handle of the same libhdf5 holds the file with other locking or
    ///   SWMR flags ("file locking flag values don't match"). HDF5 1.10
    ///   compares only the "use locking" flag, which one of the two attempts
    ///   always matches, so there it never reaches the caller; HDF5 2.0 has
    ///   a second comparison, of "ignore disabled locks";
    /// - the locked attempt found the file locked by another handle
    ///   (`EAGAIN`) and the unlocked one could not read it, as for a file its
    ///   writer has not flushed yet.
    ///
    /// These conditions can pass when the other handle is closed, so callers
    /// may retry.  Every other open failure (missing file, not an HDF5 file,
    /// permissions) throws a plain `std::runtime_error` and should not be
    /// retried.  Both messages start with
    /// `"<context>: failed to open h5ad file: <path>"` and end with HDF5's
    /// reason.
    class FileLockError : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };

} // namespace actionet::h5

#endif // ACTIONET_H5_FILE_LOCK_ERROR_HPP
