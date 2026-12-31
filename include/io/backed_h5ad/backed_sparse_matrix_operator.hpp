#ifndef ACTIONET_BACKED_SPARSE_MATRIX_OPERATOR_HPP
#define ACTIONET_BACKED_SPARSE_MATRIX_OPERATOR_HPP

#include "decomposition/matrix_operator.hpp"
#include "io/backed_h5ad/backed_options.hpp"
#include "io/backed_h5ad/block_planner.hpp"
#include "io/backed_h5ad/decoded_block.hpp"
#include "io/backed_h5ad/lazy_transform.hpp"
#include "utils_internal/utils_parallel.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace actionet {

    class BackedSparseMatrixOperator;

    namespace detail::h5 {
        // The HDF5 side of the operator (src/io/backed_h5ad/chunk_reader.hpp).
        class SparseChunkReader;
    } // namespace detail::h5
    namespace backed::detail {
        struct RawBlock;  // src/io/backed_h5ad/block_decode.hpp
    } // namespace backed::detail

    /// @brief MatrixOperator implementation backed by sparse AnnData h5ad storage.
    ///
    /// The underlying h5ad matrix is stored as obs x var (cells x genes).
    /// This operator exposes the native obs x var shape (cells x genes),
    /// matching the AnnData-native orientation contract (Plan 02).
    ///
    /// @par Lazy transform
    /// Every returned value is
    /// @code v_out = apply_log1p ? log1p(row_scale * v_in) * log_scale : row_scale * v_in @endcode
    /// where @c row_scale is 1.0 for every row when no factors are given, and
    /// @c log_scale applies only with @c apply_log1p.  The logarithm is the
    /// exact @c std::log1p in double (@c lazy_transform.hpp), the function the
    /// native persisted transform uses at pseudocount 1, so lazy and persisted
    /// values are the same doubles.  They agree with numpy's @c log1p to the
    /// last bit or two.  On-disk data is never changed.
    ///
    /// @par Blocks
    /// The matrix is processed in blocks: consecutive runs of its outer
    /// slices (rows of a CSR file, columns of a CSC file), planned once at
    /// construction (@c blocks(), @c block_planner.hpp).  Every method reads
    /// the blocks in file order.  For each block:
    ///   -# one read: one guarded HDF5 section that fills the raw buffers
    ///      with @c indices and, unless only the pattern is needed, @c data,
    ///      at the widths of the file;
    ///   -# one decode pass on the operator's thread team
    ///      (@c decoded_block.hpp): index checks, conversion to int32 or
    ///      int64 indices with a block-local @c indptr, conversion of the
    ///      values, the lazy transform, and canonicalization of a block whose
    ///      indices are unsorted or duplicated;
    ///   -# the consumer: a kernel of @c kernels/sparse_kernels.hpp for the
    ///      products and the row statistics, or the visitor of
    ///      @c for_each_block().
    ///
    /// Products are bitwise equal to those of the in-memory kernels on the
    /// same matrix (@c SparseMatrixOperator), for every block size and thread
    /// count: each output element receives the same additions in the same
    /// order.
    ///
    /// @par Buffers
    /// Without a resident store (see "Resident mode"), the buffers are reused
    /// for every block and every call.  The raw ones are allocated once, for
    /// the largest block; decoded arrays that need buffers of their own grow
    /// when a larger block arrives.  They hold one
    /// decoded block: a request for the block that is in the buffers (same
    /// outer range, and with values if values are needed) reads nothing.  A
    /// matrix that fits one block is therefore read once for any number of
    /// products.  A read or a decode that throws leaves the buffers empty.
    ///
    /// @par Resident mode
    /// With a byte budget (@c resident_budget_bytes) at or above
    /// @c residentDecodedBytes(), the decoded size of all planned blocks, the
    /// operator is @e resident-capable: a planned block that is decoded is
    /// kept, in a block object of its own that holds exactly its arrays, and
    /// every later request for it gets the kept block.  Nothing is read and
    /// nothing is decoded again, so from the second pass on a product costs
    /// what the kernels cost.  The passes run the same kernels on the same
    /// blocks in the same order as without the store, so every result is
    /// bitwise the same.
    ///   - The size is known at construction, from the offsets and the
    ///     stored types.  With a smaller budget (0 by default) nothing is
    ///     kept and the operator streams as described under "Buffers".  The
    ///     library has no policy for the budget: the caller passes bytes.
    ///   - Blocks are kept one by one.  A pass that ends early (an exception
    ///     of a visitor, an interrupt, a block that fails its index checks)
    ///     or a consumer that asks for some blocks only leaves a valid
    ///     partial store; a block that failed is not kept.
    ///   - Values are kept with the lazy transform applied, and a block that
    ///     is not canonical in the file is kept canonical.
    ///   - A block that was first asked for without values
    ///     (@c BlockContent::Indices) is kept as a pattern and serves later
    ///     pattern requests.  The first request that needs its values reads
    ///     and decodes the block again, with values, and that block replaces
    ///     the pattern.  A kept block with values serves both kinds.
    ///   - If an allocation for the store fails (@c std::bad_alloc), the
    ///     store is freed and the operator streams from then on; the block
    ///     that was being loaded is read through the streaming buffers, so
    ///     the running pass goes on and sees every block once.
    ///   - A column take of a CSR file uses the blocks that are kept.  For
    ///     blocks that are not, the sparse take of all rows (or of more than
    ///     4096) reads and keeps them; every other take reads what it needs
    ///     from the file, and keeps a block only if it had to decode it
    ///     because a row is not canonical ("Column takes").
    ///   - Requests that are not planned blocks (every column of a CSC take)
    ///     read the file as without the store.
    ///   - @c close() frees the store.
    ///   - Outside the count of @c residentBytes(), a kept block costs about
    ///     0.3 kB (its object and three allocations), which matters only for
    ///     blocks of a few entries.  Buffers of 4 MiB or more are marked for
    ///     transparent huge pages on Linux (@c block_decode.hpp).
    ///
    /// @par Prefetch
    /// With @c prefetch, a pass over all blocks (@c for_each_block and the
    /// products and statistics built on it) overlaps its reads with its work:
    /// while the calling thread decodes and uses block @c i, one I/O thread
    /// reads the raw bytes of block @c i+1.  Same blocks, same order, same
    /// arithmetic: every result is bitwise the same.
    ///   - The I/O thread only reads: one guarded HDF5 section per block, into
    ///     buffers that the calling thread allocated.  It decodes nothing,
    ///     starts no OpenMP region and polls no cancellation.
    ///   - The first read of a pass that is worth it creates the thread, and
    ///     the pass joins it before it returns or throws; a read in flight is
    ///     waited for.  So no thread is alive between calls, at @c close() or
    ///     at a move.
    ///   - An error of a read is thrown on the calling thread when that block
    ///     is due, after the blocks before it were handed out.  If there is no
    ///     memory for the second buffer, or no thread, the block is read when
    ///     it is due.
    ///   - Not read ahead: a block that is kept in the resident store, a
    ///     block below @c backed::kPrefetchMinBytes raw bytes (the hand-over
    ///     costs more than it saves), and requests outside a full pass.
    ///   - The I/O thread needs a CPU.  A team that would run on every CPU of
    ///     the process loses more to the thread it shares one with than the
    ///     overlap gains, since each region waits for its slowest thread.
    ///     Such an operator therefore works with one thread less, in every
    ///     region and for the solver as well (@c execution_policy()), so the
    ///     team size stays the same from region to region.  A pass of such an
    ///     operator reads ahead only while its decode and its consumer take at
    ///     least @c backed::kPrefetchMinWorkShare of the time of its reads:
    ///     there is little to overlap otherwise.  With fewer than
    ///     @c backed::kPrefetchMinFullTeam threads or CPUs, or with a resident store
    ///     (one filling pass, then passes that read nothing), it keeps its
    ///     team and does not read ahead.
    ///   - A pass holds one more block of raw bytes.  The block plan does not
    ///     count it: the blocks are those without @c prefetch.
    ///
    /// @par Fused normal product
    /// For a CSR file with at least as many rows as columns (cells >= genes),
    /// @c normal_matmat(P, Y, Z) is one pass instead of two: each block of
    /// rows gives its rows of @c Y = S P and, at once, adds its terms of
    /// @c Z = S' Y, while the block is decoded.  Both steps are the kernel
    /// calls of @c matmat and @c rmatmat on that block, in the same order, so
    /// @c Y and @c Z are bitwise those of @c matmat(P, Y) followed by
    /// @c rmatmat(Y, Z), for every block size and thread count and with or
    /// without a resident store.
    ///   - @c normal_matmat_is_fused() says whether the product is one pass:
    ///     @c fuse_normal (an option of the constructor, on by default), a
    ///     CSR file, and @c rows() >= @c cols().  @c svdHalko runs its fused
    ///     variant on an operator that reports @c true: @c iters + 1 passes
    ///     instead of @c 2 * (iters + 1).
    ///   - The rule follows from the storage format and the shape alone,
    ///     never from the resident store or its budget, the block size or
    ///     the thread count: Halko chooses its variant by it, and results
    ///     must not depend on the memory of the machine.
    ///   - A CSC file is read in blocks of columns, and a row of @c Y is
    ///     complete only after the last block: it cannot fuse.
    ///   - A CSR file with fewer rows than columns could compute the product
    ///     in one pass, but does not: the fused variant of Halko sketches the
    ///     columns, the unfused one the smaller side, so for such a matrix
    ///     the fused solve would be another approximation than the unfused
    ///     one (@c backed_options.hpp).  For rows >= columns the two agree
    ///     up to rounding.  @c fuse_normal cannot force the fused pass here.
    ///   - Where the operator does not fuse, and always with @c fuse_normal
    ///     off, it reports @c false and @c normal_matmat is the default of
    ///     @c MatrixOperator: the two products.
    ///
    /// @par Non-canonical files
    /// A block whose slices have unsorted or duplicate indices is brought to
    /// scipy's canonical form while it is decoded: indices sorted, duplicates
    /// summed in stored order, explicit zeros kept.  Duplicates are summed
    /// before the lazy transform (@c log1p(a + b)), which is what the
    /// in-memory path gives for the same matrix.  @c rowStats then counts a
    /// duplicated entry once.
    ///
    /// @par Column takes
    /// @c takeColumnsDense and @c takeColumnsSparse read a CSR file the same
    /// way, block by block (with at most 4096 selected rows: row by row, each
    /// distinct row once):
    ///   -# scan: @c indices alone are read, checked, and searched for the
    ///      selected columns, on the operator's team;
    ///   -# read: the values of the entries found, by HDF5 point selection if
    ///      they lie in few read units of @c data, else with one read of the
    ///      block's values; nothing if no entry was found;
    ///   -# scatter: each value, transformed, to every output position that
    ///      asked for it, in the dense or the sparse result.
    /// The reads use the block buffers.  A block that is in memory (in the
    /// buffers or in the resident store) is scanned there and not read.  A
    /// block with a scanned row that is not canonical is decoded instead.
    /// Only the selected rows are checked for invalid indices.  A CSC file is
    /// read column by column: only the selected ones.
    ///
    /// @par Interrupts
    /// Every pass over the blocks calls @c cancellation_point() once per
    /// block, outside the HDF5 sections and the OpenMP regions, and the
    /// decode and the kernels check for cancellation inside their regions.
    /// A cancelled call throws @c Cancelled within about one block.
    ///
    /// @par Lifetime
    /// The operator opens the file once and keeps it, the matrix group and
    /// its three datasets open until @c close() or destruction.  The
    /// identifiers belong to a private reader, so a constructor that throws
    /// leaves none open.  @c close() releases the reader, the block buffers
    /// and the resident store.  After it, every method that reads the matrix
    /// throws @c std::invalid_argument ("operator is closed"); @c rows(),
    /// @c cols(), @c filePath(), @c groupPath(), @c isCSR(),
    /// @c targetChunkNnz(), @c blocks(), @c blockProfile() and the three
    /// resident queries keep working (@c residentCapable() is then false and
    /// @c residentBytes() is 0).  A moved-from operator is closed.
    ///
    /// @par Thread-safety
    /// - HDF5 calls are serialized for the whole process: opening, every
    ///   read, @c close() and destruction each run in guarded sections
    ///   (@c io/h5_guard.hpp).  Different operator objects, on the same file
    ///   or on different files, can therefore be used from different threads
    ///   at the same time, and next to other HDF5 users that take the same
    ///   lock.  Decoding, transforms and products run outside the lock.
    /// - One operator object is not synchronized: its block buffers are
    ///   mutable, also in @c const methods.  Call its methods, @c close()
    ///   included, from one thread at a time.
    /// - With @c prefetch, a pass has an I/O thread of its own ("Prefetch").
    ///   The calling thread waits for it, so it must not hold an @c H5Guard,
    ///   or a lock of the host that the guard's outer lock needs (Python's
    ///   GIL), when it starts a pass.
    /// - OpenMP is used inside a call, on a block that is already in memory.
    ///   Every region uses the calling thread or the operator's whole team
    ///   (GNU OpenMP), never a team sized by a block width or a column count.
    ///   No HDF5 call is made from an OpenMP region.
    class BackedSparseMatrixOperator final : public MatrixOperator {
    public:
        /// @brief Open @p file_path (one @c H5Fopen) and the sparse matrix at
        /// @p group_path.
        BackedSparseMatrixOperator(const std::string& file_path,
                                   const std::string& group_path = "/X",
                                   arma::uword chunk_size = 4096,
                                   const std::vector<double>& row_scale_factors = {},
                                   bool apply_log1p = false,
                                   double log_scale = 1.0,
                                   // Byte target of one block while it is decoded. If
                                   // non-zero, it sets the NNZ target directly.
                                   size_t io_target_chunk_bytes = 0,
                                   // Auto-target multiplier used only when
                                   // io_target_chunk_bytes == 0.
                                   //
                                   // Let:
                                   //   bytes_per_nnz = the raw plus decoded bytes of one
                                   //     nonzero (backed::decode_bytes_per_nnz with the
                                   //     widths of the file and of the decoded block; 12
                                   //     for float64 values with int32 indices)
                                   //   mean_nnz_per_obs = total_nnz / n_obs  (CSR and CSC)
                                   //   estimated_cap_nnz = chunk_size * mean_nnz_per_obs
                                   //   byte_cap = 256 MiB
                                   //
                                   // Then:
                                   //   target_chunk_nnz = min(
                                   //     ceil(io_target_chunk_fraction_of_cap * estimated_cap_nnz),
                                   //     byte_cap / bytes_per_nnz)
                                   //   target_chunk_bytes =
                                   //     target_chunk_nnz * bytes_per_nnz
                                   //
                                   // The default (0.5) was chosen from coarse atlas-scale
                                   // benchmarks to retain near-cap throughput while reducing
                                   // peak RSS substantially versus full-cap behavior.
                                   // An explicit io_target_chunk_bytes is not capped.
                                   double io_target_chunk_fraction_of_cap = 0.5,
                                   int n_threads = 0,
                                   // Bytes of decoded blocks the operator may keep
                                   // ("Resident mode"). The blocks are kept when all of
                                   // them fit: residentDecodedBytes() <= this value.
                                   // 0: nothing is kept.
                                   size_t resident_budget_bytes = 0,
                                   // Compute normal_matmat in one pass for a CSR file
                                   // with rows >= columns ("Fused normal product").
                                   // false: never.
                                   bool fuse_normal = backed::kFuseNormalDefault,
                                   // Read the next block of a pass on a thread of its own
                                   // ("Prefetch").
                                   bool prefetch = backed::kPrefetchDefault);
        ~BackedSparseMatrixOperator() override;

        BackedSparseMatrixOperator(const BackedSparseMatrixOperator&) = delete;
        BackedSparseMatrixOperator& operator=(const BackedSparseMatrixOperator&) = delete;
        /// Moving transfers the open file; the source is closed afterwards.
        BackedSparseMatrixOperator(BackedSparseMatrixOperator&& other) noexcept;
        BackedSparseMatrixOperator& operator=(BackedSparseMatrixOperator&& other) noexcept;

        /// @brief Release the HDF5 identifiers, the block buffers and the
        /// resident store before object destruction.
        ///
        /// Idempotent so a language binding can enforce scoped ownership even
        /// when its wrapper object remains referenced after the scope exits.
        /// The row pointers, the block plan and the row scale factors stay
        /// until destruction.
        void close();

        /// @brief True after @c close(), and for a moved-from operator.
        bool isClosed() const { return reader_ == nullptr; }

        arma::uword rows() const override { return n_obs_; } // rows = cells (obs)
        arma::uword cols() const override { return n_var_; } // cols = genes (var)
        ExecutionPolicy execution_policy() const override {
            ExecutionPolicy pol;
            pol.n_threads = static_cast<int>(n_threads_);
            if (prefetch_plan_() == PrefetchPlan::GiveUpCpu) {
                pol.n_threads = std::min(pol.resolved_threads(), num_procs_) - 1;
            }
            return pol;
        }

        /// @brief The policy for a kernel that is called once per block
        /// (the products of this class, and visitors of @c for_each_block):
        /// @c execution_policy() with a parallel threshold of
        /// @c kBlockMinParallelWork multiply-adds instead of the kernels'
        /// default.
        ///
        /// A kernel call on a block follows a serial read, and its work is
        /// one block, not the matrix.  Measured at 48 threads (GNU OpenMP,
        /// 25,000 x 31,728 matrix, @c S'X and @c SX): below about 130,000
        /// multiply-adds per block the calling thread was faster than the
        /// team (33 against 67 us at 54,000; 100 against 117 us at 85,000),
        /// above it the team was (130 against 65-94 us at 179,000).  Results
        /// do not depend on the threshold.  With LLVM and Intel OpenMP the
        /// kernels keep their default, which sizes the team by the work.
        ExecutionPolicy block_execution_policy() const {
            ExecutionPolicy pol = execution_policy();
#if !defined(ACTIONET_OPENMP_RUNTIME_LLVM) && !defined(ACTIONET_OPENMP_RUNTIME_INTEL)
            pol.min_parallel_work = kBlockMinParallelWork;
#endif
            return pol;
        }
        static constexpr std::int64_t kBlockMinParallelWork = 131072;

        /// One pass over the file each, through @c kernels::spmm_block.
        void matmat(const arma::mat& X, arma::mat& Y) const override;
        void rmatmat(const arma::mat& X, arma::mat& Y) const override;
        /// @c Y = S P and @c Z = S' Y, with the bits of @c matmat(P, Y)
        /// followed by @c rmatmat(Y, Z).  One pass over the file when
        /// @c normal_matmat_is_fused(), else those two calls.  @c Y and @c Z
        /// may be @c P; if @c Y and @c Z are one object it ends up as @c Z.
        void normal_matmat(const arma::mat& P, arma::mat& Y, arma::mat& Z) const override;
        /// True for a CSR file with at least as many rows as columns, unless
        /// @c fuse_normal was switched off: the storage format, the shape and
        /// the option decide, not the resident store, the blocks or the
        /// threads.  Keeps its value after @c close().
        bool normal_matmat_is_fused() const override { return fuse_normal_ && is_csr_ && n_obs_ >= n_var_; }
        /// Every product reads the file (or the resident store that a pass
        /// filled), and the kernels compute each column of a product on its
        /// own: callers may merge products (@c side_product_operator.hpp).
        bool reads_storage_per_pass() const override { return true; }
        /// @brief The @c fuse_normal option given at construction.
        bool fuseNormal() const noexcept { return fuse_normal_; }
        /// @brief The @c prefetch option given at construction.
        bool prefetch() const noexcept { return prefetch_; }
        /// @brief Raw bytes from which a block is read ahead
        /// (@c backed::kPrefetchMinBytes at construction).  For tests and
        /// measurements; results do not depend on it.
        void setPrefetchMinBytes(std::size_t bytes) noexcept { prefetch_min_bytes_ = bytes; }
        /// One pass over the file, whatever the number of factors and levels
        /// (@c kernels::group_sum_block).
        void rmatmat_indicator(const arma::imat& labels, const arma::uvec& n_levels, arma::mat& Y) const override;

        const std::string& filePath() const { return file_path_; }
        const std::string& groupPath() const { return group_path_; }
        bool isCSR() const { return is_csr_; }
        /// @brief Resolved NNZ target per block (0 for an empty matrix).
        unsigned long long targetChunkNnz() const { return target_chunk_nnz_; }

        /// @brief The blocks in which every method reads the matrix, in file
        /// order.  They cover the outer slices exactly once; a block holds at
        /// most 2^31 - 1 nonzeros unless a single slice has more.
        const std::vector<backed::Block>& blocks() const noexcept { return blocks_; }

        /// @brief True while the operator keeps the blocks it decodes
        /// ("Resident mode"): the budget given at construction covers
        /// @c residentDecodedBytes(), no allocation for the store has failed,
        /// and the operator is open.
        bool residentCapable() const noexcept;
        /// @brief Bytes of the buffers of the blocks that are kept now: 0
        /// without a store, and @c residentDecodedBytes() once every block is
        /// kept with its values.
        std::uint64_t residentBytes() const noexcept;
        /// @brief Bytes of all planned blocks if each were kept with its
        /// values: per block, its slices plus one offsets, and its stored
        /// entries (at least one) indices and values, at the decoded widths
        /// (@c decoded_block.hpp).  Known from the offsets and the stored
        /// types, before anything is read; 12 bytes per stored entry for
        /// float64 values and int32 indices.  A block that loses duplicates
        /// when it is canonicalized still holds buffers of this size.
        std::uint64_t residentDecodedBytes() const noexcept { return resident_decoded_bytes_; }

        using BlockVisitor = std::function<void(const backed::DecodedBlock&)>;

        /// @brief Call @p visitor with every block of the matrix, decoded, in
        /// file order.
        ///
        /// - Each block is a @c backed::DecodedBlock: a canonical
        ///   @c SparseView of the block's outer slices with a block-local
        ///   @c indptr and the full inner dimension, its outer range in the
        ///   matrix and its entry range in the file.  Values carry the lazy
        ///   transform.
        /// - With @c BlockContent::Indices the @c data dataset is not read;
        ///   use @c DecodedBlock::pattern().  (A block that is already in the
        ///   buffers or in the resident store with its values is handed over
        ///   as it is.)
        /// - The visitor runs on the calling thread, one block at a time, and
        ///   outside any HDF5 section and OpenMP region: it may start its own
        ///   parallel region, or call the kernels with
        ///   @c block_execution_policy().
        /// - The block and its view are valid only during the call: the next
        ///   block reuses the buffers, and a kept block can be replaced or
        ///   freed by a later request.  For the same reason the visitor must
        ///   not call another method of this operator that reads the matrix.
        /// - @c cancellation_point() is called before every block.  An
        ///   exception from the visitor ends the pass.
        ///
        /// The blocks together are the whole matrix, each entry once, so a
        /// visitor that adds up per-block results in this order gets results
        /// that do not depend on the block size
        /// (@c kernels/sparse_kernels.hpp, "Blocks").
        void for_each_block(const BlockVisitor& visitor,
                            backed::BlockContent content = backed::BlockContent::Values) const;

        /// @brief Accumulated cost of the block source, for measurements and
        /// tests.  A step of a CSR column take (a block, or a single row)
        /// counts as a block that is read, and @c nnz_read counts its scanned
        /// indices; @c bytes_read adds the values it read, all or by points.
        struct BlockProfile {
            /// Blocks handed to a consumer.
            std::uint64_t blocks_loaded = 0;
            /// Of those, the blocks that were read (the others were in the
            /// buffers or in the resident store).
            std::uint64_t blocks_read = 0;
            /// Of those, the blocks that came from the resident store.
            std::uint64_t blocks_from_store = 0;
            /// Reads that included the @c data dataset.
            std::uint64_t value_reads = 0;
            /// Nonzeros and bytes read.
            std::uint64_t nnz_read = 0;
            std::uint64_t bytes_read = 0;
            /// Decoded blocks that were not canonical in the file.
            std::uint64_t blocks_canonicalized = 0;
            /// Seconds in HDF5 reads, in the decode, and in the consumers of
            /// the block passes (kernels and visitors).
            double read_seconds = 0.0;
            double decode_seconds = 0.0;
            double visit_seconds = 0.0;
            /// Of @c blocks_read, the blocks that were read ahead on the I/O
            /// thread ("Prefetch"); of @c read_seconds, the seconds of those
            /// reads; and the seconds the calling thread waited for them.  The
            /// reads overlapped the calling thread's work for the difference
            /// of the two times.
            std::uint64_t blocks_prefetched = 0;
            double prefetch_read_seconds = 0.0;
            double prefetch_wait_seconds = 0.0;
            /// The resident store when the profile was taken (not accumulated,
            /// and not changed by @c resetBlockProfile): @c residentCapable(),
            /// the blocks that are kept, of those the blocks with values,
            /// @c residentBytes() and @c residentDecodedBytes().
            bool resident_capable = false;
            std::uint64_t resident_blocks = 0;
            std::uint64_t resident_value_blocks = 0;
            std::uint64_t resident_bytes = 0;
            std::uint64_t resident_decoded_bytes = 0;
        };
        BlockProfile blockProfile() const noexcept;
        void resetBlockProfile() const noexcept { profile_ = BlockProfile{}; }

        /// @brief Extract selected columns as a dense matrix.
        ///
        /// Returns an (n_selected_rows × n_selected_cols) dense matrix containing
        /// the requested columns in request order.  When @p row_indices is non-empty,
        /// only those observation rows are included; otherwise all rows are returned.
        ///
        /// @param col_indices  Column indices to extract (0-based, request-ordered).
        /// @param row_indices  Row indices to extract (0-based); empty = all rows.
        arma::mat takeColumnsDense(const arma::uvec& col_indices,
                                   const arma::uvec& row_indices = {}) const;

        /// @brief Extract selected columns as a sparse matrix.
        ///
        /// Same semantics as takeColumnsDense but returns CSC sparse output:
        /// rows sorted within each column, values that are zero left out.
        arma::sp_mat takeColumnsSparse(const arma::uvec& col_indices,
                                       const arma::uvec& row_indices = {}) const;

        /// @brief Compute fused per-row statistics in a single NNZ pass.
        ///
        /// One pass over the blocks, with the lazy transform applied, through
        /// @c kernels::sums_block.  Results do not depend on the block size
        /// or the thread count.
        ///
        /// @param[out] row_sum     Sum of (transformed) values per row.
        /// @param[out] row_sum_sq  Sum of squared (transformed) values per row.
        /// @param[out] nnz         Count of stored entries per row (a
        ///                         duplicated entry of a non-canonical file
        ///                         counts once).
        void rowStats(arma::vec& row_sum, arma::vec& row_sum_sq,
                      arma::vec& nnz) const;

        /// @brief What @c filterStats returns.
        struct FilterStats {
            /// Sum of the (transformed) values per row; empty without @c with_sums.
            arma::vec row_sum;
            /// Stored entries per row and per column, explicit zeros included.
            arma::vec row_count;
            arma::vec col_count;
            /// The file has duplicate indices, so the counts of stored entries
            /// are not known here; the vectors are then empty.
            bool has_duplicates = false;
        };

        /// @brief Row sums, and stored entries per row and per column, of the
        /// submatrix of the selected rows and columns.
        ///
        /// One pass over the blocks through @c kernels::group_sum_block.  A
        /// sum adds the values of its row in column order, in double.  Results
        /// do not depend on the block size, the thread count or the resident
        /// store.
        ///
        /// Blocks are canonical, with duplicates merged: a block that has fewer
        /// entries than its range in the file ends the pass, and
        /// @c has_duplicates is set.  Unsorted indices do not matter.
        ///
        /// @param row_mask   One element per row; nonzero: selected.
        /// @param col_mask   One element per column; nonzero: selected.
        /// @param with_sums  Compute @c row_sum.  If false, the values are not read.
        /// @return  Vectors over all rows and all columns, 0 where not selected.
        FilterStats filterStats(const arma::uvec& row_mask, const arma::uvec& col_mask, bool with_sums = true) const;

    private:
        // createBackedOperator (create_backed_operator.hpp) opens the file to
        // find out what the path holds and hands it on, inside the reader, so
        // the file is opened once.
        friend std::shared_ptr<MatrixOperator> createBackedOperator(
            const std::string&, const std::string&, arma::uword, const std::vector<double>&, bool, double, size_t,
            double, int, size_t, bool, bool);
        BackedSparseMatrixOperator(std::unique_ptr<detail::h5::SparseChunkReader> reader,
                                   const std::string& file_path,
                                   const std::string& group_path,
                                   arma::uword chunk_size,
                                   const std::vector<double>& row_scale_factors,
                                   bool apply_log1p,
                                   double log_scale,
                                   size_t io_target_chunk_bytes,
                                   double io_target_chunk_fraction_of_cap,
                                   int n_threads,
                                   size_t resident_budget_bytes,
                                   bool fuse_normal,
                                   bool prefetch);

        static constexpr std::size_t kNoSlot = static_cast<std::size_t>(-1);
        // The block source: the outer slices of `range`, decoded, from the
        // resident store or the buffers, or read (one guarded section) and
        // decoded (on the team).  `slot` is the position of `range` in
        // blocks_ when the caller knows it; kNoSlot: looked up.  The
        // reference is valid until the next call.
        //
        // `pass`: the read-ahead of a pass over all blocks (for_each_block_).
        // The block is then taken from it if it was read ahead, and the read
        // of the next planned block starts before this one is decoded.
        struct BlockPass;
        const backed::DecodedBlock& load_block_(const backed::Block& range, backed::BlockContent content,
                                                std::size_t slot = kNoSlot, BlockPass* pass = nullptr) const;
        // Position of `range` in blocks_, or kNoSlot if it is not a planned block.
        std::size_t plan_slot_(const backed::Block& range) const noexcept;
        // Read and decode planned block `slot` into a block of its own and
        // keep it; an index-only block in the slot is replaced.
        const backed::DecodedBlock& keep_block_(std::size_t slot, backed::BlockContent content, BlockPass* pass) const;
        // Fill `raw` with the bytes of `range`: from the read-ahead of `pass`
        // if it holds planned block `slot`, else with a read on this thread.
        void read_raw_(backed::detail::RawBlock& raw, const backed::Block& range, backed::BlockContent content,
                       std::size_t slot, BlockPass* pass) const;
        // Decode `raw`, the bytes of `range`, into `out`, and count the block as read.
        void decode_(backed::detail::RawBlock& raw, const backed::Block& range, backed::BlockContent content,
                     backed::DecodedBlock& out) const;
        // Start reading planned block `slot` on the I/O thread of `pass`,
        // unless that has begun, the block needs no read, or it is small.
        void read_ahead_(BlockPass* pass, std::size_t slot, backed::BlockContent content) const noexcept;
        // Free the store and stream from now on.
        void drop_store_() const noexcept;
        // The planned blocks in order, with a cancellation point before each.
        // Defined in the .cpp, where all its callers are.
        template <class Visit>
        void for_each_block_(backed::BlockContent content, Visit&& visit) const;
        // Y = S X (transpose = false) or S' X.
        void product_(const arma::mat& X, arma::mat& Y, bool transpose) const;

        // How a pass may read ahead, given the team and the CPUs of the process.
        //   Off:       the option is off, no block is large enough, or the team runs on
        //              every CPU and is too small to give one up, or fills a store.
        //   SpareCpu:  at least one CPU is not used by the team.
        //   GiveUpCpu: the team would run on every CPU; execution_policy() is one thread
        //              smaller, for every region of the operator and of a solve on it, so
        //              the team size does not change between regions.
        enum class PrefetchPlan { Off, SpareCpu, GiveUpCpu };
        PrefetchPlan prefetch_plan_() const noexcept;

        // The lazy transform of one stored value of row obs_index.
        inline double transform_value_(arma::uword obs_index, double value) const {
            if (no_transform_) return value;
            return transform_scaled_(value * row_scale_for_(obs_index));
        }
        inline double row_scale_for_(arma::uword obs_index) const {
            return has_row_scale_ ? row_scale_(obs_index) : 1.0;
        }
        // The lazy transform of a value that is already multiplied by its row scale.
        inline double transform_scaled_(double scaled_value) const {
            return apply_log1p_ ? lazy_log1p(scaled_value, log_scale_) : scaled_value;
        }
        // Throws std::invalid_argument("<method>: operator is closed") after close().
        void ensure_open_(const char* method) const {
            if (isClosed()) {
                throw std::invalid_argument(std::string("BackedSparseMatrixOperator::") + method +
                                            ": operator is closed");
            }
        }

        // Column takes of a CSR file, step by step: the planned blocks, or single
        // rows when few are selected.  Each step scans the indices, reads the
        // values of the entries it found, and hands them to `scatter`, which
        // writes the dense or the sparse output.  Defined in
        // backed_sparse_column_takes.cpp, where all their callers are.
        struct ColumnTake;
        template <class Scatter>
        void take_columns_csr_(ColumnTake& take, const arma::uvec& row_indices, const Scatter& scatter) const;
        // Scan and read of the rows `range`: from the block that holds them if it is
        // in memory, else from the file, through the decode if a row is not
        // canonical.  `slot`: position of `range` in blocks_, or kNoSlot.
        void take_step_(ColumnTake& take, const backed::Block& range, std::size_t slot) const;
        void take_from_block_(ColumnTake& take, const backed::DecodedBlock& block, const backed::Block& range) const;
        int take_from_file_(ColumnTake& take, const backed::Block& range) const;
        template <bool Check, class Index, class Offset>
        int scan_rows_(ColumnTake& take, arma::uword row_begin, arma::uword row_end, const Index* indices,
                       const Offset& offset) const;
        void read_take_values_(ColumnTake& take, const backed::Block& range) const;
        template <class ValueOf>
        void set_take_values_(ColumnTake& take, const ValueOf& value_of) const;
        // Position in blocks_ of the planned block that holds slice `outer`, if that
        // block is in memory with its values, else kNoSlot.
        std::size_t block_in_memory_(std::uint64_t outer) const noexcept;
        // Column takes of a CSC file: scatter(output row, output column, value).
        template <class Scatter>
        void take_columns_csc_(const arma::uvec& col_indices, const arma::uvec& row_indices, const Scatter& scatter) const;
        // Throws unless the operator is open and the selectors are within the matrix.
        void check_take_(const char* method, const arma::uvec& col_indices, const arma::uvec& row_indices) const;

        std::string file_path_;
        std::string group_path_;
        bool is_csr_;
        bool fuse_normal_;
        bool prefetch_;
        std::size_t prefetch_min_bytes_ = backed::kPrefetchMinBytes;
        // Raw bytes of the largest block that could be read ahead (not the first).
        std::uint64_t prefetch_max_bytes_ = 0;
        // CPUs the process may use.
        int num_procs_ = 1;
        bool apply_log1p_;
        double log_scale_;
        bool has_row_scale_;
        bool no_transform_;
        unsigned long long target_chunk_nnz_;
        arma::uword n_obs_;
        arma::uword n_var_;
        arma::vec row_scale_;
        unsigned int n_threads_;

        // Owns the file, group and dataset identifiers and does every read.
        // Null after close() and in a moved-from operator.
        std::unique_ptr<detail::h5::SparseChunkReader> reader_;

        // Offsets of the outer slices, and the blocks planned from them.
        std::vector<std::uint64_t> indptr_;
        std::vector<backed::Block> blocks_;

        // Bytes of all planned blocks, decoded with values (residentDecodedBytes()).
        std::uint64_t resident_decoded_bytes_ = 0;

        // The raw buffers of the read, the one decoded block of streaming and
        // the resident store (src/io/backed_h5ad/block_decode.hpp).  Null
        // after close() and in a moved-from operator.
        struct BlockStream;
        mutable std::unique_ptr<BlockStream> stream_;
        mutable BlockProfile profile_;
    };
} // namespace actionet

#endif // ACTIONET_BACKED_SPARSE_MATRIX_OPERATOR_HPP
