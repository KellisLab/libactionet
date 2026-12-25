// Randomized SVD (Halko et al. 2011) over a product backend.
//
// The driver holds the algorithm; a backend holds the matrix, the block type and the
// tall-block kernels.  CpuOperatorBackend serves every MatrixOperator.  A device backend
// implements the same members on device buffers and uploads the host-generated sketch
// (randNorm), so that its results can be compared with the CPU's.
//
// Backend concept:
//   using Block;                                           rows x l block
//   arma::uword rows() const; arma::uword cols() const;
//   Block upload(arma::mat&& host);
//   arma::mat download(Block&& block);
//   void A(const Block& X, Block& Y);                      Y = A X
//   void At(const Block& X, Block& Y);                     Y = A' X
//   void AtA(const Block& P, Block& Y, Block& Z);          Y = A P, Z = A' Y
//   bool orthonormalize(Block& Y);                         Y <- Q, Y = Q R, diag(R) > 0;
//       true when the fallback for ill-conditioned blocks was used (reported if verbose).
//   bool unscale(const Block& Q, const Block& Y, Block& Z);
//       Given Y = Q R, Z <- Z R^-1.  False (Z untouched) when R is too ill-conditioned.
//   arma::mat expand(Block&& Q, const arma::mat& small);   Q * small
#ifndef ACTIONET_HALKO_DRIVER_HPP
#define ACTIONET_HALKO_DRIVER_HPP

#include "core/parallel.hpp"
#include "decomposition/matrix_operator.hpp"
#include "decomposition/svd_main.hpp"
#include "utils_internal/utils_decomp.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace actionet {

    struct HalkoOptions {
        int k = 30;
        /// Sketch columns beyond k.  More columns lower the error of the trailing components
        /// (docs/svd_algorithm_benchmark.md in actionet-python).
        int oversample = 10;
        int power_iters = 5;
        std::uint64_t seed = 0;
        /// Use AtA (one pass over the data per product pair) instead of separate A and A'
        /// passes: power_iters + 1 passes instead of 2 * (power_iters + 1).
        bool fused_power = false;
        bool verbose = false;
    };

    /// @brief Host backend over a MatrixOperator (dense, sparse, backed or composed).
    class CpuOperatorBackend {
    public:
        using Block = arma::mat;

        explicit CpuOperatorBackend(const MatrixOperator& op) : op_(&op) {}

        arma::uword rows() const { return op_->rows(); }
        arma::uword cols() const { return op_->cols(); }

        Block upload(arma::mat&& host) { return std::move(host); }
        arma::mat download(Block&& block) { return std::move(block); }

        void A(const Block& X, Block& Y) { op_->matmat(X, Y); }
        void At(const Block& X, Block& Y) { op_->rmatmat(X, Y); }
        void AtA(const Block& P, Block& Y, Block& Z) { op_->normal_matmat(P, Y, Z); }

        bool orthonormalize(Block& Y) { return actionet::orthonormalize(Y); }
        bool unscale(const Block& Q, const Block& Y, Block& Z) {
            return right_solve_triangular(Z, arma::trimatu(Q.t() * Y));
        }
        arma::mat expand(Block&& Q, const arma::mat& small) { return Q * small; }

    private:
        const MatrixOperator* op_;
    };

    /// @brief Rank-k randomized SVD of the backend's matrix, oriented with orient_svd.
    ///
    /// Range finding runs on the smaller side's opposite: for rows >= cols the sketch is
    /// A * Omega, otherwise A' * Omega, with a basis orthonormalized after every product.
    /// With fused_power the sketch is always A * Omega.  Both variants apply the same
    /// polynomial of A, so for rows >= cols they agree up to rounding.
    ///
    /// The sketch has min(k + oversample, rows, cols) columns.  k is clamped to
    /// [1, min(rows, cols) - 2], or to min(rows, cols) - oversample when oversample < 2, so a
    /// small matrix narrows the sketch rather than the result.
    ///
    /// Cancellation is checked before every product.
    ///
    /// @throws std::invalid_argument if either dimension is below 2.
    template <class Backend>
    SVDResult halko(Backend& be, const HalkoOptions& opt) {
        using Block = typename Backend::Block;

        const arma::uword m = be.rows();
        const arma::uword n = be.cols();
        if (m < 2 || n < 2) {
            throw std::invalid_argument("Halko SVD: both matrix dimensions must be at least 2");
        }
        check_svd_axis_dimensions(m, n, "Halko SVD");

        const int min_dim = static_cast<int>(std::min(m, n));
        const int oversample = std::max(opt.oversample, 0);
        const int k = std::max(1, std::min(opt.k, min_dim - std::min(oversample, 2)));
        const int l = std::min(k + oversample, min_dim);
        const int iters = std::max(opt.power_iters, 0);

        if (opt.verbose) {
            stdout_printf("Halko -- A: %llu x %llu\n", static_cast<unsigned long long>(m),
                          static_cast<unsigned long long>(n));
            FLUSH;
        }
        const auto progress = [&](int it) {
            if (opt.verbose) {
                stderr_printf("\r\tIteration %d/%d", it, iters);
                FLUSH;
            }
        };

        int n_fallbacks = 0;
        const auto orthonormalize = [&](Block& Y) { n_fallbacks += be.orthonormalize(Y) ? 1 : 0; };
        const auto apply_AtA = [&](const Block& X, Block& Y, Block& Z) {
            cancellation_point();
            be.AtA(X, Y, Z);
        };

        // Q: orthonormal basis of the range (row space if `transposed`); W: the other side's
        // product with it (A' Q, or A Q if `transposed`).
        const bool transposed = !opt.fused_power && m < n;
        Block Q, W;
        SVDResult out;
        out.diagnostics.n_matvec = static_cast<std::int64_t>(2 * iters + 2) * l;

        if (opt.fused_power) {
            Block P = be.upload(randNorm(n, l, opt.seed));
            Block Y;
            apply_AtA(P, Y, W);
            for (int it = 1; it <= iters; ++it) {
                progress(it);
                std::swap(P, W);
                orthonormalize(P);
                apply_AtA(P, Y, W);
            }
            // W = A' Y and Y = Q R, so A' Q = W R^-1 needs no further pass.
            Q = Y;
            orthonormalize(Q);
            if (!be.unscale(Q, Y, W)) {
                cancellation_point();
                be.At(Q, W);
                out.diagnostics.n_matvec += l;
            }
        } else {
            const auto apply = [&](bool transpose, const Block& X, Block& Y) {
                cancellation_point();
                transpose ? be.At(X, Y) : be.A(X, Y);
            };
            const auto to_range = [&](const Block& X, Block& Y) { apply(transposed, X, Y); };
            const auto from_range = [&](const Block& X, Block& Y) { apply(!transposed, X, Y); };

            to_range(be.upload(randNorm(transposed ? m : n, l, opt.seed)), Q);
            orthonormalize(Q);
            for (int it = 1; it <= iters; ++it) {
                progress(it);
                from_range(Q, W);
                orthonormalize(W);
                to_range(W, Q);
                orthonormalize(Q);
            }
            from_range(Q, W);
        }

        // SVD of the projection: A Q = U s V_small' or Q' A = U_small s V'.
        arma::mat small_u, small_v;
        arma::vec sigma;
        const arma::mat W_host = be.download(std::move(W));
        const bool ok = transposed ? arma::svd_econ(small_u, sigma, small_v, W_host)
                                   : arma::svd_econ(small_u, sigma, small_v, arma::mat(W_host.t()));
        if (!ok) {
            throw std::runtime_error("Halko SVD: SVD of the projected matrix failed");
        }
        if (transposed) {
            out.U = small_u.head_cols(k);
            out.V = be.expand(std::move(Q), small_v.head_cols(k));
        } else {
            out.U = be.expand(std::move(Q), small_u.head_cols(k));
            out.V = small_v.head_cols(k);
        }
        out.sigma = sigma.head(k);

        if (opt.verbose) {
            stderr_printf("\n\tHouseholder QR fallbacks: %d\n", n_fallbacks);
            FLUSH;
        }
        orient_svd(out.U, out.V);
        return out;
    }

} // namespace actionet

#endif // ACTIONET_HALKO_DRIVER_HPP
