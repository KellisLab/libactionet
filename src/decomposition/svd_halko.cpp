#include "decomposition/svd_halko.hpp"
#include "utils_internal/utils_decomp.hpp"

#include <algorithm>

namespace actionet {

namespace {

// Truncate the l = dim + 2 sketch columns to dim, orient, and record the products: the range
// sketch, two per power iteration and the projection, each l columns wide.
SVDResult finish_halko(arma::mat& U, arma::vec& sigma, arma::mat& V, int dim, int iters, int l) {
    SVDResult out;
    U.shed_cols(dim, dim + 1);
    V.shed_cols(dim, dim + 1);
    out.U = std::move(U);
    out.sigma = sigma.head(dim);
    out.V = std::move(V);
    out.diagnostics.n_matvec = static_cast<std::int64_t>(2 * std::max(iters, 0) + 2) * l;
    actionet::orient_svd(out.U, out.V);
    return out;
}

} // namespace

template <typename T>
SVDResult svdHalko(const T& A, int dim, int iters, int seed, bool verbose) {
    arma::uword m = A.n_rows;
    arma::uword n = A.n_cols;
    if (m < 2 || n < 2) {
        return {};
    }
    check_svd_axis_dimensions(m, n, "svdHalko");

    clamp_halko_dim(m, n, dim);

    int l = dim + 2;

    arma::vec sigma;
    arma::mat R, Q;
    arma::mat U, V, X;

    if (verbose) {
        stdout_printf("Halko -- A: %llu x %llu\n",
                      static_cast<unsigned long long>(A.n_rows),
                      static_cast<unsigned long long>(A.n_cols));
        FLUSH;
    }

    const auto sketch_seed = static_cast<std::uint64_t>(seed);
    if (m < n) {
        R = actionet::randNorm(m, l, sketch_seed);
        Q = A.t() * R;
    }
    else {
        R = actionet::randNorm(n, l, sketch_seed);
        Q = A * R;
    }

    // Form a matrix Q whose columns constitute a well-conditioned basis for the
    // columns of the earlier Q.
    actionet::orthonormalize(Q);

    if (m < n) {
        // Conduct normalized power iterations.
        for (int it = 1; it <= iters; it++) {
            if (verbose) {
                stderr_printf("\r\tIteration %d/%d", it, iters);
                FLUSH;
            }

            Q = A * Q;
            actionet::orthonormalize(Q);

            Q = A.t() * Q;
            actionet::orthonormalize(Q);
        }

        X = arma::mat(A * Q);
        arma::svd_econ(U, sigma, V, X);
        V = Q * V;
    }
    else {
        // Conduct normalized power iterations.
        for (int it = 1; it <= iters; it++) {
            if (verbose) {
                stderr_printf("\r\tIteration %d/%d", it, iters);
                FLUSH;
            }

            Q = A.t() * Q;
            actionet::orthonormalize(Q);

            Q = A * Q; // Apply A to a random matrix, obtaining Q.
            actionet::orthonormalize(Q);
        }

        // SVD Q' applied to the centered A to obtain approximations to the
        // singular values and right singular vectors of the A;
        X = arma::mat(Q.t() * A);
        arma::svd_econ(U, sigma, V, X);
        U = Q * U;
    }

    if (verbose) {
        stdout_printf("\r\tIteration %d/%d\n", iters, iters);
        FLUSH;
    }

    return finish_halko(U, sigma, V, dim, iters, l);
}

SVDResult svdHalko(const MatrixOperator& A, int dim, int iters, int seed, bool verbose) {
    const arma::uword rows_uw = A.rows();
    const arma::uword cols_uw = A.cols();
    if (rows_uw < 2 || cols_uw < 2) {
        return {};
    }
    check_svd_axis_dimensions(rows_uw, cols_uw, "svdHalko (operator)");
    clamp_halko_dim(rows_uw, cols_uw, dim);
    const int m = static_cast<int>(rows_uw);
    const int n = static_cast<int>(cols_uw);
    const int l = dim + 2;

    arma::vec sigma;
    arma::mat R, Q;
    arma::mat U, V, X;

    if (verbose) {
        stdout_printf("Halko (operator) -- A: %llu x %llu\n",
                      static_cast<unsigned long long>(rows_uw),
                      static_cast<unsigned long long>(cols_uw));
        FLUSH;
    }

    const auto sketch_seed = static_cast<std::uint64_t>(seed);
    if (m < n) {
        R = actionet::randNorm(rows_uw, l, sketch_seed);  // m x l
        A.rmatmat(R, Q);                                  // n x l
    }
    else {
        R = actionet::randNorm(cols_uw, l, sketch_seed);  // n x l
        A.matmat(R, Q);                                   // m x l
    }

    actionet::orthonormalize(Q);

    if (m < n) {
        for (int it = 1; it <= iters; it++) {
            if (verbose) {
                stderr_printf("\r\tIteration %d/%d", it, iters);
                FLUSH;
            }

            arma::mat tmp_m;
            A.matmat(Q, tmp_m);         // m x l
            Q = std::move(tmp_m);
            actionet::orthonormalize(Q);

            arma::mat tmp_n;
            A.rmatmat(Q, tmp_n);        // n x l
            Q = std::move(tmp_n);
            actionet::orthonormalize(Q);
        }

        A.matmat(Q, X);                 // m x l
        arma::svd_econ(U, sigma, V, X);
        V = Q * V;
    }
    else {
        for (int it = 1; it <= iters; it++) {
            if (verbose) {
                stderr_printf("\r\tIteration %d/%d", it, iters);
                FLUSH;
            }

            arma::mat tmp_n;
            A.rmatmat(Q, tmp_n);        // n x l
            Q = std::move(tmp_n);
            actionet::orthonormalize(Q);

            arma::mat tmp_m;
            A.matmat(Q, tmp_m);         // m x l
            Q = std::move(tmp_m);
            actionet::orthonormalize(Q);
        }

        arma::mat Xt;
        A.rmatmat(Q, Xt);               // n x l  == A'Q
        X = Xt.t();                     // l x n  == Q'A
        arma::svd_econ(U, sigma, V, X);
        U = Q * U;
    }

    if (verbose) {
        stdout_printf("\r\tIteration %d/%d\n", iters, iters);
        FLUSH;
    }

    return finish_halko(U, sigma, V, dim, iters, l);
}

template SVDResult svdHalko<arma::mat>(const arma::mat& A, int dim, int iters, int seed, bool verbose);

template SVDResult svdHalko<arma::sp_mat>(const arma::sp_mat& A, int dim, int iters, int seed, bool verbose);

} // namespace actionet
