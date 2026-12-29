#include "decomposition/svd_lanczos.hpp"

#include <cstdint>

namespace actionet {

SVDResult svdLanczos(const MatrixOperator& A, const LanczosOptions& opt) {
    CpuOperatorBackend backend(A);
    return lanczos(backend, opt);
}

SVDResult svdLanczos(const MatrixOperator& A, int dim, int max_it, int seed, bool verbose, double tol) {
    LanczosOptions opt;
    opt.k = dim;
    opt.max_restarts = (max_it <= 0) ? 1000 : max_it;
    opt.seed = static_cast<std::uint64_t>(seed);
    opt.verbose = verbose;
    opt.tol = tol;
    return svdLanczos(A, opt);
}

SVDResult svdLanczos(const arma::mat& A, int dim, int max_it, int seed, bool verbose, double tol) {
    return svdLanczos(as_operator(A), dim, max_it, seed, verbose, tol);
}

SVDResult svdLanczos(const arma::sp_mat& A, int dim, int max_it, int seed, bool verbose, double tol) {
    return svdLanczos(as_operator(A), dim, max_it, seed, verbose, tol);
}

} // namespace actionet
