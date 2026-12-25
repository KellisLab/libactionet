#include "decomposition/svd_halko.hpp"
#include "decomposition/halko_driver.hpp"

namespace actionet {

SVDResult svdHalko(const MatrixOperator& A, int dim, int iters, int seed, bool verbose) {
    HalkoOptions opt;
    opt.k = dim;
    opt.power_iters = iters;
    opt.seed = static_cast<std::uint64_t>(seed);
    opt.verbose = verbose;
    CpuOperatorBackend backend(A);
    return halko(backend, opt);
}

SVDResult svdHalko(const arma::mat& A, int dim, int iters, int seed, bool verbose) {
    return svdHalko(DenseMatrixOperator(A), dim, iters, seed, verbose);
}

SVDResult svdHalko(const arma::sp_mat& A, int dim, int iters, int seed, bool verbose) {
    return svdHalko(SparseMatrixOperator(A), dim, iters, seed, verbose);
}

} // namespace actionet
