#include "decomposition/svd_halko.hpp"
#include "decomposition/halko_driver.hpp"

namespace actionet {

SVDResult svdHalko(const MatrixOperator& A, int dim, int iters, int seed, bool verbose) {
    HalkoOptions opt;
    opt.k = dim;
    opt.power_iters = iters;
    opt.seed = static_cast<std::uint64_t>(seed);
    opt.verbose = verbose;
    // One pass per power iteration where the operator's normal product is one pass (a backed
    // CSR file with rows >= cols, where both variants sketch A * Omega and agree up to
    // rounding).  In-memory operators report false and keep the separate products.
    opt.fused_power = A.normal_matmat_is_fused();
    CpuOperatorBackend backend(A);
    return halko(backend, opt);
}

SVDResult svdHalko(const arma::mat& A, int dim, int iters, int seed, bool verbose) {
    return svdHalko(as_operator(A), dim, iters, seed, verbose);
}

SVDResult svdHalko(const arma::sp_mat& A, int dim, int iters, int seed, bool verbose) {
    return svdHalko(as_operator(A), dim, iters, seed, verbose);
}

} // namespace actionet
