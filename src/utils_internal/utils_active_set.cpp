#include "utils_internal/utils_active_set.hpp"
#include "utils_internal/utils_action_numeric_policy.hpp"
#include "utils_internal/utils_small_dense.hpp"
#include "core/checks.hpp"

#include <algorithm>
#include <cstddef>

// min(|| AX - B ||) s.t. simplex constraint

namespace actionet {

namespace small_dense = utils_internal::small_dense;
namespace numeric_policy = utils_internal::action_numeric_policy;

namespace {
// The scratch buffers hold L = min(m, p) + 1 active columns, as many as can be affinely
// independent. Rounding asks for more once the squared entries of M swamp lambda2^2: on
// random designs, from entries of about 100.
void check_capacity(const char *solver, int na, int L, int m, int p) {
    throw_if(na >= L, solver, ": the active set is full (", na, " of ", L, " columns) for a ", m, " x ", p,
             " design. Its entries are too large for the solver: normalize or rescale the input");
}

template <class T>
void grow(std::vector<T> &buffer, std::size_t n) {
    if (buffer.size() < n) buffer.resize(n);
}
} // namespace

void ActiveSetWorkspace::reserve(int m, int p) {
    const std::size_t rows = static_cast<std::size_t>(m);
    const std::size_t cols = static_cast<std::size_t>(p);
    const std::size_t L = std::min(rows, cols) + 1;
    for (std::vector<double> *buffer : {&c, &Gplus}) grow(*buffer, cols);
    for (std::vector<double> *buffer : {&Mx, &MRedPRed}) grow(*buffer, rows);
    for (std::vector<double> *buffer : {&A, &xRed, &gRed, &GinvA, &Ginvg, &PRed, &UB, &UAiB}) grow(*buffer, L);
    grow(GRedinv, L * L);
    grow(NASet, L);
    grow(NAMask, cols);
}

/* **************************
 * Active-Set Method with direct inversion, with update(matrix inversion lemma)
 * **************************/
void activeSet_arma(const arma::mat &M, const double *b, double lambda2, double epsilon,
                    ActiveSetWorkspace &ws, double *x) {
    int m = M.n_rows;
    int p = M.n_cols;
    int L = std::min(m, p) + 1;
    const bool inline_kernel = small_dense::use_inline_kernel(M.n_rows, M.n_cols);
    ws.reserve(m, p);

    double *pr_c = ws.c.data();
    small_dense::gemv(true, m, p, -1.0, M.memptr(), m, b,
                      0.0, pr_c, inline_kernel);

    double lam2sq = lambda2 * lambda2;

    const double *pr_M = M.memptr();
    // constraint matrix
    double *pr_A = ws.A.data();
    std::fill_n(pr_A, L, 1.0);

    // Non-Active Constraints Set: the first na entries of NASet, and a mask over all p
    int *NASet = ws.NASet.data();
    unsigned char *NAMask = ws.NAMask.data();
    std::fill_n(NAMask, p, static_cast<unsigned char>(0));

    int na;
    double *xRed = ws.xRed.data();
    grow(ws.MRed, static_cast<std::size_t>(m) * L);
    double *pr_MRed = ws.MRed.data();
    double *pr_GRedinv = ws.GRedinv.data();

    // cold-start
    std::fill_n(x, p, 0.0);
    x[0] = double(1.0);
    // Non-Active Constraints Set
    NASet[0] = 0;
    NAMask[0] = 1;
    na = 1;
    xRed[0] = x[0];
    small_dense::copy(m, pr_M, 1, pr_MRed, 1, inline_kernel);

    // BLAS GRed = MRedT * MRed + lam2sq (na = 1 for now)
    double coeff = small_dense::dot(m, pr_MRed, 1, pr_MRed, 1, inline_kernel)
                 + lam2sq;
    pr_GRedinv[0] = double(1.0) / coeff;

    double *pr_Mx = ws.Mx.data();
    double *pr_Gplus = ws.Gplus.data();
    small_dense::gemv(false, m, p, 1.0, M.memptr(), m, x,
                      0.0, pr_Mx, inline_kernel);
    small_dense::gemv(true, m, p, 1.0, M.memptr(), m, pr_Mx,
                      0.0, pr_Gplus, inline_kernel);
    for (int i = 0; i < p; ++i)
        pr_Gplus[i] += (lam2sq * x[i] + pr_c[i]);

    double *pr_gRed = ws.gRed.data();
    double *pr_GinvA = ws.GinvA.data();
    double *pr_Ginvg = ws.Ginvg.data();
    double *pr_PRed = ws.PRed.data();
    double *pr_MRedPRed = ws.MRedPRed.data();
    double *pr_UB = ws.UB.data();
    double *pr_UAiB = ws.UAiB.data();

    // main loop active set
    const long long max_iter = numeric_policy::active_set_max_iterations(p);
    long long iter = 0;
    while (iter <= max_iter) {
        ++iter;
        // update of na, NASet, NAMask, xRed, Gplus, GRedinv, already done
        // now update MRed, gRed, GinvA, Ginvg
        // MRed
        for (int i = 0; i < na; ++i) {
            // BLAS copy first columns of M to MRed
            small_dense::copy(m, pr_M + small_dense::offset(NASet[i], m), 1,
                              pr_MRed + small_dense::offset(i, m), 1,
                              inline_kernel);
        }
        // gRed
        for (int i = 0; i < na; ++i) {
            pr_gRed[i] = pr_Gplus[NASet[i]];
        }

        // GinvA
        // BLAS GinvA = GRedinv * A (ARed == A)
        small_dense::symv_upper(na, 1.0, pr_GRedinv, L, pr_A, 0.0,
                                pr_GinvA, inline_kernel);

        // Ginvg
        // BLAS Ginvg = GRedinv * gRed
        small_dense::symv_upper(na, 1.0, pr_GRedinv, L, pr_gRed, 0.0,
                                pr_Ginvg, inline_kernel);
        double sGinvg = double();
        double sGinvA = double();
        for (int i = 0; i < na; ++i) {
            sGinvg += pr_Ginvg[i];
            sGinvA += pr_GinvA[i];
        }
        double lambdaS = sGinvg / sGinvA;
        // BLAS PRed = GinvA * lambdaS - Ginvg
        small_dense::copy(na, pr_GinvA, 1, pr_PRed, 1, inline_kernel);
        small_dense::scale(na, lambdaS, pr_PRed, 1, inline_kernel);
        small_dense::axpy(na, -1.0, pr_Ginvg, 1, pr_PRed, 1, inline_kernel);

        double maxPRed = std::abs(pr_PRed[0]);
        for (int i = 0; i < na; ++i) {
            if (std::abs(pr_PRed[i]) > maxPRed)
                maxPRed = std::abs(pr_PRed[i]);
        }
        if (maxPRed < numeric_policy::active_set_zero_step_tolerance) {
            // P = 0, no advance possible
            bool isOpt = true;
            double lamMin = -epsilon;
            int indexMin = -1;
            for (int i = 0; i < p; ++i) {
                if (!NAMask[i] && pr_Gplus[i] - lambdaS < lamMin) {
                    isOpt = false;
                    lamMin = pr_Gplus[i] - lambdaS;
                    indexMin = i;
                }
            }

            if (isOpt) {
                // Got the optimal, STOP!
                return;
            } else {
                // Add one constraint
                check_capacity("activeSet_arma", na, L, m, p);
                NAMask[indexMin] = 1;
                NASet[na] = indexMin;
                xRed[na] = x[indexMin];
                // Gplus inchange

                // update GRedinv
                const double *pr_M_min = pr_M + small_dense::offset(indexMin, m);
                // BLAS UB = MRed.double * M[:, indexMin]
                small_dense::gemv(true, m, na, 1.0, pr_MRed, m,
                                  pr_M_min, 0.0, pr_UB,
                                  inline_kernel);
                // BLAS UC = M[:,indexMin].double* M[:, indexMin]
                double UC = small_dense::dot(m, pr_M_min, 1,
                                             pr_M_min, 1,
                                             inline_kernel) + lam2sq;
                // BLAS UAiB = GRedinv * UB
                small_dense::symv_upper(na, 1.0, pr_GRedinv, L, pr_UB,
                                        0.0, pr_UAiB, inline_kernel);
                double USi = 1.0 / (UC - small_dense::dot(
                    na, pr_UB, 1, pr_UAiB, 1, inline_kernel));
                // GRedinv (restricted) += USi * UAiB*UAiB
                // replace cblas_syr(CblasColMajor,CblasUpper,na,USi, pr_UAiB, 1,
                // pr_GRedinv, L);
                small_dense::rank_one_update(na, na, USi, pr_UAiB, pr_UAiB,
                                             pr_GRedinv, L, inline_kernel);
                // copy -UAiB*USi, -UAiB.double*USi, USi to GRedinv
                small_dense::copy(na, pr_UAiB, 1,
                                  pr_GRedinv + small_dense::offset(na, L), 1,
                                  inline_kernel);
                small_dense::scale(na, -USi,
                                   pr_GRedinv + small_dense::offset(na, L), 1,
                                   inline_kernel);
                small_dense::copy(na, pr_UAiB, 1, pr_GRedinv + na, L,
                                  inline_kernel);
                small_dense::scale(na, -USi, pr_GRedinv + na, L,
                                   inline_kernel);
                pr_GRedinv[small_dense::offset(na, L) + na] = USi;

                na += 1;
            }
        } else {
            // P != 0, can advance
            int indexMin = -1;
            auto alphaMin = double(1.0);
            for (int i = 0; i < na; ++i) {
                if (pr_PRed[i] < 0 && -xRed[i] / pr_PRed[i] < alphaMin) {
                    indexMin = i;
                    alphaMin = -xRed[i] / pr_PRed[i];
                }
            }
            // update x and Gplus
            small_dense::scale(na, std::min(1.0, alphaMin), pr_PRed, 1,
                               inline_kernel);
            for (int i = 0; i < na; ++i) {
                x[NASet[i]] += pr_PRed[i];
                xRed[i] = x[NASet[i]];
                // BLAS Gplus += M.double * M[:, NASet[i]] * cAdv
                // cblas_dgemv(CblasColMajor,CblasTrans,m,p,cAdv,pr_M,m,
                // pr_M+NASet[i]*m,1,double(1.0),pr_Gplus,1);
                // BLAS Gplus
                pr_Gplus[NASet[i]] += pr_PRed[i] * lam2sq;
            }
            // Gplus += M.double * MRed * (scaled PRed)
            small_dense::gemv(false, m, na, 1.0, pr_MRed, m, pr_PRed,
                              0.0, pr_MRedPRed, inline_kernel);
            small_dense::gemv(true, m, p, 1.0, pr_M, m, pr_MRedPRed,
                              1.0, pr_Gplus, inline_kernel);

            // delete one constraint or not?
            if (indexMin != -1) {
                // give true 0
                // x[NASet[indexMin]] = double();
                // delete one constraint
                NAMask[NASet[indexMin]] = 0;
                // downdate remove this -1;
                na -= 1;
                for (int i = indexMin; i < na; ++i) {
                    NASet[i] = NASet[i + 1];
                    xRed[i] = xRed[i + 1];
                }
                NASet[na] = -1;
                xRed[na] = double();
                // PRed also
                pr_PRed[na] = double();

                // downdate GRedinv
                double UCi = double(1.0) / pr_GRedinv[small_dense::offset(indexMin, L) + indexMin];
                // BLAS UB = GRedinv[ALL\indexMin,indexMin]
                small_dense::copy(na + 1,
                                  pr_GRedinv + small_dense::offset(indexMin, L),
                                  1, pr_UB, 1, inline_kernel);
                for (int i = indexMin; i < na; ++i)
                    pr_UB[i] = pr_UB[i + 1];
                pr_UB[na] = double();
                // get (GRedinv translated)
                // column first
                for (int i = indexMin; i < na; ++i)
                    small_dense::copy(na + 1,
                                      pr_GRedinv + small_dense::offset(i + 1, L), 1,
                                      pr_GRedinv + small_dense::offset(i, L), 1,
                                      inline_kernel);
                // row then
                for (int i = indexMin; i < na; ++i)
                    small_dense::copy(na + 1, pr_GRedinv + i + 1, L,
                                      pr_GRedinv + i, L, inline_kernel);

                // BLAS GRedinv = (GRedinv translated) - UB*UB.double*UCi
                // replace cblas_syr(CblasColMajor,CblasUpper,na,-UCi, pr_UB, 1, pr_GRedinv, L);
                small_dense::rank_one_update(na, na, -UCi, pr_UB, pr_UB,
                                             pr_GRedinv, L, inline_kernel);
            }
        }
    }
}

// Active-Set Method with direct inversion, with update(matrix inversion lemma)
// Memorize M.double* M + lam2sq = G
void activeSetS_arma(const arma::mat &M, const double *b, const arma::mat &G, double lambda2, double epsilon,
                     ActiveSetWorkspace &ws, double *x) {
    int m = M.n_rows;
    int p = M.n_cols;
    int L = std::min(m, p) + 1;
    double lam2sq = lambda2 * lambda2;
    const bool inline_kernel = small_dense::use_inline_kernel(M.n_rows, M.n_cols);
    const double *pr_G = G.memptr();
    ws.reserve(m, p);

    // Gplus = c = -M.double * b; G * x is added below
    double *pr_Gplus = ws.Gplus.data();
    small_dense::gemv(true, m, p, -1.0, M.memptr(), m, b,
                      0.0, pr_Gplus, inline_kernel);

    const double *pr_M = M.memptr();
    // constraint matrix
    double *pr_A = ws.A.data();
    std::fill_n(pr_A, L, 1.0);

    // Non-Active Constraints Set: the first na entries of NASet, and a mask over all p
    int *NASet = ws.NASet.data();
    unsigned char *NAMask = ws.NAMask.data();
    std::fill_n(NAMask, p, static_cast<unsigned char>(0));

    int na;
    double *xRed = ws.xRed.data();
    double *pr_GRedinv = ws.GRedinv.data();
    grow(ws.MTMRed, static_cast<std::size_t>(p) * L);
    double *pr_MTMRed = ws.MTMRed.data();

    std::fill_n(x, p, 0.0);
    x[0] = double(1.0);
    // Non-Active Constraints Set
    NASet[0] = 0;
    NAMask[0] = 1;
    na = 1;
    xRed[0] = x[0];

    // BLAS GRed = MRedT * MRed + lam2sq (na = 1 for now)
    double coeff = small_dense::dot(m, pr_M, 1, pr_M, 1, inline_kernel)
                 + lam2sq;
    pr_GRedinv[0] = double(1.0) / coeff;
    small_dense::copy(p, pr_G, 1, pr_MTMRed, 1, inline_kernel);

    // Gplus = G*x + c
    small_dense::gemv(false, p, p, 1.0, G.memptr(), p, x,
                      1.0, pr_Gplus, inline_kernel);

    double *pr_gRed = ws.gRed.data();
    double *pr_GinvA = ws.GinvA.data();
    double *pr_Ginvg = ws.Ginvg.data();
    double *pr_PRed = ws.PRed.data();
    double *pr_UB = ws.UB.data();
    double *pr_UAiB = ws.UAiB.data();
    // main loop active set
    const long long max_iter = numeric_policy::active_set_max_iterations(p);
    long long iter = 0;
    while (iter <= max_iter) {
        ++iter;
        // update of na, NASet, NAMask, xRed, Gplus, GRedinv, already done
        // now update gRed, GinvA, Ginvg

        // gRed
        // gRed = pr_Gplus[NASet]
        for (int i = 0; i < na; ++i) {
            pr_gRed[i] = pr_Gplus[NASet[i]];
        }

        // GinvA
        // BLAS GinvA = GRedinv * A (ARed == A)
        small_dense::symv_upper(na, 1.0, pr_GRedinv, L, pr_A, 0.0,
                                pr_GinvA, inline_kernel);
        // Ginvg
        // BLAS Ginvg = GRedinv * gRed
        small_dense::symv_upper(na, 1.0, pr_GRedinv, L, pr_gRed, 0.0,
                                pr_Ginvg, inline_kernel);
        double sGinvg = double();
        double sGinvA = double();
        for (int i = 0; i < na; ++i) {
            sGinvg += pr_Ginvg[i];
            sGinvA += pr_GinvA[i];
        }
        double lambdaS = sGinvg / sGinvA;
        // BLAS PRed = GinvA * lambdaS - Ginvg
        small_dense::copy(na, pr_GinvA, 1, pr_PRed, 1, inline_kernel);
        small_dense::scale(na, lambdaS, pr_PRed, 1, inline_kernel);
        small_dense::axpy(na, -1.0, pr_Ginvg, 1, pr_PRed, 1, inline_kernel);

        double maxPRed = std::abs(pr_PRed[0]);
        for (int i = 0; i < na; ++i) {
            if (std::abs(pr_PRed[i]) > maxPRed)
                maxPRed = std::abs(pr_PRed[i]);
        }
        if (maxPRed < numeric_policy::active_set_zero_step_tolerance) {
            // P = 0, no advance possible
            bool isOpt = true;
            double lamMin = -epsilon;
            int indexMin = -1;
            for (int i = 0; i < p; ++i) {
                if (!NAMask[i] && pr_Gplus[i] - lambdaS < lamMin) {
                    isOpt = false;
                    lamMin = pr_Gplus[i] - lambdaS;
                    indexMin = i;
                }
            }

            if (isOpt) {
                // Got the optimal, STOP!
                return;
            } else {
                // Add one constraint
                check_capacity("activeSetS_arma", na, L, m, p);
                NAMask[indexMin] = 1;
                NASet[na] = indexMin;
                xRed[na] = x[indexMin];
                // Gplus inchange
                // update MTMRed
                small_dense::copy(p, pr_G + small_dense::offset(indexMin, p), 1,
                                  pr_MTMRed + small_dense::offset(na, p), 1,
                                  inline_kernel);

                // update GRedinv
                // BLAS UB = MRed.double * M[:, indexMin]
                // Use G instead here
                for (int i = 0; i < na; ++i) {
                    pr_UB[i] = G(NASet[i], indexMin);
                }
                // BLAS UC = M[:,indexMin].double* M[:, indexMin]
                double UC = G(indexMin, indexMin);
                // BLAS UAiB = GRedinv * UB
                small_dense::symv_upper(na, 1.0, pr_GRedinv, L, pr_UB,
                                        0.0, pr_UAiB, inline_kernel);
                double USi = 1.0 / (UC - small_dense::dot(
                    na, pr_UB, 1, pr_UAiB, 1, inline_kernel));
                // GRedinv (restricted) += USi * UAiB*UAiB
                // replace cblas_syr(CblasColMajor,CblasUpper,na,USi, pr_UAiB, 1,
                // pr_GRedinv, L);
                small_dense::rank_one_update(na, na, USi, pr_UAiB, pr_UAiB,
                                             pr_GRedinv, L, inline_kernel);
                // copy -UAiB*USi, -UAiB.double*USi, USi to GRedinv
                small_dense::copy(na, pr_UAiB, 1,
                                  pr_GRedinv + small_dense::offset(na, L), 1,
                                  inline_kernel);
                small_dense::scale(na, -USi,
                                   pr_GRedinv + small_dense::offset(na, L), 1,
                                   inline_kernel);
                small_dense::copy(na, pr_UAiB, 1, pr_GRedinv + na, L,
                                  inline_kernel);
                small_dense::scale(na, -USi, pr_GRedinv + na, L,
                                   inline_kernel);
                pr_GRedinv[small_dense::offset(na, L) + na] = USi;

                na += 1;
            }
        } else {
            // P != 0, can advance
            int indexMin = -1;
            auto alphaMin = double(1.0);
            for (int i = 0; i < na; ++i) {
                if (pr_PRed[i] < 0 && -xRed[i] / pr_PRed[i] < alphaMin) {
                    indexMin = i;
                    alphaMin = -xRed[i] / pr_PRed[i];
                }
            }
            // update x and Gplus
            small_dense::scale(na, std::min(1.0, alphaMin), pr_PRed, 1,
                               inline_kernel);
            for (int i = 0; i < na; ++i) {
                x[NASet[i]] += pr_PRed[i];
                xRed[i] = x[NASet[i]];
            }
            // Gplus += MTMRed * (scaled PRed)
            small_dense::gemv(false, p, na, 1.0, pr_MTMRed, p, pr_PRed,
                              1.0, pr_Gplus, inline_kernel);

            // delete one constraint or not?
            if (indexMin != -1) {
                // give true 0
                // x[NASet[indexMin]] = double();
                // delete one constraint
                NAMask[NASet[indexMin]] = 0;
                // downdate remove this -1;
                na -= 1;
                for (int i = indexMin; i < na; ++i) {
                    NASet[i] = NASet[i + 1];
                    xRed[i] = xRed[i + 1];
                }
                NASet[na] = -1;
                xRed[na] = double();
                // PRed also
                pr_PRed[na] = double();

                // downdate MTMRed
                for (int i = indexMin; i < na; ++i)
                    small_dense::copy(p, pr_MTMRed + small_dense::offset(i + 1, p), 1,
                                      pr_MTMRed + small_dense::offset(i, p), 1,
                                      inline_kernel);

                // downdate GRedinv
                double UCi = double(1.0) / pr_GRedinv[small_dense::offset(indexMin, L) + indexMin];
                // BLAS UB = GRedinv[ALL\indexMin,indexMin]
                small_dense::copy(na + 1,
                                  pr_GRedinv + small_dense::offset(indexMin, L),
                                  1, pr_UB, 1, inline_kernel);
                for (int i = indexMin; i < na; ++i)
                    pr_UB[i] = pr_UB[i + 1];
                pr_UB[na] = double();
                // get (GRedinv translated)
                // column first
                for (int i = indexMin; i < na; ++i)
                    small_dense::copy(na + 1,
                                      pr_GRedinv + small_dense::offset(i + 1, L), 1,
                                      pr_GRedinv + small_dense::offset(i, L), 1,
                                      inline_kernel);
                // row then
                for (int i = indexMin; i < na; ++i)
                    small_dense::copy(na + 1, pr_GRedinv + i + 1, L,
                                      pr_GRedinv + i, L, inline_kernel);

                // BLAS GRedinv = (GRedinv translated) - UB*UB.double*UCi
                // replace cblas_syr(CblasColMajor,CblasUpper,na,-UCi, pr_UB, 1,
                // pr_GRedinv, L);
                small_dense::rank_one_update(na, na, -UCi, pr_UB, pr_UB,
                                             pr_GRedinv, L, inline_kernel);
            }
        }
    }
}

arma::vec activeSet_arma(const arma::mat &M, const arma::vec &b, double lambda2, double epsilon) {
    ActiveSetWorkspace ws;
    arma::vec x(M.n_cols, arma::fill::none);
    activeSet_arma(M, b.memptr(), lambda2, epsilon, ws, x.memptr());
    return x;
}

arma::vec activeSetS_arma(const arma::mat &M, const arma::vec &b, const arma::mat &G, double lambda2, double epsilon) {
    ActiveSetWorkspace ws;
    arma::vec x(M.n_cols, arma::fill::none);
    activeSetS_arma(M, b.memptr(), G, lambda2, epsilon, ws, x.memptr());
    return x;
}

} // namespace actionet
