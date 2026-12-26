#include "utils_internal/utils_active_set.hpp"
#include "utils_internal/utils_action_numeric_policy.hpp"
#include "utils_internal/utils_small_dense.hpp"
#include "core/checks.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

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

// Gradient of column i at the residual r.
inline double column_gradient(const double *pr_M, int m, int i, const double *r, bool inline_kernel) {
    return small_dense::dot(m, pr_M + small_dense::offset(i, m), 1, r, 1, inline_kernel);
}

// Smallest reduced gradient seen so far, below -epsilon; the first column wins ties.
struct SteepestColumn {
    double lambdaS;
    double lamMin;
    int index = -1;

    void visit(int i, double gradient) {
        if (gradient - lambdaS < lamMin) {
            lamMin = gradient - lambdaS;
            index = i;
        }
    }
};
} // namespace

void GradientScreen::reset(double max_column_norm) {
    max_norm_ = max_column_norm;
    for (Reference &ref : references_) ref.last_used = 0;
    clock_ = 0;
    n_scans = n_skipped = 0;
}

// Lower bound, at the residual r, on the gradient of every column outside ref.columns.
double GradientScreen::bound(const Reference &ref, const double *r, double r_norm, int m) const {
    double distance_sq = 0.0;
    for (int i = 0; i < m; ++i) {
        const double diff = r[i] - ref.r[i];
        distance_sq += diff * diff;
    }
    // Covers the rounding of both gradients and of the distance.
    const double rounding = 8.0 * (m + 4) * std::numeric_limits<double>::epsilon() * max_norm_ * (r_norm + ref.norm);
    return ref.threshold - max_norm_ * std::sqrt(distance_sq) - rounding;
}

const GradientScreen::Reference *GradientScreen::closest(const double *r, double r_norm, int m, double &best_bound) {
    Reference *best = nullptr;
    for (Reference &ref : references_) {
        if (ref.last_used == 0) continue;
        const double b = bound(ref, r, r_norm, m);
        if (best == nullptr || b > best_bound) {
            best = &ref;
            best_bound = b;
        }
    }
    if (best != nullptr) candidate_ = best;
    return best;
}

void GradientScreen::confirm() {
    candidate_->last_used = ++clock_;
    ++n_skipped;
}

void GradientScreen::store(const double *r, double r_norm, int m, const std::vector<double> &gradients, int p) {
    if (!std::isfinite(r_norm)) return;
    for (int i = 0; i < p; ++i) {
        if (!std::isfinite(gradients[i])) return;
    }
    ++n_scans;
    Reference *slot = nullptr;
    if (references_.size() < kMaxReferences) {
        references_.emplace_back();
        slot = &references_.back();
    } else {
        slot = &*std::min_element(references_.begin(), references_.end(),
                                  [](const Reference &a, const Reference &b) { return a.last_used < b.last_used; });
    }
    slot->last_used = ++clock_;
    slot->r.assign(r, r + m);
    slot->norm = r_norm;

    // Threshold for about `wanted` columns, estimated from every stride-th gradient.
    const int wanted = std::min(p / kColumnsPerCandidate, kMaxCandidates);
    const int stride = std::max(1, p / 4096);
    sample_.clear();
    for (int i = 0; i < p; i += stride) sample_.push_back(gradients[i]);
    const std::size_t rank = static_cast<std::size_t>(static_cast<double>(wanted) / p * sample_.size());
    std::nth_element(sample_.begin(), sample_.begin() + rank, sample_.end());
    slot->threshold = sample_[rank];
    const auto kept = std::count_if(gradients.begin(), gradients.begin() + p,
                                    [&](double g) { return g < slot->threshold; });
    slot->columns.clear();
    slot->columns.reserve(static_cast<std::size_t>(kept)); // exact: these lists are most of the screen's memory
    for (int i = 0; i < p; ++i)
        if (gradients[i] < slot->threshold) slot->columns.push_back(i);
}

namespace {
// The inactive column with the smallest gradient at r, if that is below lambdaS - epsilon; else -1.
int steepest_column(const double *pr_M, int m, int p, const double *r, const unsigned char *NAMask,
                    double lambdaS, double epsilon, bool inline_kernel, ActiveSetWorkspace &ws,
                    GradientScreen *screen) {
    const SteepestColumn none{lambdaS, -epsilon};
    if (screen == nullptr || !inline_kernel || p < GradientScreen::kMinColumns) {
        SteepestColumn best = none;
        for (int i = 0; i < p; ++i)
            if (!NAMask[i]) best.visit(i, column_gradient(pr_M, m, i, r, inline_kernel));
        return best.index;
    }

    const double r_norm = std::sqrt(small_dense::dot(m, r, 1, r, 1, true));
    double bound = 0.0;
    if (const GradientScreen::Reference *ref = screen->closest(r, r_norm, m, bound)) {
        SteepestColumn best = none;
        for (int i : ref->columns)
            if (!NAMask[i]) best.visit(i, column_gradient(pr_M, m, i, r, true));
        // Every other column is above the best one, or above -epsilon if there is none.
        if (bound - lambdaS > best.lamMin) {
            screen->confirm();
            return best.index;
        }
    }

    SteepestColumn best = none;
    grow(ws.Gplus, static_cast<std::size_t>(p));
    for (int i = 0; i < p; ++i) {
        ws.Gplus[i] = column_gradient(pr_M, m, i, r, true);
        if (!NAMask[i]) best.visit(i, ws.Gplus[i]);
    }
    screen->store(r, r_norm, m, ws.Gplus, p);
    return best.index;
}
} // namespace

void ActiveSetWorkspace::reserve(int m, int p) {
    const std::size_t rows = static_cast<std::size_t>(m);
    const std::size_t cols = static_cast<std::size_t>(p);
    const std::size_t L = std::min(rows, cols) + 1;
    grow(r, rows);
    for (std::vector<double> *buffer : {&A, &xRed, &gRed, &GinvA, &Ginvg, &PRed, &UB, &UAiB}) grow(*buffer, L);
    grow(GRedinv, L * L);
    grow(NASet, L);
    grow(NAMask, cols);
}

/* **************************
 * Active-Set Method with direct inversion, with update(matrix inversion lemma)
 *
 * The gradient M'(M x - b) is only needed at the active columns to take a step, and at
 * every column to test for optimality, so only that test looks at all of M.
 * **************************/
void activeSet_arma(const arma::mat &M, const double *b, double lambda2, double epsilon,
                    ActiveSetWorkspace &ws, double *x, GradientScreen *screen) {
    int m = M.n_rows;
    int p = M.n_cols;
    int L = std::min(m, p) + 1;
    const bool inline_kernel = small_dense::use_inline_kernel(M.n_rows, M.n_cols);
    ws.reserve(m, p);

    double lam2sq = lambda2 * lambda2;

    const double *pr_M = M.memptr();
    // constraint matrix
    double *pr_A = ws.A.data();
    std::fill_n(pr_A, L, 1.0);

    // Non-Active Constraints Set: the first na entries of NASet, and a mask over all p.
    // MRed holds the columns NASet of M.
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

    double *pr_r = ws.r.data();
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
        // update of na, NASet, NAMask, xRed, MRed, GRedinv, already done
        // now update r, gRed, GinvA, Ginvg

        // r = MRed * xRed - b
        for (int i = 0; i < m; ++i)
            pr_r[i] = -b[i];
        small_dense::gemv(false, m, na, 1.0, pr_MRed, m, xRed,
                          1.0, pr_r, inline_kernel);

        // gRed = MRed.double * r + lam2sq * xRed
        small_dense::gemv(true, m, na, 1.0, pr_MRed, m, pr_r,
                          0.0, pr_gRed, inline_kernel);
        small_dense::axpy(na, lam2sq, xRed, 1, pr_gRed, 1, inline_kernel);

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
            const int indexMin = steepest_column(pr_M, m, p, pr_r, NAMask, lambdaS, epsilon,
                                                 inline_kernel, ws, screen);
            if (indexMin < 0) {
                // Got the optimal, STOP!
                return;
            }
            // Add one constraint
            check_capacity("activeSet_arma", na, L, m, p);
            NAMask[indexMin] = 1;
            NASet[na] = indexMin;
            xRed[na] = x[indexMin];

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

            // update MRed
            small_dense::copy(m, pr_M_min, 1,
                              pr_MRed + small_dense::offset(na, m), 1,
                              inline_kernel);
            na += 1;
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
            // update x
            small_dense::scale(na, std::min(1.0, alphaMin), pr_PRed, 1,
                               inline_kernel);
            for (int i = 0; i < na; ++i) {
                x[NASet[i]] += pr_PRed[i];
                xRed[i] = x[NASet[i]];
            }

            // delete one constraint or not?
            if (indexMin != -1 && na > 1) {
                // give true 0
                // x[NASet[indexMin]] = double();
                // delete one constraint
                NAMask[NASet[indexMin]] = 0;
                // downdate remove this -1;
                na -= 1;
                for (int i = indexMin; i < na; ++i) {
                    NASet[i] = NASet[i + 1];
                    xRed[i] = xRed[i + 1];
                    small_dense::copy(m, pr_MRed + small_dense::offset(i + 1, m), 1,
                                      pr_MRed + small_dense::offset(i, m), 1,
                                      inline_kernel);
                }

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
    grow(ws.Gplus, static_cast<std::size_t>(p));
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
            if (indexMin != -1 && na > 1) {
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
