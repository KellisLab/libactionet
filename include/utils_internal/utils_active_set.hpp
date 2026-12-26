#ifndef ACTIONET_UTILS_ACTIVE_SET_HPP
#define ACTIONET_UTILS_ACTIVE_SET_HPP

#include "libactionet_config.hpp"
#include "utils_internal/utils_action_numeric_policy.hpp"

#include <cstddef>
#include <vector>

namespace actionet {

/// @brief Scratch of the active-set solvers, reused across calls.
///
/// Buffers grow to the largest problem seen and never shrink. A solve reads nothing
/// left by an earlier one. Not for concurrent use: keep one per thread.
///
/// p is M.n_cols, m is M.n_rows and L = min(m, p) + 1, the most columns that can be active.
struct ActiveSetWorkspace {
    std::vector<double> r;                                         // m, activeSet_arma only
    std::vector<double> Gplus;                                     // p; activeSet_arma: with a screen only
    std::vector<double> A, xRed, gRed, GinvA, Ginvg, PRed, UB, UAiB;  // L
    std::vector<double> GRedinv;                                   // L x L
    std::vector<double> MRed;                                      // m x L, activeSet_arma only
    std::vector<double> MTMRed;                                    // p x L, activeSetS_arma only
    std::vector<int> NASet;                                        // L
    std::vector<unsigned char> NAMask;                             // p

    /// @brief Grow the buffers both solvers use to fit an m x p design.
    void reserve(int m, int p);
};

/// @brief Skips full gradient scans in activeSet_arma without changing their result.
///
/// The optimality test needs the inactive column with the smallest gradient M_i' r. When a
/// series of solves has nearly the same targets, as for one archetype across AA iterations,
/// the residuals r recur too. After a full scan at r0 the screen keeps the columns with the
/// smallest gradients; every other column has M_i' r0 >= threshold, and therefore
///
///     M_i' r >= threshold - max_j |M_j| * |r - r0|.
///
/// If the best kept column at r is below that bound, it is the best of all, and the scan is
/// skipped. Otherwise the scan runs and replaces the least recently used reference. The bound
/// allows for rounding, so results are bitwise those of a solve without a screen.
///
/// Belongs to one series of solves with one M. Not for concurrent use.
class GradientScreen {
public:
    static constexpr int kMinColumns = 1024;           ///< Below this, scans are cheap and are not screened.
    static constexpr std::size_t kMaxReferences = 32;  ///< A cold-started solve makes about 20 tests.
    static constexpr int kColumnsPerCandidate = 32;    ///< Keeps p / 32 columns per reference ...
    static constexpr int kMaxCandidates = 2048;        ///< ... up to this many (8 KB).

    struct Reference {
        std::vector<double> r;     // residual r0 of a full scan
        double norm = 0.0;         // |r0|
        double threshold = 0.0;    // lower bound on the gradients at r0 of the columns not kept
        std::vector<int> columns;  // the columns kept, increasing
        long long last_used = 0;   // 0: empty
    };

    /// @brief Forget everything (memory is kept) and set max_j |M_j| for the next series.
    void reset(double max_column_norm);

    /// @brief The reference with the best bound at r, or nullptr. @p best_bound receives the bound.
    const Reference *closest(const double *r, double r_norm, int m, double &best_bound);

    /// @brief The last closest() reference was good enough.
    void confirm();

    /// @brief Record a full scan of p gradients at r.
    void store(const double *r, double r_norm, int m, const std::vector<double> &gradients, int p);

    long long n_scans = 0;    ///< Tests that scanned every column, since reset().
    long long n_skipped = 0;  ///< Tests answered from a reference, since reset().

private:
    double bound(const Reference &ref, const double *r, double r_norm, int m) const;

    std::vector<Reference> references_;
    std::vector<double> sample_;
    Reference *candidate_ = nullptr;
    double max_norm_ = 0.0;
    long long clock_ = 0;
};

/// @brief Scratch of runSimplexRegression: one solver workspace per thread.
struct SimplexWorkspace {
    std::vector<ActiveSetWorkspace> solvers;
};

/// @brief activeSet_arma with caller-owned scratch and output.
///
/// @param b Target, M.n_rows values.
/// @param ws Scratch.
/// @param x Solution, M.n_cols values; overwritten. Must not overlap M or b.
/// @param screen Optional, for a series of solves with this M. Affects speed only.
void activeSet_arma(const arma::mat &M, const double *b, double lambda2, double epsilon,
                    ActiveSetWorkspace &ws, double *x, GradientScreen *screen = nullptr);

/// @brief activeSetS_arma with caller-owned scratch and output.
void activeSetS_arma(const arma::mat &M, const double *b, const arma::mat &G, double lambda2, double epsilon,
                     ActiveSetWorkspace &ws, double *x);

/// @brief Active-set method with direct inversion and update.
///
/// @param M Constraint matrix.
/// @param b Target vector.
/// @param lambda2 Regularization strength.
/// @param epsilon Convergence tolerance.
/// @return Solution vector.
/// @throws std::invalid_argument if more than min(M.n_rows, M.n_cols) + 1 columns
///         become active, which rounding causes when entries of M reach about 100.
arma::vec activeSet_arma(
    const arma::mat &M,
    const arma::vec &b,
    double lambda2 = utils_internal::action_numeric_policy::simplex_l2_regularization,
    double epsilon = utils_internal::action_numeric_policy::simplex_optimality_tolerance);

/// @brief Active-set method with cached Gram matrix.
///
/// @param M Constraint matrix.
/// @param b Target vector.
/// @param G Cached Gram matrix.
/// @param lambda2 Regularization strength.
/// @param epsilon Convergence tolerance.
/// @return Solution vector.
/// @throws std::invalid_argument as activeSet_arma.
arma::vec activeSetS_arma(
    const arma::mat &M,
    const arma::vec &b,
    const arma::mat &G,
    double lambda2 = utils_internal::action_numeric_policy::simplex_l2_regularization,
    double epsilon = utils_internal::action_numeric_policy::simplex_optimality_tolerance);

} // namespace actionet

#endif //ACTIONET_UTILS_ACTIVE_SET_HPP
