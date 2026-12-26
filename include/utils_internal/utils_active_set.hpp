#ifndef ACTIONET_UTILS_ACTIVE_SET_HPP
#define ACTIONET_UTILS_ACTIVE_SET_HPP

#include "libactionet_config.hpp"
#include "utils_internal/utils_action_numeric_policy.hpp"

#include <vector>

namespace actionet {

/// @brief Scratch of the active-set solvers, reused across calls.
///
/// Buffers grow to the largest problem seen and never shrink. A solve reads nothing
/// left by an earlier one. Not for concurrent use: keep one per thread.
///
/// p is M.n_cols, m is M.n_rows and L = min(m, p) + 1, the most columns that can be active.
struct ActiveSetWorkspace {
    std::vector<double> c, Gplus;                                  // p
    std::vector<double> Mx, MRedPRed;                              // m
    std::vector<double> A, xRed, gRed, GinvA, Ginvg, PRed, UB, UAiB;  // L
    std::vector<double> GRedinv;                                   // L x L
    std::vector<double> MRed;                                      // m x L, activeSet_arma only
    std::vector<double> MTMRed;                                    // p x L, activeSetS_arma only
    std::vector<int> NASet;                                        // L
    std::vector<unsigned char> NAMask;                             // p

    /// @brief Grow the buffers both solvers use to fit an m x p design.
    void reserve(int m, int p);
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
void activeSet_arma(const arma::mat &M, const double *b, double lambda2, double epsilon,
                    ActiveSetWorkspace &ws, double *x);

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
