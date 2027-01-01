#include "umap_curve_fit.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace actionet::umap_internal {

namespace {

constexpr int kGridPoints = 300;
constexpr int kMaxIterations = 200;
constexpr double kInitialDamping = 1e-3;
constexpr double kMinDamping = 1e-12;
constexpr double kMaxDamping = 1e16;
constexpr double kDampingFactor = 10.0;
constexpr double kStepTolerance = 1e-12;
constexpr double kDecreaseTolerance = 1e-15;

struct Grid {
    std::array<double, kGridPoints> log_z;   // log z_i
    std::array<double, kGridPoints> target;  // psi_i
};

// Model values f_i = 1 / (1 + a u_i), u_i = z_i^(2b), and their sum of squared residuals.
double sum_of_squares(const Grid& grid, double a, double b) {
    double total = 0.0;
    for (int i = 0; i < kGridPoints; ++i) {
        const double u = std::exp(2.0 * b * grid.log_z[i]);
        const double r = 1.0 / (1.0 + a * u) - grid.target[i];
        total += r * r;
    }
    return total;
}

bool finite_positive(double x) { return std::isfinite(x) && x > 0.0; }

} // namespace

CurveFit fit_curve(double spread, double min_dist) {
    const double mu = min_dist / spread;
    Grid grid;
    for (int i = 0; i < kGridPoints; ++i) {
        const double z = 3.0 * (i + 1) / static_cast<double>(kGridPoints);
        grid.log_z[i] = std::log(z);
        grid.target[i] = z < mu ? 1.0 : std::exp(-(z - mu));
    }

    double a = 1.0;
    double b = 1.0;
    double damping = kInitialDamping;
    double sse = sum_of_squares(grid, a, b);
    CurveFitExit exit = CurveFitExit::MaxIter;
    int it = 0;
    while (it < kMaxIterations) {
        ++it;
        // Normal equations J'J and J'r of the residuals r_i = f_i - psi_i.
        double jaa = 0.0, jab = 0.0, jbb = 0.0, ga = 0.0, gb = 0.0;
        for (int i = 0; i < kGridPoints; ++i) {
            const double u = std::exp(2.0 * b * grid.log_z[i]);
            const double f = 1.0 / (1.0 + a * u);
            const double r = f - grid.target[i];
            const double ff = f * f;
            const double da_i = -u * ff;                           // d f_i / d a
            const double db_i = -2.0 * a * u * grid.log_z[i] * ff;  // d f_i / d b
            jaa += da_i * da_i;
            jab += da_i * db_i;
            jbb += db_i * db_i;
            ga += da_i * r;
            gb += db_i * r;
        }

        // (J'J + damping diag(J'J)) step = -J'r, by Cramer's rule; raise the damping until the
        // step lowers the sum of squares.
        bool accepted = false;
        double step_a = 0.0, step_b = 0.0, trial_a = a, trial_b = b, trial_sse = sse;
        while (damping <= kMaxDamping) {
            const double d00 = jaa * (1.0 + damping);
            const double d11 = jbb * (1.0 + damping);
            const double det = d00 * d11 - jab * jab;
            if (det > 0.0 && std::isfinite(det)) {
                step_a = (-ga * d11 + gb * jab) / det;
                step_b = (-gb * d00 + ga * jab) / det;
                trial_a = a + step_a;
                trial_b = b + step_b;
                if (finite_positive(trial_a) && finite_positive(trial_b)) {
                    trial_sse = sum_of_squares(grid, trial_a, trial_b);
                    if (trial_sse < sse) {
                        accepted = true;
                        break;
                    }
                }
            }
            damping *= kDampingFactor;
        }
        if (!accepted) {
            exit = CurveFitExit::NoDecrease;
            break;
        }

        const double decrease = sse - trial_sse;
        a = trial_a;
        b = trial_b;
        sse = trial_sse;
        damping = std::max(damping / kDampingFactor, kMinDamping);
        if ((std::fabs(step_a) <= kStepTolerance * std::fabs(a) && std::fabs(step_b) <= kStepTolerance * std::fabs(b)) ||
            decrease <= kDecreaseTolerance * sse) {
            exit = CurveFitExit::Converged;
            break;
        }
    }

    // a x^(2b) = a spread^(2b) z^(2b): back from the scale-free form.
    return CurveFit{a * std::exp(-2.0 * b * std::log(spread)), b, it, exit};
}

} // namespace actionet::umap_internal
