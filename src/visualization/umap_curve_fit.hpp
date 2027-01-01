#ifndef ACTIONET_VISUALIZATION_UMAP_CURVE_FIT_HPP
#define ACTIONET_VISUALIZATION_UMAP_CURVE_FIT_HPP

// The a/b fit of the layout engine (spec §11): least squares of the model 1 / (1 + a x^(2b))
// against the target psi(x) = 1 for x < min_dist, exp(-(x - min_dist) / spread) beyond, on the
// 300 points x_i = 3 spread i / 300, i = 1 .. 300 (UMAP paper, Definition 11; umap-learn's target).
// The fit runs in the scale-free variable z = x / spread, where it depends on min_dist / spread
// only, by Levenberg-Marquardt iterations (Levenberg 1944; Marquardt 1963).

namespace actionet::umap_internal {

enum class CurveFitExit { Converged, NoDecrease, MaxIter };

struct CurveFit {
    double a;
    double b;
    int iterations;
    CurveFitExit exit;
};

/// Fit a and b for spread > 0 and min_dist >= 0 (the caller validates them).
CurveFit fit_curve(double spread, double min_dist);

} // namespace actionet::umap_internal

#endif // ACTIONET_VISUALIZATION_UMAP_CURVE_FIT_HPP
