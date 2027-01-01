#ifndef ACTIONET_VISUALIZATION_UMAP_OPTIMIZERS_HPP
#define ACTIONET_VISUALIZATION_UMAP_OPTIMIZERS_HPP

// The optimizer step of batch mode (spec §9), per coordinate, in float. g is the batch gradient
// accumulator, the negative gradient of the epoch objective, so both steps add to y.
//
//   SGD:  y <- y + alpha_e g
//   Adam (Kingma and Ba 2015, Algorithm 1, on the loss gradient -g), with step count tau = e + 1:
//         m1 <- beta1 m1 + (1 - beta1) g,   m2 <- beta2 m2 + (1 - beta2) g^2,
//         y  <- y + alpha_e (m1 c1) / (sqrt(m2 c2) + eps),   c1 = 1 / (1 - beta1^tau), c2 = 1 / (1 - beta2^tau).

#include <cmath>

namespace actionet::umap_internal {

/// The float constants of one Adam step.
struct AdamStepConstants {
    float beta1;
    float one_minus_beta1;
    float beta2;
    float one_minus_beta2;
    float c1;  // 1 / (1 - beta1^tau)
    float c2;  // 1 / (1 - beta2^tau)
    float eps;
};

/// Running products beta1^tau and beta2^tau, in double, advanced once per epoch.
class AdamSchedule {
public:
    AdamSchedule(double beta1, double beta2, double eps) noexcept
        : beta1_(beta1), beta2_(beta2), eps_(eps), power1_(1.0), power2_(1.0) {}

    /// Constants of the next step (tau = 1 on the first call, 2 on the second, ...).
    AdamStepConstants next() noexcept {
        power1_ *= beta1_;
        power2_ *= beta2_;
        AdamStepConstants k;
        k.beta1 = static_cast<float>(beta1_);
        k.one_minus_beta1 = static_cast<float>(1.0 - beta1_);
        k.beta2 = static_cast<float>(beta2_);
        k.one_minus_beta2 = static_cast<float>(1.0 - beta2_);
        k.c1 = static_cast<float>(1.0 / (1.0 - power1_));
        k.c2 = static_cast<float>(1.0 / (1.0 - power2_));
        k.eps = static_cast<float>(eps_);
        return k;
    }

private:
    double beta1_, beta2_, eps_;
    double power1_, power2_;
};

/// One Adam step of coordinate y with its moments m1, m2 and step size alpha_e.
inline void adam_step(float& y, float g, float& m1, float& m2, float alpha_e, const AdamStepConstants& k) noexcept {
    m1 = k.beta1 * m1 + k.one_minus_beta1 * g;
    m2 = k.beta2 * m2 + k.one_minus_beta2 * (g * g);
    const float m1_hat = m1 * k.c1;
    const float m2_hat = m2 * k.c2;
    y = y + alpha_e * (m1_hat / (std::sqrt(m2_hat) + k.eps));
}

/// One SGD step of coordinate y.
inline void sgd_step(float& y, float g, float alpha_e) noexcept { y = y + alpha_e * g; }

} // namespace actionet::umap_internal

#endif // ACTIONET_VISUALIZATION_UMAP_OPTIMIZERS_HPP
