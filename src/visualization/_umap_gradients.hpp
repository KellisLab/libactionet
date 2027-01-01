#ifndef ACTIONET_VISUALIZATION_UMAP_GRADIENTS_HPP
#define ACTIONET_VISUALIZATION_UMAP_GRADIENTS_HPP

// Force coefficients of the layout engine (spec §5). For a head y_i and a partner y_t, with
// Delta = y_i - y_t and s = |Delta|^2, a term moves the head along
//     h_c = clip(kappa(s) * Delta_c),
// with kappa the attractive coefficient (the tail of an edge) or the repulsive one (a negative).
// kappa = -2 l'(s) for the term's potential l, so h is the negative gradient of l(|y_i - y_t|^2)
// with respect to y_i. All arithmetic is in float.
//
//   umap:     Q = s^(b-1), P = Q s, D = 1 + a P;
//             kappa_att = -(2ab Q) / D,   kappa_rep = 2 gamma b / ((eps + s) D),  eps = 0.001
//   tumap:    umap with a = b = 1: kappa_att = -2 / (1 + s), kappa_rep = 2 gamma / ((eps + s)(1 + s))
//   largevis: kappa_att = -2 / (1 + s),  kappa_rep = 2 gamma / ((1 + s)(eps + s)),  eps = 0.1
//
// Sources: the UMAP paper (McInnes, Healy and Melville 2018, §3.2, §4.1) and umap-learn's
// optimizer (BSD-3) for umap; the LargeVis paper (Tang et al. 2016, §3.2) and its reference code
// (Apache-2.0) for largevis.

#include "visualization/umap_layout.hpp"

#include <cmath>
#include <cstdint>

namespace actionet::umap_internal {

/// Regularizer of the repulsive pole: umap and tumap, and largevis.
constexpr float kUmapPoleOffset = 0.001f;
constexpr float kLargeVisPoleOffset = 0.1f;

/// Bound of the per-component clip of every term.
constexpr float kTermClip = 4.0f;

/// The constants of the terms of one call, each rounded to float once.
struct TermConstants {
    UmapMethod method = UmapMethod::Umap;
    float a = 1.0f;           // umap: a
    float b_minus_1 = 0.0f;   // umap: b - 1 (the exponent of Q)
    float c_att = 2.0f;       // umap: 2ab; tumap and largevis: 2
    float c_rep = 2.0f;       // umap: 2 gamma b; tumap and largevis: 2 gamma
    float pole = kUmapPoleOffset;  // eps of the repulsive coefficient (0 in the tests' closed forms)
    float clip = kTermClip;   // +infinity removes the clip (tests)
    bool approx_pow = true;   // umap: Q = exp2f((b - 1) log2f(s))
};

/// The constants of a call: a and b as resolved (ignored except for umap), gamma = repulsion_strength.
inline TermConstants make_term_constants(UmapMethod method, double a, double b, double gamma, bool approx_pow) {
    TermConstants k;
    k.method = method;
    k.approx_pow = approx_pow;
    if (method == UmapMethod::Umap) {
        const float b_f = static_cast<float>(b);
        k.a = static_cast<float>(a);
        k.b_minus_1 = b_f - 1.0f;
        k.c_att = static_cast<float>(2.0 * a * b);
        k.c_rep = static_cast<float>(2.0 * gamma * b);
        k.pole = kUmapPoleOffset;
    } else {
        k.a = 1.0f;
        k.b_minus_1 = 0.0f;
        k.c_att = 2.0f;
        k.c_rep = 2.0f * static_cast<float>(gamma);
        k.pole = method == UmapMethod::LargeVis ? kLargeVisPoleOffset : kUmapPoleOffset;
    }
    return k;
}

/// clip(x): +-bound beyond the bound, 0 for NaN, x otherwise. Written as selects, without branches.
inline float clip_component(float x, float bound) noexcept {
    float y = std::isnan(x) ? 0.0f : x;
    y = y > bound ? bound : y;
    y = y < -bound ? -bound : y;
    return y;
}

/// Q = s^(b-1) for umap.
inline float umap_power(float s, const TermConstants& k) noexcept {
    if (k.approx_pow) return std::exp2(k.b_minus_1 * std::log2(s));
    return std::pow(s, k.b_minus_1);
}

// Coefficients for s > 0, one per method, so the per-row loops can be specialized.
template <UmapMethod M>
inline float attraction_coefficient(float s, const TermConstants& k) noexcept {
    if constexpr (M == UmapMethod::Umap) {
        const float q = umap_power(s, k);
        const float p = q * s;
        const float den = 1.0f + k.a * p;
        return -((k.c_att * q) / den);
    } else {
        return -(k.c_att / (1.0f + s));
    }
}

template <UmapMethod M>
inline float repulsion_coefficient(float s, const TermConstants& k) noexcept {
    if constexpr (M == UmapMethod::Umap) {
        const float q = umap_power(s, k);
        const float p = q * s;
        const float den = 1.0f + k.a * p;
        return k.c_rep / ((k.pole + s) * den);
    } else {
        return k.c_rep / ((k.pole + s) * (1.0f + s));
    }
}

/// The attractive coefficient kappa_att(s) of k.method, for s > 0 (test seam).
inline float attraction_coefficient(float s, const TermConstants& k) noexcept {
    switch (k.method) {
        case UmapMethod::Tumap: return attraction_coefficient<UmapMethod::Tumap>(s, k);
        case UmapMethod::LargeVis: return attraction_coefficient<UmapMethod::LargeVis>(s, k);
        default: return attraction_coefficient<UmapMethod::Umap>(s, k);
    }
}

/// The repulsive coefficient kappa_rep(s) of k.method, for s > 0 (test seam).
inline float repulsion_coefficient(float s, const TermConstants& k) noexcept {
    switch (k.method) {
        case UmapMethod::Tumap: return repulsion_coefficient<UmapMethod::Tumap>(s, k);
        case UmapMethod::LargeVis: return repulsion_coefficient<UmapMethod::LargeVis>(s, k);
        default: return repulsion_coefficient<UmapMethod::Umap>(s, k);
    }
}

/// Number of coordinates of a row: D when it is known at compile time (2 or 3), else d.
template <int D>
constexpr int row_width(int d) noexcept {
    return D > 0 ? D : d;
}

/// Reads a coordinate as it is (batch mode, where nothing writes Y while the terms are computed).
struct PlainLoad {
    float operator()(const float* p) const noexcept { return *p; }
};

/// Delta = y_i - y_t and s = |Delta|^2: s = 0, then s += Delta_c^2 in increasing c. The one function that
/// computes them, in both modes (the in-place mode passes its relaxed atomic load) and in the tests'
/// replays: a sum written in another shape can be fused differently by the compiler.
template <int D, class Load = PlainLoad>
inline float squared_distance(const float* yi, const float* yt, int d, float* delta, Load load = {}) noexcept {
    const int w = row_width<D>(d);
    float s = 0.0f;
    for (int c = 0; c < w; ++c) {
        delta[c] = load(yi + c) - load(yt + c);
        s += delta[c] * delta[c];
    }
    return s;
}

/// g += scale * clip(kappa_att(s) Delta) for the tail y_t of an edge; nothing when s = 0.
/// delta: scratch for d floats.
template <UmapMethod M, int D>
inline void add_attraction(const float* yi, const float* yt, int d, const TermConstants& k, float scale, float* g,
                           float* delta) noexcept {
    const float s = squared_distance<D>(yi, yt, d, delta);
    if (!(s > 0.0f)) return;
    const float kappa = attraction_coefficient<M>(s, k);
    const int w = row_width<D>(d);
    for (int c = 0; c < w; ++c) g[c] += scale * clip_component(kappa * delta[c], k.clip);
}

/// g += clip(kappa_rep(s) Delta) for a negative y_t; nothing when s = 0. delta: scratch for d floats.
template <UmapMethod M, int D>
inline void add_repulsion(const float* yi, const float* yt, int d, const TermConstants& k, float* g,
                          float* delta) noexcept {
    const float s = squared_distance<D>(yi, yt, d, delta);
    if (!(s > 0.0f)) return;
    const float kappa = repulsion_coefficient<M>(s, k);
    const int w = row_width<D>(d);
    for (int c = 0; c < w; ++c) g[c] += clip_component(kappa * delta[c], k.clip);
}

} // namespace actionet::umap_internal

#endif // ACTIONET_VISUALIZATION_UMAP_GRADIENTS_HPP
