#ifndef ACTIONET_VISUALIZATION_UMAP_GRADIENTS_HPP
#define ACTIONET_VISUALIZATION_UMAP_GRADIENTS_HPP

// Force coefficients of the layout engine (spec §5). For a head y_i and a partner y_t, with
// Delta = y_i - y_t and s = |Delta|^2, a term moves the head along
//     h_c = clip(kappa(s) * Delta_c),
// with kappa the attractive coefficient (the tail of an edge) or the repulsive one (a negative).
// kappa = -2 l'(s) for the term's potential l, so h is the negative gradient of l(|y_i - y_t|^2)
// with respect to y_i. All arithmetic is in float.
//
//   umap:     Q = s^(b-1) (PowerTable, within one ulp), P = Q s, D = 1 + a P;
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
#include <cstring>
#include <memory>

namespace actionet::umap_internal {

/// s^e for one exponent e and every float s > 0: the power Q = s^(b-1) of the umap terms (spec §5.5).
///
/// A normal float s is 2^(E-127) (c_i + x 2^-23), with E its exponent field, c_i = 1 + (i + 1/2) / 256 the
/// centre of the cell of its top 8 mantissa bits i, and x its low 15 mantissa bits minus 2^14. So
///     s^e = 2^((E-127) e) * c_i^e * (1 + r)^e,   r = x 2^-23 / c_i,   |r| <= 2^-9,
/// and the binomial series of (1 + r)^e is cut after r^3. The constructor tabulates 2^((E-127) e), and
/// for each cell the cubic in x that is c_i^e times the series. A power is then two table reads, the cubic
/// and one product, in double, rounded to float once: within one unit in the last place of s^e for every
/// e in [-1, 15] (tests/umap_power_check.py), the same code for every s. Zero, subnormal, infinite, NaN and
/// negative s go to std::pow.
class PowerTable {
public:
    explicit PowerTable(float e) : e_(e) {
        const double ed = e;
        // E = 0 and E = 255 are never read: those s go to std::pow.
        for (int E = 1; E < 255; ++E) scale_[E] = std::exp2(static_cast<double>(E - 127) * ed);
        const double binom2 = ed * (ed - 1.0) / 2.0;
        const double binom3 = binom2 * (ed - 2.0) / 3.0;
        for (int i = 0; i < kCells; ++i) {
            const double c = 1.0 + (i + 0.5) / kCells;
            const double q = std::ldexp(1.0, -23) / c;  // r = x q
            const double ce = std::pow(c, ed);
            cubic_[i][0] = ce;
            cubic_[i][1] = ce * ed * q;
            cubic_[i][2] = ce * binom2 * q * q;
            cubic_[i][3] = ce * binom3 * q * q * q;
        }
    }

    float operator()(float s) const noexcept {
        std::uint32_t bits;
        std::memcpy(&bits, &s, sizeof(bits));
        // Exponent field 0 or 255, or the sign bit set, in one unsigned comparison.
        if (bits - 0x00800000u >= 0x7f000000u) return std::pow(s, e_);
        const double* c = cubic_[(bits >> 15) & 0xffu];
        const double x = static_cast<double>(static_cast<std::int32_t>(bits & 0x7fffu) - 0x4000);
        const double p = c[0] + x * (c[1] + x * (c[2] + x * c[3]));
        return static_cast<float>(scale_[bits >> 23] * p);
    }

private:
    static constexpr int kCells = 256;
    float e_;
    double scale_[256] = {};
    double cubic_[kCells][4];
};

/// Regularizer of the repulsive pole: umap and tumap, and largevis.
constexpr float kUmapPoleOffset = 0.001f;
constexpr float kLargeVisPoleOffset = 0.1f;

/// Bound of the per-component clip of every term.
constexpr float kTermClip = 4.0f;

/// The constants of the terms of one call, each rounded to float once.
struct TermConstants {
    UmapMethod method = UmapMethod::Umap;
    float a = 1.0f;           // umap: a
    float c_att = 2.0f;       // umap: 2ab; tumap and largevis: 2
    float c_rep = 2.0f;       // umap: 2 gamma b; tumap and largevis: 2 gamma
    float pole = kUmapPoleOffset;  // eps of the repulsive coefficient (0 in the tests' closed forms)
    float clip = kTermClip;   // +infinity removes the clip (tests)
    std::shared_ptr<const PowerTable> power;  // umap only: s^(b - 1), the exponent b - 1 in float
};

/// The constants of a call: a and b as resolved (ignored except for umap), gamma = repulsion_strength.
inline TermConstants make_term_constants(UmapMethod method, double a, double b, double gamma) {
    TermConstants k;
    k.method = method;
    if (method == UmapMethod::Umap) {
        const float b_f = static_cast<float>(b);
        k.a = static_cast<float>(a);
        k.c_att = static_cast<float>(2.0 * a * b);
        k.c_rep = static_cast<float>(2.0 * gamma * b);
        k.pole = kUmapPoleOffset;
        k.power = std::make_shared<const PowerTable>(b_f - 1.0f);
    } else {
        k.a = 1.0f;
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
inline float umap_power(float s, const TermConstants& k) noexcept { return (*k.power)(s); }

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
