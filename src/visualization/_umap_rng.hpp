#ifndef ACTIONET_VISUALIZATION_UMAP_RNG_HPP
#define ACTIONET_VISUALIZATION_UMAP_RNG_HPP

// Counter-based random draws of the layout engine (spec §10). Every draw is a pure function of
// (seed, epoch, edge position, draw index), so it does not depend on threads, chunks or platform.
//
// mix64 is the output function of SplitMix64 (Steele, Lea and Flood 2014; S. Vigna, splitmix64.c,
// public domain), and the bounded draw is Lemire's multiply-shift (2019) without rejection.

#include <cstdint>

namespace actionet::umap_internal {

/// SplitMix64's increment.
constexpr std::uint64_t kSplitMixGamma = 0x9E3779B97F4A7C15ULL;

/// SplitMix64's finalizer: a bijection of 64-bit words.
constexpr std::uint64_t mix64(std::uint64_t z) noexcept {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/// K(seed): the first SplitMix64 output from state `seed`.
constexpr std::uint64_t stream_key(std::uint64_t seed) noexcept { return mix64(seed + kSplitMixGamma); }

// Bit fields of a counter: epoch in bits 44-63, edge position in bits 8-43, draw index in bits 0-7.
constexpr int kEpochShift = 44;
constexpr int kEdgeShift = 8;
constexpr std::uint64_t kMaxCounterEpochs = std::uint64_t(1) << 20;
constexpr std::uint64_t kMaxCounterEdges = std::uint64_t(1) << 36;
constexpr std::uint64_t kMaxDraws = std::uint64_t(1) << 8;

/// ctr(e, q, sigma) = e 2^44 + q 2^8 + sigma, for e < 2^20, q < 2^36, sigma < 2^8.
constexpr std::uint64_t draw_counter(std::uint64_t epoch, std::uint64_t edge, std::uint64_t sigma) noexcept {
    return (epoch << kEpochShift) | (edge << kEdgeShift) | sigma;
}

/// draw64: the (c + 1)-th SplitMix64 output from state `key` = K(seed).
constexpr std::uint64_t draw64(std::uint64_t key, std::uint64_t counter) noexcept {
    return mix64(key + (counter + 1) * kSplitMixGamma);
}

/// A value in [0, n) from the high 32 bits of u, for 1 <= n < 2^32.
constexpr std::uint32_t bounded_draw(std::uint64_t u, std::uint32_t n) noexcept {
    return static_cast<std::uint32_t>(((u >> 32) * static_cast<std::uint64_t>(n)) >> 32);
}

} // namespace actionet::umap_internal

#endif // ACTIONET_VISUALIZATION_UMAP_RNG_HPP
