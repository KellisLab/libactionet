// Jensen-Shannon distance for hnswlib.
//
// With H(x) = -sum x log2 x, the distance between two cells p and q (rows that sum to
// 1) is sqrt(JS), where JS = H((p + q) / 2) - (H(p) + H(q)) / 2.  The logarithm is
// Mineiro's fasterlog2, a linear function of the bits of a float:
//
//   log2(x) ~ (bits(x) - B) / 2^23 + k,   B = bits(1.0f).
//
// Let A(p) = sum p (bits(p) - B), and t = p + q, so that bits(t / 2) = bits(t) - 2^23.
// The k terms cancel, because sum t = sum p + sum q, and
//
//   JS = (A(p) + A(q) - sum t (bits(t) - B - 2^23)) / 2^24.
//
// A depends on one cell only and is stored after its coordinates, so a distance needs
// one sum with four cheap operations per element and no division or branch.  This
// function is most of build_network's run time.
//
// Both sums run through the same code, so two identical cells have distance exactly 0.
// Subtracting B as an integer also keeps more bits than converting bits(x) to float.
//
// x86-64 builds hold SSE2, AVX2 and AVX-512 versions and use the widest the CPU
// supports, whatever -march is.  Results differ between versions in the last bits,
// because the sums are split over different numbers of lanes.
//
// fasterlog2 is from fastapprox (https://github.com/pmineiro/fastapprox),
// Copyright (C) 2011 Paul Mineiro, BSD-3-Clause.  libactionet does not ship fastapprox's
// files; its full notice is in vendor/notices/fastapprox.txt and must stay with this file.
#ifndef ACTIONET_HNSW_JENSEN_SHANNON_HPP
#define ACTIONET_HNSW_JENSEN_SHANNON_HPP
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hnswlib {

    // Values stored after the coordinates of a cell: A, and 1 for a cell without any mass
    // (all zeros), which has distance 1 to every cell.
    constexpr std::size_t kJsdExtraDims = 2;

    // sum t (bits(t) - B - 2^23) with t = p + q, for non-negative p and q.
    using JSDSum = float (*)(const float* p, const float* q, std::size_t n);

    struct JSDKernel {
        const char* level;
        JSDSum sum;
        DISTFUNC<float> distance;
    };

    constexpr std::uint32_t kJsdBias = 0x3f800000u + 0x00800000u;

    inline float jsd_term(float p, float q) {
        const float t = p + q;
        std::uint32_t bits;
        std::memcpy(&bits, &t, sizeof(bits));
        return t * static_cast<float>(static_cast<std::int32_t>(bits - kJsdBias));
    }

    inline float jsd_from_sum(const float* p, const float* q, std::size_t n, float sum) {
        constexpr float scale = 1.0f / 16777216.0f;  // 2^-24
        const float js = (p[n] + q[n] - sum) * scale;
        return std::sqrt((js > 0.0f ? js : 0.0f) + 0.5f * (p[n + 1] + q[n + 1]));
    }

    // hnswlib passes the query first and the stored candidate second.  The candidate is
    // usually not in the cache, and requesting all of it at once is much faster than
    // waiting for the hardware prefetcher.
    inline void jsd_prefetch(const float* candidate, std::size_t n) {
#if defined(__GNUC__) || defined(__clang__)
        for (std::size_t i = 0; i < n + kJsdExtraDims; i += 16) __builtin_prefetch(candidate + i);
#else
        (void)candidate;
        (void)n;
#endif
    }

// GCC gained __builtin_convertvector in version 9.
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)

// S += t (bits(t) - bias) for one vector of elements, starting at i + OFFSET.
// Subtract kJsdBias in unsigned 32-bit to avoid signed integer overflow UB on -0.0f.
#define ACTIONET_JSD_STEP(S, OFFSET)                                                    \
    std::memcpy(&t, p + i + (OFFSET), sizeof(V));                                       \
    std::memcpy(&u, q + i + (OFFSET), sizeof(V));                                       \
    t += u;                                                                             \
    S += t * __builtin_convertvector((I)((U)t - kJsdBias), V);

// A macro and not a template: each version has to be compiled for its own target from the
// start, since GCC splits vectors that the target lacks before it inlines.
#define ACTIONET_JSD_KERNEL(NAME, TARGET, BYTES)                                        \
    TARGET inline float NAME##_sum(const float* p, const float* q, std::size_t n) {     \
        typedef float V __attribute__((vector_size(BYTES)));                            \
        typedef std::int32_t I __attribute__((vector_size(BYTES)));                     \
        typedef std::uint32_t U __attribute__((vector_size(BYTES)));                    \
        constexpr std::size_t W = (BYTES) / sizeof(float);                              \
        V s0 = {}, s1 = {}, s2 = {}, s3 = {}, t, u;                                     \
        std::size_t i = 0;                                                              \
        for (; i + 4 * W <= n; i += 4 * W) {                                            \
            ACTIONET_JSD_STEP(s0, 0)                                                    \
            ACTIONET_JSD_STEP(s1, W)                                                    \
            ACTIONET_JSD_STEP(s2, 2 * W)                                                \
            ACTIONET_JSD_STEP(s3, 3 * W)                                                \
        }                                                                               \
        s0 = (s0 + s1) + (s2 + s3);                                                     \
        for (; i + W <= n; i += W) {                                                    \
            ACTIONET_JSD_STEP(s0, 0)                                                    \
        }                                                                               \
        float sum = 0.0f;                                                               \
        for (std::size_t w = 0; w < W; ++w) sum += s0[w];                               \
        for (; i < n; ++i) sum += jsd_term(p[i], q[i]);                                 \
        return sum;                                                                     \
    }                                                                                   \
    TARGET inline float NAME(const void* a, const void* b, const void* dim) {           \
        const float* p = static_cast<const float*>(a);                                  \
        const float* q = static_cast<const float*>(b);                                  \
        const std::size_t n = *static_cast<const std::size_t*>(dim);                    \
        jsd_prefetch(q, n);                                                             \
        return jsd_from_sum(p, q, n, NAME##_sum(p, q, n));                              \
    }

    ACTIONET_JSD_KERNEL(jsd_distance_128, , 16)
#if defined(__x86_64__)
    ACTIONET_JSD_KERNEL(jsd_distance_avx2, __attribute__((target("avx2,fma"))), 32)
    ACTIONET_JSD_KERNEL(jsd_distance_avx512, __attribute__((target("avx512f"))), 64)
#endif

#undef ACTIONET_JSD_KERNEL
#undef ACTIONET_JSD_STEP

    // The versions this CPU can run, the preferred one last.
    inline std::vector<JSDKernel> available_jsd_kernels() {
        std::vector<JSDKernel> kernels;
#if defined(__x86_64__)
        __builtin_cpu_init();
        kernels.push_back({"sse2", jsd_distance_128_sum, jsd_distance_128});
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
            kernels.push_back({"avx2", jsd_distance_avx2_sum, jsd_distance_avx2});
        }
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) {
            kernels.push_back({"avx512", jsd_distance_avx512_sum, jsd_distance_avx512});
        }
#elif defined(__ARM_NEON)
        kernels.push_back({"neon", jsd_distance_128_sum, jsd_distance_128});
#else
        kernels.push_back({"generic", jsd_distance_128_sum, jsd_distance_128});
#endif
        return kernels;
    }

#else

    inline float jsd_distance_plain_sum(const float* p, const float* q, std::size_t n) {
        float sum = 0.0f;
        #pragma omp simd reduction(+ : sum)
        for (std::size_t i = 0; i < n; ++i) sum += jsd_term(p[i], q[i]);
        return sum;
    }

    inline float jsd_distance_plain(const void* a, const void* b, const void* dim) {
        const float* p = static_cast<const float*>(a);
        const float* q = static_cast<const float*>(b);
        const std::size_t n = *static_cast<const std::size_t*>(dim);
        jsd_prefetch(q, n);
        return jsd_from_sum(p, q, n, jsd_distance_plain_sum(p, q, n));
    }

    inline std::vector<JSDKernel> available_jsd_kernels() {
        return {{"generic", jsd_distance_plain_sum, jsd_distance_plain}};
    }

#endif

    // Chosen once per process.
    inline const JSDKernel& jsd_kernel() {
        static const JSDKernel kernel = available_jsd_kernels().back();
        return kernel;
    }

    // Fills the two values after the n coordinates of a cell.  The coordinates must be
    // non-negative and sum to 1, or all be 0.  2 A(p) is the sum for the pair (p, p).
    inline void jsd_finish_row(float* row, std::size_t n, bool empty, const JSDKernel& kernel = jsd_kernel()) {
        row[n] = 0.5f * kernel.sum(row, row, n);
        row[n + 1] = empty ? 1.0f : 0.0f;
    }

    // Rows hold dim coordinates, the two values of jsd_finish_row, and padding up to
    // storage_dim.
    class JSDSpace : public SpaceInterface<float> {
        size_t data_size_;
        size_t dim_;

    public:
        JSDSpace(size_t dim, size_t storage_dim) : data_size_(storage_dim * sizeof(float)), dim_(dim) {}

        size_t get_data_size() { return data_size_; }

        DISTFUNC<float> get_dist_func() { return jsd_kernel().distance; }

        void* get_dist_func_param() { return &dim_; }

        ~JSDSpace() {}
    };
} // namespace hnswlib

#endif //ACTIONET_HNSW_JENSEN_SHANNON_HPP
