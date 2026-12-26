// The Jensen-Shannon distance of build_network: every SIMD version this CPU can run,
// against the same formula in double precision, the previous kernel (three logarithms
// per element, kept here) and the exact distance.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_jsd_distance

#include "hnswlib/hnswlib.h"
#include "_hnsw_jensen_shannon.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failed = 0;

void report(bool ok, const char* level, std::size_t dim, const char* what, double value) {
    if (!ok || dim == 355) std::printf("  %s  %-7s dim=%3zu  %s (%.2e)\n", ok ? "PASS" : "FAIL", level, dim, what, value);
    g_failed += !ok;
}

float fasterlog2(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return static_cast<float>(bits) * 1.1920928955078125e-7f - 126.94269504f;
}

// Squared distance of the previous kernel.
double previous_js(const float* p, const float* q, std::size_t n) {
    const auto xlog2x = [](float x) { return x > 0.0f ? x * fasterlog2(x) : 0.0f; };
    float singles = 0.0f, means = 0.0f, sum_p = 0.0f, sum_q = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        sum_p += p[i];
        sum_q += q[i];
        singles += xlog2x(p[i]) + xlog2x(q[i]);
        means += xlog2x(0.5f * (p[i] + q[i]));
    }
    return std::max(0.0f, 0.5f * singles - means) +
           0.5f * (std::max(0.0f, 1.0f - sum_p) + std::max(0.0f, 1.0f - sum_q));
}

// The formula both kernels approximate, in double precision.
double approximate_js(const float* p, const float* q, std::size_t n) {
    const auto xlog2x = [](double x) {
        const auto value = static_cast<float>(x);
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return x > 0.0 ? x * (static_cast<double>(bits) / 8388608.0 - 126.94269504) : 0.0;
    };
    double js = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        js += 0.5 * (xlog2x(p[i]) + xlog2x(q[i])) - xlog2x(0.5f * (p[i] + q[i]));
    }
    return std::max(js, 0.0);
}

double exact_js(const float* p, const float* q, std::size_t n) {
    double js = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double a = p[i], b = q[i], m = 0.5 * (a + b);
        if (a > 0) js += 0.5 * a * std::log2(a / m);
        if (b > 0) js += 0.5 * b * std::log2(b / m);
    }
    return js;
}

std::vector<float> random_cell(std::size_t dim, std::mt19937_64& gen, const hnswlib::JSDKernel& kernel) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    const float zeros = u(gen);
    std::vector<float> row(dim + hnswlib::kJsdExtraDims, 0.0f);
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float x = u(gen);
        row[i] = i > 0 && u(gen) < zeros ? 0.0f : x * x * x + 1e-6f;
        sum += row[i];
    }
    for (std::size_t i = 0; i < dim; ++i) row[i] *= 1.0f / sum;
    hnswlib::jsd_finish_row(row.data(), dim, false, kernel);
    return row;
}

} // namespace

int main() {
    for (const hnswlib::JSDKernel& kernel : hnswlib::available_jsd_kernels()) {
        for (const std::size_t dim : {1, 2, 3, 7, 8, 15, 16, 17, 30, 31, 63, 64, 65, 127, 129, 355, 1000}) {
            std::mt19937_64 gen(dim);
            const auto distance = [&](const std::vector<float>& p, const std::vector<float>& q) {
                return static_cast<double>(kernel.distance(p.data(), q.data(), &dim));
            };
            double rounding = 0.0, previous_rounding = 0.0, against_exact = 0.0, asymmetry = 0.0, self = 0.0;
            for (int pair = 0; pair < 2000; ++pair) {
                const std::vector<float> p = random_cell(dim, gen, kernel);
                const std::vector<float> q = random_cell(dim, gen, kernel);
                const double d = distance(p, q);
                const double js = approximate_js(p.data(), q.data(), dim);
                rounding = std::max(rounding, std::abs(d * d - js));
                previous_rounding = std::max(previous_rounding, std::abs(previous_js(p.data(), q.data(), dim) - js));
                against_exact = std::max(against_exact, std::abs(d * d - exact_js(p.data(), q.data(), dim)));
                asymmetry = std::max(asymmetry, std::abs(d - distance(q, p)));
                self = std::max(self, distance(p, p));
            }
            report(rounding < 4e-6, kernel.level, dim, "squared distance, rounding error", rounding);
            report(rounding <= previous_rounding, kernel.level, dim, "no more than the previous kernel's",
                   previous_rounding);
            // The error of fasterlog2 varies over a range of max(log2(1 + f) - f) = 0.0861.
            report(against_exact < 0.0861, kernel.level, dim, "squared distance, against the exact one", against_exact);
            report(asymmetry == 0.0, kernel.level, dim, "symmetric", asymmetry);
            report(self == 0.0, kernel.level, dim, "identical cells have distance 0", self);

            std::vector<float> empty(dim + hnswlib::kJsdExtraDims, 0.0f);
            hnswlib::jsd_finish_row(empty.data(), dim, true, kernel);
            const std::vector<float> p = random_cell(dim, gen, kernel);
            const double off = std::max(std::abs(distance(empty, p) - 1.0), std::abs(distance(empty, empty) - 1.0));
            report(off < 1e-6, kernel.level, dim, "an empty cell has distance 1 to any cell", off);
        }
    }
    std::printf("in use: %s; %d failed\n", hnswlib::jsd_kernel().level, g_failed);
    return g_failed == 0 ? 0 : 1;
}
