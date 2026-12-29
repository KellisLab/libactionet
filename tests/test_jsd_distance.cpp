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

// fasterlog2 of fastapprox (Copyright (C) 2011 Paul Mineiro, BSD-3-Clause; notice in
// vendor/notices/fastapprox.txt), as the previous kernel used it.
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

std::vector<float> random_coords(std::size_t dim, std::mt19937_64& gen) {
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
    return row;
}

std::vector<float> random_cell(std::size_t dim, std::mt19937_64& gen, const hnswlib::JSDKernel& kernel) {
    std::vector<float> row = random_coords(dim, gen);
    hnswlib::jsd_finish_row(row.data(), dim, false, kernel);
    return row;
}

double scalar_jsd_distance(const std::vector<float>& coords_p, const std::vector<float>& coords_q, std::size_t dim,
                           bool empty_p, bool empty_q) {
    const auto scalar_sum = [&](const float* a, const float* b) {
        double s = 0.0;
        for (std::size_t i = 0; i < dim; ++i) s += static_cast<double>(hnswlib::jsd_term(a[i], b[i]));
        return static_cast<float>(s);
    };
    std::vector<float> p = coords_p;
    std::vector<float> q = coords_q;
    p[dim] = 0.5f * scalar_sum(p.data(), p.data());
    p[dim + 1] = empty_p ? 1.0f : 0.0f;
    q[dim] = 0.5f * scalar_sum(q.data(), q.data());
    q[dim + 1] = empty_q ? 1.0f : 0.0f;
    return static_cast<double>(hnswlib::jsd_from_sum(p.data(), q.data(), dim, scalar_sum(p.data(), q.data())));
}

void report_edge(bool ok, const char* level, const char* what, double value = 0.0) {
    std::printf("  %s  %-7s %s (%.2e)\n", ok ? "PASS" : "FAIL", level, what, value);
    g_failed += !ok;
}

void test_edge_cases(const hnswlib::JSDKernel& kernel) {
    // dim == 0
    {
        const std::size_t dim = 0;
        std::vector<float> empty_a(hnswlib::kJsdExtraDims, 0.0f), empty_b(hnswlib::kJsdExtraDims, 0.0f);
        hnswlib::jsd_finish_row(empty_a.data(), dim, true, kernel);
        hnswlib::jsd_finish_row(empty_b.data(), dim, true, kernel);
        const float d_empty = kernel.distance(empty_a.data(), empty_b.data(), &dim);

        std::vector<float> non_empty_a(hnswlib::kJsdExtraDims, 0.0f), non_empty_b(hnswlib::kJsdExtraDims, 0.0f);
        hnswlib::jsd_finish_row(non_empty_a.data(), dim, false, kernel);
        hnswlib::jsd_finish_row(non_empty_b.data(), dim, false, kernel);
        const float d_zero = kernel.distance(non_empty_a.data(), non_empty_b.data(), &dim);
        const bool ok = std::isfinite(d_empty) && d_empty == 1.0f && std::isfinite(d_zero) && d_zero == 0.0f;
        report_edge(ok, kernel.level, "dim == 0", std::abs(d_empty - 1.0f) + std::abs(d_zero));
    }

    // One-hot vectors and disjoint supports (exact distance 1.0f)
    {
        bool ok = true;
        double max_err = 0.0;
        std::mt19937_64 gen(12345);
        for (const std::size_t dim : {2, 3, 7, 8, 16, 17, 32, 65, 129}) {
            const std::vector<std::size_t> picks = {0, 1, dim / 2, dim - 1};
            for (const std::size_t a : picks) {
                std::vector<float> ea(dim + hnswlib::kJsdExtraDims, 0.0f);
                ea[a] = 1.0f;
                hnswlib::jsd_finish_row(ea.data(), dim, false, kernel);
                const float d_self = kernel.distance(ea.data(), ea.data(), &dim);
                ok = ok && (d_self == 0.0f);
                max_err = std::max(max_err, static_cast<double>(std::abs(d_self)));

                for (const std::size_t b : picks) {
                    if (a == b) continue;
                    std::vector<float> eb(dim + hnswlib::kJsdExtraDims, 0.0f);
                    eb[b] = 1.0f;
                    hnswlib::jsd_finish_row(eb.data(), dim, false, kernel);
                    const float d = kernel.distance(ea.data(), eb.data(), &dim);
                    ok = ok && (d == 1.0f);
                    max_err = std::max(max_err, std::abs(static_cast<double>(d) - 1.0));
                }
            }

            if (dim >= 8) {
                // Power-of-two disjoint supports give exact distance 1.0f.
                std::vector<float> p(dim + hnswlib::kJsdExtraDims, 0.0f);
                std::vector<float> q(dim + hnswlib::kJsdExtraDims, 0.0f);
                for (std::size_t i = 0; i < 4; ++i) {
                    p[2 * i] = 0.25f;
                    q[2 * i + 1] = 0.25f;
                }
                hnswlib::jsd_finish_row(p.data(), dim, false, kernel);
                hnswlib::jsd_finish_row(q.data(), dim, false, kernel);
                const float d_exact = kernel.distance(p.data(), q.data(), &dim);
                ok = ok && (d_exact == 1.0f);
                max_err = std::max(max_err, std::abs(static_cast<double>(d_exact) - 1.0));
            }

            // Random disjoint supports (first half vs second half).
            std::uniform_real_distribution<float> u(0.1f, 1.0f);
            std::vector<float> p(dim + hnswlib::kJsdExtraDims, 0.0f);
            std::vector<float> q(dim + hnswlib::kJsdExtraDims, 0.0f);
            const std::size_t mid = dim / 2;
            float sp = 0.0f, sq = 0.0f;
            for (std::size_t i = 0; i < mid; ++i) { p[i] = u(gen); sp += p[i]; }
            for (std::size_t i = mid; i < dim; ++i) { q[i] = u(gen); sq += q[i]; }
            for (std::size_t i = 0; i < mid; ++i) p[i] /= sp;
            for (std::size_t i = mid; i < dim; ++i) q[i] /= sq;
            hnswlib::jsd_finish_row(p.data(), dim, false, kernel);
            hnswlib::jsd_finish_row(q.data(), dim, false, kernel);
            const float d_rand = kernel.distance(p.data(), q.data(), &dim);
            const double err = std::abs(static_cast<double>(d_rand) - 1.0);
            ok = ok && std::isfinite(d_rand) && err < 1e-5;
            max_err = std::max(max_err, err);
        }
        report_edge(ok, kernel.level, "one-hot and disjoint supports", max_err);
    }

    // Nearly identical vectors (tests clamping near 0 and no NaN from sqrt)
    {
        bool ok = true;
        double max_err = 0.0;
        for (const std::size_t dim : {2, 7, 16, 17, 65, 129}) {
            std::vector<float> p(dim + hnswlib::kJsdExtraDims, 0.0f);
            const float v = 1.0f / static_cast<float>(dim);
            for (std::size_t i = 0; i < dim; ++i) p[i] = v;
            hnswlib::jsd_finish_row(p.data(), dim, false, kernel);

            for (const float eps : {1e-6f, 1e-7f, 1e-8f}) {
                std::vector<float> q = p;
                q[0] += eps;
                q[dim - 1] -= eps;
                hnswlib::jsd_finish_row(q.data(), dim, false, kernel);
                const float d_pq = kernel.distance(p.data(), q.data(), &dim);
                const float d_qp = kernel.distance(q.data(), p.data(), &dim);
                const double js = approximate_js(p.data(), q.data(), dim);
                const double err = std::abs(static_cast<double>(d_pq) * static_cast<double>(d_pq) - js);
                ok = ok && std::isfinite(d_pq) && d_pq >= 0.0f && d_pq <= 1.0f && d_pq == d_qp && d_pq < 1e-2f &&
                     err < 4e-6;
                max_err = std::max(max_err, err);
            }
        }
        report_edge(ok, kernel.level, "nearly identical vectors", max_err);
    }

    // -0.0f inputs (verifies unsigned bias subtraction has no signed overflow UB)
    {
        bool ok = true;
        double max_diff = 0.0;
        const float t0 = hnswlib::jsd_term(-0.0f, -0.0f);
        const float t1 = hnswlib::jsd_term(-0.0f, 0.0f);
        ok = ok && std::isfinite(t0) && t0 == 0.0f && std::isfinite(t1) && t1 == 0.0f;

        for (const std::size_t dim : {1, 4, 8, 16, 17, 32, 64, 65, 129}) {
            std::vector<float> p_pos(dim + hnswlib::kJsdExtraDims, 0.0f);
            std::vector<float> q_pos(dim + hnswlib::kJsdExtraDims, 0.0f);
            p_pos[0] = 0.5f;
            p_pos[dim - 1] += 0.5f;
            q_pos[dim / 2] = 1.0f;

            std::vector<float> p_neg = p_pos;
            std::vector<float> q_neg = q_pos;
            for (std::size_t i = 0; i < dim; ++i) {
                if (p_neg[i] == 0.0f) p_neg[i] = -0.0f;
                if (q_neg[i] == 0.0f) q_neg[i] = -0.0f;
            }
            hnswlib::jsd_finish_row(p_pos.data(), dim, false, kernel);
            hnswlib::jsd_finish_row(q_pos.data(), dim, false, kernel);
            hnswlib::jsd_finish_row(p_neg.data(), dim, false, kernel);
            hnswlib::jsd_finish_row(q_neg.data(), dim, false, kernel);

            const float d_pos = kernel.distance(p_pos.data(), q_pos.data(), &dim);
            const float d_neg = kernel.distance(p_neg.data(), q_neg.data(), &dim);
            const float d_mix = kernel.distance(p_neg.data(), q_pos.data(), &dim);
            const float d_self = kernel.distance(p_neg.data(), p_neg.data(), &dim);
            ok = ok && std::isfinite(d_neg) && d_neg == d_pos && d_mix == d_pos && d_self == 0.0f;
            max_diff = std::max(max_diff, static_cast<double>(std::abs(d_neg - d_pos)));

            std::vector<float> all_neg(dim + hnswlib::kJsdExtraDims, -0.0f);
            hnswlib::jsd_finish_row(all_neg.data(), dim, true, kernel);
            const float d_empty_p = kernel.distance(all_neg.data(), p_neg.data(), &dim);
            const float d_empty_e = kernel.distance(all_neg.data(), all_neg.data(), &dim);
            const double off =
                std::max(std::abs(static_cast<double>(d_empty_p) - 1.0), std::abs(static_cast<double>(d_empty_e) - 1.0));
            ok = ok && std::isfinite(d_empty_p) && std::isfinite(d_empty_e) && off < 1e-6;
            max_diff = std::max(max_diff, off);
        }
        report_edge(ok, kernel.level, "-0.0f inputs", max_diff);
    }
}

void test_cross_kernel_agreement() {
    const std::vector<hnswlib::JSDKernel> kernels = hnswlib::available_jsd_kernels();
    bool ok = !kernels.empty();
    double max_sq_diff = 0.0;
    double max_d_diff = 0.0;
    for (const std::size_t dim : {0, 1, 2, 7, 8, 15, 16, 17, 31, 63, 64, 65, 129, 355}) {
        std::mt19937_64 gen(9000 + dim);
        const int n_pairs = dim == 0 ? 1 : 200;
        for (int pair = 0; pair < n_pairs; ++pair) {
            const bool empty = (dim == 0);
            const std::vector<float> cp = empty ? std::vector<float>(hnswlib::kJsdExtraDims, 0.0f) : random_coords(dim, gen);
            const std::vector<float> cq = empty ? std::vector<float>(hnswlib::kJsdExtraDims, 0.0f) : random_coords(dim, gen);
            const double d_scalar = scalar_jsd_distance(cp, cq, dim, empty, empty);

            double d_first = 0.0;
            for (std::size_t k = 0; k < kernels.size(); ++k) {
                std::vector<float> p = cp;
                std::vector<float> q = cq;
                hnswlib::jsd_finish_row(p.data(), dim, empty, kernels[k]);
                hnswlib::jsd_finish_row(q.data(), dim, empty, kernels[k]);
                const double dk = static_cast<double>(kernels[k].distance(p.data(), q.data(), &dim));
                if (k == 0) d_first = dk;
                const double sq_vs_first = std::abs(dk * dk - d_first * d_first);
                const double sq_vs_scalar = std::abs(dk * dk - d_scalar * d_scalar);
                const double d_vs_first = std::abs(dk - d_first);
                max_sq_diff = std::max(max_sq_diff, std::max(sq_vs_first, sq_vs_scalar));
                max_d_diff = std::max(max_d_diff, d_vs_first);
                ok = ok && std::isfinite(dk) && sq_vs_first < 4e-6 && sq_vs_scalar < 4e-6 && d_vs_first < 2e-3;
            }
        }
    }
    report_edge(ok, "all", "cross-kernel agreement (d^2 diff)", max_sq_diff);
    report_edge(ok && max_d_diff < 2e-3, "all", "cross-kernel agreement (d diff)", max_d_diff);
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
        test_edge_cases(kernel);
    }
    test_cross_kernel_agreement();
    std::printf("in use: %s; %d failed\n", hnswlib::jsd_kernel().level, g_failed);
    return g_failed == 0 ? 0 : 1;
}
