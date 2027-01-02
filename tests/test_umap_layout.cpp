// Tests of the UMAP / t-UMAP / LargeVis layout engine layoutUmap: the obligations U1-U18 of
// plans/core_cleanup/PL_umap_layout_spec.md (python repository), §16.1.
//
// Build with -DLIBACTIONET_BUILD_TESTS=ON. Run: ./test_umap_layout

#include "visualization/umap_layout.hpp"

#include "_umap_engine.hpp"
#include "_umap_gradients.hpp"
#include "_umap_optimizers.hpp"
#include "_umap_rng.hpp"
#include "umap_curve_fit.hpp"

#include "core/parallel.hpp"
#include "core/views_arma.hpp"
#include "utils_internal/utils_decomp.hpp"

#include "test_common.hpp"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using actionet::DenseView;
using actionet::DType;
using actionet::ExecutionPolicy;
using actionet::SparseFormat;
using actionet::SparseView;
using actionet::UmapLayoutParams;
using actionet::UmapMethod;
namespace ui = actionet::umap_internal;

constexpr UmapMethod kMethods[] = {UmapMethod::Umap, UmapMethod::Tumap, UmapMethod::LargeVis};

const char* name_of(UmapMethod m) {
    switch (m) {
        case UmapMethod::Umap: return "umap";
        case UmapMethod::Tumap: return "tumap";
        case UmapMethod::LargeVis: return "largevis";
    }
    return "?";
}

template <class F>
bool throws_invalid_argument(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

std::string hex(std::uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return buf;
}

bool close_rel(double x, double ref, double rtol) { return std::fabs(x - ref) <= rtol * std::fabs(ref); }

// Distance in units in the last place between two finite floats.
std::int64_t ulp_distance(float x, float y) {
    auto ordered = [](float v) {
        std::int32_t i;
        std::memcpy(&i, &v, sizeof(i));
        return i < 0 ? std::int64_t(std::numeric_limits<std::int32_t>::min()) - i : std::int64_t(i);
    };
    return std::llabs(ordered(x) - ordered(y));
}

ExecutionPolicy quiet(int threads = 1) {
    ExecutionPolicy pol;
    pol.n_threads = threads;
    pol.verbose = false;
    return pol;
}

UmapLayoutParams quiet_params() {
    UmapLayoutParams p;
    p.verbose = false;
    return p;
}

// ---- Graphs ----------------------------------------------------------------------------------

// A square CSR graph with float weights (zeros and self loops allowed).
struct Graph {
    std::int64_t n = 0;
    std::vector<std::int64_t> indptr{0};
    std::vector<std::int64_t> indices;
    std::vector<float> weights;

    std::int64_t nnz() const { return static_cast<std::int64_t>(indices.size()); }
};

// Rows given as sorted (column, weight) lists.
Graph from_rows(const std::vector<std::vector<std::pair<std::int64_t, float>>>& rows) {
    Graph g;
    g.n = static_cast<std::int64_t>(rows.size());
    for (const auto& row : rows) {
        for (const auto& [j, w] : row) {
            g.indices.push_back(j);
            g.weights.push_back(w);
        }
        g.indptr.push_back(g.nnz());
    }
    return g;
}

// The arrays of a graph in index type I and value type V, in CSR or in CSC (same matrix).
template <class I, class V>
struct Arrays {
    std::vector<I> indptr, indices;
    std::vector<V> values;
    std::int64_t n = 0;
    bool implicit = false;
    SparseFormat fmt = SparseFormat::CSR;

    SparseView view() const {
        return actionet::sparse_view<I, V>(fmt, n, n, static_cast<std::int64_t>(indices.size()), indptr.data(),
                                           indices.data(), implicit ? static_cast<const V*>(nullptr) : values.data(),
                                           true);
    }
};

template <class I, class V>
Arrays<I, V> csr_arrays(const Graph& g, bool implicit = false) {
    Arrays<I, V> a;
    a.n = g.n;
    a.implicit = implicit;
    for (const auto p : g.indptr) a.indptr.push_back(static_cast<I>(p));
    for (const auto j : g.indices) a.indices.push_back(static_cast<I>(j));
    for (const auto w : g.weights) a.values.push_back(static_cast<V>(w));
    return a;
}

template <class I, class V>
Arrays<I, V> csc_arrays(const Graph& g, bool implicit = false) {
    Arrays<I, V> a;
    a.n = g.n;
    a.implicit = implicit;
    a.fmt = SparseFormat::CSC;
    std::vector<std::int64_t> count(static_cast<std::size_t>(g.n) + 1, 0);
    for (const auto j : g.indices) ++count[static_cast<std::size_t>(j) + 1];
    std::partial_sum(count.begin(), count.end(), count.begin());
    a.indptr.assign(count.begin(), count.end());
    a.indices.resize(g.indices.size());
    a.values.resize(g.indices.size());
    std::vector<std::int64_t> next(count.begin(), count.end() - 1);
    for (std::int64_t i = 0; i < g.n; ++i) {
        for (std::int64_t p = g.indptr[i]; p < g.indptr[i + 1]; ++p) {
            const auto dst = static_cast<std::size_t>(next[static_cast<std::size_t>(g.indices[p])]++);
            a.indices[dst] = static_cast<I>(i);
            a.values[dst] = static_cast<V>(g.weights[p]);
        }
    }
    return a;
}

// A symmetric graph without self loops: each vertex picks `degree` random partners, with weights
// in (0.05, 1]; (i, j) and (j, i) get the same weight.
Graph random_symmetric_graph(std::int64_t n, int degree, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::int64_t> vertex(0, n - 1);
    std::uniform_real_distribution<float> weight(0.05f, 1.0f);
    std::vector<std::map<std::int64_t, float>> rows(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        for (int k = 0; k < degree; ++k) {
            const std::int64_t j = vertex(rng);
            if (j == i) continue;
            const float w = weight(rng);
            rows[i][j] = w;
            rows[j][i] = w;
        }
    }
    std::vector<std::vector<std::pair<std::int64_t, float>>> lists(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) lists[i].assign(rows[i].begin(), rows[i].end());
    return from_rows(lists);
}

arma::mat random_init(std::int64_t n, int cols, std::uint64_t seed, double scale = 3.0) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, scale);
    arma::mat X(static_cast<arma::uword>(n), static_cast<arma::uword>(cols));
    for (auto& x : X) x = normal(rng);
    return X;
}

DenseView writable_f(arma::mat& out) {
    return actionet::dense_view_f(out.memptr(), static_cast<std::int64_t>(out.n_rows),
                                  static_cast<std::int64_t>(out.n_cols));
}

// layoutUmap into a new n x d F-order matrix.
arma::mat run(const SparseView& G, const arma::mat& init, const UmapLayoutParams& p, const ExecutionPolicy& pol) {
    arma::mat out(static_cast<arma::uword>(G.rows), static_cast<arma::uword>(p.n_components), arma::fill::zeros);
    actionet::layoutUmap(G, actionet::view_of(init), writable_f(out), p, pol);
    return out;
}

// ---- U1: curve fit --------------------------------------------------------------------------

void test_u1_curve_fit() {
    struct Row {
        double spread, min_dist, a, b;
    };
    const Row ref[] = {
        {0.5, 0.001, 5.776289403, 0.7925144939},  {0.5, 0.01, 5.720232040, 0.8108760106},
        {0.5, 0.1, 5.069329278, 1.003010648},     {0.5, 0.5, 1.667715769, 1.929298937},
        {0.5, 1.0, 0.09567094608, 3.891458008},   {1.0, 0.001, 1.929072367, 0.7915037191},
        {1.0, 0.01, 1.895604893, 0.8006370414},   {1.0, 0.1, 1.576941905, 0.8950619386},
        {1.0, 0.5, 0.5830179846, 1.334189043},    {1.0, 1.0, 0.1149662837, 1.929295643},
        {2.0, 0.001, 0.6449713154, 0.7909983322}, {2.0, 0.01, 0.6353447874, 0.7955520809},
        {2.0, 0.1, 0.5446604888, 0.8420551026},   {2.0, 0.5, 0.2588746466, 1.057507392},
        {2.0, 1.0, 0.09171081330, 1.334188610},
    };
    bool ok = true;
    std::string details;
    for (const Row& r : ref) {
        const ui::CurveFit fit = ui::fit_curve(r.spread, r.min_dist);
        if (!close_rel(fit.a, r.a, 1e-3) || !close_rel(fit.b, r.b, 1e-3)) {
            ok = false;
            details += "(" + std::to_string(r.spread) + ", " + std::to_string(r.min_dist) + "): a = " +
                       std::to_string(fit.a) + ", b = " + std::to_string(fit.b) + "; ";
        }
    }
    const ui::CurveFit ul = ui::fit_curve(1.0, 0.1);
    ok = ok && close_rel(ul.a, 1.5769434606, 1e-3) && close_rel(ul.b, 0.8950608782, 1e-3);
    report(ok, "U1(1) the fit matches every reference row and umap-learn's value for (1, 0.1) at rtol 1e-3", details);

    bool exits = true;
    int worst = 0;
    for (int k = 0; k <= 40; ++k) {
        const double mu = 0.05 * k;
        const ui::CurveFit fit = ui::fit_curve(1.0, mu);
        worst = std::max(worst, fit.iterations);
        exits = exits && fit.exit != ui::CurveFitExit::MaxIter && fit.iterations <= 50;
    }
    report(exits, "U1(2) the fit exits by converged or no_decrease within 50 iterations for mu in [0, 2]",
           "most iterations: " + std::to_string(worst));

    const double mus[] = {0.0, 0.1, 0.5, 1.0, 1.5, 2.0};
    double worst_exact = 0.0, worst_other = 0.0;
    for (const double mu : mus) {
        const ui::CurveFit base = ui::fit_curve(1.0, mu);
        for (const double spread : {0.25, 0.5, 2.0, 4.0}) {
            const ui::CurveFit fit = ui::fit_curve(spread, mu * spread);
            const double a_back = fit.a * std::exp(2.0 * fit.b * std::log(spread));
            worst_exact = std::max({worst_exact, std::fabs(fit.b - base.b) / base.b, std::fabs(a_back - base.a) / base.a});
        }
        for (const double spread : {0.05, 0.3, 0.7, 1.7, 20.0}) {
            const ui::CurveFit fit = ui::fit_curve(spread, mu * spread);
            const double a_back = fit.a * std::exp(2.0 * fit.b * std::log(spread));
            worst_other = std::max({worst_other, std::fabs(fit.b - base.b) / base.b, std::fabs(a_back - base.a) / base.a});
        }
    }
    report(worst_exact <= 1e-12 && worst_other <= 1e-7,
           "U1(3) scale invariance: 1e-12 for power-of-two spreads, 1e-7 for others",
           "worst " + std::to_string(worst_exact) + " and " + std::to_string(worst_other));

    UmapLayoutParams p = quiet_params();
    p.spread = 1.0;
    p.min_dist = 2.5;
    const bool rejected = throws_invalid_argument([&] { actionet::resolveUmapLayout(p, 100); });
    p.a = 0.5;
    p.b = 1.5;
    bool given_ok = true;
    try {
        actionet::resolveUmapLayout(p, 100);
    } catch (...) {
        given_ok = false;
    }
    report(rejected && given_ok, "U1(4) min_dist > 2 spread raises when fitting, not with a and b given");
}

// ---- U2: terms ------------------------------------------------------------------------------

double potential_att(UmapMethod m, double a, double b, double s) {
    if (m == UmapMethod::Umap) return std::log1p(a * std::pow(s, b));
    return std::log1p(s);
}

double potential_rep(UmapMethod m, double a, double b, double gamma, double eps, double s) {
    if (m == UmapMethod::Umap) {
        const double p = a * std::pow(s, b);  // eps = 0 only
        return -gamma * std::log(p / (1.0 + p));
    }
    if (eps == 0.0) return -gamma * std::log(s / (1.0 + s));
    return gamma / (1.0 - eps) * std::log((1.0 + s) / (eps + s));
}

// The engine's unclipped term kappa(s) Delta against the central difference of -l(|y|^2).
bool term_matches_fd(const ui::TermConstants& k, bool attractive, double a, double b, double gamma, double eps,
                     int d, double s, std::mt19937_64& rng, std::string& details) {
    std::normal_distribution<double> normal;
    std::vector<double> dir(static_cast<std::size_t>(d));
    double norm = 0;
    for (auto& v : dir) {
        v = normal(rng);
        norm += v * v;
    }
    std::vector<float> delta(static_cast<std::size_t>(d));
    for (int c = 0; c < d; ++c) delta[c] = static_cast<float>(dir[c] / std::sqrt(norm) * std::sqrt(s));
    float s_f = 0.0f;
    for (int c = 0; c < d; ++c) s_f += delta[c] * delta[c];
    const float kappa = attractive ? ui::attraction_coefficient(s_f, k) : ui::repulsion_coefficient(s_f, k);

    const double h = 1e-4;
    double max_ref = 0.0, max_err = 0.0;
    for (int c = 0; c < d; ++c) {
        auto pot = [&](double shift) {
            double ss = 0.0;
            for (int cc = 0; cc < d; ++cc) {
                const double y = static_cast<double>(delta[cc]) + (cc == c ? shift : 0.0);
                ss += y * y;
            }
            return attractive ? potential_att(k.method, a, b, ss) : potential_rep(k.method, a, b, gamma, eps, ss);
        };
        const double ref = -(pot(h) - pot(-h)) / (2 * h);
        const double engine = static_cast<double>(kappa * delta[c]);
        max_ref = std::max(max_ref, std::fabs(ref));
        max_err = std::max(max_err, std::fabs(engine - ref));
    }
    const bool ok = max_err <= 1e-4 * max_ref;
    if (!ok) {
        details += std::string(name_of(k.method)) + (attractive ? " att" : " rep") + " s=" + std::to_string(s) +
                   " err " + std::to_string(max_err / max_ref) + "; ";
    }
    return ok;
}

void test_u2_terms() {
    std::mt19937_64 rng(2);
    const double ss[] = {0.01, 0.3, 1.0, 2.5, 10.0, 100.0};
    const std::pair<double, double> ab[] = {{1.929072367, 0.7915037191}, {0.1149662837, 1.929295643},
                                             {0.09567094608, 3.891458008}};
    bool fd_ok = true;
    std::string details;
    for (const UmapMethod m : kMethods) {
        for (const auto& [a, b] : ab) {
            if (m != UmapMethod::Umap && a != ab[0].first) continue;
            for (const double gamma : {1.0, 0.5}) {
                ui::TermConstants k = ui::make_term_constants(m, a, b, gamma);
                k.clip = std::numeric_limits<float>::infinity();
                const double af = m == UmapMethod::Umap ? static_cast<float>(a) : 1.0;
                const double bf = m == UmapMethod::Umap ? static_cast<float>(b) : 1.0;
                const double real_eps = k.pole;
                for (const int d : {2, 3}) {
                    for (const double s : ss) {
                        fd_ok &= term_matches_fd(k, true, af, bf, gamma, 0.0, d, s, rng, details);
                        ui::TermConstants k0 = k;
                        k0.pole = 0.0f;
                        fd_ok &= term_matches_fd(k0, false, af, bf, gamma, 0.0, d, s, rng, details);
                        if (m != UmapMethod::Umap) {
                            fd_ok &= term_matches_fd(k, false, af, bf, gamma, real_eps, d, s, rng, details);
                        }
                    }
                }
            }
        }
    }
    report(fd_ok, "U2(1) unclipped terms match central differences of their potentials (rtol 1e-4)", details);

    bool pole_ok = true;
    for (const UmapMethod m : kMethods) {
        const ui::TermConstants k = ui::make_term_constants(m, 0.58, 1.33, 0.7);
        ui::TermConstants k0 = k;
        k0.pole = 0.0f;
        for (const double s : ss) {
            const auto sf = static_cast<float>(s);
            const double lhs = static_cast<double>(ui::repulsion_coefficient(sf, k)) * (k.pole + sf) / sf;
            const double rhs = ui::repulsion_coefficient(sf, k0);
            pole_ok &= close_rel(lhs, rhs, 1e-6);
        }
    }
    report(pole_ok, "U2(2) kappa_rep(s; eps) (eps + s) / s equals kappa_rep(s; 0) to float precision");

    bool zero_ok = true;
    for (const UmapMethod m : kMethods) {
        const ui::TermConstants k = ui::make_term_constants(m, 1.93, 0.79, 1.0);
        const float y[3] = {0.5f, -1.0f, 2.0f};
        float g[3] = {0, 0, 0}, scratch[3];
        ui::add_attraction<UmapMethod::Umap, 3>(y, y, 3, k, 2.0f, g, scratch);
        ui::add_repulsion<UmapMethod::Umap, 3>(y, y, 3, k, g, scratch);
        ui::add_attraction<UmapMethod::Tumap, 0>(y, y, 3, k, 1.0f, g, scratch);
        ui::add_repulsion<UmapMethod::LargeVis, 0>(y, y, 3, k, g, scratch);
        zero_ok &= g[0] == 0.0f && g[1] == 0.0f && g[2] == 0.0f && !std::signbit(g[0]);
    }
    report(zero_ok, "U2(3) a term with s = 0 contributes nothing");

    const float inf = std::numeric_limits<float>::infinity();
    const bool clip_ok = ui::clip_component(std::nanf(""), 4.0f) == 0.0f && ui::clip_component(inf, 4.0f) == 4.0f &&
                         ui::clip_component(-inf, 4.0f) == -4.0f && ui::clip_component(3.0f, 4.0f) == 3.0f &&
                         ui::clip_component(-5.0f, 4.0f) == -4.0f && ui::clip_component(4.5f, 4.0f) == 4.0f;
    report(clip_ok, "U2(4) the clip maps NaN to 0 and +-infinity to +-4");

    // U2(5): the power Q = s^(b-1) (spec §5.5), against std::pow in double rounded to float. Exponents of
    // fitted b (0.79 .. 3.89) and of given b (1e-3 .. 16); squared distances of a layout, and floats over
    // the whole normal range.
    const double bs[] = {0.79, 0.8, 0.895, 1.0, 1.334, 1.929, 2.5, 3.891, 1e-3, 0.5, 6.0, 16.0};
    std::uniform_real_distribution<double> layout_s(std::log(1e-6), std::log(1e4));
    std::uniform_int_distribution<std::uint32_t> normal_bits(0x00800000u, 0x7f7fffffu);
    const float flt_min = std::numeric_limits<float>::min();
    bool power_ok = true;
    std::int64_t worst_ulp = 0;
    std::string power_details;
    for (const double b : bs) {
        const ui::TermConstants k = ui::make_term_constants(UmapMethod::Umap, 1.0, b, 1.0);
        const float e = static_cast<float>(b) - 1.0f;
        for (int t = 0; t < 40000; ++t) {
            float s;
            if (t % 2 == 0) {
                s = static_cast<float>(std::exp(layout_s(rng)));
            } else {
                const std::uint32_t bits = normal_bits(rng);
                std::memcpy(&s, &bits, sizeof(s));
            }
            const float q = ui::umap_power(s, k);
            const double ref = std::pow(static_cast<double>(s), static_cast<double>(e));
            const auto rounded = static_cast<float>(ref);
            bool ok;
            if (std::isinf(rounded)) {
                ok = std::isinf(q) && q > 0.0f;
            } else if (rounded < flt_min) {
                ok = std::fabs(static_cast<double>(q) - ref) <= std::ldexp(1.0, -149);  // below FLT_MIN
            } else {
                worst_ulp = std::max(worst_ulp, ulp_distance(q, rounded));
                ok = ulp_distance(q, rounded) <= 1;
            }
            if (!ok && power_details.size() < 400) {
                power_details += "b=" + std::to_string(b) + " s=" + std::to_string(s) + " q=" + std::to_string(q) +
                                 " ref=" + std::to_string(ref) + "; ";
            }
            power_ok &= ok;
        }
        // Exact points; zero, subnormal, infinite, NaN and negative s take std::pow's value.
        power_ok &= ui::umap_power(1.0f, k) == 1.0f;
        const float specials[] = {0.0f, -0.0f, 1e-40f, std::numeric_limits<float>::denorm_min(),
                                  std::numeric_limits<float>::infinity(), -2.0f, std::nanf("")};
        for (const float s : specials) {
            const float q = ui::umap_power(s, k), p = std::pow(s, e);
            power_ok &= (std::isnan(q) && std::isnan(p)) || q == p;
        }
    }
    const ui::TermConstants k0 = ui::make_term_constants(UmapMethod::Umap, 1.0, 1.0, 1.0);  // b = 1: e = 0
    for (const float s : {1e-30f, 0.37f, 1.0f, 5.5f, 3e30f}) power_ok &= ui::umap_power(s, k0) == 1.0f;
    report(power_ok,
           "U2(5) the power s^(b-1) is within 1 ulp of std::pow in double for b in [1e-3, 16], 1 at s = 1 or b = 1, "
           "and std::pow's value for zero, subnormal, infinite, NaN and negative s",
           power_details.empty() ? "largest distance " + std::to_string(worst_ulp) + " ulp" : power_details);
}

// ---- U3: finite differences through batch_gradient --------------------------------------------

// n points in d dimensions whose pairwise squared distances all lie in [0.25, 9].
std::vector<float> spread_points(int n, int d, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    std::vector<float> Y;
    while (static_cast<int>(Y.size()) < n * d) {
        std::vector<float> p(static_cast<std::size_t>(d));
        double r2 = 0;
        for (auto& x : p) {
            x = static_cast<float>(1.5 * unit(rng));
            r2 += static_cast<double>(x) * x;
        }
        if (r2 > 1.5 * 1.5) continue;
        bool far = true;
        for (std::size_t q = 0; q < Y.size(); q += static_cast<std::size_t>(d)) {
            double s = 0;
            for (int c = 0; c < d; ++c) s += (static_cast<double>(p[c]) - Y[q + c]) * (static_cast<double>(p[c]) - Y[q + c]);
            far = far && s >= 0.25 && s <= 9.0;
        }
        if (far) Y.insert(Y.end(), p.begin(), p.end());
    }
    return Y;
}

// A random graph on n vertices with `entries` stored entries off the diagonal (no duplicates).
Graph random_directed_graph(int n, int entries, bool symmetric, std::mt19937_64& rng) {
    std::uniform_int_distribution<int> vertex(0, n - 1);
    std::uniform_real_distribution<float> weight(0.3f, 1.0f);
    std::vector<std::map<std::int64_t, float>> rows(static_cast<std::size_t>(n));
    int stored = 0;
    while (stored < entries) {
        const int i = vertex(rng), j = vertex(rng);
        if (i == j || rows[i].count(j)) continue;
        const float w = weight(rng);
        rows[i][j] = w;
        ++stored;
        if (symmetric) {
            rows[j][i] = w;
            ++stored;
        }
    }
    std::vector<std::vector<std::pair<std::int64_t, float>>> lists(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) lists[i].assign(rows[i].begin(), rows[i].end());
    return from_rows(lists);
}

struct TermRef {
    bool attractive;
    std::int64_t partner;
};

// The terms of each row in epoch e, from a copy of the records before the epoch.
std::vector<std::vector<TermRef>> due_terms(const ui::PreparedEdges& E, const std::vector<ui::EdgeRecord>& before,
                                            const ui::EpochContext& ctx) {
    std::vector<std::vector<TermRef>> terms(static_cast<std::size_t>(E.n));
    for (std::int64_t i = 0; i < E.n; ++i) {
        for (std::uint64_t q = E.offsets[i]; q < E.offsets[i + 1]; ++q) {
            ui::EdgeRecord rec = before[q];
            if (!(rec.next_s <= ctx.time)) continue;
            const unsigned n_draws = ui::schedule_step(rec, ctx.time, ctx.rate);
            terms[i].push_back({true, rec.tail});
            for (unsigned sigma = 0; sigma < n_draws; ++sigma) {
                const std::uint32_t k = ui::bounded_draw(ui::draw64(ctx.key, ui::draw_counter(ctx.epoch, q, sigma)),
                                                         static_cast<std::uint32_t>(E.n));
                terms[i].push_back({false, k});
            }
        }
    }
    return terms;
}

void test_u3_batch_fd() {
    std::mt19937_64 rng(3);
    bool fde_ok = true, fds_ok = true;
    std::string fde_details, fds_details;
    int checked_rows = 0;
    const int n = 12;
    const int epoch = 7;
    for (const UmapMethod m : kMethods) {
        for (const int d : {2, 3}) {
            for (const bool real_eps : {false, true}) {
                if (real_eps && m == UmapMethod::Umap) continue;
                for (const bool symmetric : {false, true}) {
                    for (const float eta : {1.0f, 2.0f}) {
                        const Graph g = random_directed_graph(n, 40, symmetric, rng);
                        const auto arrays = csr_arrays<std::int32_t, float>(g);
                        const std::vector<float> Y = spread_points(n, d, rng);
                        const double a = 0.583, b = 1.334;
                        const double gamma = symmetric ? 0.0 : 0.8;
                        ui::EpochContext ctx;
                        ctx.rate = 3.0f;
                        ctx.key = ui::stream_key(11);
                        ctx.terms = ui::make_term_constants(m, a, b, gamma);
                        ctx.terms.clip = std::numeric_limits<float>::infinity();
                        if (!real_eps) ctx.terms.pole = 0.0f;
                        const double eps = ctx.terms.pole;
                        const double af = m == UmapMethod::Umap ? static_cast<float>(a) : 1.0;
                        const double bf = m == UmapMethod::Umap ? static_cast<float>(b) : 1.0;

                        ui::PreparedEdges E = ui::prepare_edges(arrays.view(), 50, 3.0, quiet());
                        std::vector<float> grad(static_cast<std::size_t>(n * d));
                        for (int e = 0; e < epoch; ++e) {
                            ctx.epoch = static_cast<std::uint64_t>(e);
                            ctx.time = static_cast<float>(e + 1);
                            ui::batch_gradient(E, Y.data(), d, ctx, eta, grad.data(), quiet());
                        }
                        ctx.epoch = epoch;
                        ctx.time = static_cast<float>(epoch + 1);
                        const std::vector<ui::EdgeRecord> before(E.edges.get(), E.edges.get() + E.m);
                        const auto terms = due_terms(E, before, ctx);
                        ui::batch_gradient(E, Y.data(), d, ctx, eta, grad.data(), quiet(3));

                        const double h = 1e-4;
                        for (int i = 0; i < n; ++i) {
                            if (terms[i].empty()) continue;
                            ++checked_rows;
                            for (int c = 0; c < d; ++c) {
                                // FD-E: the head argument of row i's terms moves, partners stay at Y.
                                auto J = [&](double shift) {
                                    double total = 0.0;
                                    for (const TermRef& t : terms[i]) {
                                        if (t.partner == i) continue;
                                        double s = 0.0;
                                        for (int cc = 0; cc < d; ++cc) {
                                            const double yi = Y[i * d + cc] + (cc == c ? shift : 0.0);
                                            const double diff = yi - Y[t.partner * d + cc];
                                            s += diff * diff;
                                        }
                                        total += t.attractive ? eta * potential_att(m, af, bf, s)
                                                              : potential_rep(m, af, bf, gamma, eps, s);
                                    }
                                    return total;
                                };
                                const double ref = -(J(h) - J(-h)) / (2 * h);
                                const double value = grad[i * d + c];
                                const double tol = 1e-4 * std::fabs(ref) + 1e-5 * static_cast<double>(terms[i].size());
                                if (std::fabs(value - ref) > tol) {
                                    fde_ok = false;
                                    fde_details = std::string(name_of(m)) + " row " + std::to_string(i) + ": " +
                                                  std::to_string(value) + " vs " + std::to_string(ref);
                                }
                                if (!symmetric) continue;
                                // FD-S: the undirected attraction, each due edge {i, j} once, both ends moving.
                                auto L = [&](double shift) {
                                    double total = 0.0;
                                    for (const TermRef& t : terms[i]) {
                                        if (!t.attractive) continue;
                                        double s = 0.0;
                                        for (int cc = 0; cc < d; ++cc) {
                                            const double yi = Y[i * d + cc] + (cc == c ? shift : 0.0);
                                            const double diff = yi - Y[t.partner * d + cc];
                                            s += diff * diff;
                                        }
                                        total += potential_att(m, af, bf, s);
                                    }
                                    return total;
                                };
                                const double ref_s = -eta * (L(h) - L(-h)) / (2 * h);
                                const double tol_s = 1e-4 * std::fabs(ref_s) + 1e-5 * static_cast<double>(terms[i].size());
                                if (std::fabs(value - ref_s) > tol_s) {
                                    fds_ok = false;
                                    fds_details = std::string(name_of(m)) + " row " + std::to_string(i) + ": " +
                                                  std::to_string(value) + " vs " + std::to_string(ref_s);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    report(fde_ok && checked_rows > 100, "U3 FD-E: batch_gradient is the negative gradient of J_e (eta 1 and 2)",
           fde_details + " rows checked: " + std::to_string(checked_rows));
    report(fds_ok, "U3 FD-S: on symmetric graphs it is eta times the gradient of the undirected attraction",
           fds_details);
}

// ---- U4: schedule -----------------------------------------------------------------------------

void test_u4_schedule() {
    {
        ui::EdgeRecord rec{0, 1.0f, 1.0f, 1.0f / 3.0f};
        int samples = 0;
        unsigned negatives = 0, first = 0;
        for (int e = 0; e < 10; ++e) {
            const auto t = static_cast<float>(e + 1);
            if (!(rec.next_s <= t)) continue;
            const unsigned k = ui::schedule_step(rec, t, 3.0f);
            if (samples == 0) first = k;
            ++samples;
            negatives += k;
        }
        report(samples == 10 && negatives == 28 && first == 1,
               "U4 T = 1, r = 3, N = 10: 10 samples and 28 negatives (1 at the first sample, then 3)",
               std::to_string(samples) + " samples, " + std::to_string(negatives) + " negatives");
    }
    std::mt19937_64 rng(4);
    const float rates[] = {0.25f, 0.5f, 1.0f, 3.0f, 5.0f, 7.3f, 100.0f};
    bool counts = true, times = true, totals = true, bound = true;
    std::string details;
    for (int trial = 0; trial < 20000; ++trial) {
        const int N = std::uniform_int_distribution<int>(1, 800)(rng);
        const auto T = static_cast<float>(std::uniform_real_distribution<double>(1.0, N)(rng));
        const float r = rates[trial % 7];
        ui::EdgeRecord rec{0, T, T, T / r};
        int samples = 0;
        double negatives = 0;
        float t_last = 0;
        for (int e = 0; e < N; ++e) {
            const auto t = static_cast<float>(e + 1);
            if (!(rec.next_s <= t)) continue;
            const unsigned k = ui::schedule_step(rec, t, r);
            ++samples;
            negatives += k;
            t_last = t;
            times &= std::fabs(t - std::ceil(static_cast<double>(samples) * T)) <= 1.0;
            bound &= k <= 2 * r + 2;
        }
        const double expected_samples = std::floor(static_cast<double>(N) / T);
        if (std::fabs(samples - expected_samples) > 1.0) {
            counts = false;
            details = "N " + std::to_string(N) + " T " + std::to_string(T);
        }
        const double neg_period = static_cast<double>(T / r);
        const double expected_neg = samples == 0 ? 0.0 : std::max(0.0, std::floor(t_last / neg_period) - 1.0);
        if (std::fabs(negatives - expected_neg) > 1.0) {
            totals = false;
            details = "negatives " + std::to_string(negatives) + " vs " + std::to_string(expected_neg);
        }
    }
    report(counts, "U4(1) every edge is sampled floor(N / T) times, within 1", details);
    report(times, "U4(2) the k-th sample falls within 1 of ceil(k T)");
    report(totals, "U4(3) negative totals are within 1 of max(0, floor(t_last / neg_period) - 1)", details);
    report(bound, "U4(4) at most 2 r + 2 negatives per sample");
}

// ---- U5: random numbers -----------------------------------------------------------------------

void test_u5_rng() {
    struct Vector {
        std::uint64_t seed, e, q, sigma, ctr, key, draw, high;
        std::uint32_t n, bounded;
    };
    const Vector table[] = {
        {0, 0, 0, 0, 0x0000000000000000ULL, 0xe220a8397b1dcdafULL, 0xa706dd2f4d197e6fULL, 0xa706dd2f, 10, 6},
        {0, 0, 0, 1, 0x0000000000000001ULL, 0xe220a8397b1dcdafULL, 0xb382a305f4414f5eULL, 0xb382a305, 10, 7},
        {0, 0, 1, 0, 0x0000000000000100ULL, 0xe220a8397b1dcdafULL, 0xe3606a48a21a7608ULL, 0xe3606a48, 10, 8},
        {0, 1, 0, 0, 0x0000100000000000ULL, 0xe220a8397b1dcdafULL, 0xa529d2b94c4a3984ULL, 0xa529d2b9, 10, 6},
        {1, 0, 0, 0, 0x0000000000000000ULL, 0x910a2dec89025cc1ULL, 0x5e41ab087439611eULL, 0x5e41ab08, 10, 3},
        {0, 499, 123456, 2, 0x001f300001e24002ULL, 0xe220a8397b1dcdafULL, 0x4004413b4ad7b589ULL, 0x4004413b, 200000,
         50012},
        {42, 7, 5, 3, 0x0000700000000503ULL, 0xbdd732262feb6e95ULL, 0x3e932412ce8911daULL, 0x3e932412, 25000, 6110},
        {18446744073709551615ULL, 199, 68719476735ULL, 255, 0x000c7fffffffffffULL, 0xe4d971771b652c20ULL,
         0x2bfca6067f7b802bULL, 0x2bfca606, 4294967295U, 737977861},
        {12345, 1048575, 987654321, 17, 0xfffff03ade68b111ULL, 0x22118258a9d111a0ULL, 0xd433e5594fc98951ULL,
         0xd433e559, 1000003, 828919},
        {0, 0, 0, 0, 0x0000000000000000ULL, 0xe220a8397b1dcdafULL, 0xa706dd2f4d197e6fULL, 0xa706dd2f, 1, 0},
        {7, 3, 11, 0, 0x0000300000000b00ULL, 0x63cbe1e459320dd7ULL, 0x5a9b400c15ad2d00ULL, 0x5a9b400c, 7, 2},
        {123456789, 250, 3000000000ULL, 4, 0x000fa0b2d05e0004ULL, 0x223c74d93deb7679ULL, 0x1d472682b1a2b5c5ULL,
         0x1d472682, 1150000, 131521},
    };
    bool vectors = true;
    std::string details;
    for (const Vector& v : table) {
        const std::uint64_t ctr = ui::draw_counter(v.e, v.q, v.sigma);
        const std::uint64_t key = ui::stream_key(v.seed);
        const std::uint64_t draw = ui::draw64(key, ctr);
        const std::uint32_t b = ui::bounded_draw(draw, v.n);
        if (ctr != v.ctr || key != v.key || draw != v.draw || (draw >> 32) != v.high || b != v.bounded) {
            vectors = false;
            details += "seed " + std::to_string(v.seed) + ": ctr " + hex(ctr) + " key " + hex(key) + " draw " +
                       hex(draw) + " bounded " + std::to_string(b) + "; ";
        }
    }
    report(vectors, "U5 every test vector of §10.3", details);

    // splitmix64.c: next() is x += gamma; return mix64(x).
    auto next = [](std::uint64_t& x) {
        x += ui::kSplitMixGamma;
        return ui::mix64(x);
    };
    bool equivalent = true;
    std::uint64_t x0 = 0;
    equivalent &= next(x0) == 0xe220a8397b1dcdafULL && next(x0) == 0x6e789e6aa1b965f4ULL &&
                  next(x0) == 0x06c45d188009454fULL && ui::mix64(0) == 0 && ui::mix64(1) == 0x5692161d100b05e5ULL;
    for (const std::uint64_t seed : {0ULL, 1ULL, 12345ULL, 18446744073709551615ULL}) {
        std::uint64_t x = seed;
        const std::uint64_t key = next(x);
        equivalent &= key == ui::stream_key(seed);
        std::uint64_t state = key;
        for (std::uint64_t c = 0; c < 50; ++c) equivalent &= next(state) == ui::draw64(key, c);
    }
    report(equivalent, "U5 K(seed) and draw64 equal the outputs of splitmix64.c");

    struct Chi {
        std::uint32_t n;
        double a, b, threshold;
    };
    const Chi chis[] = {{7, 4.8001, 2.5660, 38.26}, {10, 5.7805, 5.6129, 44.81}, {1000, 900.7740, 944.4360, 1226.05}};
    const std::int64_t draws = 1000000;
    const std::uint64_t key_a = ui::stream_key(0), key_b = ui::stream_key(1);
    bool chi_ok = true, in_range = true;
    double mean_a = 0, mean_b = 0;
    for (std::int64_t i = 0; i < draws; ++i) {
        mean_a += static_cast<double>(ui::draw64(key_a, ui::draw_counter(3, i, 0)) >> 32);
        mean_b += static_cast<double>(ui::draw64(key_b, ui::draw_counter(i / 256, 0, i % 256)) >> 32);
    }
    mean_a /= draws * 4294967296.0;
    mean_b /= draws * 4294967296.0;
    for (const Chi& c : chis) {
        std::vector<double> count_a(c.n, 0.0), count_b(c.n, 0.0);
        for (std::int64_t i = 0; i < draws; ++i) {
            const std::uint32_t ka = ui::bounded_draw(ui::draw64(key_a, ui::draw_counter(3, i, 0)), c.n);
            const std::uint32_t kb = ui::bounded_draw(ui::draw64(key_b, ui::draw_counter(i / 256, 0, i % 256)), c.n);
            in_range &= ka < c.n && kb < c.n;
            count_a[ka] += 1;
            count_b[kb] += 1;
        }
        const double expected = static_cast<double>(draws) / c.n;
        double chi_a = 0, chi_b = 0;
        for (std::uint32_t k = 0; k < c.n; ++k) {
            chi_a += (count_a[k] - expected) * (count_a[k] - expected) / expected;
            chi_b += (count_b[k] - expected) * (count_b[k] - expected) / expected;
        }
        chi_ok &= std::fabs(chi_a - c.a) <= 1e-3 && std::fabs(chi_b - c.b) <= 1e-3 && chi_a < c.threshold &&
                  chi_b < c.threshold;
    }
    chi_ok &= std::fabs(mean_a - 0.499421) <= 1e-6 && std::fabs(mean_b - 0.499855) <= 1e-6;
    bool ones = true;
    for (std::uint64_t c = 0; c < 1000; ++c) ones &= ui::bounded_draw(ui::draw64(key_a, c), 1) == 0;
    report(chi_ok, "U5 chi-squared statistics and means of the streams of §10.4");
    report(in_range && ones, "U5 bounded draws lie in [0, n); n = 1 gives 0");
}

// ---- U6: edge preparation -----------------------------------------------------------------------

struct ReferenceEdges {
    std::vector<std::uint64_t> offsets;
    std::vector<ui::EdgeRecord> edges;
};

// Serial, in double, straight from §4.
ReferenceEdges reference_edges(const Graph& g, bool implicit, int n_epochs, double rate) {
    ReferenceEdges ref;
    ref.offsets.assign(static_cast<std::size_t>(g.n) + 1, 0);
    auto weight = [&](std::int64_t p) { return implicit ? 1.0 : static_cast<double>(g.weights[p]); };
    double w_max = 0;
    for (std::int64_t i = 0; i < g.n; ++i) {
        for (std::int64_t p = g.indptr[i]; p < g.indptr[i + 1]; ++p) {
            if (weight(p) > 0 && g.indices[p] != i) w_max = std::max(w_max, weight(p));
        }
    }
    const auto r_f = static_cast<float>(rate);
    for (std::int64_t i = 0; i < g.n; ++i) {
        for (std::int64_t p = g.indptr[i]; p < g.indptr[i + 1]; ++p) {
            const double w = weight(p);
            if (!(w > 0 && g.indices[p] != i && w >= w_max / n_epochs)) continue;
            ui::EdgeRecord rec{};
            rec.tail = static_cast<std::uint32_t>(g.indices[p]);
            rec.period = static_cast<float>(w_max / w);
            rec.next_s = rec.period;
            rec.next_n = rec.period / r_f;
            ref.edges.push_back(rec);
        }
        ref.offsets[i + 1] = ref.edges.size();
    }
    return ref;
}

bool same_edges(const ui::PreparedEdges& E, const ReferenceEdges& ref) {
    return E.offsets == ref.offsets && E.m == ref.edges.size() &&
           (E.m == 0 || std::memcmp(E.edges.get(), ref.edges.data(), E.m * sizeof(ui::EdgeRecord)) == 0);
}

// Rows of all kinds: empty, fully pruned (tiny weights), self loops, explicit zeros.
Graph mixed_graph(std::int64_t n, std::mt19937_64& rng) {
    std::uniform_int_distribution<int> kind(0, 5);
    std::uniform_int_distribution<int> degree(1, 12);
    std::uniform_int_distribution<std::int64_t> vertex(0, n - 1);
    std::uniform_real_distribution<float> weight(0.05f, 1.0f);
    std::vector<std::vector<std::pair<std::int64_t, float>>> rows(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        const int k = kind(rng);
        if (k == 0) continue;  // empty row
        std::map<std::int64_t, float> row;
        for (int t = degree(rng); t > 0; --t) row[vertex(rng)] = weight(rng);
        if (k == 1) {
            for (auto& [j, w] : row) w *= 1e-3f;  // pruned with N = 50
        }
        if (k == 2) row[i] = weight(rng);  // self loop
        if (k == 3 && !row.empty()) row.begin()->second = 0.0f;  // explicit zero
        rows[i].assign(row.begin(), row.end());
    }
    return from_rows(rows);
}

template <class I, class V>
bool prepare_matches(const Graph& g, bool implicit, int n_epochs, double rate, const ReferenceEdges& ref, int threads) {
    const auto csr = csr_arrays<I, V>(g, implicit);
    const auto csc = csc_arrays<I, V>(g, implicit);
    const ui::PreparedEdges a = ui::prepare_edges(csr.view(), n_epochs, rate, quiet(threads));
    const ui::PreparedEdges b = ui::prepare_edges(csc.view(), n_epochs, rate, quiet(threads));
    return same_edges(a, ref) && same_edges(b, ref);
}

void test_u6_prepare() {
    std::mt19937_64 rng(6);
    bool ok = true;
    int graphs = 0;
    std::uint64_t kept = 0, stored = 0;
    for (int trial = 0; trial < 12; ++trial) {
        const std::int64_t n = trial < 4 ? 7 + trial : 700 + 97 * trial;
        const Graph g = mixed_graph(n, rng);
        for (const bool implicit : {false, true}) {
            for (const int n_epochs : {50, 500}) {
                const double rate = trial % 2 ? 3.0 : 7.3;
                const ReferenceEdges ref = reference_edges(g, implicit, n_epochs, rate);
                kept += ref.edges.size();
                stored += static_cast<std::uint64_t>(g.nnz());
                const int threads = 1 + trial % 4;
                ok &= prepare_matches<std::int32_t, float>(g, implicit, n_epochs, rate, ref, threads);
                ok &= prepare_matches<std::int32_t, double>(g, implicit, n_epochs, rate, ref, threads);
                ok &= prepare_matches<std::int64_t, float>(g, implicit, n_epochs, rate, ref, threads);
                ok &= prepare_matches<std::int64_t, double>(g, implicit, n_epochs, rate, ref, threads);
                ok &= prepare_matches<unsigned long long, float>(g, implicit, n_epochs, rate, ref, threads);
                ok &= prepare_matches<unsigned long long, double>(g, implicit, n_epochs, rate, ref, threads);
                ++graphs;
            }
        }
    }
    report(ok && kept > 0 && kept < stored,
           "U6 edge preparation equals the brute-force reference (CSR and CSC; int32, int64, uint64; float32, "
           "float64, implicit ones)",
           std::to_string(graphs) + " graphs, " + std::to_string(kept) + " of " + std::to_string(stored) + " kept");

    // Errors, through layoutUmap.
    const Graph base = from_rows({{{1, 1.0f}, {2, 0.5f}}, {{0, 1.0f}}, {{0, 0.5f}}});
    const arma::mat init = random_init(3, 2, 1);
    auto fails_with = [&](auto arrays) {
        arma::mat out(3, 2, arma::fill::value(7.0));
        const arma::mat before = out;
        const bool thrown = throws_invalid_argument(
            [&] { actionet::layoutUmap(arrays.view(), actionet::view_of(init), writable_f(out), quiet_params(), quiet(2)); });
        return thrown && bitwise(out, before);
    };
    bool errors = true;
    for (const float bad : {-1.0f, std::nanf(""), std::numeric_limits<float>::infinity()}) {
        auto csr = csr_arrays<std::int32_t, float>(base);
        csr.values[1] = bad;
        auto csc = csc_arrays<std::int32_t, float>(base);
        csc.values[1] = bad;
        errors &= fails_with(csr) && fails_with(csc);
    }
    {
        auto csr = csr_arrays<std::int32_t, double>(base);
        csr.indices[1] = 3;
        auto neg = csr_arrays<std::int64_t, double>(base);
        neg.indices[0] = -1;
        auto csc = csc_arrays<std::int64_t, double>(base);
        csc.indices[2] = 5;
        auto csc_neg = csc_arrays<std::int32_t, float>(base);
        csc_neg.indices[0] = -2;
        auto u64 = csr_arrays<unsigned long long, float>(base);
        u64.indices[3] = 3;
        errors &= fails_with(csr) && fails_with(neg) && fails_with(csc) && fails_with(csc_neg) && fails_with(u64);
    }
    {
        auto end = csr_arrays<std::int32_t, float>(base);
        end.indptr[3] = 3;
        auto start = csr_arrays<std::int32_t, float>(base);
        start.indptr[0] = 1;
        auto decreasing = csr_arrays<std::int64_t, float>(base);
        decreasing.indptr[2] = 1;
        auto csc = csc_arrays<std::int32_t, float>(base);
        csc.indptr[1] = 4;
        errors &= fails_with(end) && fails_with(start) && fails_with(decreasing) && fails_with(csc);
    }
    report(errors, "U6 negative, NaN and infinite weights, out-of-range indices and bad indptr raise invalid_argument");
}

// ---- U7: determinism ----------------------------------------------------------------------------

void test_u7_determinism() {
    // n d >= 4 x 16384 for d = 2 and 3, so that pass B runs several of its fixed blocks, the last one partial.
    const Graph g = random_symmetric_graph(33000, 8, 7);
    const auto csr = csr_arrays<std::int32_t, float>(g);
    const auto csr64 = csr_arrays<std::int32_t, double>(g);
    const auto csc = csc_arrays<std::int64_t, float>(g);
    const arma::mat init = random_init(g.n, 3, 7);
    bool batch_ok = true;
    std::string details;
    for (const UmapMethod m : kMethods) {
        for (const int d : {2, 3}) {
            UmapLayoutParams p = quiet_params();
            p.method = m;
            p.n_components = d;
            p.n_epochs = 20;
            p.seed = 5;
            const arma::mat ref = run(csr.view(), init, p, quiet(1));
            bool same = ref.is_finite();
            for (const int threads : {2, 4, 8}) same &= bitwise(ref, run(csr.view(), init, p, quiet(threads)));
            same &= bitwise(ref, run(csc.view(), init, p, quiet(4)));
            same &= bitwise(ref, run(csr64.view(), init, p, quiet(8)));
            if (!same) details += std::string(name_of(m)) + " " + std::to_string(d) + "D; ";
            batch_ok &= same;
        }
    }
    report(batch_ok && g.n * 2 >= 4 * 16384 && (g.n * 2) % 16384 != 0 && (g.n * 3) % 16384 != 0,
           "U7 batch output is bitwise equal at 1, 2, 4 and 8 threads, for CSR and CSC, float32 and float64 "
           "(n d >= 4 x 16384: several pass-B blocks, the last one partial)",
           details);

    bool grad_ok = true;
    for (const UmapMethod m : kMethods) {
        std::vector<std::vector<float>> grads;
        for (const int threads : {1, 2, 4, 8}) {
            ui::PreparedEdges E = ui::prepare_edges(csr.view(), 30, 3.0, quiet(threads));
            std::vector<float> Y(static_cast<std::size_t>(g.n) * 2);
            for (std::int64_t i = 0; i < g.n; ++i) {
                Y[2 * i] = static_cast<float>(init(i, 0));
                Y[2 * i + 1] = static_cast<float>(init(i, 1));
            }
            ui::EpochContext ctx;
            ctx.key = ui::stream_key(9);
            ctx.terms = ui::make_term_constants(m, 0.58, 1.33, 1.0);
            std::vector<float> grad(Y.size());
            std::vector<float> all;
            for (int e = 0; e < 5; ++e) {
                ctx.epoch = e;
                ctx.time = static_cast<float>(e + 1);
                ui::batch_gradient(E, Y.data(), 2, ctx, 2.0f, grad.data(), quiet(threads));
                all.insert(all.end(), grad.begin(), grad.end());
            }
            grads.push_back(all);
        }
        for (const auto& gr : grads) grad_ok &= std::memcmp(gr.data(), grads[0].data(), gr.size() * sizeof(float)) == 0;
    }
    report(grad_ok, "U7 batch_gradient is bitwise equal at 1, 2, 4 and 8 threads");

    bool inplace_ok = true;
    for (const UmapMethod m : kMethods) {
        UmapLayoutParams p = quiet_params();
        p.method = m;
        p.batch = false;
        p.n_epochs = 20;
        ExecutionPolicy pol = quiet(1);
        pol.deterministic = true;
        const arma::mat ref = run(csr.view(), init, p, pol);
        for (const int threads : {2, 4, 8}) {
            pol.n_threads = threads;
            inplace_ok &= bitwise(ref, run(csr.view(), init, p, pol));
        }
        inplace_ok &= bitwise(ref, run(csr.view(), init, p, quiet(1)));
    }
    report(inplace_ok, "U7 in-place output with deterministic = true is bitwise equal across n_threads");
}

// ---- U8: cancellation ---------------------------------------------------------------------------

void test_u8_cancellation() {
    const Graph g = random_symmetric_graph(20000, 8, 8);
    const auto csr = csr_arrays<std::int32_t, float>(g);
    const arma::mat init = random_init(g.n, 2, 8);

    {
        actionet::CancellationToken token;
        token.request();
        ExecutionPolicy pol = quiet(4);
        pol.cancel = &token;
        arma::mat out(static_cast<arma::uword>(g.n), 2, arma::fill::value(-3.0));
        const arma::mat before = out;
        bool cancelled = false;
        try {
            actionet::layoutUmap(csr.view(), actionet::view_of(init), writable_f(out), quiet_params(), pol);
        } catch (const actionet::Cancelled&) {
            cancelled = true;
        }
        report(cancelled && bitwise(out, before), "U8(1) a pre-cancelled token throws Cancelled and leaves out unchanged");
    }

    UmapLayoutParams p = quiet_params();
    p.n_epochs = 20;
    const auto t0 = std::chrono::steady_clock::now();
    const arma::mat reference = run(csr.view(), init, p, quiet(4));
    const double run_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double epoch_time = run_time / p.n_epochs;

    {
        UmapLayoutParams long_run = p;
        long_run.n_epochs = 65536;
        actionet::CancellationToken token;
        ExecutionPolicy pol = quiet(4);
        pol.cancel = &token;
        std::atomic<double> requested_at{0.0};
        const auto start = std::chrono::steady_clock::now();
        std::thread canceller([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            requested_at = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            token.request();
        });
        arma::mat out(static_cast<arma::uword>(g.n), 2, arma::fill::zeros);
        bool cancelled = false;
        try {
            actionet::layoutUmap(csr.view(), actionet::view_of(init), writable_f(out), long_run, pol);
        } catch (const actionet::Cancelled&) {
            cancelled = true;
        }
        const double latency = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() - requested_at;
        canceller.join();
        const std::string details = "latency " + std::to_string(latency) + " s, epoch " + std::to_string(epoch_time) + " s";
        report(cancelled && latency <= epoch_time + 0.1,
               "U8(2) a request from another thread stops a long run within one epoch plus 100 ms", details);
        std::fprintf(stderr, "        %s\n", details.c_str());
    }

    {
        bool never_partial = true;
        int completed = 0, cancelled_runs = 0;
        for (int k = 0; k < 16; ++k) {
            const double delay = run_time * (0.6 + 0.05 * k);
            actionet::CancellationToken token;
            ExecutionPolicy pol = quiet(4);
            pol.cancel = &token;
            arma::mat out(static_cast<arma::uword>(g.n), 2, arma::fill::value(-9.0));
            const arma::mat before = out;
            std::thread canceller([&] {
                std::this_thread::sleep_for(std::chrono::duration<double>(delay));
                token.request();
            });
            bool cancelled = false;
            try {
                actionet::layoutUmap(csr.view(), actionet::view_of(init), writable_f(out), p, pol);
            } catch (const actionet::Cancelled&) {
                cancelled = true;
            }
            canceller.join();
            if (cancelled) {
                ++cancelled_runs;
                never_partial &= bitwise(out, before);
            } else {
                ++completed;
                never_partial &= bitwise(out, reference);
            }
        }
        const std::string details = std::to_string(cancelled_runs) + " cancelled, " + std::to_string(completed) + " completed";
        report(never_partial, "U8(3) a request near the end leaves out unchanged or complete, never partial", details);
        std::fprintf(stderr, "        %s\n", details.c_str());
    }

    {
        Graph bad = g;
        bad.indices[bad.indptr[g.n / 2]] = g.n + 5;
        const auto arrays = csr_arrays<std::int64_t, float>(bad);
        arma::mat out(static_cast<arma::uword>(g.n), 2, arma::fill::value(1.5));
        const arma::mat before = out;
        const bool thrown = throws_invalid_argument(
            [&] { actionet::layoutUmap(arrays.view(), actionet::view_of(init), writable_f(out), p, quiet(8)); });
        report(thrown && bitwise(out, before),
               "U8(4) an exception in a parallel body (an index out of range) surfaces as invalid_argument");
    }
}

// ---- U9: 64-bit offsets and counters ----------------------------------------------------------

void test_u9_offsets() {
    const std::uint64_t big = (std::uint64_t(1) << 31) + 5;
    std::vector<std::uint64_t> offsets = {0, big, big, big};
    ui::counts_to_offsets(offsets.data(), 3);
    const bool sums = offsets[1] == big && offsets[2] == 2 * big && offsets[3] == 3 * big && offsets[3] > (1ULL << 32);
    const bool counters = ui::draw_counter(250, 3000000000ULL, 4) == 0x000fa0b2d05e0004ULL &&
                          ui::draw_counter(199, 68719476735ULL, 255) == 0x000c7fffffffffffULL;
    report(sums && counters, "U9 offsets of rows summing above 2^32 are exact; counters with q >= 2^32 pack as in §10.3");
}

// ---- U10: validation ------------------------------------------------------------------------------

void test_u10_validation() {
    const Graph g = from_rows({{{1, 1.0f}, {2, 0.5f}}, {{0, 1.0f}, {2, 0.25f}}, {{0, 0.5f}, {1, 0.25f}}});
    const auto csr = csr_arrays<std::int32_t, float>(g);
    const SparseView G = csr.view();
    arma::mat init = random_init(3, 3, 10);

    auto rejected = [&](const UmapLayoutParams& p, const ExecutionPolicy& pol) {
        arma::mat out(3, static_cast<arma::uword>(std::max(p.n_components, 1)), arma::fill::value(4.0));
        if (p.n_components < 1) out.set_size(3, 0);
        const arma::mat before = out;
        const bool thrown = throws_invalid_argument(
            [&] { actionet::layoutUmap(G, actionet::view_of(init), writable_f(out), p, pol); });
        return thrown && bitwise(out, before);
    };
    std::vector<std::pair<std::string, std::function<void(UmapLayoutParams&)>>> cases = {
        {"method cast", [](auto& p) { p.method = static_cast<UmapMethod>(3); }},
        {"n_components 0", [](auto& p) { p.n_components = 0; }},
        {"spread 0", [](auto& p) { p.spread = 0; }},
        {"spread 1e-4", [](auto& p) { p.spread = 1e-4; }},
        {"spread 1e4", [](auto& p) { p.spread = 1e4; }},
        {"spread nan", [](auto& p) { p.spread = std::nan(""); }},
        {"min_dist -1", [](auto& p) { p.min_dist = -1; }},
        {"min_dist inf", [](auto& p) { p.min_dist = HUGE_VAL; p.a = 1; p.b = 1; }},
        {"min_dist nan", [](auto& p) { p.min_dist = std::nan(""); }},
        {"a only", [](auto& p) { p.a = 1; }},
        {"b only", [](auto& p) { p.b = 1; }},
        {"a negative", [](auto& p) { p.a = -1; p.b = 1; }},
        {"a 1e-31", [](auto& p) { p.a = 1e-31; p.b = 1; }},
        {"a 1e31", [](auto& p) { p.a = 1e31; p.b = 1; }},
        {"b 1e-4", [](auto& p) { p.a = 1; p.b = 1e-4; }},
        {"b 17", [](auto& p) { p.a = 1; p.b = 17; }},
        {"a nan", [](auto& p) { p.a = std::nan(""); p.b = 1; }},
        {"b inf", [](auto& p) { p.a = 1; p.b = HUGE_VAL; }},
        {"tumap a only", [](auto& p) { p.method = UmapMethod::Tumap; p.a = 2; }},
        {"min_dist > 2 spread", [](auto& p) { p.min_dist = 2.5; }},
        {"n_epochs -1", [](auto& p) { p.n_epochs = -1; }},
        {"n_epochs 65537", [](auto& p) { p.n_epochs = 65537; }},
        {"learning_rate 0", [](auto& p) { p.learning_rate = 0; }},
        {"learning_rate -1", [](auto& p) { p.learning_rate = -1; }},
        {"learning_rate 1.1e6", [](auto& p) { p.learning_rate = 1.1e6; }},
        {"learning_rate nan", [](auto& p) { p.learning_rate = std::nan(""); }},
        {"repulsion -1", [](auto& p) { p.repulsion_strength = -1; }},
        {"repulsion 1e-31", [](auto& p) { p.repulsion_strength = 1e-31; }},
        {"repulsion 1.1e6", [](auto& p) { p.repulsion_strength = 1.1e6; }},
        {"repulsion nan", [](auto& p) { p.repulsion_strength = std::nan(""); }},
        {"rate 0", [](auto& p) { p.negative_sample_rate = 0; }},
        {"rate 1e-7", [](auto& p) { p.negative_sample_rate = 1e-7; }},
        {"rate 101", [](auto& p) { p.negative_sample_rate = 101; }},
        {"rate inf", [](auto& p) { p.negative_sample_rate = HUGE_VAL; }},
        {"alpha 0", [](auto& p) { p.alpha = 0; }},
        {"alpha 1.1e6", [](auto& p) { p.alpha = 1.1e6; }},
        {"alpha nan", [](auto& p) { p.alpha = std::nan(""); }},
        {"alpha -inf", [](auto& p) { p.alpha = -HUGE_VAL; }},
        {"beta1 1", [](auto& p) { p.beta1 = 1; }},
        {"beta1 -0.1", [](auto& p) { p.beta1 = -0.1; }},
        {"beta2 1", [](auto& p) { p.beta2 = 1; }},
        {"beta2 nan", [](auto& p) { p.beta2 = std::nan(""); }},
        {"eps FLT_MIN / 2", [](auto& p) { p.eps = std::numeric_limits<float>::min() / 2.0; }},
        {"eps 0", [](auto& p) { p.eps = 0; }},
        {"eps 1.5", [](auto& p) { p.eps = 1.5; }},
        {"attraction scale 0", [](auto& p) { p.batch_attraction_scale = 0; }},
        {"attraction scale 1.1e6", [](auto& p) { p.batch_attraction_scale = 1.1e6; }},
        {"attraction scale nan", [](auto& p) { p.batch_attraction_scale = std::nan(""); }},
    };
    bool params_ok = true;
    std::string failed;
    for (auto& [label, set] : cases) {
        UmapLayoutParams p = quiet_params();
        p.n_epochs = 5;
        set(p);
        if (!rejected(p, quiet())) {
            params_ok = false;
            failed += label + "; ";
        }
    }
    report(params_ok, "U10 every invalid parameter raises invalid_argument and leaves out unchanged", failed);

    bool valid_ok = true;
    {
        std::vector<std::function<void(UmapLayoutParams&)>> valid = {
            [](auto& p) { p.repulsion_strength = 0; },
            [](auto& p) { p.repulsion_strength = 1e-30; },
            [](auto& p) { p.method = UmapMethod::Tumap; p.min_dist = 2.5; },
            [](auto& p) { p.alpha = -1e300; },
            [](auto& p) { p.alpha = 1e6; p.learning_rate = 1e6; },
            [](auto& p) { p.alpha = 1e6; p.learning_rate = 1e6; p.batch = false; },
            [](auto& p) { p.eps = std::numeric_limits<float>::min(); p.beta1 = 0; p.beta2 = 0; },
            [](auto& p) { p.negative_sample_rate = 1e-6; },
            [](auto& p) { p.negative_sample_rate = 100; },
            [](auto& p) { p.a = 1e-30; p.b = 16; },
            [](auto& p) { p.spread = 1e-3; p.min_dist = 0; },
            [](auto& p) { p.spread = 1e3; p.min_dist = 2e3; },
        };
        for (auto& set : valid) {
            UmapLayoutParams p = quiet_params();
            p.n_epochs = 5;
            set(p);
            try {
                run(G, init, p, quiet());
            } catch (const std::exception&) {
                valid_ok = false;
            }
        }
    }
    report(valid_ok, "U10 the boundary values of the ranges are accepted");

    const UmapLayoutParams p0 = [] {
        UmapLayoutParams p = quiet_params();
        p.n_epochs = 5;
        return p;
    }();
    auto out_rejected = [&](DenseView out_view, const DenseView& init_view, const SparseView& graph,
                            const ExecutionPolicy& pol) {
        return throws_invalid_argument([&] { actionet::layoutUmap(graph, init_view, out_view, p0, pol); });
    };
    bool inputs_ok = true;
    std::string input_failed;
    auto expect = [&](bool ok, const char* label) {
        if (!ok) input_failed += std::string(label) + "; ";
        inputs_ok &= ok;
    };
    arma::mat out(3, 2, arma::fill::value(2.0));
    const arma::mat before = out;
    {
        ExecutionPolicy cuda = quiet();
        cuda.backend = static_cast<actionet::Backend>(1);
        expect(out_rejected(writable_f(out), actionet::view_of(init), G, cuda), "backend");
    }
    {
        const Graph rect = from_rows({{{1, 1.0f}}, {{0, 1.0f}}, {{0, 1.0f}}});
        auto arrays = csr_arrays<std::int32_t, float>(rect);
        SparseView v = arrays.view();
        v.cols = 4;
        expect(out_rejected(writable_f(out), actionet::view_of(init), v, quiet()), "non-square");
        SparseView mixed = G;
        mixed.index_t = DType::I64;
        expect(out_rejected(writable_f(out), actionet::view_of(init), mixed, quiet()), "mixed index dtypes");
        SparseView ints = G;
        ints.value_t = DType::I32;
        expect(out_rejected(writable_f(out), actionet::view_of(init), ints, quiet()), "integer values");
    }
    {
        const arma::mat short_init = random_init(2, 3, 1);
        expect(out_rejected(writable_f(out), actionet::view_of(short_init), G, quiet()), "init rows");
        const arma::mat narrow = random_init(3, 1, 1);
        expect(out_rejected(writable_f(out), actionet::view_of(narrow), G, quiet()), "init columns");
        std::vector<std::int32_t> ints(9, 1);
        expect(out_rejected(writable_f(out), actionet::dense_view_f(ints.data(), 3, 3), G, quiet()), "init dtype");
    }
    {
        std::vector<float> f32(6);
        expect(out_rejected(actionet::dense_view_f(f32.data(), 3, 2), actionet::view_of(init), G, quiet()), "out dtype");
        const arma::mat& const_out = out;
        expect(out_rejected(actionet::dense_view_f(const_out.memptr(), 3, 2), actionet::view_of(init), G, quiet()),
               "out read-only");
        arma::mat wide(3, 3);
        expect(out_rejected(writable_f(wide), actionet::view_of(init), G, quiet()), "out columns");
        arma::mat tall(4, 2);
        expect(out_rejected(writable_f(tall), actionet::view_of(init), G, quiet()), "out rows");
        std::vector<double> buf(64, 0.0);
        expect(out_rejected(actionet::dense_view(buf.data(), 3, 2, 0, 1), actionet::view_of(init), G, quiet()),
               "out rs = 0");
        expect(out_rejected(actionet::dense_view(buf.data(), 3, 2, 1, 0), actionet::view_of(init), G, quiet()),
               "out cs = 0");
        expect(out_rejected(actionet::dense_view(buf.data(), 3, 2, 1, 1), actionet::view_of(init), G, quiet()),
               "out overlapping strides");
        const std::int64_t huge = std::int64_t(1) << 62;
        expect(out_rejected(actionet::dense_view(buf.data(), 3, 2, huge, huge), actionet::view_of(init), G, quiet()),
               "out strides whose products overflow");
        expect(out_rejected(actionet::dense_view(buf.data(), 3, 2, -huge, huge), actionet::view_of(init), G, quiet()),
               "out negative strides whose products overflow");
        // Distinct elements, but an extent beyond 64 bits: no view of real memory looks like this.
        expect(out_rejected(actionet::dense_view(buf.data(), 3, 2, huge, 1), actionet::view_of(init), G, quiet()),
               "out whose extent overflows");
        expect(out_rejected(actionet::dense_view(buf.data(), 3, 2, -huge, 1), actionet::view_of(init), G, quiet()),
               "out whose negative extent overflows");
        expect(out_rejected(writable_f(out), actionet::dense_view(static_cast<const double*>(buf.data()), 3, 3, huge, 1),
                            G, quiet()),
               "init whose extent overflows");
        arma::mat shared(3, 4, arma::fill::randn);
        const DenseView shared_init = actionet::view_of(shared);
        expect(out_rejected(actionet::dense_view_f(shared.colptr(2), 3, 2), shared_init, G, quiet()), "out overlaps init");
        std::vector<double> values(csr.values.begin(), csr.values.end());
        SparseView on_values = G;
        on_values.values = values.data();
        on_values.value_t = DType::F64;
        expect(out_rejected(actionet::dense_view_f(values.data(), 3, 2), actionet::view_of(init), on_values, quiet()),
               "out overlaps the graph's values");
    }
    {
        // A length-1 axis ignores its stride, but the other axis still needs a nonzero one.
        std::vector<double> buf(8, 0.0);
        UmapLayoutParams p1 = p0;
        p1.n_components = 1;
        expect(throws_invalid_argument([&] {
                   actionet::layoutUmap(G, actionet::view_of(init), actionet::dense_view(buf.data(), 3, 1, 0, 1), p1,
                                        quiet());
               }),
               "n x 1 out with rs = 0");
        const Graph one = from_rows({{}});
        const auto single = csr_arrays<std::int32_t, float>(one);
        const arma::mat init1 = random_init(1, 2, 3);
        expect(throws_invalid_argument([&] {
                   actionet::layoutUmap(single.view(), actionet::view_of(init1),
                                        actionet::dense_view(buf.data(), 1, 2, 1, 0), p0, quiet());
               }),
               "1 x d out with cs = 0");
    }
    report(inputs_ok && bitwise(out, before),
           "U10 invalid backend, graph, init and out raise invalid_argument before any work", input_failed);
}

// ---- U11: the Adam step ---------------------------------------------------------------------------

// |out - ref| <= 4 FLT_EPSILON * sigma, with sigma the sum of the absolute values of the expression's terms
// (spec §16.1, U11). It holds whether the compiler fuses a multiply-add or not. A bound in ulp of the
// result does not: without fusing, y + alpha g is rounded twice, and when the terms nearly cancel, the small
// result can be many ulp from a once-rounded reference.
bool within_term_bound(float out, double ref, double sigma) {
    return std::fabs(static_cast<double>(out) - ref) <= 4.0 * std::numeric_limits<float>::epsilon() * sigma;
}

void test_u11_adam() {
    std::mt19937_64 rng(11);
    std::normal_distribution<double> normal;
    bool adam_ok = true, first_ok = true, zero_beta_ok = true;
    struct Betas {
        double beta1, beta2, eps;
    };
    for (const Betas bt : {Betas{0.5, 0.9, 1e-7}, Betas{0.9, 0.999, 1e-8}, Betas{0.0, 0.9, 1e-7},
                           Betas{0.5, 0.0, 1e-7}, Betas{0.0, 0.0, 1e-6}}) {
        ui::AdamSchedule schedule(bt.beta1, bt.beta2, bt.eps);
        float y = 0.0f, m1 = 0.0f, m2 = 0.0f;
        for (int tau = 1; tau <= 30; ++tau) {
            const ui::AdamStepConstants k = schedule.next();
            adam_ok &= k.c1 == static_cast<float>(1.0 / (1.0 - std::pow(bt.beta1, tau))) ||
                       ulp_distance(k.c1, static_cast<float>(1.0 / (1.0 - std::pow(bt.beta1, tau)))) <= 1;
            const auto g = static_cast<float>(normal(rng));
            const auto alpha = static_cast<float>(0.1 + std::fabs(normal(rng)));
            // The same step in double, from the same float state and float constants.
            const double m1d = static_cast<double>(k.beta1) * m1 + static_cast<double>(k.one_minus_beta1) * g;
            const double m2d = static_cast<double>(k.beta2) * m2 + static_cast<double>(k.one_minus_beta2) * g * g;
            const double step = m1d * k.c1 / (std::sqrt(m2d * k.c2) + k.eps);
            const double yd = static_cast<double>(y) + alpha * step;
            const float y_before = y, m1_before = m1, m2_before = m2;
            ui::adam_step(y, g, m1, m2, alpha, k);
            adam_ok &= within_term_bound(m1, m1d,
                                         std::fabs(static_cast<double>(k.beta1) * m1_before) +
                                             std::fabs(static_cast<double>(k.one_minus_beta1) * g));
            adam_ok &= within_term_bound(m2, m2d,
                                         std::fabs(static_cast<double>(k.beta2) * m2_before) +
                                             std::fabs(static_cast<double>(k.one_minus_beta2) * g * g));
            adam_ok &= within_term_bound(y, yd, std::fabs(y_before) + std::fabs(alpha * step));
            if (tau == 1) {
                // y starts at 0, so the step is alpha g / (|g| + eps).
                const double expected = alpha * static_cast<double>(g) / (std::fabs(static_cast<double>(g)) + k.eps);
                first_ok &= within_term_bound(y, expected, std::fabs(expected));
            }
            if (bt.beta1 == 0.0 && bt.beta2 == 0.0) {
                // The moments do not matter: every step starts afresh.
                float y0 = 0.0f, n1 = 123.0f, n2 = 456.0f;
                ui::adam_step(y0, g, n1, n2, alpha, k);
                const double expected = alpha * static_cast<double>(g) / (std::fabs(static_cast<double>(g)) + k.eps);
                zero_beta_ok &= within_term_bound(y0, expected, std::fabs(expected)) && k.c1 == 1.0f && k.c2 == 1.0f;
            }
        }
    }
    report(adam_ok, "U11 Adam steps and moments match a double replay of the float constants, within 4 eps of their terms");
    report(first_ok, "U11 at tau = 1 Adam moves by alpha g / (|g| + eps), within 4 eps of the step");
    report(zero_beta_ok, "U11 beta1 = beta2 = 0: c = 1 and every step is alpha g / (|g| + eps)");

    UmapLayoutParams p = quiet_params();
    p.learning_rate = 0.3;
    const bool sentinel = actionet::resolveUmapLayout(p, 10).alpha == 0.3;
    p.alpha = -5;
    const bool negative = actionet::resolveUmapLayout(p, 10).alpha == 0.3;
    p.alpha = 0.7;
    const bool given = actionet::resolveUmapLayout(p, 10).alpha == 0.7;
    p.alpha = 0;
    const bool zero = throws_invalid_argument([&] { actionet::resolveUmapLayout(p, 10); });
    report(sentinel && negative && given && zero, "U11 alpha < 0 uses learning_rate; alpha = 0 raises");
}

// ---- U12: output -----------------------------------------------------------------------------------

// What f writes to file descriptors 1 and 2.
std::pair<std::string, std::string> capture_output(const std::function<void()>& f) {
    std::fflush(stdout);
    std::fflush(stderr);
    std::FILE* out_file = std::tmpfile();
    std::FILE* err_file = std::tmpfile();
    const int saved_out = dup(1), saved_err = dup(2);
    dup2(fileno(out_file), 1);
    dup2(fileno(err_file), 2);
    try {
        f();
    } catch (...) {
    }
    std::fflush(stdout);
    std::fflush(stderr);
    dup2(saved_out, 1);
    dup2(saved_err, 2);
    close(saved_out);
    close(saved_err);
    auto slurp = [](std::FILE* file) {
        std::string text;
        std::rewind(file);
        char buf[4096];
        std::size_t got;
        while ((got = std::fread(buf, 1, sizeof(buf), file)) > 0) text.append(buf, got);
        std::fclose(file);
        return text;
    };
    std::string out_text = slurp(out_file);
    std::string err_text = slurp(err_file);
    return {out_text, err_text};
}

void test_u12_verbose() {
    const Graph g = random_symmetric_graph(500, 6, 12);
    const auto csr = csr_arrays<std::int32_t, float>(g);
    const arma::mat init = random_init(g.n, 2, 12);
    auto captured = [&](bool param_verbose, bool pol_verbose, int n_epochs, bool batch) {
        UmapLayoutParams p;
        p.verbose = param_verbose;
        p.n_epochs = n_epochs;
        p.batch = batch;
        ExecutionPolicy pol;
        pol.n_threads = 2;
        pol.verbose = pol_verbose;
        return capture_output([&] { run(csr.view(), init, p, pol); });
    };
    const auto a = captured(false, true, 0, true);
    const auto b = captured(true, false, 0, true);
    const auto c = captured(false, false, 0, false);
    report(a.first.empty() && a.second.empty() && b.first.empty() && b.second.empty() && c.first.empty() &&
               c.second.empty(),
           "U12 with verbose off (either switch) nothing is written to stdout or stderr");
    auto lines = [](const std::string& s) { return std::count(s.begin(), s.end(), '\n'); };
    const auto d = captured(true, true, 0, true);
    const auto e = captured(true, true, 3, false);
    const auto f = captured(true, true, 7, true);
    report(d.first.empty() && lines(d.second) == 11 && e.first.empty() && lines(e.second) == 4 && f.first.empty() &&
               lines(f.second) == 8 && lines(d.second) <= 11,
           "U12 with verbose on, all output is on stderr, at most 11 lines",
           std::to_string(lines(d.second)) + ", " + std::to_string(lines(e.second)) + " and " +
               std::to_string(lines(f.second)) + " lines");
}

// ---- U13: output contract ---------------------------------------------------------------------------

void test_u13_output() {
    {
        // Vertex 3 is isolated, vertex 4 has only a self loop and vertex 5 only an explicit zero.
        const Graph g = from_rows({{{1, 1.0f}, {2, 0.5f}},
                                   {{0, 1.0f}, {2, 0.7f}},
                                   {{0, 0.5f}, {1, 0.7f}},
                                   {},
                                   {{4, 1.0f}},
                                   {{0, 0.0f}}});
        const auto csr = csr_arrays<std::int32_t, float>(g);
        const arma::mat init = random_init(6, 2, 13);
        UmapLayoutParams p = quiet_params();
        p.n_epochs = 50;
        const arma::mat out = run(csr.view(), init, p, quiet(2));
        bool kept = true;
        for (int i = 3; i < 6; ++i) {
            for (int c = 0; c < 2; ++c) kept &= out(i, c) == static_cast<double>(static_cast<float>(init(i, c)));
        }
        report(kept && out(0, 0) != static_cast<double>(static_cast<float>(init(0, 0))),
               "U13(1) isolated vertices keep (double)(float) init");
    }
    {
        bool ok = true;
        const Graph empty;
        const auto e = csr_arrays<std::int32_t, float>(empty);
        arma::mat init0(0, 2), out0(0, 2);
        actionet::layoutUmap(e.view(), actionet::view_of(init0), writable_f(out0), quiet_params(), quiet());
        ok &= out0.n_rows == 0;
        const Graph one = from_rows({{}});
        const auto o = csr_arrays<std::int32_t, float>(one);
        const arma::mat init1 = random_init(1, 2, 1);
        const arma::mat out1 = run(o.view(), init1, quiet_params(), quiet());
        ok &= out1(0, 0) == static_cast<double>(static_cast<float>(init1(0, 0))) &&
              out1(0, 1) == static_cast<double>(static_cast<float>(init1(0, 1)));
        const Graph loops = from_rows({{{0, 1.0f}}, {{0, 0.0f}, {1, 2.0f}}, {}});
        const auto l = csr_arrays<std::int64_t, double>(loops);
        const arma::mat init3 = random_init(3, 2, 2);
        const arma::mat out3 = run(l.view(), init3, quiet_params(), quiet());
        for (arma::uword x = 0; x < out3.n_elem; ++x) ok &= out3[x] == static_cast<double>(static_cast<float>(init3[x]));
        const Graph g = random_symmetric_graph(200, 5, 13);
        const auto csr = csr_arrays<std::int32_t, float>(g);
        UmapLayoutParams p1 = quiet_params();
        p1.n_components = 1;
        p1.n_epochs = 40;
        const arma::mat out_1d = run(csr.view(), random_init(200, 1, 3), p1, quiet(2));
        ok &= out_1d.n_cols == 1 && out_1d.is_finite();
        report(ok, "U13(2) n = 0, n = 1, m = 0 (self loops and zeros only) and d = 1");
    }

    const Graph g = random_symmetric_graph(400, 6, 131);
    const auto csr = csr_arrays<std::int32_t, float>(g);
    const std::int64_t n = g.n;
    UmapLayoutParams p = quiet_params();
    p.n_epochs = 60;
    const arma::mat init = random_init(n, 2, 14);
    const arma::mat ref = run(csr.view(), init, p, quiet(3));
    {
        arma::mat wide(static_cast<arma::uword>(n), 4, arma::fill::value(std::nan("")));
        wide.cols(0, 1) = init;
        const arma::mat out = run(csr.view(), wide, p, quiet(3));
        report(bitwise(out, ref), "U13(3) extra init columns are ignored and not validated (NaN there)");
    }
    {
        bool ok = true;
        // Columns 0 and 2 of an n x 4 F-order buffer: cs = 2n.
        arma::mat buf(static_cast<arma::uword>(n), 4, arma::fill::zeros);
        buf.col(0) = init.col(0);
        buf.col(2) = init.col(1);
        arma::mat out(static_cast<arma::uword>(n), 2);
        actionet::layoutUmap(csr.view(), actionet::dense_view(buf.memptr(), n, 2, 1, 2 * n), writable_f(out), p, quiet(3));
        ok &= bitwise(out, ref);
        // Reversed rows, C order: init(i, c) at rev[(n - 1 - i) * 2 + c].
        std::vector<double> rev(static_cast<std::size_t>(2 * n));
        for (std::int64_t i = 0; i < n; ++i) {
            for (int c = 0; c < 2; ++c) rev[(n - 1 - i) * 2 + c] = init(i, c);
        }
        const DenseView rev_view = actionet::dense_view(static_cast<const double*>(rev.data() + (n - 1) * 2), n, 2, -2, 1);
        // Out with negative strides in both axes.
        std::vector<double> obuf(static_cast<std::size_t>(2 * n), 0.0);
        const DenseView out_view = actionet::dense_view(obuf.data() + (2 * n - 1), n, 2, -1, -n);
        actionet::layoutUmap(csr.view(), rev_view, out_view, p, quiet(3));
        for (std::int64_t i = 0; i < n; ++i) {
            for (int c = 0; c < 2; ++c) ok &= obuf[(2 * n - 1) - i - c * n] == ref(i, c);
        }
        // float32 init holding the same values as a float64 init of floats.
        std::vector<float> f32(static_cast<std::size_t>(2 * n));
        arma::mat widened(static_cast<arma::uword>(n), 2);
        for (std::int64_t i = 0; i < n; ++i) {
            for (int c = 0; c < 2; ++c) {
                f32[i * 2 + c] = static_cast<float>(init(i, c));
                widened(i, c) = static_cast<double>(f32[i * 2 + c]);
            }
        }
        arma::mat out32(static_cast<arma::uword>(n), 2);
        actionet::layoutUmap(csr.view(), actionet::dense_view_c(static_cast<const float*>(f32.data()), n, 2),
                             writable_f(out32), p, quiet(3));
        ok &= bitwise(out32, run(csr.view(), widened, p, quiet(1))) && bitwise(out32, ref);
        report(ok, "U13(4) strided and negative-stride init and out, and float32 init, give the same layout");
    }
    {
        // V4: the stride of a length-1 axis is ignored, and an empty out is accepted whatever its strides
        // and data pointer.
        bool ok = true;
        UmapLayoutParams p1 = p;
        p1.n_components = 1;
        const arma::mat ref1 = run(csr.view(), init, p1, quiet(3));
        for (const std::int64_t cs : {std::int64_t(0), std::int64_t(1000000000)}) {
            std::vector<double> obuf(static_cast<std::size_t>(n), -1.0);
            actionet::layoutUmap(csr.view(), actionet::view_of(init), actionet::dense_view(obuf.data(), n, 1, 1, cs), p1,
                                 quiet(3));
            for (std::int64_t i = 0; i < n; ++i) ok &= obuf[i] == ref1(i, 0);
        }
        const Graph one = from_rows({{}});
        const auto single = csr_arrays<std::int32_t, float>(one);
        const arma::mat init1 = random_init(1, 3, 4);
        UmapLayoutParams p3 = p;
        p3.n_components = 3;
        for (const std::int64_t rs : {std::int64_t(0), std::int64_t(1000000000), std::int64_t(2)}) {
            std::vector<double> obuf(3, -1.0);
            actionet::layoutUmap(single.view(), actionet::view_of(init1), actionet::dense_view(obuf.data(), 1, 3, rs, 1),
                                 p3, quiet());
            for (int c = 0; c < 3; ++c) ok &= obuf[c] == static_cast<double>(static_cast<float>(init1(0, c)));
        }
        const Graph empty;
        const auto none = csr_arrays<std::int32_t, float>(empty);
        const arma::mat init0(0, 2);
        const std::int64_t strides[][2] = {{1, 0}, {0, 0}, {-5, 1000000000}};
        for (const auto& st : strides) {
            for (double* data : {static_cast<double*>(nullptr), reinterpret_cast<double*>(std::uintptr_t(8))}) {
                try {
                    actionet::layoutUmap(none.view(), actionet::view_of(init0), actionet::dense_view(data, 0, 2, st[0], st[1]),
                                         quiet_params(), quiet());
                } catch (...) {
                    ok = false;
                }
            }
        }
        report(ok, "U13(4) an out with a length-1 axis of any stride, and an empty out with any strides, are accepted");
    }
    bool finite = true;
    for (const UmapMethod m : kMethods) {
        for (const bool batch : {true, false}) {
            UmapLayoutParams q = p;
            q.method = m;
            q.batch = batch;
            finite &= run(csr.view(), init, q, quiet(2)).is_finite();
        }
    }
    report(finite, "U13(5) all outputs are finite");

    {
        // v <-> u is first due at mid-run; with gamma = 0 its attraction is the only gradient v and u
        // ever receive, and Adam with beta1 = 0.99, beta2 = 0.01 and eps = FLT_MIN then diverges.
        const Graph four = from_rows({{{1, 1.0f}}, {{0, 1.0f}}, {{3, 0.01f}}, {{2, 0.01f}}});
        const auto arrays = csr_arrays<std::int32_t, float>(four);
        arma::mat init4 = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 3.0}, {1.0, 3.0}};
        UmapLayoutParams q = quiet_params();
        q.learning_rate = 1e6;
        q.beta1 = 0.99;
        q.beta2 = 0.01;
        q.eps = std::numeric_limits<float>::min();
        q.repulsion_strength = 0.0;
        q.n_epochs = 200;
        arma::mat out(4, 2, arma::fill::value(5.0));
        const arma::mat before = out;
        bool diverged = false;
        try {
            actionet::layoutUmap(arrays.view(), actionet::view_of(init4), writable_f(out), q, quiet(2));
        } catch (const std::runtime_error& err) {
            diverged = std::string(err.what()).find("diverged") != std::string::npos;
        }
        report(diverged && bitwise(out, before),
               "U13(6) a diverging Adam run throws runtime_error and leaves out unchanged");
    }
}

// ---- U14: quality regression --------------------------------------------------------------------------

struct Labelled {
    std::int64_t n = 0;
    std::vector<int> label;
    Graph graph;
    arma::mat init;
};

// A ring of 10 Gaussian clusters of 100 points in 10-D, its fuzzy 15-NN graph and a random init.
Labelled ring_of_clusters() {
    constexpr int kClusters = 10, kPerCluster = 100, kDim = 10, kNeighbors = 15;
    Labelled data;
    data.n = kClusters * kPerCluster;
    const auto n = static_cast<std::size_t>(data.n);
    std::mt19937_64 engine(3);
    std::vector<double> X(n * kDim);
    for (int c = 0; c < kClusters; ++c) {
        std::vector<double> noise(kPerCluster * kDim);
        actionet::fill_standard_normal(noise.data(), noise.size(), engine);
        const double angle = 2.0 * std::acos(-1.0) * c / kClusters;
        for (int p = 0; p < kPerCluster; ++p) {
            const std::size_t i = static_cast<std::size_t>(c * kPerCluster + p);
            for (int k = 0; k < kDim; ++k) {
                const double centre = k == 0 ? 8.0 * std::cos(angle) : k == 1 ? 8.0 * std::sin(angle) : 0.0;
                X[i * kDim + k] = centre + noise[static_cast<std::size_t>(p * kDim + k)];
            }
            data.label.push_back(c);
        }
    }
    std::vector<double> z(n * 2);
    actionet::fill_standard_normal(z.data(), z.size(), engine);
    data.init.set_size(n, 2);
    for (std::size_t i = 0; i < n; ++i) {
        data.init(i, 0) = z[2 * i];
        data.init(i, 1) = z[2 * i + 1];
    }

    // Directed fuzzy 15-NN weights, then the fuzzy union W + W' - W o W'.
    std::vector<double> W(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        std::vector<std::pair<double, std::size_t>> dist;
        for (std::size_t j = 0; j < n; ++j) {
            if (j == i) continue;
            double s = 0;
            for (int k = 0; k < kDim; ++k) s += (X[i * kDim + k] - X[j * kDim + k]) * (X[i * kDim + k] - X[j * kDim + k]);
            dist.emplace_back(std::sqrt(s), j);
        }
        std::partial_sort(dist.begin(), dist.begin() + kNeighbors, dist.end());
        const double rho = dist[0].first;
        auto total = [&](double sigma) {
            double t = 0;
            for (int k = 0; k < kNeighbors; ++k) t += std::exp(-std::max(dist[k].first - rho, 0.0) / sigma);
            return t;
        };
        const double target = std::log2(static_cast<double>(kNeighbors));
        double lo = 0.0, hi = 1.0;
        while (total(hi) < target) hi *= 2.0;
        double sigma = hi;
        for (int it = 0; it < 200; ++it) {
            sigma = 0.5 * (lo + hi);
            const double t = total(sigma);
            if (std::fabs(t - target) < 1e-5) break;
            (t < target ? lo : hi) = sigma;
        }
        for (int k = 0; k < kNeighbors; ++k) {
            W[i * n + dist[k].second] = std::exp(-std::max(dist[k].first - rho, 0.0) / sigma);
        }
    }
    std::vector<std::vector<std::pair<std::int64_t, float>>> rows(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const double a = W[i * n + j], b = W[j * n + i];
            const double s = a + b - a * b;
            if (s > 0) rows[i].emplace_back(static_cast<std::int64_t>(j), static_cast<float>(s));
        }
    }
    data.graph = from_rows(rows);
    return data;
}

// The k nearest embedding neighbours of every point (self excluded, ties by index).
std::vector<std::vector<std::int64_t>> embedding_neighbors(const arma::mat& Y, int k) {
    const auto n = static_cast<std::int64_t>(Y.n_rows);
    std::vector<std::vector<std::int64_t>> out(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        std::vector<std::pair<double, std::int64_t>> dist;
        for (std::int64_t j = 0; j < n; ++j) {
            if (j == i) continue;
            double s = 0;
            for (arma::uword c = 0; c < Y.n_cols; ++c) s += (Y(i, c) - Y(j, c)) * (Y(i, c) - Y(j, c));
            dist.emplace_back(s, j);
        }
        std::partial_sort(dist.begin(), dist.begin() + k, dist.end());
        for (int t = 0; t < k; ++t) out[i].push_back(dist[t].second);
    }
    return out;
}

std::pair<double, double> quality(const Labelled& data, const arma::mat& Y) {
    constexpr int k = 15;
    const auto nbrs = embedding_neighbors(Y, k);
    double purity = 0, preservation = 0;
    for (std::int64_t i = 0; i < data.n; ++i) {
        int same = 0;
        for (const auto j : nbrs[i]) same += data.label[j] == data.label[i];
        purity += same / static_cast<double>(k);
        std::vector<std::pair<float, std::int64_t>> row;
        for (std::int64_t p = data.graph.indptr[i]; p < data.graph.indptr[i + 1]; ++p) {
            row.emplace_back(-data.graph.weights[p], data.graph.indices[p]);
        }
        std::sort(row.begin(), row.end());
        const std::size_t top = std::min<std::size_t>(k, row.size());
        int hits = 0;
        for (std::size_t t = 0; t < top; ++t) {
            hits += std::find(nbrs[i].begin(), nbrs[i].end(), row[t].second) != nbrs[i].end();
        }
        preservation += top > 0 ? hits / static_cast<double>(top) : 0.0;
    }
    return {purity / data.n, preservation / data.n};
}

void test_u14_quality() {
    const Labelled data = ring_of_clusters();
    const auto csr = csr_arrays<std::int32_t, float>(data.graph);
    const auto [init_purity, init_np] = quality(data, data.init);
    bool ok = true;
    std::string details = "init " + std::to_string(init_purity) + " / " + std::to_string(init_np) + "; ";
    for (const UmapMethod m : kMethods) {
        for (const bool batch : {true, false}) {
            UmapLayoutParams p = quiet_params();
            p.method = m;
            p.batch = batch;
            const arma::mat Y = run(csr.view(), data.init, p, quiet(batch ? 4 : 1));
            const auto [purity, np] = quality(data, Y);
            const bool pass = purity >= 0.9 && np >= 0.2 && np >= 10 * init_np;
            ok &= pass;
            details += std::string(name_of(m)) + (batch ? " adam " : " in-place ") + std::to_string(purity) + " / " +
                       std::to_string(np) + "; ";
        }
    }
    report(ok, "U14 quality floors on the ring of clusters (purity >= 0.9, preservation >= 0.2 and >= 10x the init)",
           details);
    std::fprintf(stderr, "        %s\n", details.c_str());
}

// ---- U15: resolved values ------------------------------------------------------------------------------

void test_u15_resolved() {
    const Graph g = random_symmetric_graph(600, 6, 15);
    const auto csr = csr_arrays<std::int32_t, float>(g);
    const arma::mat init = random_init(g.n, 2, 15);
    bool ok = true;
    for (const UmapMethod m : kMethods) {
        UmapLayoutParams p = quiet_params();
        p.method = m;
        p.learning_rate = 0.8;
        const actionet::UmapLayoutResolved R = actionet::resolveUmapLayout(p, g.n);
        UmapLayoutParams q = p;
        if (m != UmapMethod::LargeVis) {
            q.a = R.a;
            q.b = R.b;
        }
        q.n_epochs = R.n_epochs;
        q.alpha = R.alpha;
        ok &= R.n_epochs == 500 && R.alpha == 0.8;
        ok &= bitwise(run(csr.view(), init, p, quiet(2)), run(csr.view(), init, q, quiet(2)));
    }
    UmapLayoutParams big = quiet_params();
    ok &= actionet::resolveUmapLayout(big, 10000).n_epochs == 500 && actionet::resolveUmapLayout(big, 10001).n_epochs == 200;
    big.method = UmapMethod::Tumap;
    const auto t = actionet::resolveUmapLayout(big, 5);
    big.method = UmapMethod::LargeVis;
    const auto l = actionet::resolveUmapLayout(big, 5);
    ok &= t.a == 1.0 && t.b == 1.0 && l.a == 0.0 && l.b == 0.0;
    report(ok, "U15 the defaults give the output of the resolved values passed explicitly");
}

// ---- U16: in-place semantics ------------------------------------------------------------------------------

void test_u16_inplace() {
    const Graph g = from_rows({{{1, 1.0f}}, {{0, 1.0f}}});
    const auto csr = csr_arrays<std::int32_t, float>(g);
    bool ok = true;
    for (const UmapMethod m : kMethods) {
        for (const std::uint64_t seed : {0ULL, 1ULL, 2ULL, 3ULL}) {
            const arma::mat init = {{0.3, -0.2}, {1.1, 0.4}};
            UmapLayoutParams p = quiet_params();
            p.method = m;
            p.batch = false;
            p.n_epochs = 1;
            p.seed = seed;
            p.learning_rate = 0.5;
            const arma::mat out = run(csr.view(), init, p, quiet(1));

            const actionet::UmapLayoutResolved R = actionet::resolveUmapLayout(p, 2);
            const ui::TermConstants k = ui::make_term_constants(m, R.a, R.b, p.repulsion_strength);
            float Y[2][2] = {{static_cast<float>(init(0, 0)), static_cast<float>(init(0, 1))},
                             {static_cast<float>(init(1, 0)), static_cast<float>(init(1, 1))}};
            const float rate = static_cast<float>(p.negative_sample_rate);
            const auto alpha_e = static_cast<float>(R.alpha * (1.0 - 0.0 / R.n_epochs));
            const std::uint64_t key = ui::stream_key(seed);
            for (int i = 0; i < 2; ++i) {
                const float period = static_cast<float>(1.0 / 1.0);
                ui::EdgeRecord rec{static_cast<std::uint32_t>(1 - i), period, period, period / rate};
                const unsigned n_draws = ui::schedule_step(rec, 1.0f, rate);
                const int j = 1 - i;
                // Through the engine's squared-distance seam: a sum written in another shape can be fused
                // differently (GCC contracts across statements).
                float delta[2];
                const float s = ui::squared_distance<0>(Y[i], Y[j], 2, delta);
                if (s > 0) {
                    const float kappa = ui::attraction_coefficient(s, k);
                    for (int c = 0; c < 2; ++c) {
                        const float h = ui::clip_component(kappa * delta[c], k.clip);
                        Y[i][c] = ui::moved(Y[i][c], alpha_e, h);
                        Y[j][c] = ui::moved(Y[j][c], -alpha_e, h);
                    }
                }
                for (unsigned sigma = 0; sigma < n_draws; ++sigma) {
                    const std::uint32_t neg = ui::bounded_draw(ui::draw64(key, ui::draw_counter(0, i, sigma)), 2);
                    float dk[2];
                    const float sk = ui::squared_distance<0>(Y[i], Y[neg], 2, dk);
                    if (!(sk > 0)) continue;
                    const float kappa = ui::repulsion_coefficient(sk, k);
                    for (int c = 0; c < 2; ++c) Y[i][c] = ui::moved(Y[i][c], alpha_e, ui::clip_component(kappa * dk[c], k.clip));
                }
            }
            for (int i = 0; i < 2; ++i) {
                for (int c = 0; c < 2; ++c) ok &= out(i, c) == static_cast<double>(Y[i][c]);
            }
        }
    }
    report(ok, "U16 the in-place mode moves the head by +alpha h and the tail by -alpha h, negatives the head only");
}

// ---- U17: the schedule advances across engine epochs ------------------------------------------------

void test_u17_schedule_across_epochs() {
    // 40 edges whose periods spread over [1, 195], most of them not integers: edge k has weight 1 / T_k.
    constexpr int kEdges = 40;
    constexpr int N = 200;
    std::vector<std::vector<std::pair<std::int64_t, float>>> rows(kEdges + 1);
    for (int k = 0; k < kEdges; ++k) {
        const double T = 1.0 + 194.0 * std::pow(k / (kEdges - 1.0), 1.7);
        rows[k].emplace_back(kEdges, static_cast<float>(1.0 / T));
    }
    const Graph g = from_rows(rows);
    const auto csr = csr_arrays<std::int32_t, float>(g);
    std::mt19937_64 rng(17);
    std::normal_distribution<float> normal;
    std::vector<float> Y0(2 * (kEdges + 1));
    for (auto& y : Y0) y = normal(rng);
    const double rate = UmapLayoutParams{}.negative_sample_rate;

    bool kept = true, next_s_ok = true, counts_ok = true, next_n_ok = true, totals_ok = true, varied = false;
    std::string details;
    for (const bool batch : {true, false}) {
        ui::PreparedEdges E = ui::prepare_edges(csr.view(), N, rate, quiet(2));
        kept &= E.m == kEdges;
        const std::vector<ui::EdgeRecord> initial(E.edges.get(), E.edges.get() + E.m);
        std::vector<float> Y = Y0;
        std::vector<float> grad(Y.size());
        ui::EpochContext ctx;
        ctx.rate = static_cast<float>(rate);
        ctx.key = ui::stream_key(3);
        ctx.terms = ui::make_term_constants(UmapMethod::Umap, 0.58, 1.33, 0.0);
        ExecutionPolicy pol = quiet(batch ? 4 : 1);
        pol.deterministic = true;
        try {
            for (int e = 0; e < N; ++e) {
                ctx.epoch = static_cast<std::uint64_t>(e);
                ctx.time = static_cast<float>(e + 1);
                if (batch) {
                    ui::batch_gradient(E, Y.data(), 2, ctx, 2.0f, grad.data(), pol);
                } else {
                    ui::inplace_epoch(E, Y.data(), 2, ctx, static_cast<float>(1.0 - static_cast<double>(e) / N), pol);
                }
            }
        } catch (const std::exception& err) {
            kept = false;  // e.g. the 255-draw guard of a schedule that is never written back
            details = std::string(batch ? "batch: " : "in place: ") + err.what();
            continue;
        }
        for (std::uint64_t q = 0; q < E.m; ++q) {
            // U4's replay of the schedule step on the same period, N and r.
            ui::EdgeRecord rec = initial[q];
            const float T = rec.period;
            int samples = 0;
            double negatives = 0;
            for (int e = 0; e < N; ++e) {
                const auto t = static_cast<float>(e + 1);
                if (!(rec.next_s <= t)) continue;
                negatives += ui::schedule_step(rec, t, ctx.rate);
                ++samples;
            }
            const ui::EdgeRecord& got = E.edges[q];
            varied |= T != std::floor(T);
            next_s_ok &= got.next_s == rec.next_s;
            const auto implied = static_cast<int>(std::lround(got.next_s / T)) - 1;
            counts_ok &= implied == samples && std::fabs(samples - std::floor(N / static_cast<double>(T))) <= 1.0;
            const double neg_period = static_cast<double>(T / ctx.rate);
            next_n_ok &= std::fabs(static_cast<double>(got.next_n) - rec.next_n) <= neg_period;
            const double implied_neg = std::round((got.next_n - initial[q].next_n) / neg_period);
            totals_ok &= std::fabs(implied_neg - negatives) <= 1.0;
            if (implied != samples) {
                details = std::string(batch ? "batch" : "in place") + " edge " + std::to_string(q) + ": " +
                          std::to_string(implied) + " samples, replay " + std::to_string(samples);
            }
        }
    }
    report(kept && varied && next_s_ok,
           "U17(1) after N epochs of batch_gradient and of inplace_epoch, next_s equals the replay's exactly", details);
    report(counts_ok, "U17(2) every edge's sample count equals the replay's and lies within floor(N / T) +- 1", details);
    report(next_n_ok && totals_ok, "U17(3) next_n is within one negative period of the replay's, negative totals within 1");
}

// ---- U18: where the clip goes --------------------------------------------------------------------------

void test_u18_clip_placement() {
    // umap with given a and b = 1: kappa_att(s) = -2a / (1 + a s). gamma = 0, so negatives add nothing.
    // Heads sit at x = dx from their tails, far apart in y from the other pairs.
    auto gradients = [](double a, const std::vector<std::pair<float, int>>& heads, int d) {
        // heads: (dx, number of edges to tails at x = 0); every head has its own tails.
        std::vector<std::vector<std::pair<std::int64_t, float>>> rows;
        std::vector<float> Y;
        for (std::size_t h = 0; h < heads.size(); ++h) {
            const std::int64_t head = static_cast<std::int64_t>(rows.size());
            const int tails = heads[h].second;
            std::vector<std::pair<std::int64_t, float>> edges;
            for (int t = 0; t < tails; ++t) edges.emplace_back(head + 1 + t, 1.0f);
            rows.push_back(edges);
            for (int t = 0; t < tails; ++t) rows.emplace_back();
            const auto y = static_cast<float>(100.0 * h);
            for (int v = 0; v <= tails; ++v) {
                Y.push_back(v == 0 ? heads[h].first : 0.0f);
                Y.push_back(y);
                if (d == 3) Y.push_back(0.0f);
            }
        }
        const Graph g = from_rows(rows);
        const auto csr = csr_arrays<std::int32_t, float>(g);
        ui::PreparedEdges E = ui::prepare_edges(csr.view(), 10, 3.0, quiet());
        ui::EpochContext ctx;
        ctx.key = ui::stream_key(1);
        ctx.terms = ui::make_term_constants(UmapMethod::Umap, a, 1.0, 0.0);  // clip bound 4
        std::vector<float> grad(Y.size());
        ui::batch_gradient(E, Y.data(), d, ctx, 2.0f, grad.data(), quiet(2));
        std::vector<float> x;  // the x-gradient of each head
        std::int64_t row = 0;
        for (const auto& h : heads) {
            x.push_back(grad[static_cast<std::size_t>(row) * d]);
            row += 1 + h.second;
        }
        return x;
    };
    bool ok = true;
    std::string details;
    for (const int d : {2, 3}) {
        // a = 9: dx = 1/3 gives kappa dx = -3; two such terms; dx = 1/6 gives -2.4; dx = 0.05 gives -0.88.
        const std::vector<float> x = gradients(9.0, {{1.0f / 3, 1}, {1.0f / 3, 2}, {1.0f / 6, 1}, {0.05f, 1}}, d);
        const bool eta_after_clip = std::fabs(x[0] + 6.0f) <= 1e-5f;
        const bool no_sum_clip = std::fabs(x[1] + 12.0f) <= 2e-5f;
        const bool unclipped = std::fabs(x[2] + 4.8f) <= 1e-5f && std::fabs(x[3] + 2 * 0.9f / 1.0225f) <= 1e-5f;
        // a = 36: dx = 1/6 gives kappa dx = -6, clipped to -4 before eta.
        const std::vector<float> y = gradients(36.0, {{1.0f / 6, 1}}, d);
        const bool clipped = y[0] == -8.0f;
        ok &= eta_after_clip && no_sum_clip && unclipped && clipped;
        details += "d = " + std::to_string(d) + ": " + std::to_string(x[0]) + ", " + std::to_string(x[1]) + ", " +
                   std::to_string(x[2]) + ", " + std::to_string(x[3]) + ", " + std::to_string(y[0]) + "; ";
    }
    report(ok,
           "U18 each term is clipped at 4 before eta, and the summed row gradient is not clipped "
           "(-3 gives -6, two give -12, -6 gives -8)",
           details);
}

} // namespace

int main() {
    std::fprintf(stderr, "Running layoutUmap tests\n");

    test_u1_curve_fit();
    test_u2_terms();
    test_u3_batch_fd();
    test_u4_schedule();
    test_u5_rng();
    test_u6_prepare();
    test_u7_determinism();
    test_u8_cancellation();
    test_u9_offsets();
    test_u10_validation();
    test_u11_adam();
    test_u12_verbose();
    test_u13_output();
    test_u14_quality();
    test_u15_resolved();
    test_u16_inplace();
    test_u17_schedule_across_epochs();
    test_u18_clip_placement();

    std::fprintf(stderr, "\n%d run, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
