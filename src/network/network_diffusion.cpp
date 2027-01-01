// Network imputation using PageRank
#include "network/network_diffusion.hpp"

#include "core/checks.hpp"
#include "core/parallel.hpp"
#include "core/views_arma.hpp"
#include "kernels/sparse_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace {

using actionet::DenseView;
using actionet::ExecutionPolicy;
using actionet::PreparedGraph;
using actionet::SparseView;

// Cells per task.  Sums over cells are formed per block and added in block order,
// so they do not depend on the thread count.
constexpr std::int64_t kBlock = 4096;

std::int64_t block_count(std::int64_t n) { return (n + kBlock - 1) / kBlock; }

// body(block, begin, end) over blocks of cells.
template <class Body>
void for_blocks(std::int64_t n, const ExecutionPolicy& pol, Body&& body) {
    const std::int64_t n_blocks = block_count(n);
    actionet::parallel_for_safe(0, n_blocks, pol, actionet::Schedule::Static(), [&](std::ptrdiff_t b) {
        body(b, b * kBlock, std::min(n, (b + 1) * kBlock));
    });
}

// k sums over the cells: add(cell, sums) adds one cell to the k sums of its block.
template <class Add>
arma::vec sum_cells(std::int64_t n, arma::uword k, const ExecutionPolicy& pol, Add&& add) {
    arma::mat partial(k, static_cast<arma::uword>(block_count(n)), arma::fill::zeros);
    for_blocks(n, pol, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        double* sums = partial.colptr(static_cast<arma::uword>(b));
        for (std::int64_t i = begin; i < end; ++i) add(i, sums);
    });
    arma::vec total(k, arma::fill::zeros);
    for (arma::uword b = 0; b < partial.n_cols; ++b) total += partial.col(b);
    return total;
}

template <class V>
bool any_negative(const V* values, std::int64_t nnz, const ExecutionPolicy& pol) {
    std::atomic<bool> found{false};
    for_blocks(nnz, pol, [&](std::int64_t, std::int64_t begin, std::int64_t end) {
        bool negative = false;
        for (std::int64_t p = begin; p < end; ++p) negative |= values[p] < V(0);
        if (negative) found.store(true, std::memory_order_relaxed);
    });
    return found.load();
}

template <class V>
std::vector<V> absolute(const V* values, std::int64_t nnz) {
    std::vector<V> out(static_cast<std::size_t>(nnz));
    std::transform(values, values + nnz, out.begin(), [](V v) { return std::abs(v); });
    return out;
}

// f(graph) with the values of G replaced by their absolute values, which copies
// them only if some are negative.
template <class F>
void with_absolute_values(const SparseView& G, const ExecutionPolicy& pol, F&& f) {
    const auto run = [&](const auto* values) {
        if (!any_negative(values, G.nnz, pol)) return f(G);
        const auto copy = absolute(values, G.nnz);
        SparseView A = G;
        A.values = copy.data();
        f(A);
    };
    if (G.implicit_ones()) {
        f(G);
    } else if (G.value_t == actionet::DType::F32) {
        run(static_cast<const float*>(G.values));
    } else {
        run(static_cast<const double*>(G.values));
    }
}

// 1 / sums, with 1 for a zero sum.
arma::vec inverse_or_one(arma::vec sums) {
    sums.transform([](double s) { return s == 0 ? 1.0 : 1.0 / s; });
    return sums;
}

arma::vec inverse_root_or_one(arma::vec sums) {
    sums.transform([](double s) { return s == 0 ? 1.0 : 1.0 / std::sqrt(std::abs(s)); });
    return sums;
}

// The iteration works on matrices stored by cell: column i of a k x n matrix holds
// the k scores of cell i.
class Diffusion {
public:
    Diffusion(const PreparedGraph& P, const double* x0, arma::uword k, const ExecutionPolicy& pol)
        : P_(P), x0_(x0), k_(k), n_(P.G.rows), pol_(pol), scaled_(k, static_cast<arma::uword>(n_), arma::fill::none) {}

    // Power iteration on scores scaled to sum to 1 per feature. Stops early once a step changes the
    // scores by less than tol (Frobenius norm), like chebyshev().
    arma::mat power(double alpha, int max_it, double tol) {
        arma::vec norm = sum_cells(n_, k_, pol_, [&](std::int64_t i, double* sums) {
            const double* x = x0_ + i * k_;
            for (arma::uword c = 0; c < k_; ++c) sums[c] += std::abs(x[c]);
        });
        const arma::vec unit = inverse_or_one(std::move(norm));

        const double n = static_cast<double>(n_);
        arma::vec teleport(static_cast<arma::uword>(n_));
        teleport.fill((1.0 - alpha) / n);
        teleport.elem(P_.sinks).fill(1.0 / n);

        arma::mat X(k_, static_cast<arma::uword>(n_), arma::fill::none);
        for_blocks(n_, pol_, [&](std::int64_t, std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                const double* x = x0_ + i * k_;
                double* out = X.colptr(static_cast<arma::uword>(i));
                for (arma::uword c = 0; c < k_; ++c) out[c] = x[c] * unit[c];
            }
        });

        arma::mat Y;
        for (int it = 0; it < max_it; ++it) {
            const arma::vec mass = sum_cells(n_, k_, pol_, [&](std::int64_t i, double* sums) {
                const double* x = X.colptr(static_cast<arma::uword>(i));
                for (arma::uword c = 0; c < k_; ++c) sums[c] += teleport[i] * x[c];
            });
            const arma::vec restart = unit % mass * n;
            multiply(X.memptr(), alpha, Y);
            for_blocks(n_, pol_, [&](std::int64_t, std::int64_t begin, std::int64_t end) {
                for (std::int64_t i = begin; i < end; ++i) {
                    const double* x = x0_ + i * k_;
                    double* y = Y.colptr(static_cast<arma::uword>(i));
                    for (arma::uword c = 0; c < k_; ++c) y[c] += x[c] * restart[c];
                }
            });
            const arma::vec squares = sum_cells(n_, 1, pol_, [&](std::int64_t i, double* sum) {
                const double* x = X.colptr(static_cast<arma::uword>(i));
                const double* y = Y.colptr(static_cast<arma::uword>(i));
                for (arma::uword c = 0; c < k_; ++c) sum[0] += (y[c] - x[c]) * (y[c] - x[c]);
            });
            X.swap(Y);
            if (std::sqrt(squares[0]) < tol) break;
        }
        return X;
    }

    // Chebyshev-accelerated iteration.
    arma::mat chebyshev(double alpha, int max_it, double tol) {
        const double teleport = 1.0 - alpha;
        // x(t) is in iterates[t % 3]; x(-1) is x0.
        arma::mat iterates[3];
        const double* previous = x0_;
        int at = 0;
        multiply(x0_, alpha, iterates[0]);
        add(iterates[0], 0.0, x0_, teleport, nullptr);

        // Track the bounded ratio r_k = mu_{k-1} / mu_k instead of mu_k = T_k(1 / alpha),
        // which overflows double for small alpha or large max_it.
        double r_prev = alpha;  // mu_0 / mu_1 = 1 / (1 / alpha)
        for (int it = 0; it < max_it; ++it) {
            // mu = (2 / alpha) * mu_p - mu_pp  =>  mu_p / mu = alpha / (2 - alpha * r_prev)
            const double inv = 1.0 / (2.0 - alpha * r_prev);
            const double r = alpha * inv;        // mu_p / mu
            const double ratio_pp = r_prev * r;  // mu_pp / mu
            const double* current = iterates[at].memptr();
            arma::mat& next = iterates[(at + 1) % 3];
            multiply(current, 2.0 * r, next);
            const double change = add(next, -ratio_pp, previous, 2.0 * inv * teleport, current);
            r_prev = r;
            previous = current;
            at = (at + 1) % 3;
            if (change < tol) break;
        }

        arma::mat& result = iterates[at];
        const std::int64_t size = n_ * static_cast<std::int64_t>(k_);
        if (!any_negative(x0_, size, pol_)) {
            double* x = result.memptr();
            for_blocks(size, pol_, [&](std::int64_t, std::int64_t begin, std::int64_t end) {
                for (std::int64_t e = begin; e < end; ++e) x[e] = std::max(x[e], 0.0);
            });
        }
        return std::move(result);
    }

private:
    // Y = scale * P X
    void multiply(const double* x, double scale, arma::mat& Y) {
        for_blocks(n_, pol_, [&](std::int64_t, std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                const double s = scale * P_.right[i];
                double* out = scaled_.colptr(static_cast<arma::uword>(i));
                for (arma::uword c = 0; c < k_; ++c) out[c] = s * x[i * k_ + c];
            }
        });
        actionet::kernels::spmm_rows(P_.G, scaled_, Y, pol_);
        for_blocks(n_, pol_, [&](std::int64_t, std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                double* y = Y.colptr(static_cast<arma::uword>(i));
                for (arma::uword c = 0; c < k_; ++c) y[c] *= P_.left[i];
            }
        });
        for (const arma::uword i : P_.isolated) {
            double* y = Y.colptr(i);
            for (arma::uword c = 0; c < k_; ++c) y[c] += scale * x[i * k_ + c];
        }
    }

    // Y += a * A + b * X0.  Returns the Frobenius norm of the new Y - C (0 without C).
    double add(arma::mat& Y, double a, const double* A, double b, const double* C) {
        const arma::vec squares = sum_cells(n_, 1, pol_, [&](std::int64_t i, double* sum) {
            const std::int64_t first = i * static_cast<std::int64_t>(k_);
            double* y = Y.colptr(static_cast<arma::uword>(i));
            for (arma::uword c = 0; c < k_; ++c) y[c] += a * A[first + c] + b * x0_[first + c];
            if (C == nullptr) return;
            for (arma::uword c = 0; c < k_; ++c) sum[0] += (y[c] - C[first + c]) * (y[c] - C[first + c]);
        });
        return std::sqrt(squares[0]);
    }

    const PreparedGraph& P_;
    const double* x0_;
    arma::uword k_;
    std::int64_t n_;
    const ExecutionPolicy& pol_;
    arma::mat scaled_;  // the right factor of each product
};

} // anon namespace

namespace actionet {

    PreparedGraph prepareGraph(const SparseView& G, int norm_method, const ExecutionPolicy& pol) {
        kernels::check_sparse_input(G, "prepareGraph");
        throw_if(G.rows != G.cols, "prepareGraph: the graph must be square, got ", G.rows, " x ", G.cols);
        throw_if(norm_method < 0 || norm_method > 2, "Invalid 'norm_method'");

        PreparedGraph P;
        P.G = G;
        const auto n = static_cast<arma::uword>(G.rows);
        P.left.ones(n);
        P.right.ones(n);

        arma::vec col_sums;
        if (norm_method == 2) {
            col_sums = kernels::col_sums(G, pol);
            P.left = inverse_root_or_one(kernels::row_sums(G, pol));
            P.right = inverse_root_or_one(col_sums);
        } else {
            with_absolute_values(G, pol, [&](const SparseView& A) {
                col_sums = kernels::col_sums(A, pol);
                if (norm_method == 0) {
                    P.right = inverse_or_one(col_sums);
                    P.isolated = arma::find(col_sums == 0);
                } else {
                    const arma::vec row_sums = kernels::row_sums(A, pol);
                    P.left = inverse_or_one(row_sums);
                    P.isolated = arma::find(row_sums == 0);
                }
            });
        }
        P.sinks = arma::find(col_sums <= 0);
        return P;
    }

    arma::mat diffuse(const PreparedGraph& P, const DenseView& X0, const DiffusionParams& params,
                      const ExecutionPolicy& pol) {
        validate(X0, "diffuse");
        throw_if(P.G.rows != P.G.cols, "diffuse: the graph must be square, got ", P.G.rows, " x ", P.G.cols);
        throw_if(X0.rows != P.G.rows, "diffuse: the scores have ", X0.rows, " rows, but the graph has ", P.G.rows,
                 " nodes");
        const auto n = static_cast<arma::uword>(X0.rows);
        throw_if(P.left.n_elem != n || P.right.n_elem != n, "diffuse: PreparedGraph scaling vectors (", P.left.n_elem,
                 ", ", P.right.n_elem, ") do not match graph size ", n);
        throw_if(!(params.alpha >= 0.0 && params.alpha <= 1.0), "'alpha' must be in [0, 1]");

        const auto k = static_cast<arma::uword>(X0.cols);
        if (k == 0 || n == 0 || params.alpha == 0.0) return materialize(X0.t(), pol);

        arma::mat owned;
        const double* x0 = static_cast<const double*>(X0.data);
        if (X0.dtype != DType::F64 || !X0.c_contiguous()) {
            owned = materialize(X0.t(), pol);
            x0 = owned.memptr();
        }
        Diffusion iteration(P, x0, k, pol);
        return params.approx ? iteration.chebyshev(params.alpha, params.max_it, params.tol)
                             : iteration.power(params.alpha, params.max_it, params.tol);
    }

    namespace {
    arma::mat diffuse_arma(const arma::sp_mat& G, const arma::mat& X0, const DiffusionParams& params, int norm_method,
                           const ExecutionPolicy& pol) {
        const PreparedGraph P = prepareGraph(view_of(G), norm_method, pol);
        const arma::mat by_cell = diffuse(P, view_of(X0), params, pol);
        return materialize(view_of(by_cell).t(), pol);
    }
    } // namespace

    template <>
    arma::mat computeNetworkDiffusion<arma::mat>(const arma::sp_mat& G, const arma::mat& X0, double alpha, int max_it,
                                                 int thread_no, bool approx, int norm_method, double tol) {
        return diffuse_arma(G, X0, {alpha, max_it, approx, tol}, norm_method, policy_from_thread_no(thread_no));
    }

    template <>
    arma::mat computeNetworkDiffusion<arma::sp_mat>(const arma::sp_mat& G, const arma::sp_mat& X0, double alpha,
                                                    int max_it, int thread_no, bool approx, int norm_method,
                                                    double tol) {
        return diffuse_arma(G, arma::mat(X0), {alpha, max_it, approx, tol}, norm_method,
                            policy_from_thread_no(thread_no));
    }

} // namespace actionet
