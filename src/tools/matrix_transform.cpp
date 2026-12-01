#include "tools/matrix_transform.hpp"
#include "utils_internal/utils_stats.hpp"

// Additional arma::sp_mat-only parameters for normalizeGraph(): fill_diag_if_empty, fill_val,
// out_sums (optional non-owning pointer, filled with the pre-normalization sum_vec).
// Return type is a reference, MODIFIES IN PLACE
arma::sp_mat& normalize_matrix_internal(arma::sp_mat& X, const unsigned int p, const unsigned int dim,
                                       const bool fill_diag_if_empty = false, const double fill_val = 1.0,
                                       arma::vec* out_sums = nullptr) {
    if (p > 1) {
        stderr_printf("`p` ignored for sparse input");
    }

    arma::vec sum_vec = (dim == 0) ? arma::zeros(X.n_cols) : arma::zeros(X.n_rows);

    if (dim == 0) {
        for (arma::sp_mat::const_iterator it = X.begin(); it != X.end(); ++it) {
            sum_vec[it.col()] += std::abs(*it);
        }
    }
    else {
        for (arma::sp_mat::const_iterator it = X.begin(); it != X.end(); ++it) {
            sum_vec[it.row()] += std::abs(*it);
        }
    }

    if (out_sums != nullptr) {
        *out_sums = sum_vec;
    }

    arma::uvec zidx = arma::find(sum_vec == 0);
    sum_vec.transform([](double val) { return (val == 0 ? 1 : val); });

    if (dim == 0) {
        for (arma::sp_mat::iterator it = X.begin(); it != X.end(); ++it) {
            const double w = sum_vec[it.col()];
            (*it) /= w;
        }
    }
    else {
        for (arma::sp_mat::iterator it = X.begin(); it != X.end(); ++it) {
            const double w = sum_vec[it.row()];
            (*it) /= w;
        }
    }

    // Inserting missing entries one at a time copies X into Armadillo's
    // std::map cache; a sparse add merges the CSC arrays instead.
    if (fill_diag_if_empty && zidx.n_elem > 0) {
        arma::umat locations(2, zidx.n_elem);
        locations.row(0) = zidx.t();
        locations.row(1) = zidx.t();
        const arma::vec values(zidx.n_elem, arma::fill::value(fill_val));
        X += arma::sp_mat(locations, values, X.n_rows, X.n_cols);
    }

    return X;
}

arma::mat normalize_matrix_internal(arma::mat X, unsigned int p, unsigned int dim) {
    if (dim != 0 && dim != 1) {
        throw std::invalid_argument("Invalid dimension");
    }

    X = arma::normalise(X, p, dim);

    return (X);
}

arma::mat scale_matrix_internal(arma::mat S, const arma::vec& v, unsigned int dim) {
    if (dim == 1) {
        S.each_col() %= v;
    }
    else {
        S.each_row() %= v.t();
    }

    return (S);
}


arma::sp_mat scale_matrix_internal(arma::sp_mat S, const arma::vec& v, unsigned int dim) {
    arma::sp_mat::iterator it = S.begin();
    const arma::sp_mat::iterator it_end = S.end();

    if (dim == 1) {
        for (; it != it_end; ++it) {
            (*it) *= v[it.row()];
        }
    }
    else {
        for (; it != it_end; ++it) {
            (*it) *= v[it.col()];
        }
    }

    return (S);
}

namespace actionet {
    template <typename T>
    T normalizeMatrix(T& X, unsigned int p, unsigned int dim) {
        if (dim != 0 && dim != 1) {
            throw std::invalid_argument("Invalid dimension");
        }
        if (p > 0) {
            X = normalize_matrix_internal(X, p, dim);
        }

        return (X);
    }

    template arma::mat normalizeMatrix<arma::mat>(arma::mat& X, unsigned int p, unsigned int dim);
    template arma::sp_mat normalizeMatrix<arma::sp_mat>(arma::sp_mat& X, unsigned int p, unsigned int dim);

    template <typename T>
    T scaleMatrix(T& X, arma::vec& v, unsigned int dim) {
        size_t mat_dim = (dim == 0) ? X.n_cols : X.n_rows;

        if (mat_dim != v.n_elem) {
            throw std::invalid_argument("Sizes of 'S' and 'v' do not match for given 'dim'");
        }

        X = scale_matrix_internal(X, v, dim);

        return (X);
    }

    template arma::mat scaleMatrix<arma::mat>(arma::mat& X, arma::vec& v, unsigned int dim);
    template arma::sp_mat scaleMatrix<arma::sp_mat>(arma::sp_mat& X, arma::vec& v, unsigned int dim);

    namespace {
    // Shared implementation for both normalizeGraph overloads.
    // When out_col_sums != nullptr, it is filled with the pre-normalization
    // column sums of G. norm_method 0/1 dispatches to normalize_matrix_internal
    // (which computes column-sums directly when norm_method == 0, and row-sums
    // when norm_method == 1; the column-sum recovery for the row-normalize
    // path takes a small dedicated pass).
    void normalizeGraph_impl_(arma::sp_mat& G, int norm_method, arma::vec* out_col_sums) {
        switch (norm_method) {
            case 0: // Column-normalize
            {
                normalize_matrix_internal(G, 1, /*dim=*/0, true, 1.0, out_col_sums);
            }
            break;
            case 1: // Row-normalize
            {
                if (out_col_sums != nullptr) {
                    arma::vec col_sums = arma::zeros(G.n_cols);
                    for (arma::sp_mat::const_iterator it = G.begin(); it != G.end(); ++it) {
                        col_sums[it.col()] += std::abs(*it);
                    }
                    *out_col_sums = std::move(col_sums);
                }
                normalize_matrix_internal(G, 1, /*dim=*/1, true, 1.0, nullptr);
            }
            break;
            case 2: // Symmetrize
            {
                arma::vec row_sums = arma::zeros(G.n_rows);
                arma::vec col_sums = arma::zeros(G.n_cols);

                arma::sp_mat::iterator it = G.begin();
                arma::sp_mat::iterator it_end = G.end();

                for (; it != it_end; ++it) {
                    col_sums[it.col()] += (*it);
                    row_sums[it.row()] += (*it);
                }

                if (out_col_sums != nullptr) {
                    *out_col_sums = col_sums;
                }

                row_sums.transform([](double val) { return (val == 0 ? 1 : val); });
                col_sums.transform([](double val) { return (val == 0 ? 1 : val); });

                for (it = G.begin(); it != G.end(); ++it) {
                    double w = std::sqrt(row_sums[it.row()] * col_sums[it.col()]);
                    (*it) /= w;
                }
            }
            break;
            default:
                throw std::invalid_argument("Invalid 'norm_method'");
        }
    }
    } // anonymous namespace

    // Graph pre-normalization for PageRank
    // norm_method 0/1 is standard unit normalization columns/rows with edge-cases.
    // norm_method 2 symmetrizes graph, i.e. colsums == rowsums.
    void normalizeGraph(arma::sp_mat& G, int norm_method) {
        normalizeGraph_impl_(G, norm_method, /*out_col_sums=*/nullptr);
    }

    void normalizeGraph(arma::sp_mat& G, int norm_method, arma::vec& col_sums_out) {
        normalizeGraph_impl_(G, norm_method, &col_sums_out);
    }

    arma::mat normalize_scores(arma::mat scores, int method, int thread_no) {
        arma::mat normalized_scores(size(scores));
        switch (method) {
            case 0: // none
            {
                normalized_scores = scores;
                break;
            }
            case 1: // zscore
            {
                normalized_scores = zscore(scores, 0, thread_no);
                break;
            }
            case 2: // robust_zscore
            {
                normalized_scores = robust_zscore(scores, 0, thread_no);
                break;
            }
            case 3: // mean centering
            {
                normalized_scores = mean_center(scores);
                break;
            }
            default:
                stderr_printf("Unknown normalization method (%d)\n", method);
                FLUSH;
                normalized_scores = scores;
        }
        return (normalized_scores);
    }
} // namespace actionet
