#include "tools/mwm.hpp"
#include <vector>

struct MWMWorkspace {
    std::vector<double> l1, l2, w;
    std::vector<int> match1, match2, v1, v2;
    std::vector<int> s, tt, deg, offset, list;

    MWMWorkspace(int n, int m, int nedges_capacity) :
        l1(n + m), l2(n + m), w(nedges_capacity + n + m),
        match1(n + m), match2(n + m),
        v1(nedges_capacity), v2(nedges_capacity),
        s(n + m), tt(n + m),
        deg(n + m), offset(n + m),
        list(nedges_capacity + n + m) {}
};

/**
 * n the number of nodes
 * m the number of nodes
 * nedges the number of edges
 * vv1 is the source for each of the nedges
 * vv2 is the target for each of the nedges
 * weight is the weight of each of the nedges
 * out1 is a vector of length at most min(n,m),
 * out2 is a vector of length at most min(n,m),
 * noutedges is the number of out edges
 */
static double MWM_driver(MWMWorkspace& ws, int n, int m, int nedges,
                          double *vv1, double *vv2, double *weight,
                          double *out1, double *out2, int *noutedges) {
    int* v1 = ws.v1.data();
    int* v2 = ws.v2.data();
    double* l1 = ws.l1.data();
    double* l2 = ws.l2.data();
    int* match1 = ws.match1.data();
    int* match2 = ws.match2.data();
    int* s = ws.s.data();
    int* tt = ws.tt.data();
    int* deg = ws.deg.data();
    int* offset = ws.offset.data();
    int* list = ws.list.data();
    double* w = ws.w.data();

    double ret, al;
    int i, j, k, p, q, r, t1, t2;

    for (i = 0; i < nedges; i++) {
        v1[i] = (int) (vv1[i] + .5);
        v2[i] = (int) (vv2[i] + .5);
    }
    for (i = 0; i < n; i++) {
        offset[i] = 0;
        deg[i] = 1;
    }
    for (i = 0; i < nedges; i++) deg[v1[i]]++;
    for (i = 1; i < n; i++) offset[i] = offset[i - 1] + deg[i - 1];
    for (i = 0; i < n; i++) deg[i] = 0;
    for (i = 0; i < nedges; i++) {
        list[offset[v1[i]] + deg[v1[i]]] = v2[i];
        w[offset[v1[i]] + deg[v1[i]]] = weight[i];
        deg[(int) v1[i]]++;
    }
    for (i = 0; i < n; i++) {
        list[offset[i] + deg[i]] = m + i;
        w[offset[i] + deg[i]] = 0;
        deg[i]++;
    }
    for (i = 0; i < n; i++) {
        l1[i] = 0;
        for (j = 0; j < deg[i]; j++) {
            if (w[offset[i] + j] > l1[i]) l1[i] = w[offset[i] + j];
        }
    }
    for (i = 0; i < n; i++) {
        match1[i] = -1;
    }
    for (i = 0; i < n + m; i++) {
        l2[i] = 0;
        match2[i] = -1;
    }
    for (i = 0; i < n; i++) {
        for (j = 0; j < n + m; j++) tt[j] = -1;
        s[p = q = 0] = i;
        for (; p <= q; p++) {
            if (match1[i] >= 0) break;
            k = s[p];
            for (r = 0; r < deg[k]; r++) {
                if (match1[i] >= 0) break;
                j = list[offset[k] + r];
                if (w[offset[k] + r] < l1[k] + l2[j] - 1e-8) continue;
                if (tt[j] < 0) {
                    s[++q] = match2[j];
                    tt[j] = k;
                    if (match2[j] < 0) {
                        for (; j >= 0;) {
                            k = match2[j] = tt[j];
                            p = match1[k];
                            match1[k] = j;
                            j = p;
                        }
                    }
                }
            }
        }
        if (match1[i] < 0) {
            al = 1e20;
            for (j = 0; j < p; j++) {
                t1 = s[j];
                for (k = 0; k < deg[t1]; k++) {
                    t2 = list[offset[t1] + k];
                    if (tt[t2] < 0 && l1[t1] + l2[t2] - w[offset[t1] + k] < al) {
                        al = l1[t1] + l2[t2] - w[offset[t1] + k];
                    }
                }
            }
            for (j = 0; j < p; j++) l1[s[j]] -= al;
            for (j = 0; j < n + m; j++)
                if (tt[j] >= 0) l2[j] += al;
            i--;
            continue;
        }
    }
    ret = 0;
    for (i = 0; i < n; i++) {
        for (j = 0; j < deg[i]; j++) {
            if (list[offset[i] + j] == match1[i]) {
                ret += w[offset[i] + j];
            }
        }
    }
    *noutedges = 0;
    for (i = 0; i < n; i++) {
        if (match1[i] < m) {
            out1[*noutedges] = i;
            out2[*noutedges] = match1[i];
            (*noutedges)++;
        }
    }

    return ret;
}

namespace actionet {

    arma::mat MWM_hungarian(const arma::mat &G) {
        int n = G.n_rows;
        int m = G.n_cols;

        arma::mat G_matched = arma::zeros(arma::size(G));

        arma::uvec idx = arma::find(G);
        if (idx.n_elem == 0) return G_matched;

        int nedges = idx.n_elem;

        MWMWorkspace ws(n, m, nedges);

        std::vector<double> vv1(nedges);
        std::vector<double> vv2(nedges);
        std::vector<double> weight(nedges);

        arma::umat subs = arma::ind2sub(arma::size(G), idx);
        for (int i = 0; i < nedges; i++) {
            weight[i] = G(idx(i));
            vv1[i] = subs(0, i);
            vv2[i] = subs(1, i);
        }

        int match_no = std::min(m, n);
        std::vector<double> ii(match_no);
        std::vector<double> jj(match_no);

        int matched_edge_no;

        MWM_driver(ws, n, m, nedges, vv1.data(), vv2.data(), weight.data(),
                   ii.data(), jj.data(), &matched_edge_no);

        for (int k = 0; k < matched_edge_no; k++) {
            G_matched(ii[k], jj[k]) = G(ii[k], jj[k]);
        }

        return G_matched;
    }

    arma::umat MWM_rank1(const arma::vec& u, const arma::vec& v, double u_threshold, double v_threshold) {

        arma::vec u_sorted = arma::sort(u, "descend");
        arma::uvec u_sorted_idx = arma::sort_index(u, "descend");

        arma::vec v_sorted = arma::sort(v, "descend");
        arma::uvec v_sorted_idx = arma::sort_index(v, "descend");

        int top_rank = std::min(arma::sum(u > u_threshold),
                                arma::sum(v > v_threshold));
        arma::umat subs(2, top_rank);

        if (top_rank == 0) return subs;

        arma::uvec rows = u_sorted_idx(arma::span(0, top_rank - 1));
        arma::uvec cols = v_sorted_idx(arma::span(0, top_rank - 1));

        subs.row(0) = (rows).t();
        subs.row(1) = (cols).t();

        return subs;
    }

}  // namespace actionet
