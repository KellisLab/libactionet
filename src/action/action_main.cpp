#include "action/action_main.hpp"
#include "action/action_decomp.hpp"
#include "action/action_post.hpp"
#include "core/parallel.hpp"
#include "core/views_arma.hpp"

namespace actionet {
    ACTIONResult runACTION_internal(const DenseView& S_r, const ACTIONOptions& opt, const ExecutionPolicy& pol) {
        // cancellation_point() reads the thread's token; pol may carry an explicit one.
        const CancellationScope scope(effective_token(pol));

        // The pipeline is column-oriented: dimensions x cells, which is the transpose of S_r
        // and, for row-major S_r, the same buffer.
        const DenseView view = S_r.t();
        const bool in_place = view.dtype == DType::F64 && view.f_contiguous();
        const arma::mat S_r_dxn = in_place ? alias_const(view) : materialize(view, pol);

        ResACTION trace = decompACTION(S_r_dxn, opt.k_min, opt.k_max, opt.max_it, opt.tol, pol);
        cancellation_point();

        ResCollectArch pruned = collectArchetypes(std::move(trace.C_stacked), std::move(trace.H_stacked),
                                                  opt.spec_th, opt.min_obs, pol);
        cancellation_point();

        ResMergeArch merged = mergeArchetypes(S_r_dxn, pruned.C_stacked, pruned.H_stacked, pol);

        ACTIONResult out;
        out.k_min = trace.k_min;
        out.k_max = trace.k_max;
        out.H_stacked = std::move(pruned.H_stacked);
        out.H_merged = std::move(merged.H_merged);
        if (opt.return_c_matrices) {
            out.C_stacked = std::move(pruned.C_stacked);
            out.C_merged = std::move(merged.C_merged);
        }
        out.assigned_archetypes = std::move(merged.assigned_archetypes);
        return out;
    }

    arma::field<arma::mat> runACTION(const arma::mat& S_r, int k_min, int k_max, int max_it, double tol, double spec_th,
                                     int min_obs, int thread_no, bool return_c_matrices) {
        ACTIONOptions opt;
        opt.k_min = k_min;
        opt.k_max = k_max;
        opt.max_it = max_it;
        opt.tol = tol;
        opt.spec_th = spec_th;
        opt.min_obs = min_obs;
        opt.return_c_matrices = return_c_matrices;

        ACTIONResult res = runACTION_internal(view_of(S_r), opt, policy_from_thread_no(thread_no));

        arma::field<arma::mat> out(5);
        out(0) = res.H_stacked.t();
        res.H_stacked.reset();
        out(1) = std::move(res.C_stacked);
        out(2) = res.H_merged.t();
        res.H_merged.reset();
        out(3) = std::move(res.C_merged);
        out(4) = arma::conv_to<arma::mat>::from(res.assigned_archetypes);
        return out;
    }
} // namespace actionet
