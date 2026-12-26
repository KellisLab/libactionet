#include "action/action_main.hpp"
#include "action/action_decomp.hpp"
#include "action/action_post.hpp"
#include "core/parallel.hpp"

namespace actionet {
    ACTIONResult runACTION_internal(const arma::mat& S_r_dxn, const ACTIONOptions& opt, const ExecutionPolicy& pol) {
        // cancellation_point() reads the thread's token; pol may carry an explicit one.
        const CancellationScope scope(effective_token(pol));

        ResACTION trace = decompACTION(S_r_dxn, opt.k_min, opt.k_max, opt.max_it, opt.tol, pol);
        cancellation_point();

        ResCollectArch pruned = collectArchetypes(trace.C_stacked, trace.H_stacked, opt.spec_th, opt.min_obs);
        // Done with the full stacked buffers; free them so mergeArchetypes doesn't peak
        // alongside both the full and the retained copies.
        trace.C_stacked.reset();
        trace.H_stacked.reset();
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

        ACTIONResult res = runACTION_internal(S_r.t(), opt, policy_from_thread_no(thread_no));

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
