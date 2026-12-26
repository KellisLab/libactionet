#include "action/action_main.hpp"
#include "action/action_decomp.hpp"
#include "action/action_post.hpp"
#include "core/parallel.hpp"
#include "core/views_arma.hpp"

#include <cmath>

namespace actionet {
    namespace {
        template <class T>
        void l1_normalize_cells(const DenseView& S_r, arma::mat& out, const ExecutionPolicy& pol) {
            constexpr int64_t kCellsPerTask = 1024;
            const T* values = static_cast<const T*>(S_r.data);
            const int64_t n_tasks = (S_r.rows + kCellsPerTask - 1) / kCellsPerTask;
            ExecutionPolicy task_pol = pol;
            task_pol.n_threads = pol.resolved_threads(static_cast<int>(n_tasks));
            parallel_for_safe(0, n_tasks, task_pol, Schedule::Static(), [&](std::ptrdiff_t t) {
                const int64_t end = std::min(S_r.rows, (t + 1) * kCellsPerTask);
                for (int64_t i = t * kCellsPerTask; i < end; ++i) {
                    const T* cell = values + i * S_r.rs;
                    double* dst = out.colptr(static_cast<arma::uword>(i));
                    double norm = 0.0;
                    // In order, and no `omp simd reduction`: see the header.
                    for (int64_t j = 0; j < S_r.cols; ++j) {
                        dst[j] = static_cast<double>(cell[j * S_r.cs]);
                        norm += std::abs(dst[j]);
                    }
                    if (norm == 0.0) continue;
                    for (int64_t j = 0; j < S_r.cols; ++j) dst[j] /= norm;
                }
            });
        }
    } // namespace

    arma::mat l1NormalizeCells(const DenseView& S_r, const ExecutionPolicy& pol) {
        validate(S_r, "l1NormalizeCells");
        arma::mat out(static_cast<arma::uword>(S_r.cols), static_cast<arma::uword>(S_r.rows), arma::fill::none);
        if (S_r.size() == 0) return out;
        switch (S_r.dtype) {
            case DType::F32: l1_normalize_cells<float>(S_r, out, pol); break;
            case DType::F64: l1_normalize_cells<double>(S_r, out, pol); break;
            case DType::I32: l1_normalize_cells<int32_t>(S_r, out, pol); break;
            case DType::I64: l1_normalize_cells<int64_t>(S_r, out, pol); break;
            case DType::U32: l1_normalize_cells<uint32_t>(S_r, out, pol); break;
            case DType::U64: l1_normalize_cells<uint64_t>(S_r, out, pol); break;
        }
        return out;
    }

    ACTIONResult runACTION_internal(const DenseView& S_r, const ACTIONOptions& opt, const ExecutionPolicy& pol) {
        // cancellation_point() reads the thread's token; pol may carry an explicit one.
        const CancellationScope scope(effective_token(pol));

        // The pipeline is column-oriented: dimensions x cells, which is the transpose of S_r
        // and, for row-major S_r, the same buffer.
        const DenseView view = S_r.t();
        const bool in_place = view.dtype == DType::F64 && view.f_contiguous();
        const arma::mat S_r_dxn = opt.prenormalize ? l1NormalizeCells(S_r, pol)
                                  : in_place       ? alias_const(view)
                                                   : materialize(view, pol);

        // C stays sparse until the end: dense, it would be as large as H.
        ACTIONLevels trace = decomposeLevels(S_r_dxn, opt.k_min, opt.k_max, opt.max_it, opt.tol, pol);
        cancellation_point();

        ResCollectArchSparse pruned = collectArchetypes(trace.C_stacked, std::move(trace.H_stacked), opt.spec_th,
                                                        opt.min_obs, pol);
        cancellation_point();

        ResMergeArchSparse merged = mergeArchetypes(S_r_dxn, pruned.C_stacked, pruned.H_stacked, pol);

        ACTIONResult out;
        out.k_min = trace.k_min;
        out.k_max = trace.k_max;
        out.H_stacked = std::move(pruned.H_stacked);
        out.H_merged = std::move(merged.H_merged);
        if (opt.return_c_matrices) {
            out.C_stacked = arma::mat(pruned.C_stacked);
            out.C_merged = arma::mat(merged.C_merged);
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
