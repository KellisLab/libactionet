// Neighbor search with the vendored hnswlib, for `build_network`
#ifndef ACTIONET_HNSW_IMP_HPP
#define ACTIONET_HNSW_IMP_HPP

#include "libactionet_config.hpp"
#include "core/parallel.hpp"
#include "hnswlib/hnswlib.h"
#include "_hnsw_jensen_shannon.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

static_assert(std::is_integral_v<hnswlib::labeltype>, "HNSW labels must remain integral");

// Functions: Must be header only. hnsw is allergic to implementation. Will break linking.

namespace actionet {

// (distance, cell), nearest first.
using Candidates = std::vector<std::pair<float, hnswlib::labeltype>>;

// An index over the rows of a reader, and the only query loop of build_network.  A
// different (for example accelerated) search would replace this class: insert() once,
// then for_each_query().
//
// Reader: const float* load_row(std::size_t i, std::vector<float>& scratch) const, for
// rows of `storage_dim` floats, the first `dim` of which are coordinates (for jsd, see
// jsd_finish_row for the others).  scratch belongs to the calling thread.
class NeighborSearch {
public:
    NeighborSearch(const std::string& distance_metric, std::size_t n_cells, std::size_t dim, std::size_t storage_dim,
                   std::size_t M, std::size_t ef_construction, std::size_t ef)
        : n_cells_(n_cells), clamp_(distance_metric == "jsd"), space_(make_space(distance_metric, dim, storage_dim)),
          index_(std::make_unique<hnswlib::HierarchicalNSW<float>>(space_.get(), n_cells, M, ef_construction)) {
        index_->setEf(ef);
    }

    // Inserts every row.  On several threads, the index depends on their timing, so a
    // deterministic policy uses one.
    template <class Reader>
    void insert(const Reader& reader, const ExecutionPolicy& pol) {
        const auto n = static_cast<long long>(n_cells_);
        const int n_threads = pol.deterministic ? 1 : pol.resolved_threads(n);
        ParallelGuard guard(pol);
        #pragma omp parallel num_threads(n_threads)
        {
            ParallelGuard::Worker w(guard);
            std::vector<float> scratch;
            #pragma omp for nowait schedule(static)
            for (long long i = 0; i < n; ++i) {
                w.run([&] {
                    const auto cell = static_cast<std::size_t>(i);
                    index_->addPoint(reader.load_row(cell, scratch), cell);
                });
            }
            w.finish();
        }
        guard.rethrow();
    }

    // visit(cell, candidates, thread) with up to k + 1 cells near each cell, itself excluded.
    template <class Reader, class Visit>
    void for_each_query(const Reader& reader, std::size_t k, const ExecutionPolicy& pol, Visit&& visit) const {
        const auto n = static_cast<long long>(n_cells_);
        const int n_threads = pol.resolved_threads(n);
        const std::size_t query_k = std::min(n_cells_, k + 1);
        ParallelGuard guard(pol);
        #pragma omp parallel num_threads(n_threads)
        {
            ParallelGuard::Worker w(guard);
            std::vector<float> scratch;
            Candidates candidates;
            candidates.reserve(query_k);
            #pragma omp for nowait schedule(dynamic, 64)
            for (long long i = 0; i < n; ++i) {
                w.run([&] {
                    const auto cell = static_cast<std::size_t>(i);
                    auto heap = index_->searchKnn(reader.load_row(cell, scratch), query_k);
                    candidates.clear();
                    for (; !heap.empty(); heap.pop()) {
                        // By label: a duplicate of the cell may be found before it.
                        if (static_cast<std::size_t>(heap.top().second) != cell) candidates.push_back(heap.top());
                    }
                    std::reverse(candidates.begin(), candidates.end());  // the heap yields the farthest first
                    if (clamp_) {
                        for (auto& c : candidates) c.first = std::max(0.0f, std::min(1.0f, c.first));
                    }
                    visit(cell, candidates, omp_get_thread_num());
                });
            }
            w.finish();
        }
        guard.rethrow();
    }

private:
    static std::unique_ptr<hnswlib::SpaceInterface<float>> make_space(const std::string& distance_metric,
                                                                      std::size_t dim, std::size_t storage_dim) {
        if (distance_metric == "jsd") return std::make_unique<hnswlib::JSDSpace>(dim, storage_dim);
        if (distance_metric == "l2") return std::make_unique<hnswlib::L2Space>(storage_dim);
        return std::make_unique<hnswlib::InnerProductSpace>(storage_dim);
    }

    std::size_t n_cells_;
    bool clamp_;  // Jensen-Shannon distances lie in [0, 1] up to rounding
    std::unique_ptr<hnswlib::SpaceInterface<float>> space_;  // the index keeps a pointer to its parameters
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> index_;
};

} // namespace actionet

#endif //ACTIONET_HNSW_IMP_HPP
