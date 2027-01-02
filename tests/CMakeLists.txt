## libactionet tests
##
## Build: cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build
## Run:   ctest --test-dir build   (or any ./build/tests/test_* binary)

if (NOT TARGET actionet)
    message(FATAL_ERROR "libactionet tests must be built alongside the actionet target")
endif ()

add_executable(test_xicor_enrichment test_xicor_enrichment.cpp)
target_link_libraries(test_xicor_enrichment PRIVATE actionet)
add_test(NAME xicor_enrichment COMMAND test_xicor_enrichment)

# Includes internal headers, which need the library's private include paths
# (e.g. the CBLAS headers).
add_executable(test_index_overflow test_index_overflow.cpp)
target_link_libraries(test_index_overflow PRIVATE actionet)
target_include_directories(test_index_overflow
    PRIVATE
        $<TARGET_PROPERTY:actionet,INCLUDE_DIRECTORIES>)
add_test(NAME index_overflow COMMAND test_index_overflow)

add_executable(test_action_decomp test_action_decomp.cpp)
target_link_libraries(test_action_decomp PRIVATE actionet)
add_test(NAME action_decomp COMMAND test_action_decomp)

# Includes internal headers (see test_index_overflow).
add_executable(test_active_set test_active_set.cpp)
target_link_libraries(test_active_set PRIVATE actionet)
target_include_directories(test_active_set
    PRIVATE
        $<TARGET_PROPERTY:actionet,INCLUDE_DIRECTORIES>)
add_test(NAME active_set COMMAND test_active_set)

add_executable(test_action_post test_action_post.cpp)
target_link_libraries(test_action_post PRIVATE actionet)
add_test(NAME action_post COMMAND test_action_post)

add_executable(test_graph_diagonal_fill test_graph_diagonal_fill.cpp)
target_link_libraries(test_graph_diagonal_fill PRIVATE actionet)
add_test(NAME graph_diagonal_fill COMMAND test_graph_diagonal_fill)

add_executable(test_hnsw_insert test_hnsw_insert.cpp)
target_link_libraries(test_hnsw_insert PRIVATE actionet)
add_test(NAME hnsw_insert COMMAND test_hnsw_insert)

# Includes a private header of src/network.
add_executable(test_jsd_distance test_jsd_distance.cpp)
target_link_libraries(test_jsd_distance PRIVATE actionet)
target_include_directories(test_jsd_distance PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src/network)
add_test(NAME jsd_distance COMMAND test_jsd_distance)

add_executable(test_neighbor_graph test_neighbor_graph.cpp)
target_link_libraries(test_neighbor_graph PRIVATE actionet)
add_test(NAME neighbor_graph COMMAND test_neighbor_graph)

add_executable(test_parallel_safe test_parallel_safe.cpp)
target_link_libraries(test_parallel_safe PRIVATE actionet)
add_test(NAME parallel_safe COMMAND test_parallel_safe)

add_executable(test_views test_views.cpp)
target_link_libraries(test_views PRIVATE actionet)
add_test(NAME views COMMAND test_views)

add_executable(test_decomp_utils test_decomp_utils.cpp)
target_link_libraries(test_decomp_utils PRIVATE actionet)
add_test(NAME decomp_utils COMMAND test_decomp_utils)

add_executable(test_kernel_correction test_kernel_correction.cpp)
target_link_libraries(test_kernel_correction PRIVATE actionet)
add_test(NAME kernel_correction COMMAND test_kernel_correction)

add_executable(test_sparse_kernels test_sparse_kernels.cpp)
target_link_libraries(test_sparse_kernels PRIVATE actionet)
add_test(NAME sparse_kernels COMMAND test_sparse_kernels)

add_executable(test_dense_kernels test_dense_kernels.cpp)
target_link_libraries(test_dense_kernels PRIVATE actionet)
add_test(NAME dense_kernels COMMAND test_dense_kernels)

add_executable(test_svd_lanczos test_svd_lanczos.cpp)
target_link_libraries(test_svd_lanczos PRIVATE actionet)
add_test(NAME svd_lanczos COMMAND test_svd_lanczos)

# Header-only and free of HDF5: built in every configuration.
add_executable(test_block_planner test_block_planner.cpp)
target_link_libraries(test_block_planner PRIVATE actionet)
add_test(NAME block_planner COMMAND test_block_planner)

# The UMAP layout engine (layoutUmap). Includes its private headers in src/visualization, and
# utils_internal for the test data's normal draws.
add_executable(test_umap_layout test_umap_layout.cpp)
target_link_libraries(test_umap_layout PRIVATE actionet)
target_include_directories(test_umap_layout
    PRIVATE
        $<TARGET_PROPERTY:actionet,INCLUDE_DIRECTORIES>
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/visualization)
add_test(NAME umap_layout COMMAND test_umap_layout)

# Benchmark, not a test: the engine's power s^(b-1) against std::pow. ./bench_umap_power [b] [reps]
add_executable(bench_umap_power bench_umap_power.cpp)
target_link_libraries(bench_umap_power PRIVATE actionet)
target_include_directories(bench_umap_power
    PRIVATE
        $<TARGET_PROPERTY:actionet,INCLUDE_DIRECTORIES>
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/visualization)

# Benchmark, not a test: ./bench_sparse_kernels --help
add_executable(bench_sparse_kernels bench_sparse_kernels.cpp)
target_link_libraries(bench_sparse_kernels PRIVATE actionet)

if (LIBACTIONET_ENABLE_HDF5)
    add_executable(test_h5ad_matrix_io test_h5ad_matrix_io.cpp)
    target_link_libraries(test_h5ad_matrix_io PRIVATE actionet)
    add_test(NAME h5ad_matrix_io COMMAND test_h5ad_matrix_io)

    # Guarded HDF5 sections, the readers of the backed operators, one file open
    # per operator. Includes a private header of src/io/backed_h5ad.
    add_executable(test_backed_h5_layer test_backed_h5_layer.cpp)
    target_link_libraries(test_backed_h5_layer PRIVATE actionet)
    target_include_directories(test_backed_h5_layer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src/io/backed_h5ad)
    add_test(NAME backed_h5_layer COMMAND test_backed_h5_layer)

    # Decode of one block of a backed sparse matrix, on raw buffers (no file).
    # Includes a private header of src/io/backed_h5ad.
    add_executable(test_block_decode test_block_decode.cpp)
    target_link_libraries(test_block_decode PRIVATE actionet)
    target_include_directories(test_block_decode PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src/io/backed_h5ad)
    add_test(NAME block_decode COMMAND test_block_decode)

    # The thread that reads the next block of a pass. Includes a private header
    # of src/io/backed_h5ad.
    add_executable(test_read_ahead test_read_ahead.cpp)
    target_link_libraries(test_read_ahead PRIVATE actionet)
    target_include_directories(test_read_ahead PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src/io/backed_h5ad)
    add_test(NAME read_ahead COMMAND test_read_ahead)

    # What the readers ask the disk for ahead of their reads. Includes private headers
    # of src/io/backed_h5ad; replaces posix_fadvise and pread on Linux.
    add_executable(test_read_hints test_read_hints.cpp)
    target_link_libraries(test_read_hints PRIVATE actionet)
    target_include_directories(test_read_hints PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src/io/backed_h5ad)
    add_test(NAME read_hints COMMAND test_read_hints)

    # The resident store of the backed sparse operator. Replaces the aligned
    # operator new of its program, to make an allocation for the store fail.
    add_executable(test_backed_resident test_backed_resident.cpp)
    target_link_libraries(test_backed_resident PRIVATE actionet)
    add_test(NAME backed_resident COMMAND test_backed_resident)

    # The writers of persisted matrices: float32 conversion, value loops, pacing of
    # the writeback, failed writes. Includes a private header of
    # src/io/backed_h5ad; replaces fsync,
    # sync_file_range and pwrite on Linux.
    add_executable(test_persist_blocks test_persist_blocks.cpp)
    target_link_libraries(test_persist_blocks PRIVATE actionet)
    target_include_directories(test_persist_blocks PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src/io/backed_h5ad)
    add_test(NAME persist_blocks COMMAND test_persist_blocks)

    # Benchmark, not a test: ./bench_lanczos_block_size --help
    add_executable(bench_lanczos_block_size bench_lanczos_block_size.cpp)
    target_link_libraries(bench_lanczos_block_size PRIVATE actionet)
endif ()
