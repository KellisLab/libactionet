## libactionet tests
##
## Build: cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build
## Run:   ctest --test-dir build   (or any ./build/tests/test_* binary)

if (NOT TARGET actionet)
    message(FATAL_ERROR "libactionet tests must be built alongside the actionet target")
endif ()

add_executable(test_xicor_enrichment test_xicor_enrichment.cpp)
target_link_libraries(test_xicor_enrichment PRIVATE actionet)
target_include_directories(test_xicor_enrichment
    PRIVATE
        "${actionet_SOURCE_DIR}/include"
        "${actionet_SOURCE_DIR}/include/extern/armadillo"
        "${actionet_SOURCE_DIR}/include/extern")
add_test(NAME xicor_enrichment COMMAND test_xicor_enrichment)

# Includes internal headers, which need the library's private include paths
# (e.g. the CBLAS headers).
add_executable(test_index_overflow test_index_overflow.cpp)
target_link_libraries(test_index_overflow PRIVATE actionet)
target_include_directories(test_index_overflow
    PRIVATE
        "${actionet_SOURCE_DIR}/include"
        "${actionet_SOURCE_DIR}/include/extern/armadillo"
        "${actionet_SOURCE_DIR}/include/extern"
        $<TARGET_PROPERTY:actionet,INCLUDE_DIRECTORIES>)
add_test(NAME index_overflow COMMAND test_index_overflow)

add_executable(test_action_decomp test_action_decomp.cpp)
target_link_libraries(test_action_decomp PRIVATE actionet)
target_include_directories(test_action_decomp
    PRIVATE
        "${actionet_SOURCE_DIR}/include"
        "${actionet_SOURCE_DIR}/include/extern/armadillo"
        "${actionet_SOURCE_DIR}/include/extern")
add_test(NAME action_decomp COMMAND test_action_decomp)

add_executable(test_graph_diagonal_fill test_graph_diagonal_fill.cpp)
target_link_libraries(test_graph_diagonal_fill PRIVATE actionet)
target_include_directories(test_graph_diagonal_fill
    PRIVATE
        "${actionet_SOURCE_DIR}/include"
        "${actionet_SOURCE_DIR}/include/extern/armadillo"
        "${actionet_SOURCE_DIR}/include/extern")
add_test(NAME graph_diagonal_fill COMMAND test_graph_diagonal_fill)

if (LIBACTIONET_ENABLE_HDF5)
    add_executable(test_h5ad_matrix_io test_h5ad_matrix_io.cpp)
    target_link_libraries(test_h5ad_matrix_io PRIVATE actionet)
    target_include_directories(test_h5ad_matrix_io
        PRIVATE
            "${actionet_SOURCE_DIR}/include"
            "${actionet_SOURCE_DIR}/include/extern/armadillo"
            "${actionet_SOURCE_DIR}/include/extern")
    add_test(NAME h5ad_matrix_io COMMAND test_h5ad_matrix_io)
endif ()
