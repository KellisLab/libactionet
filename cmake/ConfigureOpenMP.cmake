#[=============================================================================[
ConfigureOpenMP.cmake
================================================================================
Detect and configure OpenMP support for libactionet.

This module handles cross-platform OpenMP detection with special handling for
macOS Homebrew installations, which are keg-only and not auto-discoverable.

The following variables control the behaviour of this module:

``LIBACTIONET_OPENMP_RUNTIME``
    Select OpenMP runtime: AUTO, GNU, INTEL, LLVM. An explicit runtime whose
    library is not found is a configure error once the FindOpenMP fallback
    resolves to another runtime.

``LIBACTIONET_OPENMP_CXXFLAGS``
    OpenMP CXX flags (used for R builds when provided).

``LIBACTIONET_OPENMP_LDFLAGS``
    OpenMP linker flags (used for R builds when provided).

``TARGET_ARCHITECTURE``
    Target CPU architecture (arm64, x86_64, aarch64, etc.). Used to determine
    correct Homebrew installation paths.

Outside the R SHLIB branch, the resolved runtime family is published as a
PUBLIC compile definition ``ACTIONET_OPENMP_RUNTIME_GNU``, ``_INTEL`` or
``_LLVM``, and recorded with the runtime library in the ``actionet`` target
properties ``LIBACTIONET_INFO_OPENMP_RUNTIME`` / ``LIBACTIONET_INFO_OPENMP_LIBRARY``.

]=============================================================================]

include_guard(GLOBAL)

set(LIBACTIONET_OPENMP_RUNTIME "AUTO" CACHE STRING "OpenMP runtime: AUTO, GNU, INTEL, LLVM")
set_property(CACHE LIBACTIONET_OPENMP_RUNTIME PROPERTY STRINGS AUTO GNU INTEL LLVM)
set(LIBACTIONET_OPENMP_CXXFLAGS "" CACHE STRING "OpenMP CXX flags (R builds)")
set(LIBACTIONET_OPENMP_LDFLAGS "" CACHE STRING "OpenMP linker flags (R builds)")

## Library name without directory, "-l"/"lib" prefix and shared/static suffix
## (libgomp-a34b3233.so.1.0.0 -> gomp-a34b3233, -lomp -> omp).
function(LIBACTIONET_LIBRARY_STEM out item)
    get_filename_component(_stem "${item}" NAME)
    string(REGEX REPLACE "^-l" "" _stem "${_stem}")
    string(REGEX REPLACE "^lib" "" _stem "${_stem}")
    string(REGEX REPLACE "\\.(so|dylib|a|tbd|dll|lib)(\\..*)?$" "" _stem "${_stem}")
    string(REGEX REPLACE "(\\.[0-9]+)+$" "" _stem "${_stem}")
    set(${out} "${_stem}" PARENT_SCOPE)
endfunction()

## OpenMP runtime family (GNU, INTEL, LLVM) of a library path or name, or "".
function(LIBACTIONET_OPENMP_FAMILY_OF out item)
    libactionet_library_stem(_stem "${item}")
    set(_family "")
    if (_stem MATCHES "^gomp([-.]|$)")
        set(_family "GNU")
    elseif (_stem MATCHES "^iomp5([-.]|$)")
        set(_family "INTEL")
    elseif (_stem MATCHES "^omp([-.]|$)")
        set(_family "LLVM")
    endif ()
    set(${out} "${_family}" PARENT_SCOPE)
endfunction()

## Runtime family and library of a FindOpenMP result; falls back to the
## compiler's default runtime when the result names no runtime library.
function(LIBACTIONET_OPENMP_INFER_FROM_FINDOPENMP out_family out_library)
    set(_family "")
    set(_library "")
    foreach (_item IN LISTS OpenMP_CXX_LIBRARIES OpenMP_CXX_LIB_NAMES)
        libactionet_openmp_family_of(_item_family "${_item}")
        if (_item_family)
            set(_family "${_item_family}")
            if (IS_ABSOLUTE "${_item}")
                set(_library "${_item}")
            elseif (DEFINED OpenMP_${_item}_LIBRARY)
                set(_library "${OpenMP_${_item}_LIBRARY}")
            endif ()
            break()
        endif ()
    endforeach ()
    if (NOT _family)
        if (CMAKE_CXX_COMPILER_ID MATCHES "^Intel")
            set(_family "INTEL")
        elseif (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            set(_family "GNU")
        elseif (APPLE OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            set(_family "LLVM")
        else ()
            set(_family "GNU")
        endif ()
    endif ()
    set(${out_family} "${_family}" PARENT_SCOPE)
    set(${out_library} "${_library}" PARENT_SCOPE)
endfunction()

macro(CONFIGURE_OPENMP libtarget)
    message(NOTICE "Configuring OpenMP support")

    set(_openmp_handled FALSE)
    set(_omp_family "")
    set(_omp_library "")
    set(_omp_requested "")

    if (LIBACTIONET_BUILD_R)
        string(STRIP "${LIBACTIONET_OPENMP_CXXFLAGS}" _r_openmp_cxxflags)
        string(STRIP "${LIBACTIONET_OPENMP_LDFLAGS}" _r_openmp_ldflags)

        if (NOT _r_openmp_cxxflags STREQUAL "" OR NOT _r_openmp_ldflags STREQUAL "")
            set(_openmp_handled TRUE)
            set(OpenMP_FOUND TRUE)

            if (NOT _r_openmp_cxxflags STREQUAL "")
                if (_r_openmp_cxxflags MATCHES ";")
                    set(_r_openmp_cxxflags_list ${_r_openmp_cxxflags})
                else()
                    separate_arguments(_r_openmp_cxxflags_list NATIVE_COMMAND "${_r_openmp_cxxflags}")
                endif()
                target_compile_options(${libtarget} PRIVATE ${_r_openmp_cxxflags_list})
                set(OpenMP_CXX_FLAGS "${_r_openmp_cxxflags}")
            endif()

            if (NOT _r_openmp_ldflags STREQUAL "")
                if (_r_openmp_ldflags MATCHES ";")
                    set(_r_openmp_ldflags_list ${_r_openmp_ldflags})
                else()
                    separate_arguments(_r_openmp_ldflags_list NATIVE_COMMAND "${_r_openmp_ldflags}")
                endif()
                target_link_options(${libtarget} PRIVATE ${_r_openmp_ldflags_list})
            endif()

            message(STATUS "OpenMP configured from R SHLIB_OPENMP flags")
        else()
            # R SHLIB_OPENMP flags are empty - fall back to standard OpenMP detection
            # instead of disabling OpenMP entirely
            message(STATUS "R build: SHLIB_OPENMP flags empty, attempting standard OpenMP detection")
        endif()
    endif()

    if (NOT _openmp_handled AND APPLE)
        # On macOS, libomp is keg-only under Homebrew and also ships in conda
        # envs.  When CONDA_PREFIX is set we MUST link the conda copy;
        # hard-linking Homebrew's libomp while conda's copy is also loaded at
        # runtime causes duplicate-OpenMP segfaults.
        message(STATUS "Detecting OpenMP on macOS (target arch: ${TARGET_ARCHITECTURE})")

        # ── Try conda libomp first ──────────────────────────────────────────
        if (DEFINED ENV{CONDA_PREFIX})
            set(_conda_libomp "$ENV{CONDA_PREFIX}/lib/libomp.dylib")
            set(_conda_omp_h  "$ENV{CONDA_PREFIX}/include/omp.h")
            if (EXISTS "${_conda_libomp}" AND EXISTS "${_conda_omp_h}")
                message(STATUS "Found conda libomp at: $ENV{CONDA_PREFIX}")
                target_include_directories(${libtarget} PUBLIC "$ENV{CONDA_PREFIX}/include")
                target_link_libraries(${libtarget} PUBLIC "${_conda_libomp}")
                target_compile_options(${libtarget} PUBLIC -Xclang -fopenmp)
                target_link_options(${libtarget} PUBLIC -Xclang -fopenmp)
                set(OpenMP_FOUND TRUE)
                set(_omp_family "LLVM")
                set(_omp_library "${_conda_libomp}")
            else()
                message(STATUS "CONDA_PREFIX set but libomp not found there; falling through to Homebrew.")
            endif()
        endif()

        # ── Standard find_package fallback ──────────────────────────────────
        if (NOT OpenMP_FOUND)
            find_package(OpenMP QUIET)
        endif()

        # ── Homebrew fallback (non-conda native installs) ───────────────────
        if (NOT OpenMP_FOUND)
            message(STATUS "OpenMP not found via find_package, checking Homebrew libomp...")

            # Determine Homebrew prefix based on architecture
            # On Apple Silicon (arm64), Homebrew defaults to /opt/homebrew
            # On Intel (x86_64), Homebrew defaults to /usr/local
            set(HOMEBREW_LIBOMP_PATHS)

            if ("${TARGET_ARCHITECTURE}" MATCHES "arm64" OR "${TARGET_ARCHITECTURE}" MATCHES "aarch64")
                list(APPEND HOMEBREW_LIBOMP_PATHS "/opt/homebrew/opt/libomp")
                message(VERBOSE "Searching Homebrew ARM64 paths")
            elseif ("${TARGET_ARCHITECTURE}" MATCHES "x86_64")
                list(APPEND HOMEBREW_LIBOMP_PATHS "/usr/local/opt/libomp")
                message(VERBOSE "Searching Homebrew Intel x86_64 paths")
            else()
                # Unknown architecture, try both
                message(WARNING "Unknown target architecture: ${TARGET_ARCHITECTURE}. Trying common Homebrew paths.")
                list(APPEND HOMEBREW_LIBOMP_PATHS "/opt/homebrew/opt/libomp")
                list(APPEND HOMEBREW_LIBOMP_PATHS "/usr/local/opt/libomp")
            endif()

            # Iterate through possible Homebrew paths
            foreach(HOMEBREW_PATH ${HOMEBREW_LIBOMP_PATHS})
                if (EXISTS "${HOMEBREW_PATH}")
                    message(STATUS "Found Homebrew libomp at: ${HOMEBREW_PATH}")

                    # Set OpenMP library path
                    set(OpenMP_libomp_LIBRARY "${HOMEBREW_PATH}/lib/libomp.dylib")

                    # Verify library exists
                    if (NOT EXISTS "${OpenMP_libomp_LIBRARY}")
                        message(WARNING "libomp.dylib not found at ${OpenMP_libomp_LIBRARY}")
                        continue()
                    endif()

                    # Add include and library directories
                    target_include_directories(${libtarget} PUBLIC "${HOMEBREW_PATH}/include")
                    target_link_libraries(${libtarget} PUBLIC "${OpenMP_libomp_LIBRARY}")

                    # Add OpenMP compiler flags (separate -Xclang and -fopenmp)
                    target_compile_options(${libtarget} PUBLIC -Xclang -fopenmp)
                    target_link_options(${libtarget} PUBLIC -Xclang -fopenmp)

                    set(OpenMP_FOUND TRUE)
                    set(_omp_family "LLVM")
                    set(_omp_library "${OpenMP_libomp_LIBRARY}")
                    break()
                endif()
            endforeach()
        endif()
    endif()

    # Standard find_package for non-Apple systems or if not yet found
    if (NOT _openmp_handled AND NOT APPLE)
        string(TOUPPER "${LIBACTIONET_OPENMP_RUNTIME}" _omp_runtime)
        string(TOUPPER "${CMAKE_CXX_COMPILER_ID}" _omp_compiler_id)
        set(_omp_requested "${_omp_runtime}")

        set(_omp_search_paths "")
        if (DEFINED ENV{CONDA_PREFIX})
            list(APPEND _omp_search_paths "$ENV{CONDA_PREFIX}/lib")
        endif()
        if (DEFINED ENV{MKLROOT})
            list(APPEND _omp_search_paths "$ENV{MKLROOT}/lib" "$ENV{MKLROOT}/lib/intel64")
        endif()

        # Detect whether MKL is in use (from BLAS vendor, MKLROOT, or linked libs)
        set(_mkl_detected FALSE)
        if (DEFINED BLA_VENDOR AND BLA_VENDOR MATCHES "Intel")
            set(_mkl_detected TRUE)
        endif()
        if (DEFINED ENV{MKLROOT})
            set(_mkl_detected TRUE)
        endif()
        foreach (_blas_lib IN LISTS BLAS_LIBRARIES)
            if (_blas_lib MATCHES "mkl")
                set(_mkl_detected TRUE)
                break()
            endif()
        endforeach()

        # Auto runtime selection:
        # - If MKL is present and libiomp5 is available, pick Intel OMP.
        # - If MKL is present but libiomp5 is missing, fall back to GNU OMP (LLVM
        #   OMP with Clang). An mkl_rt build then selects MKL's matching
        #   threading layer when _core is imported; an explicit GNU link line
        #   needs mkl_gnu_thread.
        # - Otherwise prefer GNU (Intel with Intel compilers, LLVM with Clang).
        # Clang's OpenMP code calls the __kmpc_* entry points, which libomp and
        # libiomp5 provide and libgomp does not.
        if (_omp_runtime STREQUAL "AUTO")
            if (_mkl_detected)
                if (NOT OPENMP_IOMP5_LIBRARY)
                    find_library(OPENMP_IOMP5_LIBRARY NAMES iomp5 libiomp5 HINTS ${_omp_search_paths})
                endif()
                if (OPENMP_IOMP5_LIBRARY)
                    set(_omp_runtime "INTEL")
                    message(STATUS "AUTO OpenMP: MKL detected with libiomp5 available; selecting INTEL runtime.")
                elseif (_omp_compiler_id STREQUAL "CLANG")
                    set(_omp_runtime "LLVM")
                    message(STATUS "AUTO OpenMP: MKL detected without libiomp5, Clang compiler; selecting LLVM runtime.")
                else()
                    set(_omp_runtime "GNU")
                    message(STATUS "AUTO OpenMP: MKL detected without libiomp5; selecting GNU runtime.")
                endif()
            elseif (_omp_compiler_id MATCHES "INTEL")
                set(_omp_runtime "INTEL")
                message(STATUS "AUTO OpenMP: Intel compiler detected; selecting INTEL runtime.")
            elseif (_omp_compiler_id STREQUAL "CLANG")
                set(_omp_runtime "LLVM")
                message(STATUS "AUTO OpenMP: Clang compiler detected; selecting LLVM runtime.")
            else()
                set(_omp_runtime "GNU")
                message(STATUS "AUTO OpenMP: no MKL detected; selecting GNU runtime.")
            endif()
        endif()

        if (_omp_runtime STREQUAL "GNU" AND _omp_compiler_id STREQUAL "CLANG")
            message(FATAL_ERROR
                    "LIBACTIONET_OPENMP_RUNTIME=GNU is not supported with Clang: Clang's OpenMP code calls "
                    "__kmpc_* entry points that libgomp does not provide. Use LIBACTIONET_OPENMP_RUNTIME=LLVM "
                    "(libomp) or INTEL (libiomp5).")
        endif()

        if (_omp_runtime STREQUAL "GNU")
            # GCC keeps the unversioned libgomp.so in its private library
            # directory (e.g. /usr/lib/gcc/x86_64-linux-gnu/13 on Ubuntu).
            set(_gomp_hints ${_omp_search_paths})
            execute_process(
                    COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libgomp.so
                    OUTPUT_VARIABLE _gomp_compiler_path
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET
            )
            if (IS_ABSOLUTE "${_gomp_compiler_path}")
                get_filename_component(_gomp_compiler_dir "${_gomp_compiler_path}" DIRECTORY)
                list(APPEND _gomp_hints "${_gomp_compiler_dir}")
            endif()

            find_library(OPENMP_GOMP_LIBRARY NAMES gomp HINTS ${_gomp_hints})
            if (OPENMP_GOMP_LIBRARY)
                set(OpenMP_C_FLAGS "-fopenmp")
                set(OpenMP_CXX_FLAGS "-fopenmp")
                set(OpenMP_C_LIB_NAMES "gomp")
                set(OpenMP_CXX_LIB_NAMES "gomp")
                set(OpenMP_gomp_LIBRARY "${OPENMP_GOMP_LIBRARY}")
                set(OpenMP_FOUND TRUE)

                # The driver's -fopenmp link flag adds the compiler's own runtime,
                # so it is only passed when that runtime is the selected one.
                target_compile_options(${libtarget} PUBLIC -fopenmp)
                if (_omp_compiler_id STREQUAL "GNU")
                    target_link_options(${libtarget} PUBLIC -fopenmp)
                endif()
                target_link_libraries(${libtarget} PUBLIC "${OPENMP_GOMP_LIBRARY}")
                set(_omp_family "GNU")
                set(_omp_library "${OPENMP_GOMP_LIBRARY}")
            else()
                message(WARNING "GNU OpenMP (libgomp) not found; falling back to default OpenMP detection.")
                find_package(OpenMP QUIET)
            endif()
        elseif (_omp_runtime STREQUAL "INTEL")
            find_library(OPENMP_IOMP5_LIBRARY NAMES iomp5 libiomp5 HINTS ${_omp_search_paths})
            if (OPENMP_IOMP5_LIBRARY)
                if (_omp_compiler_id MATCHES "INTEL")
                    set(_omp_compile_flag "-qopenmp")
                    set(_omp_link_flag "-qopenmp")
                else()
                    set(_omp_compile_flag "-fopenmp")
                    set(_omp_link_flag "")
                    message(STATUS "Intel OpenMP runtime (libiomp5) with ${CMAKE_CXX_COMPILER_ID}: "
                                   "supported through libiomp5's GOMP compatibility layer.")
                endif()

                set(OpenMP_C_FLAGS "${_omp_compile_flag}")
                set(OpenMP_CXX_FLAGS "${_omp_compile_flag}")
                set(OpenMP_C_LIB_NAMES "iomp5")
                set(OpenMP_CXX_LIB_NAMES "iomp5")
                set(OpenMP_iomp5_LIBRARY "${OPENMP_IOMP5_LIBRARY}")
                set(OpenMP_FOUND TRUE)

                target_compile_options(${libtarget} PUBLIC ${_omp_compile_flag})
                if (_omp_link_flag)
                    target_link_options(${libtarget} PUBLIC ${_omp_link_flag})
                endif()
                target_link_libraries(${libtarget} PUBLIC "${OPENMP_IOMP5_LIBRARY}")
                set(_omp_family "INTEL")
                set(_omp_library "${OPENMP_IOMP5_LIBRARY}")
            else()
                message(WARNING "Intel OpenMP runtime requested but libiomp5 not found; falling back to default OpenMP detection.")
                find_package(OpenMP QUIET)
            endif()
        elseif (_omp_runtime STREQUAL "LLVM")
            # Clang's libomp sits two levels above its resource directory
            # (<prefix>/lib/clang/<version>); Debian/Ubuntu keep the
            # unversioned libomp.so only in /usr/lib/llvm-<version>/lib.
            set(_omp_llvm_hints ${_omp_search_paths})
            if (_omp_compiler_id STREQUAL "CLANG")
                execute_process(
                        COMMAND ${CMAKE_CXX_COMPILER} -print-resource-dir
                        OUTPUT_VARIABLE _omp_clang_resource_dir
                        OUTPUT_STRIP_TRAILING_WHITESPACE
                        ERROR_QUIET
                )
                if (IS_DIRECTORY "${_omp_clang_resource_dir}")
                    get_filename_component(_omp_clang_lib_dir "${_omp_clang_resource_dir}/../.." ABSOLUTE)
                    list(APPEND _omp_llvm_hints "${_omp_clang_lib_dir}")
                endif()
            endif()
            file(GLOB _omp_llvm_lib_dirs LIST_DIRECTORIES true "/usr/lib/llvm-*/lib")
            list(SORT _omp_llvm_lib_dirs COMPARE NATURAL ORDER DESCENDING)
            list(APPEND _omp_llvm_hints ${_omp_llvm_lib_dirs})

            find_library(OPENMP_OMP_LIBRARY NAMES omp HINTS ${_omp_llvm_hints})
            if (OPENMP_OMP_LIBRARY)
                set(OpenMP_C_FLAGS "-fopenmp")
                set(OpenMP_CXX_FLAGS "-fopenmp")
                set(OpenMP_C_LIB_NAMES "omp")
                set(OpenMP_CXX_LIB_NAMES "omp")
                set(OpenMP_omp_LIBRARY "${OPENMP_OMP_LIBRARY}")
                set(OpenMP_FOUND TRUE)

                target_compile_options(${libtarget} PUBLIC -fopenmp)
                if (_omp_compiler_id STREQUAL "CLANG")
                    target_link_options(${libtarget} PUBLIC -fopenmp)
                endif()
                target_link_libraries(${libtarget} PUBLIC "${OPENMP_OMP_LIBRARY}")
                set(_omp_family "LLVM")
                set(_omp_library "${OPENMP_OMP_LIBRARY}")
            else()
                message(WARNING "LLVM OpenMP runtime requested but libomp not found; falling back to default OpenMP detection.")
                find_package(OpenMP QUIET)
            endif()
        endif()
        # MKL threading-layer consistency is checked after BLAS and OpenMP are
        # both resolved (CHECK_BLAS_OPENMP_RUNTIMES in ConfigureBLAS.cmake).
    endif()

    if (OpenMP_FOUND)
        # The conda/Homebrew and explicit-runtime branches link the runtime
        # directly and never create these targets; FindOpenMP results
        # (including on macOS) are linked here.
        if (NOT _omp_family AND NOT _openmp_handled)
            if (TARGET OpenMP::OpenMP_C)
                target_link_libraries(${libtarget} PUBLIC OpenMP::OpenMP_C)
            endif()
            if (TARGET OpenMP::OpenMP_CXX)
                target_link_libraries(${libtarget} PUBLIC OpenMP::OpenMP_CXX)
            endif()
        endif()

        if (NOT _openmp_handled)
            if (NOT _omp_family)
                libactionet_openmp_infer_from_findopenmp(_omp_family _omp_library)
            endif()
            # The fallback detection returns the compiler's default runtime,
            # which an explicit selection must not silently replace.
            if (_omp_requested MATCHES "^(GNU|INTEL|LLVM)$" AND NOT _omp_family STREQUAL _omp_requested)
                message(FATAL_ERROR
                        "LIBACTIONET_OPENMP_RUNTIME=${_omp_requested}, but its runtime library was not found and "
                        "the fallback detection found the ${_omp_family} runtime (${_omp_library}). Point "
                        "OPENMP_GOMP_LIBRARY, OPENMP_IOMP5_LIBRARY or OPENMP_OMP_LIBRARY at the library, or "
                        "set LIBACTIONET_OPENMP_RUNTIME=AUTO.")
            endif()
            target_compile_definitions(${libtarget} PUBLIC ACTIONET_OPENMP_RUNTIME_${_omp_family}=1)
            set_target_properties(${libtarget} PROPERTIES
                    LIBACTIONET_INFO_OPENMP_RUNTIME "${_omp_family}"
                    LIBACTIONET_INFO_OPENMP_LIBRARY "${_omp_library}")
            message(STATUS "OpenMP runtime: ${_omp_family} (${_omp_library})")
        endif()

        message(STATUS "OpenMP successfully configured")
        message(VERBOSE "OpenMP details:")
        message(VERBOSE "  C_FLAGS: ${OpenMP_C_FLAGS}")
        message(VERBOSE "  CXX_FLAGS: ${OpenMP_CXX_FLAGS}")
    else()
        message(FATAL_ERROR "OpenMP not found. OpenMP is required to build libactionet.\n"
            "  Linux : install libgomp (e.g. apt install libgomp1, yum install libgomp)\n"
            "  macOS : brew install libomp\n"
            "  Conda : conda install -c conda-forge compilers")
    endif()
endmacro()
