#[=============================================================================[
ConfigureBLAS.cmake
================================================================================
Configure BLAS and LAPACK for libactionet.

This module wraps the `FindBLAS` module and defines all its variables.

This module conditionally defines the following:

``LIBACTIONET_BLAS_MKL``
    Preprocessor flag passed to `libactionet_config.hpp` to use Intel MKL.

``LIBACTIONET_BLAS_ACCELERATE``
    Preprocessor flag passed to `libactionet_config.hpp` to use Apple Accelerate.

``BLAS_HEADERS_USE``
    Location of required CBLAS headers for Intel MKL and Apple Accelerate. Unset if other BLAS is used.

``ACTIONET_BLAS_MKL_RT``
    PUBLIC compile definition when the BLAS/LAPACK link line contains the MKL
    single dynamic library ``mkl_rt``, whose threading and interface layers are
    chosen at runtime (the Python extension selects them at import). Explicit
    layer link lines (``Intel10_64lp``) fix the layers at link time.

Outside R builds, ``CONFIGURE_BLAS`` rejects ILP64 BLAS/LAPACK and records the
resolved configuration in ``actionet`` target properties ``LIBACTIONET_INFO_*``
(``BLA_VENDOR``, ``BLAS_VENDOR``, ``BLAS_LIBRARIES``, ``LAPACK_LIBRARIES``,
``CBLAS_INCLUDE_DIR``, ``BLAS_MKL``, ``BLAS_ACCELERATE``, ``BLAS_MKL_RT``).
``CHECK_BLAS_OPENMP_RUNTIMES`` runs after ``CONFIGURE_OPENMP`` and warns
about mixed OpenMP runtimes.

The following variables control the behaviour of this module:

``BLA_VENDOR`` (optional)
    Specify vendor for BLAS and LAPACK

]=============================================================================]

include(ConfigureOpenMP) # library name helpers

## Armadillo is built without ARMA_BLAS_LONG_LONG, so it passes 32-bit
## integers to BLAS/LAPACK; an ILP64 library would read them as 64-bit.
function(LIBACTIONET_REJECT_ILP64 reason)
    message(FATAL_ERROR
        "ILP64 BLAS/LAPACK is not supported (${reason}).\n"
        "libactionet builds Armadillo without ARMA_BLAS_LONG_LONG, so it passes 32-bit integers "
        "to BLAS/LAPACK. Select an LP64 (32-bit integer) BLAS/LAPACK, e.g. BLA_VENDOR=OpenBLAS, "
        "Intel10_64lp or Intel10_64_dyn.")
endfunction()

function(LIBACTIONET_CHECK_BLAS_VENDOR_LP64)
    string(TOLOWER "${BLA_VENDOR}" _vendor)
    if (_vendor MATCHES "ilp64|_64ilp")
        libactionet_reject_ilp64("BLA_VENDOR=${BLA_VENDOR}")
    endif ()
    if (DEFINED BLA_SIZEOF_INTEGER AND "${BLA_SIZEOF_INTEGER}" STREQUAL "8")
        libactionet_reject_ilp64("BLA_SIZEOF_INTEGER=8")
    endif ()
endfunction()

function(LIBACTIONET_CHECK_BLAS_LIBRARIES_LP64)
    foreach (_lib IN LISTS BLAS_LIBRARIES LAPACK_LIBRARIES)
        libactionet_library_stem(_stem "${_lib}")
        string(TOLOWER "${_stem}" _stem)
        # mkl_intel_ilp64, armpl_ilp64, openblas64_, openblas_64, openblaso64
        # (Fedora), flexiblas64, blas64 / lapack64 (Debian reference ILP64)
        if (_stem MATCHES "ilp64|^openblas[op]?_?64|^flexiblas_?64|^c?blas64|^lapacke?64")
            libactionet_reject_ilp64("${_lib}")
        endif ()
    endforeach ()

    set(_openblas_config "${BLAS_HEADERS_USE}/openblas_config.h")
    if (BLAS_HEADERS_USE AND EXISTS "${_openblas_config}")
        file(STRINGS "${_openblas_config}" _openblas_int64
             REGEX "^[ \t]*#[ \t]*define[ \t]+OPENBLAS_USE64BITINT")
        if (_openblas_int64)
            libactionet_reject_ilp64("${_openblas_config} defines OPENBLAS_USE64BITINT")
        endif ()
    endif ()
endfunction()

## Vendor family of a BLAS/LAPACK link line ("generic" if unrecognised).
function(LIBACTIONET_BLAS_VENDOR_OF out)
    set(_vendor "")
    foreach (_lib IN LISTS ARGN)
        libactionet_library_stem(_stem "${_lib}")
        string(TOLOWER "${_stem}" _stem)
        if (_stem MATCHES "^mkl")
            set(_vendor "MKL")
        elseif (_lib MATCHES "Accelerate|vecLib")
            set(_vendor "Accelerate")
        elseif (_stem MATCHES "^openblas")
            set(_vendor "OpenBLAS")
        elseif (_stem MATCHES "^flexiblas")
            set(_vendor "FlexiBLAS")
        elseif (_stem MATCHES "^blis")
            set(_vendor "BLIS")
        elseif (_stem MATCHES "^armpl")
            set(_vendor "ArmPL")
        elseif (_stem MATCHES "^nvpl")
            set(_vendor "NVPL")
        elseif (_stem MATCHES "^essl")
            set(_vendor "ESSL")
        endif ()
        if (_vendor)
            break()
        endif ()
    endforeach ()
    if (NOT _vendor)
        set(_vendor "generic")
    endif ()
    set(${out} "${_vendor}" PARENT_SCOPE)
endfunction()

## Libraries a shared library depends on directly (DT_NEEDED / LC_LOAD_DYLIB).
## Empty when the item is not an existing shared library or no tool is found.
function(LIBACTIONET_SHARED_LIBRARY_NEEDED out item)
    set(_needed "")
    if (IS_ABSOLUTE "${item}" AND EXISTS "${item}" AND NOT IS_DIRECTORY "${item}")
        get_filename_component(_name "${item}" NAME)
        if (APPLE AND _name MATCHES "\\.dylib$")
            find_program(LIBACTIONET_OTOOL_EXECUTABLE NAMES otool)
            mark_as_advanced(LIBACTIONET_OTOOL_EXECUTABLE)
            if (LIBACTIONET_OTOOL_EXECUTABLE)
                execute_process(COMMAND "${LIBACTIONET_OTOOL_EXECUTABLE}" -L "${item}"
                                OUTPUT_VARIABLE _out ERROR_QUIET RESULT_VARIABLE _rc)
                if (_rc EQUAL 0)
                    string(REPLACE "\n" ";" _lines "${_out}")
                    foreach (_line IN LISTS _lines)
                        if (_line MATCHES "^[ \t]+([^ \t]+) \\(")
                            list(APPEND _needed "${CMAKE_MATCH_1}")
                        endif ()
                    endforeach ()
                endif ()
            endif ()
        elseif (NOT APPLE AND _name MATCHES "\\.so(\\.|$)")
            find_program(LIBACTIONET_READELF_EXECUTABLE NAMES readelf)
            find_program(LIBACTIONET_OBJDUMP_EXECUTABLE NAMES objdump)
            mark_as_advanced(LIBACTIONET_READELF_EXECUTABLE LIBACTIONET_OBJDUMP_EXECUTABLE)
            if (LIBACTIONET_READELF_EXECUTABLE)
                set(_cmd "${LIBACTIONET_READELF_EXECUTABLE}" -d "${item}")
                set(_regex "\\(NEEDED\\).*\\[(.+)\\]")
            elseif (LIBACTIONET_OBJDUMP_EXECUTABLE)
                set(_cmd "${LIBACTIONET_OBJDUMP_EXECUTABLE}" -p "${item}")
                set(_regex "^[ \t]*NEEDED[ \t]+([^ \t]+)")
            else ()
                set(_cmd "")
            endif ()
            if (_cmd)
                execute_process(COMMAND ${_cmd} OUTPUT_VARIABLE _out ERROR_QUIET RESULT_VARIABLE _rc)
                if (_rc EQUAL 0)
                    string(REPLACE "\n" ";" _lines "${_out}")
                    foreach (_line IN LISTS _lines)
                        if (_line MATCHES "${_regex}")
                            list(APPEND _needed "${CMAKE_MATCH_1}")
                        endif ()
                    endforeach ()
                endif ()
            endif ()
        endif ()
    endif ()
    set(${out} "${_needed}" PARENT_SCOPE)
endfunction()

## Reject ILP64 libraries, flag mkl_rt and record the resolved BLAS/LAPACK
## configuration on the target (non-R builds).
macro(CONFIGURE_BLAS_ABI libtarget)
    libactionet_check_blas_libraries_lp64()

    set(_blas_mkl_rt FALSE)
    foreach (_lib IN LISTS BLAS_LIBRARIES LAPACK_LIBRARIES)
        libactionet_library_stem(_stem "${_lib}")
        if (_stem STREQUAL "mkl_rt")
            set(_blas_mkl_rt TRUE)
        endif ()
    endforeach ()
    if (_blas_mkl_rt)
        target_compile_definitions(${libtarget} PUBLIC ACTIONET_BLAS_MKL_RT=1)
    endif ()

    get_target_property(_blas_defs ${libtarget} INTERFACE_COMPILE_DEFINITIONS)
    set(_blas_mkl_headers FALSE)
    set(_blas_accelerate FALSE)
    if (_blas_defs)
        if ("LIBACTIONET_BLAS_MKL" IN_LIST _blas_defs)
            set(_blas_mkl_headers TRUE)
        endif ()
        if ("LIBACTIONET_BLAS_ACCELERATE" IN_LIST _blas_defs)
            set(_blas_accelerate TRUE)
        endif ()
    endif ()

    libactionet_blas_vendor_of(_blas_vendor ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
    set_target_properties(${libtarget} PROPERTIES
            LIBACTIONET_INFO_BLA_VENDOR "${BLA_VENDOR}"
            LIBACTIONET_INFO_BLAS_VENDOR "${_blas_vendor}"
            LIBACTIONET_INFO_BLAS_LIBRARIES "${BLAS_LIBRARIES}"
            LIBACTIONET_INFO_LAPACK_LIBRARIES "${LAPACK_LIBRARIES}"
            LIBACTIONET_INFO_CBLAS_INCLUDE_DIR "${BLAS_HEADERS_USE}"
            LIBACTIONET_INFO_BLAS_MKL ${_blas_mkl_headers}
            LIBACTIONET_INFO_BLAS_ACCELERATE ${_blas_accelerate}
            LIBACTIONET_INFO_BLAS_MKL_RT ${_blas_mkl_rt})
    message(STATUS "BLAS vendor: ${_blas_vendor} (mkl_rt: ${_blas_mkl_rt}, MKL headers: ${_blas_mkl_headers})")
endmacro()

## Warn when the OpenMP runtime and the BLAS/LAPACK libraries bring more than
## one OpenMP runtime into the process, or when an explicit MKL link line uses
## a threading library that does not match the runtime. Call after
## CONFIGURE_BLAS and CONFIGURE_OPENMP (non-R builds).
function(CHECK_BLAS_OPENMP_RUNTIMES libtarget)
    get_target_property(_omp_family ${libtarget} LIBACTIONET_INFO_OPENMP_RUNTIME)
    get_target_property(_omp_library ${libtarget} LIBACTIONET_INFO_OPENMP_LIBRARY)
    get_target_property(_blas_mkl_rt ${libtarget} LIBACTIONET_INFO_BLAS_MKL_RT)
    if (NOT _omp_family)
        return()
    endif ()
    if (NOT _omp_library)
        set(_omp_library "compiler default")
    endif ()

    set(_link_items ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
    if (_link_items)
        list(REMOVE_DUPLICATES _link_items)
    endif ()

    set(_families "${_omp_family}")
    set(_sources "${_omp_family}: OpenMP runtime ${_omp_library}")
    foreach (_item IN LISTS _link_items)
        libactionet_openmp_family_of(_family "${_item}")
        if (_family)
            list(APPEND _families "${_family}")
            list(APPEND _sources "${_family}: BLAS/LAPACK link item ${_item}")
        endif ()
        libactionet_shared_library_needed(_needed "${_item}")
        foreach (_dep IN LISTS _needed)
            libactionet_openmp_family_of(_family "${_dep}")
            if (_family)
                list(APPEND _families "${_family}")
                list(APPEND _sources "${_family}: ${_dep} (needed by ${_item})")
            endif ()
        endforeach ()

        libactionet_library_stem(_stem "${_item}")
        if (_stem STREQUAL "mkl_gnu_thread" AND NOT _omp_family STREQUAL "GNU")
            message(WARNING
                "MKL link line uses mkl_gnu_thread (GNU OpenMP) but the OpenMP runtime is ${_omp_family} "
                "(${_omp_library}). Link mkl_intel_thread (MKL_THREADING=INTEL) or select "
                "LIBACTIONET_OPENMP_RUNTIME=GNU.")
        elseif (_stem STREQUAL "mkl_intel_thread" AND _omp_family STREQUAL "GNU")
            message(WARNING
                "MKL link line uses mkl_intel_thread (Intel OpenMP) but the OpenMP runtime is GNU "
                "(${_omp_library}). Link mkl_gnu_thread (MKL_THREADING=GNU), use mkl_rt "
                "(BLA_VENDOR=Intel10_64_dyn) or select LIBACTIONET_OPENMP_RUNTIME=INTEL.")
        endif ()
    endforeach ()

    list(REMOVE_DUPLICATES _families)
    list(LENGTH _families _n_families)
    if (_n_families GREATER 1)
        string(REPLACE ";" "\n  " _sources_text "${_sources}")
        string(REPLACE ";" ", " _families_text "${_families}")
        message(WARNING
            "More than one OpenMP runtime family (${_families_text}) is linked:\n  ${_sources_text}\n"
            "Two OpenMP runtimes in one process oversubscribe threads and can crash. Use a BLAS built "
            "against the selected runtime or change LIBACTIONET_OPENMP_RUNTIME.")
    endif ()

    if (_blas_mkl_rt)
        if (_omp_family STREQUAL "GNU")
            set(_mkl_layer "GNU")
        else ()
            set(_mkl_layer "INTEL")
        endif ()
        message(STATUS
            "MKL (mkl_rt) with ${_omp_family} OpenMP runtime: the Python extension selects MKL's "
            "${_mkl_layer} threading layer and LP64 interface at import; MKL_THREADING_LAYER / "
            "MKL_INTERFACE_LAYER in the environment take precedence.")
    endif ()
endfunction()

## Set BLAS vendor default (allow overrides via -DBLA_VENDOR=...)
macro(CONFIGURE_BLAS_VENDOR_DEFAULT)
    if (NOT DEFINED BLA_VENDOR)
        set(BLA_VENDOR "All" CACHE STRING "BLAS/LAPACK vendor")
    endif()

    # Prefer MKL when detected (non-R builds), otherwise fall back to system BLAS.
    if (NOT LIBACTIONET_BUILD_R AND BLA_VENDOR STREQUAL "All")
        set(_mkl_detected FALSE)
        if (DEFINED ENV{MKLROOT} AND EXISTS "$ENV{MKLROOT}/include")
            set(_mkl_detected TRUE)
        else()
            set(_mkl_search_paths "")
            if (DEFINED ENV{CONDA_PREFIX})
                list(APPEND _mkl_search_paths "$ENV{CONDA_PREFIX}/lib")
            endif()
            if (DEFINED ENV{MKLROOT})
                list(APPEND _mkl_search_paths "$ENV{MKLROOT}/lib" "$ENV{MKLROOT}/lib/intel64")
            endif()
            find_library(MKL_RT_LIBRARY NAMES mkl_rt HINTS ${_mkl_search_paths})
            if (MKL_RT_LIBRARY)
                set(_mkl_detected TRUE)
            endif()
        endif()

        if (_mkl_detected)
            set(BLA_VENDOR Intel10_64lp)
        endif()
    endif()
endmacro()

## Configure Intel MKL
macro(CONFIGURE_BLAS_MKL libtarget)
    message(STATUS "Using Intel MKL for BLAS and LAPACK")

    ## Check if MKL is active
    if (NOT DEFINED ENV{MKLROOT})
        message(NOTICE "Using Intel MKL but `MKLROOT` not defined")
    endif ()

    ## Find optional MKL headers
    set(BLAS_HEADERS_USE "$ENV{MKLROOT}/include")
    if (EXISTS "${BLAS_HEADERS_USE}")
        message(STATUS "MKL headers: ${BLAS_HEADERS_USE}")
        ## Enable MKL in libactionet_config.hpp
        target_compile_definitions(${libtarget} PUBLIC LIBACTIONET_BLAS_MKL)
    else ()
        message(WARNING "MKL headers not found at ${BLAS_HEADERS_USE}")
        unset(BLAS_HEADERS_USE)
    endif ()
endmacro()

## Configure Apple Accelerate
macro(CONFIGURE_BLAS_ACCELERATE libtarget)
    if (NOT APPLE)
        message(FATAL_ERROR "Accelerate can only be used on macOS")
    endif ()

    message(STATUS "Using Apple Accelerate for BLAS and LAPACK")
    ## Enable Accelerate in libactionet_config.hpp
    target_compile_definitions(${libtarget} PUBLIC LIBACTIONET_BLAS_ACCELERATE)

    ## Find required Accelerate headers
    # Try multiple possible locations for Accelerate headers
    set(ACCELERATE_HEADER_SEARCH_PATHS
        "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/System/Library/Frameworks/Accelerate.framework/Versions/Current/Frameworks/vecLib.framework/Headers"
        "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Accelerate.framework/Versions/Current/Frameworks/vecLib.framework/Headers"
        "/System/Library/Frameworks/Accelerate.framework/Versions/Current/Frameworks/vecLib.framework/Headers"
    )

    # Also check for SDK paths dynamically
    if (CMAKE_OSX_SYSROOT)
        list(APPEND ACCELERATE_HEADER_SEARCH_PATHS
            "${CMAKE_OSX_SYSROOT}/System/Library/Frameworks/Accelerate.framework/Versions/Current/Frameworks/vecLib.framework/Headers")
    endif()

    unset(BLAS_HEADERS_USE)
    foreach(header_path ${ACCELERATE_HEADER_SEARCH_PATHS})
        if (EXISTS "${header_path}/cblas.h")
            set(BLAS_HEADERS_USE "${header_path}")
            break()
        endif()
    endforeach()

    if (NOT BLAS_HEADERS_USE)
        message(FATAL_ERROR "Cannot locate Apple Accelerate cblas.h header. Searched paths: ${ACCELERATE_HEADER_SEARCH_PATHS}")
    endif ()
    message(STATUS "Accelerate headers: ${BLAS_HEADERS_USE}")

    ## Set required compiler/linker options
    target_link_options(${libtarget} PUBLIC "-framework" "Accelerate")
endmacro()

## Find dependencies for MKL and Accelerate
macro(CONFIGURE_BLAS_DEPENDS libtarget)
    if ((DEFINED BLA_VENDOR) AND (NOT ${BLA_VENDOR} STREQUAL "All"))
        ## Find dependencies for user-specified BLAS
        message(STATUS "Using provided BLA_VENDOR: ${BLA_VENDOR}")
        if ("${BLA_VENDOR}" MATCHES "Intel")
            CONFIGURE_BLAS_MKL(${libtarget})
        elseif ("${BLA_VENDOR}" STREQUAL "Apple")
            CONFIGURE_BLAS_ACCELERATE(${libtarget})
        endif ()
    else ()
        ## Find dependencies based on BLAS link line pattern
        message(STATUS "Detecting BLAS implementation from BLAS_LIBRARIES: ${BLAS_LIBRARIES}")
        set(BLAS_VENDOR_DETECTED FALSE)
        foreach (lib ${BLAS_LIBRARIES})
            if (${lib} MATCHES "mkl")
                CONFIGURE_BLAS_MKL(${libtarget})
                set(BLAS_VENDOR_DETECTED TRUE)
                break()
            elseif ((${lib} MATCHES "Accelerate") OR (${lib} MATCHES "vecLib"))
                CONFIGURE_BLAS_ACCELERATE(${libtarget})
                set(BLAS_VENDOR_DETECTED TRUE)
                break()
            endif ()
        endforeach ()

        if (NOT BLAS_VENDOR_DETECTED)
            message(STATUS "Using generic BLAS/LAPACK (no vendor-specific optimizations)")
            # For generic BLAS, try to find cblas.h in common locations
            set(GENERIC_CBLAS_SEARCH_PATHS
                /usr/include
                /usr/local/include
                /usr/include/openblas
                /usr/local/opt/openblas/include
                /opt/local/include
            )

            # Conda / custom prefixes (rootless installs)
            set(BLAS_PREFIX_CANDIDATES "")
            if (DEFINED ENV{CONDA_PREFIX})
                list(APPEND BLAS_PREFIX_CANDIDATES "$ENV{CONDA_PREFIX}")
            endif()
            if (DEFINED ENV{OPENBLAS_ROOT})
                list(APPEND BLAS_PREFIX_CANDIDATES "$ENV{OPENBLAS_ROOT}")
            endif()
            if (DEFINED ENV{BLAS_ROOT})
                list(APPEND BLAS_PREFIX_CANDIDATES "$ENV{BLAS_ROOT}")
            endif()
            if (DEFINED ENV{LAPACK_ROOT})
                list(APPEND BLAS_PREFIX_CANDIDATES "$ENV{LAPACK_ROOT}")
            endif()

            foreach(prefix IN LISTS BLAS_PREFIX_CANDIDATES)
                list(INSERT GENERIC_CBLAS_SEARCH_PATHS 0 "${prefix}/include/openblas")
                list(INSERT GENERIC_CBLAS_SEARCH_PATHS 0 "${prefix}/include")
                list(INSERT GENERIC_CBLAS_SEARCH_PATHS 0 "${prefix}/include/cblas")
            endforeach()

            # Add architecture-specific Homebrew paths if on macOS
            if (DEFINED TARGET_ARCHITECTURE)
                if ("${TARGET_ARCHITECTURE}" MATCHES "arm64" OR "${TARGET_ARCHITECTURE}" MATCHES "aarch64")
                    list(INSERT GENERIC_CBLAS_SEARCH_PATHS 0 /opt/homebrew/opt/openblas/include)
                elseif ("${TARGET_ARCHITECTURE}" MATCHES "x86_64")
                    list(INSERT GENERIC_CBLAS_SEARCH_PATHS 0 /usr/local/opt/openblas/include)
                endif()
            else()
                # Fallback: add both Homebrew paths
                list(APPEND GENERIC_CBLAS_SEARCH_PATHS
                    /opt/homebrew/opt/openblas/include)
            endif()

            find_path(GENERIC_CBLAS_INCLUDE_DIR
                NAMES cblas.h
                PATHS ${GENERIC_CBLAS_SEARCH_PATHS}
                PATH_SUFFIXES cblas
            )
            if (GENERIC_CBLAS_INCLUDE_DIR)
                set(BLAS_HEADERS_USE "${GENERIC_CBLAS_INCLUDE_DIR}")
                message(STATUS "Found generic cblas.h at: ${BLAS_HEADERS_USE}")
            else()
                message(WARNING "Could not find cblas.h header. Build may fail if code uses CBLAS directly.")
            endif()
        endif()
    endif ()

    # If headers were not set by MKL/Accelerate or generic detection, try a final
    # generic cblas.h lookup to avoid missing headers in conda/rootless installs.
    if (NOT DEFINED BLAS_HEADERS_USE OR NOT BLAS_HEADERS_USE)
        set(GENERIC_CBLAS_SEARCH_PATHS
            /usr/include
            /usr/local/include
            /usr/include/openblas
            /usr/local/opt/openblas/include
            /opt/local/include
        )

        # Conda / custom prefixes (rootless installs)
        set(BLAS_PREFIX_CANDIDATES "")
        if (DEFINED ENV{CONDA_PREFIX})
            list(APPEND BLAS_PREFIX_CANDIDATES "$ENV{CONDA_PREFIX}")
        endif()
        if (DEFINED ENV{OPENBLAS_ROOT})
            list(APPEND BLAS_PREFIX_CANDIDATES "$ENV{OPENBLAS_ROOT}")
        endif()
        if (DEFINED ENV{BLAS_ROOT})
            list(APPEND BLAS_PREFIX_CANDIDATES "$ENV{BLAS_ROOT}")
        endif()
        if (DEFINED ENV{LAPACK_ROOT})
            list(APPEND BLAS_PREFIX_CANDIDATES "$ENV{LAPACK_ROOT}")
        endif()

        foreach(prefix IN LISTS BLAS_PREFIX_CANDIDATES)
            list(INSERT GENERIC_CBLAS_SEARCH_PATHS 0 "${prefix}/include/openblas")
            list(INSERT GENERIC_CBLAS_SEARCH_PATHS 0 "${prefix}/include")
            list(INSERT GENERIC_CBLAS_SEARCH_PATHS 0 "${prefix}/include/cblas")
        endforeach()

        # Add architecture-specific Homebrew paths if on macOS
        if (DEFINED TARGET_ARCHITECTURE)
            if ("${TARGET_ARCHITECTURE}" MATCHES "arm64" OR "${TARGET_ARCHITECTURE}" MATCHES "aarch64")
                list(INSERT GENERIC_CBLAS_SEARCH_PATHS 0 /opt/homebrew/opt/openblas/include)
            elseif ("${TARGET_ARCHITECTURE}" MATCHES "x86_64")
                list(INSERT GENERIC_CBLAS_SEARCH_PATHS 0 /usr/local/opt/openblas/include)
            endif()
        else()
            # Fallback: add both Homebrew paths
            list(APPEND GENERIC_CBLAS_SEARCH_PATHS
                /opt/homebrew/opt/openblas/include)
        endif()

        find_path(GENERIC_CBLAS_INCLUDE_DIR
            NAMES cblas.h
            PATHS ${GENERIC_CBLAS_SEARCH_PATHS}
            PATH_SUFFIXES cblas
        )
        if (GENERIC_CBLAS_INCLUDE_DIR)
            set(BLAS_HEADERS_USE "${GENERIC_CBLAS_INCLUDE_DIR}")
            message(STATUS "Found cblas.h at: ${BLAS_HEADERS_USE}")
        else()
            message(WARNING "Could not find cblas.h header. Build may fail if code uses CBLAS directly.")
        endif()
    endif()

    ## Include BLAS headers if found
    if (DEFINED BLAS_HEADERS_USE AND BLAS_HEADERS_USE)
        target_include_directories(
                ${libtarget}
                PRIVATE "${BLAS_HEADERS_USE}"
        )
        message(STATUS "Added BLAS header include directory: ${BLAS_HEADERS_USE}")
    endif ()
endmacro()

macro(CONFIGURE_MKL_THREADING_EXPLICIT)
    set(_mkl_threading_explicit FALSE)
    if (DEFINED MKL_THREADING AND NOT LIBACTIONET_BUILD_R)
        string(TOUPPER "${MKL_THREADING}" _mkl_threading)
        if (NOT _mkl_threading STREQUAL "")
            set(_mkl_lib_dirs "")
            if (DEFINED ENV{MKLROOT})
                list(APPEND _mkl_lib_dirs "$ENV{MKLROOT}/lib" "$ENV{MKLROOT}/lib/intel64")
            endif()
            if (DEFINED ENV{CONDA_PREFIX})
                list(APPEND _mkl_lib_dirs "$ENV{CONDA_PREFIX}/lib")
            endif()

            find_library(MKL_INTEL_LP64_LIBRARY mkl_intel_lp64 HINTS ${_mkl_lib_dirs})
            find_library(MKL_CORE_LIBRARY mkl_core HINTS ${_mkl_lib_dirs})

            if (_mkl_threading STREQUAL "GNU")
                find_library(MKL_THREAD_LIBRARY mkl_gnu_thread HINTS ${_mkl_lib_dirs})
            elseif (_mkl_threading STREQUAL "INTEL")
                find_library(MKL_THREAD_LIBRARY mkl_intel_thread HINTS ${_mkl_lib_dirs})
            elseif (_mkl_threading STREQUAL "SEQUENTIAL")
                find_library(MKL_THREAD_LIBRARY mkl_sequential HINTS ${_mkl_lib_dirs})
            else()
                set(MKL_THREAD_LIBRARY "")
            endif()

            if (MKL_INTEL_LP64_LIBRARY AND MKL_CORE_LIBRARY AND MKL_THREAD_LIBRARY)
                set(_mkl_libs "${MKL_INTEL_LP64_LIBRARY};${MKL_THREAD_LIBRARY};${MKL_CORE_LIBRARY}")
                if (UNIX AND NOT APPLE)
                    list(APPEND _mkl_libs "-lpthread" "-lm" "-ldl")
                endif()

                set(BLAS_LIBRARIES "${_mkl_libs}")
                set(LAPACK_LIBRARIES "${_mkl_libs}")
                set(BLAS_FOUND TRUE)
                set(LAPACK_FOUND TRUE)
                set(BLA_VENDOR Intel10_64lp)
                set(_mkl_threading_explicit TRUE)
                message(STATUS "Using MKL (${_mkl_threading}) via explicit link line: ${_mkl_libs}")
            else()
                message(WARNING "MKL_THREADING=${_mkl_threading} set but required MKL libs not found; falling back to FindBLAS.")
            endif()
        endif()
    endif()
endmacro()

## Configure BLAS/LAPACK
macro(CONFIGURE_BLAS libtarget)
    message(NOTICE "Configuring BLAS/LAPACK")

    if (NOT LIBACTIONET_BUILD_R)
        libactionet_check_blas_vendor_lp64()
    endif ()

    # Store the BLA_VENDOR for potential retry
    set(_SAVED_BLA_VENDOR "${BLA_VENDOR}")

    CONFIGURE_MKL_THREADING_EXPLICIT()

    if (NOT _mkl_threading_explicit)
        find_package(BLAS QUIET) ## Find BLAS
        find_package(LAPACK QUIET) ## Find LAPACK
    endif()

    if (NOT BLAS_FOUND OR NOT LAPACK_FOUND)
        message(WARNING "Initial BLAS/LAPACK detection failed. Attempting with BLA_VENDOR=All")
        set(BLA_VENDOR "All")
        find_package(BLAS REQUIRED)
        find_package(LAPACK REQUIRED)
    else()
        message(STATUS "BLAS found: ${BLAS_LIBRARIES}")
        message(STATUS "LAPACK found: ${LAPACK_LIBRARIES}")
    endif()

    # Restore BLA_VENDOR
    set(BLA_VENDOR "${_SAVED_BLA_VENDOR}")

    CONFIGURE_BLAS_DEPENDS(${libtarget})

    if (NOT LIBACTIONET_BUILD_R)
        CONFIGURE_BLAS_ABI(${libtarget})
    endif ()
endmacro()
