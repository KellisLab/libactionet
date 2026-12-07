#ifndef ACTIONET_CONFIG_HPP
#define ACTIONET_CONFIG_HPP

// Armadillo build configuration
// #define ARMA_DONT_USE_WRAPPER
// #undef ARMA_BLAS_CAPITALS
// #define ARMA_BLAS_UNDERSCORE

// DEFINE
#ifndef ARMA_DONT_USE_WRAPPER
    #define ARMA_DONT_USE_WRAPPER
#endif //ARMA_DONT_USE_WRAPPER

#ifndef ARMA_BLAS_UNDERSCORE
    #define ARMA_BLAS_UNDERSCORE
#endif //ARMA_BLAS_UNDERSCORE

#ifndef ARMA_USE_LAPACK
    #define ARMA_USE_LAPACK
#endif //ARMA_USE_LAPACK

#ifndef ARMA_USE_BLAS
    #define ARMA_USE_BLAS
#endif //ARMA_USE_BLAS

// UNDEFINE
#ifdef ARMA_BLAS_CAPITALS
    #undef ARMA_BLAS_CAPITALS
#endif //ARMA_BLAS_CAPITALS


////////////////////////////////////////////////////////////////
// Forced on (not just Armadillo's 64-bit default) so RcppArmadillo builds
// also use 64-bit indices. Non-R builds also get it as a CMake definition.
////////////////////////////////////////////////////////////////
#ifndef ARMA_64BIT_WORD
    #define ARMA_64BIT_WORD
#endif //ARMA_64BIT_WORD

//#define ARMA_BLAS_LONG_LONG

////////////////////////////////////////////////////////////////

// StatsLib build configuration
#define STATS_ENABLE_ARMA_WRAPPERS
#define STATS_GO_INLINE

//#define LIBACTIONET_BUILD_R // For testing

// Configurations for R and Python interface
#if defined(LIBACTIONET_BUILD_R)

    // Use RcppArmadillo for StatsLib
    #define USE_RCPP_ARMADILLO

    // #define ARMA_32BIT_WORD // Automatically set by RcppArmadillo
    #include <RcppArmadillo.h>

    // Console I/O: Rprintf / REprintf / R_FlushConsole are declared by
    // <R_ext/Print.h>, which is pulled in transitively via <RcppArmadillo.h>.
    // <Rinterface.h> is intended for programs that embed R and is not needed
    // here.  Including it before any Rcpp header also trips the Rcpp
    // header-order guard (see RcppCore/Rcpp#1410), so we deliberately do not
    // include it and define the console macros below <RcppArmadillo.h>.
    #define stdout_printf Rprintf
    #define stderr_printf REprintf
    #define FLUSH R_FlushConsole()

#else

    #include <cstdio>

    #define stdout_printf printf
    #define stderr_printf(...) fprintf(stderr, __VA_ARGS__)
    #define FLUSH fflush(stdout)

    #include "armadillo"

#endif

// Platform-specific BLAS headers are included only in source files that call
// CBLAS functions to keep public headers free of extra include requirements.

#endif //ACTIONET_CONFIG_HPP
