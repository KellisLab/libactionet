#ifndef ACTIONET_TESTS_TEST_COMMON_HPP
#define ACTIONET_TESTS_TEST_COMMON_HPP

// What the test programs share: the PASS/FAIL lines with their counters, the check that ends a
// program, and the bitwise comparison. Each program is one translation unit.

#include "libactionet_config.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

inline int g_tests_run = 0;
inline int g_tests_failed = 0;

/// @brief Count one test and print its line; @p details only if it failed.
inline void report(bool ok, const std::string& name, const std::string& details = "") {
    ++g_tests_run;
    if (ok) {
        std::fprintf(stderr, "  PASS  %s\n", name.c_str());
    } else {
        ++g_tests_failed;
        std::fprintf(stderr, "  FAIL  %s\n", name.c_str());
        if (!details.empty()) {
            std::fprintf(stderr, "        %s\n", details.c_str());
        }
    }
}

/// @brief For programs that stop at the first failure.
inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

/// @brief Same size and the same bits (so -0.0 differs from 0.0, and a NaN equals itself).
inline bool bitwise(const arma::mat& a, const arma::mat& b) {
    return a.n_rows == b.n_rows && a.n_cols == b.n_cols &&
           (a.n_elem == 0 || std::memcmp(a.memptr(), b.memptr(), a.n_elem * sizeof(double)) == 0);
}

#endif // ACTIONET_TESTS_TEST_COMMON_HPP
