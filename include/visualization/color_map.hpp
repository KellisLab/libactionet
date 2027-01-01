#ifndef ACTIONET_COLOR_MAP_HPP
#define ACTIONET_COLOR_MAP_HPP

#include "libactionet_config.hpp"

namespace actionet {
    /// @brief Compute RGB colors for nodes from 3D coordinates.
    ///
    /// The first three left singular vectors of @p coordinates (uncentered) are oriented with
    /// `orient_columns`, z-scored and mapped to Lab (a, b and lightness), then to RGB. The colors
    /// do not depend on LAPACK's signs, and each node keeps its color when the coordinates are
    /// reflected, rotated or reordered (up to rounding, for distinct singular values).
    ///
    /// @param coordinates Embedding coordinates (cells x 3).
    /// @param thread_no Number of threads (0 = auto).
    /// @param verbose Print progress messages.
    /// @return RGB colors (cells x 3, range [0,1]).
    arma::mat computeNodeColors(const arma::mat& coordinates, int thread_no, bool verbose = true);
} // actionet

#endif //ACTIONET_COLOR_MAP_HPP
