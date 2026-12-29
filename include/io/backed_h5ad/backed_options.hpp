#ifndef ACTIONET_BACKED_OPTIONS_HPP
#define ACTIONET_BACKED_OPTIONS_HPP

// Defaults that the backed operators, createBackedOperator and the language bindings share.

namespace actionet::backed {

    /// @brief Default of the @c fuse_normal option of the backed operators.
    ///
    /// With the option, an operator that can compute @c normal_matmat (Y = S P and
    /// Z = S' Y) in one pass over its file does so and reports
    /// @c normal_matmat_is_fused(), and @c svdHalko then runs its fused variant:
    /// @c iters + 1 passes instead of @c 2 * (iters + 1).  The fused pass returns
    /// the bits of the two products, but the fused variant of Halko starts from a
    /// sketch of the columns for every shape, so its results differ from the
    /// unfused ones: by rounding where the matrix has at least as many rows as
    /// columns, and at the level of Halko's own error where it has fewer
    /// (@c halko_driver.hpp).  Today only a sparse operator on a CSR file can fuse.
    inline constexpr bool kFuseNormalDefault = false;

} // namespace actionet::backed

#endif // ACTIONET_BACKED_OPTIONS_HPP
