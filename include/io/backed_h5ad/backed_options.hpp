#ifndef ACTIONET_BACKED_OPTIONS_HPP
#define ACTIONET_BACKED_OPTIONS_HPP

// Defaults that the backed operators, createBackedOperator and the language bindings share.

namespace actionet::backed {

    /// @brief Default of the @c fuse_normal option of the backed operators: on.
    ///
    /// With the option, a sparse operator on a CSR file with at least as many rows
    /// as columns (cells >= genes) computes @c normal_matmat (Y = S P and Z = S' Y)
    /// in one pass over its file and reports @c normal_matmat_is_fused(), and
    /// @c svdHalko then runs its fused variant: @c iters + 1 passes instead of
    /// @c 2 * (iters + 1).
    ///
    /// The fused pass returns the bits of the two products.  The fused variant of
    /// Halko sketches the columns (A * Omega), which is what the unfused one does
    /// for rows >= columns: there the two apply the same polynomial of the matrix to
    /// the same sketch, and their results agree up to rounding.  With fewer rows
    /// than columns the unfused variant sketches the rows, and a fused solve would
    /// be another approximation (as accurate in the singular values, less accurate
    /// on the row side of the vectors); an operator of that shape therefore does
    /// not fuse, with or without the option.  Nor does a CSC file, whose blocks are
    /// columns, or a dense matrix.
    ///
    /// Without the option nothing fuses: every result is then bitwise that of the
    /// separate products.
    inline constexpr bool kFuseNormalDefault = true;

} // namespace actionet::backed

#endif // ACTIONET_BACKED_OPTIONS_HPP
