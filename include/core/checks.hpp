#ifndef ACTIONET_CORE_CHECKS_HPP
#define ACTIONET_CORE_CHECKS_HPP

// Argument validation for core entry points (instead of assert, which Release
// builds compile out).  std::invalid_argument surfaces as ValueError in Python.

#include <sstream>
#include <stdexcept>

namespace actionet {

namespace detail {
template <class... Parts>
[[noreturn]] void throw_invalid_argument_(const Parts&... parts) {
    std::ostringstream msg;
    (msg << ... << parts);
    throw std::invalid_argument(msg.str());
}
} // namespace detail

// Throws std::invalid_argument with the streamed concatenation of parts if cond holds.
template <class... Parts>
inline void throw_if(bool cond, const Parts&... parts) {
    if (cond) detail::throw_invalid_argument_(parts...);
}

} // namespace actionet

#endif //ACTIONET_CORE_CHECKS_HPP
