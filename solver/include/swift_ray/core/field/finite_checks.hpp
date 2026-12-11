#pragma once

#include <cmath>
#include <complex>
#include <string_view>

namespace swift_ray::core {

// Throws ValidationError("<name> must be finite"). Out of line and cold so the
// checks below stay tiny and inline into the per-receiver influence loops.
[[noreturn, gnu::cold, gnu::noinline]] void throwNotFinite(std::string_view name);

[[gnu::always_inline]] inline void requireFinite(double value, std::string_view name) {
  if (!std::isfinite(value)) [[unlikely]] throwNotFinite(name);
}

[[gnu::always_inline]] inline void requireFiniteComplex(std::complex<double> value,
                                                        std::string_view name) {
  if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) [[unlikely]] {
    throwNotFinite(name);
  }
}

}  // namespace swift_ray::core
