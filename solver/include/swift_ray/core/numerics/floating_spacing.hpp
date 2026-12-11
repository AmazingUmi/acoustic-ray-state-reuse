#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace swift_ray::core {

// Bit-identical to `std::nextafter(value, +inf) - value` (distance to the next
// representable double toward +inf; Fortran SPACING-style guard in BELLHOP's
// "length < 1000 * spacing(r)" tests), without the libm call. Finite values step
// the IEEE-754 bit pattern by one; zero, infinities and NaN keep the libm path.
[[nodiscard]] inline double floatingSpacing(double value) noexcept {
  const std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
  const std::uint64_t magnitude = bits & 0x7fffffffffffffffULL;
  if (magnitude - 1ULL >= 0x7ff0000000000000ULL - 1ULL) {  // zero, inf or NaN
    return std::nextafter(value, std::numeric_limits<double>::infinity()) - value;
  }
  // Toward +inf: positive values gain one ulp of bits, negative values lose one.
  const std::uint64_t next = (bits >> 63U) != 0U ? bits - 1ULL : bits + 1ULL;
  return std::bit_cast<double>(next) - value;
}

}  // namespace swift_ray::core
