#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

namespace swift_ray::core {

// True when values[i] == values[0] + i*delta for every i, to rounding error.
//
// The tolerance scales with the largest magnitude that took part in forming the
// grid (the end points), not with each point's own value: a grid such as
// -5000..5000 m is built from +-5000-sized terms, so points near zero carry
// ~1e-13 m of absolute rounding error even though the grid is regular. A
// per-point scale would reject such grids. The 1.0 floor keeps tiny grids from
// getting a sub-ulp tolerance.
[[nodiscard]] inline bool isEquallySpaced(std::span<const double> values,
                                          double delta) noexcept {
  if (values.size() < 3U) return true;
  const double scale = std::max({1.0, std::abs(values.front()), std::abs(values.back())});
  const double base = 32.0 * std::numeric_limits<double>::epsilon() * scale;
  for (std::size_t index = 2U; index < values.size(); ++index) {
    const double expected = values.front() + static_cast<double>(index) * delta;
    const double tolerance =
        std::max(base, 32.0 * std::numeric_limits<double>::epsilon() *
                           std::max(std::abs(expected), std::abs(values[index])));
    if (std::abs(values[index] - expected) > tolerance) return false;
  }
  return true;
}

}  // namespace swift_ray::core
