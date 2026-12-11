#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>

namespace swift_ray::core {

// Index range [first, last) of the non-decreasing `depths[0..count)` that lies
// in [low, high], found by binary search. It selects exactly the indices a
// linear scan with `depth >= low && depth <= high` would, in the same order.
// A NaN bound or low > high selects nothing. Callers rely on this to skip the
// receiver depths outside an influence window without testing each one.
[[nodiscard]] inline std::pair<std::size_t, std::size_t> depthIndexRange(
    const double* depths, std::size_t count, double low, double high) noexcept {
  if (!(low <= high)) return {0U, 0U};
  const double* const end = depths + count;
  return {static_cast<std::size_t>(std::lower_bound(depths, end, low) - depths),
          static_cast<std::size_t>(std::upper_bound(depths, end, high) - depths)};
}

}  // namespace swift_ray::core
