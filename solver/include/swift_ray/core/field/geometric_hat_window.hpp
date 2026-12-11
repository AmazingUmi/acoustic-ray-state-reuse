#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

#include "swift_ray/core/field/depth_index_range.hpp"

namespace swift_ray::core {

// BELLHOP InfluenceGeoHatCart tests this endpoint-based vertical window before
// extrapolating q at the receiver. The later normal-distance test does not
// imply it, particularly on short segments adjacent to boundary vertices.
struct GeometricHatDepthWindow {
  double minimum;
  double maximum;

  [[nodiscard]] bool contains(double depth) const noexcept {
    return depth >= minimum && depth <= maximum;
  }
};

[[nodiscard]] inline GeometricHatDepthWindow geometricHatDepthWindow(
    double leftDepth, double rightDepth, double leftQ, double rightQ,
    double q0, double tangentRange) noexcept {
  if (std::abs(tangentRange) <= 0.5) {
    return {-std::numeric_limits<double>::infinity(),
             std::numeric_limits<double>::infinity()};
  }
  const double radius = std::max(std::abs(leftQ), std::abs(rightQ)) /
                        q0 / std::abs(tangentRange);
  return {std::min(leftDepth, rightDepth) - radius,
          std::max(leftDepth, rightDepth) + radius};
}

// Index range [first, last) of the non-decreasing `depths[0..count)` for which
// window.contains(depth) holds. A NaN or empty window yields an empty range,
// exactly as `contains` rejects every depth then. Lets a receiver column skip
// the depths outside the window without testing them one by one.
[[nodiscard]] inline std::pair<std::size_t, std::size_t> depthIndexRange(
    const double* depths, std::size_t count,
    const GeometricHatDepthWindow& window) noexcept {
  return depthIndexRange(depths, count, window.minimum, window.maximum);
}

}  // namespace swift_ray::core
