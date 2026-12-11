#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>

#include "swift_ray/core/numerics/floating_spacing.hpp"
#include "swift_ray/core/model/simulation_case.hpp"

namespace swift_ray::trajectory {

// Geometry-only traversal state. The geometric Gaussian and hat kernels (Cartesian)
// skip micro-segments and carry the last nondegenerate endpoint across them, so
// their range interval can differ from the adjacent node pair.
class GatherRangeBounds {
 public:
  GatherRangeBounds(swift_ray::core::BeamFamily family, double sourceRange)
      : family_(family), previousRange_(sourceRange) {}

  [[nodiscard]] std::optional<std::pair<double, double>> advance(
      swift_ray::core::Vec2 left, swift_ray::core::Vec2 right) {
    double leftRange = left.range;
    if (family_ == swift_ray::core::BeamFamily::GeometricGaussian ||
        family_ == swift_ray::core::BeamFamily::GeometricHat) {
      const double spacing = swift_ray::core::floatingSpacing(right.range);
      if (norm(right - left) < 1000.0 * spacing) return std::nullopt;
      leftRange = previousRange_;
      previousRange_ = right.range;
    }
    lastLeftRange_ = leftRange;
    return std::pair{std::min(leftRange, right.range),
                     std::max(leftRange, right.range)};
  }
  // The left range of the interval the last successful advance() returned: the adjacent node's range, except
  // for the geometric Gaussian and hat after a skipped micro-segment.
  [[nodiscard]] double lastLeftRange() const noexcept { return lastLeftRange_; }
 private:
  swift_ray::core::BeamFamily family_;
  double previousRange_;
  double lastLeftRange_{};
};

}  // namespace swift_ray::trajectory
