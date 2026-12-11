#pragma once

#include <cmath>
#include <cstddef>
#include <functional>

#include "swift_ray/core/error.hpp"

namespace swift_ray::core {

// Query-local intensity factor evaluated once per group, never cached in the
// frequency projection. The angle is center-ray geometric metadata in radians.
using IntensityContributionWeight =
    std::function<double(std::size_t, std::size_t, double)>;

inline double applyIntensityContributionWeight(
    double increment, const IntensityContributionWeight* weight,
    std::size_t left, std::size_t right, double angle) {
  if (weight != nullptr) {
    const double factor = (*weight)(left, right, angle);
    if (!std::isfinite(factor) || factor < 0.0) {
      throw ValidationError("intensity contribution weight must be finite and non-negative");
    }
    increment *= factor;
  }
  if (!std::isfinite(increment) || increment < 0.0) {
    throw ValidationError("weighted intensity increment must be finite and non-negative");
  }
  return increment;
}

}  // namespace swift_ray::core
