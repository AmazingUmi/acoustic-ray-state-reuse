#include "swift_ray/core/ray/ray_geometry_view.hpp"

namespace swift_ray::core::detail {

void throwMissingBasis() {
  throw ValidationError("ray geometry does not contain the requested P/Q basis");
}

void throwPointOutOfRange() {
  throw ValidationError("ray geometry point index is out of range");
}

}  // namespace swift_ray::core::detail
