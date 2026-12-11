#pragma once

#include "swift_ray/core/field/frequency_projector.hpp"

namespace swift_ray::grid {

// Full-ray callers retain the point allocation but start a new recurrence for
// every ray, including after a shorter or previously inactive ray.
class WholeRayProjection {
 public:
  explicit WholeRayProjection(swift_ray::core::ProjectionTail tail)
      : tail_(tail) {}

  const swift_ray::core::RayFrequencyState& project(
      const swift_ray::core::FrequencyProjector& projector,
      const swift_ray::core::FrequencySspPrepared& prepared,
      const swift_ray::core::RayPath& path, double sourceAmplitude) {
    static_cast<swift_ray::core::ProjectionContinuation&>(prefix_) =
        swift_ray::core::ProjectionContinuation{
            .elideInactiveTail =
                tail_ == swift_ray::core::ProjectionTail::ElideInactive};
    prefix_.pointOffset = 0U;
    prefix_.state.frequency = 0.0;
    prefix_.state.points.clear();
    projector.resume(swift_ray::core::RayGeometryView(path), prepared,
                     sourceAmplitude, path.points.size(), prefix_);
    return prefix_.state;
  }

 private:
  swift_ray::core::ProjectionTail tail_;
  swift_ray::core::ProjectionPrefix prefix_;
};

}  // namespace swift_ray::grid
