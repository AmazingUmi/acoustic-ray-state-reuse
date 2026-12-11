#include "swift_ray/core/ray/ray_stepper.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/ray/ray_equations.hpp"
#include "ray_stepper_impl.hpp"

namespace swift_ray::core {
namespace {

using namespace detail;

}  // namespace

RayStepResult stepRay(const GeometrySspEvaluator& soundSpeedProfile,
                      const RayState& initialState,
                      std::size_t initialSegmentIndex,
                      std::size_t initialRangeSegmentIndex,
                      double nominalStepLength, const StepLimiter& limiter,
                      bool initialStateValidated) {
  return stepRayImpl(soundSpeedProfile, initialState, initialSegmentIndex,
                     initialRangeSegmentIndex, nominalStepLength, limiter,
                     initialStateValidated);
}

RayStepResult stepRay(const GeometrySspEvaluator& soundSpeedProfile,
                      const RayState& initialState,
                      std::size_t initialSegmentIndex, double nominalStepLength,
                      const StepLimiter& limiter) {
  return stepRay(soundSpeedProfile, initialState, initialSegmentIndex, 0U,
                 nominalStepLength, limiter, false);
}

RayStepResult stepRay(const CLinearSsp& soundSpeedProfile,
                      const RayState& initialState,
                      std::size_t initialSegmentIndex, double nominalStepLength,
                      const StepLimiter& limiter, bool initialStateValidated) {
  return stepRayImpl(soundSpeedProfile, initialState, initialSegmentIndex,
                     nominalStepLength, limiter, initialStateValidated);
}

}  // namespace swift_ray::core
