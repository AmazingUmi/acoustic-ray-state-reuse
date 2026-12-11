#pragma once

#include <cstddef>
#include <functional>

#include "swift_ray/core/model/c_linear_ssp.hpp"
#include "swift_ray/core/model/sound_speed_evaluator.hpp"
#include "swift_ray/core/numerics/vec2.hpp"
#include "swift_ray/core/ray/ray_path.hpp"

namespace swift_ray::core {

enum class StepLimitPhase {
  InitialTangent,
  PredictedMidpointTangent,
};

struct StepLimitRequest {
  StepLimitPhase phase{StepLimitPhase::InitialTangent};
  Vec2 initialPosition;
  Vec2 unitTangent;
  std::size_t initialSegmentIndex{};
  std::size_t initialRangeSegmentIndex{};
  double nominalStepLength{};
  double proposedStepLength{};
};

using StepLimiter = std::function<double(const StepLimitRequest&)>;

struct RayStepResult {
  RayState endState;
  StepQuadrature quadrature;
  std::size_t segmentIndex{};
  std::size_t rangeSegmentIndex{};
};

// Advances one modified-Heun/box step.
//
// If provided, limiter is called twice, matching the two ReduceStep2D calls in
// Step.f90. The first result fixes the predictor midpoint. The second call may
// further shorten the final step; the predictor is intentionally not recomputed
// and the returned quadrature weights describe the resulting blended update.
//
// initialStateValidated may be set only when initialState is bit-identical to
// the endState of a previous successful stepRay call; it skips the repeated
// finiteness/positivity validation of that state and nothing else.
//
// This layer contains no reflection, absorption, or complex-time behavior.
[[nodiscard]] RayStepResult stepRay(
    const GeometrySspEvaluator& soundSpeedProfile, const RayState& initialState,
    std::size_t initialSegmentIndex, std::size_t initialRangeSegmentIndex,
    double nominalStepLength, const StepLimiter& limiter = {},
    bool initialStateValidated = false);

// Range-independent compatibility overload. Its range hint is always zero.
[[nodiscard]] RayStepResult stepRay(
    const GeometrySspEvaluator& soundSpeedProfile, const RayState& initialState,
    std::size_t initialSegmentIndex, double nominalStepLength,
    const StepLimiter& limiter = {});

[[nodiscard]] RayStepResult stepRay(const CLinearSsp& soundSpeedProfile,
                                    const RayState& initialState,
                                    std::size_t initialSegmentIndex,
                                    double nominalStepLength,
                                    const StepLimiter& limiter = {},
                                    bool initialStateValidated = false);

}  // namespace swift_ray::core
