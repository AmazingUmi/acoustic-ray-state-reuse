#pragma once

// Private implementation header: the generic ray step, templated on the SSP
// backend and on the limiter type so hot callers can avoid std::function.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/ray/ray_equations.hpp"
#include "swift_ray/core/ray/ray_stepper.hpp"

namespace swift_ray::core::detail {

[[nodiscard]] inline bool finiteArray(const std::array<double, 2>& values) noexcept {
  return std::isfinite(values[0]) && std::isfinite(values[1]);
}

// Cold path of validateState: the original ordered checks, run only after the
// inline test below has failed. Exception type and texts are unchanged.
[[noreturn, gnu::cold, gnu::noinline]] inline void throwInvalidState(
    const RayState& state, std::string_view name) {
  if (!isFinite(state.position) || !isFinite(state.slowness) ||
      !finiteArray(state.dynamicP) || !finiteArray(state.dynamicQ) ||
      !std::isfinite(state.soundSpeed) ||
      !std::isfinite(state.realTravelTime)) {
    throw ValidationError(std::string(name) +
                          " must contain only finite values");
  }
  if (state.soundSpeed <= 0.0) {
    throw ValidationError(std::string(name) + " sound speed must be positive");
  }
  throw ValidationError(std::string(name) +
                        " travel time must be non-negative");
}

// True exactly when every value is finite, the sound speed is positive and the
// travel time is non-negative (the complement of the three throws above).
// Evaluated without branches: |x| <= DBL_MAX is false for infinities and NaN.
[[nodiscard, gnu::always_inline]] inline bool stateIsValid(
    const RayState& state) noexcept {
  constexpr double kMax = std::numeric_limits<double>::max();
  return (std::fabs(state.position.range) <= kMax) &
         (std::fabs(state.position.depth) <= kMax) &
         (std::fabs(state.slowness.range) <= kMax) &
         (std::fabs(state.slowness.depth) <= kMax) &
         (std::fabs(state.dynamicP[0]) <= kMax) &
         (std::fabs(state.dynamicP[1]) <= kMax) &
         (std::fabs(state.dynamicQ[0]) <= kMax) &
         (std::fabs(state.dynamicQ[1]) <= kMax) &
         (state.soundSpeed > 0.0) & (state.soundSpeed <= kMax) &
         (state.realTravelTime >= 0.0) & (state.realTravelTime <= kMax);
}

[[gnu::always_inline]] inline void validateState(const RayState& state,
                                                 std::string_view name) {
  if (!stateIsValid(state)) [[unlikely]] {
    throwInvalidState(state, name);
  }
}

[[noreturn, gnu::cold, gnu::noinline]] inline void throwBadLimiterStep() {
  throw ValidationError(
      "step limiter must return a finite, positive step length");
}

[[noreturn, gnu::cold, gnu::noinline]] inline void throwLimiterIncrease() {
  throw ValidationError(
      "step limiter cannot increase the proposed step length");
}

template <typename Limiter>
[[nodiscard, gnu::always_inline]] inline double applyLimiter(
    const Limiter& limiter, StepLimitPhase phase, Vec2 initialPosition,
    Vec2 unitTangent, std::size_t initialSegmentIndex,
    std::size_t initialRangeSegmentIndex, double nominalStepLength,
    double proposedStepLength) {
  if constexpr (std::is_same_v<Limiter, StepLimiter>) {
    if (!limiter) {
      return proposedStepLength;
    }
  }

  const double limitedStep = limiter(
      StepLimitRequest{.phase = phase,
                       .initialPosition = initialPosition,
                       .unitTangent = unitTangent,
                       .initialSegmentIndex = initialSegmentIndex,
                       .initialRangeSegmentIndex = initialRangeSegmentIndex,
                       .nominalStepLength = nominalStepLength,
                       .proposedStepLength = proposedStepLength});
  if (!(limitedStep > 0.0 && limitedStep <= std::numeric_limits<double>::max()))
      [[unlikely]] {
    throwBadLimiterStep();
  }

  // The tolerance only matters when the limiter returned a longer step than
  // proposed; for limitedStep <= proposedStepLength the comparison below is
  // false whatever the (non-negative) tolerance is.
  if (limitedStep > proposedStepLength) [[unlikely]] {
    const double comparisonTolerance =
        16.0 * std::numeric_limits<double>::epsilon() *
        std::max({1.0, proposedStepLength, limitedStep});
    if (limitedStep > proposedStepLength + comparisonTolerance) {
      throwLimiterIncrease();
    }
  }
  return std::min(limitedStep, proposedStepLength);
}

[[nodiscard, gnu::always_inline]] inline RayState predictorState(
    const RayState& initialState, const SoundSpeedSample& initialSample,
    double halfStep) {
  RayState midpoint = initialState;
  const double soundSpeedSquared =
      initialSample.soundSpeed * initialSample.soundSpeed;
  const double curvature = soundSpeedNormalSecondDerivativeOverSquaredSpeed(
      initialSample.soundSpeedHessian, initialState.slowness);

  const Vec2 initialUnitTangent =
      initialSample.soundSpeed * initialState.slowness;
  midpoint.position = {.range = initialState.position.range + halfStep * initialUnitTangent.range,
                       .depth = initialState.position.depth + halfStep * initialUnitTangent.depth};
  midpoint.slowness = Vec2{
      .range = initialState.slowness.range -
               (halfStep * initialSample.soundSpeedGradient.range) /
                   soundSpeedSquared,
      .depth = initialState.slowness.depth -
               (halfStep * initialSample.soundSpeedGradient.depth) /
                   soundSpeedSquared};
  for (std::size_t index = 0; index < midpoint.dynamicP.size(); ++index) {
    midpoint.dynamicP[index] =
        initialState.dynamicP[index] -
        halfStep * curvature * initialState.dynamicQ[index];
    midpoint.dynamicQ[index] =
        initialState.dynamicQ[index] +
        halfStep * initialSample.soundSpeed * initialState.dynamicP[index];
  }
  midpoint.realTravelTime =
      initialState.realTravelTime + halfStep / initialSample.soundSpeed;
  midpoint.soundSpeed = initialSample.soundSpeed;
  validateState(midpoint, "ray-step predictor state");
  return midpoint;
}

[[gnu::cold, gnu::noinline]] inline void applyGradientJumpSlow(
    RayState& endState, const SoundSpeedSample& initialSample,
    const SoundSpeedSample& endSample, bool crossedDepthSegment) {
  const Vec2 gradientJump =
      endSample.soundSpeedGradient - initialSample.soundSpeedGradient;
  const Vec2 rayNormal{.range = -endState.slowness.depth,
                       .depth = endState.slowness.range};
  const double normalGradientJump = dot(gradientJump, rayNormal);
  const double tangentGradientJump = dot(gradientJump, endState.slowness);

  // Step.f90 gives a simultaneous depth/range crossing to the depth branch.
  const double incidenceTangent =
      crossedDepthSegment ? endState.slowness.range / endState.slowness.depth
                          : -endState.slowness.depth / endState.slowness.range;
  const double jumpCorrection =
      incidenceTangent *
      (2.0 * normalGradientJump - incidenceTangent * tangentGradientJump) /
      endSample.soundSpeed;

  if (!std::isfinite(jumpCorrection)) {
    throw ValidationError(
        "SSP gradient jump produced a non-finite dynamic correction");
  }
  for (std::size_t index = 0; index < endState.dynamicP.size(); ++index) {
    endState.dynamicP[index] -= endState.dynamicQ[index] * jumpCorrection;
  }
}

[[gnu::always_inline]] inline void applyGradientJump(
    RayState& endState, const SoundSpeedSample& initialSample,
    const SoundSpeedSample& endSample) {
  const bool crossedDepthSegment =
      endSample.segmentIndex != initialSample.segmentIndex;
  const bool crossedRangeSegment =
      endSample.rangeSegmentIndex != initialSample.rangeSegmentIndex;
  if (!crossedDepthSegment && !crossedRangeSegment) [[likely]] {
    return;
  }
  applyGradientJumpSlow(endState, initialSample, endSample,
                        crossedDepthSegment);
}

// Sampling adapter keeps all range-independent concrete SSP backends inline
// while forwarding both depth and range hints for QuadrilateralSsp and the
// generic GeometrySspEvaluator backend.
template <typename SspType>
[[nodiscard, gnu::always_inline]] inline SoundSpeedSample sampleStep(
    const SspType& profile, Vec2 position, std::size_t depthHint,
    std::size_t rangeHint) {
  if constexpr (std::is_same_v<SspType, CLinearSsp> ||
                std::is_same_v<SspType, CubicSplineSsp> ||
                std::is_same_v<SspType, PchipSsp> ||
                std::is_same_v<SspType, N2LinearSsp>) {
    static_cast<void>(rangeHint);
    return profile.evaluate(position, depthHint);
  } else {
    return profile.evaluate(position, depthHint, rangeHint);
  }
}

template <typename SspType>
[[nodiscard, gnu::always_inline]] inline SoundSpeedSample loadInitialSample(
    const SspType& profile, Vec2 position, std::size_t depthHint,
    std::size_t rangeHint, const SoundSpeedSample* carriedInitialSample) {
  if constexpr (std::is_same_v<SspType, CLinearSsp>) {
    // CLinearSsp evaluation is trivial and preserves compile-time zero range
    // and Hessian components for downstream constant folding.
    static_cast<void>(carriedInitialSample);
    static_cast<void>(rangeHint);
    return profile.evaluate(position, depthHint);
  } else if constexpr (std::is_same_v<SspType, CubicSplineSsp> ||
                       std::is_same_v<SspType, PchipSsp> ||
                       std::is_same_v<SspType, N2LinearSsp>) {
    static_cast<void>(rangeHint);
    if (carriedInitialSample != nullptr) [[likely]] {
      return SoundSpeedSample{
          .soundSpeed = carriedInitialSample->soundSpeed,
          .imaginarySoundSpeed = 0.0,
          .soundSpeedGradient =
              {.range = 0.0,
               .depth = carriedInitialSample->soundSpeedGradient.depth},
          .soundSpeedHessian =
              {.rangeRange = 0.0,
               .rangeDepth = 0.0,
               .depthDepth =
                   carriedInitialSample->soundSpeedHessian.depthDepth},
          .density = 0.0,
          .segmentIndex = carriedInitialSample->segmentIndex,
          .rangeSegmentIndex = 0U};
    }
    return profile.evaluate(position, depthHint);
  } else {
    if (carriedInitialSample != nullptr) [[likely]] {
      return *carriedInitialSample;
    }
    return sampleStep(profile, position, depthHint, rangeHint);
  }
}

template <typename SspType, typename Limiter>
[[gnu::always_inline]] inline RayStepResult stepRayImplWithSample(
    const SspType& soundSpeedProfile, const RayState& initialState,
    std::size_t initialSegmentIndex, std::size_t initialRangeSegmentIndex,
    double nominalStepLength, const Limiter& limiter,
    bool initialStateValidated,
    const SoundSpeedSample* carriedInitialSample,
    SoundSpeedSample* endSampleOut) {
  if (!initialStateValidated) {
    validateState(initialState, "initial ray state");
  }
  if (!std::isfinite(nominalStepLength) || nominalStepLength <= 0.0) {
    throw ValidationError(
        "nominal ray-step length must be finite and positive");
  }

  const SoundSpeedSample initialSample = loadInitialSample(
      soundSpeedProfile, initialState.position, initialSegmentIndex,
      initialRangeSegmentIndex, carriedInitialSample);
  const Vec2 initialUnitTangent =
      initialSample.soundSpeed * initialState.slowness;

  const double predictorStep = applyLimiter(
      limiter, StepLimitPhase::InitialTangent, initialState.position,
      initialUnitTangent, initialSample.segmentIndex, initialSample.rangeSegmentIndex, nominalStepLength,
      nominalStepLength);
  const double halfPredictorStep = 0.5 * predictorStep;
  RayState midpoint =
      predictorState(initialState, initialSample, halfPredictorStep);

  const SoundSpeedSample midpointSample =
      sampleStep(soundSpeedProfile, midpoint.position, initialSample.segmentIndex,
                 initialSample.rangeSegmentIndex);
  midpoint.soundSpeed = midpointSample.soundSpeed;
  const Vec2 midpointUnitTangent =
      midpointSample.soundSpeed * midpoint.slowness;

  const double actualStep = applyLimiter(
      limiter, StepLimitPhase::PredictedMidpointTangent, initialState.position,
      midpointUnitTangent, initialSample.segmentIndex, initialSample.rangeSegmentIndex, nominalStepLength,
      predictorStep);

  const double midpointBlend = actualStep / (2.0 * halfPredictorStep);
  const double startBlend = 1.0 - midpointBlend;
  const double startWeight = actualStep * startBlend;
  const double midpointWeight = actualStep * midpointBlend;

  const double initialSoundSpeedSquared =
      initialSample.soundSpeed * initialSample.soundSpeed;
  const double midpointSoundSpeedSquared =
      midpointSample.soundSpeed * midpointSample.soundSpeed;
  const double initialCurvature =
      soundSpeedNormalSecondDerivativeOverSquaredSpeed(
          initialSample.soundSpeedHessian, initialState.slowness);
  const double midpointCurvature =
      soundSpeedNormalSecondDerivativeOverSquaredSpeed(
          midpointSample.soundSpeedHessian, midpoint.slowness);

  RayState endState = initialState;
  endState.position = {
      .range = (initialState.position.range + startWeight * initialUnitTangent.range) +
                  midpointWeight * midpointUnitTangent.range,
      .depth = (initialState.position.depth + startWeight * initialUnitTangent.depth) +
                  midpointWeight * midpointUnitTangent.depth};
  // Fortran Step2D: t0 - hw0*gradc0/csq0 - hw1*gradc1/csq1 (multiply, then divide).
  endState.slowness = Vec2{
      .range = (initialState.slowness.range -
                (startWeight * initialSample.soundSpeedGradient.range) /
                    initialSoundSpeedSquared) -
               (midpointWeight * midpointSample.soundSpeedGradient.range) /
                   midpointSoundSpeedSquared,
      .depth = (initialState.slowness.depth -
                (startWeight * initialSample.soundSpeedGradient.depth) /
                    initialSoundSpeedSquared) -
               (midpointWeight * midpointSample.soundSpeedGradient.depth) /
                   midpointSoundSpeedSquared};
  endState.realTravelTime = initialState.realTravelTime +
                            startWeight / initialSample.soundSpeed +
                            midpointWeight / midpointSample.soundSpeed;

  for (std::size_t index = 0; index < endState.dynamicP.size(); ++index) {
    endState.dynamicP[index] =
        initialState.dynamicP[index] -
        startWeight * initialCurvature * initialState.dynamicQ[index] -
        midpointWeight * midpointCurvature * midpoint.dynamicQ[index];
    endState.dynamicQ[index] =
        initialState.dynamicQ[index] +
        startWeight * initialSample.soundSpeed * initialState.dynamicP[index] +
        midpointWeight * midpointSample.soundSpeed * midpoint.dynamicP[index];
  }

  const SoundSpeedSample endSample =
      sampleStep(soundSpeedProfile, endState.position, initialSample.segmentIndex,
                 initialSample.rangeSegmentIndex);
  endState.soundSpeed = endSample.soundSpeed;
  if constexpr (std::is_same_v<SspType, CubicSplineSsp> ||
                std::is_same_v<SspType, PchipSsp>) {
    // Continuous first derivative at SSP depth nodes: no gradient jump.
  } else if constexpr (std::is_same_v<SspType, CLinearSsp> ||
                       std::is_same_v<SspType, N2LinearSsp> ||
                       std::is_same_v<SspType, QuadrilateralSsp>) {
    applyGradientJump(endState, initialSample, endSample);
  } else {
    if (soundSpeedProfile.gradientContinuity() ==
        SspGradientContinuity::DiscontinuousAtNodes) {
      applyGradientJump(endState, initialSample, endSample);
    }
  }
  validateState(endState, "ray-step result state");

  if (endSampleOut != nullptr) {
    *endSampleOut = endSample;
  }
  return RayStepResult{
      .endState = endState,
      .quadrature = StepQuadrature{.stepLength = actualStep,
                                   .startWeight = startWeight,
                                   .midpointWeight = midpointWeight,
                                   .midpoint = midpoint.position},
      .segmentIndex = endSample.segmentIndex,
      .rangeSegmentIndex = endSample.rangeSegmentIndex};
}

template <typename SspType, typename Limiter>
RayStepResult stepRayImpl(const SspType& soundSpeedProfile,
                          const RayState& initialState,
                          std::size_t initialSegmentIndex,
                          std::size_t initialRangeSegmentIndex,
                          double nominalStepLength,
                          const Limiter& limiter,
                          bool initialStateValidated) {
  return stepRayImplWithSample(soundSpeedProfile, initialState,
                               initialSegmentIndex, initialRangeSegmentIndex,
                               nominalStepLength, limiter,
                               initialStateValidated, nullptr, nullptr);
}

// Range-independent callers retain the zero-range-hint convenience entry.
template <typename SspType, typename Limiter>
RayStepResult stepRayImpl(const SspType& soundSpeedProfile,
                         const RayState& initialState,
                         std::size_t initialSegmentIndex,
                         double nominalStepLength, const Limiter& limiter,
                         bool initialStateValidated) {
  return stepRayImpl(soundSpeedProfile, initialState, initialSegmentIndex, 0U,
                     nominalStepLength, limiter, initialStateValidated);
}


}  // namespace swift_ray::core::detail
