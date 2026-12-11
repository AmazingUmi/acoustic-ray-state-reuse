#pragma once

#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

#include "swift_ray/core/model/environment.hpp"
#include "swift_ray/core/model/sound_speed_types.hpp"
#include "swift_ray/core/numerics/vec2.hpp"

namespace swift_ray::core {

// C-linear interpolation of a range-independent, two-dimensional SSP.
//
// Segment indices are zero based. The locator deliberately treats both ends of
// the hinted segment as belonging to that segment. This mirrors GetSegz in the
// Fortran implementation: at a profile node the caller's current segment is
// retained, so the depth derivative is the one-sided derivative on the arrival
// side. Queries just outside the global top/bottom use first/last-segment
// extrapolation, matching the minimum-step boundary overshoot in Step2D.
class CLinearSsp {
 public:
  explicit CLinearSsp(const SoundSpeedProfile& profile);

  [[nodiscard]] static constexpr SspGradientContinuity
  gradientContinuity() noexcept {
    return sspGradientContinuity(SspInterpolationKind::CLinear);
  }

  [[nodiscard]] std::size_t segmentCount() const noexcept;
  // Heap storage owned by this evaluator; shared environment grids are
  // counted once by their environment owner, not by each frequency.
  [[nodiscard]] std::size_t ownedCapacityBytes() const noexcept {
    return depths_.capacity() * sizeof(double) +
           segments_.capacity() * sizeof(Segment);
  }


  // Defined here: the ray stepper evaluates the profile three times per step.
  // The hinted-segment hit is the common case; only a segment change leaves
  // the inline path. Messages match the former out-of-line versions.
  [[nodiscard, gnu::always_inline]] inline std::size_t locateSegment(
      double depth, std::size_t previousSegment) const {
    if (!std::isfinite(depth)) [[unlikely]] throwNotFinite("SSP query depth");
    if (previousSegment >= segments_.size()) [[unlikely]] {
      throwInvalid("SSP previous segment index is out of range");
    }
    const Segment& previous = segments_[previousSegment];
    if (depth >= previous.minimumDepth && depth <= previous.maximumDepth) {
      return previousSegment;
    }
    return locateSegmentOutsideHint(depth);
  }

  [[nodiscard]] SoundSpeedSample evaluateAtSegment(
      Vec2 position, std::size_t segmentIndex) const;

  [[nodiscard, gnu::always_inline]] inline SoundSpeedSample evaluate(
      Vec2 position, std::size_t previousSegment) const {
    return evaluatePolynomial(position,
                              locateSegment(position.depth, previousSegment));
  }

 private:
  struct Segment {
    double minimumDepth{};
    double maximumDepth{};
    double soundSpeedAtMinimumDepth{};
    double soundSpeedDepthGradient{};
    double densityAtMinimumDepth{};
    double densityAtMaximumDepth{};
  };

  [[nodiscard]] std::size_t locateSegmentOutsideHint(double depth) const;

  [[noreturn, gnu::cold, gnu::noinline]] static void throwNotFinite(
      std::string_view name);
  [[noreturn, gnu::cold, gnu::noinline]] static void throwInvalid(
      const char* message);

  [[nodiscard, gnu::always_inline]] inline SoundSpeedSample evaluatePolynomial(
      Vec2 position, std::size_t segmentIndex) const {
    if (!isFinite(position)) [[unlikely]] {
      throwInvalid("SSP query position must be finite");
    }
    if (segmentIndex >= segments_.size()) [[unlikely]] {
      throwInvalid("SSP segment index is out of range");
    }
    const Segment& segment = segments_[segmentIndex];
    const double depthOffset = position.depth - segment.minimumDepth;
    const double soundSpeed = segment.soundSpeedAtMinimumDepth +
                              depthOffset * segment.soundSpeedDepthGradient;
    const double weight =
        depthOffset / (segment.maximumDepth - segment.minimumDepth);
    const double density = (1.0 - weight) * segment.densityAtMinimumDepth +
                           weight * segment.densityAtMaximumDepth;

    if (!std::isfinite(soundSpeed)) [[unlikely]] {
      throwNotFinite("interpolated sound speed");
    }
    if (!std::isfinite(density)) [[unlikely]] {
      throwNotFinite("interpolated density");
    }

    return SoundSpeedSample{
        .soundSpeed = soundSpeed,
        .imaginarySoundSpeed = 0.0,
        .soundSpeedGradient =
            Vec2{.range = 0.0, .depth = segment.soundSpeedDepthGradient},
        .soundSpeedHessian =
            SoundSpeedHessian{
                .rangeRange = 0.0, .rangeDepth = 0.0, .depthDepth = 0.0},
        .density = density,
        .segmentIndex = segmentIndex};
  }

  std::vector<double> depths_;
  std::vector<Segment> segments_;
};

}  // namespace swift_ray::core
