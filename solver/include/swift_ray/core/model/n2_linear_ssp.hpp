#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

#include "swift_ray/core/model/environment.hpp"
#include "swift_ray/core/model/sound_speed_types.hpp"
#include "swift_ray/core/numerics/vec2.hpp"

namespace swift_ray::core {

// N²-linear interpolation of a range-independent, two-dimensional SSP
// following BELLHOP semantics.
//
// Each depth segment stores the real N² value at its shallower node and the
// constant N² depth gradient; the sound speed is recovered as 1/sqrt(N²(z)).
// The segment locator mirrors the C-linear hinted behavior: both ends of the
// hinted segment belong to that segment, and queries outside the global
// top/bottom extrapolate the first/last segment.
class N2LinearSsp {
 public:
  explicit N2LinearSsp(const SoundSpeedProfile& profile);

  [[nodiscard]] static constexpr SspGradientContinuity
  gradientContinuity() noexcept {
    return sspGradientContinuity(SspInterpolationKind::N2Linear);
  }
  [[nodiscard]] std::size_t segmentCount() const noexcept {
    return segments_.size();
  }
  // Heap storage owned by this evaluator; shared environment grids are
  // counted once by their environment owner, not by each frequency.
  [[nodiscard]] std::size_t ownedCapacityBytes() const noexcept {
    return depths_.capacity() * sizeof(double) +
           segments_.capacity() * sizeof(Segment);
  }

  [[nodiscard, gnu::always_inline]] inline std::size_t locateSegment(
      double depth, std::size_t previousSegment) const {
    if (!std::isfinite(depth)) [[unlikely]] {
      throwInvalid("SSP query depth must be finite");
    }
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
    double n2AtMinimumDepth{};
    double n2AtMaximumDepth{};
    double n2DepthGradient{};
    double densityAtMinimumDepth{};
    double densityAtMaximumDepth{};
    // Complex-geometry variant (profile carries imaginary node speeds).
    std::complex<double> complexN2AtMinimumDepth{};
    std::complex<double> complexN2AtMaximumDepth{};
    std::complex<double> complexN2DepthGradient{};
  };

  [[nodiscard]] std::size_t locateSegmentOutsideHint(double depth) const;
  [[nodiscard]] SoundSpeedSample evaluateComplexPolynomial(
      Vec2 position, std::size_t segmentIndex) const;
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
    if (complexGeometry_) [[unlikely]] {
      return evaluateComplexPolynomial(position, segmentIndex);
    }
    const Segment& segment = segments_[segmentIndex];
    const double offset = position.depth - segment.minimumDepth;
    // Fortran n2Linear: (1-W)*n2(k) + W*n2(k+1); not n2(k) + offset*slope.
    const double weight = offset / (segment.maximumDepth - segment.minimumDepth);
    const double n2 = (1.0 - weight) * segment.n2AtMinimumDepth +
                      weight * segment.n2AtMaximumDepth;
    if (!std::isfinite(n2) || n2 <= 0.0) [[unlikely]] {
      throwInvalid("interpolated N2 must be finite and positive");
    }
    const double soundSpeed = 1.0 / std::sqrt(n2);
    const double gradient =
        -0.5 * soundSpeed * soundSpeed * soundSpeed * segment.n2DepthGradient;
    const double curvature = 3.0 * gradient * gradient / soundSpeed;
    const double density = (1.0 - weight) * segment.densityAtMinimumDepth +
                           weight * segment.densityAtMaximumDepth;
    if (!std::isfinite(soundSpeed) || !std::isfinite(gradient) ||
        !std::isfinite(curvature) || !std::isfinite(density)) [[unlikely]] {
      throwInvalid("N2-linear SSP evaluation produced an invalid value");
    }
    return SoundSpeedSample{
        .soundSpeed = soundSpeed,
        .imaginarySoundSpeed = 0.0,
        .soundSpeedGradient = Vec2{.range = 0.0, .depth = gradient},
        .soundSpeedHessian =
            SoundSpeedHessian{
                .rangeRange = 0.0, .rangeDepth = 0.0, .depthDepth = curvature},
        .density = density,
        .segmentIndex = segmentIndex};
  }

  std::vector<double> depths_;
  std::vector<Segment> segments_;
  bool complexGeometry_{false};
};

}  // namespace swift_ray::core
