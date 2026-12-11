#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include "swift_ray/core/model/environment.hpp"
#include "swift_ray/core/model/sound_speed_types.hpp"
#include "swift_ray/core/numerics/pchip_coefficients.hpp"

namespace swift_ray::core {

class PchipSsp {
 public:
  explicit PchipSsp(const SoundSpeedProfile& profile);

  [[nodiscard]] static constexpr SspGradientContinuity
  gradientContinuity() noexcept {
    return sspGradientContinuity(SspInterpolationKind::Pchip);
  }
  [[nodiscard]] std::size_t segmentCount() const noexcept {
    return coefficients_.size();
  }
  // Heap storage owned by this evaluator; shared environment grids are
  // counted once by their environment owner, not by each frequency.
  [[nodiscard]] std::size_t ownedCapacityBytes() const noexcept {
    return depths_.capacity() * sizeof(double) +
           densitySegments_.capacity() * sizeof(DensitySegment) +
           coefficients_.capacity() * sizeof(RealCubicPolynomial);
  }

  [[nodiscard, gnu::always_inline]] inline std::size_t locateSegment(
      double depth, std::size_t previousSegment) const {
    if (!std::isfinite(depth)) [[unlikely]] {
      throwInvalid("SSP query depth must be finite");
    }
    if (previousSegment >= coefficients_.size()) [[unlikely]] {
      throwInvalid("SSP previous segment index is out of range");
    }
    const DensitySegment& previous = densitySegments_[previousSegment];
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
  struct DensitySegment {
    double minimumDepth{};
    double maximumDepth{};
    double densityAtMinimumDepth{};
    double densityAtMaximumDepth{};
  };

  struct RealCubicPolynomial {
    double constant{};
    double linear{};
    double quadratic{};
    double cubic{};
  };

  [[nodiscard]] std::size_t locateSegmentOutsideHint(double depth) const;
  [[noreturn, gnu::cold, gnu::noinline]] static void throwInvalid(
      const char* message);

  [[nodiscard, gnu::always_inline]] inline SoundSpeedSample evaluatePolynomial(
      Vec2 position, std::size_t segmentIndex) const {
    if (!isFinite(position)) [[unlikely]] {
      throwInvalid("SSP query position must be finite");
    }
    if (segmentIndex >= coefficients_.size()) [[unlikely]] {
      throwInvalid("SSP segment index is out of range");
    }
    const DensitySegment& densitySegment = densitySegments_[segmentIndex];
    const RealCubicPolynomial& polynomial = coefficients_[segmentIndex];
    const double offset = position.depth - densitySegment.minimumDepth;
    const double soundSpeed =
        polynomial.constant +
        offset * (polynomial.linear +
                  offset * (polynomial.quadratic + offset * polynomial.cubic));
    // Fortran groups 3.0D0*C4*xt as (3*C4)*xt, not (3*xt)*C4.
    const double gradient =
        polynomial.linear +
        offset * (2.0 * polynomial.quadratic + 3.0 * polynomial.cubic * offset);
    const double curvature =
        2.0 * polynomial.quadratic + 6.0 * polynomial.cubic * offset;
    const double densityWeight =
        offset / (densitySegment.maximumDepth - densitySegment.minimumDepth);
    const double density =
        (1.0 - densityWeight) * densitySegment.densityAtMinimumDepth +
        densityWeight * densitySegment.densityAtMaximumDepth;
    if (!std::isfinite(soundSpeed) || soundSpeed <= 0.0 ||
        !std::isfinite(gradient) || !std::isfinite(curvature) ||
        !std::isfinite(density)) [[unlikely]] {
      throwInvalid("PCHIP SSP evaluation produced an invalid value");
    }
    return {.soundSpeed = soundSpeed,
            .imaginarySoundSpeed = 0.0,
            .soundSpeedGradient = {.range = 0.0, .depth = gradient},
            .soundSpeedHessian = {.rangeRange = 0.0,
                                  .rangeDepth = 0.0,
                                  .depthDepth = curvature},
            .density = density,
            .segmentIndex = segmentIndex};
  }

  std::vector<double> depths_;
  std::vector<DensitySegment> densitySegments_;
  std::vector<RealCubicPolynomial> coefficients_;
};

}  // namespace swift_ray::core
