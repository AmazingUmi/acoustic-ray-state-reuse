#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include "swift_ray/core/model/environment.hpp"
#include "swift_ray/core/model/sound_speed_types.hpp"
#include "swift_ray/core/numerics/cubic_spline_coefficients.hpp"

namespace swift_ray::core {

class CubicSplineSsp {
 public:
  explicit CubicSplineSsp(const SoundSpeedProfile& profile);

  [[nodiscard]] static constexpr SspGradientContinuity
  gradientContinuity() noexcept {
    return sspGradientContinuity(SspInterpolationKind::CubicSpline);
  }
  [[nodiscard]] std::size_t segmentCount() const noexcept {
    return coefficients_.size();
  }
  // Heap storage owned by this evaluator; shared environment grids are
  // counted once by their environment owner, not by each frequency.
  [[nodiscard]] std::size_t ownedCapacityBytes() const noexcept {
    return depths_.capacity() * sizeof(double) +
           densitySegments_.capacity() * sizeof(DensitySegment) +
           coefficients_.capacity() * sizeof(RealSplinePolynomial);
  }

  // Defined here: the ray stepper evaluates the profile on every step.
  // The hinted-segment hit is the common case; only a segment change leaves
  // the inline path. Messages match the out-of-line versions.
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
  // splinec.f90 forms SIXTH from default-real literals before assigning it to
  // a real(8) PARAMETER, so the binary32-rounded value matches BELLHOP.
  static constexpr double kFortranSixth = static_cast<double>(1.0F / 6.0F);

  struct DensitySegment {
    double minimumDepth{};
    double maximumDepth{};
    double densityAtMinimumDepth{};
    double densityAtMaximumDepth{};
  };

  struct RealSplinePolynomial {
    double value{};
    double derivative{};
    double curvature{};
    double thirdDerivative{};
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
    const RealSplinePolynomial& polynomial = coefficients_[segmentIndex];
    const double offset = position.depth - densitySegment.minimumDepth;
    const double soundSpeed =
        polynomial.value +
        offset * (polynomial.derivative +
                  offset * (0.5 * polynomial.curvature +
                            kFortranSixth * offset *
                                polynomial.thirdDerivative));
    const double gradient =
        polynomial.derivative +
        offset *
            (polynomial.curvature + 0.5 * offset * polynomial.thirdDerivative);
    const double curvature =
        polynomial.curvature + offset * polynomial.thirdDerivative;
    const double densityWeight =
        offset / (densitySegment.maximumDepth - densitySegment.minimumDepth);
    const double density =
        (1.0 - densityWeight) * densitySegment.densityAtMinimumDepth +
        densityWeight * densitySegment.densityAtMaximumDepth;
    if (!std::isfinite(soundSpeed) || soundSpeed <= 0.0 ||
        !std::isfinite(gradient) || !std::isfinite(curvature) ||
        !std::isfinite(density)) [[unlikely]] {
      throwInvalid("cubic-spline SSP evaluation produced an invalid value");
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
  std::vector<RealSplinePolynomial> coefficients_;
};

}  // namespace swift_ray::core
