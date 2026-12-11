#pragma once

#include <complex>
#include <cstddef>
#include <optional>
#include <utility>
#include <variant>

#include "swift_ray/core/model/c_linear_frequency_ssp.hpp"
#include "swift_ray/core/model/c_linear_ssp.hpp"
#include "swift_ray/core/model/cubic_spline_frequency_ssp.hpp"
#include "swift_ray/core/model/cubic_spline_ssp.hpp"
#include "swift_ray/core/model/environment.hpp"
#include "swift_ray/core/model/n2_linear_frequency_ssp.hpp"
#include "swift_ray/core/model/n2_linear_ssp.hpp"
#include "swift_ray/core/model/pchip_frequency_ssp.hpp"
#include "swift_ray/core/model/pchip_ssp.hpp"
#include "swift_ray/core/model/quadrilateral_frequency_ssp.hpp"
#include "swift_ray/core/model/quadrilateral_ssp.hpp"
#include "swift_ray/core/model/sound_speed_types.hpp"
#include "swift_ray/core/numerics/vec2.hpp"

namespace swift_ray::core {

// Runtime-selected, value-owned SSP evaluator. The variant is visited without
// allocation; concrete evaluators retain the exact Bellhop interpolation and
// segment-hint behavior in their own implementations.
class GeometrySspEvaluator {
 public:
  explicit GeometrySspEvaluator(const SoundSpeedProfile& profile);

  [[nodiscard]] SspInterpolationKind interpolationKind() const noexcept;
  [[nodiscard]] SspGradientContinuity gradientContinuity() const noexcept;
  [[nodiscard]] std::size_t segmentCount() const noexcept;
  [[nodiscard]] std::size_t ownedCapacityBytes() const noexcept;
  [[nodiscard]] std::size_t rangeSegmentCount() const noexcept;
  [[nodiscard]] std::size_t locateSegment(double depth,
                                          std::size_t previousSegment) const;
  [[nodiscard]] std::size_t locateRangeSegment(
      double range, std::size_t previousRangeSegment) const;
  [[nodiscard]] double minimumRangeForSegment(
      std::size_t rangeSegmentIndex) const;
  [[nodiscard]] double maximumRangeForSegment(
      std::size_t rangeSegmentIndex) const;
  [[nodiscard]] SoundSpeedSample evaluateAtSegment(
      Vec2 position, std::size_t segmentIndex) const;
  [[nodiscard]] SoundSpeedSample evaluateAtSegments(
      Vec2 position, std::size_t segmentIndex,
      std::size_t rangeSegmentIndex) const;
  [[nodiscard]] SoundSpeedSample evaluate(Vec2 position,
                                          std::size_t previousSegment) const;
  [[nodiscard]] SoundSpeedSample evaluate(
      Vec2 position, std::size_t previousSegment,
      std::size_t previousRangeSegment) const;
  // Concrete backend access for hot loops that want to bypass the variant.
  template <typename Visitor>
  decltype(auto) visitBackend(Visitor&& visitor) const {
    return std::visit(std::forward<Visitor>(visitor), backend_);
  }
  // True for every backend whose range-segment bounds are (-inf, +inf).
  [[nodiscard]] bool isRangeIndependent() const noexcept {
    return !std::holds_alternative<QuadrilateralSsp>(backend_);
  }

 private:
  using Backend = std::variant<CLinearSsp, PchipSsp, N2LinearSsp,
                               CubicSplineSsp, QuadrilateralSsp>;

  SspInterpolationKind interpolationKind_;
  Backend backend_;
};

// Frequency-dependent counterpart used while projecting complex travel time
// and attenuation. Geometry callers never see this type.
class FrequencySspEvaluator {
 public:
  FrequencySspEvaluator(const SoundSpeedProfile& profile, double frequency);
  FrequencySspEvaluator(const SoundSpeedProfile& profile, double frequency,
                        const VolumeAttenuation& volumeAttenuation);
  FrequencySspEvaluator(const Environment& environment, double frequency);
  FrequencySspEvaluator(const SoundSpeedProfile& profile, double frequency,
                        const AbsorptionModelPrepared& absorption);

  [[nodiscard]] SspInterpolationKind interpolationKind() const noexcept;
  [[nodiscard]] SspGradientContinuity gradientContinuity() const noexcept;
  [[nodiscard]] double frequency() const noexcept;
  [[nodiscard]] std::size_t segmentCount() const noexcept;
  [[nodiscard]] std::size_t ownedCapacityBytes() const noexcept;
  [[nodiscard]] std::size_t rangeSegmentCount() const noexcept;
  [[nodiscard]] std::size_t locateRangeSegment(
      double range, std::size_t previousRangeSegment) const;
  [[nodiscard]] double minimumRangeForSegment(
      std::size_t rangeSegmentIndex) const;
  [[nodiscard]] double maximumRangeForSegment(
      std::size_t rangeSegmentIndex) const;
  [[nodiscard]] bool isLossless() const noexcept;
  [[nodiscard]] std::optional<std::complex<double>> uniformComplexSoundSpeed()
      const noexcept;
  // Non-null only for the C-linear backend (projector fast path).
  [[nodiscard]] const CLinearFrequencySsp* asCLinear() const noexcept {
    return std::get_if<CLinearFrequencySsp>(&backend_);
  }
  [[nodiscard]] SoundSpeedSample evaluateAtSegment(
      Vec2 position, std::size_t segmentIndex) const;
  [[nodiscard]] SoundSpeedSample evaluateAtSegments(
      Vec2 position, std::size_t segmentIndex,
      std::size_t rangeSegmentIndex) const;
  [[nodiscard]] SoundSpeedSample evaluate(
      Vec2 position, std::size_t previousSegment,
      SspReflectionEdge reflectionEdge = SspReflectionEdge::None) const;
  [[nodiscard]] SoundSpeedSample evaluate(
      Vec2 position, std::size_t previousSegment,
      std::size_t previousRangeSegment) const;

 private:
  using Backend =
      std::variant<CLinearFrequencySsp, PchipFrequencySsp, N2LinearFrequencySsp,
                   CubicSplineFrequencySsp, QuadrilateralFrequencySsp>;

  SspInterpolationKind interpolationKind_;
  Backend backend_;
};

}  // namespace swift_ray::core
