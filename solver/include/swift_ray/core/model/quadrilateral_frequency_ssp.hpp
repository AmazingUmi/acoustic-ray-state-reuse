#pragma once

#include <complex>
#include <cstddef>
#include <optional>
#include <vector>

#include "swift_ray/core/model/quadrilateral_ssp.hpp"

namespace swift_ray::core {

class AbsorptionModelPrepared;

// Frequency-dependent view of BELLHOP's two-dimensional `Q` SSP.
//
// Quad obtains real sound speed and all of its spatial derivatives from the
// range-dependent SSP matrix.  Its imaginary sound speed is different: every
// ENV reference-profile node is converted at the requested frequency first,
// using that node's reference real sound speed and raw attenuation; the
// converted values are then interpolated only in depth.  RayReuse carries the
// explicit environment volume attenuation model and node depth.
class QuadrilateralFrequencySsp {
 public:
  QuadrilateralFrequencySsp(const SoundSpeedProfile& profile, double frequency);
  QuadrilateralFrequencySsp(const SoundSpeedProfile& profile, double frequency,
                            const VolumeAttenuation& volumeAttenuation);
  QuadrilateralFrequencySsp(const SoundSpeedProfile& profile, double frequency,
      const AbsorptionModelPrepared& absorption);

  [[nodiscard]] static constexpr SspGradientContinuity
  gradientContinuity() noexcept {
    return sspGradientContinuity(SspInterpolationKind::Quadrilateral);
  }

  [[nodiscard]] double frequency() const noexcept;
  [[nodiscard]] std::size_t segmentCount() const noexcept;
  // Heap storage owned by this evaluator; shared environment grids are
  // counted once by their environment owner, not by each frequency.
  [[nodiscard]] std::size_t ownedCapacityBytes() const noexcept {
    return realProfile_.ownedCapacityBytes() +
           depths_.capacity() * sizeof(double) +
           imaginarySoundSpeeds_.capacity() * sizeof(double);
  }

  [[nodiscard]] std::size_t rangeSegmentCount() const noexcept;
  [[nodiscard]] bool isLossless() const noexcept;
  [[nodiscard]] std::optional<std::complex<double>> uniformComplexSoundSpeed()
      const noexcept;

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
                                          std::size_t previousSegment,
      SspReflectionEdge reflectionEdge = SspReflectionEdge::None) const;
  [[nodiscard]] SoundSpeedSample evaluate(
      Vec2 position, std::size_t previousSegment,
      std::size_t previousRangeSegment,
      SspReflectionEdge reflectionEdge = SspReflectionEdge::None) const;

 private:
  [[nodiscard]] SoundSpeedSample addImaginarySoundSpeed(SoundSpeedSample sample,
                                                        double depth, SspReflectionEdge reflectionEdge) const;

  double frequency_;
  QuadrilateralSsp realProfile_;
  SharedQuadrilateralSspGrid grid_;
  std::vector<double> depths_;
  std::vector<double> imaginarySoundSpeeds_;
};

}  // namespace swift_ray::core
