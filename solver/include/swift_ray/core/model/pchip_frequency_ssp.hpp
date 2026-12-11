#pragma once

#include <complex>
#include <cstddef>
#include <optional>
#include <vector>

#include "swift_ray/core/model/pchip_ssp.hpp"

namespace swift_ray::core {

class AbsorptionModelPrepared;

class PchipFrequencySsp {
 public:
  PchipFrequencySsp(const SoundSpeedProfile& profile, double frequency);
  PchipFrequencySsp(const SoundSpeedProfile& profile, double frequency,
                    const VolumeAttenuation& volumeAttenuation);
  PchipFrequencySsp(const SoundSpeedProfile& profile, double frequency,
      const AbsorptionModelPrepared& absorption);

  [[nodiscard]] static constexpr SspGradientContinuity
  gradientContinuity() noexcept {
    return sspGradientContinuity(SspInterpolationKind::Pchip);
  }
  [[nodiscard]] double frequency() const noexcept;
  [[nodiscard]] std::size_t segmentCount() const noexcept;
  // Heap storage owned by this evaluator; shared environment grids are
  // counted once by their environment owner, not by each frequency.
  [[nodiscard]] std::size_t ownedCapacityBytes() const noexcept {
    return realProfile_.ownedCapacityBytes() +
           depths_.capacity() * sizeof(double) +
           nodeSoundSpeeds_.capacity() * sizeof(std::complex<double>) +
           coefficients_.capacity() * sizeof(ComplexCubicPolynomial);
  }

  [[nodiscard]] bool isLossless() const noexcept;
  [[nodiscard]] std::optional<std::complex<double>> uniformComplexSoundSpeed()
      const noexcept;
  [[nodiscard]] SoundSpeedSample evaluateAtSegment(
      Vec2 position, std::size_t segmentIndex) const;
  [[nodiscard]] SoundSpeedSample evaluate(Vec2 position,
                                          std::size_t previousSegment,
      SspReflectionEdge reflectionEdge = SspReflectionEdge::None) const;

 private:
  [[nodiscard]] SoundSpeedSample addImaginarySoundSpeed(SoundSpeedSample sample,
                                                        double depth, SspReflectionEdge reflectionEdge) const;

  double frequency_{};
  PchipSsp realProfile_;
  std::vector<double> depths_;
  std::vector<std::complex<double>> nodeSoundSpeeds_;
  std::vector<ComplexCubicPolynomial> coefficients_;
};

}  // namespace swift_ray::core
