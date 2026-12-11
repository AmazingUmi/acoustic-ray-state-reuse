#pragma once

#include <complex>
#include <cstddef>
#include <optional>
#include <vector>

#include "swift_ray/core/model/c_linear_ssp.hpp"

namespace swift_ray::core {

class AbsorptionModelPrepared;

// Frequency-dependent view of a C-linear SSP.
//
// Bellhop converts every tabulated SSP node to complex sound speed before it
// forms the C-linear slope.  Interpolating raw attenuation or converting the
// already-interpolated real sound speed is not equivalent for all attenuation
// models, so this class retains the converted imaginary value at every node.
class CLinearFrequencySsp {
 public:
  CLinearFrequencySsp(const SoundSpeedProfile& profile, double frequency);
  CLinearFrequencySsp(const SoundSpeedProfile& profile, double frequency,
                      const VolumeAttenuation& volumeAttenuation);
  CLinearFrequencySsp(const SoundSpeedProfile& profile, double frequency,
      const AbsorptionModelPrepared& absorption);

  [[nodiscard]] static constexpr SspGradientContinuity
  gradientContinuity() noexcept {
    return sspGradientContinuity(SspInterpolationKind::CLinear);
  }

  [[nodiscard]] double frequency() const noexcept;
  [[nodiscard]] std::size_t segmentCount() const noexcept;
  // Heap storage owned by this evaluator; shared environment grids are
  // counted once by their environment owner, not by each frequency.
  [[nodiscard]] std::size_t ownedCapacityBytes() const noexcept {
    return realProfile_.ownedCapacityBytes() +
           depths_.capacity() * sizeof(double) +
           realSoundSpeeds_.capacity() * sizeof(double) +
           imaginarySoundSpeeds_.capacity() * sizeof(double) +
           soundSpeedGradients_.capacity() * sizeof(double) +
           imaginarySoundSpeedGradients_.capacity() * sizeof(double);
  }

  // These queries let the frequency projector bypass repeated C-linear
  // evaluation without changing the general nonuniform path.
  [[nodiscard]] bool isLossless() const noexcept;
  [[nodiscard]] std::optional<std::complex<double>> uniformComplexSoundSpeed()
      const noexcept;

  [[nodiscard]] SoundSpeedSample evaluateAtSegment(
      Vec2 position, std::size_t segmentIndex) const;

  [[nodiscard]] SoundSpeedSample evaluate(Vec2 position,
                                          std::size_t previousSegment,
      SspReflectionEdge reflectionEdge = SspReflectionEdge::None) const;

  // Complex sound speed at one depth, for the frequency projector only.
  // Performs the same segment search and the same arithmetic, in the same
  // order, as evaluate() does for the real and imaginary parts, but builds
  // neither the Hessian/density/gradient sample nor goes through a variant.
  // The caller guarantees a finite range coordinate (frozen ray caches are
  // validated at freeze time).
  struct ComplexSpeed {
    double soundSpeed;
    double imaginarySoundSpeed;
    std::size_t segmentIndex;
  };
  [[nodiscard]] ComplexSpeed evaluateComplex(
      double depth, std::size_t previousSegment,
      SspReflectionEdge reflectionEdge = SspReflectionEdge::None) const;

 private:
  [[nodiscard]] double imaginarySoundSpeed(
      double depth, std::size_t segment, SspReflectionEdge reflectionEdge) const;

  double frequency_;
  CLinearSsp realProfile_;
  std::vector<double> depths_;
  std::vector<double> realSoundSpeeds_;
  std::vector<double> imaginarySoundSpeeds_;
  // (c[i+1] - c[i]) / (z[i+1] - z[i]), matching sspMod.f90 SSP%cz.
  std::vector<double> soundSpeedGradients_;
  std::vector<double> imaginarySoundSpeedGradients_;
};

}  // namespace swift_ray::core
