#pragma once

#include <array>

#include "swift_ray/core/model/environment.hpp"

namespace swift_ray::core {

struct AttenuationConversion {
  double attenuationNpPerMeter{};
  double imaginarySoundSpeed{};
};

// Immutable environment-level absorption preparation. FG coefficients preserve
// the legacy binary32 constants and explicit FMA evaluation order.
class AbsorptionModelPrepared {
 public:
  explicit AbsorptionModelPrepared(VolumeAttenuation volumeAttenuation);
  // FG coefficients are inline; biological layers are shared with Environment.
  [[nodiscard]] std::size_t memoryFootprintBytes() const noexcept {
    return sizeof(*this);
  }

  [[nodiscard]] double attenuation(const RawAttenuation& raw, double frequency,
                                   double soundSpeed, double depth) const;
  [[nodiscard]] AttenuationConversion convert(const RawAttenuation& raw,
      double frequency, double soundSpeed, double depth) const;
 private:
  VolumeAttenuation volumeAttenuation_;
  std::array<double, 7> fg_{};
};

// Converts the immutable parser-facing attenuation specification at one
// frequency.  AttenuationUnit::DecibelsPerMeterKilohertz follows legacy
// Bellhop code F exactly: its raw value is dB/(m*kHz), not dB/(km*kHz).
[[nodiscard]] double attenuationNpPerMeter(const RawAttenuation& attenuation,
                                           double frequency, double soundSpeed);
[[nodiscard]] double attenuationNpPerMeter(
    const RawAttenuation& attenuation,
    const VolumeAttenuation& volumeAttenuation, double frequency,
    double soundSpeed, double depth);

// Updated Thorp formula used by AttenMod.f90, returned in Np/m.
[[nodiscard]] double thorpAttenuationNpPerMeter(double frequency);

[[nodiscard]] double francoisGarrisonAttenuationNpPerMeter(
    const FrancoisGarrisonParameters& parameters, double frequency);

[[nodiscard]] double biologicalAttenuationNpPerMeter(
    const BiologicalAttenuationLayers& layers, double depth, double frequency);

// Bellhop's positive-imaginary-sound-speed convention:
// cImag = attenuationNpPerMeter * c^2 / angularFrequency.
[[nodiscard]] double imaginarySoundSpeedFromAttenuation(
    double attenuationNpPerMeter, double frequency, double soundSpeed);

[[nodiscard]] AttenuationConversion convertAttenuation(
    const RawAttenuation& attenuation, double frequency, double soundSpeed);
[[nodiscard]] AttenuationConversion convertAttenuation(
    const RawAttenuation& attenuation,
    const VolumeAttenuation& volumeAttenuation, double frequency,
    double soundSpeed, double depth);

}  // namespace swift_ray::core
