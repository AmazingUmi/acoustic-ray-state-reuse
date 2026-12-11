#include "swift_ray/core/model/c_linear_frequency_ssp.hpp"

#include <algorithm>
#include <cmath>

#include "swift_ray/core/acoustics/attenuation.hpp"
#include "swift_ray/core/error.hpp"
#include "ssp_imaginary_sound_speed.hpp"

namespace swift_ray::core {

CLinearFrequencySsp::CLinearFrequencySsp(const SoundSpeedProfile& profile,
                                         double frequency)
    : CLinearFrequencySsp(profile, frequency, VolumeAttenuation{}) {}

CLinearFrequencySsp::CLinearFrequencySsp(
    const SoundSpeedProfile& profile, double frequency,
    const VolumeAttenuation& volumeAttenuation)
    : CLinearFrequencySsp(profile, frequency,
          AbsorptionModelPrepared(volumeAttenuation)) {}

CLinearFrequencySsp::CLinearFrequencySsp(
    const SoundSpeedProfile& profile, double frequency,
    const AbsorptionModelPrepared& absorption)
    : frequency_(frequency), realProfile_(profile) {
  if (!std::isfinite(frequency_) || frequency_ <= 0.0) {
    throw ValidationError("frequency must be finite and positive");
  }

  const std::vector<SoundSpeedPoint>& points = profile.points();
  depths_.reserve(points.size());
  soundSpeedGradients_.reserve(points.size() - 1U);
  imaginarySoundSpeedGradients_.reserve(points.size() - 1U);
  realSoundSpeeds_.reserve(points.size());
  imaginarySoundSpeeds_.reserve(points.size());
  for (const SoundSpeedPoint& point : points) {
    depths_.push_back(point.depth);
    realSoundSpeeds_.push_back(point.soundSpeed);
    imaginarySoundSpeeds_.push_back(
        absorption.convert(point.attenuation, frequency_,
                           point.soundSpeed, point.depth)
            .imaginarySoundSpeed);
  }
  for (std::size_t index = 0; index + 1U < points.size(); ++index) {
    const double depthInterval = points[index + 1U].depth - points[index].depth;
    soundSpeedGradients_.push_back(
        (points[index + 1U].soundSpeed - points[index].soundSpeed) /
        depthInterval);
    const double imaginaryGradient =
        (imaginarySoundSpeeds_[index + 1U] - imaginarySoundSpeeds_[index]) /
        depthInterval;
    if (!std::isfinite(imaginaryGradient)) {
      throw ValidationError(
          "C-linear imaginary sound-speed depth gradient must be finite");
    }
    imaginarySoundSpeedGradients_.push_back(imaginaryGradient);
  }
}

double CLinearFrequencySsp::frequency() const noexcept { return frequency_; }

std::size_t CLinearFrequencySsp::segmentCount() const noexcept {
  return realProfile_.segmentCount();
}

bool CLinearFrequencySsp::isLossless() const noexcept {
  return std::ranges::all_of(imaginarySoundSpeeds_,
                             [](double value) { return value == 0.0; });
}

std::optional<std::complex<double>>
CLinearFrequencySsp::uniformComplexSoundSpeed() const noexcept {
  const double realValue = realSoundSpeeds_.front();
  const double imaginaryValue = imaginarySoundSpeeds_.front();
  const bool uniformReal = std::ranges::all_of(
      realSoundSpeeds_,
      [realValue](double value) { return value == realValue; });
  const bool uniformImaginary = std::ranges::all_of(
      imaginarySoundSpeeds_,
      [imaginaryValue](double value) { return value == imaginaryValue; });
  if (!uniformReal || !uniformImaginary) {
    return std::nullopt;
  }
  return std::complex<double>{realValue, imaginaryValue};
}

double CLinearFrequencySsp::imaginarySoundSpeed(
    double depth, std::size_t segment, SspReflectionEdge reflectionEdge) const {
  return detail::cLinearImaginarySoundSpeed(
      depth, depths_[segment], depths_[segment + 1U],
      imaginarySoundSpeeds_[segment], imaginarySoundSpeeds_[segment + 1U],
      imaginarySoundSpeedGradients_[segment], reflectionEdge);
}

CLinearFrequencySsp::ComplexSpeed CLinearFrequencySsp::evaluateComplex(
    double depth, std::size_t previousSegment,
    SspReflectionEdge reflectionEdge) const {
  // Mirrors CLinearSsp::locateSegment (hinted segment is closed at both ends).
  if (!std::isfinite(depth)) {
    throw ValidationError("SSP query depth must be finite");
  }
  const std::size_t segmentCount = soundSpeedGradients_.size();
  if (previousSegment >= segmentCount) {
    throw ValidationError("SSP previous segment index is out of range");
  }
  std::size_t segment = previousSegment;
  if (!(depth >= depths_[previousSegment] &&
        depth <= depths_[previousSegment + 1U])) {
    if (depth < depths_.front()) {
      segment = 0U;
    } else if (depth > depths_.back()) {
      segment = segmentCount - 1U;
    } else {
      const auto upperNode =
          std::lower_bound(depths_.begin(), depths_.end(), depth);
      segment = upperNode == depths_.begin()
                    ? 0U
                    : std::min(static_cast<std::size_t>(
                                   upperNode - depths_.begin()) - 1U,
                               segmentCount - 1U);
    }
  }
  // Mirrors CLinearSsp::evaluatePolynomial.
  const double depthOffset = depth - depths_[segment];
  const double soundSpeed =
      realSoundSpeeds_[segment] + depthOffset * soundSpeedGradients_[segment];
  if (!std::isfinite(soundSpeed)) {
    throw ValidationError("interpolated sound speed must be finite");
  }
  return {soundSpeed, imaginarySoundSpeed(depth, segment, reflectionEdge),
          segment};
}

SoundSpeedSample CLinearFrequencySsp::evaluateAtSegment(
    Vec2 position, std::size_t segmentIndex) const {
  SoundSpeedSample sample = realProfile_.evaluateAtSegment(position, segmentIndex);
  sample.imaginarySoundSpeed = imaginarySoundSpeed(
      position.depth, segmentIndex, SspReflectionEdge::None);
  return sample;
}

SoundSpeedSample CLinearFrequencySsp::evaluate(
    Vec2 position, std::size_t previousSegment,
    SspReflectionEdge reflectionEdge) const {
  SoundSpeedSample sample = realProfile_.evaluate(position, previousSegment);
  sample.imaginarySoundSpeed = imaginarySoundSpeed(
      position.depth, sample.segmentIndex, reflectionEdge);
  return sample;
}

}  // namespace swift_ray::core
