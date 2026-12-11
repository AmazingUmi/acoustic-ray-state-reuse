#include "swift_ray/core/field/frequency_activity_limit.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/frequency_projector.hpp"
#include "../model/ssp_imaginary_sound_speed.hpp"

namespace swift_ray::core {
namespace {

// A frequency is treated as inactive only when its amplitude bound is clearly below the threshold, so that rounding
// differences between this walk and the projector's can never stop a ray the projector still sees as active.
constexpr double kInactiveBelow = kLegacyActiveAmplitudeThreshold * (1.0 - 1.0e-9);

[[nodiscard]] bool hasUnitReflectionMagnitude(const BoundaryModel& boundary) {
  return boundary.kind() == BoundaryKind::Vacuum ||
         boundary.kind() == BoundaryKind::Rigid;
}

}  // namespace

FrequencyActivityLimit::FrequencyActivityLimit(Environment environment, std::vector<double> frequencies,
                                               std::function<double(double)> sourceAmplitudeBound)
    : environment_(std::move(environment)),
      frequencies_(std::move(frequencies)),
      sourceAmplitudeBound_(std::move(sourceAmplitudeBound)) {
  if (frequencies_.empty()) throw ValidationError("activity limit needs at least one frequency");
  for (const double frequency : frequencies_) {
    if (!std::isfinite(frequency) || frequency <= 0.0)
      throw ValidationError("activity limit frequencies must be finite and positive");
  }
  if (hasUnitReflectionMagnitude(environment_.seaSurface()) &&
      hasUnitReflectionMagnitude(environment_.seabed())) return;

  const AbsorptionModelPrepared absorption(environment_.volumeAttenuation());
  const auto& profile = environment_.soundSpeedProfile();
  if (profile.interpolationKind() == SspInterpolationKind::CLinear ||
      profile.interpolationKind() == SspInterpolationKind::Quadrilateral) {
    // C and Q have frequency-independent real samples. Share those across
    // frequencies and keep only the converted attenuation at depth nodes.
    linearWater_.emplace(profile);
    linearImaginarySoundSpeeds_.reserve(frequencies_.size());
    for (const double frequency : frequencies_) {
      auto& speeds = linearImaginarySoundSpeeds_.emplace_back();
      speeds.reserve(profile.points().size());
      for (const auto& node : profile.points()) {
        speeds.push_back(absorption.convert(node.attenuation, frequency,
            node.soundSpeed, node.depth).imaginarySoundSpeed);
      }
    }
    return;
  }
  // Keep the exact complex evaluation and validation for nonlinear profiles.
  nonlinearWater_.reserve(frequencies_.size());
  for (const double frequency : frequencies_)
    nonlinearWater_.emplace_back(profile, frequency, absorption);
}

void FrequencyActivityLimit::begin(RayActivity& activity, double launchAngle) const {
  activity.disabled = false;
  double bound = 0.0;
  try {
    bound = sourceAmplitudeBound_(launchAngle);
  } catch (const ValidationError&) {
    bound = std::numeric_limits<double>::quiet_NaN();
  }
  if (!std::isfinite(bound) || bound < 0.0) {
    // The solver reports an invalid source amplitude itself; here the ray is simply traced in full.
    activity.disabled = true;
    return;
  }
  activity.amplitude.assign(frequencies_.size(), bound);
  activity.alive.clear();
  // Every frequency starts from the same bound, so they are all alive or all inactive from the start.
  if (!(bound < kInactiveBelow))
    for (std::uint32_t f = 0U; f < frequencies_.size(); ++f) activity.alive.push_back(f);
}

void FrequencyActivityLimit::reflect(RayActivity& activity, const ReflectionEvent& event) const {
  if (activity.disabled || activity.alive.empty()) return;
  try {
    if (!linearWater_ && nonlinearWater_.empty()) {
      // With two unit-magnitude boundaries, reflection leaves every lane's
      // amplitude unchanged. Still check the event's acoustic inputs.
      static_cast<void>(projectedReflectionAcoustics(
          environment_, event, {.density = 1.0}, frequencies_.front()));
      return;
    }
    const SspReflectionEdge edge = reflectionWaterEdge(environment_, event);
    SoundSpeedSample water;
    const auto& nodes = environment_.soundSpeedProfile().points();
    if (linearWater_) water = linearWater_->evaluate(event.position, 0U);

    for (std::size_t slot = 0U; slot < activity.alive.size();) {
      const std::uint32_t f = activity.alive[slot];
      const double frequency = frequencies_[f];
      if (linearWater_) {
        const auto segment = water.segmentIndex;
        const auto& speeds = linearImaginarySoundSpeeds_[f];
        // Preserve the projection's validation at this reflection, including
        // the endpoint rules for the minimum integration step.
        if (environment_.soundSpeedProfile().interpolationKind() ==
            SspInterpolationKind::CLinear) {
          const double depthInterval =
              nodes[segment + 1U].depth - nodes[segment].depth;
          const double imaginaryGradient =
              (speeds[segment + 1U] - speeds[segment]) / depthInterval;
          static_cast<void>(detail::cLinearImaginarySoundSpeed(
              event.position.depth, nodes[segment].depth,
              nodes[segment + 1U].depth, speeds[segment], speeds[segment + 1U],
              imaginaryGradient, edge));
        } else {
          static_cast<void>(detail::linearImaginarySoundSpeed(
              event.position.depth, nodes[segment].depth,
              nodes[segment + 1U].depth, speeds[segment], speeds[segment + 1U],
              edge));
        }
      } else {
        water = nonlinearWater_[f].evaluate(event.position, 0U, edge);
      }
      const BoundaryAcousticsResult acoustics = projectedReflectionAcoustics(
          environment_, event, water, frequency);
      const double amplitude = activity.amplitude[f] * acoustics.amplitudeMultiplier;
      if (!std::isfinite(amplitude)) {
        // The projector reports this as an error; keep the whole ray so it still does.
        activity.disabled = true;
        return;
      }
      activity.amplitude[f] = amplitude;
      if (amplitude < kInactiveBelow) {
        activity.alive[slot] = activity.alive.back();
        activity.alive.pop_back();
      } else {
        ++slot;
      }
    }
  } catch (const ValidationError&) {
    activity.disabled = true;
  }
}

}  // namespace swift_ray::core
