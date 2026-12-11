#include "swift_ray/core/field/geometric_contribution.hpp"
#include "swift_ray/core/numerics/floating_spacing.hpp"
#include "swift_ray/core/field/legacy_accumulation.hpp"
#include "swift_ray/core/field/cartesian_beam_delay.hpp"
#include "swift_ray/core/field/geometric_gaussian_influence.hpp"
#include "swift_ray/core/field/validation_memo.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/depth_index_range.hpp"
#include "swift_ray/core/field/gaussian_beam_bounds.hpp"
#include "swift_ray/core/field/finite_checks.hpp"
#include "swift_ray/core/field/influence_work.hpp"
#include "swift_ray/core/field/broadband_arrival_workspace.hpp"
#include "swift_ray/core/field/fused_beam_scratch.hpp"
#include "swift_ray/core/field/fused_intensity_workspace.hpp"
#include "swift_ray/core/field/fused_pressure_workspace.hpp"

namespace swift_ray::core {
namespace {
constexpr double kBeamWindow = 4.0;

double spacing(double value) { return swift_ray::core::floatingSpacing(value); }
std::size_t activeCount(const RayFrequencyState& state,
                        std::optional<std::size_t> queryPointCount = std::nullopt) {
  return activeCountOf(state, queryPointCount.value_or(state.points.size()));
}
bool crosses(double previous, double current) {
  return (current <= 0.0 && previous > 0.0) ||
         (current >= 0.0 && previous < 0.0);
}

// Depth indices that can survive the test `depth < low || depth > high -> skip`.
// ReceiverGrid depths are non-decreasing, so for a rectilinear grid they form
// one contiguous range; the others were skipped one by one with no effect but
// the receiver-visit count, which callers add in bulk. Irregular grids (one
// depth per range) and unordered or NaN windows keep the full range.
std::pair<std::size_t, std::size_t> candidateDepthRange(
    const ReceiverGrid& receivers, double low, double high) {
  const std::size_t count = receivers.receiversPerRange();
  if (receivers.isIrregular() || !(low <= high)) return {0U, count};
  const std::vector<double>& depths = receivers.depths();
  return depthIndexRange(depths.data(), depths.size(), low, high);
}

// exp(x) with the libm call skipped for x == +-0, where it is exactly 1.0.
// The attenuation exponent is the imaginary part of the complex travel time,
// which is exactly zero in a lossless water column.
[[gnu::always_inline]] inline double expOrOne(double x) {
  return x == 0.0 ? 1.0 : std::exp(x);
}

[[gnu::cold, gnu::noinline]] void validateGaussianPressureHit(
    double qInterpolated, double geometricSigma, double nearFieldSigma,
    double wavelengthSigma, double sigma1, double gaussianWeight,
    double amplitudeConstant, double phaseAtReceiver,
    std::complex<double> delay, bool lossless,
    std::complex<double> pressureIncrement,
    std::complex<double> updatedPressure) {
  requireFinite(qInterpolated, "geometric Gaussian interpolated q");
  requireFinite(geometricSigma, "geometric Gaussian geometric sigma");
  requireFinite(nearFieldSigma, "geometric Gaussian near-field sigma");
  requireFinite(wavelengthSigma, "geometric Gaussian wavelength sigma");
  requireFinite(sigma1, "geometric Gaussian sigma1");
  requireFinite(gaussianWeight, "geometric Gaussian weight");
  requireFinite(amplitudeConstant, "geometric Gaussian amplitude constant");
  requireFinite(phaseAtReceiver, "geometric Gaussian caustic phase");
  if (lossless) {
    requireFinite(delay.real(), "geometric Gaussian delay");
  } else {
    requireFiniteComplex(delay, "geometric Gaussian delay");
  }
  requireFiniteComplex(pressureIncrement,
                       "geometric Gaussian pressure increment");
  requireFiniteComplex(updatedPressure,
                       "geometric Gaussian accumulated pressure");
}

[[gnu::cold, gnu::noinline]] void validateGaussianIntensityHit(
    double qInterpolated, double geometricSigma, double nearFieldSigma,
    double wavelengthSigma, double sigma1, double gaussianWeight,
    double amplitudeConstant, double phaseAtReceiver,
    std::complex<double> delay, bool lossless,
    double intensityIncrement, bool checkUpdated, double updatedIntensity) {
  requireFinite(qInterpolated, "geometric Gaussian interpolated q");
  requireFinite(geometricSigma, "geometric Gaussian geometric sigma");
  requireFinite(nearFieldSigma, "geometric Gaussian near-field sigma");
  requireFinite(wavelengthSigma, "geometric Gaussian wavelength sigma");
  requireFinite(sigma1, "geometric Gaussian sigma1");
  requireFinite(gaussianWeight, "geometric Gaussian weight");
  requireFinite(amplitudeConstant, "geometric Gaussian amplitude constant");
  requireFinite(phaseAtReceiver, "geometric Gaussian caustic phase");
  if (lossless) {
    requireFinite(delay.real(), "geometric Gaussian delay");
  } else {
    requireFiniteComplex(delay, "geometric Gaussian delay");
  }
  if (!std::isfinite(intensityIncrement) || intensityIncrement < 0.0) {
    throw ValidationError(
        "geometric Gaussian intensity increment must be finite and non-negative");
  }
  if (checkUpdated && !std::isfinite(updatedIntensity)) {
    throw ValidationError("accumulated intensity must remain finite");
  }
}

[[gnu::cold, gnu::noinline]] void validateGaussianArrivalHit(
    double qInterpolated, double geometricSigma, double nearFieldSigma,
    double wavelengthSigma, double sigma1, double gaussianWeight,
    double amplitudeConstant, double phaseAtReceiver,
    std::complex<double> delay) {
  requireFinite(qInterpolated, "geometric Gaussian interpolated q");
  requireFinite(geometricSigma, "geometric Gaussian geometric sigma");
  requireFinite(nearFieldSigma, "geometric Gaussian near-field sigma");
  requireFinite(wavelengthSigma, "geometric Gaussian wavelength sigma");
  requireFinite(sigma1, "geometric Gaussian sigma1");
  requireFinite(gaussianWeight, "geometric Gaussian weight");
  requireFinite(amplitudeConstant, "geometric Gaussian amplitude constant");
  requireFinite(phaseAtReceiver, "geometric Gaussian caustic phase");
  requireFiniteComplex(delay, "geometric Gaussian delay");
}

GeometricGaussianWidthBranch classifyWidthBranch(
    double geometricSigma, double nearFieldSigma,
    double wavelengthSigma) noexcept {
  const double broadeningSigma = std::min(nearFieldSigma, wavelengthSigma);
  if (geometricSigma >= broadeningSigma) {
    return GeometricGaussianWidthBranch::Geometric;
  }
  return nearFieldSigma <= wavelengthSigma
             ? GeometricGaussianWidthBranch::NearField
             : GeometricGaussianWidthBranch::WavelengthCap;
}

void validate(const ReceiverGrid& receivers, const RayGeometryView& path,
              const RayFrequencyState& state, double launchSpacing,
              std::optional<std::size_t> queryPointCount = std::nullopt) {
  const auto count = queryPointCount.value_or(path.points.size());
  if (!std::isfinite(launchSpacing) || launchSpacing <= 0.0)
    throw ValidationError(
        "geometric Gaussian launch-angle spacing must be positive and finite");
  if (path.points.size() < 2U || path.points.size() != count ||
      (queryPointCount.has_value() ? !frequencyStateCovers(state, count)
                                   : !frequencyStateMatches(state, count)))
    throw ValidationError(
        "geometric Gaussian geometry and frequency point counts must match");
  if (!state.points.front().active || receivers.depthCount() == 0U ||
      receivers.rangeCount() == 0U)
    throw ValidationError("geometric Gaussian input is invalid");
  const auto storedCount = std::min(count, state.points.size());
  if (validationMemoHit(ValidationCheck::GaussianFrequencyPoints, state, path, storedCount)) return;
  for (const auto& point : std::span(state.points).first(storedCount)) {
    recordInfluencePointVisit();
    if (!std::isfinite(point.amplitude) || point.amplitude < 0.0 ||
        !std::isfinite(point.reflectionPhase) ||
        !std::isfinite(point.complexTravelTime.real()) ||
        !std::isfinite(point.complexTravelTime.imag()))
      throw ValidationError("geometric Gaussian frequency point is invalid");
  }
  validationMemoRecord(ValidationCheck::GaussianFrequencyPoints, state, path, storedCount);
}

void validateField(const ReceiverGrid& receivers,
                   const FrequencyWorkspace* pressureWorkspace,
                   const IntensityWorkspace* intensityWorkspace,
                   const RayGeometryView& path, const RayFrequencyState& state,
                   double launchSpacing,
                   const std::optional<GeometricGaussianDiagnosticRequest>&
                       diagnosticRequest,
                   std::optional<std::size_t> queryPointCount = std::nullopt,
                   bool scanWorkspace = true) {
  validate(receivers, path, state, launchSpacing, queryPointCount);
  if ((pressureWorkspace == nullptr) == (intensityWorkspace == nullptr)) {
    throw ValidationError(
        "geometric Gaussian field influence requires exactly one workspace");
  }
  const double workspaceFrequency = pressureWorkspace != nullptr
                                        ? pressureWorkspace->frequency()
                                        : intensityWorkspace->frequency();
  const std::size_t workspaceDepthCount =
      pressureWorkspace != nullptr ? pressureWorkspace->depthCount()
                                   : intensityWorkspace->depthCount();
  const std::size_t workspaceRangeCount =
      pressureWorkspace != nullptr ? pressureWorkspace->rangeCount()
                                   : intensityWorkspace->rangeCount();
  if (workspaceFrequency != state.frequency ||
      workspaceDepthCount != receivers.receiversPerRange() ||
      workspaceRangeCount != receivers.rangeCount()) {
    throw ValidationError(
        "geometric Gaussian workspace metadata must match the run");
  }
  if (!validationMemoHit(ValidationCheck::GaussianRayInputs, state, path, path.points.size())) {
    bool inactiveSeen = false;
    for (const RayFrequencyPoint& point :
         std::span(state.points).first(path.points.size())) {
      recordInfluencePointVisit();
      if (inactiveSeen && point.active) {
        throw ValidationError(
            "geometric Gaussian active prefix must be contiguous");
      }
      inactiveSeen = inactiveSeen || !point.active;
    }
    for (const auto& point : path.points) {
      recordInfluencePointVisit();
      if (!isFinite(point.position) || !isFinite(point.slowness) ||
          !std::isfinite(point.dynamicQ[0U]) ||
          !std::isfinite(point.soundSpeed) || point.soundSpeed <= 0.0 ||
          !std::isfinite(point.realTravelTime)) {
        throw ValidationError(
            "geometric Gaussian ray path contains an invalid state");
      }
    }
    validationMemoRecord(ValidationCheck::GaussianRayInputs, state, path, path.points.size());
  }
  // A caller that owns the workspace and only ever updates it through the
  // checked kernels (the single-frequency solver) passes scanWorkspace = false:
  // rescanning every cell once per ray costs rays x cells for no new information.
  if (!scanWorkspace) {
  } else if (pressureWorkspace != nullptr) {
    for (const std::complex<double> pressure : pressureWorkspace->pressure()) {
      requireFiniteComplex(pressure,
                           "geometric Gaussian existing workspace pressure");
    }
  } else {
    for (const double intensity : intensityWorkspace->intensity()) {
      if (!std::isfinite(intensity) || intensity < 0.0) {
        throw ValidationError(
            "geometric Gaussian existing workspace intensity must be finite "
            "and non-negative");
      }
    }
  }
  if (diagnosticRequest.has_value() &&
      (diagnosticRequest->receiverRangeIndex >= receivers.rangeCount() ||
       diagnosticRequest->receiverDepthIndex >=
           receivers.receiversPerRange())) {
    throw ValidationError(
        "geometric Gaussian diagnostic receiver index is out of range");
  }
}

// Fused-kernel entry checks: per-ray checks matching validateField (validate,
// contiguous active prefix, and ray-state finiteness) with fused-prefixed
// diagnostics, paired with fused-workspace dimension checks. Whole-workspace
// payload rescans are omitted because store-time finiteness checks guard
// accumulation. Templated over the fused workspace kind.
void validateFusedGaussianRayInput(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> frequencyStates,
    const ReceiverGrid& receivers, double launchSpacing) {
  const std::size_t frequencyCount = frequencyStates.size();
  if (frequencyCount == 0U) {
    throw ValidationError(
        "fused geometric Gaussian influence requires at least one frequency");
  }
  if (frequencies.size() != frequencyCount) {
    throw ValidationError(
        "fused geometric Gaussian influence requires workspace, frequency, "
        "and frequency-state dimensions of equal size");
  }
  if (!std::isfinite(launchSpacing) || launchSpacing <= 0.0) {
    throw ValidationError(
        "geometric Gaussian launch-angle spacing must be positive and finite");
  }
  if (path.points.size() < 2U) {
    throw ValidationError(
        "fused geometric Gaussian geometry and frequency point counts must "
        "match");
  }
  if (receivers.depthCount() == 0U || receivers.rangeCount() == 0U) {
    throw ValidationError("geometric Gaussian requires non-empty receivers");
  }
  for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
       ++frequencyIndex) {
    const RayFrequencyState& state = frequencyStates[frequencyIndex];
    if (frequencies[frequencyIndex] != state.frequency) {
      throw ValidationError(
          "fused geometric Gaussian workspace and ray frequencies must match");
    }
    if (!frequencyStateMatches(state, path.points.size())) {
      throw ValidationError(
          "fused geometric Gaussian geometry and frequency point counts must "
          "match");
    }
    if (state.points.front().active == false) {
      throw ValidationError("geometric Gaussian source point must be active");
    }
    bool inactiveSeen = false;
    for (const RayFrequencyPoint& point : state.points) {
      recordInfluencePointVisit();
      if (inactiveSeen && point.active) {
        throw ValidationError(
            "geometric Gaussian active prefix must be contiguous");
      }
      inactiveSeen = inactiveSeen || !point.active;
      if (!std::isfinite(point.amplitude) || point.amplitude < 0.0 ||
          !std::isfinite(point.reflectionPhase) ||
          !std::isfinite(point.complexTravelTime.real()) ||
          !std::isfinite(point.complexTravelTime.imag())) {
        throw ValidationError("geometric Gaussian frequency point is invalid");
      }
    }
  }
  for (const auto& point : path.points) {
    recordInfluencePointVisit();
    if (!isFinite(point.position) || !isFinite(point.slowness) ||
        !std::isfinite(point.dynamicQ[0U]) ||
        !std::isfinite(point.soundSpeed) || point.soundSpeed <= 0.0 ||
        !std::isfinite(point.realTravelTime)) {
      throw ValidationError(
          "geometric Gaussian ray path contains an invalid state");
    }
  }
}

template <typename FusedWorkspace>
void validateFusedGaussianWorkspace(
    const FusedWorkspace& workspace, std::span<const double> frequencies,
    std::span<const RayFrequencyState> frequencyStates,
    const ReceiverGrid& receivers) {
  const std::size_t frequencyCount = frequencyStates.size();
  if (frequencyCount == 0U) {
    throw ValidationError(
        "fused geometric Gaussian influence requires at least one frequency");
  }
  if (workspace.frequencyCount() != frequencyCount ||
      frequencies.size() != frequencyCount) {
    throw ValidationError(
        "fused geometric Gaussian influence requires workspace, frequency, "
        "and frequency-state dimensions of equal size");
  }
  if (workspace.depthCount() != receivers.receiversPerRange() ||
      workspace.rangeCount() != receivers.rangeCount()) {
    throw ValidationError(
        "fused geometric Gaussian workspace and receiver-grid sizes must "
        "match");
  }
}
template <bool PressurePayload, bool Binary32>
void accumulateGaussianFieldLoop(
    const ReceiverGrid& receivers, bool independentPoints,
    FrequencyWorkspace* pressureWorkspace,
    IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
    const RayFrequencyState& state, std::size_t pointCount,
    double angularFrequency, double q0, double sourceRatio,
    const std::optional<GeometricGaussianDiagnosticRequest>& diagnosticRequest,
    std::optional<GeometricGaussianDiagnostic>& diagnostic,
    const IntensityContributionWeight* weight) {
  const std::vector<double>& ranges = receivers.ranges();
  const auto firstReceiver = std::find_if(
      ranges.begin(), ranges.end(),
      [&](double range) { return range > path.points.front().position.range; });
  std::size_t receiverIndex{};
  if (firstReceiver == ranges.end()) {
    if (!independentPoints && path.points.front().slowness.range >= 0.0) {
      return;
    }
    receiverIndex = ranges.size() - 1U;
  } else {
    receiverIndex = static_cast<std::size_t>(firstReceiver - ranges.begin());
    if (path.points.front().slowness.range < 0.0 && receiverIndex > 0U) {
      --receiverIndex;
    }
  }

  const bool irregular = receivers.isIrregular();
  const std::size_t depthsPerRange = receivers.receiversPerRange();
  const double* const gridDepths = receivers.depths().data();
  const std::size_t depthStep = irregular ? 0U : 1U;
  const bool hasDiagnostic = diagnosticRequest.has_value();

  double previousRange = path.points.front().position.range;
  double phase = 0.0;
  double previousQ = path.points.front().dynamicQ[0U];
  for (std::size_t rightIndex = 1U; rightIndex < pointCount; ++rightIndex) {
    recordInfluenceSegmentVisit();
    const std::size_t leftIndex = rightIndex - 1U;
    const Vec2 leftPosition = path.points[leftIndex].position;
    const Vec2 rightPosition = path.points[rightIndex].position;
    const Vec2 segment = rightPosition - leftPosition;
    const double rightRange = rightPosition.range;
    const double minLength = 1000.0 * spacing(rightRange);
    const double minLengthSq = minLength * minLength;
    const double segLenSq = squaredNorm(segment);
    double segmentLength = -1.0;
    if (!(minLengthSq > 0.0 && segLenSq > minLengthSq * 1.000001)) {
      segmentLength = std::sqrt(segLenSq);
      if (segmentLength < minLength) {
        continue;
      }
    }
    const double leftQ = path.points[leftIndex].dynamicQ[0U];
    if (crosses(previousQ, leftQ)) {
      phase += std::numbers::pi / 2.0;
    }
    previousQ = leftQ;

    bool segmentPrepared = false;
    Vec2 tangent{};
    Vec2 normal{};
    double rightQ = 0.0;
    double rightSoundSpeed = 0.0;
    double wavelengthSigma = 0.0;
    double nearFieldSigma = 0.0;
    double nearFieldCap = 0.0;
    double minimumDepth = -std::numeric_limits<double>::infinity();
    double maximumDepth = std::numeric_limits<double>::infinity();
    double segmentPhase = 0.0;
    double rightAmplitude = 0.0;
    double capAmplitudeConstant = 0.0;
    std::complex<double> leftTau{};
    std::complex<double> rightTau{};
    double deltaTauReal = 0.0;
    bool segmentLossless = false;
    bool segmentWidthsFinite = false;
    std::size_t windowBegin = 0U;
    std::size_t windowEnd = depthsPerRange;

    for (;;) {
      const double receiverRange = ranges[receiverIndex];
      if (receiverRange >= std::min(previousRange, rightRange) &&
          receiverRange < std::max(previousRange, rightRange)) {
        if (!segmentPrepared) {
          if (segmentLength < 0.0) {
            segmentLength = std::sqrt(segLenSq);
          }
          const auto frame = geometricSegmentFrame(segment, segmentLength);
          tangent = frame.tangent;
          normal = frame.normal;
          rightQ = path.points[rightIndex].dynamicQ[0U];
          rightSoundSpeed = path.points[rightIndex].soundSpeed;
          const auto width = gaussianFrequencyWidth(
              path.points[leftIndex].soundSpeed, state.frequency,
              state.points[rightIndex].complexTravelTime.real());
          wavelengthSigma = width.wavelengthSigma;
          nearFieldSigma = width.nearFieldSigma;
          nearFieldCap = width.broadeningSigma;
          segmentWidthsFinite =
              std::isfinite(nearFieldSigma) && std::isfinite(wavelengthSigma);
          const double segmentSigma = gaussianSegmentSigma(
              gaussianSegmentQTerm(leftQ, rightQ, q0, tangent.range), width);
          const double segmentRadius = kBeamWindow * segmentSigma;
          if (std::abs(tangent.range) > 0.5) {
            minimumDepth =
                std::min(leftPosition.depth, rightPosition.depth) - segmentRadius;
            maximumDepth =
                std::max(leftPosition.depth, rightPosition.depth) + segmentRadius;
          }
          std::tie(windowBegin, windowEnd) =
              candidateDepthRange(receivers, minimumDepth, maximumDepth);
          segmentPhase = state.points[leftIndex].reflectionPhase + phase;
          rightAmplitude = state.points[rightIndex].amplitude;
          capAmplitudeConstant =
              (nearFieldCap > 0.0 && std::isfinite(nearFieldCap))
                  ? gaussianAmplitudeBase(sourceRatio, rightSoundSpeed, q0,
                                          nearFieldCap) *
                        rightAmplitude
                  : 0.0;
          leftTau = state.points[leftIndex].complexTravelTime;
          rightTau = state.points[rightIndex].complexTravelTime;
          deltaTauReal = rightTau.real() - leftTau.real();
          segmentLossless = (leftTau.imag() == 0.0 && rightTau.imag() == 0.0);
          segmentPrepared = true;
        }
        if (InfluenceWork* work = currentInfluenceWork()) {
          work->receiverVisits += depthsPerRange;
        }
        // Narrow the segment window to the depths the beam test can accept.
        std::size_t depthBegin = windowBegin;
        std::size_t depthEnd = windowEnd;
        if (!irregular && windowBegin < windowEnd) {
          const DepthBounds beam = beamDepthBounds(
              receiverRange - leftPosition.range, leftPosition, tangent,
              segmentLength, leftQ, rightQ, q0, nearFieldCap, kBeamWindow);
          const auto [beamBegin, beamEnd] = depthIndexRange(
              gridDepths + windowBegin, windowEnd - windowBegin, beam.low,
              beam.high);
          depthEnd = windowBegin + beamEnd;
          depthBegin = windowBegin + beamBegin;
        }
        const double* const columnDepths =
            gridDepths + (irregular ? receiverIndex : 0U);
        const auto runColumn = [&]<bool Lossless>() {
          for (std::size_t depthIndex = depthBegin; depthIndex < depthEnd;
               ++depthIndex) {
            const double receiverDepth = columnDepths[depthIndex * depthStep];
            if (receiverDepth < minimumDepth || receiverDepth > maximumDepth) {
              continue;
            }
            const Vec2 offset{.range = receiverRange - leftPosition.range,
                              .depth = receiverDepth - leftPosition.depth};
            const auto local = cartesianGeometricReceiver(
                offset, tangent, normal, segmentLength, leftQ, rightQ);
            const double interpolationWeight = local.interpolationWeight;
            const double normalOffset = local.normalOffset;
            const double qInterpolated = local.q;
            const double geometricSigma =
                cartesianGeometricRadius(qInterpolated, q0);
            // Match std::max(geometricSigma, nearFieldCap) identically, incl. NaN.
            const bool useBroadening = geometricSigma < nearFieldCap;
            const double sigma1 = useBroadening ? nearFieldCap : geometricSigma;
            if (normalOffset >= kBeamWindow * sigma1) {
              continue;
            }
            double amplitudeConstant;
            double gaussianWeight;
            if (useBroadening) {
              amplitudeConstant = capAmplitudeConstant;
              gaussianWeight = geometricGaussianWeight(
                  geometricSigma, nearFieldCap, normalOffset);
            } else {
              amplitudeConstant =
                  gaussianAmplitudeBase(sourceRatio, rightSoundSpeed, q0,
                                        geometricSigma) *
                  rightAmplitude;
              const double normalizedOffset = normalOffset / geometricSigma;
              gaussianWeight =
                  std::exp(-0.5 * normalizedOffset * normalizedOffset);
            }
            std::complex<double> delay{};
            if constexpr (Lossless) {
              delay = {leftTau.real() + interpolationWeight * deltaTauReal, 0.0};
            } else {
              delay = cartesianBeamDelay(leftTau, rightTau, interpolationWeight);
            }
            const double phaseAtReceiver = geometricReceiverPhase(
                segmentPhase, crosses(previousQ, qInterpolated));

            std::complex<double> pressureIncrement{};
            double intensityIncrement = 0.0;
            if constexpr (PressurePayload) {
              const double amplitude = amplitudeConstant * gaussianWeight;
              if constexpr (Lossless) {
                const double realPhase =
                    angularFrequency * delay.real() - phaseAtReceiver;
                pressureIncrement =
                    amplitude * negativeImaginaryExponentialLossless(realPhase);
              } else {
                const std::complex<double> phaseArgument =
                    angularFrequency * delay - phaseAtReceiver;
                pressureIncrement =
                    amplitude * negativeImaginaryExponentialGeometric(phaseArgument);
              }
              std::complex<double>& cell =
                  pressureWorkspace->at(depthIndex, receiverIndex);
              const std::complex<double> updated =
                  accumulateLegacyFixed<Binary32>(cell, pressureIncrement);
              const bool fastValid =
                  segmentWidthsFinite && std::isfinite(geometricSigma) &&
                  isUpdatedPressureFiniteFast<Binary32>(updated) &&
                  (Lossless || std::isfinite(delay.imag()));
              if (!fastValid) [[unlikely]] {
                validateGaussianPressureHit(
                    qInterpolated, geometricSigma, nearFieldSigma,
                    wavelengthSigma, sigma1, gaussianWeight, amplitudeConstant,
                    phaseAtReceiver, delay, Lossless, pressureIncrement,
                    updated);
              }
              cell = updated;
            } else {
              if (weight != nullptr &&
                  (!segmentWidthsFinite ||
                   !std::isfinite(qInterpolated + geometricSigma + sigma1 +
                                  gaussianWeight + amplitudeConstant +
                                  phaseAtReceiver + delay.real()) ||
                   (!Lossless && !std::isfinite(delay.imag())))) [[unlikely]] {
                validateGaussianIntensityHit(
                    qInterpolated, geometricSigma, nearFieldSigma,
                    wavelengthSigma, sigma1, gaussianWeight, amplitudeConstant,
                    phaseAtReceiver, delay, Lossless, 0.0, false, 0.0);
              }
              const double attenuatedConstant =
                  Lossless
                      ? amplitudeConstant
                      : amplitudeConstant *
                            expOrOne((angularFrequency * delay).imag());
              const double power = attenuatedConstant * attenuatedConstant;
              intensityIncrement =
                  std::sqrt(2.0 * std::numbers::pi) * power * gaussianWeight;
              if (weight) {
                const auto slowness = path.points[leftIndex].slowness +
                    interpolationWeight *
                        (path.points[rightIndex].slowness -
                         path.points[leftIndex].slowness);
                intensityIncrement = applyIntensityContributionWeight(
                    intensityIncrement, weight, leftIndex, rightIndex,
                    std::atan2(slowness.depth, slowness.range));
              }
              if (!(intensityIncrement >= 0.0) || !segmentWidthsFinite ||
                  !std::isfinite(qInterpolated + geometricSigma + sigma1 +
                                 gaussianWeight + amplitudeConstant +
                                 phaseAtReceiver + delay.real() +
                                 intensityIncrement) ||
                  (!Lossless && !std::isfinite(delay.imag()))) [[unlikely]] {
                validateGaussianIntensityHit(
                    qInterpolated, geometricSigma, nearFieldSigma,
                    wavelengthSigma, sigma1, gaussianWeight, amplitudeConstant,
                    phaseAtReceiver, delay, Lossless, intensityIncrement, false,
                    0.0);
              }
              intensityWorkspace->addFixed<Binary32>(depthIndex, receiverIndex,
                                                     intensityIncrement);
            }

            if (hasDiagnostic &&
                diagnosticRequest->receiverRangeIndex == receiverIndex &&
                diagnosticRequest->receiverDepthIndex == depthIndex)
                [[unlikely]] {
              ++diagnostic->evaluationCount;
              if (!diagnostic->evaluated) {
                diagnostic->evaluated = true;
                diagnostic->leftPointIndex = leftIndex;
                diagnostic->rightPointIndex = rightIndex;
                diagnostic->interpolationWeight = interpolationWeight;
                diagnostic->normalOffset = normalOffset;
                diagnostic->qInterpolated = qInterpolated;
                diagnostic->geometricSigma = geometricSigma;
                diagnostic->nearFieldSigma = nearFieldSigma;
                diagnostic->wavelengthSigma = wavelengthSigma;
                diagnostic->sigma1 = sigma1;
                diagnostic->widthBranch = classifyWidthBranch(
                    geometricSigma, nearFieldSigma, wavelengthSigma);
                diagnostic->gaussianWeight = gaussianWeight;
                diagnostic->amplitudeConstant = amplitudeConstant;
                diagnostic->causticPhase = phaseAtReceiver;
                diagnostic->delay = delay;
                diagnostic->pressureIncrement = pressureIncrement;
                diagnostic->intensityIncrement = intensityIncrement;
              }
            }
          }
        };
        if (segmentLossless) {
          runColumn.template operator()<true>();
        } else {
          runColumn.template operator()<false>();
        }
      }

      if (rightRange > ranges[receiverIndex]) {
        if (receiverIndex + 1U >= ranges.size()) {
          break;
        }
        const std::size_t next = receiverIndex + 1U;
        if (ranges[next] >= rightRange) {
          break;
        }
        receiverIndex = next;
      } else {
        if (receiverIndex == 0U) {
          break;
        }
        const std::size_t next = receiverIndex - 1U;
        if (ranges[next] <= rightRange) {
          break;
        }
        receiverIndex = next;
      }
    }
    previousRange = rightRange;
  }
}

}  // namespace

GeometricGaussianInfluence::GeometricGaussianInfluence(
    ReceiverGrid receivers, SourceGeometry sourceGeometry, bool independentPoints)
    : receivers_(std::move(receivers)),
      independentPoints_(independentPoints), sourceGeometry_(sourceGeometry) {
  if (independentPoints_ && (receivers_.isIrregular() ||
      receivers_.rangeCount() != 1U || receivers_.depthCount() != 1U)) {
    throw ValidationError("independent beam queries require one rectilinear point");
  }
}

std::optional<GeometricGaussianDiagnostic>
GeometricGaussianInfluence::accumulate(
    FrequencyWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, double launchAngleSpacingRadians,
    std::optional<GeometricGaussianDiagnosticRequest> diagnosticRequest,
    std::optional<std::size_t> queryPointCount) const {
  return accumulateField(&workspace, nullptr, path, frequencyState,
                         launchAngleSpacingRadians, diagnosticRequest,
                         queryPointCount);
}

std::optional<GeometricGaussianDiagnostic>
GeometricGaussianInfluence::accumulateIntensity(
    IntensityWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, double launchAngleSpacingRadians,
    std::optional<GeometricGaussianDiagnosticRequest> diagnosticRequest,
    std::optional<std::size_t> queryPointCount,
    const IntensityContributionWeight* weight) const {
  return accumulateField(nullptr, &workspace, path, frequencyState,
                         launchAngleSpacingRadians, diagnosticRequest,
                         queryPointCount, weight);
}

std::optional<GeometricGaussianDiagnostic>
GeometricGaussianInfluence::accumulatePrevalidated(
    FrequencyWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState,
    double launchAngleSpacingRadians) const {
  return accumulateField(&workspace, nullptr, path, frequencyState,
                         launchAngleSpacingRadians, std::nullopt, std::nullopt,
                         nullptr, false);
}

std::optional<GeometricGaussianDiagnostic>
GeometricGaussianInfluence::accumulateIntensityPrevalidated(
    IntensityWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState,
    double launchAngleSpacingRadians) const {
  return accumulateField(nullptr, &workspace, path, frequencyState,
                         launchAngleSpacingRadians, std::nullopt, std::nullopt,
                         nullptr, false);
}

std::optional<GeometricGaussianDiagnostic>
GeometricGaussianInfluence::accumulateField(
    FrequencyWorkspace* pressureWorkspace,
    IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
    const RayFrequencyState& state, double launchSpacing,
    std::optional<GeometricGaussianDiagnosticRequest> diagnosticRequest,
    std::optional<std::size_t> queryPointCount,
    const IntensityContributionWeight* weight, bool scanWorkspace) const {
  validateField(receivers_, pressureWorkspace, intensityWorkspace, path, state,
                launchSpacing, diagnosticRequest, queryPointCount,
                scanWorkspace);
  std::optional<GeometricGaussianDiagnostic> diagnostic;
  if (diagnosticRequest.has_value()) {
    diagnostic.emplace();
    diagnostic->receiverRangeIndex = diagnosticRequest->receiverRangeIndex;
    diagnostic->receiverDepthIndex = diagnosticRequest->receiverDepthIndex;
  }

  const std::size_t pointCount = activeCount(state, queryPointCount);
  const double angularFrequency = 2.0 * std::numbers::pi * state.frequency;
  const double q0 = path.points.front().soundSpeed / launchSpacing;
  const double sourceRatio =
      sourceGeometry_ == SourceGeometry::Point
          ? std::sqrt(std::abs(std::cos(path.launchAngle))) /
                std::sqrt(2.0 * std::numbers::pi)
          : 1.0 / std::sqrt(2.0 * std::numbers::pi);
  requireFinite(q0, "geometric Gaussian q0");
  requireFinite(sourceRatio, "geometric Gaussian source ratio");

  if (pressureWorkspace != nullptr) {
    if (binary32Accumulation()) {
      accumulateGaussianFieldLoop<true, true>(
          receivers_, independentPoints_, pressureWorkspace, nullptr, path,
          state, pointCount, angularFrequency, q0, sourceRatio,
          diagnosticRequest, diagnostic, weight);
    } else {
      accumulateGaussianFieldLoop<true, false>(
          receivers_, independentPoints_, pressureWorkspace, nullptr, path,
          state, pointCount, angularFrequency, q0, sourceRatio,
          diagnosticRequest, diagnostic, weight);
    }
  } else {
    if (binary32Accumulation()) {
      accumulateGaussianFieldLoop<false, true>(
          receivers_, independentPoints_, nullptr, intensityWorkspace, path,
          state, pointCount, angularFrequency, q0, sourceRatio,
          diagnosticRequest, diagnostic, weight);
    } else {
      accumulateGaussianFieldLoop<false, false>(
          receivers_, independentPoints_, nullptr, intensityWorkspace, path,
          state, pointCount, angularFrequency, q0, sourceRatio,
          diagnosticRequest, diagnostic, weight);
    }
  }
  return diagnostic;
}

void GeometricGaussianInfluence::accumulateArrivals(
    ArrivalWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& state, double launchSpacing) const {
  if (independentPoints_) {
    throw ValidationError("independent beam points require scalar field accumulation");
  }

  validate(receivers_, path, state, launchSpacing);
  const std::size_t pointCount = activeCount(state);
  const double q0 = path.points.front().soundSpeed / launchSpacing;
  const double sourceRatio =
      sourceGeometry_ == SourceGeometry::Point
          ? std::sqrt(std::abs(std::cos(path.launchAngle))) /
                std::sqrt(2.0 * std::numbers::pi)
          : 1.0 / std::sqrt(2.0 * std::numbers::pi);
  if (!std::isfinite(q0) || q0 == 0.0 || !std::isfinite(sourceRatio))
    throw ValidationError("geometric Gaussian source constants are invalid");
  thread_local std::vector<std::int32_t> top;
  thread_local std::vector<std::int32_t> bottom;
  top.assign(pointCount, 0);
  bottom.assign(pointCount, 0);
  for (const auto& event : path.events) {
    const std::size_t reflected = event.reflectedRayPointIndex;
    if (reflected != event.rayPointIndex + 1U ||
        reflected >= path.points.size())
      throw ValidationError(
          "geometric Gaussian reflection event has invalid indices");
    if (reflected >= pointCount) continue;
    ++(event.boundary == ReflectionBoundary::SeaSurface ? top[reflected]
                                                        : bottom[reflected]);
  }
  for (std::size_t i = 1U; i < pointCount; ++i) {
    recordInfluencePointVisit();
    top[i] += top[i - 1U];
    bottom[i] += bottom[i - 1U];
  }

  const double sourceDeclinationDegrees = arrivalAngleDegrees(path.launchAngle);
  const bool irregular = receivers_.isIrregular();
  const std::size_t depthsPerRange = receivers_.receiversPerRange();
  const double* const gridDepths = receivers_.depths().data();
  const std::size_t depthStep = irregular ? 0U : 1U;

  double phase = 0.0;
  double previousQ = path.points.front().dynamicQ[0];
  const std::vector<double>& ranges = receivers_.ranges();
  const double rangeDelta = ranges.size() >= 2U ? ranges[1U] - ranges[0U] : 0.0;
  std::size_t receiverIndex = 0U;
  if (ranges.size() >= 2U && rangeDelta != 0.0) {
    const auto first =
        std::find_if(ranges.begin(), ranges.end(), [&](double range) {
          return range > path.points.front().position.range;
        });
    if (first == ranges.end()) {
      if (path.points.front().slowness.range >= 0.0) return;
      receiverIndex = ranges.size() - 1U;
    } else {
      receiverIndex = static_cast<std::size_t>(first - ranges.begin());
      if (path.points.front().slowness.range < 0.0 && receiverIndex > 0U)
        --receiverIndex;
    }
  }
  double previousRange = path.points.front().position.range;
  for (std::size_t right = 1U; right < pointCount; ++right) {
    recordInfluenceSegmentVisit();
    const std::size_t left = right - 1U;
    const Vec2 leftPosition = path.points[left].position;
    const Vec2 rightPosition = path.points[right].position;
    const Vec2 segment = rightPosition - leftPosition;
    const double rightRange = rightPosition.range;
    const double minLength = 1000.0 * spacing(rightRange);
    const double minLengthSq = minLength * minLength;
    const double segLenSq = squaredNorm(segment);
    double length = -1.0;
    if (!(minLengthSq > 0.0 && segLenSq > minLengthSq * 1.000001)) {
      length = std::sqrt(segLenSq);
      if (length < minLength) continue;
    }
    const double leftQ = path.points[left].dynamicQ[0];
    if (crosses(previousQ, leftQ)) phase += std::numbers::pi / 2.0;
    previousQ = leftQ;

    bool segmentPrepared = false;
    Vec2 tangent{};
    Vec2 normal{};
    double rightQ = 0.0;
    double rightSoundSpeed = 0.0;
    double nearFieldCap = 0.0;
    double minDepth = -std::numeric_limits<double>::infinity();
    double maxDepth = std::numeric_limits<double>::infinity();
    double segmentPhase = 0.0;
    double rightAmplitude = 0.0;
    double capAmplitudeConstant = 0.0;
    double receiverDeclinationDegrees = 0.0;
    std::complex<double> leftTau{};
    std::complex<double> rightTau{};
    std::size_t windowBegin = 0U;
    std::size_t windowEnd = depthsPerRange;

    for (;;) {
      const double receiverRange = ranges[receiverIndex];
      if (receiverRange >= std::min(previousRange, rightRange) &&
          receiverRange < std::max(previousRange, rightRange)) {
        if (!segmentPrepared) {
          if (length < 0.0) length = std::sqrt(segLenSq);
          const auto frame = geometricSegmentFrame(segment, length);
          tangent = frame.tangent;
          normal = frame.normal;
          rightQ = path.points[right].dynamicQ[0];
          rightSoundSpeed = path.points[right].soundSpeed;
          const auto width = gaussianFrequencyWidth(
              path.points[left].soundSpeed, state.frequency,
              state.points[right].complexTravelTime.real());
          nearFieldCap = width.broadeningSigma;
          const double segmentSigma = gaussianSegmentSigma(
              gaussianSegmentQTerm(leftQ, rightQ, q0, tangent.range), width);
          const double segmentRadius = kBeamWindow * segmentSigma;
          if (std::abs(tangent.range) > 0.5) {
            minDepth = std::min(leftPosition.depth, rightPosition.depth) - segmentRadius;
            maxDepth = std::max(leftPosition.depth, rightPosition.depth) + segmentRadius;
          }
          std::tie(windowBegin, windowEnd) =
              candidateDepthRange(receivers_, minDepth, maxDepth);
          segmentPhase = state.points[left].reflectionPhase + phase;
          rightAmplitude = state.points[right].amplitude;
          capAmplitudeConstant =
              (nearFieldCap > 0.0 && std::isfinite(nearFieldCap))
                  ? gaussianAmplitudeBase(sourceRatio, rightSoundSpeed, q0, nearFieldCap) *
                        rightAmplitude
                  : 0.0;
          receiverDeclinationDegrees =
              arrivalAngleDegrees(std::atan2(tangent.depth, tangent.range));
          leftTau = state.points[left].complexTravelTime;
          rightTau = state.points[right].complexTravelTime;
          segmentPrepared = true;
        }
        if (InfluenceWork* work = currentInfluenceWork()) {
          work->receiverVisits += depthsPerRange;
        }
        std::size_t depthBegin = windowBegin;
        std::size_t depthEnd = windowEnd;
        if (!irregular && windowBegin < windowEnd) {
          const DepthBounds beam = beamDepthBounds(
              receiverRange - leftPosition.range, leftPosition, tangent, length,
              leftQ, rightQ, q0, nearFieldCap, kBeamWindow);
          const auto [beamBegin, beamEnd] = depthIndexRange(
              gridDepths + windowBegin, windowEnd - windowBegin, beam.low, beam.high);
          depthEnd = windowBegin + beamEnd;
          depthBegin = windowBegin + beamBegin;
        }
        const double* const columnDepths =
            gridDepths + (irregular ? receiverIndex : 0U);
        for (std::size_t di = depthBegin; di < depthEnd; ++di) {
          const double receiverDepth = columnDepths[di * depthStep];
          if (receiverDepth < minDepth || receiverDepth > maxDepth) continue;
          const Vec2 offset{.range = receiverRange - leftPosition.range,
                            .depth = receiverDepth - leftPosition.depth};
          const auto local = cartesianGeometricReceiver(
              offset, tangent, normal, length, leftQ, rightQ);
          const double weight = local.interpolationWeight;
          const double normalOffset = local.normalOffset;
          const double q = local.q;
          const double geometricSigma = cartesianGeometricRadius(q, q0);
          // BELLHOP receiver sigma1 divides by lambda; the segment envelope
          // above intentionally retains its separate, undivided expression.
          const bool useBroadening = geometricSigma < nearFieldCap;
          const double sigma = useBroadening ? nearFieldCap : geometricSigma;
          if (sigma <= 0.0 || normalOffset >= kBeamWindow * sigma) continue;
          double amplitude;
          double gaussianWeight;
          if (useBroadening) {
            amplitude = capAmplitudeConstant;
            gaussianWeight = geometricGaussianWeight(geometricSigma, nearFieldCap, normalOffset);
          } else {
            amplitude = gaussianAmplitudeBase(sourceRatio, rightSoundSpeed, q0, geometricSigma) *
                        rightAmplitude;
            const double normalizedOffset = normalOffset / geometricSigma;
            gaussianWeight = std::exp(-0.5 * normalizedOffset * normalizedOffset);
          }
          const std::complex<double> delay = cartesianBeamDelay(leftTau, rightTau, weight);
          const double candidatePhase = geometricReceiverPhase(
              segmentPhase, crosses(previousQ, q));
          workspace.addCandidate(
              state.frequency,
              ArrivalCandidate{amplitude * gaussianWeight, candidatePhase,
                               delay, sourceDeclinationDegrees,
                               receiverDeclinationDegrees,
                               top[right], bottom[right]},
              di, receiverIndex);
        }
      }
      if (ranges.size() < 2U || rangeDelta == 0.0) break;
      if (ranges[receiverIndex] < rightRange) {
        if (receiverIndex + 1U >= ranges.size()) break;
        const std::size_t next = receiverIndex + 1U;
        if (ranges[next] >= rightRange) break;
        receiverIndex = next;
      } else {
        if (receiverIndex == 0U) break;
        const std::size_t next = receiverIndex - 1U;
        if (ranges[next] <= rightRange) break;
        receiverIndex = next;
      }
    }
    previousRange = rightRange;
  }
}

void GeometricGaussianInfluence::collectEigenrayHits(
    const EigenrayHitSink& sink, const RayGeometryView& path,
    const RayFrequencyState& state, double launchSpacing) const {
  if (independentPoints_) {
    throw ValidationError("independent beam points require scalar field accumulation");
  }

  if (!sink)
    throw ValidationError("geometric Gaussian eigenray hit sink is empty");
  validate(receivers_, path, state, launchSpacing);
  const std::size_t pointCount = activeCount(state);
  const double q0 = path.points.front().soundSpeed / launchSpacing;
  const std::vector<double>& ranges = receivers_.ranges();
  const double rangeDelta = ranges.size() >= 2U ? ranges[1U] - ranges[0U] : 0.0;
  std::size_t receiverIndex = 0U;
  if (ranges.size() >= 2U && rangeDelta != 0.0) {
    const auto first =
        std::find_if(ranges.begin(), ranges.end(), [&](double range) {
          return range > path.points.front().position.range;
        });
    if (first == ranges.end()) {
      if (path.points.front().slowness.range >= 0.0) return;
      receiverIndex = ranges.size() - 1U;
    } else {
      receiverIndex = static_cast<std::size_t>(first - ranges.begin());
      if (path.points.front().slowness.range < 0.0 && receiverIndex > 0U)
        --receiverIndex;
    }
  }
  double previousRange = path.points.front().position.range;
  for (std::size_t right = 1U; right < pointCount; ++right) {
    recordInfluenceSegmentVisit();
    const std::size_t left = right - 1U;
    if (!state.points[right].active) continue;
    const Vec2 segment =
        path.points[right].position - path.points[left].position;
    const double length = norm(segment);
    if (length < 1000.0 * spacing(path.points[right].position.range)) continue;
    const auto frame = geometricSegmentFrame(segment, length);
    const Vec2 tangent = frame.tangent;
    const Vec2 normal = frame.normal;
    const double leftQ = path.points[left].dynamicQ[0];
    const double rightRange = path.points[right].position.range;
    const auto width = gaussianFrequencyWidth(path.points[left].soundSpeed,
        state.frequency, state.points[right].complexTravelTime.real());
    const double segmentSigma = gaussianSegmentSigma(
        gaussianSegmentQTerm(path.points[left].dynamicQ[0],
            path.points[right].dynamicQ[0], q0, tangent.range), width);
    const double segmentRadius = kBeamWindow * segmentSigma;
    const double minimumDepth =
        std::abs(tangent.range) > 0.5
            ? std::min(path.points[left].position.depth,
                       path.points[right].position.depth) -
                  segmentRadius
            : -std::numeric_limits<double>::infinity();
    const double maximumDepth =
        std::abs(tangent.range) > 0.5
            ? std::max(path.points[left].position.depth,
                       path.points[right].position.depth) +
                  segmentRadius
            : std::numeric_limits<double>::infinity();
    for (;;) {
      const double receiverRange = ranges[receiverIndex];
      if (receiverRange >= std::min(previousRange, rightRange) &&
          receiverRange < std::max(previousRange, rightRange)) {
        const auto [depthBegin, depthEnd] =
            candidateDepthRange(receivers_, minimumDepth, maximumDepth);
        if (InfluenceWork* work = currentInfluenceWork()) {
          work->receiverVisits += receivers_.receiversPerRange();
        }
        for (std::size_t di = depthBegin; di < depthEnd; ++di) {
          const double receiverDepth = receivers_.depthAt(di, receiverIndex);
          if (receiverDepth < minimumDepth || receiverDepth > maximumDepth)
            continue;
          const Vec2 receiver{receiverRange, receiverDepth};
          const Vec2 offset = receiver - path.points[left].position;
          const auto local = cartesianGeometricReceiver(offset, tangent, normal, length,
              leftQ, path.points[right].dynamicQ[0]);
          const double q = local.q;
          const double normalOffset = local.normalOffset;
          const double sigma = std::max(
              cartesianGeometricRadius(q, q0), width.broadeningSigma);
          if (sigma > 0.0 && normalOffset < kBeamWindow * sigma)
            sink(EigenrayHit{receiverIndex, di, right + 1U});
        }
      }
      if (ranges.size() < 2U || rangeDelta == 0.0) break;
      if (ranges[receiverIndex] < rightRange) {
        if (receiverIndex + 1U >= ranges.size()) break;
        const std::size_t next = receiverIndex + 1U;
        if (ranges[next] >= rightRange) break;
        receiverIndex = next;
      } else {
        if (receiverIndex == 0U) break;
        const std::size_t next = receiverIndex - 1U;
        if (ranges[next] <= rightRange) break;
        receiverIndex = next;
      }
    }
    previousRange = rightRange;
  }
}

void GeometricGaussianInfluence::setFusedLaunchAngleStep(
    double launchAngleStep) {
  fusedLaunchAngleStep_ = launchAngleStep;
}

bool GeometricGaussianInfluence::accumulateFusedPrevalidated(
    FusedPressureWorkspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::size_t rangeBegin, std::size_t rangeEnd,
    CartesianCervenyStatistics* statistics,
    GeometricGaussianFusedScratch* scratch) const {
  if (independentPoints_) {
    throw ValidationError("independent beam points require scalar field accumulation");
  }

  // Geometric Gaussian kernels produce no influence counters; the parameter is
  // retained to match the common adapter call signature.
  static_cast<void>(statistics);
  return accumulateFusedImpl<false, false>(
      workspace, frequencies, path, frequencyStates, rangeBegin, rangeEnd, {}, scratch);
}

bool GeometricGaussianInfluence::accumulateFusedIntensityPrevalidated(
    FusedIntensityWorkspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::size_t rangeBegin, std::size_t rangeEnd,
    CartesianCervenyStatistics* statistics,
    GeometricGaussianFusedScratch* scratch) const {
  if (independentPoints_) {
    throw ValidationError("independent beam points require scalar field accumulation");
  }

  static_cast<void>(statistics);
  return accumulateFusedImpl<true, false>(
      workspace, frequencies, path, frequencyStates, rangeBegin, rangeEnd, {}, scratch);
}

bool GeometricGaussianInfluence::accumulateFusedArrivalsPrevalidated(
    BroadbandArrivalWorkspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::size_t rangeBegin, std::size_t rangeEnd,
    ArrivalAccumulationStatistics& statistics,
    GeometricGaussianFusedScratch* scratch) const {
  std::vector<ArrivalAccumulationStatistics> frequencyStatistics(frequencies.size());
  const bool contributed = accumulateFusedArrivalsPrevalidated(
      workspace, frequencies, path, frequencyStates, rangeBegin, rangeEnd,
      std::span<ArrivalAccumulationStatistics>(frequencyStatistics), scratch);
  for (const auto& value : frequencyStatistics)
    mergeArrivalAccumulationStatistics(statistics, value);
  return contributed;
}

bool GeometricGaussianInfluence::accumulateFusedArrivalsPrevalidated(
    BroadbandArrivalWorkspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::size_t rangeBegin, std::size_t rangeEnd,
    std::span<ArrivalAccumulationStatistics> statistics,
    GeometricGaussianFusedScratch* scratch) const {
  if (independentPoints_) {
    throw ValidationError("independent beam points require scalar field accumulation");
  }

  return accumulateFusedImpl<false, true>(workspace, frequencies, path,
                                          frequencyStates, rangeBegin, rangeEnd,
                                          statistics, scratch);
}

void GeometricGaussianInfluence::validateFusedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> frequencyStates) const {
  validateFusedGaussianRayInput(frequencies, path, frequencyStates,
                                receivers_, fusedLaunchAngleStep_);
}

void GeometricGaussianInfluence::validateFusedProjectedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> frequencyStates) const {
  const std::size_t frequencyCount = frequencyStates.size();
  if (frequencyCount == 0U) {
    throw ValidationError(
        "fused geometric Gaussian influence requires at least one frequency");
  }
  if (frequencies.size() != frequencyCount) {
    throw ValidationError(
        "fused geometric Gaussian influence requires workspace, frequency, "
        "and frequency-state dimensions of equal size");
  }
  if (!std::isfinite(fusedLaunchAngleStep_) || fusedLaunchAngleStep_ <= 0.0) {
    throw ValidationError(
        "geometric Gaussian launch-angle spacing must be positive and finite");
  }
  if (path.points.size() < 2U) {
    throw ValidationError(
        "fused geometric Gaussian geometry and frequency point counts must "
        "match");
  }
  if (receivers_.depthCount() == 0U || receivers_.rangeCount() == 0U) {
    throw ValidationError("geometric Gaussian requires non-empty receivers");
  }
  for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
       ++frequencyIndex) {
    const RayFrequencyState& state = frequencyStates[frequencyIndex];
    if (frequencies[frequencyIndex] != state.frequency) {
      throw ValidationError(
          "fused geometric Gaussian workspace and ray frequencies must match");
    }
    if (!frequencyStateMatches(state, path.points.size())) {
      throw ValidationError(
          "fused geometric Gaussian geometry and frequency point counts must "
          "match");
    }
    if (!state.points.front().active) {
      throw ValidationError("geometric Gaussian source point must be active");
    }
  }
}

void GeometricGaussianInfluence::setFusedRayPrevalidated(
    GeometricGaussianFusedScratch& scratch, bool prevalidated) noexcept {
  scratch.rayInputsPrevalidated = prevalidated;
}

// Fused Gaussian kernel: entry validation followed by the single Cartesian
// traversal. Coherent and intensity accumulation share one traversal with a
// per-lane payload branch at the store, matching accumulateField.
template <bool IntensityPayload, bool ArrivalPayload, typename Workspace>
bool GeometricGaussianInfluence::accumulateFusedImpl(
    Workspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::size_t rangeBegin, std::size_t rangeEnd,
    std::span<ArrivalAccumulationStatistics> arrivalStatistics,
    GeometricGaussianFusedScratch* suppliedScratch) const {
  GeometricGaussianFusedScratch localScratch;
  auto& scratch = suppliedScratch ? *suppliedScratch : localScratch;
  if constexpr (ArrivalPayload) {
    if (arrivalStatistics.size() != frequencies.size())
      throw ValidationError("fused arrival statistics frequency count is invalid");
  }
  validateFusedGaussianWorkspace(workspace, frequencies, frequencyStates, receivers_);
  if (!scratch.rayInputsPrevalidated) {
    validateFusedGaussianRayInput(frequencies, path, frequencyStates,
                                  receivers_, fusedLaunchAngleStep_);
  }
  if (rangeBegin >= rangeEnd || rangeEnd > workspace.rangeCount()) {
    throw ValidationError(
        "fused geometric Gaussian range partition is invalid");
  }

  const std::size_t frequencyCount = frequencyStates.size();
  auto& activePrefixPointCount = scratch.activePrefixPointCount;
  activePrefixPointCount.resize(frequencyCount);
  auto& angularFrequency = scratch.angularFrequency;
  angularFrequency.resize(frequencyCount);
  std::size_t unionPrefix = 0U;
  for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
       ++frequencyIndex) {
    // Exact per-frequency active-prefix scan of the legacy kernel (the
    // first inactive point is retained).
    activePrefixPointCount[frequencyIndex] =
        activeCount(frequencyStates[frequencyIndex]);
    unionPrefix = std::max(unionPrefix, activePrefixPointCount[frequencyIndex]);
    angularFrequency[frequencyIndex] =
        2.0 * std::numbers::pi * frequencyStates[frequencyIndex].frequency;
  }
  const double q0 = path.points.front().soundSpeed / fusedLaunchAngleStep_;
  const double sourceRatio =
      sourceGeometry_ == SourceGeometry::Point
          ? std::sqrt(std::abs(std::cos(path.launchAngle))) /
                std::sqrt(2.0 * std::numbers::pi)
          : 1.0 / std::sqrt(2.0 * std::numbers::pi);
  requireFinite(q0, "geometric Gaussian q0");
  requireFinite(sourceRatio, "geometric Gaussian source ratio");

  [[maybe_unused]] auto& top = scratch.top;
  [[maybe_unused]] auto& bottom = scratch.bottom;
  if constexpr (ArrivalPayload) {
    top.assign(unionPrefix, 0);
    bottom.assign(unionPrefix, 0);
    for (const auto& event : path.events) {
      const std::size_t reflected = event.reflectedRayPointIndex;
      if (reflected != event.rayPointIndex + 1U ||
          reflected >= path.points.size()) {
        throw ValidationError(
            "geometric Gaussian reflection event has invalid indices");
      }
      if (reflected >= unionPrefix) continue;
      ++(event.boundary == ReflectionBoundary::SeaSurface ? top[reflected]
                                                          : bottom[reflected]);
    }
    for (std::size_t index = 1U; index < unionPrefix; ++index) {
      recordInfluencePointVisit();
      top[index] += top[index - 1U];
      bottom[index] += bottom[index - 1U];
    }
  }

  const std::vector<double>& ranges = receivers_.ranges();
  const auto firstReceiver = std::find_if(
      ranges.begin(), ranges.end(),
      [&](double range) { return range > path.points.front().position.range; });
  std::size_t receiverIndex{};
  if (firstReceiver == ranges.end()) {
    if (path.points.front().slowness.range >= 0.0) {
      return true;
    }
    receiverIndex = ranges.size() - 1U;
  } else {
    receiverIndex = static_cast<std::size_t>(firstReceiver - ranges.begin());
    if (path.points.front().slowness.range < 0.0 && receiverIndex > 0U) {
      --receiverIndex;
    }
  }

  // Per-lane segment-level state packed into L1-resident scratch once per
  // crossing segment. Entries are pure functions of (segment, lane).
  auto& wavelengthSigma = scratch.wavelengthSigma;
  auto& nearFieldSigma = scratch.nearFieldSigma;
  auto& segmentLanes = scratch.segmentLanes;
  wavelengthSigma.resize(frequencyCount);
  nearFieldSigma.resize(frequencyCount);
  segmentLanes.reserve(frequencyCount);

  const bool irregular = receivers_.isIrregular();
  const std::size_t depthsPerRange = receivers_.receiversPerRange();
  const double* const gridDepths = receivers_.depths().data();
  const std::size_t depthStep = irregular ? 0U : 1U;
  const double sourceDeclinationDegrees =
      ArrivalPayload ? arrivalAngleDegrees(path.launchAngle) : 0.0;

  const auto runFusedLoop = [&]<bool Binary32>() {
    double previousRange = path.points.front().position.range;
    double phase = 0.0;
    double previousQ = path.points.front().dynamicQ[0U];
    for (std::size_t rightIndex = 1U; rightIndex < unionPrefix; ++rightIndex) {
      recordInfluenceSegmentVisit();
      const std::size_t leftIndex = rightIndex - 1U;
      const Vec2 leftPosition = path.points[leftIndex].position;
      const Vec2 rightPosition = path.points[rightIndex].position;
      const Vec2 segment = rightPosition - leftPosition;
      const double rightRange = rightPosition.range;
      const double minLength = 1000.0 * spacing(rightRange);
      const double minLengthSq = minLength * minLength;
      const double segLenSq = squaredNorm(segment);
      double segmentLength = -1.0;
      if (!(minLengthSq > 0.0 && segLenSq > minLengthSq * 1.000001)) {
        segmentLength = std::sqrt(segLenSq);
        if (segmentLength < minLength) {
          continue;
        }
      }
      const double leftQ = path.points[leftIndex].dynamicQ[0U];
      if (crosses(previousQ, leftQ)) {
        phase += std::numbers::pi / 2.0;
      }
      previousQ = leftQ;

      bool segmentPrepared = false;
      Vec2 tangent{};
      Vec2 normal{};
      double rightQ = 0.0;
      double rightSoundSpeed = 0.0;
      double receiverDeclinationDegrees = 0.0;
      double hullLow = std::numeric_limits<double>::infinity();
      double hullHigh = -std::numeric_limits<double>::infinity();
      bool hullValid = false;
      bool anyCapNan = false;
      bool segmentLossless = true;
      bool segmentWidthsFinite = true;
      double maxBroadeningCap = -std::numeric_limits<double>::infinity();
      std::size_t windowBegin = 0U;
      std::size_t windowEnd = 0U;

      for (;;) {
        const double receiverRange = ranges[receiverIndex];
        if (receiverRange >= std::min(previousRange, rightRange) &&
            receiverRange < std::max(previousRange, rightRange) &&
            receiverIndex >= rangeBegin && receiverIndex < rangeEnd) {
          if (!segmentPrepared) {
            if (segmentLength < 0.0) {
              segmentLength = std::sqrt(segLenSq);
            }
            const auto frame = geometricSegmentFrame(segment, segmentLength);
            tangent = frame.tangent;
            normal = frame.normal;
            if constexpr (ArrivalPayload) {
              receiverDeclinationDegrees =
                  arrivalAngleDegrees(std::atan2(tangent.depth, tangent.range));
            }
            rightQ = path.points[rightIndex].dynamicQ[0U];
            rightSoundSpeed = path.points[rightIndex].soundSpeed;
            const double leftSoundSpeed = path.points[leftIndex].soundSpeed;
            // Shared frequency-independent q term of the legacy segment sigma.
            const double segmentQTerm =
                gaussianSegmentQTerm(leftQ, rightQ, q0, tangent.range);
            const bool depthWindowed = std::abs(tangent.range) > 0.5;
            const double segmentMinimumDepth =
                std::min(leftPosition.depth, rightPosition.depth);
            const double segmentMaximumDepth =
                std::max(leftPosition.depth, rightPosition.depth);
            hullLow = std::numeric_limits<double>::infinity();
            hullHigh = -std::numeric_limits<double>::infinity();
            hullValid = frequencyCount != 0U;
            anyCapNan = false;
            segmentLossless = !ArrivalPayload;
            segmentWidthsFinite = true;
            maxBroadeningCap = -std::numeric_limits<double>::infinity();
            segmentLanes.clear();
            for (std::size_t frequencyIndex = 0U;
                 frequencyIndex < frequencyCount; ++frequencyIndex) {
              // An inactive lane's width state is never read on this segment.
              if (rightIndex >= activePrefixPointCount[frequencyIndex]) continue;
              const RayFrequencyState& state = frequencyStates[frequencyIndex];
              const RayFrequencyPoint& leftPoint = state.points[leftIndex];
              const RayFrequencyPoint& rightPoint = state.points[rightIndex];
              const std::complex<double> leftTau = leftPoint.complexTravelTime;
              const std::complex<double> rightTau = rightPoint.complexTravelTime;
              if (leftTau.imag() != 0.0 || rightTau.imag() != 0.0) {
                segmentLossless = false;
              }
              const auto width = gaussianFrequencyWidth(
                  leftSoundSpeed, state.frequency, rightTau.real());
              wavelengthSigma[frequencyIndex] = width.wavelengthSigma;
              nearFieldSigma[frequencyIndex] = width.nearFieldSigma;
              if (!std::isfinite(width.nearFieldSigma) ||
                  !std::isfinite(width.wavelengthSigma)) {
                segmentWidthsFinite = false;
              }
              if (std::isnan(width.broadeningSigma)) {
                anyCapNan = true;
              } else {
                maxBroadeningCap =
                    std::max(maxBroadeningCap, width.broadeningSigma);
              }
              const double rightAmp = rightPoint.amplitude;
              const double capAmpConst =
                  (width.broadeningSigma > 0.0 &&
                   std::isfinite(width.broadeningSigma))
                      ? gaussianAmplitudeBase(sourceRatio, rightSoundSpeed, q0,
                                              width.broadeningSigma) *
                            rightAmp
                      : 0.0;
              const double segSigma =
                  gaussianSegmentSigma(segmentQTerm, width);
              const double segmentRadius = kBeamWindow * segSigma;
              const double minD =
                  depthWindowed ? segmentMinimumDepth - segmentRadius
                                : -std::numeric_limits<double>::infinity();
              const double maxD =
                  depthWindowed ? segmentMaximumDepth + segmentRadius
                                : std::numeric_limits<double>::infinity();
              if (std::isnan(minD) || std::isnan(maxD)) hullValid = false;
              hullLow = std::min(hullLow, minD);
              hullHigh = std::max(hullHigh, maxD);
              segmentLanes.push_back(GeometricGaussianSegmentLane{
                  .frequencyIndex = frequencyIndex,
                  .minimumDepth = minD,
                  .maximumDepth = maxD,
                  .broadeningSigma = width.broadeningSigma,
                  .capAmplitudeConstant = capAmpConst,
                  .rightAmplitude = rightAmp,
                  .leftTauReal = leftTau.real(),
                  .deltaTauReal = rightTau.real() - leftTau.real(),
                  .segmentPhase = leftPoint.reflectionPhase + phase,
                  .angularFrequency = angularFrequency[frequencyIndex]});
            }
            if (!irregular) {
              std::tie(windowBegin, windowEnd) = hullValid
                  ? candidateDepthRange(receivers_, hullLow, hullHigh)
                  : std::pair<std::size_t, std::size_t>{0U, depthsPerRange};
            } else {
              windowBegin = 0U;
              windowEnd = depthsPerRange;
            }
            segmentPrepared = true;
          }
          if (InfluenceWork* work = currentInfluenceWork()) {
            work->receiverVisits += depthsPerRange;
          }
          // Narrow to the depths where some active frequency's beam test can
          // accept: beamDepthBounds is monotone in cap, so one call at
          // maxBroadeningCap covers all active frequencies identically.
          std::size_t depthBegin = windowBegin;
          std::size_t depthEnd = windowEnd;
          if (segmentLanes.empty()) {
            depthEnd = depthBegin;
          } else if (!irregular && windowBegin < windowEnd && !anyCapNan) {
            const double offsetRange = receiverRange - leftPosition.range;
            const DepthBounds beam = beamDepthBounds(
                offsetRange, leftPosition, tangent, segmentLength, leftQ,
                rightQ, q0, maxBroadeningCap, kBeamWindow);
            const auto [beamBegin, beamEnd] = depthIndexRange(
                gridDepths + windowBegin, windowEnd - windowBegin, beam.low,
                beam.high);
            depthEnd = windowBegin + beamEnd;
            depthBegin = windowBegin + beamBegin;
          }
          const double* const columnDepths =
              gridDepths + (irregular ? receiverIndex : 0U);
          const GeometricGaussianSegmentLane* const lanes = segmentLanes.data();
          const std::size_t laneCount = segmentLanes.size();

          const auto runColumn = [&]<bool Lossless>() {
            for (std::size_t depthIndex = depthBegin; depthIndex < depthEnd;
                 ++depthIndex) {
              const double receiverDepth = columnDepths[depthIndex * depthStep];
              const Vec2 offset{.range = receiverRange - leftPosition.range,
                                .depth = receiverDepth - leftPosition.depth};
              const auto local = cartesianGeometricReceiver(
                  offset, tangent, normal, segmentLength, leftQ, rightQ);
              const double interpolationWeight = local.interpolationWeight;
              const double normalOffset = local.normalOffset;
              const double qInterpolated = local.q;
              const double geometricSigma =
                  cartesianGeometricRadius(qInterpolated, q0);
              if (!anyCapNan &&
                  normalOffset >=
                      kBeamWindow * std::max(geometricSigma, maxBroadeningCap)) {
                continue;
              }
              const bool receiverCausticCross =
                  crosses(previousQ, qInterpolated);
              const bool geomAndWidthsFinite =
                  segmentWidthsFinite && std::isfinite(qInterpolated) &&
                  std::isfinite(geometricSigma);

              // Lazily share geometric-branch amplitude base and weight across
              // all frequency lanes where sigma1 == geometricSigma (0 ULP).
              bool geomReady = false;
              double geomAmpBase = 0.0;
              double geomWeight = 0.0;

              std::complex<double>* pressureRow = nullptr;
              double* intensityRow = nullptr;
              if constexpr (!ArrivalPayload && !IntensityPayload) {
                pressureRow = workspace.cell(receiverIndex, depthIndex).data();
              } else if constexpr (!ArrivalPayload && IntensityPayload) {
                intensityRow = workspace.cell(receiverIndex, depthIndex).data();
              }

              for (std::size_t laneIdx = 0U; laneIdx < laneCount; ++laneIdx) {
                const GeometricGaussianSegmentLane& lane = lanes[laneIdx];
                // Legacy per-frequency depth prefilter (segment sigma window).
                if (receiverDepth < lane.minimumDepth ||
                    receiverDepth > lane.maximumDepth) {
                  continue;
                }
                // Legacy per-frequency eligibility window: match std::max incl. NaN.
                const double cap = lane.broadeningSigma;
                const bool useBroadening = geometricSigma < cap;
                const double sigma1 = useBroadening ? cap : geometricSigma;
                if (normalOffset >= kBeamWindow * sigma1) {
                  continue;
                }
                double amplitudeConstant;
                double gaussianWeight;
                if (useBroadening) {
                  amplitudeConstant = lane.capAmplitudeConstant;
                  gaussianWeight = geometricGaussianWeight(
                      geometricSigma, cap, normalOffset);
                } else {
                  if (!geomReady) {
                    geomAmpBase = gaussianAmplitudeBase(
                        sourceRatio, rightSoundSpeed, q0, geometricSigma);
                    const double normalizedOffset =
                        normalOffset / geometricSigma;
                    geomWeight =
                        std::exp(-0.5 * normalizedOffset * normalizedOffset);
                    geomReady = true;
                  }
                  amplitudeConstant = geomAmpBase * lane.rightAmplitude;
                  gaussianWeight = geomWeight;
                }
                const std::size_t frequencyIndex = lane.frequencyIndex;
                std::complex<double> delay{};
                if constexpr (Lossless && !ArrivalPayload) {
                  delay = {lane.leftTauReal +
                               interpolationWeight * lane.deltaTauReal,
                           0.0};
                } else {
                  const RayFrequencyState& state =
                      frequencyStates[frequencyIndex];
                  delay = cartesianBeamDelay(
                      state.points[leftIndex].complexTravelTime,
                      state.points[rightIndex].complexTravelTime,
                      interpolationWeight);
                }
                const double phaseAtReceiver = geometricReceiverPhase(
                    lane.segmentPhase, receiverCausticCross);

                if constexpr (!ArrivalPayload && !IntensityPayload) {
                  const double amplitude = amplitudeConstant * gaussianWeight;
                  std::complex<double> pressureIncrement{};
                  if constexpr (Lossless) {
                    const double realPhase =
                        lane.angularFrequency * delay.real() - phaseAtReceiver;
                    pressureIncrement =
                        amplitude *
                        negativeImaginaryExponentialLossless(realPhase);
                  } else {
                    const std::complex<double> phaseArgument =
                        lane.angularFrequency * delay - phaseAtReceiver;
                    pressureIncrement =
                        amplitude * negativeImaginaryExponentialGeometric(phaseArgument);
                  }
                  std::complex<double>& pressureValue =
                      pressureRow[frequencyIndex];
                  const std::complex<double> updatedPressure =
                      accumulateLegacyFixed<Binary32>(pressureValue,
                                                      pressureIncrement);
                  const bool fastValid =
                      geomAndWidthsFinite &&
                      isUpdatedPressureFiniteFast<Binary32>(updatedPressure) &&
                      (Lossless || std::isfinite(delay.imag()));
                  if (!fastValid) [[unlikely]] {
                    validateGaussianPressureHit(
                        qInterpolated, geometricSigma,
                        nearFieldSigma[frequencyIndex],
                        wavelengthSigma[frequencyIndex], sigma1, gaussianWeight,
                        amplitudeConstant, phaseAtReceiver, delay, Lossless,
                        pressureIncrement, updatedPressure);
                  }
                  pressureValue = updatedPressure;
                } else if constexpr (ArrivalPayload) {
                  const double combined =
                      sigma1 + gaussianWeight + amplitudeConstant +
                      phaseAtReceiver + delay.real() + delay.imag();
                  if (!geomAndWidthsFinite || !std::isfinite(combined)) [[unlikely]] {
                    validateGaussianArrivalHit(
                        qInterpolated, geometricSigma,
                        nearFieldSigma[frequencyIndex],
                        wavelengthSigma[frequencyIndex], sigma1, gaussianWeight,
                        amplitudeConstant, phaseAtReceiver, delay);
                  }
                  workspace.addCandidate(
                      frequencyIndex,
                      ArrivalCandidate{
                          .amplitude = amplitudeConstant * gaussianWeight,
                          .phaseRadians = phaseAtReceiver,
                          .delaySeconds = delay,
                          .sourceDeclinationDegrees = sourceDeclinationDegrees,
                          .receiverDeclinationDegrees = receiverDeclinationDegrees,
                          .topBounceCount = top[rightIndex],
                          .bottomBounceCount = bottom[rightIndex]},
                      depthIndex, receiverIndex,
                      arrivalStatistics[frequencyIndex]);
                } else {
                  const double attenuatedConstant =
                      Lossless
                          ? amplitudeConstant
                          : amplitudeConstant *
                                expOrOne(
                                    (lane.angularFrequency * delay).imag());
                  const double power =
                      attenuatedConstant * attenuatedConstant;
                  const double intensityIncrement =
                      std::sqrt(2.0 * std::numbers::pi) * power *
                      gaussianWeight;
                  double& intensityValue = intensityRow[frequencyIndex];
                  const double updatedIntensity =
                      accumulateLegacyFixed<Binary32>(intensityValue,
                                                      intensityIncrement);
                  const bool fastValid =
                      geomAndWidthsFinite &&
                      std::isfinite(sigma1 + gaussianWeight +
                                    amplitudeConstant + phaseAtReceiver +
                                    delay.real()) &&
                      (Lossless || std::isfinite(delay.imag())) &&
                      std::isfinite(intensityIncrement) &&
                      intensityIncrement >= 0.0 &&
                      std::isfinite(updatedIntensity);
                  if (!fastValid) [[unlikely]] {
                    validateGaussianIntensityHit(
                        qInterpolated, geometricSigma,
                        nearFieldSigma[frequencyIndex],
                        wavelengthSigma[frequencyIndex], sigma1, gaussianWeight,
                        amplitudeConstant, phaseAtReceiver, delay, Lossless,
                        intensityIncrement, true, updatedIntensity);
                  }
                  intensityValue = updatedIntensity;
                }
              }
            }
          };
          if constexpr (ArrivalPayload) {
            runColumn.template operator()<false>();
          } else if (segmentLossless) {
            runColumn.template operator()<true>();
          } else {
            runColumn.template operator()<false>();
          }
        }

        if (rightRange > ranges[receiverIndex]) {
          if (receiverIndex + 1U >= ranges.size()) {
            break;
          }
          const std::size_t next = receiverIndex + 1U;
          if (ranges[next] >= rightRange) {
            break;
          }
          receiverIndex = next;
        } else {
          if (receiverIndex == 0U) {
            break;
          }
          const std::size_t next = receiverIndex - 1U;
          if (ranges[next] <= rightRange) {
            break;
          }
          receiverIndex = next;
        }
      }
      previousRange = rightRange;
    }
  };

  if constexpr (ArrivalPayload) {
    runFusedLoop.template operator()<false>();
  } else if (binary32Accumulation()) {
    runFusedLoop.template operator()<true>();
  } else {
    runFusedLoop.template operator()<false>();
  }
  return true;
}

}  // namespace swift_ray::core
