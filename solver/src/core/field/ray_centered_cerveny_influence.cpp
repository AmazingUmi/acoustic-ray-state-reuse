#include "swift_ray/core/numerics/equal_spacing.hpp"
#include "swift_ray/core/numerics/floating_spacing.hpp"
#include "swift_ray/core/field/legacy_accumulation.hpp"
#include "swift_ray/core/field/ray_centered_cerveny_influence.hpp"
#include "swift_ray/core/field/validation_memo.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/finite_checks.hpp"
#include "swift_ray/core/field/influence_work.hpp"
#include "swift_ray/core/field/fused_intensity_workspace.hpp"

namespace swift_ray::core {
namespace {

[[nodiscard]] [[gnu::always_inline]] inline std::complex<double>
negativeImaginaryExponential(std::complex<double> phase) {
  const double magnitude = std::exp(phase.imag());
  return {magnitude * std::cos(phase.real()),
          -magnitude * std::sin(phase.real())};
}

[[gnu::cold, gnu::noinline]] void validateRayCenteredInterpolated(
    double weight, std::complex<double> q, std::complex<double> gamma,
    double normal) {
  requireFinite(weight, "ray-centered interpolation weight");
  requireFiniteComplex(q, "ray-centered interpolated q");
  requireFiniteComplex(gamma, "ray-centered interpolated gamma");
  requireFinite(normal, "ray-centered normal offset");
}

[[gnu::cold, gnu::noinline]] void validateRayCenteredEndpoint(
    std::complex<double> p, std::complex<double> q,
    std::complex<double> gamma) {
  requireFiniteComplex(p, "ray-centered Cerveny p");
  requireFiniteComplex(q, "ray-centered Cerveny q");
  requireFiniteComplex(gamma, "ray-centered Cerveny gamma");
}

[[noreturn, gnu::cold, gnu::noinline]] void throwIntensityContributionInvalid() {
  throw ValidationError("intensity contribution must be finite and non-negative");
}

[[noreturn, gnu::cold, gnu::noinline]] void throwAccumulatedIntensityNotFinite() {
  throw ValidationError("accumulated intensity must remain finite");
}

constexpr double kSafeInterpolationBound = 1.0e100;

[[nodiscard]] [[gnu::always_inline]] inline bool isBoundedComplex(
    std::complex<double> value) noexcept {
  return std::abs(value.real()) < kSafeInterpolationBound &&
         std::abs(value.imag()) < kSafeInterpolationBound;
}

[[nodiscard]] inline double computeLaneStepHalfWidth(
    std::complex<double> qLeft, std::complex<double> qRight,
    std::complex<double> gammaLeft, std::complex<double> gammaRight,
    double angularFrequency, double radiusMax,
    double beamWindowSquared) noexcept {
  if (qLeft == std::complex<double>{} || qRight == std::complex<double>{}) {
    return -1.0;
  }
  const double gL = gammaLeft.imag();
  const double gR = gammaRight.imag();
  if (!std::isfinite(gL) || !std::isfinite(gR)) {
    return std::numeric_limits<double>::infinity();
  }
  const double scaleG = std::max(std::abs(gL), std::abs(gR));
  // Guard against floating-point cancellation in linear interpolation
  // gL + weight * (gR - gL) near sharp caustics where |gL| and |gR| differ by
  // many orders of magnitude: the rounding error is O(DBL_EPSILON * scaleG).
  constexpr double kRatioGuard = 1.0e-8;
  if (std::min(gL, gR) > kRatioGuard * scaleG) {
    return -1.0;
  }
  double halfWidth = (std::isfinite(radiusMax) && radiusMax > 0.0)
                         ? (2.0 * radiusMax * (1.0 + 1.0e-7) + 1.0e-6)
                         : std::numeric_limits<double>::infinity();
  const double maxG = std::max(gL, gR);
  if (maxG < -kRatioGuard * scaleG && std::isfinite(angularFrequency) &&
      angularFrequency > 0.0) {
    const double cancelMargin =
        64.0 * std::numeric_limits<double>::epsilon() * scaleG;
    const double safeNegMaxG = (-maxG) - cancelMargin;
    if (safeNegMaxG > 0.0) {
      const double negHalfOGI = 0.5 * angularFrequency * safeNegMaxG;
      const double winHalf =
          std::sqrt(beamWindowSquared / negHalfOGI) * (1.0 + 1.0e-7) + 1.0e-6;
      if (std::isfinite(winHalf)) {
        halfWidth = std::min(halfWidth, winHalf);
      }
    }
  }
  return halfWidth;
}

[[nodiscard]] [[gnu::always_inline]] inline std::size_t
clampedReceiverIndex1BasedFast(double range, double rangeFront,
                               double rangeUpperSkip, std::size_t rangeCount,
                               double rangeDelta) noexcept {
  if (!(range > rangeFront)) {
    return 1U;
  }
  if (range >= rangeUpperSkip) {
    return rangeCount;
  }
  const double raw = std::trunc((range - rangeFront) / rangeDelta) + 1.0;
  if (!(raw > 1.0)) {
    return 1U;
  }
  if (raw >= static_cast<double>(rangeCount)) {
    return rangeCount;
  }
  return static_cast<std::size_t>(raw);
}

inline void pruneReceiverCrossingRange(
    std::size_t& firstReceiverIndex1Based,
    std::size_t& lastReceiverIndex1Based, const double* receiverRanges,
    double rangeFront, double rangeDelta, double previousProjectedRange,
    double projectedRange, double previousNormalOffset, double normalOffset,
    double maxEffectiveHalfWidth) noexcept {
  const double dR = projectedRange - previousProjectedRange;
  const double dn = normalOffset - previousNormalOffset;
  if (!std::isfinite(dR) || !(dR > 0.0) ||
      !(std::abs(previousNormalOffset) < kSafeInterpolationBound) ||
      !(std::abs(normalOffset) < kSafeInterpolationBound)) {
    return;
  }
  const double rFirst = receiverRanges[firstReceiverIndex1Based - 1U];
  const double rLast = receiverRanges[lastReceiverIndex1Based - 1U];
  const double wFirst = (rFirst - previousProjectedRange) / dR;
  const double wLast = (rLast - previousProjectedRange) / dR;
  if (!std::isfinite(wFirst) || !std::isfinite(wLast) || wFirst < 0.0 ||
      wLast > 1.0) {
    return;
  }
  if (maxEffectiveHalfWidth < 0.0) {
    firstReceiverIndex1Based = lastReceiverIndex1Based + 1U;
    return;
  }
  if (!std::isfinite(maxEffectiveHalfWidth)) {
    return;
  }
  const double nFirst = previousNormalOffset + wFirst * dn;
  const double nLast = previousNormalOffset + wLast * dn;
  if (!std::isfinite(nFirst) || !std::isfinite(nLast)) {
    return;
  }
  const double safeHalf =
      maxEffectiveHalfWidth +
      1.0e-11 * (std::abs(previousNormalOffset) + std::abs(dn));
  if ((nFirst > safeHalf && nLast > safeHalf) ||
      (nFirst < -safeHalf && nLast < -safeHalf)) {
    firstReceiverIndex1Based = lastReceiverIndex1Based + 1U;
    return;
  }
  if (dn != 0.0 && (lastReceiverIndex1Based - firstReceiverIndex1Based) >= 4U) {
    const double wA = (-safeHalf - previousNormalOffset) / dn;
    const double wB = (safeHalf - previousNormalOffset) / dn;
    const double wLo = std::min(wA, wB);
    const double wHi = std::max(wA, wB);
    if (std::isfinite(wLo) && std::isfinite(wHi)) {
      const double rLo = previousProjectedRange + wLo * dR;
      const double rHi = previousProjectedRange + wHi * dR;
      if (std::isfinite(rLo) && std::isfinite(rHi)) {
        const double rawLo = std::floor((rLo - rangeFront) / rangeDelta) - 1.0;
        const double rawHi = std::ceil((rHi - rangeFront) / rangeDelta) + 3.0;
        if (rawLo > static_cast<double>(firstReceiverIndex1Based)) {
          firstReceiverIndex1Based =
              rawLo >= static_cast<double>(lastReceiverIndex1Based + 1U)
                  ? lastReceiverIndex1Based + 1U
                  : static_cast<std::size_t>(rawLo);
        }
        if (rawHi < static_cast<double>(lastReceiverIndex1Based)) {
          lastReceiverIndex1Based =
              rawHi < 1.0 ? 0U : static_cast<std::size_t>(rawHi);
        }
      }
    }
  }
}

void validateUniformReceiverRanges(const ReceiverGrid& receivers,
                                   double rangeDelta) {
  if (receivers.rangeCount() < 2U) {
    throw ValidationError(
        "ray-centered Cerveny requires at least two receiver ranges");
  }
  const std::vector<double>& ranges = receivers.ranges();
  if (!isEquallySpaced(ranges, rangeDelta)) {
    throw ValidationError(
        "ray-centered Cerveny receiver ranges must be equally spaced");
  }
}

using PrecomputedRayValues = RayCenteredCervenyPrepared;

void appendRayValues(
    const RayGeometryView& path, std::complex<double> epsilon,
    std::size_t pointCount, BeamWidthMode widthMode, PrecomputedRayValues& values) {
  values.q.reserve(pointCount);
  values.gamma.reserve(pointCount);
  values.normal.reserve(pointCount);
  values.kmah.reserve(pointCount);
  values.acceptedSteps.reserve(pointCount);
  for (std::size_t index = values.q.size(); index < pointCount; ++index) {
    recordInfluencePointVisit();
    const auto& point = path.points[index];
    const std::complex<double> p =
        point.dynamicP[0U] + epsilon * point.dynamicP[1U];
    const std::complex<double> q =
        point.dynamicQ[0U] + epsilon * point.dynamicQ[1U];
    // BELLHOP computes p/q for all points, including unused zero-q source
    // points. A segment with an undefined endpoint gamma cannot pass its
    // ordered beam-window test. Keep q as the eligibility marker and avoid
    // manufacturing infinities; the placeholder gamma is never consumed.
    const std::complex<double> gamma =
        q == std::complex<double>{} ? std::complex<double>{} : p / q;
    const Vec2 tangent = point.soundSpeed * point.slowness;
    const Vec2 normal{.range = tangent.depth, .depth = -tangent.range};
    requireFiniteComplex(p, "ray-centered Cerveny p");
    requireFiniteComplex(q, "ray-centered Cerveny q");
    requireFiniteComplex(gamma, "ray-centered Cerveny gamma");
    if (!isFinite(normal)) {
      throw ValidationError("ray-centered Cerveny normal must be finite");
    }
    values.q.push_back(q);
    values.gamma.push_back(gamma);
    values.normal.push_back(normal);
    int kmah = index == 0U ? 1 : static_cast<int>(values.kmah.back());
    if (index != 0U) {
      kmah = updateCervenyKmah(values.q[index - 1U], q, kmah, widthMode);
    }
    values.kmah.push_back(static_cast<std::int8_t>(kmah));
    const bool accepted = index != 0U && !(std::abs(normal.depth) < std::numeric_limits<double>::epsilon());
    values.acceptedSteps.push_back((index == 0U ? 0U : values.acceptedSteps.back()) + (accepted ? 1U : 0U));
  }
}

void appendKmahValues(const RayGeometryView& path, std::complex<double> epsilon,
                      std::size_t pointCount, BeamWidthMode widthMode,
                      PrecomputedRayValues& values) {
  requireFiniteComplex(epsilon, "ray-centered Cerveny epsilon");
  if (widthMode != BeamWidthMode::Wkb &&
      widthMode != BeamWidthMode::SpaceFilling &&
      widthMode != BeamWidthMode::MinimumWidth) [[unlikely]] {
    throw ValidationError("unknown Cerveny beam-width mode");
  }
  const std::size_t start = values.kmah.size();
  if (pointCount <= start) return;
  if (values.kmah.capacity() < pointCount) {
    const std::size_t grown = std::min(
        path.points.size(),
        std::max(pointCount, values.kmah.capacity() +
                                 std::max<std::size_t>(64U, values.kmah.capacity() / 2U)));
    values.kmah.reserve(grown);
  }
  values.kmah.resize(pointCount);
  std::int8_t* const kmahOut = values.kmah.data();

  std::complex<double> prevQ{};
  std::int8_t kmah = 1;
  if (start > 0U) {
    const auto& prevPt = path.points[start - 1U];
    prevQ = prevPt.dynamicQ[0U] + epsilon * prevPt.dynamicQ[1U];
    requireFiniteComplex(prevQ, "ray-centered Cerveny q");
    kmah = kmahOut[start - 1U];
  }

  if (widthMode == BeamWidthMode::Wkb && epsilon.imag() == 0.0) {
    const double epsReal = epsilon.real();
    double prevRe = prevQ.real();
    for (std::size_t index = start; index < pointCount; ++index) {
      recordInfluencePointVisit();
      const auto& pt = path.points[index];
      const double qRe = pt.dynamicQ[0U] + epsReal * pt.dynamicQ[1U];
      if (!std::isfinite(qRe)) [[unlikely]] {
        throw ValidationError("ray-centered Cerveny q must be finite");
      }
      if (index != 0U) {
        if ((prevRe < 0.0 && qRe >= 0.0) || (prevRe > 0.0 && qRe <= 0.0)) {
          kmah = static_cast<std::int8_t>(-kmah);
        }
      }
      kmahOut[index] = kmah;
      prevRe = qRe;
    }
    return;
  }

  if (widthMode != BeamWidthMode::Wkb && epsilon.real() == 0.0) {
    const double epsImag = epsilon.imag();
    double prevIm = prevQ.imag();
    for (std::size_t index = start; index < pointCount; ++index) {
      recordInfluencePointVisit();
      const auto& pt = path.points[index];
      const double qRe = pt.dynamicQ[0U];
      const double qIm = epsImag * pt.dynamicQ[1U];
      if (!std::isfinite(qRe) || !std::isfinite(qIm)) [[unlikely]] {
        throw ValidationError("ray-centered Cerveny q must be finite");
      }
      if (index != 0U && qRe < 0.0) {
        if ((prevIm < 0.0 && qIm >= 0.0) || (prevIm > 0.0 && qIm <= 0.0)) {
          kmah = static_cast<std::int8_t>(-kmah);
        }
      }
      kmahOut[index] = kmah;
      prevIm = qIm;
    }
    return;
  }

  for (std::size_t index = start; index < pointCount; ++index) {
    recordInfluencePointVisit();
    const auto& pt = path.points[index];
    const std::complex<double> q = pt.dynamicQ[0U] + epsilon * pt.dynamicQ[1U];
    requireFiniteComplex(q, "ray-centered Cerveny q");
    if (index != 0U) {
      kmah = static_cast<std::int8_t>(
          updateCervenyKmah(prevQ, q, static_cast<int>(kmah), widthMode));
    }
    kmahOut[index] = kmah;
    prevQ = q;
  }
}

[[nodiscard]] PrecomputedRayValues precomputeRayValues(
    const RayGeometryView& path, std::complex<double> epsilon,
    std::size_t pointCount, BeamWidthMode widthMode) {
  PrecomputedRayValues values;
  values.geometry = path.points;
  values.epsilon = epsilon;
  values.widthMode = widthMode;
  appendRayValues(path, epsilon, pointCount, widthMode, values);
  return values;
}

// Fused L1 layout: at a fixed ray point, all frequency lanes of the
// epsilon-dependent quantities are contiguous. The ray normal depends only on
// the tangent c*slowness and is shared across lanes (per-lane image sign flips
// are tracked separately during traversal).
using FusedRayCenteredRayValues = CervenyFusedRayValues;

// Fused-kernel entry checks: identical conditions to validateAccumulateInput
// with fused-prefixed diagnostics; templated over the fused workspace kind
// (both payloads expose the same depth/range-count checks).
void validateFusedRayCenteredGeometry(const RayGeometryView& path) {
  for (const auto& point : path.points) {
    recordInfluencePointVisit();
    if (!isFinite(point.position) || !isFinite(point.slowness) ||
        !std::isfinite(point.dynamicP[0U]) ||
        !std::isfinite(point.dynamicP[1U]) ||
        !std::isfinite(point.dynamicQ[0U]) ||
        !std::isfinite(point.dynamicQ[1U]) ||
        !std::isfinite(point.soundSpeed) || point.soundSpeed <= 0.0 ||
        !std::isfinite(point.realTravelTime)) {
      throw ValidationError(
          "ray-centered Cerveny ray path contains an invalid state");
    }
  }
}

std::size_t validateFusedRayCenteredInput(double frequency, const RayGeometryView& path,
                                         const RayFrequencyState& frequencyState,
                                         std::complex<double> epsilon,
                                         BeamWidthMode widthMode) {
  if (path.points.size() < 2U ||
      !frequencyStateMatches(frequencyState, path.points.size())) {
    throw ValidationError(
        "fused ray-centered Cerveny geometry and frequency-state sizes must "
        "match and be non-empty");
  }
  if (frequency != frequencyState.frequency) {
    throw ValidationError(
        "fused ray-centered Cerveny workspace and ray frequencies must match");
  }
  if (!frequencyState.points.front().active) {
    throw ValidationError(
        "fused ray-centered Cerveny source frequency point must be active");
  }
  bool inactiveSeen = false;
  std::size_t prefixPointCount = frequencyState.points.size();
  std::size_t pointIndex = 0U;
  for (const RayFrequencyPoint& point : frequencyState.points) {
    recordInfluencePointVisit();
    if (inactiveSeen && point.active) {
      throw ValidationError(
          "fused ray-centered Cerveny active prefix must be contiguous");
    }
    if (!inactiveSeen && !point.active) prefixPointCount = pointIndex + 1U;
    inactiveSeen = inactiveSeen || !point.active;
    ++pointIndex;
    requireFiniteComplex(point.complexTravelTime,
                         "ray-centered Cerveny complex travel time");
    requireFinite(point.amplitude, "ray-centered Cerveny amplitude");
    requireFinite(point.reflectionPhase,
                  "ray-centered Cerveny reflection phase");
    if (point.active && point.amplitude < 0.0) {
      throw ValidationError(
          "ray-centered Cerveny active amplitude must be non-negative");
    }
  }
  requireFiniteComplex(epsilon, "ray-centered Cerveny epsilon");
  if ((widthMode == BeamWidthMode::SpaceFilling ||
       widthMode == BeamWidthMode::MinimumWidth) &&
      (epsilon.real() != 0.0 || epsilon.imag() <= 0.0)) {
    throw ValidationError(
        "ray-centered F/M epsilon must be positive imaginary");
  }
  if (widthMode == BeamWidthMode::Wkb && epsilon.imag() != 0.0) {
    throw ValidationError("ray-centered WKB epsilon must be real");
  }
  return prefixPointCount;
}

// Fused counterpart of precomputeRayValues for one frequency lane, bounded by
// that lane's own active prefix. The frequency-independent normal is computed
// separately over the union prefix (see accumulateFusedImpl).
void precomputeFusedRayCenteredValuesForFrequency(
    const RayGeometryView& path, std::complex<double> epsilon, std::size_t pointCount,
    BeamWidthMode widthMode, std::size_t frequencyIndex,
    FusedRayCenteredRayValues& values, bool& boundedQGamma) {
  for (std::size_t pointIndex = 0U; pointIndex < pointCount; ++pointIndex) {
    recordInfluencePointVisit();
    const auto& point = path.points[pointIndex];
    const std::complex<double> p =
        point.dynamicP[0U] + epsilon * point.dynamicP[1U];
    const std::complex<double> q =
        point.dynamicQ[0U] + epsilon * point.dynamicQ[1U];
    // BELLHOP computes p/q for all points, including unused zero-q source
    // points. A segment with an undefined endpoint gamma cannot pass its
    // ordered beam-window test. Keep q as the eligibility marker and avoid
    // manufacturing infinities; the placeholder gamma is never consumed.
    const std::complex<double> gamma =
        q == std::complex<double>{} ? std::complex<double>{} : p / q;
    requireFiniteComplex(p, "ray-centered Cerveny p");
    requireFiniteComplex(q, "ray-centered Cerveny q");
    requireFiniteComplex(gamma, "ray-centered Cerveny gamma");
    if (!isBoundedComplex(q) || !isBoundedComplex(gamma)) [[unlikely]] {
      boundedQGamma = false;
    }

    const std::size_t flatIndex = values.index(pointIndex, frequencyIndex);
    values.q[flatIndex] = q;
    values.gamma[flatIndex] = gamma;

    int kmah = 1;
    if (pointIndex != 0U) {
      const std::size_t previousFlatIndex =
          values.index(pointIndex - 1U, frequencyIndex);
      kmah = updateCervenyKmah(values.q[previousFlatIndex], q,
                               static_cast<int>(values.kmah[previousFlatIndex]),
                               widthMode);
    }
    values.kmah[flatIndex] = static_cast<std::int8_t>(kmah);
  }
}

void validateAccumulateInput(
    const FrequencyWorkspace* pressureWorkspace,
    const IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    const ReceiverGrid& receivers, BeamWidthMode widthMode,
    const std::optional<RayCenteredCervenyDiagnosticRequest>& request,
    bool allowGeometryPrefix) {
  if ((pressureWorkspace == nullptr) == (intensityWorkspace == nullptr)) {
    throw ValidationError(
        "ray-centered Cerveny requires exactly one workspace");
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
  if (path.points.size() < 2U ||
      !frequencyStateMatches(frequencyState, path.points.size(), allowGeometryPrefix)) {
    throw ValidationError(
        "ray-centered Cerveny geometry and frequency states must match");
  }
  if (workspaceFrequency != frequencyState.frequency ||
      workspaceDepthCount != receivers.depthCount() ||
      workspaceRangeCount != receivers.rangeCount()) {
    throw ValidationError(
        "ray-centered Cerveny workspace metadata must match the run");
  }
  if (!frequencyState.points.front().active) {
    throw ValidationError(
        "ray-centered Cerveny source frequency point must be active");
  }
  if (!validationMemoHit(ValidationCheck::RayCenteredInputs, frequencyState, path, path.points.size())) {
    bool inactiveSeen = false;
    for (const RayFrequencyPoint& point : frequencyState.points) {
      recordInfluencePointVisit();
      if (inactiveSeen && point.active) {
        throw ValidationError(
            "ray-centered Cerveny active prefix must be contiguous");
      }
      inactiveSeen = inactiveSeen || !point.active;
      requireFiniteComplex(point.complexTravelTime,
                           "ray-centered Cerveny complex travel time");
      requireFinite(point.amplitude, "ray-centered Cerveny amplitude");
      requireFinite(point.reflectionPhase,
                    "ray-centered Cerveny reflection phase");
      if (point.active && point.amplitude < 0.0) {
        throw ValidationError(
            "ray-centered Cerveny active amplitude must be non-negative");
      }
    }
    for (const auto& point : path.points) {
      recordInfluencePointVisit();
      if (!isFinite(point.position) || !isFinite(point.slowness) ||
          !std::isfinite(point.dynamicP[0U]) ||
          !std::isfinite(point.dynamicP[1U]) ||
          !std::isfinite(point.dynamicQ[0U]) ||
          !std::isfinite(point.dynamicQ[1U]) ||
          !std::isfinite(point.soundSpeed) || point.soundSpeed <= 0.0 ||
          !std::isfinite(point.realTravelTime)) {
        throw ValidationError(
            "ray-centered Cerveny ray path contains an invalid state");
      }
    }
    validationMemoRecord(ValidationCheck::RayCenteredInputs, frequencyState, path, path.points.size());
  }
  requireFiniteComplex(epsilon, "ray-centered Cerveny epsilon");
  if ((widthMode == BeamWidthMode::SpaceFilling ||
       widthMode == BeamWidthMode::MinimumWidth) &&
      (epsilon.real() != 0.0 || epsilon.imag() <= 0.0)) {
    throw ValidationError(
        "ray-centered F/M epsilon must be positive imaginary");
  }
  if (widthMode == BeamWidthMode::Wkb && epsilon.imag() != 0.0) {
    throw ValidationError("ray-centered WKB epsilon must be real");
  }
  if (request.has_value() &&
      (request->receiverRangeIndex >= receivers.rangeCount() ||
       request->receiverDepthIndex >= receivers.depthCount())) {
    throw ValidationError(
        "ray-centered diagnostic receiver index is out of range");
  }
}

void validatePrevalidatedInput(const FrequencyWorkspace* pressureWorkspace,
                               const IntensityWorkspace* intensityWorkspace,
                               const RayGeometryView& path,
                               const RayFrequencyState& frequencyState,
                               std::complex<double> epsilon,
                               const ReceiverGrid& receivers,
                               BeamWidthMode widthMode) {
  if ((pressureWorkspace == nullptr) == (intensityWorkspace == nullptr)) {
    throw ValidationError(
        "ray-centered Cerveny requires exactly one workspace");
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
  if (path.points.size() < 2U ||
      !frequencyStateMatches(frequencyState, path.points.size(), true)) {
    throw ValidationError(
        "ray-centered Cerveny geometry and frequency states must match");
  }
  if (workspaceFrequency != frequencyState.frequency ||
      workspaceDepthCount != receivers.depthCount() ||
      workspaceRangeCount != receivers.rangeCount()) {
    throw ValidationError(
        "ray-centered Cerveny workspace metadata must match the run");
  }
  if (!frequencyState.points.front().active) {
    throw ValidationError(
        "ray-centered Cerveny source frequency point must be active");
  }
  requireFiniteComplex(epsilon, "ray-centered Cerveny epsilon");
  if ((widthMode == BeamWidthMode::SpaceFilling ||
       widthMode == BeamWidthMode::MinimumWidth) &&
      (epsilon.real() != 0.0 || epsilon.imag() <= 0.0)) {
    throw ValidationError(
        "ray-centered F/M epsilon must be positive imaginary");
  }
  if (widthMode == BeamWidthMode::Wkb && epsilon.imag() != 0.0) {
    throw ValidationError("ray-centered WKB epsilon must be real");
  }
}

}  // namespace

RayCenteredCervenyInfluence::RayCenteredCervenyInfluence(
    Environment environment, ReceiverGrid receivers,
    CartesianCervenySettings settings, BeamWidthMode widthMode,
    SimulationRunMode runMode, FieldComponent fieldComponent,
    SourceGeometry sourceGeometry)
    : environment_(std::move(environment)),
      receivers_(std::move(receivers)),
      settings_(settings),
      widthMode_(widthMode),
      runMode_(runMode),
      fieldComponent_(fieldComponent),
      sourceGeometry_(sourceGeometry),
      receiverRangeDelta_(receivers_.rangeCount() >= 2U
                              ? receivers_.ranges()[1U] -
                                    receivers_.ranges()[0U]
                              : 0.0) {
  if (settings_.imageCount == 0U || settings_.imageCount > 3U) {
    throw ValidationError(
        "ray-centered Cerveny image count must lie in [1, 3]");
  }
  if (settings_.fixedImageNormals && fieldComponent_ != FieldComponent::Pressure) {
    throw ValidationError("fixed image normals require ray-centered pressure output");
  }
  if (settings_.beamWindow <= 0) {
    throw ValidationError("ray-centered Cerveny beam window must be positive");
  }
  switch (widthMode_) {
    case BeamWidthMode::SpaceFilling:
    case BeamWidthMode::MinimumWidth:
    case BeamWidthMode::Wkb:
      break;
    default:
      throw ValidationError("ray-centered beam-width mode is invalid");
  }
  switch (fieldComponent_) {
    case FieldComponent::Pressure:
    case FieldComponent::Vertical:
    case FieldComponent::Horizontal:
      break;
    default:
      throw ValidationError("ray-centered field component is invalid");
  }
  if (!isTransmissionLossMode(runMode_)) {
    throw ValidationError(
        "ray-centered Cerveny requires a transmission-loss run mode");
  }
  if (settings_.independentPoints) {
    if (receivers_.isIrregular() || receivers_.rangeCount() != 1U ||
        receivers_.depthCount() != 1U) {
      throw ValidationError("independent ray-centered Cerveny requires one rectilinear point");
    }
  } else {
    validateUniformReceiverRanges(receivers_, receiverRangeDelta_);
  }
}

std::optional<RayCenteredCervenyDiagnostic>
RayCenteredCervenyInfluence::accumulate(
    FrequencyWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    std::optional<RayCenteredCervenyDiagnosticRequest> diagnosticRequest)
    const {
  if (runMode_ != SimulationRunMode::Coherent) {
    throw ValidationError(
        "ray-centered complex pressure requires coherent TL mode");
  }
  return accumulateImpl(&workspace, nullptr, path, frequencyState, epsilon,
                        diagnosticRequest);
}

std::optional<RayCenteredCervenyDiagnostic>
RayCenteredCervenyInfluence::accumulateIntensity(
    IntensityWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    std::optional<RayCenteredCervenyDiagnosticRequest> diagnosticRequest)
    const {
  if (runMode_ != SimulationRunMode::Incoherent &&
      runMode_ != SimulationRunMode::SemiCoherent) {
    throw ValidationError(
        "ray-centered intensity requires incoherent or semi-coherent mode");
  }
  return accumulateImpl(nullptr, &workspace, path, frequencyState, epsilon,
                        diagnosticRequest);
}

std::optional<RayCenteredCervenyDiagnostic>
RayCenteredCervenyInfluence::accumulatePrevalidated(
    FrequencyWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState,
    std::complex<double> epsilon) const {
  if (runMode_ != SimulationRunMode::Coherent) {
    throw ValidationError(
        "ray-centered complex pressure requires coherent TL mode");
  }
  return accumulateImpl(&workspace, nullptr, path, frequencyState, epsilon,
                        std::nullopt, nullptr, nullptr, std::nullopt,
                        /*prevalidated=*/true);
}

std::optional<RayCenteredCervenyDiagnostic>
RayCenteredCervenyInfluence::accumulateIntensityPrevalidated(
    IntensityWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState,
    std::complex<double> epsilon) const {
  if (runMode_ != SimulationRunMode::Incoherent &&
      runMode_ != SimulationRunMode::SemiCoherent) {
    throw ValidationError(
        "ray-centered intensity requires incoherent or semi-coherent mode");
  }
  return accumulateImpl(nullptr, &workspace, path, frequencyState, epsilon,
                        std::nullopt, nullptr, nullptr, std::nullopt,
                        /*prevalidated=*/true);
}

std::optional<RayCenteredCervenyDiagnostic>
RayCenteredCervenyInfluence::accumulateImpl(
    FrequencyWorkspace* pressureWorkspace,
    IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    std::optional<RayCenteredCervenyDiagnosticRequest> diagnosticRequest,
    const RayCenteredCervenyPrepared* prepared,
    const IntensityContributionWeight* intensityWeight,
    std::optional<std::span<const std::size_t>> rightIndices,
    bool prevalidated) const {
  if (prevalidated) {
    validatePrevalidatedInput(pressureWorkspace, intensityWorkspace, path,
                              frequencyState, epsilon, receivers_, widthMode_);
  } else {
    validateAccumulateInput(pressureWorkspace, intensityWorkspace, path,
                            frequencyState, epsilon, receivers_, widthMode_,
                            diagnosticRequest, prepared != nullptr);
  }
  std::optional<RayCenteredCervenyDiagnostic> diagnostic;
  if (diagnosticRequest.has_value()) {
    diagnostic.emplace();
    diagnostic->receiverRangeIndex = diagnosticRequest->receiverRangeIndex;
    diagnostic->receiverDepthIndex = diagnosticRequest->receiverDepthIndex;
  }

  const std::size_t activePointCount = activePrefixOrDefault(frequencyState, path.points.size());
  const PrecomputedRayValues local = prepared == nullptr
      ? precomputeRayValues(path, epsilon, activePointCount, widthMode_)
      : PrecomputedRayValues{};
  const PrecomputedRayValues& ray = prepared != nullptr ? *prepared : local;
  const double angularFrequency =
      2.0 * std::numbers::pi * frequencyState.frequency;
  const double radiusMax =
      30.0 * path.points.front().soundSpeed / frequencyState.frequency;
  const double beamWindowSquared = static_cast<double>(settings_.beamWindow) *
                                   static_cast<double>(settings_.beamWindow);
  const double ratio = sourceGeometry_ == SourceGeometry::Line
                           ? 1.0
                           : std::sqrt(std::abs(std::cos(path.launchAngle)));
  const double epsilonMagnitude = std::abs(epsilon);
  // BELLHOP's whole-array range-component flips all share one sign. Retain
  // that sign privately across images and depths, including every skipped
  // step rule, without repeatedly copying or modifying the prepared normals.
  double imageRangeSign = 1.0;
  const bool skipZeroTaper = !diagnosticRequest.has_value() &&
                             intensityWeight == nullptr &&
                             std::isfinite(radiusMax) && radiusMax > 0.0;
  const std::vector<double>& receiverRanges = receivers_.ranges();
  const std::size_t receiverRangeCount = receiverRanges.size();
  const double rangeFront = receiverRanges.front();
  const double rangeUpperSkip =
      rangeFront + static_cast<double>(receiverRangeCount + 1U) * receiverRangeDelta_;
  const double twoRadiusMax = 2.0 * radiusMax;

  const auto runScalar = [&]<bool Binary32>() {
  // The receivers of step rightIndex of one image whose projections cross between the previous accepted step and
  // this one (the body of the legacy step loop after its gates).
  const auto evaluateReceivers = [&](std::size_t depthIndex, CervenyImageKind imageKind,
                                     std::size_t rightIndex, double normalOffset, double projectedRange,
                                     double previousProjectedRange, double previousNormalOffset,
                                     std::size_t previousReceiverIndex1Based, std::size_t upperReceiverIndex1Based,
                                     double stepHalfWidth, bool canPrune) {
    std::size_t firstReceiver =
        settings_.independentPoints ? 1U : previousReceiverIndex1Based + 1U;
    std::size_t lastReceiver =
        settings_.independentPoints ? 1U : upperReceiverIndex1Based;
    if (firstReceiver > lastReceiver) return;
    if (canPrune && firstReceiver < lastReceiver) {
      const std::size_t originalCount = lastReceiver - firstReceiver + 1U;
      pruneReceiverCrossingRange(firstReceiver, lastReceiver,
                                 receiverRanges.data(), rangeFront,
                                 receiverRangeDelta_, previousProjectedRange,
                                 projectedRange, previousNormalOffset,
                                 normalOffset, stepHalfWidth);
      const std::size_t remainingCount =
          firstReceiver <= lastReceiver ? (lastReceiver - firstReceiver + 1U) : 0U;
      if (auto* work = currentInfluenceWork()) {
        work->receiverVisits += originalCount - remainingCount;
      }
      if (firstReceiver > lastReceiver) return;
    }
    const std::complex<double> qLeft = ray.q[rightIndex - 1U];
    const std::complex<double> qRight = ray.q[rightIndex];
    if (qLeft == std::complex<double>{} || qRight == std::complex<double>{}) {
      if (auto* work = currentInfluenceWork()) {
        work->receiverVisits += lastReceiver - firstReceiver + 1U;
      }
      return;
    }
    const std::complex<double> dQ = qRight - qLeft;
    const std::complex<double> gammaLeft = ray.gamma[rightIndex - 1U];
    const std::complex<double> dGamma = ray.gamma[rightIndex] - gammaLeft;
    const double dRange = projectedRange - previousProjectedRange;
    const double dNormal = normalOffset - previousNormalOffset;
    const auto& rightPoint = path.points[rightIndex];
    const double soundSpeed = path.points[rightIndex - 1U].soundSpeed;
    const std::complex<double> leftTau =
        frequencyState.points[rightIndex - 1U].complexTravelTime;
    const std::complex<double> dTau =
        frequencyState.points[rightIndex].complexTravelTime - leftTau;
    const double rightAmplitude = frequencyState.points[rightIndex].amplitude;
    const double rightReflectionPhase =
        frequencyState.points[rightIndex].reflectionPhase;
    const int leftKmah = static_cast<int>(ray.kmah[rightIndex - 1U]);
    const double sqrtNumerator = soundSpeed * epsilonMagnitude;
    for (std::size_t receiverIndex1Based = firstReceiver;
         receiverIndex1Based <= lastReceiver; ++receiverIndex1Based) {
      recordInfluenceReceiverVisit();
      const std::size_t rangeIndex = receiverIndex1Based - 1U;
      const double weight =
          (receiverRanges[rangeIndex] - previousProjectedRange) / dRange;
      const std::complex<double> q = qLeft + weight * dQ;
      const std::complex<double> gamma = gammaLeft + weight * dGamma;
      const double normal = previousNormalOffset + weight * dNormal;
      const double normalSquared = normal * normal;
      if (!std::isfinite((weight + normal) +
                         ((q.real() + q.imag()) + (gamma.real() + gamma.imag()))))
          [[unlikely]] {
        validateRayCenteredInterpolated(weight, q, gamma, normal);
      }
      // Beyond the taper's zero radius the whole contribution is
      // multiplied by exactly 0 and adds nothing to the cell, so the
      // square root, exponentials and the rest are skipped. Only when
      // nothing observes the skipped evaluation (diagnostics, weights).
      if (skipZeroTaper &&
          cervenyHermiteTaperUnchecked(normal, radiusMax, twoRadiusMax) == 0.0) {
        continue;
      }
      if (gamma.imag() > 0.0 ||
          -0.5 * angularFrequency * gamma.imag() * normalSquared >=
              beamWindowSquared) {
        continue;
      }
      const std::complex<double> tau = leftTau + weight * dTau;
      std::complex<double> contribution =
          ratio * rightAmplitude *
          std::sqrt(sqrtNumerator / q) *
          negativeImaginaryExponential(
              angularFrequency * (tau + 0.5 * gamma * normalSquared) -
              rightReflectionPhase);
      const Vec2 slowness = rightPoint.slowness;
      if (fieldComponent_ != FieldComponent::Pressure) {
        const std::complex<double> normalDerivative =
            std::complex<double>{0.0, -1.0} * angularFrequency * gamma *
            normal * contribution;
        const std::complex<double> alongDerivative =
            std::complex<double>{0.0, -1.0} * angularFrequency /
            soundSpeed * contribution;
        if (fieldComponent_ == FieldComponent::Vertical) {
          // Fortran DOT_PRODUCT conjugates its first argument when it is
          // complex. Reflect that asymmetric legacy rule for V; the H
          // branch below is handwritten and is not conjugated in BELLHOP.
          contribution =
              soundSpeed * (std::conj(normalDerivative) * slowness.range +
                            std::conj(alongDerivative) * slowness.depth);
        } else {
          contribution = soundSpeed * (-normalDerivative * slowness.depth +
                                       alongDerivative * slowness.range);
        }
      }
      const int kmah = updateCervenyKmahUnchecked(qLeft, q, leftKmah, widthMode_);
      if (kmah < 0) {
        contribution = -contribution;
      }
      if (imageKind == CervenyImageKind::Surface) {
        contribution = -contribution;
      }
      if (!std::isfinite(contribution.real() + contribution.imag())) [[unlikely]] {
        requireFiniteComplex(contribution,
                             "ray-centered pressure contribution");
      }
      const double taper =
          cervenyHermiteTaper(normal, radiusMax, twoRadiusMax);
      double receiveAngle = 0.0;
      if (intensityWeight != nullptr) {
        const Vec2 centerSlowness = path.points[rightIndex - 1U].slowness +
            weight * (rightPoint.slowness - path.points[rightIndex - 1U].slowness);
        receiveAngle = std::atan2(centerSlowness.depth, centerSlowness.range);
      }
      double intensityIncrement = 0.0;
      if (pressureWorkspace != nullptr) {
        const std::complex<double> increment = taper * contribution;
        std::complex<double>& cell =
            pressureWorkspace->at(depthIndex, rangeIndex);
        const std::complex<double> updated =
            accumulateLegacyFixed<Binary32>(cell, increment);
        if (!isUpdatedPressureFiniteFast<Binary32>(updated)) [[unlikely]] {
          requireFiniteComplex(updated, "ray-centered accumulated pressure");
        }
        cell = updated;
      } else {
        const double magnitude = std::abs(contribution);
        const double power = magnitude * magnitude;
        intensityIncrement = applyIntensityContributionWeight(taper * power,
            intensityWeight, rightIndex - 1U, rightIndex, receiveAngle);
        intensityWorkspace->addFixed<Binary32>(depthIndex, rangeIndex,
                                               intensityIncrement);
      }

      if (diagnosticRequest.has_value() &&
          diagnosticRequest->receiverRangeIndex == rangeIndex &&
          diagnosticRequest->receiverDepthIndex == depthIndex) {
        ++diagnostic->evaluationCount;
        if (!diagnostic->evaluated) {
          diagnostic->evaluated = true;
          diagnostic->leftPointIndex = rightIndex - 1U;
          diagnostic->rightPointIndex = rightIndex;
          diagnostic->imageKind = imageKind;
          diagnostic->interpolationWeight = weight;
          diagnostic->normalOffset = normal;
          diagnostic->hermiteTaper = taper;
          diagnostic->kmahFinal = kmah;
          diagnostic->qInterpolated = q;
          diagnostic->gammaInterpolated = gamma;
          diagnostic->pressureContribution = contribution;
          diagnostic->intensityIncrement = intensityIncrement;
        }
      }
    }
  };
  const double surfaceDepth = environment_.seaSurface().depth();
  const double seabedDepth = environment_.seabed().depth();
  const double twoSurfaceDepth = 2.0 * surfaceDepth;
  const double twoSeabedDepth = 2.0 * seabedDepth;
  const auto imageDepthOf = [&](CervenyImageKind imageKind, double depth) {
    if (imageKind == CervenyImageKind::Surface) return twoSurfaceDepth - depth;
    if (imageKind == CervenyImageKind::Bottom) return twoSeabedDepth - depth;
    return depth;
  };

  if (rightIndices.has_value()) {
    // Listed steps of an independent point. The full walk below flips the shared range sign on every accepted step
    // of a non-true image (legacy normals), image after image, from +1: at the m-th accepted step of image i >= 1 it
    // is (-1)^((i - 1) * A + m), A the accepted steps of the active prefix. Each listed step is compared with the
    // nearest earlier accepted step, the state the walk carries into it; without one the walk never evaluates it.
    if (!settings_.independentPoints || receivers_.depthCount() != 1U)
      throw ValidationError("ray-centered Cerveny step lists require one independent point");
    if (ray.acceptedSteps.size() < activePointCount)
      throw ValidationError("ray-centered Cerveny step lists require prepared accepted-step counts");
    const std::size_t acceptedTotal = activePointCount == 0U ? 0U : ray.acceptedSteps[activePointCount - 1U];
    const double receiverDepth = receivers_.depths()[0U];
    const double receiverRange = receivers_.ranges().front();
    const auto signAt = [&](std::size_t imageIndex, std::size_t ordinal) {
      if (settings_.fixedImageNormals) return imageIndex == 0U ? 1.0 : -1.0;
      if (imageIndex == 0U) return 1.0;
      return ((imageIndex - 1U) * acceptedTotal + ordinal) % 2U == 0U ? 1.0 : -1.0;
    };
    const auto accepted = [&](std::size_t index) {
      return !(std::abs(ray.normal[index].depth) < std::numeric_limits<double>::epsilon());
    };
    for (std::size_t imageIndex = 0U; imageIndex < settings_.imageCount; ++imageIndex) {
      const CervenyImageKind imageKind =
          imageIndex == 0U ? CervenyImageKind::True
                           : (imageIndex == 1U ? CervenyImageKind::Surface : CervenyImageKind::Bottom);
      std::size_t last = 0U;
      for (const std::size_t rightIndex : *rightIndices) {
        if (rightIndex <= last && last != 0U)
          throw ValidationError("ray-centered Cerveny step list must be strictly ascending");
        last = rightIndex;
        if (rightIndex == 0U) continue;
        if (rightIndex >= activePointCount) break;
        recordInfluenceSegmentVisit();
        if (!accepted(rightIndex)) continue;
        std::size_t before = rightIndex - 1U;
        while (before > 0U && !accepted(before)) --before;
        if (before == 0U) continue;   // the first accepted step only sets the walk's previous state
        const std::size_t ordinal = ray.acceptedSteps[rightIndex];
        const auto& rightPoint = path.points[rightIndex];
        Vec2 endpointNormal = ray.normal[rightIndex];
        endpointNormal.range *= signAt(imageIndex, ordinal);
        const double normalOffset =
            (receiverDepth - imageDepthOf(imageKind, rightPoint.position.depth)) / endpointNormal.depth;
        const double projectedRange = rightPoint.position.range + normalOffset * endpointNormal.range;
        const std::size_t upperReceiverIndex1Based = projectedRange < receiverRange ? 0U : 1U;
        const auto& beforePoint = path.points[before];
        Vec2 beforeNormal = ray.normal[before];
        beforeNormal.range *= signAt(imageIndex, ordinal - 1U);
        const double previousNormalOffset =
            (receiverDepth - imageDepthOf(imageKind, beforePoint.position.depth)) / beforeNormal.depth;
        const double previousProjectedRange = beforePoint.position.range + previousNormalOffset * beforeNormal.range;
        const std::size_t previousReceiverIndex1Based = previousProjectedRange < receiverRange ? 0U : 1U;
        const bool duplicatePoint =
            std::abs(rightPoint.position.range - path.points[rightIndex - 1U].position.range) <
            1000.0 * floatingSpacing(rightPoint.position.range);
        if (previousReceiverIndex1Based >= upperReceiverIndex1Based || duplicatePoint) continue;
        evaluateReceivers(0U, imageKind, rightIndex, normalOffset, projectedRange,
                          previousProjectedRange, previousNormalOffset,
                          previousReceiverIndex1Based, upperReceiverIndex1Based,
                          std::numeric_limits<double>::infinity(), false);
      }
    }
    return;
  }

  // Prebuild compact accepted-step table once per ray across all depths & images.
  thread_local std::vector<RayCenteredCervenyAcceptedStep> scalarSteps;
  scalarSteps.clear();
  if (activePointCount > 1U) {
    scalarSteps.reserve(activePointCount - 1U);
  }
  bool boundedQGamma = true;
  for (std::size_t idx = 0U; idx < activePointCount; ++idx) {
    if (!isBoundedComplex(ray.q[idx]) || !isBoundedComplex(ray.gamma[idx])) [[unlikely]] {
      boundedQGamma = false;
      break;
    }
  }
  for (std::size_t rightIndex = 1U; rightIndex < activePointCount; ++rightIndex) {
    const Vec2 endpointNormal = ray.normal[rightIndex];
    if (std::abs(endpointNormal.depth) < std::numeric_limits<double>::epsilon()) {
      continue;
    }
    const auto& rightPoint = path.points[rightIndex];
    const bool duplicatePoint =
        std::abs(rightPoint.position.range -
                 path.points[rightIndex - 1U].position.range) <
        1000.0 * floatingSpacing(rightPoint.position.range);
    const double halfWidth = computeLaneStepHalfWidth(
        ray.q[rightIndex - 1U], ray.q[rightIndex], ray.gamma[rightIndex - 1U],
        ray.gamma[rightIndex], angularFrequency, radiusMax, beamWindowSquared);
    scalarSteps.push_back(RayCenteredCervenyAcceptedStep{
        .rightIndex = rightIndex,
        .posRange = rightPoint.position.range,
        .posDepth = rightPoint.position.depth,
        .normalRange = endpointNormal.range,
        .normalDepth = endpointNormal.depth,
        .maxEffectiveHalfWidth = halfWidth,
        .duplicatePoint = duplicatePoint});
  }
  const bool canPrune = !diagnosticRequest.has_value() &&
                        intensityWeight == nullptr &&
                        !settings_.independentPoints && boundedQGamma;
  if (auto* work = currentInfluenceWork()) {
    const std::size_t rawSteps = activePointCount > 1U ? activePointCount - 1U : 0U;
    work->segmentVisits += receivers_.depthCount() * settings_.imageCount * rawSteps;
  }

  const auto runImageWalk = [&]<CervenyImageKind Kind, bool Independent>(
                                std::size_t depthIndex, double receiverDepth) {
    std::size_t previousReceiverIndex1Based =
        std::numeric_limits<std::size_t>::max();
    double previousProjectedRange = 0.0;
    double previousNormalOffset = 0.0;
    const bool fixedNormals = settings_.fixedImageNormals;
    for (const RayCenteredCervenyAcceptedStep& step : scalarSteps) {
      if (fixedNormals) {
        imageRangeSign = (Kind == CervenyImageKind::True) ? 1.0 : -1.0;
      } else if constexpr (Kind != CervenyImageKind::True) {
        imageRangeSign = -imageRangeSign;
      }
      double imageDepth = step.posDepth;
      if constexpr (Kind == CervenyImageKind::Surface) {
        imageDepth = twoSurfaceDepth - step.posDepth;
      } else if constexpr (Kind == CervenyImageKind::Bottom) {
        imageDepth = twoSeabedDepth - step.posDepth;
      }
      const double normalOffset =
          (receiverDepth - imageDepth) / step.normalDepth;
      const double projectedRange =
          step.posRange + normalOffset * (step.normalRange * imageRangeSign);
      const std::size_t upperReceiverIndex1Based = [&] {
        if constexpr (Independent) {
          return projectedRange < rangeFront ? 0U : 1U;
        } else {
          return clampedReceiverIndex1BasedFast(projectedRange, rangeFront,
                                                rangeUpperSkip,
                                                receiverRangeCount,
                                                receiverRangeDelta_);
        }
      }();
      if (previousReceiverIndex1Based >= upperReceiverIndex1Based ||
          step.duplicatePoint) {
        previousProjectedRange = projectedRange;
        previousNormalOffset = normalOffset;
        previousReceiverIndex1Based = upperReceiverIndex1Based;
        continue;
      }
      evaluateReceivers(depthIndex, Kind, step.rightIndex, normalOffset,
                        projectedRange, previousProjectedRange,
                        previousNormalOffset, previousReceiverIndex1Based,
                        upperReceiverIndex1Based, step.maxEffectiveHalfWidth,
                        canPrune);
      previousProjectedRange = projectedRange;
      previousNormalOffset = normalOffset;
      previousReceiverIndex1Based = upperReceiverIndex1Based;
    }
  };

  for (std::size_t depthIndex = 0U; depthIndex < receivers_.depthCount();
       ++depthIndex) {
    const double receiverDepth = receivers_.depths()[depthIndex];
    if (settings_.independentPoints) {
      runImageWalk.template operator()<CervenyImageKind::True, true>(
          depthIndex, receiverDepth);
      if (settings_.imageCount >= 2U) {
        runImageWalk.template operator()<CervenyImageKind::Surface, true>(
            depthIndex, receiverDepth);
      }
      if (settings_.imageCount >= 3U) {
        runImageWalk.template operator()<CervenyImageKind::Bottom, true>(
            depthIndex, receiverDepth);
      }
    } else {
      runImageWalk.template operator()<CervenyImageKind::True, false>(
          depthIndex, receiverDepth);
      if (settings_.imageCount >= 2U) {
        runImageWalk.template operator()<CervenyImageKind::Surface, false>(
            depthIndex, receiverDepth);
      }
      if (settings_.imageCount >= 3U) {
        runImageWalk.template operator()<CervenyImageKind::Bottom, false>(
            depthIndex, receiverDepth);
      }
    }
  }
  };
  if (binary32Accumulation()) {
    runScalar.template operator()<true>();
  } else {
    runScalar.template operator()<false>();
  }
  return diagnostic;
}

void RayCenteredCervenyInfluence::setFusedDepthRows(std::size_t first,
                                                    std::size_t last) {
  fusedDepthRowBegin_ = first;
  fusedDepthRowEnd_ = last;
}

bool RayCenteredCervenyInfluence::accumulateFusedPrevalidated(
    FusedPressureWorkspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::span<const std::complex<double>> epsilons, std::size_t rangeBegin,
    std::size_t rangeEnd, CartesianCervenyStatistics* statistics,
    RayCenteredCervenyFusedScratch* suppliedScratch) const {
  if (settings_.independentPoints) {
    throw ValidationError("independent Cerveny points require scalar accumulation");
  }

  return accumulateFusedImpl<false>(workspace, frequencies, path,
                                    frequencyStates, epsilons, rangeBegin,
                                    rangeEnd, statistics, suppliedScratch);
}

bool RayCenteredCervenyInfluence::accumulateFusedIntensityPrevalidated(
    FusedIntensityWorkspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::span<const std::complex<double>> epsilons, std::size_t rangeBegin,
    std::size_t rangeEnd, CartesianCervenyStatistics* statistics,
    RayCenteredCervenyFusedScratch* suppliedScratch) const {
  if (settings_.independentPoints) {
    throw ValidationError("independent Cerveny points require scalar accumulation");
  }

  return accumulateFusedImpl<true>(workspace, frequencies, path,
                                   frequencyStates, epsilons, rangeBegin,
                                   rangeEnd, statistics, suppliedScratch);
}

void RayCenteredCervenyInfluence::prepareFusedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> frequencyStates,
    std::span<const std::complex<double>> epsilons,
    const FusedCervenyEpsilonInputs& epsilonInputs,
    RayCenteredCervenyFusedPreparation& result,
    bool rayInputsPrevalidated) const {
  result.isSharedReady = false;
  if (epsilonInputs.widthMode != widthMode_)
    throw ValidationError("ray-centered Cerveny shared preparation requires the kernel's width");
  if (rayInputsPrevalidated) {
    validateFusedProjectedRay(frequencies, path, frequencyStates, epsilons);
  }
  populateFusedRay(frequencies, path, frequencyStates, epsilons, result,
                   rayInputsPrevalidated);
  result.epsilonInputs = epsilonInputs;
  result.isSharedReady = true;
}

void RayCenteredCervenyInfluence::attachSharedFusedPreparation(
    RayCenteredCervenyFusedScratch& scratch, const FusedCervenyEpsilonInputs& epsilonInputs,
    const RayCenteredCervenyFusedPreparation* prepared) {
  if (prepared != nullptr && prepared->epsilonInputs != epsilonInputs)
    throw ValidationError("shared ray-centered Cerveny preparation does not match epsilon inputs");
  scratch.sharedPreparation = prepared;
}

void RayCenteredCervenyInfluence::setFusedRayPrevalidated(
    RayCenteredCervenyFusedScratch& scratch, bool prevalidated) noexcept {
  scratch.rayInputsPrevalidated = prevalidated;
}

void RayCenteredCervenyInfluence::validateFusedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> frequencyStates,
    std::span<const std::complex<double>> epsilons) const {
  const auto frequencyCount = frequencies.size();
  if (frequencyCount == 0U || frequencyCount != frequencyStates.size() ||
      frequencyCount != epsilons.size()) {
    throw ValidationError("fused ray-centered Cerveny ray lane dimensions are invalid");
  }
  validateFusedRayCenteredGeometry(path);
  for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
       ++frequencyIndex) {
    static_cast<void>(validateFusedRayCenteredInput(
        frequencies[frequencyIndex], path, frequencyStates[frequencyIndex],
        epsilons[frequencyIndex], widthMode_));
  }
}

void RayCenteredCervenyInfluence::validateFusedProjectedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> frequencyStates,
    std::span<const std::complex<double>> epsilons) const {
  const auto frequencyCount = frequencies.size();
  if (frequencyCount == 0U || frequencyCount != frequencyStates.size() ||
      frequencyCount != epsilons.size()) {
    throw ValidationError("fused ray-centered Cerveny ray lane dimensions are invalid");
  }
  if (path.points.size() < 2U) {
    throw ValidationError(
        "ray-centered Cerveny geometry and frequency-state point counts must "
        "match");
  }
  for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
       ++frequencyIndex) {
    const RayFrequencyState& state = frequencyStates[frequencyIndex];
    if (!frequencyStateMatches(state, path.points.size())) {
      throw ValidationError(
          "ray-centered Cerveny geometry and frequency-state point counts must "
          "match");
    }
    if (frequencies[frequencyIndex] != state.frequency) {
      throw ValidationError(
          "ray-centered Cerveny workspace and ray frequencies must match");
    }
    if (!state.points.front().active) {
      throw ValidationError(
          "ray-centered Cerveny source ray point must be active");
    }
    const std::complex<double> epsilon = epsilons[frequencyIndex];
    requireFiniteComplex(epsilon, "ray-centered Cerveny epsilon");
    if (widthMode_ == BeamWidthMode::Wkb && epsilon.imag() != 0.0) {
      throw ValidationError("ray-centered Cerveny WKB epsilon must be real");
    }
    if (widthMode_ != BeamWidthMode::Wkb &&
        (epsilon.real() != 0.0 || epsilon.imag() <= 0.0)) {
      throw ValidationError(
          "ray-centered Cerveny F/M epsilon must be positive imaginary");
    }
  }
}

void RayCenteredCervenyInfluence::populateFusedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> frequencyStates,
    std::span<const std::complex<double>> epsilons,
    RayCenteredCervenyFusedPreparation& result,
    bool skipValidation) const {
  const auto frequencyCount = frequencies.size();
  if (frequencyCount == 0U || frequencyCount != frequencyStates.size() ||
      frequencyCount != epsilons.size())
    throw ValidationError("fused ray-centered Cerveny ray lane dimensions are invalid");
  const auto resizeExact = [](auto& vec, std::size_t n) {
    if (n > vec.capacity()) vec.reserve(n);
    vec.resize(n);
  };
  auto& activePrefixPointCount = result.activePrefixPointCount;
  resizeExact(activePrefixPointCount, frequencyCount);
  if (skipValidation) {
    for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
         ++frequencyIndex) {
      const auto& pts = frequencyStates[frequencyIndex].points;
      if (pts.back().active) {
        activePrefixPointCount[frequencyIndex] = pts.size();
      } else {
        const auto firstInactive = std::partition_point(
            pts.begin(), pts.end(), [](const RayFrequencyPoint& p) { return p.active; });
        activePrefixPointCount[frequencyIndex] =
            static_cast<std::size_t>(firstInactive - pts.begin()) + 1U;
      }
    }
  } else {
    validateFusedRayCenteredGeometry(path);
    for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
         ++frequencyIndex) {
      activePrefixPointCount[frequencyIndex] = validateFusedRayCenteredInput(
          frequencies[frequencyIndex], path, frequencyStates[frequencyIndex],
          epsilons[frequencyIndex], widthMode_);
    }
  }

  // The checked per-lane prefix includes the first inactive point.
  auto& angularFrequency = result.angularFrequency;
  resizeExact(angularFrequency, frequencyCount);
  auto& radiusMax = result.radiusMax;
  resizeExact(radiusMax, frequencyCount);
  auto& epsilonMagnitude = result.epsilonMagnitude;
  resizeExact(epsilonMagnitude, frequencyCount);
  std::size_t unionPrefix = 0U;
  std::size_t minPrefix = std::numeric_limits<std::size_t>::max();
  for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
       ++frequencyIndex) {
    const std::size_t prefixPointCount = activePrefixPointCount[frequencyIndex];
    unionPrefix = std::max(unionPrefix, prefixPointCount);
    minPrefix = std::min(minPrefix, prefixPointCount);
    angularFrequency[frequencyIndex] =
        2.0 * std::numbers::pi * frequencyStates[frequencyIndex].frequency;
    radiusMax[frequencyIndex] = 30.0 * path.points.front().soundSpeed /
                                frequencyStates[frequencyIndex].frequency;
    epsilonMagnitude[frequencyIndex] = std::abs(epsilons[frequencyIndex]);
  }
  const std::size_t fusedValueCount = unionPrefix * frequencyCount;
  auto& ray = result.ray;
  ray.frequencyCount = frequencyCount;
  resizeExact(ray.q, fusedValueCount);
  resizeExact(ray.gamma, fusedValueCount);
  resizeExact(ray.kmah, fusedValueCount);
  // The normal depends only on the tangent c*slowness, never on epsilon, so
  // it is computed once over the UNION prefix (never per lane). Pre-filter
  // accepted steps (|normal.depth| >= eps) and duplicatePoint once per ray.
  auto& acceptedSteps = result.acceptedSteps;
  if (unionPrefix > acceptedSteps.capacity()) {
    acceptedSteps.reserve(unionPrefix);
  }
  acceptedSteps.clear();
  for (std::size_t pointIndex = 0U; pointIndex < unionPrefix; ++pointIndex) {
    recordInfluencePointVisit();
    const auto& point = path.points[pointIndex];
    const Vec2 tangent = point.soundSpeed * point.slowness;
    const Vec2 endpointNormal{.range = tangent.depth, .depth = -tangent.range};
    if (!isFinite(endpointNormal)) {
      throw ValidationError("ray-centered Cerveny normal must be finite");
    }
    if (pointIndex != 0U &&
        !(std::abs(endpointNormal.depth) <
          std::numeric_limits<double>::epsilon())) {
      const bool duplicatePoint =
          std::abs(point.position.range -
                   path.points[pointIndex - 1U].position.range) <
          1000.0 * floatingSpacing(point.position.range);
      acceptedSteps.push_back(RayCenteredCervenyAcceptedStep{
          .rightIndex = pointIndex,
          .posRange = point.position.range,
          .posDepth = point.position.depth,
          .normalRange = endpointNormal.range,
          .normalDepth = endpointNormal.depth,
          .maxEffectiveHalfWidth = -1.0,
          .duplicatePoint = duplicatePoint});
    }
  }
  bool boundedQGamma = true;
  for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
       ++frequencyIndex) {
    // Preserve the ascending-frequency, ascending-point evaluation sequence
    // and each lane's own prefix. Rectangular inactive tails are storage
    // only and are never read by the per-lane prefix gates.
    precomputeFusedRayCenteredValuesForFrequency(
        path, epsilons[frequencyIndex], activePrefixPointCount[frequencyIndex],
        widthMode_, frequencyIndex, ray, boundedQGamma);
  }

  const double beamWindowSquared = static_cast<double>(settings_.beamWindow) *
                                   static_cast<double>(settings_.beamWindow);
  auto& acceptedCountPerFreq = result.acceptedCountPerFreq;
  resizeExact(acceptedCountPerFreq, frequencyCount);
  const bool allSameActivePrefix = (minPrefix == unionPrefix);
  if (allSameActivePrefix) {
    std::fill(acceptedCountPerFreq.begin(), acceptedCountPerFreq.end(),
              acceptedSteps.size());
    for (RayCenteredCervenyAcceptedStep& step : acceptedSteps) {
      const std::size_t leftBase = (step.rightIndex - 1U) * frequencyCount;
      const std::size_t rightBase = step.rightIndex * frequencyCount;
      double stepHalf = -1.0;
      for (std::size_t f = 0U; f < frequencyCount; ++f) {
        const double laneHalf = computeLaneStepHalfWidth(
            ray.q[leftBase + f], ray.q[rightBase + f],
            ray.gamma[leftBase + f], ray.gamma[rightBase + f],
            angularFrequency[f], radiusMax[f], beamWindowSquared);
        if (laneHalf > stepHalf) {
          stepHalf = laneHalf;
        }
      }
      step.maxEffectiveHalfWidth = stepHalf;
    }
  } else {
    std::fill(acceptedCountPerFreq.begin(), acceptedCountPerFreq.end(), 0U);
    for (RayCenteredCervenyAcceptedStep& step : acceptedSteps) {
      const std::size_t leftBase = (step.rightIndex - 1U) * frequencyCount;
      const std::size_t rightBase = step.rightIndex * frequencyCount;
      double stepHalf = -1.0;
      for (std::size_t f = 0U; f < frequencyCount; ++f) {
        if (step.rightIndex < activePrefixPointCount[f]) {
          ++acceptedCountPerFreq[f];
          const double laneHalf = computeLaneStepHalfWidth(
              ray.q[leftBase + f], ray.q[rightBase + f],
              ray.gamma[leftBase + f], ray.gamma[rightBase + f],
              angularFrequency[f], radiusMax[f], beamWindowSquared);
          if (laneHalf > stepHalf) {
            stepHalf = laneHalf;
          }
        }
      }
      step.maxEffectiveHalfWidth = stepHalf;
    }
  }

  result.unionPrefix = unionPrefix;
  result.widthMode = widthMode_;
  result.beamWindow = settings_.beamWindow;
  result.allSameActivePrefix = allSameActivePrefix;
  result.boundedQGamma = boundedQGamma;
  result.bind(path, frequencies, frequencyStates);
}

// Fused ray-centered Cerveny kernel: one shared traversal for coherent and
// intensity runs with a per-lane payload branch at the store, matching
// accumulateImpl. Loop order is depth -> image -> step -> ascending receiver
// run; the step loop runs to the union of the per-frequency active prefixes and
// per-lane gates (prefix bound, window, masks) match single-frequency runs.
// Legacy BELLHOP initializes imageNormals once before the depth loop and
// negates its range component on accepted non-true-image steps persistently
// across depths and images; each frequency lane therefore carries its own
// normalSign state, reset per ray and flipped on the same accepted steps
// bounded by that lane's active prefix. The near-horizontal gate reads only the
// depth component of the normal and stays frequency-independent, while flip
// parity enters projectedRange via endpointNormal.range. Frequency-local
// quantities (q/gamma/kmah via epsilon, omega, radiusMax, window, taper,
// tau/reflectionPhase/amplitude, V-H factors) use the same expressions as the
// per-frequency kernel. The statistics pointer is unused because ray-centered
// Cerveny collects no influence counters.
template <bool IntensityPayload, typename Workspace>
bool RayCenteredCervenyInfluence::accumulateFusedImpl(
    Workspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::span<const std::complex<double>> epsilons, std::size_t rangeBegin,
    std::size_t rangeEnd, CartesianCervenyStatistics* statistics,
    RayCenteredCervenyFusedScratch* suppliedScratch) const {
  static_cast<void>(statistics);
  // Entry-kind validation mirrors the public per-frequency entries.
  if constexpr (IntensityPayload) {
    if (runMode_ != SimulationRunMode::Incoherent &&
        runMode_ != SimulationRunMode::SemiCoherent) {
      throw ValidationError(
          "ray-centered intensity requires incoherent or semi-coherent mode");
    }
  } else {
    if (runMode_ != SimulationRunMode::Coherent) {
      throw ValidationError(
          "ray-centered complex pressure requires coherent TL mode");
    }
  }
  RayCenteredCervenyFusedScratch localScratch;
  auto& scratch = suppliedScratch ? *suppliedScratch : localScratch;
  const std::size_t frequencyCount = frequencyStates.size();
  if (frequencyCount == 0U) {
    throw ValidationError(
        "fused ray-centered Cerveny influence requires at least one "
        "frequency");
  }
  if (workspace.frequencyCount() != frequencyCount ||
      frequencies.size() != frequencyCount ||
      (scratch.sharedPreparation == nullptr && epsilons.size() != frequencyCount)) {
    throw ValidationError(
        "fused ray-centered Cerveny influence requires workspace, frequency, "
        "frequency-state, and epsilon dimensions of equal size");
  }
  if (workspace.depthCount() != receivers_.depthCount() ||
      workspace.rangeCount() != receivers_.rangeCount()) {
    throw ValidationError(
        "fused ray-centered Cerveny workspace and receiver-grid sizes must "
        "match");
  }
  if (rangeBegin >= rangeEnd || rangeEnd > workspace.rangeCount()) {
    throw ValidationError(
        "fused ray-centered Cerveny range partition is invalid");
  }
  const auto* shared = scratch.sharedPreparation;
  if (shared != nullptr) {
    if (!shared->matches(path, frequencies, frequencyStates) ||
        shared->widthMode != widthMode_ ||
        shared->beamWindow != settings_.beamWindow ||
        shared->ray.frequencyCount != frequencyCount ||
        shared->activePrefixPointCount.size() != frequencyCount ||
        shared->acceptedCountPerFreq.size() != frequencyCount ||
        shared->angularFrequency.size() != frequencyCount ||
        shared->radiusMax.size() != frequencyCount ||
        shared->epsilonMagnitude.size() != frequencyCount ||
        shared->ray.q.size() != shared->unionPrefix * frequencyCount ||
        shared->ray.kmah.size() != shared->ray.q.size() ||
        shared->ray.gamma.size() != shared->ray.q.size())
      throw ValidationError("shared ray-centered Cerveny preparation does not match ray or kernel");
  } else {
    populateFusedRay(frequencies, path, frequencyStates, epsilons,
                     scratch.localPreparation, scratch.rayInputsPrevalidated);
  }
  const RayCenteredCervenyFusedPreparation& prepared =
      shared ? *shared : scratch.localPreparation;
  const std::size_t unionPrefix = prepared.unionPrefix;
  const auto& activePrefixPointCount = prepared.activePrefixPointCount;
  const auto& acceptedCountPerFreq = prepared.acceptedCountPerFreq;
  const auto& angularFrequency = prepared.angularFrequency;
  const auto& radiusMax = prepared.radiusMax;
  const auto& epsilonMagnitude = prepared.epsilonMagnitude;
  const auto& ray = prepared.ray;
  const auto& acceptedSteps = prepared.acceptedSteps;

  const double beamWindowSquared = static_cast<double>(settings_.beamWindow) *
                                   static_cast<double>(settings_.beamWindow);
  const double ratio = sourceGeometry_ == SourceGeometry::Line
                           ? 1.0
                           : std::sqrt(std::abs(std::cos(path.launchAngle)));
  const std::vector<double>& receiverRanges = receivers_.ranges();
  const std::size_t receiverRangeCount = receiverRanges.size();
  const double rangeFront = receiverRanges.front();
  const double rangeUpperSkip =
      rangeFront + static_cast<double>(receiverRangeCount + 1U) * receiverRangeDelta_;
  const double twoSurfaceDepth = 2.0 * environment_.seaSurface().depth();
  const double twoSeabedDepth = 2.0 * environment_.seabed().depth();

  // Depth rows [depthRowBegin, depthRowEnd) of this call (setFusedDepthRows).
  const std::size_t depthRowBegin =
      std::min(fusedDepthRowBegin_, receivers_.depthCount());
  const std::size_t depthRowEnd =
      std::min(fusedDepthRowEnd_, receivers_.depthCount());
  if (auto* work = currentInfluenceWork()) {
    const std::size_t rawSteps = unionPrefix > 1U ? unionPrefix - 1U : 0U;
    work->segmentVisits +=
        (depthRowEnd - depthRowBegin) * settings_.imageCount * rawSteps;
  }

  const auto runFused = [&]<bool Binary32>() {
  const auto accumulateSingleLaneReceiver =
      [&](std::size_t depthIndex, std::size_t rangeIndex,
          CervenyImageKind imageKind, std::size_t rightIndex,
          std::size_t frequencyIndex, double weight,
          double normalOffsetInterpolated, double normalSquared,
          std::size_t leftFlatIndex, std::size_t rightFlatIndex,
          double soundSpeed, Vec2 slowness, bool safeInterpolation)
          __attribute__((always_inline)) {
        const double rMax = radiusMax[frequencyIndex];
        const double twoRMax = 2.0 * rMax;
        const double omega = angularFrequency[frequencyIndex];
        if (safeInterpolation) {
          if (std::isfinite(rMax) && rMax > 0.0 &&
              std::abs(normalOffsetInterpolated) >= twoRMax) {
            return;
          }
          const std::complex<double> gammaLeft = ray.gamma[leftFlatIndex];
          const std::complex<double> gammaRight = ray.gamma[rightFlatIndex];
          const double gammaIm =
              gammaLeft.imag() + weight * (gammaRight.imag() - gammaLeft.imag());
          if (gammaIm > 0.0 ||
              -0.5 * omega * gammaIm * normalSquared >= beamWindowSquared) {
            return;
          }
          const std::complex<double> qLeft = ray.q[leftFlatIndex];
          const std::complex<double> qRight = ray.q[rightFlatIndex];
          if (qLeft == std::complex<double>{} ||
              qRight == std::complex<double>{}) {
            return;
          }
          const std::complex<double> q = qLeft + weight * (qRight - qLeft);
          const double gammaRe =
              gammaLeft.real() + weight * (gammaRight.real() - gammaLeft.real());
          const std::complex<double> gamma{gammaRe, gammaIm};
          const auto& freqPoints = frequencyStates[frequencyIndex].points;
          const std::complex<double> tau =
              freqPoints[rightIndex - 1U].complexTravelTime +
              weight * (freqPoints[rightIndex].complexTravelTime -
                        freqPoints[rightIndex - 1U].complexTravelTime);
          std::complex<double> contribution =
              ratio * freqPoints[rightIndex].amplitude *
              std::sqrt(soundSpeed * epsilonMagnitude[frequencyIndex] / q) *
              negativeImaginaryExponential(
                  omega * (tau + 0.5 * gamma * normalSquared) -
                  freqPoints[rightIndex].reflectionPhase);
          if (fieldComponent_ != FieldComponent::Pressure) {
            const std::complex<double> normalDerivative =
                std::complex<double>{0.0, -1.0} * omega * gamma *
                normalOffsetInterpolated * contribution;
            const std::complex<double> alongDerivative =
                std::complex<double>{0.0, -1.0} * omega / soundSpeed *
                contribution;
            if (fieldComponent_ == FieldComponent::Vertical) {
              contribution =
                  soundSpeed * (std::conj(normalDerivative) * slowness.range +
                                std::conj(alongDerivative) * slowness.depth);
            } else {
              contribution =
                  soundSpeed * (-normalDerivative * slowness.depth +
                                alongDerivative * slowness.range);
            }
          }
          const int kmah = updateCervenyKmahUnchecked(
              qLeft, q, static_cast<int>(ray.kmah[leftFlatIndex]), widthMode_);
          if (kmah < 0) {
            contribution = -contribution;
          }
          if (imageKind == CervenyImageKind::Surface) {
            contribution = -contribution;
          }
          if (!std::isfinite(contribution.real() + contribution.imag()))
              [[unlikely]] {
            requireFiniteComplex(contribution,
                                 "ray-centered pressure contribution");
          }
          const double taper =
              cervenyHermiteTaper(normalOffsetInterpolated, rMax, twoRMax);
          if constexpr (IntensityPayload) {
            const double magnitude = std::abs(contribution);
            const double power = magnitude * magnitude;
            const double intensityIncrement = taper * power;
            if (!std::isfinite(intensityIncrement) || intensityIncrement < 0.0)
                [[unlikely]] {
              throwIntensityContributionInvalid();
            }
            double& intensityValue =
                workspace.cell(rangeIndex, depthIndex)[frequencyIndex];
            const double updatedIntensity = accumulateLegacyFixed<Binary32>(
                intensityValue, intensityIncrement);
            if (!std::isfinite(updatedIntensity)) [[unlikely]] {
              throwAccumulatedIntensityNotFinite();
            }
            intensityValue = updatedIntensity;
          } else {
            const std::complex<double> increment = taper * contribution;
            std::complex<double>& pressureValue =
                workspace.cell(rangeIndex, depthIndex)[frequencyIndex];
            const std::complex<double> updatedPressure =
                accumulateLegacyFixed<Binary32>(pressureValue, increment);
            if (!isUpdatedPressureFiniteFast<Binary32>(updatedPressure))
                [[unlikely]] {
              requireFiniteComplex(updatedPressure,
                                   "ray-centered accumulated pressure");
            }
            pressureValue = updatedPressure;
          }
          return;
        }
        const std::complex<double> qLeft = ray.q[leftFlatIndex];
        const std::complex<double> qRight = ray.q[rightFlatIndex];
        if (qLeft == std::complex<double>{} ||
            qRight == std::complex<double>{}) {
          return;
        }
        const std::complex<double> q = qLeft + weight * (qRight - qLeft);
        const std::complex<double> gammaLeft = ray.gamma[leftFlatIndex];
        const std::complex<double> gamma =
            gammaLeft + weight * (ray.gamma[rightFlatIndex] - gammaLeft);
        if (!std::isfinite((weight + normalOffsetInterpolated) +
                           ((q.real() + q.imag()) +
                            (gamma.real() + gamma.imag())))) [[unlikely]] {
          validateRayCenteredInterpolated(weight, q, gamma,
                                          normalOffsetInterpolated);
        }
        if (std::isfinite(rMax) && rMax > 0.0 &&
            cervenyHermiteTaperUnchecked(normalOffsetInterpolated, rMax,
                                         twoRMax) == 0.0) {
          return;
        }
        if (gamma.imag() > 0.0 ||
            -0.5 * omega * gamma.imag() * normalSquared >= beamWindowSquared) {
          return;
        }
        const auto& freqPoints = frequencyStates[frequencyIndex].points;
        const std::complex<double> tau =
            freqPoints[rightIndex - 1U].complexTravelTime +
            weight * (freqPoints[rightIndex].complexTravelTime -
                      freqPoints[rightIndex - 1U].complexTravelTime);
        std::complex<double> contribution =
            ratio * freqPoints[rightIndex].amplitude *
            std::sqrt(soundSpeed * epsilonMagnitude[frequencyIndex] / q) *
            negativeImaginaryExponential(
                omega * (tau + 0.5 * gamma * normalSquared) -
                freqPoints[rightIndex].reflectionPhase);
        if (fieldComponent_ != FieldComponent::Pressure) {
          const std::complex<double> normalDerivative =
              std::complex<double>{0.0, -1.0} * omega * gamma *
              normalOffsetInterpolated * contribution;
          const std::complex<double> alongDerivative =
              std::complex<double>{0.0, -1.0} * omega / soundSpeed *
              contribution;
          if (fieldComponent_ == FieldComponent::Vertical) {
            contribution =
                soundSpeed * (std::conj(normalDerivative) * slowness.range +
                              std::conj(alongDerivative) * slowness.depth);
          } else {
            contribution =
                soundSpeed * (-normalDerivative * slowness.depth +
                              alongDerivative * slowness.range);
          }
        }
        const int kmah = updateCervenyKmahUnchecked(
            qLeft, q, static_cast<int>(ray.kmah[leftFlatIndex]), widthMode_);
        if (kmah < 0) {
          contribution = -contribution;
        }
        if (imageKind == CervenyImageKind::Surface) {
          contribution = -contribution;
        }
        if (!std::isfinite(contribution.real() + contribution.imag()))
            [[unlikely]] {
          requireFiniteComplex(contribution,
                               "ray-centered pressure contribution");
        }
        const double taper =
            cervenyHermiteTaper(normalOffsetInterpolated, rMax, twoRMax);
        if constexpr (IntensityPayload) {
          const double magnitude = std::abs(contribution);
          const double power = magnitude * magnitude;
          const double intensityIncrement = taper * power;
          if (!std::isfinite(intensityIncrement) || intensityIncrement < 0.0)
              [[unlikely]] {
            throwIntensityContributionInvalid();
          }
          double& intensityValue =
              workspace.cell(rangeIndex, depthIndex)[frequencyIndex];
          const double updatedIntensity =
              accumulateLegacyFixed<Binary32>(intensityValue, intensityIncrement);
          if (!std::isfinite(updatedIntensity)) [[unlikely]] {
            throwAccumulatedIntensityNotFinite();
          }
          intensityValue = updatedIntensity;
        } else {
          const std::complex<double> increment = taper * contribution;
          std::complex<double>& pressureValue =
              workspace.cell(rangeIndex, depthIndex)[frequencyIndex];
          const std::complex<double> updatedPressure =
              accumulateLegacyFixed<Binary32>(pressureValue, increment);
          if (!isUpdatedPressureFiniteFast<Binary32>(updatedPressure))
              [[unlikely]] {
            requireFiniteComplex(updatedPressure,
                                 "ray-centered accumulated pressure");
          }
          pressureValue = updatedPressure;
        }
      };

  // Uniform-prefix fast path: all frequency lanes share identical active
  // prefix, normalSign, projectedRange, crossing bounds, and weights.
  if (prepared.allSameActivePrefix) {
    double scalarSign = 1.0;
    if (depthRowBegin != 0U && !settings_.fixedImageNormals &&
        settings_.imageCount > 1U) {
      const std::size_t flipsPerRow =
          (settings_.imageCount - 1U) * acceptedSteps.size();
      if ((depthRowBegin % 2U == 1U) && (flipsPerRow % 2U == 1U)) {
        scalarSign = -1.0;
      }
    }
    const bool fixedNormals = settings_.fixedImageNormals;
    const bool bounded = prepared.boundedQGamma;

    const auto runUniformImage = [&]<CervenyImageKind Kind>(
                                     std::size_t depthIndex,
                                     double receiverDepth) {
      std::size_t prevReceiverIdx = std::numeric_limits<std::size_t>::max();
      double prevProjRange = 0.0;
      double prevNormalOffset = 0.0;
      for (const RayCenteredCervenyAcceptedStep& step : acceptedSteps) {
        if (fixedNormals) {
          scalarSign = (Kind == CervenyImageKind::True) ? 1.0 : -1.0;
        } else if constexpr (Kind != CervenyImageKind::True) {
          scalarSign = -scalarSign;
        }
        double imageDepth = step.posDepth;
        if constexpr (Kind == CervenyImageKind::Surface) {
          imageDepth = twoSurfaceDepth - step.posDepth;
        } else if constexpr (Kind == CervenyImageKind::Bottom) {
          imageDepth = twoSeabedDepth - step.posDepth;
        }
        const double normalOffset =
            (receiverDepth - imageDepth) / step.normalDepth;
        const double projectedRange =
            step.posRange + normalOffset * (scalarSign * step.normalRange);
        const std::size_t upperIdx = clampedReceiverIndex1BasedFast(
            projectedRange, rangeFront, rangeUpperSkip, receiverRangeCount,
            receiverRangeDelta_);
        if (prevReceiverIdx >= upperIdx || step.duplicatePoint) {
          prevProjRange = projectedRange;
          prevNormalOffset = normalOffset;
          prevReceiverIdx = upperIdx;
          continue;
        }
        std::size_t firstIdx = std::max(prevReceiverIdx + 1U, rangeBegin + 1U);
        std::size_t lastIdx = std::min(upperIdx, rangeEnd);
        if (firstIdx <= lastIdx) {
          if (bounded && firstIdx < lastIdx) {
            const std::size_t origCount = lastIdx - firstIdx + 1U;
            pruneReceiverCrossingRange(firstIdx, lastIdx, receiverRanges.data(),
                                       rangeFront, receiverRangeDelta_,
                                       prevProjRange, projectedRange,
                                       prevNormalOffset, normalOffset,
                                       step.maxEffectiveHalfWidth);
            const std::size_t remCount =
                firstIdx <= lastIdx ? (lastIdx - firstIdx + 1U) : 0U;
            if (auto* work = currentInfluenceWork()) {
              work->receiverVisits += (origCount - remCount) * frequencyCount;
            }
          }
          if (firstIdx <= lastIdx) {
            const std::size_t rightIndex = step.rightIndex;
            const std::size_t leftBase = (rightIndex - 1U) * frequencyCount;
            const std::size_t rightBase = rightIndex * frequencyCount;
            const double dRange = projectedRange - prevProjRange;
            const double dNormal = normalOffset - prevNormalOffset;
            const double soundSpeed = path.points[rightIndex - 1U].soundSpeed;
            const Vec2 slowness = path.points[rightIndex].slowness;
            const double stepHalf = step.maxEffectiveHalfWidth;
            for (std::size_t receiverIdx1 = firstIdx; receiverIdx1 <= lastIdx;
                 ++receiverIdx1) {
              const std::size_t rangeIndex = receiverIdx1 - 1U;
              const double weight =
                  (receiverRanges[rangeIndex] - prevProjRange) / dRange;
              const double normalInterp = prevNormalOffset + weight * dNormal;
              const bool safeInterp = bounded && std::isfinite(weight) &&
                                      std::isfinite(normalInterp) &&
                                      weight >= 0.0 && weight <= 1.0;
              if (safeInterp &&
                  (stepHalf < 0.0 || std::abs(normalInterp) > stepHalf)) {
                if (auto* work = currentInfluenceWork()) {
                  work->receiverVisits += frequencyCount;
                }
                continue;
              }
              const double normalSquared = normalInterp * normalInterp;
              for (std::size_t f = 0U; f < frequencyCount; ++f) {
                recordInfluenceReceiverVisit();
                accumulateSingleLaneReceiver(
                    depthIndex, rangeIndex, Kind, rightIndex, f, weight,
                    normalInterp, normalSquared, leftBase + f, rightBase + f,
                    soundSpeed, slowness, safeInterp);
              }
            }
          }
        }
        prevProjRange = projectedRange;
        prevNormalOffset = normalOffset;
        prevReceiverIdx = upperIdx;
      }
    };

    for (std::size_t depthIndex = depthRowBegin; depthIndex < depthRowEnd;
         ++depthIndex) {
      const double receiverDepth = receivers_.depths()[depthIndex];
      runUniformImage.template operator()<CervenyImageKind::True>(
          depthIndex, receiverDepth);
      if (settings_.imageCount >= 2U) {
        runUniformImage.template operator()<CervenyImageKind::Surface>(
            depthIndex, receiverDepth);
      }
      if (settings_.imageCount >= 3U) {
        runUniformImage.template operator()<CervenyImageKind::Bottom>(
            depthIndex, receiverDepth);
      }
    }
    return;
  }

  // Divergent per-frequency active prefixes: keep per-lane flip sign and
  // anchors, still hoisting acceptedSteps, normalOffset, and sign projections.
  auto& normalSign = scratch.normalSign;
  normalSign.assign(frequencyCount, 1.0);
  auto& previousReceiverIndex1Based = scratch.previousReceiverIndex1Based;
  previousReceiverIndex1Based.resize(frequencyCount);
  auto& previousProjectedRange = scratch.previousProjectedRange;
  previousProjectedRange.resize(frequencyCount);
  auto& previousNormalOffset = scratch.previousNormalOffset;
  previousNormalOffset.resize(frequencyCount);

  if (depthRowBegin != 0U && !settings_.fixedImageNormals &&
      settings_.imageCount > 1U) {
    for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
         ++frequencyIndex) {
      const std::size_t flipsPerRow =
          (settings_.imageCount - 1U) * acceptedCountPerFreq[frequencyIndex];
      if ((depthRowBegin % 2U == 1U) && (flipsPerRow % 2U == 1U)) {
        normalSign[frequencyIndex] = -1.0;
      }
    }
  }

  const bool bounded = prepared.boundedQGamma;
  for (std::size_t depthIndex = depthRowBegin; depthIndex < depthRowEnd;
       ++depthIndex) {
    const double receiverDepth = receivers_.depths()[depthIndex];
    for (std::size_t imageIndex = 0U; imageIndex < settings_.imageCount;
         ++imageIndex) {
      const CervenyImageKind imageKind =
          imageIndex == 0U ? CervenyImageKind::True
                           : (imageIndex == 1U ? CervenyImageKind::Surface
                                               : CervenyImageKind::Bottom);
      for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
           ++frequencyIndex) {
        previousReceiverIndex1Based[frequencyIndex] =
            std::numeric_limits<std::size_t>::max();
        previousProjectedRange[frequencyIndex] = 0.0;
        previousNormalOffset[frequencyIndex] = 0.0;
      }

      for (const RayCenteredCervenyAcceptedStep& step : acceptedSteps) {
        const std::size_t rightIndex = step.rightIndex;
        if (settings_.fixedImageNormals) {
          std::fill(normalSign.begin(), normalSign.end(),
                    imageIndex == 0U ? 1.0 : -1.0);
        } else if (imageIndex != 0U) {
          for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
               ++frequencyIndex) {
            if (rightIndex < activePrefixPointCount[frequencyIndex]) {
              normalSign[frequencyIndex] = -normalSign[frequencyIndex];
            }
          }
        }
        double imageDepth = step.posDepth;
        if (imageKind == CervenyImageKind::Surface) {
          imageDepth = twoSurfaceDepth - imageDepth;
        } else if (imageKind == CervenyImageKind::Bottom) {
          imageDepth = twoSeabedDepth - imageDepth;
        }
        const double normalOffset =
            (receiverDepth - imageDepth) / step.normalDepth;
        bool hasPos = false;
        bool hasNeg = false;
        double projPos = 0.0;
        double projNeg = 0.0;
        std::size_t upperPos = 1U;
        std::size_t upperNeg = 1U;
        const double soundSpeed = path.points[rightIndex - 1U].soundSpeed;
        const Vec2 slowness = path.points[rightIndex].slowness;
        const std::size_t leftBase = (rightIndex - 1U) * frequencyCount;
        const std::size_t rightBase = rightIndex * frequencyCount;

        for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
             ++frequencyIndex) {
          if (rightIndex >= activePrefixPointCount[frequencyIndex]) {
            continue;
          }
          double projectedRange = 0.0;
          std::size_t upperReceiverIndex1Based = 1U;
          if (normalSign[frequencyIndex] > 0.0) {
            if (!hasPos) {
              projPos = step.posRange + normalOffset * step.normalRange;
              upperPos = clampedReceiverIndex1BasedFast(
                  projPos, rangeFront, rangeUpperSkip, receiverRangeCount,
                  receiverRangeDelta_);
              hasPos = true;
            }
            projectedRange = projPos;
            upperReceiverIndex1Based = upperPos;
          } else {
            if (!hasNeg) {
              projNeg = step.posRange + normalOffset * (-step.normalRange);
              upperNeg = clampedReceiverIndex1BasedFast(
                  projNeg, rangeFront, rangeUpperSkip, receiverRangeCount,
                  receiverRangeDelta_);
              hasNeg = true;
            }
            projectedRange = projNeg;
            upperReceiverIndex1Based = upperNeg;
          }
          if (previousReceiverIndex1Based[frequencyIndex] >=
                  upperReceiverIndex1Based ||
              step.duplicatePoint) {
            previousProjectedRange[frequencyIndex] = projectedRange;
            previousNormalOffset[frequencyIndex] = normalOffset;
            previousReceiverIndex1Based[frequencyIndex] =
                upperReceiverIndex1Based;
            continue;
          }
          std::size_t firstReceiverIndex1Based =
              std::max(previousReceiverIndex1Based[frequencyIndex] + 1U,
                       rangeBegin + 1U);
          std::size_t lastReceiverIndex1Based =
              std::min(upperReceiverIndex1Based, rangeEnd);
          if (firstReceiverIndex1Based <= lastReceiverIndex1Based) {
            const double prevProj = previousProjectedRange[frequencyIndex];
            const double prevNorm = previousNormalOffset[frequencyIndex];
            if (bounded && firstReceiverIndex1Based < lastReceiverIndex1Based) {
              const std::size_t origCount =
                  lastReceiverIndex1Based - firstReceiverIndex1Based + 1U;
              pruneReceiverCrossingRange(
                  firstReceiverIndex1Based, lastReceiverIndex1Based,
                  receiverRanges.data(), rangeFront, receiverRangeDelta_,
                  prevProj, projectedRange, prevNorm, normalOffset,
                  step.maxEffectiveHalfWidth);
              const std::size_t remCount =
                  firstReceiverIndex1Based <= lastReceiverIndex1Based
                      ? (lastReceiverIndex1Based - firstReceiverIndex1Based + 1U)
                      : 0U;
              if (auto* work = currentInfluenceWork()) {
                work->receiverVisits += origCount - remCount;
              }
            }
            const double dRange = projectedRange - prevProj;
            const double dNormal = normalOffset - prevNorm;
            const std::size_t leftFlatIndex = leftBase + frequencyIndex;
            const std::size_t rightFlatIndex = rightBase + frequencyIndex;
            for (std::size_t receiverIndex1Based = firstReceiverIndex1Based;
                 receiverIndex1Based <= lastReceiverIndex1Based;
                 ++receiverIndex1Based) {
              recordInfluenceReceiverVisit();
              const std::size_t rangeIndex = receiverIndex1Based - 1U;
              const double weight =
                  (receiverRanges[rangeIndex] - prevProj) / dRange;
              const double normalOffsetInterpolated =
                  prevNorm + weight * dNormal;
              const bool safeInterp =
                  bounded && std::isfinite(weight) &&
                  std::isfinite(normalOffsetInterpolated) && weight >= 0.0 &&
                  weight <= 1.0;
              const double normalSquared =
                  normalOffsetInterpolated * normalOffsetInterpolated;
              accumulateSingleLaneReceiver(
                  depthIndex, rangeIndex, imageKind, rightIndex, frequencyIndex,
                  weight, normalOffsetInterpolated, normalSquared,
                  leftFlatIndex, rightFlatIndex, soundSpeed, slowness,
                  safeInterp);
            }
          }
          previousProjectedRange[frequencyIndex] = projectedRange;
          previousNormalOffset[frequencyIndex] = normalOffset;
          previousReceiverIndex1Based[frequencyIndex] =
              upperReceiverIndex1Based;
        }
      }
    }
  }
  };
  if (binary32Accumulation()) {
    runFused.template operator()<true>();
  } else {
    runFused.template operator()<false>();
  }
  return true;
}

RayCenteredCervenyPrepared RayCenteredCervenyInfluence::prepare(
    const RayGeometryView& path, std::complex<double> epsilon,
    std::size_t pointCount) const {
  if (pointCount > path.points.size()) {
    throw ValidationError("Cerveny preparation exceeds available geometry");
  }
  return precomputeRayValues(path, epsilon, pointCount, widthMode_);
}

void RayCenteredCervenyInfluence::resumePrepared(
    const RayGeometryView& path, std::complex<double> epsilon,
    std::size_t pointCount, RayCenteredCervenyPrepared& prepared) const {
  if (!prepared.geometry.sameStorage(path.points) ||
      prepared.geometry.size() != path.points.size() ||
      prepared.epsilon != epsilon || prepared.widthMode != widthMode_ ||
      prepared.kmahOnly ||
      pointCount > path.points.size() || prepared.q.size() > path.points.size() ||
      prepared.normal.size() != prepared.q.size() ||
      prepared.gamma.size() != prepared.q.size() ||
      prepared.kmah.size() != prepared.q.size() ||
      prepared.acceptedSteps.size() != prepared.q.size()) {
    throw ValidationError("Cerveny resume requires the original geometry, epsilon, width and consistent prefix");
  }
  if (pointCount <= prepared.q.size()) return;
  appendRayValues(path, epsilon, pointCount, widthMode_, prepared);
}

RayCenteredCervenyPrepared RayCenteredCervenyInfluence::prepareKmah(
    const RayGeometryView& path, std::complex<double> epsilon,
    std::size_t pointCount) const {
  if (pointCount > path.points.size()) {
    throw ValidationError("Cerveny preparation exceeds available geometry");
  }
  RayCenteredCervenyPrepared values;
  values.geometry = path.points;
  values.epsilon = epsilon;
  values.widthMode = widthMode_;
  values.kmahOnly = true;
  appendKmahValues(path, epsilon, pointCount, widthMode_, values);
  return values;
}

void RayCenteredCervenyInfluence::resumePreparedKmah(
    const RayGeometryView& path, std::complex<double> epsilon,
    std::size_t pointCount, RayCenteredCervenyPrepared& prepared) const {
  if (!prepared.geometry.sameStorage(path.points) ||
      prepared.geometry.size() != path.points.size() ||
      prepared.epsilon != epsilon || prepared.widthMode != widthMode_ ||
      !prepared.kmahOnly ||
      pointCount > path.points.size() || prepared.kmah.size() > path.points.size()) {
    throw ValidationError("Cerveny resume requires the original geometry, epsilon, width and consistent prefix");
  }
  if (pointCount <= prepared.kmah.size()) return;
  appendKmahValues(path, epsilon, pointCount, widthMode_, prepared);
}

void RayCenteredCervenyInfluence::computeRayGeometry(
    const RayGeometryView& path, std::size_t pointCount,
    RayCenteredCervenyRayGeometry& geometry) {
  if (pointCount > path.points.size()) {
    throw ValidationError("Cerveny preparation exceeds available geometry");
  }
  if (pointCount >
      static_cast<std::size_t>(RayCenteredCervenyRayGeometry::kPrevAcceptedMask)) {
    throw ValidationError("Cerveny ray geometry exceeds 31-bit point index range");
  }
  const std::size_t start = geometry.acceptedSteps.size();
  if (geometry.prevAcceptedAndDup.size() != start) {
    throw ValidationError("Cerveny shared ray geometry arrays are out of sync");
  }
  if (pointCount <= start) return;
  geometry.acceptedSteps.reserve(pointCount);
  geometry.prevAcceptedAndDup.reserve(pointCount);
  std::uint32_t running = start == 0U ? 0U : geometry.acceptedSteps.back();
  std::uint32_t lastAccepted = 0U;
  if (start > 1U && running > 0U) {
    std::size_t k = start - 1U;
    while (k > 0U && geometry.acceptedSteps[k] == geometry.acceptedSteps[k - 1U]) {
      --k;
    }
    lastAccepted = static_cast<std::uint32_t>(k);
  }
  for (std::size_t index = start; index < pointCount; ++index) {
    recordInfluencePointVisit();
    const auto& point = path.points[index];
    const Vec2 tangent = point.soundSpeed * point.slowness;
    const Vec2 normal{.range = tangent.depth, .depth = -tangent.range};
    if (!isFinite(normal)) {
      throw ValidationError("ray-centered Cerveny normal must be finite");
    }
    const bool accepted =
        index != 0U && !(std::abs(normal.depth) < std::numeric_limits<double>::epsilon());
    const bool dup =
        index != 0U &&
        std::abs(point.position.range - path.points[index - 1U].position.range) <
            1000.0 * floatingSpacing(point.position.range);
    running += accepted ? 1U : 0U;
    geometry.acceptedSteps.push_back(running);
    geometry.prevAcceptedAndDup.push_back(
        lastAccepted | (dup ? RayCenteredCervenyRayGeometry::kDuplicateRangeFlag : 0U));
    if (accepted) {
      lastAccepted = static_cast<std::uint32_t>(index);
    }
  }
}

void RayCenteredCervenyInfluence::validatePreparedRay(
    const RayGeometryView& path, const RayFrequencyState& frequencyState,
    std::size_t frequencyPointOffset, std::size_t activePrefixPointCount,
    std::complex<double> epsilon, const RayCenteredCervenyPrepared& prepared,
    const RayCenteredCervenyRayGeometry* rayGeometry) const {
  if (!settings_.independentPoints) {
    throw ValidationError("ray-centered Cerveny point accumulation requires independent points");
  }
  if (path.points.size() < 2U) {
    throw ValidationError("ray-centered Cerveny geometry and frequency states must match");
  }
  if (frequencyPointOffset == 0U && !frequencyState.points.empty() &&
      !frequencyState.points.front().active) {
    throw ValidationError("ray-centered Cerveny source frequency point must be active");
  }
  requireFiniteComplex(epsilon, "ray-centered Cerveny epsilon");
  if ((widthMode_ == BeamWidthMode::SpaceFilling ||
       widthMode_ == BeamWidthMode::MinimumWidth) &&
      (epsilon.real() != 0.0 || epsilon.imag() <= 0.0)) {
    throw ValidationError("ray-centered F/M epsilon must be positive imaginary");
  }
  if (widthMode_ == BeamWidthMode::Wkb && epsilon.imag() != 0.0) {
    throw ValidationError("ray-centered WKB epsilon must be real");
  }
  if (!prepared.geometry.sameStorage(path.points) ||
      path.points.size() > prepared.geometry.size() ||
      prepared.epsilon != epsilon || prepared.widthMode != widthMode_ ||
      prepared.kmah.size() < activePrefixPointCount ||
      (!prepared.kmahOnly &&
       (prepared.q.size() < activePrefixPointCount ||
        prepared.gamma.size() < activePrefixPointCount ||
        prepared.normal.size() < activePrefixPointCount ||
        prepared.acceptedSteps.size() < activePrefixPointCount))) {
    throw ValidationError(
        "Cerveny prepared state does not match geometry, epsilon, width or prefix");
  }
  if (rayGeometry != nullptr &&
      (rayGeometry->acceptedSteps.size() < activePrefixPointCount ||
       rayGeometry->prevAcceptedAndDup.size() < activePrefixPointCount)) {
    throw ValidationError(
        "ray-centered Cerveny shared geometry does not cover active prefix");
  }
}

template <bool IntensityPayload, bool Binary32>
void RayCenteredCervenyInfluence::accumulatePreparedPointImpl(
    std::complex<double>* pressureCell, IntensityWorkspace* intensityWorkspace,
    double targetRange, double targetDepth, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::size_t frequencyPointOffset,
    std::size_t activePrefixPointCount, std::size_t totalActivePointCount,
    std::complex<double> epsilon, double ratio, double epsilonMagnitude,
    double angularFrequency, double radiusMax,
    const RayCenteredCervenyPrepared& prepared,
    const RayCenteredCervenyRayGeometry* rayGeometry,
    std::optional<std::span<const std::size_t>> rightIndices,
    const IntensityContributionWeight* intensityWeight,
    CervenyPointScratch* pointScratch) const {
  const double beamWindowSquared = static_cast<double>(settings_.beamWindow) *
                                   static_cast<double>(settings_.beamWindow);
  const double surfaceDepth = environment_.seaSurface().depth();
  const double seabedDepth = environment_.seabed().depth();
  const bool skipZeroTaper =
      intensityWeight == nullptr && std::isfinite(radiusMax) && radiusMax > 0.0;
  const bool kmahOnly = prepared.kmahOnly;
  const std::size_t freqSize = frequencyState.points.size();
  const std::uint32_t* const acceptedSteps =
      rayGeometry != nullptr ? rayGeometry->acceptedSteps.data() : prepared.acceptedSteps.data();
  const std::size_t acceptedStepsSize =
      rayGeometry != nullptr ? rayGeometry->acceptedSteps.size() : prepared.acceptedSteps.size();
  const Vec2* const cachedNormals = !kmahOnly ? prepared.normal.data() : nullptr;
  const std::uint32_t* const prevAcceptedAndDup =
      rayGeometry != nullptr ? rayGeometry->prevAcceptedAndDup.data() : nullptr;

  const auto imageDepthOf = [surfaceDepth, seabedDepth](
                                CervenyImageKind imageKind, double depth) noexcept {
    if (imageKind == CervenyImageKind::Surface) return 2.0 * surfaceDepth - depth;
    if (imageKind == CervenyImageKind::Bottom) return 2.0 * seabedDepth - depth;
    return depth;
  };
  const auto pointNormal = [&](std::size_t idx) noexcept -> Vec2 {
    if (cachedNormals != nullptr) return cachedNormals[idx];
    const auto& pt = path.points[idx];
    const Vec2 tangent = pt.soundSpeed * pt.slowness;
    return Vec2{.range = tangent.depth, .depth = -tangent.range};
  };

  const auto evaluateIndependentReceiver =
      [&](CervenyImageKind imageKind, std::size_t rightIndex,
          double normalOffset, double projectedRange,
          double previousProjectedRange, double previousNormalOffset)
          __attribute__((always_inline)) {
        recordInfluenceReceiverVisit();
        const std::size_t leftIndex = rightIndex - 1U;
        if (leftIndex < frequencyPointOffset ||
            rightIndex - frequencyPointOffset >= freqSize) [[unlikely]] {
          throw ValidationError(
              "ray-centered Cerveny frequency window does not cover candidate segment");
        }
        std::complex<double> qLeft{};
        std::complex<double> qRight{};
        std::complex<double> gammaLeft{};
        std::complex<double> gammaRight{};
        if (kmahOnly) {
          const bool hasScratch = pointScratch != nullptr && pointScratch->covers(rightIndex);
          auto* leftSlot = hasScratch ? &pointScratch->slot(leftIndex) : nullptr;
          auto* rightSlot = hasScratch ? &pointScratch->slot(rightIndex) : nullptr;
          const auto leftKey = hasScratch ? pointScratch->key(leftIndex) : 0U;
          const auto rightKey = hasScratch ? pointScratch->key(rightIndex) : 0U;
          const bool leftCached = leftSlot && leftSlot->key == leftKey;
          const bool rightCached = rightSlot && rightSlot->key == rightKey;
          if (leftCached && rightCached) [[likely]] {
            qLeft = leftSlot->q;
            qRight = rightSlot->q;
            if (qLeft == std::complex<double>{} || qRight == std::complex<double>{}) {
              return;
            }
            gammaLeft = leftSlot->gamma;
            gammaRight = rightSlot->gamma;
          } else {
            const auto& leftPt = path.points[leftIndex];
            const auto& rightPt = path.points[rightIndex];
            qLeft = leftCached
                ? leftSlot->q
                : (leftPt.dynamicQ[0U] + epsilon * leftPt.dynamicQ[1U]);
            qRight = rightCached
                ? rightSlot->q
                : (rightPt.dynamicQ[0U] + epsilon * rightPt.dynamicQ[1U]);
            if (qLeft == std::complex<double>{} || qRight == std::complex<double>{}) {
              if (hasScratch) {
                if (!leftCached && qLeft == std::complex<double>{}) {
                  *leftSlot = {.key = leftKey};
                }
                if (!rightCached && qRight == std::complex<double>{}) {
                  *rightSlot = {.key = rightKey};
                }
              }
              return;
            }
            if (leftCached) {
              gammaLeft = leftSlot->gamma;
            } else {
              const std::complex<double> pLeft =
                  leftPt.dynamicP[0U] + epsilon * leftPt.dynamicP[1U];
              gammaLeft = pLeft / qLeft;
              if (!std::isfinite((pLeft.real() + pLeft.imag()) +
                                 ((qLeft.real() + qLeft.imag()) +
                                  (gammaLeft.real() + gammaLeft.imag()))))
                  [[unlikely]] {
                validateRayCenteredEndpoint(pLeft, qLeft, gammaLeft);
              }
              if (hasScratch) {
                *leftSlot = {qLeft, gammaLeft, leftKey};
              }
            }
            if (rightCached) {
              gammaRight = rightSlot->gamma;
            } else {
              const std::complex<double> pRight =
                  rightPt.dynamicP[0U] + epsilon * rightPt.dynamicP[1U];
              gammaRight = pRight / qRight;
              if (!std::isfinite((pRight.real() + pRight.imag()) +
                                 ((qRight.real() + qRight.imag()) +
                                  (gammaRight.real() + gammaRight.imag()))))
                  [[unlikely]] {
                validateRayCenteredEndpoint(pRight, qRight, gammaRight);
              }
              if (hasScratch) {
                *rightSlot = {qRight, gammaRight, rightKey};
              }
            }
          }
        } else {
          qLeft = prepared.q[leftIndex];
          qRight = prepared.q[rightIndex];
          if (qLeft == std::complex<double>{} || qRight == std::complex<double>{}) {
            return;
          }
          gammaLeft = prepared.gamma[leftIndex];
          gammaRight = prepared.gamma[rightIndex];
        }
        const double weight =
            (targetRange - previousProjectedRange) /
            (projectedRange - previousProjectedRange);
        const std::complex<double> q = qLeft + weight * (qRight - qLeft);
        const std::complex<double> gamma = gammaLeft + weight * (gammaRight - gammaLeft);
        const double normal =
            previousNormalOffset + weight * (normalOffset - previousNormalOffset);
        const double normalSquared = normal * normal;
        if (!std::isfinite((weight + normal) +
                           ((q.real() + q.imag()) +
                            (gamma.real() + gamma.imag())))) [[unlikely]] {
          validateRayCenteredInterpolated(weight, q, gamma, normal);
        }
        if (skipZeroTaper &&
            cervenyHermiteTaperUnchecked(normal, radiusMax, 2.0 * radiusMax) == 0.0) {
          return;
        }
        if (gamma.imag() > 0.0 ||
            -0.5 * angularFrequency * gamma.imag() * normalSquared >= beamWindowSquared) {
          return;
        }
        const auto& leftPt = path.points[leftIndex];
        const auto& rightPt = path.points[rightIndex];
        const RayFrequencyPoint& leftFreq =
            frequencyState.points[leftIndex - frequencyPointOffset];
        const RayFrequencyPoint& rightFreq =
            frequencyState.points[rightIndex - frequencyPointOffset];
        const double soundSpeed = leftPt.soundSpeed;
        const std::complex<double> tau =
            leftFreq.complexTravelTime +
            weight * (rightFreq.complexTravelTime - leftFreq.complexTravelTime);
        std::complex<double> contribution =
            ratio * rightFreq.amplitude *
            std::sqrt(soundSpeed * epsilonMagnitude / q) *
            negativeImaginaryExponential(
                angularFrequency * (tau + 0.5 * gamma * normalSquared) -
                rightFreq.reflectionPhase);
        const Vec2 slowness = rightPt.slowness;
        if (fieldComponent_ != FieldComponent::Pressure) {
          const std::complex<double> normalDerivative =
              std::complex<double>{0.0, -1.0} * angularFrequency * gamma *
              normal * contribution;
          const std::complex<double> alongDerivative =
              std::complex<double>{0.0, -1.0} * angularFrequency /
              soundSpeed * contribution;
          if (fieldComponent_ == FieldComponent::Vertical) {
            contribution =
                soundSpeed * (std::conj(normalDerivative) * slowness.range +
                              std::conj(alongDerivative) * slowness.depth);
          } else {
            contribution = soundSpeed * (-normalDerivative * slowness.depth +
                                         alongDerivative * slowness.range);
          }
        }
        int kmah = static_cast<int>(prepared.kmah[leftIndex]);
        kmah = updateCervenyKmah(qLeft, q, kmah, widthMode_);
        if (kmah < 0) {
          contribution = -contribution;
        }
        if (imageKind == CervenyImageKind::Surface) {
          contribution = -contribution;
        }
        if (!std::isfinite(contribution.real() + contribution.imag()))
            [[unlikely]] {
          requireFiniteComplex(contribution,
                               "ray-centered pressure contribution");
        }
        const double taper =
            cervenyHermiteTaper(normal, radiusMax, 2.0 * radiusMax);
        if constexpr (!IntensityPayload) {
          const std::complex<double> increment = taper * contribution;
          const std::complex<double> updated =
              accumulateLegacyFixed<Binary32>(*pressureCell, increment);
          if (!isUpdatedPressureFiniteFast<Binary32>(updated)) [[unlikely]] {
            requireFiniteComplex(updated, "ray-centered accumulated pressure");
          }
          *pressureCell = updated;
        } else {
          double receiveAngle = 0.0;
          if (intensityWeight != nullptr) {
            const Vec2 centerSlowness =
                leftPt.slowness + weight * (rightPt.slowness - leftPt.slowness);
            receiveAngle = std::atan2(centerSlowness.depth, centerSlowness.range);
          }
          const double magnitude = std::abs(contribution);
          const double power = magnitude * magnitude;
          const double intensityIncrement = applyIntensityContributionWeight(
              taper * power, intensityWeight, leftIndex, rightIndex, receiveAngle);
          intensityWorkspace->addFixed<Binary32>(0U, 0U, intensityIncrement);
        }
      };

  if (rightIndices.has_value()) {
    const std::size_t needAccepted =
        (!settings_.fixedImageNormals && settings_.imageCount >= 3U)
            ? std::max(activePrefixPointCount, totalActivePointCount)
            : activePrefixPointCount;
    if (acceptedStepsSize < needAccepted) {
      throw ValidationError(
          "ray-centered Cerveny step lists require prepared accepted-step counts");
    }
    const std::size_t acceptedTotal =
        (!settings_.fixedImageNormals && settings_.imageCount >= 3U && totalActivePointCount > 0U)
            ? static_cast<std::size_t>(acceptedSteps[totalActivePointCount - 1U])
            : 0U;
    const auto signAt = [&](std::size_t imageIndex, std::size_t ordinal) noexcept {
      if (settings_.fixedImageNormals) return imageIndex == 0U ? 1.0 : -1.0;
      if (imageIndex == 0U) return 1.0;
      return ((imageIndex - 1U) * acceptedTotal + ordinal) % 2U == 0U ? 1.0 : -1.0;
    };
    for (std::size_t imageIndex = 0U; imageIndex < settings_.imageCount; ++imageIndex) {
      const CervenyImageKind imageKind =
          imageIndex == 0U ? CervenyImageKind::True
                           : (imageIndex == 1U ? CervenyImageKind::Surface
                                               : CervenyImageKind::Bottom);
      std::size_t last = 0U;
      for (const std::size_t rightIndex : *rightIndices) {
        if (rightIndex <= last && last != 0U) {
          throw ValidationError("ray-centered Cerveny step list must be strictly ascending");
        }
        last = rightIndex;
        if (rightIndex == 0U) continue;
        if (rightIndex >= activePrefixPointCount) break;
        recordInfluenceSegmentVisit();
        const std::uint32_t ordinal = acceptedSteps[rightIndex];
        if (ordinal == acceptedSteps[rightIndex - 1U]) continue;
        if (ordinal <= 1U) continue;
        std::size_t before = 0U;
        if (prevAcceptedAndDup != nullptr) {
          const std::uint32_t packed = prevAcceptedAndDup[rightIndex];
          if ((packed & RayCenteredCervenyRayGeometry::kDuplicateRangeFlag) != 0U) {
            continue;
          }
          before = static_cast<std::size_t>(
              packed & RayCenteredCervenyRayGeometry::kPrevAcceptedMask);
        } else {
          const auto& rightPointCheck = path.points[rightIndex];
          if (std::abs(rightPointCheck.position.range -
                       path.points[rightIndex - 1U].position.range) <
              1000.0 * floatingSpacing(rightPointCheck.position.range)) {
            continue;
          }
          before = rightIndex - 1U;
          while (acceptedSteps[before] == acceptedSteps[before - 1U]) --before;
        }
        const auto& rightPoint = path.points[rightIndex];
        Vec2 endpointNormal = pointNormal(rightIndex);
        endpointNormal.range *= signAt(imageIndex, static_cast<std::size_t>(ordinal));
        const double normalOffset =
            (targetDepth - imageDepthOf(imageKind, rightPoint.position.depth)) /
            endpointNormal.depth;
        const double projectedRange =
            rightPoint.position.range + normalOffset * endpointNormal.range;
        const std::size_t upperReceiverIndex1Based = projectedRange < targetRange ? 0U : 1U;
        const auto& beforePoint = path.points[before];
        Vec2 beforeNormal = pointNormal(before);
        beforeNormal.range *= signAt(imageIndex, static_cast<std::size_t>(ordinal - 1U));
        const double previousNormalOffset =
            (targetDepth - imageDepthOf(imageKind, beforePoint.position.depth)) /
            beforeNormal.depth;
        const double previousProjectedRange =
            beforePoint.position.range + previousNormalOffset * beforeNormal.range;
        const std::size_t previousReceiverIndex1Based =
            previousProjectedRange < targetRange ? 0U : 1U;
        if (previousReceiverIndex1Based >= upperReceiverIndex1Based) {
          continue;
        }
        evaluateIndependentReceiver(imageKind, rightIndex, normalOffset, projectedRange,
                                    previousProjectedRange, previousNormalOffset);
      }
    }
    return;
  }

  // FullScan single-point walk (frequencyPointOffset == 0, full active prefix).
  double imageRangeSign = 1.0;
  for (std::size_t imageIndex = 0U; imageIndex < settings_.imageCount; ++imageIndex) {
    const CervenyImageKind imageKind =
        imageIndex == 0U ? CervenyImageKind::True
                         : (imageIndex == 1U ? CervenyImageKind::Surface
                                             : CervenyImageKind::Bottom);
    std::size_t previousReceiverIndex1Based = std::numeric_limits<std::size_t>::max();
    double previousProjectedRange = 0.0;
    double previousNormalOffset = 0.0;
    for (std::size_t rightIndex = 1U; rightIndex < activePrefixPointCount; ++rightIndex) {
      recordInfluenceSegmentVisit();
      if (acceptedSteps != nullptr && rightIndex < acceptedStepsSize) {
        if (acceptedSteps[rightIndex] == acceptedSteps[rightIndex - 1U]) continue;
      } else {
        const Vec2 nCheck = pointNormal(rightIndex);
        if (std::abs(nCheck.depth) < std::numeric_limits<double>::epsilon()) continue;
      }
      if (settings_.fixedImageNormals) {
        imageRangeSign = imageIndex == 0U ? 1.0 : -1.0;
      } else if (imageIndex != 0U) {
        imageRangeSign = -imageRangeSign;
      }
      const auto& rightPoint = path.points[rightIndex];
      Vec2 endpointNormal = pointNormal(rightIndex);
      endpointNormal.range *= imageRangeSign;
      const double normalOffset =
          (targetDepth - imageDepthOf(imageKind, rightPoint.position.depth)) /
          endpointNormal.depth;
      const double projectedRange =
          rightPoint.position.range + normalOffset * endpointNormal.range;
      const std::size_t upperReceiverIndex1Based = projectedRange < targetRange ? 0U : 1U;
      const bool duplicatePoint =
          std::abs(rightPoint.position.range - path.points[rightIndex - 1U].position.range) <
          1000.0 * floatingSpacing(rightPoint.position.range);
      if (previousReceiverIndex1Based >= upperReceiverIndex1Based || duplicatePoint) {
        previousProjectedRange = projectedRange;
        previousNormalOffset = normalOffset;
        previousReceiverIndex1Based = upperReceiverIndex1Based;
        continue;
      }
      evaluateIndependentReceiver(imageKind, rightIndex, normalOffset, projectedRange,
                                  previousProjectedRange, previousNormalOffset);
      previousProjectedRange = projectedRange;
      previousNormalOffset = normalOffset;
      previousReceiverIndex1Based = upperReceiverIndex1Based;
    }
  }
}

void RayCenteredCervenyInfluence::accumulatePreparedPoint(
    std::complex<double>* pressureCell, IntensityWorkspace* intensityWorkspace,
    double targetRange, double targetDepth, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::size_t frequencyPointOffset,
    std::size_t activePrefixPointCount, std::size_t totalActivePointCount,
    std::complex<double> epsilon, double ratio, double epsilonMagnitude,
    double angularFrequency, double radiusMax,
    const RayCenteredCervenyPrepared& prepared,
    const RayCenteredCervenyRayGeometry* rayGeometry,
    std::optional<std::span<const std::size_t>> rightIndices,
    const IntensityContributionWeight* intensityWeight,
    CervenyPointScratch* pointScratch) const {
  if ((pressureCell == nullptr) == (intensityWorkspace == nullptr)) {
    throw ValidationError(
        "ray-centered Cerveny point accumulation requires exactly one output cell");
  }
  const bool b32 = binary32Accumulation();
  if (intensityWorkspace != nullptr) {
    if (b32) {
      accumulatePreparedPointImpl<true, true>(
          pressureCell, intensityWorkspace, targetRange, targetDepth, path,
          frequencyState, frequencyPointOffset, activePrefixPointCount,
          totalActivePointCount, epsilon, ratio, epsilonMagnitude,
          angularFrequency, radiusMax, prepared, rayGeometry, rightIndices,
          intensityWeight, pointScratch);
    } else {
      accumulatePreparedPointImpl<true, false>(
          pressureCell, intensityWorkspace, targetRange, targetDepth, path,
          frequencyState, frequencyPointOffset, activePrefixPointCount,
          totalActivePointCount, epsilon, ratio, epsilonMagnitude,
          angularFrequency, radiusMax, prepared, rayGeometry, rightIndices,
          intensityWeight, pointScratch);
    }
    return;
  }
  if (b32) {
    accumulatePreparedPointImpl<false, true>(
        pressureCell, intensityWorkspace, targetRange, targetDepth, path,
        frequencyState, frequencyPointOffset, activePrefixPointCount,
        totalActivePointCount, epsilon, ratio, epsilonMagnitude,
        angularFrequency, radiusMax, prepared, rayGeometry, rightIndices,
        intensityWeight, pointScratch);
  } else {
    accumulatePreparedPointImpl<false, false>(
        pressureCell, intensityWorkspace, targetRange, targetDepth, path,
        frequencyState, frequencyPointOffset, activePrefixPointCount,
        totalActivePointCount, epsilon, ratio, epsilonMagnitude,
        angularFrequency, radiusMax, prepared, rayGeometry, rightIndices,
        intensityWeight, pointScratch);
  }
}

std::optional<RayCenteredCervenyDiagnostic> RayCenteredCervenyInfluence::accumulatePrepared(
    FrequencyWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    const RayCenteredCervenyPrepared& prepared) const {
  if (runMode_ != SimulationRunMode::Coherent) {
    throw ValidationError("ray-centered complex pressure requires coherent TL mode");
  }
  return accumulatePreparedImpl(&workspace, nullptr, path, frequencyState, epsilon,
      prepared, nullptr);
}

std::optional<RayCenteredCervenyDiagnostic> RayCenteredCervenyInfluence::accumulateIntensityPrepared(
    IntensityWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    const RayCenteredCervenyPrepared& prepared,
    const IntensityContributionWeight* intensityWeight) const {
  if (runMode_ != SimulationRunMode::Incoherent && runMode_ != SimulationRunMode::SemiCoherent) {
    throw ValidationError("ray-centered intensity requires incoherent or semi-coherent mode");
  }
  return accumulatePreparedImpl(nullptr, &workspace, path, frequencyState, epsilon,
      prepared, intensityWeight);
}

std::optional<RayCenteredCervenyDiagnostic> RayCenteredCervenyInfluence::accumulatePreparedSteps(
    FrequencyWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    const RayCenteredCervenyPrepared& prepared, std::span<const std::size_t> rightIndices) const {
  if (runMode_ != SimulationRunMode::Coherent) {
    throw ValidationError("ray-centered complex pressure requires coherent TL mode");
  }
  return accumulatePreparedImpl(&workspace, nullptr, path, frequencyState, epsilon,
      prepared, nullptr, rightIndices);
}

std::optional<RayCenteredCervenyDiagnostic> RayCenteredCervenyInfluence::accumulateIntensityPreparedSteps(
    IntensityWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    const RayCenteredCervenyPrepared& prepared, std::span<const std::size_t> rightIndices,
    const IntensityContributionWeight* intensityWeight) const {
  if (runMode_ != SimulationRunMode::Incoherent && runMode_ != SimulationRunMode::SemiCoherent) {
    throw ValidationError("ray-centered intensity requires incoherent or semi-coherent mode");
  }
  return accumulatePreparedImpl(nullptr, &workspace, path, frequencyState, epsilon,
      prepared, intensityWeight, rightIndices);
}

std::optional<RayCenteredCervenyDiagnostic> RayCenteredCervenyInfluence::accumulatePreparedImpl(
    FrequencyWorkspace* pressureWorkspace, IntensityWorkspace* intensityWorkspace,
    const RayGeometryView& path, const RayFrequencyState& frequencyState,
    std::complex<double> epsilon, const RayCenteredCervenyPrepared& prepared,
    const IntensityContributionWeight* intensityWeight,
    std::optional<std::span<const std::size_t>> rightIndices) const {
  // Through the first inactive point (memoized per state within a validation scope: a query applies one prepared
  // ray to many targets).
  const std::size_t required = activePrefixOrDefault(frequencyState, frequencyState.points.size());
  if (!prepared.geometry.sameStorage(path.points) ||
      path.points.size() > prepared.geometry.size() || prepared.epsilon != epsilon ||
      prepared.widthMode != widthMode_ || prepared.kmah.size() < required ||
      (!prepared.kmahOnly &&
       (prepared.q.size() < required || prepared.gamma.size() < required ||
        prepared.normal.size() < required || prepared.acceptedSteps.size() < required))) {
    throw ValidationError("Cerveny prepared state does not match geometry, epsilon, width or prefix");
  }
  if (prepared.kmahOnly) {
    validateAccumulateInput(pressureWorkspace, intensityWorkspace, path,
                            frequencyState, epsilon, receivers_, widthMode_,
                            std::nullopt, true);
    if (!settings_.independentPoints || receivers_.rangeCount() != 1U ||
        receivers_.depthCount() != 1U) {
      throw ValidationError(
          "KMAH-only ray-centered Cerveny preparation requires single-point independent accumulation");
    }
    RayCenteredCervenyRayGeometry localGeom;
    computeRayGeometry(path, required, localGeom);
    const double ratio = sourceGeometry_ == SourceGeometry::Line
                             ? 1.0
                             : std::sqrt(std::abs(std::cos(path.launchAngle)));
    const double angularFrequency = 2.0 * std::numbers::pi * frequencyState.frequency;
    const double radiusMax = 30.0 * path.points.front().soundSpeed / frequencyState.frequency;
    std::complex<double>* pCell =
        pressureWorkspace != nullptr ? &pressureWorkspace->at(0U, 0U) : nullptr;
    accumulatePreparedPoint(pCell, intensityWorkspace, receivers_.ranges().front(),
                            receivers_.depths()[0U], path, frequencyState,
                            0U, required, required, epsilon, ratio, std::abs(epsilon),
                            angularFrequency, radiusMax, prepared, &localGeom,
                            rightIndices, intensityWeight);
    return std::nullopt;
  }
  return accumulateImpl(pressureWorkspace, intensityWorkspace, path, frequencyState, epsilon,
                        std::nullopt, &prepared, intensityWeight, rightIndices);
}

}  // namespace swift_ray::core
