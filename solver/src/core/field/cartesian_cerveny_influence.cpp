#include "swift_ray/core/numerics/equal_spacing.hpp"
#include "swift_ray/core/numerics/floating_spacing.hpp"
#include "swift_ray/core/field/legacy_accumulation.hpp"
#include "swift_ray/core/field/cartesian_cerveny_influence.hpp"
#include "swift_ray/core/field/validation_memo.hpp"

#include <algorithm>
#include <chrono>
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
#include "swift_ray/core/field/depth_index_range.hpp"
#include "swift_ray/core/field/finite_checks.hpp"
#include "swift_ray/core/field/influence_work.hpp"
#include "swift_ray/core/field/fused_intensity_workspace.hpp"

namespace swift_ray::core {
namespace {

using Clock = std::chrono::steady_clock;

[[nodiscard]] double elapsedSeconds(Clock::time_point begin,
                                    Clock::time_point end) {
  return std::chrono::duration<double>(end - begin).count();
}

[[nodiscard]] bool finiteComplex(std::complex<double> value) noexcept {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

void validateWorkspacePressure(const FrequencyWorkspace& workspace,
                               std::string_view name) {
  for (const std::complex<double> pressure : workspace.pressure()) {
    requireFiniteComplex(pressure, name);
  }
}

void validateWorkspaceIntensity(const IntensityWorkspace& workspace,
                                std::string_view name) {
  for (const double intensity : workspace.intensity()) {
    if (!std::isfinite(intensity) || intensity < 0.0) {
      throw ValidationError(std::string(name) +
                            " must be finite and non-negative");
    }
  }
}

[[nodiscard]] [[gnu::always_inline]] inline std::complex<double>
negativeImaginaryExponential(std::complex<double> phase) {
  const double magnitude = std::exp(phase.imag());
  return {magnitude * std::cos(phase.real()),
          -magnitude * std::sin(phase.real())};
}

[[noreturn, gnu::cold, gnu::noinline]] void throwIntensityIncrementInvalid() {
  throw ValidationError(
      "Cartesian Cerveny intensity increment must be finite and non-negative");
}

[[noreturn, gnu::cold, gnu::noinline]] void throwAccumulatedIntensityNotFinite() {
  throw ValidationError("accumulated intensity must remain finite");
}

struct CervenyDepthInterval {
  std::size_t begin{};
  std::size_t end{};
};

template <std::size_t ImageCount>
[[nodiscard]] [[gnu::always_inline]] inline double maxImageDeltaDepth(
    double minReceiverDepth, double maxReceiverDepth, double positionDepth,
    double twoSeaSurfaceDepth, double twoSeabedDepth) noexcept {
  double maxDelta = std::max(std::abs(minReceiverDepth - positionDepth),
                             std::abs(maxReceiverDepth - positionDepth));
  if constexpr (ImageCount >= 2U) {
    const double surfaceCenter = twoSeaSurfaceDepth - positionDepth;
    maxDelta = std::max(maxDelta,
                        std::max(std::abs(minReceiverDepth - surfaceCenter),
                                 std::abs(maxReceiverDepth - surfaceCenter)));
  }
  if constexpr (ImageCount >= 3U) {
    const double bottomCenter = twoSeabedDepth - positionDepth;
    maxDelta = std::max(maxDelta,
                        std::max(std::abs(minReceiverDepth - bottomCenter),
                                 std::abs(maxReceiverDepth - bottomCenter)));
  }
  return maxDelta;
}

template <std::size_t ImageCount>
[[nodiscard]] [[gnu::always_inline]] inline std::size_t
buildCervenyDepthIntervals(
    const double* receiverDepths, std::size_t receiversPerRange,
    double positionDepth, double twoSeaSurfaceDepth, double twoSeabedDepth,
    double halfWidth,
    std::array<CervenyDepthInterval, ImageCount>& out) noexcept {
  const double baseSafeHalf = halfWidth * (1.0 + 1.0e-9) + 1.0e-7;
  std::size_t count = 0U;
  const auto addImage = [&](double center) noexcept {
    const double safeHalf = baseSafeHalf + 1.0e-12 * std::abs(center);
    const auto [begin, end] = depthIndexRange(
        receiverDepths, receiversPerRange, center - safeHalf, center + safeHalf);
    if (begin < end) {
      out[count++] = {begin, end};
    }
  };
  addImage(positionDepth);
  if constexpr (ImageCount >= 2U) {
    addImage(twoSeaSurfaceDepth - positionDepth);
  }
  if constexpr (ImageCount >= 3U) {
    addImage(twoSeabedDepth - positionDepth);
  }
  if constexpr (ImageCount == 1U) {
    return count;
  } else {
    if (count <= 1U) {
      return count;
    }
    if constexpr (ImageCount == 2U) {
      if (out[1U].begin < out[0U].begin) {
        std::swap(out[0U], out[1U]);
      }
    } else {
      if (count == 2U) {
        if (out[1U].begin < out[0U].begin) {
          std::swap(out[0U], out[1U]);
        }
      } else {
        if (out[1U].begin < out[0U].begin) std::swap(out[0U], out[1U]);
        if (out[2U].begin < out[1U].begin) std::swap(out[1U], out[2U]);
        if (out[1U].begin < out[0U].begin) std::swap(out[0U], out[1U]);
      }
    }
    std::size_t merged = 0U;
    for (std::size_t index = 1U; index < count; ++index) {
      if (out[index].begin <= out[merged].end) {
        out[merged].end = std::max(out[merged].end, out[index].end);
      } else {
        out[++merged] = out[index];
      }
    }
    return merged + 1U;
  }
}

[[nodiscard]] std::size_t fortranUpperRangeIndex(
    double range, const std::vector<double>& receivers, double rangeDelta) {
  const double rawIndex =
      std::trunc((range - receivers.front()) / rangeDelta) + 1.0;
  if (rawIndex <= 1.0) {
    return 1U;
  }
  const double count = static_cast<double>(receivers.size());
  if (rawIndex >= count) {
    return receivers.size();
  }
  return static_cast<std::size_t>(rawIndex);
}

void validateUniformReceiverRanges(const ReceiverGrid& receivers,
                                   double rangeDelta) {
  if (receivers.rangeCount() < 2U) {
    throw ValidationError(
        "Cartesian Cerveny influence requires at least two receiver ranges");
  }
  const std::vector<double>& ranges = receivers.ranges();
  if (!isEquallySpaced(ranges, rangeDelta)) {
    throw ValidationError(
        "Cartesian Cerveny receiver ranges must be equally spaced");
  }
}

void validateAccumulateInput(
    const FrequencyWorkspace* pressureWorkspace,
    const IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    const ReceiverGrid& receivers, BeamWidthMode widthMode,
    const std::optional<CartesianCervenyDiagnosticRequest>& request) {
  if ((pressureWorkspace == nullptr) == (intensityWorkspace == nullptr)) {
    throw ValidationError(
        "Cartesian Cerveny influence requires exactly one workspace");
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
  if (path.points.empty()) {
    throw ValidationError(
        "Cartesian Cerveny influence requires a non-empty ray path");
  }
  if (!frequencyStateMatches(frequencyState, path.points.size())) {
    throw ValidationError(
        "Cartesian Cerveny geometry and frequency-state sizes must match");
  }
  if (workspaceFrequency != frequencyState.frequency) {
    throw ValidationError(
        "Cartesian Cerveny workspace and ray frequencies must match");
  }
  if (!frequencyState.points.front().active) {
    throw ValidationError(
        "Cartesian Cerveny source frequency point must be active");
  }
  bool inactiveSeen = false;
  for (const RayFrequencyPoint& point : frequencyState.points) {
    recordInfluencePointVisit();
    if (inactiveSeen && point.active) {
      throw ValidationError(
          "Cartesian Cerveny active state must remain inactive once stopped");
    }
    inactiveSeen = inactiveSeen || !point.active;
    requireFiniteComplex(point.complexTravelTime,
                         "Cartesian Cerveny complex travel time");
    requireFinite(point.amplitude, "Cartesian Cerveny amplitude");
    requireFinite(point.reflectionPhase, "Cartesian Cerveny reflection phase");
    if (point.amplitude < 0.0) {
      throw ValidationError("Cartesian Cerveny amplitude must be non-negative");
    }
  }
  if (workspaceDepthCount != receivers.receiversPerRange() ||
      workspaceRangeCount != receivers.rangeCount()) {
    throw ValidationError(
        "Cartesian Cerveny workspace and receiver-grid sizes must match");
  }
  if (pressureWorkspace != nullptr) {
    validateWorkspacePressure(*pressureWorkspace,
                              "Cartesian Cerveny existing workspace pressure");
  } else {
    validateWorkspaceIntensity(
        *intensityWorkspace, "Cartesian Cerveny existing workspace intensity");
  }
  if (!std::isfinite(path.launchAngle)) {
    throw ValidationError("Cartesian Cerveny launch angle must be finite");
  }
  double previousTravelTime = 0.0;
  for (const auto& point : path.points) {
    recordInfluencePointVisit();
    if (!isFinite(point.position) || !isFinite(point.slowness) ||
        !std::isfinite(point.dynamicP[0U]) ||
        !std::isfinite(point.dynamicP[1U]) ||
        !std::isfinite(point.dynamicQ[0U]) ||
        !std::isfinite(point.dynamicQ[1U]) ||
        !std::isfinite(point.soundSpeed) ||
        !std::isfinite(point.realTravelTime)) {
      throw ValidationError(
          "Cartesian Cerveny ray path must contain only finite states");
    }
    if (point.soundSpeed <= 0.0) {
      throw ValidationError(
          "Cartesian Cerveny ray-state sound speed must be positive");
    }
    if (point.realTravelTime < previousTravelTime) {
      throw ValidationError(
          "Cartesian Cerveny ray-state travel time must be non-decreasing");
    }
    previousTravelTime = point.realTravelTime;
  }
  requireFiniteComplex(epsilon, "Cartesian Cerveny epsilon");
  if (widthMode == BeamWidthMode::Wkb && epsilon.imag() != 0.0) {
    throw ValidationError("Cartesian Cerveny WKB epsilon must be real");
  }
  if (widthMode != BeamWidthMode::Wkb &&
      (epsilon.real() != 0.0 || epsilon.imag() <= 0.0)) {
    throw ValidationError(
        "Cartesian Cerveny F/M epsilon must be positive imaginary");
  }
  if (request.has_value() &&
      (request->receiverRangeIndex >= receivers.rangeCount() ||
       request->receiverDepthIndex >= receivers.receiversPerRange())) {
    throw ValidationError(
        "Cartesian Cerveny diagnostic receiver index is out of range");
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
        "prevalidated Cartesian Cerveny influence requires exactly one "
        "workspace");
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
  if (path.points.empty() ||
      !frequencyStateMatches(frequencyState, path.points.size(), true)) {
    throw ValidationError(
        "prevalidated Cartesian Cerveny geometry and frequency-state "
        "sizes must match and be non-empty");
  }
  if (workspaceFrequency != frequencyState.frequency) {
    throw ValidationError(
        "prevalidated Cartesian Cerveny workspace and ray frequencies "
        "must match");
  }
  if (workspaceDepthCount != receivers.receiversPerRange() ||
      workspaceRangeCount != receivers.rangeCount()) {
    throw ValidationError(
        "prevalidated Cartesian Cerveny workspace and receiver-grid "
        "sizes must match");
  }
  if (!frequencyState.points.front().active) {
    throw ValidationError(
        "prevalidated Cartesian Cerveny source frequency point must "
        "be active");
  }
  if (!finiteComplex(epsilon)) {
    throw ValidationError(
        "prevalidated Cartesian Cerveny epsilon must be finite");
  }
  if (widthMode == BeamWidthMode::Wkb && epsilon.imag() != 0.0) {
    throw ValidationError(
        "prevalidated Cartesian Cerveny WKB epsilon must be real");
  }
  if (widthMode != BeamWidthMode::Wkb &&
      (epsilon.real() != 0.0 || epsilon.imag() <= 0.0)) {
    throw ValidationError(
        "prevalidated Cartesian Cerveny F/M epsilon must be "
        "positive imaginary");
  }
}

using PrecomputedRayValues = CartesianCervenyPrepared;

// Fused-only L1 layout: at a fixed ray point, all frequency lanes are
// contiguous. p is needed only while forming gamma and is not retained.
using FusedPrecomputedRayValues = CervenyFusedRayValues;

// Fused-kernel entry checks: identical conditions to validatePrevalidatedInput
// (pressure-workspace route) with fused-prefixed diagnostics so the failing
// layer is identifiable. Templated over the fused workspace kind since both
// pressure and intensity payloads expose the same depth/range-count checks.
void validateFusedPrevalidatedInput(double frequency, const RayGeometryView& path,
                                    const RayFrequencyState& frequencyState,
                                    std::complex<double> epsilon,
                                    BeamWidthMode widthMode) {
  if (path.points.empty() ||
      !frequencyStateMatches(frequencyState, path.points.size())) {
    throw ValidationError(
        "fused Cartesian Cerveny geometry and frequency-state sizes must "
        "match and be non-empty");
  }
  if (frequency != frequencyState.frequency) {
    throw ValidationError(
        "fused Cartesian Cerveny workspace and ray frequencies must match");
  }
  if (!frequencyState.points.front().active) {
    throw ValidationError(
        "fused Cartesian Cerveny source frequency point must be active");
  }
  if (!finiteComplex(epsilon)) {
    throw ValidationError("fused Cartesian Cerveny epsilon must be finite");
  }
  if (widthMode == BeamWidthMode::Wkb && epsilon.imag() != 0.0) {
    throw ValidationError("fused Cartesian Cerveny WKB epsilon must be real");
  }
  if (widthMode != BeamWidthMode::Wkb &&
      (epsilon.real() != 0.0 || epsilon.imag() <= 0.0)) {
    throw ValidationError(
        "fused Cartesian Cerveny F/M epsilon must be positive imaginary");
  }
}

[[nodiscard]] std::size_t resolveSspSegmentHintForPoint(
    const GeometrySspEvaluator& soundSpeedProfile,
    const RayGeometryView& path, std::size_t idx, std::size_t hint) {
  const std::size_t segCount = soundSpeedProfile.segmentCount();
  if (segCount <= 1U || idx == 0U) {
    return 0U;
  }
  const auto isAmbiguous = [&](double depth, std::size_t& resolved) {
    resolved = soundSpeedProfile.locateSegment(depth, hint);
    if (resolved > 0U &&
        soundSpeedProfile.locateSegment(depth, resolved - 1U) != resolved) {
      return true;
    }
    if (resolved + 1U < segCount &&
        soundSpeedProfile.locateSegment(depth, resolved + 1U) != resolved) {
      return true;
    }
    return false;
  };
  std::size_t seg = 0U;
  if (!isAmbiguous(path.points[idx].position.depth, seg)) {
    return seg;
  }
  // Point `idx` sits on an exact interior SSP depth node: find the nearest
  // earlier unambiguous point (or source point 0) and replay locateSegment
  // forward so the arrival-side one-sided dc/dz matches sequential prepare().
  std::size_t anchor = idx;
  while (anchor > 0U) {
    --anchor;
    if (!isAmbiguous(path.points[anchor].position.depth, seg)) {
      break;
    }
    if (anchor == 0U) {
      seg = soundSpeedProfile.locateSegment(path.points[0U].position.depth, 0U);
    }
  }
  for (std::size_t m = anchor + 1U; m < idx; ++m) {
    seg = soundSpeedProfile.locateSegment(path.points[m].position.depth, seg);
  }
  return seg;
}

[[nodiscard]] CartesianCervenyGeometryPoint computeGeometryPoint(
    const GeometrySspEvaluator& soundSpeedProfile,
    const RayGeometryPoint& point, std::size_t& segmentIndex) {
  const SoundSpeedSample sample =
      soundSpeedProfile.evaluate(point.position, segmentIndex);
  segmentIndex = sample.segmentIndex;
  const Vec2 tangent = point.soundSpeed * point.slowness;
  const Vec2 normal{.range = tangent.depth, .depth = -tangent.range};
  const double soundSpeedSquared = sample.soundSpeed * sample.soundSpeed;
  const double alongGradient = dot(sample.soundSpeedGradient, tangent);
  const double normalGradient = dot(sample.soundSpeedGradient, normal);
  const double tangentRangeSquared = tangent.range * tangent.range;
  const double tangentDepthSquared = tangent.depth * tangent.depth;
  return CartesianCervenyGeometryPoint{
      .tangentRangeSquared = tangentRangeSquared,
      .normalTerm = 2.0 * normalGradient / soundSpeedSquared * tangent.depth *
                    tangent.range,
      .alongTerm = alongGradient / soundSpeedSquared * tangentDepthSquared,
  };
}

[[nodiscard]] std::complex<double> evaluatePointGamma(
    const RayGeometryPoint& point, std::complex<double> epsilon,
    std::complex<double> q, const CartesianCervenyGeometryPoint& geom) {
  const std::complex<double> p =
      point.dynamicP[0U] + epsilon * point.dynamicP[1U];
  std::complex<double> gamma{};
  if (q != std::complex<double>{}) {
    gamma = 0.5 * (p / q * geom.tangentRangeSquared + geom.normalTerm -
                   geom.alongTerm);
  }
  requireFiniteComplex(p, "Cartesian Cerveny p");
  requireFiniteComplex(q, "Cartesian Cerveny q");
  requireFiniteComplex(gamma, "Cartesian Cerveny gamma");
  return gamma;
}

void appendRayValues(
    const RayGeometryView& path, const GeometrySspEvaluator& soundSpeedProfile,
    std::complex<double> epsilon, std::size_t pointCount,
    BeamWidthMode widthMode, PrecomputedRayValues& values,
    const CartesianCervenyRayGeometry* rayGeometry = nullptr) {
  values.q.reserve(pointCount);
  values.gamma.reserve(pointCount);
  values.kmah.reserve(pointCount);

  std::size_t segmentIndex = values.sspSegmentIndex;
  for (std::size_t index = values.q.size(); index < pointCount; ++index) {
    recordInfluencePointVisit();
    const auto& point = path.points[index];
    const CartesianCervenyGeometryPoint geom =
        (rayGeometry != nullptr && index >= rayGeometry->pointOffset &&
         index < rayGeometry->pointOffset + rayGeometry->points.size())
            ? rayGeometry->points[index - rayGeometry->pointOffset]
            : computeGeometryPoint(soundSpeedProfile, point, segmentIndex);
    const std::complex<double> q =
        point.dynamicQ[0U] + epsilon * point.dynamicQ[1U];
    const std::complex<double> gamma =
        evaluatePointGamma(point, epsilon, q, geom);
    values.q.push_back(q);
    values.gamma.push_back(gamma);

    int kmah = index == 0U ? 1 : static_cast<int>(values.kmah.back());
    if (index != 0U) {
      kmah = updateCervenyKmah(values.q[index - 1U], q, kmah, widthMode);
    }
    values.kmah.push_back(static_cast<std::int8_t>(kmah));
    values.sspSegmentIndex = segmentIndex;
  }
}

void appendKmahValues(const RayGeometryView& path, std::complex<double> epsilon,
                      std::size_t pointCount, BeamWidthMode widthMode,
                      PrecomputedRayValues& values) {
  requireFiniteComplex(epsilon, "Cartesian Cerveny epsilon");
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
    requireFiniteComplex(prevQ, "Cartesian Cerveny branch-cut left q");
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
        throw ValidationError("Cartesian Cerveny branch-cut right q must be finite");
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
        throw ValidationError("Cartesian Cerveny branch-cut right q must be finite");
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
    requireFiniteComplex(q, "Cartesian Cerveny branch-cut right q");
    if (index != 0U) {
      kmah = static_cast<std::int8_t>(
          updateCervenyKmah(prevQ, q, static_cast<int>(kmah), widthMode));
    }
    kmahOut[index] = kmah;
    prevQ = q;
  }
}

[[nodiscard]] PrecomputedRayValues precomputeRayValues(
    const RayGeometryView& path, const GeometrySspEvaluator& soundSpeedProfile,
    std::complex<double> epsilon, std::size_t pointCount,
    BeamWidthMode widthMode,
    const CartesianCervenyRayGeometry* rayGeometry = nullptr) {
  PrecomputedRayValues values;
  values.geometry = path.points;
  values.epsilon = epsilon;
  values.widthMode = widthMode;
  values.kmahOnly = false;
  appendRayValues(path, soundSpeedProfile, epsilon, pointCount, widthMode,
                  values, rayGeometry);
  return values;
}

using FusedGeometryPoint = CartesianCervenyFusedGeometryPoint;

void prepareFusedGeometry(const RayGeometryView& path,
                          const GeometrySspEvaluator& soundSpeedProfile,
                          std::size_t pointCount,
                          std::vector<FusedGeometryPoint>& geometry) {
  if (pointCount > geometry.capacity()) {
    geometry.reserve(pointCount);
  }
  geometry.resize(pointCount);
  std::size_t segmentIndex = 0U;
  for (std::size_t index = 0U; index < pointCount; ++index) {
    recordInfluencePointVisit();
    const auto& point = path.points[index];
    const SoundSpeedSample sample =
        soundSpeedProfile.evaluate(point.position, segmentIndex);
    segmentIndex = sample.segmentIndex;
    const Vec2 tangent = point.soundSpeed * point.slowness;
    const Vec2 normal{.range = tangent.depth, .depth = -tangent.range};
    geometry[index] = {
        .tangent = tangent,
        .soundSpeedSquared = sample.soundSpeed * sample.soundSpeed,
        .alongGradient = dot(sample.soundSpeedGradient, tangent),
        .normalGradient = dot(sample.soundSpeedGradient, normal),
        .tangentRangeSquared = tangent.range * tangent.range,
        .tangentDepthSquared = tangent.depth * tangent.depth};
  }
}

void precomputeFusedRayValuesForFrequency(
    const RayGeometryView& path, std::span<const FusedGeometryPoint> geometry,
    std::complex<double> epsilon, std::size_t pointCount,
    BeamWidthMode widthMode, std::size_t frequencyIndex,
    FusedPrecomputedRayValues& values) {
  for (std::size_t pointIndex = 0U; pointIndex < pointCount; ++pointIndex) {
    recordInfluencePointVisit();
    const auto& point = path.points[pointIndex];
    const std::complex<double> p =
        point.dynamicP[0U] + epsilon * point.dynamicP[1U];
    const std::complex<double> q =
        point.dynamicQ[0U] + epsilon * point.dynamicQ[1U];
    const auto& prepared = geometry[pointIndex];
    const Vec2 tangent = prepared.tangent;
    const double soundSpeedSquared = prepared.soundSpeedSquared;
    const double alongGradient = prepared.alongGradient;
    const double normalGradient = prepared.normalGradient;
    const double tangentRangeSquared = prepared.tangentRangeSquared;
    const double tangentDepthSquared = prepared.tangentDepthSquared;

    std::complex<double> gamma{};
    if (q != std::complex<double>{}) {
      gamma = 0.5 * (p / q * tangentRangeSquared +
                     2.0 * normalGradient / soundSpeedSquared * tangent.depth *
                         tangent.range -
                     alongGradient / soundSpeedSquared * tangentDepthSquared);
    }
    requireFiniteComplex(p, "Cartesian Cerveny p");
    requireFiniteComplex(q, "Cartesian Cerveny q");
    requireFiniteComplex(gamma, "Cartesian Cerveny gamma");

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

[[nodiscard]] CartesianCervenyImageDiagnostic evaluateImage(
    CervenyImageKind kind, double receiverDepth, double interpolatedDepth,
    double seaSurfaceDepth, double seabedDepth, double angularFrequency,
    double beamWindowSquared, double radiusMax, Vec2 interpolatedSlowness,
    std::complex<double> tau, std::complex<double> gamma, double amplitude,
    double reflectionPhase) {
  double deltaDepth = 0.0;
  double polarity = 1.0;
  switch (kind) {
    case CervenyImageKind::True:
      deltaDepth = receiverDepth - interpolatedDepth;
      polarity = 1.0;
      break;
    case CervenyImageKind::Surface:
      deltaDepth = -receiverDepth + 2.0 * seaSurfaceDepth - interpolatedDepth;
      polarity = -1.0;
      break;
    case CervenyImageKind::Bottom:
      deltaDepth = -receiverDepth + 2.0 * seabedDepth - interpolatedDepth;
      polarity = 1.0;
      break;
  }

  const double deltaSquared = deltaDepth * deltaDepth;
  const double windowMetric = -angularFrequency * gamma.imag() * deltaSquared;
  const bool windowPassed = windowMetric < beamWindowSquared;
  const double taper =
      cervenyHermiteTaperUnchecked(deltaDepth, radiusMax, 2.0 * radiusMax);
  std::complex<double> exponential{};
  std::complex<double> contribution{};
  if (windowPassed) {
    const std::complex<double> phaseArgument =
        angularFrequency * (tau + interpolatedSlowness.depth * deltaDepth +
                            gamma * deltaSquared) -
        reflectionPhase;
    exponential = negativeImaginaryExponential(phaseArgument);
    contribution = polarity * amplitude * taper * exponential;
  }
  requireFinite(windowMetric, "Cartesian Cerveny window metric");
  requireFinite(taper, "Cartesian Cerveny Hermite taper");
  requireFiniteComplex(exponential, "Cartesian Cerveny image exponential");
  requireFiniteComplex(contribution, "Cartesian Cerveny image contribution");
  return CartesianCervenyImageDiagnostic{.kind = kind,
                                         .deltaDepth = deltaDepth,
                                         .polarity = polarity,
                                         .windowMetric = windowMetric,
                                         .windowPassed = windowPassed,
                                         .hermiteTaper = taper,
                                         .exponential = exponential,
                                         .contribution = contribution};
}

template <bool CollectStatistics, CervenyImageKind Kind>
[[nodiscard, gnu::always_inline]] inline std::complex<double> evaluateImageContribution(
    double receiverDepth, double interpolatedDepth, double seaSurfaceDepth,
    double seabedDepth, double angularFrequency, double beamWindowSquared,
    double radiusMax, Vec2 interpolatedSlowness, std::complex<double> tau,
    std::complex<double> gamma, double amplitude, double reflectionPhase,
    CartesianCervenyStatistics* statistics) {
  if constexpr (CollectStatistics) {
    ++statistics->imageEvaluations;
    ++statistics->frequencyImageKernelEvaluations;
  }
  double deltaDepth = 0.0;
  double polarity = 1.0;
  if constexpr (Kind == CervenyImageKind::True) {
    deltaDepth = receiverDepth - interpolatedDepth;
  } else if constexpr (Kind == CervenyImageKind::Surface) {
    deltaDepth = -receiverDepth + 2.0 * seaSurfaceDepth - interpolatedDepth;
    polarity = -1.0;
  } else {
    static_assert(Kind == CervenyImageKind::Bottom);
    deltaDepth = -receiverDepth + 2.0 * seabedDepth - interpolatedDepth;
  }
  if constexpr (CollectStatistics) {
    ++statistics->geometryImageGeometryEvaluations;
  }

  const double deltaSquared = deltaDepth * deltaDepth;
  const double windowMetric = -angularFrequency * gamma.imag() * deltaSquared;
  requireFinite(windowMetric, "Cartesian Cerveny window metric");
  if (windowMetric >= beamWindowSquared) {
    if constexpr (CollectStatistics) {
      ++statistics->windowRejections;
    }
    return {};
  }

  const double taper =
      cervenyHermiteTaperUnchecked(deltaDepth, radiusMax, 2.0 * radiusMax);
  if (taper == 0.0) {
    if constexpr (CollectStatistics) {
      ++statistics->taperRejections;
    }
    return {};
  }
  const std::complex<double> phaseArgument =
      angularFrequency * (tau + interpolatedSlowness.depth * deltaDepth +
                          gamma * deltaSquared) -
      reflectionPhase;
  const std::complex<double> contribution =
      polarity * amplitude * taper *
      negativeImaginaryExponential(phaseArgument);
  if (!std::isfinite(contribution.real() + contribution.imag())) [[unlikely]] {
    requireFiniteComplex(contribution, "Cartesian Cerveny image contribution");
  }
  if constexpr (CollectStatistics) {
    if (contribution != std::complex<double>{}) {
      ++statistics->nonzeroImageContributions;
    }
  }
  return contribution;
}

template <std::size_t ImageCount, bool CollectStatistics>
[[nodiscard, gnu::always_inline]] inline std::complex<double> evaluateImageContributions(
    double receiverDepth, double interpolatedDepth, double seaSurfaceDepth,
    double seabedDepth, double angularFrequency, double beamWindowSquared,
    double radiusMax, Vec2 interpolatedSlowness, std::complex<double> tau,
    std::complex<double> gamma, double amplitude, double reflectionPhase,
    CartesianCervenyStatistics* statistics) {
  static_assert(ImageCount >= 1U && ImageCount <= 3U);
  std::complex<double> imageSum{};
  imageSum +=
      evaluateImageContribution<CollectStatistics, CervenyImageKind::True>(
          receiverDepth, interpolatedDepth, seaSurfaceDepth, seabedDepth,
          angularFrequency, beamWindowSquared, radiusMax, interpolatedSlowness,
          tau, gamma, amplitude, reflectionPhase, statistics);
  if constexpr (ImageCount >= 2U) {
    imageSum +=
        evaluateImageContribution<CollectStatistics, CervenyImageKind::Surface>(
            receiverDepth, interpolatedDepth, seaSurfaceDepth, seabedDepth,
            angularFrequency, beamWindowSquared, radiusMax,
            interpolatedSlowness, tau, gamma, amplitude, reflectionPhase,
            statistics);
  }
  if constexpr (ImageCount >= 3U) {
    imageSum +=
        evaluateImageContribution<CollectStatistics, CervenyImageKind::Bottom>(
            receiverDepth, interpolatedDepth, seaSurfaceDepth, seabedDepth,
            angularFrequency, beamWindowSquared, radiusMax,
            interpolatedSlowness, tau, gamma, amplitude, reflectionPhase,
            statistics);
  }
  return imageSum;
}

}  // namespace

void accumulateCartesianCervenyStatistics(
    CartesianCervenyStatistics& total,
    const CartesianCervenyStatistics& value) noexcept {
  total.rayAccumulations += value.rayAccumulations;
  total.validatedRayPoints += value.validatedRayPoints;
  total.validatedWorkspaceValues += value.validatedWorkspaceValues;
  total.activeRayPoints += value.activeRayPoints;
  total.segmentCandidates += value.segmentCandidates;
  total.eligibleSegments += value.eligibleSegments;
  total.receiverRangeEvaluations += value.receiverRangeEvaluations;
  total.receiverDepthEvaluations += value.receiverDepthEvaluations;
  total.imageEvaluations += value.imageEvaluations;
  total.windowRejections += value.windowRejections;
  total.taperRejections += value.taperRejections;
  total.nonzeroImageContributions += value.nonzeroImageContributions;
  total.geometrySegmentEvaluations += value.geometrySegmentEvaluations;
  total.geometryRangeEvaluations += value.geometryRangeEvaluations;
  total.geometryDepthEvaluations += value.geometryDepthEvaluations;
  total.geometryImageGeometryEvaluations +=
      value.geometryImageGeometryEvaluations;
  total.frequencyRangeKernelEvaluations +=
      value.frequencyRangeKernelEvaluations;
  total.frequencyImageKernelEvaluations +=
      value.frequencyImageKernelEvaluations;
  total.validationSeconds += value.validationSeconds;
  total.precomputeSeconds += value.precomputeSeconds;
  total.hotLoopSeconds += value.hotLoopSeconds;
}

CartesianCervenyInfluence::CartesianCervenyInfluence(
    Environment environment, ReceiverGrid receivers,
    CartesianCervenySettings settings, BeamWidthMode widthMode,
    SourceGeometry sourceGeometry)
    : environment_(std::move(environment)),
      receivers_(std::move(receivers)),
      settings_(settings),
      widthMode_(widthMode),
      sourceGeometry_(sourceGeometry),
      soundSpeedProfile_(environment_.soundSpeedProfile()),
      receiverRangeDelta_(receivers_.rangeCount() >= 2U
                              ? receivers_.ranges()[1U] -
                                    receivers_.ranges()[0U]
                              : 0.0) {
  if (settings_.imageCount == 0U || settings_.imageCount > 3U) {
    throw ValidationError("Cartesian Cerveny image count must lie in [1, 3]");
  }
  if (settings_.beamWindow <= 0) {
    throw ValidationError("Cartesian Cerveny beam window must be positive");
  }
  switch (widthMode_) {
    case BeamWidthMode::SpaceFilling:
    case BeamWidthMode::MinimumWidth:
    case BeamWidthMode::Wkb:
      break;
    default:
      throw ValidationError("Cartesian Cerveny beam width mode is invalid");
  }
  if (!settings_.independentPoints) {
    validateUniformReceiverRanges(receivers_, receiverRangeDelta_);
  }
}

template <bool CollectStatistics>
std::optional<CartesianCervenyDiagnostic>
CartesianCervenyInfluence::accumulateWithImageCount(
    FrequencyWorkspace* pressureWorkspace,
    IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    std::optional<CartesianCervenyDiagnosticRequest> diagnosticRequest,
    CartesianCervenyStatistics* statistics,
    const CartesianCervenyPrepared* prepared,
    std::optional<std::span<const std::size_t>> candidateRightPointIndices,
    const IntensityContributionWeight* intensityWeight) const {
  if (settings_.imageCount == 1U) {
    return accumulateImpl<CollectStatistics, 1U>(
        pressureWorkspace, intensityWorkspace, path, frequencyState, epsilon,
        diagnosticRequest, statistics, prepared, candidateRightPointIndices, intensityWeight);
  }
  if (settings_.imageCount == 2U) {
    return accumulateImpl<CollectStatistics, 2U>(
        pressureWorkspace, intensityWorkspace, path, frequencyState, epsilon,
        diagnosticRequest, statistics, prepared, candidateRightPointIndices, intensityWeight);
  }
  return accumulateImpl<CollectStatistics, 3U>(
      pressureWorkspace, intensityWorkspace, path, frequencyState, epsilon,
      diagnosticRequest, statistics, prepared, candidateRightPointIndices, intensityWeight);
}

template <bool CollectStatistics, std::size_t ImageCount>
std::optional<CartesianCervenyDiagnostic>
CartesianCervenyInfluence::accumulateImpl(
    FrequencyWorkspace* pressureWorkspace,
    IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    std::optional<CartesianCervenyDiagnosticRequest> diagnosticRequest,
    CartesianCervenyStatistics* statistics,
    const CartesianCervenyPrepared* prepared,
    std::optional<std::span<const std::size_t>> candidateRightPointIndices,
    const IntensityContributionWeight* intensityWeight) const {
  if constexpr (CollectStatistics) {
    ++statistics->rayAccumulations;
  }

  std::optional<CartesianCervenyDiagnostic> diagnostic;
  if (diagnosticRequest.has_value()) {
    diagnostic.emplace();
    diagnostic->receiverRangeIndex = diagnosticRequest->receiverRangeIndex;
    diagnostic->receiverDepthIndex = diagnosticRequest->receiverDepthIndex;
  }

  Clock::time_point precomputeBegin{};
  if constexpr (CollectStatistics) {
    precomputeBegin = Clock::now();
  }
  const std::size_t activePrefixPointCount = activePrefixOrDefault(frequencyState, path.points.size());
  const PrecomputedRayValues local = prepared == nullptr
      ? precomputeRayValues(path, soundSpeedProfile_, epsilon, activePrefixPointCount, widthMode_)
      : PrecomputedRayValues{};
  const PrecomputedRayValues& ray = prepared != nullptr ? *prepared : local;
  if constexpr (CollectStatistics) {
    statistics->activeRayPoints += activePrefixPointCount;
    statistics->precomputeSeconds +=
        elapsedSeconds(precomputeBegin, Clock::now());
  }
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
  const std::vector<double>& receiverRanges = receivers_.ranges();
  const std::vector<double>& receiverDepths = receivers_.depths();
  const std::size_t receiversPerRange = receivers_.receiversPerRange();
  // BELLHOP InfluenceCervenyCart allocates one pressure row for an irregular
  // grid but still reads Pos%Rz(iz), where iz is always one, instead of
  // Pos%Rz(ir). Preserve that behavior for CC so a paired irregular CC run
  // evaluates every range at the first depth while keeping the complete
  // coordinate vectors in the SHD header for compatibility.
  const bool irregularReceivers = receivers_.isIrregular();
  const double irregularReceiverDepth = receiverDepths.front();
  const double seaSurfaceDepth = environment_.seaSurface().depth();
  const double seabedDepth = environment_.seabed().depth();
  const double twoSeaSurfaceDepth = 2.0 * seaSurfaceDepth;
  const double twoSeabedDepth = 2.0 * seabedDepth;
  const double twoRadiusMax = 2.0 * radiusMax;
  const bool validTwoRadiusMax = std::isfinite(twoRadiusMax) && twoRadiusMax > 0.0;
  const bool canPruneDepths = !CollectStatistics && !irregularReceivers &&
                              !diagnosticRequest.has_value() &&
                              intensityWeight == nullptr &&
                              receiversPerRange > 0U && validTwoRadiusMax;
  const double minReceiverDepth = receiverDepths.front();
  const double maxReceiverDepth = receiverDepths.back();
  const std::span<std::complex<double>> pressure =
      pressureWorkspace != nullptr ? pressureWorkspace->pressure()
                                   : std::span<std::complex<double>>{};
  const std::size_t receiverRangeCount = receiverRanges.size();
  Clock::time_point hotLoopBegin{};
  // Per-receiver diagnostic scratch carries default member initializers, so
  // declaring it inside the receiver loop zeroed a few hundred bytes for every
  // receiver even though almost no run uses it.
  std::array<CartesianCervenyImageDiagnostic, 3> images;
  if constexpr (CollectStatistics) {
    hotLoopBegin = Clock::now();
  }

  const auto runScalar = [&]<bool Binary32>() {
  // nullopt means the complete reference traversal; an engaged empty span
  // means no candidates. Prepared KMAH permits skipping unrelated segments.
  const std::size_t segmentCount = candidateRightPointIndices.has_value()
      ? candidateRightPointIndices->size()
      : (activePrefixPointCount > 2U ? activePrefixPointCount - 2U : 0U);
  for (std::size_t segmentIndex = 0U; segmentIndex < segmentCount; ++segmentIndex) {
    recordInfluenceSegmentVisit();
    const std::size_t rightIndex = candidateRightPointIndices.has_value()
        ? (*candidateRightPointIndices)[segmentIndex] : segmentIndex + 2U;
    if (rightIndex < 2U || rightIndex >= activePrefixPointCount) continue;
    if constexpr (CollectStatistics) {
      ++statistics->segmentCandidates;
      ++statistics->geometrySegmentEvaluations;
    }
    const std::size_t leftIndex = rightIndex - 1U;
    const double rightAmplitude = frequencyState.points[rightIndex].amplitude;
    const double rightReflectionPhase =
        frequencyState.points[rightIndex].reflectionPhase;
    const double leftRange = path.points[leftIndex].position.range;
    const double rightRange = path.points[rightIndex].position.range;
    if (!settings_.independentPoints && rightRange > receiverRanges.back()) {
      return;
    }
    if (std::abs(rightRange - leftRange) <
        1000.0 * floatingSpacing(rightRange)) {
      continue;
    }
    // active means "may continue from this point".  The first inactive point
    // is still the terminal point retained by legacy Beam%Nsteps, so the
    // segment ending there remains eligible; only a false left endpoint
    // suppresses the geometry suffix.
    if (!frequencyState.points[leftIndex].active) {
      continue;
    }

    const std::size_t firstUpper =
        settings_.independentPoints ? 0U :
        fortranUpperRangeIndex(leftRange, receiverRanges, receiverRangeDelta_);
    const std::size_t secondUpper =
        settings_.independentPoints ? receiverRanges.size() :
        fortranUpperRangeIndex(rightRange, receiverRanges, receiverRangeDelta_);
    if (firstUpper >= secondUpper) {
      continue;
    }
    if constexpr (CollectStatistics) {
      ++statistics->eligibleSegments;
    }

    for (std::size_t oneBasedRange = firstUpper + 1U;
         oneBasedRange <= secondUpper; ++oneBasedRange) {
      if constexpr (CollectStatistics) {
        ++statistics->receiverRangeEvaluations;
        ++statistics->geometryRangeEvaluations;
      }
      const std::size_t rangeIndex = oneBasedRange - 1U;
      if (settings_.independentPoints &&
          !(receiverRanges[rangeIndex] > std::min(leftRange, rightRange) &&
            receiverRanges[rangeIndex] <= std::max(leftRange, rightRange))) {
        continue;
      }
      const double weight =
          (receiverRanges[rangeIndex] - leftRange) / (rightRange - leftRange);
      const Vec2 position = path.points[leftIndex].position +
                            weight * (path.points[rightIndex].position -
                                      path.points[leftIndex].position);
      const Vec2 slowness = path.points[leftIndex].slowness +
                            weight * (path.points[rightIndex].slowness -
                                      path.points[leftIndex].slowness);
      const double soundSpeed = path.points[leftIndex].soundSpeed +
                                weight * (path.points[rightIndex].soundSpeed -
                                          path.points[leftIndex].soundSpeed);
      if constexpr (CollectStatistics) {
        // The shared range geometry (position/slowness/sound-speed
        // interpolation) is complete; the remaining range work
        // (q/tau/gamma interpolation, guard, principal) is
        // frequency-kernel work on the prepared geometry.
        ++statistics->frequencyRangeKernelEvaluations;
      }
      const std::complex<double> q =
          ray.q[leftIndex] + weight * (ray.q[rightIndex] - ray.q[leftIndex]);
      const std::complex<double> tau =
          frequencyState.points[leftIndex].complexTravelTime +
          weight * (frequencyState.points[rightIndex].complexTravelTime -
                    frequencyState.points[leftIndex].complexTravelTime);
      const std::complex<double> gamma =
          ray.gamma[leftIndex] +
          weight * (ray.gamma[rightIndex] - ray.gamma[leftIndex]);
      if (gamma.imag() > 0.0) {
        continue;
      }

      const std::complex<double> principal =
          ratio * std::sqrt(soundSpeed * epsilonMagnitude / q);
      int finalKmah = static_cast<int>(ray.kmah[leftIndex]);
      finalKmah = updateCervenyKmah(ray.q[leftIndex], q, finalKmah, widthMode_);
      const std::complex<double> corrected =
          finalKmah < 0 ? -principal : principal;
      requireFiniteComplex(principal, "Cartesian Cerveny principal constant");
      requireFiniteComplex(corrected, "Cartesian Cerveny corrected constant");

      if (canPruneDepths) {
        const double negOGI = -angularFrequency * gamma.imag();
        const double maxDelta = maxImageDeltaDepth<ImageCount>(
            minReceiverDepth, maxReceiverDepth, position.depth,
            twoSeaSurfaceDepth, twoSeabedDepth);
        if (std::isfinite(negOGI) && negOGI >= 0.0 &&
            std::isfinite(maxDelta) && maxDelta < 1.0e150 &&
            (negOGI * (maxDelta * maxDelta)) < 1.0e300) {
          if (auto* work = currentInfluenceWork()) {
            work->receiverVisits += receiversPerRange;
          }
          double halfWidth = twoRadiusMax;
          if (negOGI > 0.0) {
            const double winHalf = std::sqrt(beamWindowSquared / negOGI);
            if (std::isfinite(winHalf)) {
              halfWidth = std::min(halfWidth, winHalf);
            }
          }
          std::array<CervenyDepthInterval, ImageCount> intervals;
          const std::size_t intervalCount = buildCervenyDepthIntervals<ImageCount>(
              receiverDepths.data(), receiversPerRange, position.depth,
              twoSeaSurfaceDepth, twoSeabedDepth, halfWidth, intervals);
          for (std::size_t iv = 0U; iv < intervalCount; ++iv) {
            for (std::size_t depthIndex = intervals[iv].begin;
                 depthIndex < intervals[iv].end; ++depthIndex) {
              const double receiverDepth = receiverDepths[depthIndex];
              const std::complex<double> imageSum =
                  evaluateImageContributions<ImageCount, false>(
                      receiverDepth, position.depth, seaSurfaceDepth,
                      seabedDepth, angularFrequency, beamWindowSquared,
                      radiusMax, slowness, tau, gamma, rightAmplitude,
                      rightReflectionPhase, nullptr);
              if (imageSum == std::complex<double>{}) {
                continue;
              }
              const std::complex<double> contribution = corrected * imageSum;
              if (!std::isfinite(contribution.real() + contribution.imag()))
                  [[unlikely]] {
                requireFiniteComplex(contribution,
                                     "Cartesian Cerveny final contribution");
              }
              if (intensityWorkspace == nullptr) {
                std::complex<double>& pressureValue =
                    pressure[depthIndex * receiverRangeCount + rangeIndex];
                const std::complex<double> updatedPressure =
                    accumulateLegacyFixed<Binary32>(pressureValue, contribution);
                if (!isUpdatedPressureFiniteFast<Binary32>(updatedPressure))
                    [[unlikely]] {
                  requireFiniteComplex(
                      updatedPressure,
                      "Cartesian Cerveny accumulated workspace pressure");
                }
                pressureValue = updatedPressure;
              } else {
                const double magnitude = std::abs(contribution);
                const double intensityIncrement = magnitude * magnitude;
                if (!std::isfinite(magnitude) ||
                    !std::isfinite(intensityIncrement) ||
                    intensityIncrement < 0.0) [[unlikely]] {
                  throwIntensityIncrementInvalid();
                }
                intensityWorkspace->addFixed<Binary32>(depthIndex, rangeIndex,
                                                       intensityIncrement);
              }
            }
          }
          continue;
        }
      }

      for (std::size_t depthIndex = 0U; depthIndex < receiversPerRange;
           ++depthIndex) {
        recordInfluenceReceiverVisit();
        if constexpr (CollectStatistics) {
          ++statistics->receiverDepthEvaluations;
          ++statistics->geometryDepthEvaluations;
        }
        const double receiverDepth = irregularReceivers
                                         ? (settings_.independentPoints ? receiverDepths[rangeIndex]
                                                                        : irregularReceiverDepth)
                                         : receiverDepths[depthIndex];
        const bool captureDiagnostic =
            diagnosticRequest.has_value() &&
            diagnosticRequest->receiverRangeIndex == rangeIndex &&
            diagnosticRequest->receiverDepthIndex == depthIndex;
        std::complex<double> imageSum{};
        if (captureDiagnostic) {
          images = {};
          for (std::size_t imageIndex = 0U; imageIndex < ImageCount;
               ++imageIndex) {
            if constexpr (CollectStatistics) {
              ++statistics->imageEvaluations;
              ++statistics->frequencyImageKernelEvaluations;
              ++statistics->geometryImageGeometryEvaluations;
            }
            const CervenyImageKind kind =
                imageIndex == 0U
                    ? CervenyImageKind::True
                    : (imageIndex == 1U ? CervenyImageKind::Surface
                                        : CervenyImageKind::Bottom);
            images[imageIndex] = evaluateImage(
                kind, receiverDepth, position.depth, seaSurfaceDepth,
                seabedDepth, angularFrequency, beamWindowSquared, radiusMax,
                slowness, tau, gamma, rightAmplitude, rightReflectionPhase);
            if constexpr (CollectStatistics) {
              if (!images[imageIndex].windowPassed) {
                ++statistics->windowRejections;
              } else if (images[imageIndex].hermiteTaper == 0.0) {
                ++statistics->taperRejections;
              } else if (images[imageIndex].contribution !=
                         std::complex<double>{}) {
                ++statistics->nonzeroImageContributions;
              }
            }
            imageSum += images[imageIndex].contribution;
          }
        } else {
          imageSum = evaluateImageContributions<ImageCount, CollectStatistics>(
              receiverDepth, position.depth, seaSurfaceDepth, seabedDepth,
              angularFrequency, beamWindowSquared, radiusMax, slowness, tau,
              gamma, rightAmplitude, rightReflectionPhase, statistics);
        }
        const std::complex<double> contribution = corrected * imageSum;
        if (!std::isfinite(contribution.real() + contribution.imag())) [[unlikely]] {
          requireFiniteComplex(contribution,
                               "Cartesian Cerveny final contribution");
        }
        double intensityIncrement = 0.0;
        if (intensityWorkspace == nullptr) {
          std::complex<double>& pressureValue =
              pressure[depthIndex * receiverRangeCount + rangeIndex];
          const std::complex<double> updatedPressure =
              accumulateLegacyFixed<Binary32>(pressureValue, contribution);
          if (!isUpdatedPressureFiniteFast<Binary32>(updatedPressure)) [[unlikely]] {
            requireFiniteComplex(
                updatedPressure,
                "Cartesian Cerveny accumulated workspace pressure");
          }
          pressureValue = updatedPressure;
        } else {
          // BELLHOP coherently sums the true/surface/bottom images for one
          // beam, forms ABS(z)**2, and only then adds power from different
          // beams. std::norm is intentionally avoided because its rounding
          // and overflow path differs from ABS followed by multiplication.
          const double magnitude = std::abs(contribution);
          intensityIncrement = magnitude * magnitude;
          if (!std::isfinite(magnitude) || !std::isfinite(intensityIncrement) ||
              intensityIncrement < 0.0) [[unlikely]] {
            throwIntensityIncrementInvalid();
          }
          intensityIncrement = applyIntensityContributionWeight(intensityIncrement,
              intensityWeight, leftIndex, rightIndex,
              intensityWeight != nullptr ? std::atan2(slowness.depth, slowness.range) : 0.0);
          intensityWorkspace->addFixed<Binary32>(depthIndex, rangeIndex, intensityIncrement);
        }

        if (captureDiagnostic) {
          ++diagnostic->evaluationCount;
          if (diagnostic->evaluationCount == 1U) {
            diagnostic->evaluated = true;
            diagnostic->leftPointIndex = leftIndex;
            diagnostic->rightPointIndex = rightIndex;
            diagnostic->kmahLeft = ray.kmah[leftIndex];
            diagnostic->kmahFinal = finalKmah;
            diagnostic->interpolationWeight = weight;
            diagnostic->interpolatedPosition = position;
            diagnostic->interpolatedSlowness = slowness;
            diagnostic->interpolatedSoundSpeed = soundSpeed;
            diagnostic->rightAmplitude = rightAmplitude;
            diagnostic->rightPhase = rightReflectionPhase;
            diagnostic->epsilonLeft = epsilon;
            diagnostic->pLeft = path.points[leftIndex].dynamicP[0U] +
                                epsilon * path.points[leftIndex].dynamicP[1U];
            diagnostic->pRight = path.points[rightIndex].dynamicP[0U] +
                                 epsilon * path.points[rightIndex].dynamicP[1U];
            diagnostic->qLeft = ray.q[leftIndex];
            diagnostic->qRight = ray.q[rightIndex];
            diagnostic->qInterpolated = q;
            diagnostic->tauInterpolated = tau;
            diagnostic->gammaLeft = ray.gamma[leftIndex];
            diagnostic->gammaRight = ray.gamma[rightIndex];
            diagnostic->gammaInterpolated = gamma;
            diagnostic->constantPrincipal = principal;
            diagnostic->constantCorrected = corrected;
            diagnostic->images = images;
            diagnostic->rawImageSum = imageSum;
            diagnostic->finalContribution = contribution;
            diagnostic->intensityIncrement = intensityIncrement;
          }
        }
      }
    }
  }
  };
  if (binary32Accumulation()) {
    runScalar.template operator()<true>();
  } else {
    runScalar.template operator()<false>();
  }
  if constexpr (CollectStatistics) {
    statistics->hotLoopSeconds += elapsedSeconds(hotLoopBegin, Clock::now());
  }
  return diagnostic;
}

std::optional<CartesianCervenyDiagnostic> CartesianCervenyInfluence::accumulate(
    FrequencyWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    std::optional<CartesianCervenyDiagnosticRequest> diagnosticRequest,
    CartesianCervenyStatistics* statistics) const {
  if (statistics != nullptr) {
    const Clock::time_point validationBegin = Clock::now();
    validateAccumulateInput(&workspace, nullptr, path, frequencyState, epsilon,
                            receivers_, widthMode_, diagnosticRequest);
    statistics->validatedRayPoints += path.points.size();
    statistics->validatedWorkspaceValues += workspace.pressure().size();
    statistics->validationSeconds +=
        elapsedSeconds(validationBegin, Clock::now());
    const auto diagnostic = accumulateWithImageCount<true>(
        &workspace, nullptr, path, frequencyState, epsilon, diagnosticRequest,
        statistics);
    const Clock::time_point outputValidationBegin = Clock::now();
    validateWorkspacePressure(workspace,
                              "Cartesian Cerveny computed workspace pressure");
    statistics->validatedWorkspaceValues += workspace.pressure().size();
    statistics->validationSeconds +=
        elapsedSeconds(outputValidationBegin, Clock::now());
    return diagnostic;
  }

  validateAccumulateInput(&workspace, nullptr, path, frequencyState, epsilon,
                          receivers_, widthMode_, diagnosticRequest);
  const auto diagnostic =
      accumulateWithImageCount<false>(&workspace, nullptr, path, frequencyState,
                                      epsilon, diagnosticRequest, nullptr);
  validateWorkspacePressure(workspace,
                            "Cartesian Cerveny computed workspace pressure");
  return diagnostic;
}

std::optional<CartesianCervenyDiagnostic>
CartesianCervenyInfluence::accumulateIntensity(
    IntensityWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    std::optional<CartesianCervenyDiagnosticRequest> diagnosticRequest,
    CartesianCervenyStatistics* statistics) const {
  if (statistics != nullptr) {
    const Clock::time_point validationBegin = Clock::now();
    validateAccumulateInput(nullptr, &workspace, path, frequencyState, epsilon,
                            receivers_, widthMode_, diagnosticRequest);
    statistics->validatedRayPoints += path.points.size();
    statistics->validatedWorkspaceValues += workspace.intensity().size();
    statistics->validationSeconds +=
        elapsedSeconds(validationBegin, Clock::now());
    const auto diagnostic = accumulateWithImageCount<true>(
        nullptr, &workspace, path, frequencyState, epsilon, diagnosticRequest,
        statistics);
    const Clock::time_point outputValidationBegin = Clock::now();
    validateWorkspaceIntensity(
        workspace, "Cartesian Cerveny computed workspace intensity");
    statistics->validatedWorkspaceValues += workspace.intensity().size();
    statistics->validationSeconds +=
        elapsedSeconds(outputValidationBegin, Clock::now());
    return diagnostic;
  }

  validateAccumulateInput(nullptr, &workspace, path, frequencyState, epsilon,
                          receivers_, widthMode_, diagnosticRequest);
  const auto diagnostic =
      accumulateWithImageCount<false>(nullptr, &workspace, path, frequencyState,
                                      epsilon, diagnosticRequest, nullptr);
  validateWorkspaceIntensity(workspace,
                             "Cartesian Cerveny computed workspace intensity");
  return diagnostic;
}

std::optional<CartesianCervenyDiagnostic>
CartesianCervenyInfluence::accumulatePrevalidated(
    FrequencyWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    CartesianCervenyStatistics* statistics) const {
  if (statistics != nullptr) {
    const Clock::time_point validationBegin = Clock::now();
    validatePrevalidatedInput(&workspace, nullptr, path, frequencyState,
                              epsilon, receivers_, widthMode_);
    statistics->validationSeconds +=
        elapsedSeconds(validationBegin, Clock::now());
    return accumulateWithImageCount<true>(&workspace, nullptr, path,
                                          frequencyState, epsilon, std::nullopt,
                                          statistics);
  }

  validatePrevalidatedInput(&workspace, nullptr, path, frequencyState, epsilon,
                            receivers_, widthMode_);
  return accumulateWithImageCount<false>(&workspace, nullptr, path,
                                         frequencyState, epsilon, std::nullopt,
                                         nullptr);
}

std::optional<CartesianCervenyDiagnostic>
CartesianCervenyInfluence::accumulateIntensityPrevalidated(
    IntensityWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    CartesianCervenyStatistics* statistics) const {
  if (statistics != nullptr) {
    const Clock::time_point validationBegin = Clock::now();
    validatePrevalidatedInput(nullptr, &workspace, path, frequencyState,
                              epsilon, receivers_, widthMode_);
    statistics->validationSeconds +=
        elapsedSeconds(validationBegin, Clock::now());
    return accumulateWithImageCount<true>(nullptr, &workspace, path,
                                          frequencyState, epsilon, std::nullopt,
                                          statistics);
  }

  validatePrevalidatedInput(nullptr, &workspace, path, frequencyState, epsilon,
                            receivers_, widthMode_);
  return accumulateWithImageCount<false>(nullptr, &workspace, path,
                                         frequencyState, epsilon, std::nullopt,
                                         nullptr);
}

bool CartesianCervenyInfluence::accumulateFusedPrevalidated(
    FusedPressureWorkspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::span<const std::complex<double>> epsilons, std::size_t rangeBegin,
    std::size_t rangeEnd, CartesianCervenyStatistics* statistics,
    CartesianCervenyFusedScratch* suppliedScratch) const {
  if (settings_.independentPoints) {
    throw ValidationError("independent Cerveny points require scalar accumulation");
  }
  if (statistics != nullptr) {
    if (settings_.imageCount == 1U) {
      return accumulateFusedImpl<false, true, 1U>(workspace, frequencies, path,
                                           frequencyStates, epsilons,
                                           rangeBegin, rangeEnd, statistics, suppliedScratch);
    }
    if (settings_.imageCount == 2U) {
      return accumulateFusedImpl<false, true, 2U>(workspace, frequencies, path,
                                           frequencyStates, epsilons,
                                           rangeBegin, rangeEnd, statistics, suppliedScratch);
    }
    return accumulateFusedImpl<false, true, 3U>(workspace, frequencies, path,
                                         frequencyStates, epsilons, rangeBegin,
                                         rangeEnd, statistics, suppliedScratch);
  }
  if (settings_.imageCount == 1U) {
    return accumulateFusedImpl<false, false, 1U>(workspace, frequencies, path,
                                          frequencyStates, epsilons, rangeBegin,
                                          rangeEnd, nullptr, suppliedScratch);
  }
  if (settings_.imageCount == 2U) {
    return accumulateFusedImpl<false, false, 2U>(workspace, frequencies, path,
                                          frequencyStates, epsilons, rangeBegin,
                                          rangeEnd, nullptr, suppliedScratch);
  }
  return accumulateFusedImpl<false, false, 3U>(workspace, frequencies, path,
                                        frequencyStates, epsilons, rangeBegin,
                                        rangeEnd, nullptr, suppliedScratch);
}

bool CartesianCervenyInfluence::accumulateFusedIntensityPrevalidated(
    FusedIntensityWorkspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::span<const std::complex<double>> epsilons, std::size_t rangeBegin,
    std::size_t rangeEnd, CartesianCervenyStatistics* statistics,
    CartesianCervenyFusedScratch* suppliedScratch) const {
  if (settings_.independentPoints) {
    throw ValidationError("independent Cerveny points require scalar accumulation");
  }
  if (statistics != nullptr) {
    if (settings_.imageCount == 1U) {
      return accumulateFusedImpl<true, true, 1U>(
          workspace, frequencies, path, frequencyStates, epsilons, rangeBegin,
          rangeEnd, statistics, suppliedScratch);
    }
    if (settings_.imageCount == 2U) {
      return accumulateFusedImpl<true, true, 2U>(
          workspace, frequencies, path, frequencyStates, epsilons, rangeBegin,
          rangeEnd, statistics, suppliedScratch);
    }
    return accumulateFusedImpl<true, true, 3U>(
        workspace, frequencies, path, frequencyStates, epsilons, rangeBegin,
        rangeEnd, statistics, suppliedScratch);
  }
  if (settings_.imageCount == 1U) {
    return accumulateFusedImpl<true, false, 1U>(
        workspace, frequencies, path, frequencyStates, epsilons, rangeBegin,
        rangeEnd, nullptr, suppliedScratch);
  }
  if (settings_.imageCount == 2U) {
    return accumulateFusedImpl<true, false, 2U>(
        workspace, frequencies, path, frequencyStates, epsilons, rangeBegin,
        rangeEnd, nullptr, suppliedScratch);
  }
  return accumulateFusedImpl<true, false, 3U>(workspace, frequencies, path,
                                                 frequencyStates, epsilons,
                                                 rangeBegin, rangeEnd, nullptr, suppliedScratch);
}

void CartesianCervenyInfluence::validateFusedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> states,
    std::span<const std::complex<double>> epsilons) const {
  if (frequencies.empty() || frequencies.size() != states.size() ||
      frequencies.size() != epsilons.size()) {
    throw ValidationError("fused Cartesian Cerveny ray lane dimensions are invalid");
  }
  for (std::size_t lane = 0U; lane < frequencies.size(); ++lane) {
    validateFusedPrevalidatedInput(frequencies[lane], path, states[lane],
                                   epsilons[lane], widthMode_);
  }
}

void CartesianCervenyInfluence::validateFusedProjectedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> states,
    std::span<const std::complex<double>> epsilons) const {
  if (frequencies.empty() || frequencies.size() != states.size() ||
      frequencies.size() != epsilons.size()) {
    throw ValidationError(
        "fused Cartesian Cerveny influence requires workspace, frequency, "
        "frequency-state, and epsilon dimensions of equal size");
  }
  if (path.points.empty()) {
    throw ValidationError(
        "prevalidated Cartesian Cerveny geometry and frequency-state "
        "point counts must match");
  }
  for (std::size_t lane = 0U; lane < frequencies.size(); ++lane) {
    const RayFrequencyState& state = states[lane];
    if (!frequencyStateMatches(state, path.points.size(), true)) {
      throw ValidationError(
          "prevalidated Cartesian Cerveny geometry and frequency-state "
          "point counts must match");
    }
    if (frequencies[lane] != state.frequency) {
      throw ValidationError(
          "prevalidated Cartesian Cerveny workspace and ray frequencies "
          "must match");
    }
    if (!state.points.front().active) {
      throw ValidationError(
          "fused Cartesian Cerveny source frequency point must be active");
    }
    const std::complex<double> epsilon = epsilons[lane];
    requireFiniteComplex(epsilon, "Cartesian Cerveny epsilon");
    if (widthMode_ == BeamWidthMode::Wkb && epsilon.imag() != 0.0) {
      throw ValidationError("Cartesian Cerveny WKB epsilon must be real");
    }
    if (widthMode_ != BeamWidthMode::Wkb &&
        (epsilon.real() != 0.0 || epsilon.imag() <= 0.0)) {
      throw ValidationError(
          "Cartesian Cerveny F/M epsilon must be positive imaginary");
    }
  }
}

void CartesianCervenyInfluence::prepareFusedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> states,
    std::span<const std::complex<double>> epsilons,
    const FusedCervenyEpsilonInputs& epsilonInputs,
    CartesianCervenyFusedPreparation& result,
    std::vector<CartesianCervenyFusedGeometryPoint>& geometry,
    bool rayInputsPrevalidated) const {
  result.isSharedReady = false;
  if (epsilonInputs.widthMode != widthMode_ || fusedProfileIdentity_ == nullptr)
    throw ValidationError("Cartesian Cerveny shared preparation requires the kernel's width and profile");
  if (rayInputsPrevalidated) {
    validateFusedProjectedRay(frequencies, path, states, epsilons);
  } else {
    validateFusedRay(frequencies, path, states, epsilons);
  }
  populateFusedRay(frequencies, path, states, epsilons, result, geometry);
  result.epsilonInputs = epsilonInputs;
  result.isSharedReady = true;
}

void CartesianCervenyInfluence::attachSharedFusedPreparation(
    CartesianCervenyFusedScratch& scratch, const FusedCervenyEpsilonInputs& epsilonInputs,
    const CartesianCervenyFusedPreparation* prepared) {
  if (prepared != nullptr && prepared->epsilonInputs != epsilonInputs)
    throw ValidationError("shared Cartesian Cerveny preparation does not match epsilon inputs");
  scratch.sharedPreparation = prepared;
}

void CartesianCervenyInfluence::setFusedRayPrevalidated(
    CartesianCervenyFusedScratch& scratch, bool prevalidated) noexcept {
  scratch.rayInputsPrevalidated = prevalidated;
}

void CartesianCervenyInfluence::populateFusedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> frequencyStates,
    std::span<const std::complex<double>> epsilons,
    CartesianCervenyFusedPreparation& result,
    std::vector<CartesianCervenyFusedGeometryPoint>& geometry) const {
  const auto frequencyCount = frequencies.size();
  const auto resizeExact = [](auto& vec, std::size_t n) {
    if (n > vec.capacity()) vec.reserve(n);
    vec.resize(n);
  };
  auto& activePrefixPointCount = result.activePrefixPointCount;
  resizeExact(activePrefixPointCount, frequencyCount);
  auto& angularFrequency = result.angularFrequency;
  resizeExact(angularFrequency, frequencyCount);
  auto& radiusMax = result.radiusMax;
  resizeExact(radiusMax, frequencyCount);
  auto& epsilonMagnitude = result.epsilonMagnitude;
  resizeExact(epsilonMagnitude, frequencyCount);
  std::size_t maximumPrefixPointCount = 0U;
  for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
       ++frequencyIndex) {
    const auto prefixPointCount =
        activePrefixOrDefault(frequencyStates[frequencyIndex], path.points.size());
    activePrefixPointCount[frequencyIndex] = prefixPointCount;
    maximumPrefixPointCount =
        std::max(maximumPrefixPointCount, prefixPointCount);
    angularFrequency[frequencyIndex] =
        2.0 * std::numbers::pi * frequencyStates[frequencyIndex].frequency;
    radiusMax[frequencyIndex] = 30.0 * path.points.front().soundSpeed /
                                frequencyStates[frequencyIndex].frequency;
    epsilonMagnitude[frequencyIndex] = std::abs(epsilons[frequencyIndex]);
  }
  prepareFusedGeometry(path, soundSpeedProfile_, maximumPrefixPointCount, geometry);
  const std::size_t fusedValueCount = maximumPrefixPointCount * frequencyCount;
  auto& ray = result.ray;
  ray.frequencyCount = frequencyCount;
  resizeExact(ray.q, fusedValueCount);
  resizeExact(ray.gamma, fusedValueCount);
  resizeExact(ray.kmah, fusedValueCount);
  for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
       ++frequencyIndex) {
    // Preserve the existing ascending-frequency, ascending-point evaluation
    // sequence and each frequency's own prefix. Rectangular inactive tails
    // are storage only and are never read by the fused hot-loop gates.
    precomputeFusedRayValuesForFrequency(path, geometry,
                                         epsilons[frequencyIndex],
                                         activePrefixPointCount[frequencyIndex],
                                         widthMode_, frequencyIndex, ray);
  }
  result.unionPrefix = maximumPrefixPointCount;
  result.widthMode = widthMode_;
  result.profileIdentity = fusedProfileIdentity_;
  result.bind(path, frequencies, frequencyStates);
}

// Fused multifrequency kernel. Per fixed frequency the arithmetic reproduces
// accumulateImpl exactly: shared segment/range/image geometry is computed once
// per ray (frequency-independent by construction), while every frequency-local
// quantity (epsilon, p/q/gamma/KMAH, tau, principal/corrected, omega,
// radiusMax, window, taper, phase, exponential, reflection amplitude/phase) is
// evaluated per frequency with the same expressions as the per-frequency
// kernel. Returns false on the shared early range exit.
template <bool IntensityPayload, bool CollectStatistics, std::size_t ImageCount,
          typename Workspace>
bool CartesianCervenyInfluence::accumulateFusedImpl(
    Workspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::span<const std::complex<double>> epsilons, std::size_t rangeBegin,
    std::size_t rangeEnd, CartesianCervenyStatistics* statistics,
    CartesianCervenyFusedScratch* suppliedScratch) const {
  static_assert(ImageCount >= 1U && ImageCount <= 3U);
  CartesianCervenyFusedScratch localScratch;
  auto& scratch = suppliedScratch ? *suppliedScratch : localScratch;
  const std::size_t frequencyCount = frequencyStates.size();
  if (frequencyCount == 0U) {
    throw ValidationError(
        "fused Cartesian Cerveny influence requires at least one frequency");
  }
  if (workspace.frequencyCount() != frequencyCount ||
      frequencies.size() != frequencyCount ||
      (scratch.sharedPreparation == nullptr && epsilons.size() != frequencyCount)) {
    throw ValidationError(
        "fused Cartesian Cerveny influence requires workspace, frequency, "
        "frequency-state, and epsilon dimensions of equal size");
  }
  if (workspace.depthCount() != receivers_.receiversPerRange() ||
      workspace.rangeCount() != receivers_.rangeCount()) {
    throw ValidationError(
        "fused Cartesian Cerveny workspace and receiver-grid sizes must "
        "match");
  }
  if (rangeBegin >= rangeEnd || rangeEnd > workspace.rangeCount()) {
    throw ValidationError("fused Cartesian Cerveny range partition is invalid");
  }
  if constexpr (CollectStatistics) {
    // One fused ray call covers Nf per-(ray, frequency) accumulations.
    statistics->rayAccumulations += frequencyCount;
  }
  const auto* shared = scratch.sharedPreparation;
  if (shared != nullptr) {
    if (!shared->matches(path, frequencies, frequencyStates) ||
        fusedProfileIdentity_ == nullptr || shared->profileIdentity != fusedProfileIdentity_ ||
        shared->widthMode != widthMode_ || shared->ray.frequencyCount != frequencyCount ||
        shared->activePrefixPointCount.size() != frequencyCount ||
        shared->angularFrequency.size() != frequencyCount ||
        shared->radiusMax.size() != frequencyCount ||
        shared->epsilonMagnitude.size() != frequencyCount ||
        shared->ray.q.size() != shared->unionPrefix * frequencyCount ||
        shared->ray.kmah.size() != shared->ray.q.size() ||
        shared->ray.gamma.size() != shared->ray.q.size())
      throw ValidationError("shared Cartesian Cerveny preparation does not match ray or kernel");
  } else {
    if (!scratch.rayInputsPrevalidated) {
      Clock::time_point validationBegin{};
      if constexpr (CollectStatistics) validationBegin = Clock::now();
      validateFusedRay(frequencies, path, frequencyStates, epsilons);
      if constexpr (CollectStatistics)
        statistics->validationSeconds += elapsedSeconds(validationBegin, Clock::now());
    }
    Clock::time_point precomputeBegin{};
    if constexpr (CollectStatistics) precomputeBegin = Clock::now();
    populateFusedRay(frequencies, path, frequencyStates, epsilons,
                     scratch.localPreparation, scratch.geometry);
    if constexpr (CollectStatistics)
      statistics->precomputeSeconds += elapsedSeconds(precomputeBegin, Clock::now());
  }
  const CartesianCervenyFusedPreparation& prepared =
      shared ? *shared : scratch.localPreparation;
  const auto& activePrefixPointCount = prepared.activePrefixPointCount;
  const auto& angularFrequency = prepared.angularFrequency;
  const auto& radiusMax = prepared.radiusMax;
  const auto& epsilonMagnitude = prepared.epsilonMagnitude;
  const auto& ray = prepared.ray;
  if constexpr (CollectStatistics)
    for (const auto prefix : activePrefixPointCount) statistics->activeRayPoints += prefix;
  const double beamWindowSquared = static_cast<double>(settings_.beamWindow) *
                                   static_cast<double>(settings_.beamWindow);
  const double ratio = sourceGeometry_ == SourceGeometry::Line
                           ? 1.0
                           : std::sqrt(std::abs(std::cos(path.launchAngle)));
  const std::vector<double>& receiverRanges = receivers_.ranges();
  const std::vector<double>& receiverDepths = receivers_.depths();
  const std::size_t receiversPerRange = receivers_.receiversPerRange();
  // Irregular CC runs evaluate every range at the first depth (matching
  // BELLHOP and the per-frequency kernel). Fused scope rejects irregular grids
  // upstream anyway.
  const bool irregularReceivers = receivers_.isIrregular();
  const double irregularReceiverDepth = receiverDepths.front();
  const double seaSurfaceDepth = environment_.seaSurface().depth();
  const double seabedDepth = environment_.seabed().depth();
  const std::size_t unionPrefix = prepared.unionPrefix;
  // O(Nf) kernel-local scratch, rewritten per segment/range/depth.
  auto& activeMask = scratch.activeMask;
  activeMask.assign(frequencyCount, 0U);
  auto& rangeEligible = scratch.rangeEligible;
  rangeEligible.assign(frequencyCount, 0U);
  auto& imageSum = scratch.imageSum;
  imageSum.resize(frequencyCount);
  auto& eligibleLanes = scratch.eligibleLanes;
  auto& laneHit = scratch.laneHit;
  auto& negOmegaGammaImag = scratch.negOmegaGammaImag;
  auto& twoRadiusMax = scratch.twoRadiusMax;
  auto& rightAmplitude = scratch.rightAmplitude;
  auto& rightReflectionPhase = scratch.rightReflectionPhase;
  auto& q = scratch.q;
  auto& tau = scratch.tau;
  auto& gamma = scratch.gamma;
  auto& principal = scratch.principal;
  auto& corrected = scratch.corrected;
  auto& rangeLanes = scratch.rangeLanes;
  if constexpr (CollectStatistics) {
    eligibleLanes.reserve(frequencyCount);
    negOmegaGammaImag.resize(frequencyCount);
    twoRadiusMax.resize(frequencyCount);
    rightAmplitude.resize(frequencyCount);
    rightReflectionPhase.resize(frequencyCount);
    q.resize(frequencyCount);
    tau.resize(frequencyCount);
    gamma.resize(frequencyCount);
    principal.resize(frequencyCount);
    corrected.resize(frequencyCount);
  } else {
    laneHit.resize(frequencyCount);
    rangeLanes.reserve(frequencyCount);
  }
  Clock::time_point hotLoopBegin{};
  if constexpr (CollectStatistics) {
    hotLoopBegin = Clock::now();
  }

  const std::size_t firstPartitionRange = rangeBegin + 1U;
  const std::size_t lastPartitionRange = rangeEnd;
  const double twoSeaSurfaceDepth = 2.0 * seaSurfaceDepth;
  const double twoSeabedDepth = 2.0 * seabedDepth;
  const double minReceiverDepth = receiverDepths.front();
  const double maxReceiverDepth = receiverDepths.back();
  bool finishedNormally = true;

  const auto runFused = [&]<bool Binary32>() {
  for (std::size_t rightIndex = 2U; rightIndex < unionPrefix; ++rightIndex) {
    recordInfluenceSegmentVisit();
    if constexpr (CollectStatistics) {
      ++statistics->segmentCandidates;
      ++statistics->geometrySegmentEvaluations;
    }
    const std::size_t leftIndex = rightIndex - 1U;
    const std::size_t leftFlatOffset = leftIndex * frequencyCount;
    const std::size_t rightFlatOffset = rightIndex * frequencyCount;
    const double leftRange = path.points[leftIndex].position.range;
    const double rightRange = path.points[rightIndex].position.range;
    if (rightRange > receiverRanges.back()) {
      finishedNormally = false;
      return;
    }
    if (std::abs(rightRange - leftRange) <
        1000.0 * floatingSpacing(rightRange)) {
      continue;
    }
    const std::size_t firstUpper =
        fortranUpperRangeIndex(leftRange, receiverRanges, receiverRangeDelta_);
    const std::size_t secondUpper =
        fortranUpperRangeIndex(rightRange, receiverRanges, receiverRangeDelta_);
    if (firstUpper >= secondUpper) {
      continue;
    }
    const std::size_t firstRange =
        std::max(firstUpper + 1U, firstPartitionRange);
    const std::size_t lastRange = std::min(secondUpper, lastPartitionRange);
    if constexpr (!CollectStatistics) {
      if (firstRange > lastRange) {
        continue;
      }
    }
    bool anyActive = false;
    for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
         ++frequencyIndex) {
      // Loop-bound + left-endpoint gate, exactly the per-frequency kernel's
      // segment conditions for that frequency (a false left endpoint
      // suppresses the geometry suffix; segments beyond a frequency's prefix
      // are gated out as the per-frequency loop bound gated them).
      const std::uint8_t active =
          (rightIndex < activePrefixPointCount[frequencyIndex] &&
           frequencyStates[frequencyIndex].points[leftIndex].active)
              ? 1U
              : 0U;
      activeMask[frequencyIndex] = active;
      anyActive = anyActive || (active != 0U);
    }
    if (!anyActive) {
      continue;
    }
    if constexpr (CollectStatistics) {
      ++statistics->eligibleSegments;
    }

    for (std::size_t oneBasedRange = firstRange; oneBasedRange <= lastRange;
         ++oneBasedRange) {
      if constexpr (CollectStatistics) {
        ++statistics->receiverRangeEvaluations;
        ++statistics->geometryRangeEvaluations;
      }
      const std::size_t rangeIndex = oneBasedRange - 1U;
      const double weight =
          (receiverRanges[rangeIndex] - leftRange) / (rightRange - leftRange);
      const Vec2 position = path.points[leftIndex].position +
                            weight * (path.points[rightIndex].position -
                                      path.points[leftIndex].position);
      const Vec2 slowness = path.points[leftIndex].slowness +
                            weight * (path.points[rightIndex].slowness -
                                      path.points[leftIndex].slowness);
      const double soundSpeed = path.points[leftIndex].soundSpeed +
                                weight * (path.points[rightIndex].soundSpeed -
                                          path.points[leftIndex].soundSpeed);
      if constexpr (CollectStatistics) {
        eligibleLanes.clear();
      } else {
        rangeLanes.clear();
      }
      double minNegOmegaGammaImag = std::numeric_limits<double>::infinity();
      double maxNegOmegaGammaImag = 0.0;
      double maxTwoRadiusMax = 0.0;
      bool envelopeValid = true;
      for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
           ++frequencyIndex) {
        rangeEligible[frequencyIndex] = activeMask[frequencyIndex];
        if (rangeEligible[frequencyIndex] == 0U) {
          continue;
        }
        if constexpr (CollectStatistics) {
          // Counted for every active frequency at this range, including
          // frequencies the gamma guard below then rejects.
          ++statistics->frequencyRangeKernelEvaluations;
        }
        const std::size_t leftFlatIndex = leftFlatOffset + frequencyIndex;
        const std::size_t rightFlatIndex = rightFlatOffset + frequencyIndex;
        const std::complex<double> qF =
            ray.q[leftFlatIndex] +
            weight * (ray.q[rightFlatIndex] - ray.q[leftFlatIndex]);
        const std::complex<double> tauF =
            frequencyStates[frequencyIndex].points[leftIndex].complexTravelTime +
            weight * (frequencyStates[frequencyIndex]
                          .points[rightIndex]
                          .complexTravelTime -
                      frequencyStates[frequencyIndex]
                          .points[leftIndex]
                          .complexTravelTime);
        const std::complex<double> gammaF =
            ray.gamma[leftFlatIndex] +
            weight * (ray.gamma[rightFlatIndex] - ray.gamma[leftFlatIndex]);
        if (gammaF.imag() > 0.0) {
          rangeEligible[frequencyIndex] = 0U;
          continue;
        }

        const std::complex<double> principalF =
            ratio * std::sqrt(soundSpeed * epsilonMagnitude[frequencyIndex] / qF);
        int finalKmah = static_cast<int>(ray.kmah[leftFlatIndex]);
        finalKmah = updateCervenyKmah(ray.q[leftFlatIndex], qF, finalKmah,
                                      widthMode_);
        const std::complex<double> correctedF =
            finalKmah < 0 ? -principalF : principalF;
        requireFiniteComplex(principalF, "Cartesian Cerveny principal constant");
        requireFiniteComplex(correctedF, "Cartesian Cerveny corrected constant");
        const double negOGI = -angularFrequency[frequencyIndex] * gammaF.imag();
        const double twoRMax = 2.0 * radiusMax[frequencyIndex];
        const double rightAmp =
            frequencyStates[frequencyIndex].points[rightIndex].amplitude;
        const double rightReflPhase =
            frequencyStates[frequencyIndex].points[rightIndex].reflectionPhase;
        if constexpr (!CollectStatistics) {
          if (!std::isfinite(negOGI) || negOGI < 0.0 ||
              !std::isfinite(twoRMax) || twoRMax <= 0.0) {
            envelopeValid = false;
          } else {
            minNegOmegaGammaImag = std::min(minNegOmegaGammaImag, negOGI);
            maxNegOmegaGammaImag = std::max(maxNegOmegaGammaImag, negOGI);
            maxTwoRadiusMax = std::max(maxTwoRadiusMax, twoRMax);
          }
          rangeLanes.push_back(CartesianCervenyRangeLane{
              .frequencyIndex = frequencyIndex,
              .angularFrequency = angularFrequency[frequencyIndex],
              .radiusMax = radiusMax[frequencyIndex],
              .twoRadiusMax = twoRMax,
              .negOmegaGammaImag = negOGI,
              .rightAmplitude = rightAmp,
              .rightReflectionPhase = rightReflPhase,
              .tau = tauF,
              .gamma = gammaF,
              .corrected = correctedF});
        } else {
          q[frequencyIndex] = qF;
          tau[frequencyIndex] = tauF;
          gamma[frequencyIndex] = gammaF;
          principal[frequencyIndex] = principalF;
          corrected[frequencyIndex] = correctedF;
          negOmegaGammaImag[frequencyIndex] = negOGI;
          twoRadiusMax[frequencyIndex] = twoRMax;
          rightAmplitude[frequencyIndex] = rightAmp;
          rightReflectionPhase[frequencyIndex] = rightReflPhase;
          eligibleLanes.push_back(frequencyIndex);
        }
      }
      if constexpr (!CollectStatistics) {
        if (rangeLanes.empty()) {
          continue;
        }
        if (!envelopeValid) {
          minNegOmegaGammaImag = 0.0;
          maxTwoRadiusMax = std::numeric_limits<double>::infinity();
        }
        const std::size_t laneCount = rangeLanes.size();
        const CartesianCervenyRangeLane* const lanes = rangeLanes.data();

        const auto processDepth = [&]<bool Pruned>(std::size_t depthIndex)
            __attribute__((always_inline)) {
          const double receiverDepth = irregularReceivers
                                           ? irregularReceiverDepth
                                           : receiverDepths[depthIndex];
          bool anyDepthHit = false;
          for (std::size_t imageIndex = 0U; imageIndex < ImageCount;
               ++imageIndex) {
            double deltaDepth = 0.0;
            double polarity = 1.0;
            if (imageIndex == 0U) {
              deltaDepth = receiverDepth - position.depth;
            } else if (imageIndex == 1U) {
              deltaDepth =
                  (-receiverDepth + twoSeaSurfaceDepth) - position.depth;
              polarity = -1.0;
            } else {
              deltaDepth = (-receiverDepth + twoSeabedDepth) - position.depth;
            }
            const double deltaSquared = deltaDepth * deltaDepth;
            if constexpr (Pruned) {
              if (minNegOmegaGammaImag * deltaSquared >= beamWindowSquared ||
                  std::abs(deltaDepth) >= maxTwoRadiusMax) {
                continue;
              }
            }
            const double slownessDeltaDepth = slowness.depth * deltaDepth;
            for (std::size_t k = 0U; k < laneCount; ++k) {
              const CartesianCervenyRangeLane& lane = lanes[k];
              const double windowMetric = lane.negOmegaGammaImag * deltaSquared;
              requireFinite(windowMetric, "Cartesian Cerveny window metric");
              if (windowMetric >= beamWindowSquared) {
                continue;
              }
              const double taper = cervenyHermiteTaperUnchecked(
                  deltaDepth, lane.radiusMax, lane.twoRadiusMax);
              if (taper == 0.0) {
                continue;
              }
              const std::complex<double> phaseArgument =
                  lane.angularFrequency *
                      (lane.tau + slownessDeltaDepth +
                       lane.gamma * deltaSquared) -
                  lane.rightReflectionPhase;
              const std::complex<double> contribution =
                  polarity * lane.rightAmplitude * taper *
                  negativeImaginaryExponential(phaseArgument);
              if (!std::isfinite(contribution.real() + contribution.imag()))
                  [[unlikely]] {
                requireFiniteComplex(contribution,
                                     "Cartesian Cerveny image contribution");
              }
              if (!anyDepthHit) {
                for (std::size_t j = 0U; j < laneCount; ++j) {
                  imageSum[j] = std::complex<double>{};
                  laneHit[j] = 0U;
                }
                anyDepthHit = true;
              }
              imageSum[k] += contribution;
              laneHit[k] = 1U;
            }
          }
          if (!anyDepthHit) {
            return;
          }
          auto payloadCell = workspace.cell(rangeIndex, depthIndex);
          for (std::size_t k = 0U; k < laneCount; ++k) {
            if (laneHit[k] == 0U) {
              continue;
            }
            const CartesianCervenyRangeLane& lane = lanes[k];
            const std::complex<double> frequencyContribution =
                lane.corrected * imageSum[k];
            if (!std::isfinite(frequencyContribution.real() +
                               frequencyContribution.imag())) [[unlikely]] {
              requireFiniteComplex(frequencyContribution,
                                   "Cartesian Cerveny final contribution");
            }
            if constexpr (IntensityPayload) {
              const double magnitude = std::abs(frequencyContribution);
              const double intensityIncrement = magnitude * magnitude;
              if (!std::isfinite(magnitude) ||
                  !std::isfinite(intensityIncrement) ||
                  intensityIncrement < 0.0) [[unlikely]] {
                throwIntensityIncrementInvalid();
              }
              double& intensityValue = payloadCell[lane.frequencyIndex];
              const double updatedIntensity =
                  accumulateLegacyFixed<Binary32>(intensityValue,
                                                  intensityIncrement);
              if (!std::isfinite(updatedIntensity)) [[unlikely]] {
                throwAccumulatedIntensityNotFinite();
              }
              intensityValue = updatedIntensity;
            } else {
              std::complex<double>& pressureValue =
                  payloadCell[lane.frequencyIndex];
              const std::complex<double> updatedPressure =
                  accumulateLegacyFixed<Binary32>(pressureValue,
                                                  frequencyContribution);
              if (!isUpdatedPressureFiniteFast<Binary32>(updatedPressure))
                  [[unlikely]] {
                requireFiniteComplex(
                    updatedPressure,
                    "Cartesian Cerveny accumulated workspace pressure");
              }
              pressureValue = updatedPressure;
            }
          }
        };

        bool usedPrunedDepths = false;
        if (!irregularReceivers && receiversPerRange > 0U && envelopeValid) {
          const double maxDelta = maxImageDeltaDepth<ImageCount>(
              minReceiverDepth, maxReceiverDepth, position.depth,
              twoSeaSurfaceDepth, twoSeabedDepth);
          if (std::isfinite(maxDelta) && maxDelta < 1.0e150 &&
              (maxNegOmegaGammaImag * (maxDelta * maxDelta)) < 1.0e300) {
            if (auto* work = currentInfluenceWork()) {
              work->receiverVisits += receiversPerRange;
            }
            double halfWidth = maxTwoRadiusMax;
            if (minNegOmegaGammaImag > 0.0) {
              const double winHalf =
                  std::sqrt(beamWindowSquared / minNegOmegaGammaImag);
              if (std::isfinite(winHalf)) {
                halfWidth = std::min(halfWidth, winHalf);
              }
            }
            std::array<CervenyDepthInterval, ImageCount> intervals;
            const std::size_t intervalCount =
                buildCervenyDepthIntervals<ImageCount>(
                    receiverDepths.data(), receiversPerRange, position.depth,
                    twoSeaSurfaceDepth, twoSeabedDepth, halfWidth, intervals);
            for (std::size_t iv = 0U; iv < intervalCount; ++iv) {
              for (std::size_t depthIndex = intervals[iv].begin;
                   depthIndex < intervals[iv].end; ++depthIndex) {
                processDepth.template operator()<true>(depthIndex);
              }
            }
            usedPrunedDepths = true;
          }
        }
        if (!usedPrunedDepths) {
          for (std::size_t depthIndex = 0U; depthIndex < receiversPerRange;
               ++depthIndex) {
            recordInfluenceReceiverVisit();
            processDepth.template operator()<false>(depthIndex);
          }
        }
        continue;
      }
      if (eligibleLanes.empty()) {
        continue;
      }

      for (std::size_t depthIndex = 0U; depthIndex < receiversPerRange;
           ++depthIndex) {
        recordInfluenceReceiverVisit();
        if constexpr (CollectStatistics) {
          ++statistics->receiverDepthEvaluations;
          ++statistics->geometryDepthEvaluations;
        }
        const double receiverDepth = irregularReceivers
                                         ? irregularReceiverDepth
                                         : receiverDepths[depthIndex];
        auto payloadCell =
            workspace.cell(rangeIndex, depthIndex);
        for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
             ++frequencyIndex) {
          imageSum[frequencyIndex] = std::complex<double>{};
        }
        // Runtime image loop (kind order True -> Surface -> Bottom).
        for (std::size_t imageIndex = 0U; imageIndex < ImageCount;
             ++imageIndex) {
          double deltaDepth = 0.0;
          double polarity = 1.0;
          if (imageIndex == 0U) {
            deltaDepth = receiverDepth - position.depth;
          } else if (imageIndex == 1U) {
            deltaDepth =
                (-receiverDepth + twoSeaSurfaceDepth) - position.depth;
            polarity = -1.0;
          } else {
            deltaDepth = (-receiverDepth + twoSeabedDepth) - position.depth;
          }
          if constexpr (CollectStatistics) {
            ++statistics->geometryImageGeometryEvaluations;
          }
          const double deltaSquared = deltaDepth * deltaDepth;
          for (const std::size_t frequencyIndex : eligibleLanes) {
            if constexpr (CollectStatistics) {
              ++statistics->imageEvaluations;
              ++statistics->frequencyImageKernelEvaluations;
            }
            const double windowMetric =
                negOmegaGammaImag[frequencyIndex] * deltaSquared;
            requireFinite(windowMetric, "Cartesian Cerveny window metric");
            if (windowMetric >= beamWindowSquared) {
              if constexpr (CollectStatistics) {
                ++statistics->windowRejections;
              }
              // Keep the zero add unconditional so floating-point addition
              // order matches the per-frequency kernel.
              imageSum[frequencyIndex] += std::complex<double>{};
              continue;
            }
            const double taper = cervenyHermiteTaperUnchecked(
                deltaDepth, radiusMax[frequencyIndex],
                twoRadiusMax[frequencyIndex]);
            if (taper == 0.0) {
              if constexpr (CollectStatistics) {
                ++statistics->taperRejections;
              }
              imageSum[frequencyIndex] += std::complex<double>{};
              continue;
            }
            const std::complex<double> phaseArgument =
                angularFrequency[frequencyIndex] *
                    (tau[frequencyIndex] + slowness.depth * deltaDepth +
                     gamma[frequencyIndex] * deltaSquared) -
                rightReflectionPhase[frequencyIndex];
            const std::complex<double> contribution =
                polarity * rightAmplitude[frequencyIndex] * taper *
                negativeImaginaryExponential(phaseArgument);
            requireFiniteComplex(contribution,
                                 "Cartesian Cerveny image contribution");
            if constexpr (CollectStatistics) {
              if (contribution != std::complex<double>{}) {
                ++statistics->nonzeroImageContributions;
              }
            }
            imageSum[frequencyIndex] += contribution;
          }
        }
        for (const std::size_t frequencyIndex : eligibleLanes) {
          // Exactly one workspace add per (ray, range, depth, eligible
          // frequency), using the same read-add-assign order as the
          // per-frequency kernel.
          const std::complex<double> frequencyContribution =
              corrected[frequencyIndex] * imageSum[frequencyIndex];
          requireFiniteComplex(frequencyContribution,
                               "Cartesian Cerveny final contribution");
          if constexpr (IntensityPayload) {
            // BELLHOP coherently sums the true/surface/bottom images for one
            // beam, forms ABS(z)**2, and only then adds power from different
            // beams. std::norm is intentionally avoided because its rounding
            // and overflow path differs from ABS followed by multiplication.
            const double magnitude = std::abs(frequencyContribution);
            const double intensityIncrement = magnitude * magnitude;
            if (!std::isfinite(magnitude) || !std::isfinite(intensityIncrement) ||
                intensityIncrement < 0.0) [[unlikely]] {
              throwIntensityIncrementInvalid();
            }
            double& intensityValue = payloadCell[frequencyIndex];
            const double updatedIntensity =
                accumulateLegacyFixed<Binary32>(intensityValue, intensityIncrement);
            if (!std::isfinite(updatedIntensity)) [[unlikely]] {
              throwAccumulatedIntensityNotFinite();
            }
            intensityValue = updatedIntensity;
          } else {
            std::complex<double>& pressureValue = payloadCell[frequencyIndex];
            const std::complex<double> updatedPressure =
                accumulateLegacyFixed<Binary32>(pressureValue, frequencyContribution);
            requireFiniteComplex(
                updatedPressure,
                "Cartesian Cerveny accumulated workspace pressure");
            pressureValue = updatedPressure;
          }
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
  if constexpr (CollectStatistics) {
    statistics->hotLoopSeconds += elapsedSeconds(hotLoopBegin, Clock::now());
  }
  return finishedNormally;
}

void CartesianCervenyInfluence::computeRayGeometry(
    const GeometrySspEvaluator& soundSpeedProfile,
    const RayGeometryView& path, std::size_t pointBegin, std::size_t pointEnd,
    CartesianCervenyRayGeometry& geometry) {
  if (pointBegin > pointEnd || pointEnd > path.points.size()) {
    throw ValidationError("Cerveny ray geometry range exceeds available geometry");
  }
  const std::size_t count = pointEnd - pointBegin;
  geometry.pointOffset = pointBegin;
  geometry.points.resize(count);
  if (count == 0U) {
    return;
  }
  std::size_t segmentIndex =
      resolveSspSegmentHintForPoint(soundSpeedProfile, path, pointBegin, 0U);
  for (std::size_t i = 0U; i < count; ++i) {
    recordInfluencePointVisit();
    geometry.points[i] = computeGeometryPoint(
        soundSpeedProfile, path.points[pointBegin + i], segmentIndex);
  }
}

CartesianCervenyPrepared CartesianCervenyInfluence::prepare(
    const RayGeometryView& path, std::complex<double> epsilon,
    std::size_t pointCount,
    const CartesianCervenyRayGeometry* rayGeometry) const {
  if (pointCount > path.points.size()) {
    throw ValidationError("Cerveny preparation exceeds available geometry");
  }
  return precomputeRayValues(path, soundSpeedProfile_, epsilon, pointCount,
                             widthMode_, rayGeometry);
}

void CartesianCervenyInfluence::resumePrepared(
    const RayGeometryView& path, std::complex<double> epsilon,
    std::size_t pointCount, CartesianCervenyPrepared& prepared,
    const CartesianCervenyRayGeometry* rayGeometry) const {
  if (!prepared.geometry.sameStorage(path.points) ||
      prepared.geometry.size() != path.points.size() ||
      prepared.epsilon != epsilon || prepared.widthMode != widthMode_ ||
      prepared.kmahOnly ||
      pointCount > path.points.size() || prepared.q.size() > path.points.size() ||
      prepared.gamma.size() != prepared.q.size() ||
      prepared.kmah.size() != prepared.q.size()) {
    throw ValidationError("Cerveny resume requires the original geometry, epsilon, width and consistent prefix");
  }
  if (pointCount <= prepared.q.size()) return;
  appendRayValues(path, soundSpeedProfile_, epsilon, pointCount, widthMode_,
                  prepared, rayGeometry);
}

CartesianCervenyPrepared CartesianCervenyInfluence::prepareKmah(
    const RayGeometryView& path, std::complex<double> epsilon,
    std::size_t pointCount) const {
  if (pointCount > path.points.size()) {
    throw ValidationError("Cerveny preparation exceeds available geometry");
  }
  CartesianCervenyPrepared values;
  values.geometry = path.points;
  values.epsilon = epsilon;
  values.widthMode = widthMode_;
  values.kmahOnly = true;
  appendKmahValues(path, epsilon, pointCount, widthMode_, values);
  return values;
}

void CartesianCervenyInfluence::resumePreparedKmah(
    const RayGeometryView& path, std::complex<double> epsilon,
    std::size_t pointCount, CartesianCervenyPrepared& prepared) const {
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

void CartesianCervenyInfluence::validatePreparedRay(
    const RayGeometryView& path, const RayFrequencyState& frequencyState,
    std::size_t frequencyPointOffset, std::size_t activePrefixPointCount,
    std::complex<double> epsilon,
    const CartesianCervenyPrepared& prepared) const {
  if (!settings_.independentPoints) {
    throw ValidationError("Cartesian Cerveny point accumulation requires independent points");
  }
  if (path.points.empty()) {
    throw ValidationError(
        "prevalidated Cartesian Cerveny geometry and frequency-state sizes must match and be non-empty");
  }
  if (!finiteComplex(epsilon)) {
    throw ValidationError("prevalidated Cartesian Cerveny epsilon must be finite");
  }
  if (widthMode_ == BeamWidthMode::Wkb && epsilon.imag() != 0.0) {
    throw ValidationError("prevalidated Cartesian Cerveny WKB epsilon must be real");
  }
  if (widthMode_ != BeamWidthMode::Wkb &&
      (epsilon.real() != 0.0 || epsilon.imag() <= 0.0)) {
    throw ValidationError(
        "prevalidated Cartesian Cerveny F/M epsilon must be positive imaginary");
  }
  if (frequencyPointOffset == 0U && !frequencyState.points.empty() &&
      !frequencyState.points.front().active) {
    throw ValidationError(
        "prevalidated Cartesian Cerveny source frequency point must be active");
  }
  if (!prepared.geometry.sameStorage(path.points) ||
      path.points.size() > prepared.geometry.size() ||
      prepared.epsilon != epsilon || prepared.widthMode != widthMode_ ||
      prepared.kmah.size() < activePrefixPointCount ||
      (!prepared.kmahOnly &&
       (prepared.q.size() < activePrefixPointCount ||
        prepared.gamma.size() < activePrefixPointCount))) {
    throw ValidationError(
        "Cerveny prepared state does not match geometry, epsilon, width or prefix");
  }
}

template <bool IntensityPayload, bool Binary32>
void CartesianCervenyInfluence::accumulatePreparedPointImpl(
    std::complex<double>* pressureCell, IntensityWorkspace* intensityWorkspace,
    double targetRange, double targetDepth, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::size_t frequencyPointOffset,
    std::size_t activePrefixPointCount, std::complex<double> epsilon,
    double ratio, double epsilonMagnitude, double angularFrequency,
    double radiusMax, const CartesianCervenyPrepared& prepared,
    const CartesianCervenyRayGeometry* rayGeometry,
    std::optional<std::span<const std::size_t>> candidateRightPointIndices,
    const IntensityContributionWeight* intensityWeight,
    CervenyPointScratch* pointScratch) const {
  const double beamWindowSquared = static_cast<double>(settings_.beamWindow) *
                                   static_cast<double>(settings_.beamWindow);
  const double seaSurfaceDepth = environment_.seaSurface().depth();
  const double seabedDepth = environment_.seabed().depth();
  const std::size_t freqSize = frequencyState.points.size();
  const std::size_t segmentCount = candidateRightPointIndices.has_value()
      ? candidateRightPointIndices->size()
      : (activePrefixPointCount > 2U ? activePrefixPointCount - 2U : 0U);
  const bool kmahOnly = prepared.kmahOnly;
  const std::size_t geomOffset = rayGeometry != nullptr ? rayGeometry->pointOffset : 0U;
  const std::size_t geomEnd =
      rayGeometry != nullptr ? geomOffset + rayGeometry->points.size() : 0U;
  std::size_t sspSegmentHint = 0U;
  std::size_t sspHintPoint = std::numeric_limits<std::size_t>::max();
  std::size_t cachedPointIndex = std::numeric_limits<std::size_t>::max();
  std::complex<double> cachedQ{};
  std::complex<double> cachedGamma{};

  const auto fetchQGamma = [&](std::size_t idx, std::complex<double>& qOut,
                               std::complex<double>& gammaOut) {
    if (!kmahOnly) {
      qOut = prepared.q[idx];
      gammaOut = prepared.gamma[idx];
      return;
    }
    if (idx == cachedPointIndex) {
      qOut = cachedQ;
      gammaOut = cachedGamma;
      return;
    }
    CervenyPointScratch::Slot* scratchSlot = nullptr;
    std::uint64_t scratchKey = 0U;
    if (pointScratch != nullptr && pointScratch->covers(idx)) {
      scratchSlot = &pointScratch->slot(idx);
      scratchKey = pointScratch->key(idx);
      if (scratchSlot->key == scratchKey) [[likely]] {
        qOut = scratchSlot->q;
        gammaOut = scratchSlot->gamma;
        return;
      }
    }
    const auto& pt = path.points[idx];
    qOut = pt.dynamicQ[0U] + epsilon * pt.dynamicQ[1U];
    CartesianCervenyGeometryPoint geom{};
    if (rayGeometry != nullptr && idx >= geomOffset && idx < geomEnd) {
      geom = rayGeometry->points[idx - geomOffset];
    } else {
      if (sspHintPoint == std::numeric_limits<std::size_t>::max() ||
          idx != sspHintPoint + 1U) {
        sspSegmentHint = resolveSspSegmentHintForPoint(
            soundSpeedProfile_, path, idx, sspSegmentHint);
      }
      geom = computeGeometryPoint(soundSpeedProfile_, pt, sspSegmentHint);
      sspHintPoint = idx;
    }
    gammaOut = evaluatePointGamma(pt, epsilon, qOut, geom);
    if (scratchSlot != nullptr) {
      *scratchSlot = {qOut, gammaOut, scratchKey};
    }
  };

  for (std::size_t segmentIndex = 0U; segmentIndex < segmentCount; ++segmentIndex) {
    recordInfluenceSegmentVisit();
    const std::size_t rightIndex = candidateRightPointIndices.has_value()
        ? (*candidateRightPointIndices)[segmentIndex] : segmentIndex + 2U;
    if (rightIndex < 2U || rightIndex >= activePrefixPointCount) continue;
    const std::size_t leftIndex = rightIndex - 1U;
    if (leftIndex < frequencyPointOffset ||
        rightIndex - frequencyPointOffset >= freqSize) [[unlikely]] {
      throw ValidationError("Cartesian Cerveny frequency window does not cover candidate segment");
    }
    const double leftRange = path.points[leftIndex].position.range;
    const double rightRange = path.points[rightIndex].position.range;
    if (std::abs(rightRange - leftRange) < 1000.0 * floatingSpacing(rightRange)) {
      continue;
    }
    const RayFrequencyPoint& leftFreq = frequencyState.points[leftIndex - frequencyPointOffset];
    if (!leftFreq.active) {
      continue;
    }
    if (!(targetRange > std::min(leftRange, rightRange) &&
          targetRange <= std::max(leftRange, rightRange))) {
      continue;
    }
    const RayFrequencyPoint& rightFreq = frequencyState.points[rightIndex - frequencyPointOffset];
    const double rightAmplitude = rightFreq.amplitude;
    const double rightReflectionPhase = rightFreq.reflectionPhase;
    const double weight = (targetRange - leftRange) / (rightRange - leftRange);
    const Vec2 position = path.points[leftIndex].position +
                          weight * (path.points[rightIndex].position -
                                    path.points[leftIndex].position);
    const Vec2 slowness = path.points[leftIndex].slowness +
                          weight * (path.points[rightIndex].slowness -
                                    path.points[leftIndex].slowness);
    const double soundSpeed = path.points[leftIndex].soundSpeed +
                              weight * (path.points[rightIndex].soundSpeed -
                                        path.points[leftIndex].soundSpeed);

    std::complex<double> qLeft{};
    std::complex<double> gammaLeft{};
    std::complex<double> qRight{};
    std::complex<double> gammaRight{};
    fetchQGamma(leftIndex, qLeft, gammaLeft);
    fetchQGamma(rightIndex, qRight, gammaRight);
    if (kmahOnly) {
      cachedPointIndex = rightIndex;
      cachedQ = qRight;
      cachedGamma = gammaRight;
    }

    const std::complex<double> q = qLeft + weight * (qRight - qLeft);
    const std::complex<double> tau =
        leftFreq.complexTravelTime +
        weight * (rightFreq.complexTravelTime - leftFreq.complexTravelTime);
    const std::complex<double> gamma =
        gammaLeft + weight * (gammaRight - gammaLeft);
    if (gamma.imag() > 0.0) {
      continue;
    }

    const std::complex<double> principal =
        ratio * std::sqrt(soundSpeed * epsilonMagnitude / q);
    int finalKmah = static_cast<int>(prepared.kmah[leftIndex]);
    finalKmah = updateCervenyKmah(qLeft, q, finalKmah, widthMode_);
    const std::complex<double> corrected = finalKmah < 0 ? -principal : principal;
    requireFiniteComplex(principal, "Cartesian Cerveny principal constant");
    requireFiniteComplex(corrected, "Cartesian Cerveny corrected constant");

    recordInfluenceReceiverVisit();
    std::complex<double> imageSum =
        evaluateImageContribution<false, CervenyImageKind::True>(
            targetDepth, position.depth, seaSurfaceDepth, seabedDepth,
            angularFrequency, beamWindowSquared, radiusMax, slowness, tau,
            gamma, rightAmplitude, rightReflectionPhase, nullptr);
    if (settings_.imageCount >= 2U) {
      imageSum += evaluateImageContribution<false, CervenyImageKind::Surface>(
          targetDepth, position.depth, seaSurfaceDepth, seabedDepth,
          angularFrequency, beamWindowSquared, radiusMax, slowness, tau,
          gamma, rightAmplitude, rightReflectionPhase, nullptr);
    }
    if (settings_.imageCount >= 3U) {
      imageSum += evaluateImageContribution<false, CervenyImageKind::Bottom>(
          targetDepth, position.depth, seaSurfaceDepth, seabedDepth,
          angularFrequency, beamWindowSquared, radiusMax, slowness, tau,
          gamma, rightAmplitude, rightReflectionPhase, nullptr);
    }
    const std::complex<double> contribution = corrected * imageSum;
    if (!std::isfinite(contribution.real() + contribution.imag())) [[unlikely]] {
      requireFiniteComplex(contribution, "Cartesian Cerveny final contribution");
    }
    if constexpr (!IntensityPayload) {
      const std::complex<double> updatedPressure =
          accumulateLegacyFixed<Binary32>(*pressureCell, contribution);
      if (!isUpdatedPressureFiniteFast<Binary32>(updatedPressure)) [[unlikely]] {
        requireFiniteComplex(updatedPressure,
                             "Cartesian Cerveny accumulated workspace pressure");
      }
      *pressureCell = updatedPressure;
    } else {
      const double magnitude = std::abs(contribution);
      double intensityIncrement = magnitude * magnitude;
      if (!std::isfinite(magnitude) || !std::isfinite(intensityIncrement) ||
          intensityIncrement < 0.0) [[unlikely]] {
        throwIntensityIncrementInvalid();
      }
      intensityIncrement = applyIntensityContributionWeight(
          intensityIncrement, intensityWeight, leftIndex, rightIndex,
          intensityWeight != nullptr ? std::atan2(slowness.depth, slowness.range) : 0.0);
      intensityWorkspace->addFixed<Binary32>(0U, 0U, intensityIncrement);
    }
  }
}

void CartesianCervenyInfluence::accumulatePreparedPoint(
    std::complex<double>* pressureCell, IntensityWorkspace* intensityWorkspace,
    double targetRange, double targetDepth, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::size_t frequencyPointOffset,
    std::size_t activePrefixPointCount, std::complex<double> epsilon,
    double ratio, double epsilonMagnitude, double angularFrequency,
    double radiusMax, const CartesianCervenyPrepared& prepared,
    const CartesianCervenyRayGeometry* rayGeometry,
    std::optional<std::span<const std::size_t>> candidateRightPointIndices,
    const IntensityContributionWeight* intensityWeight,
    CervenyPointScratch* pointScratch) const {
  if ((pressureCell == nullptr) == (intensityWorkspace == nullptr)) {
    throw ValidationError("Cartesian Cerveny point accumulation requires exactly one output cell");
  }
  if (candidateRightPointIndices.has_value()) {
    std::size_t previous = 0U;
    for (const std::size_t right : *candidateRightPointIndices) {
      recordInfluenceSegmentVisit();
      if (right <= previous || right >= path.points.size()) {
        throw ValidationError("Cerveny candidates must be sorted unique valid right-point indices");
      }
      previous = right;
    }
  }
  const bool b32 = binary32Accumulation();
  if (intensityWorkspace != nullptr) {
    if (b32) {
      accumulatePreparedPointImpl<true, true>(
          pressureCell, intensityWorkspace, targetRange, targetDepth, path,
          frequencyState, frequencyPointOffset, activePrefixPointCount, epsilon,
          ratio, epsilonMagnitude, angularFrequency, radiusMax, prepared,
          rayGeometry, candidateRightPointIndices, intensityWeight, pointScratch);
    } else {
      accumulatePreparedPointImpl<true, false>(
          pressureCell, intensityWorkspace, targetRange, targetDepth, path,
          frequencyState, frequencyPointOffset, activePrefixPointCount, epsilon,
          ratio, epsilonMagnitude, angularFrequency, radiusMax, prepared,
          rayGeometry, candidateRightPointIndices, intensityWeight, pointScratch);
    }
    return;
  }
  if (b32) {
    accumulatePreparedPointImpl<false, true>(
        pressureCell, intensityWorkspace, targetRange, targetDepth, path,
        frequencyState, frequencyPointOffset, activePrefixPointCount, epsilon,
        ratio, epsilonMagnitude, angularFrequency, radiusMax, prepared,
        rayGeometry, candidateRightPointIndices, intensityWeight, pointScratch);
  } else {
    accumulatePreparedPointImpl<false, false>(
        pressureCell, intensityWorkspace, targetRange, targetDepth, path,
        frequencyState, frequencyPointOffset, activePrefixPointCount, epsilon,
        ratio, epsilonMagnitude, angularFrequency, radiusMax, prepared,
        rayGeometry, candidateRightPointIndices, intensityWeight, pointScratch);
  }
}

std::optional<CartesianCervenyDiagnostic> CartesianCervenyInfluence::accumulatePrepared(
    FrequencyWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    const CartesianCervenyPrepared& prepared,
    std::optional<std::span<const std::size_t>> candidateRightPointIndices) const {
  return accumulatePreparedImpl(&workspace, nullptr, path, frequencyState, epsilon,
      prepared, candidateRightPointIndices, nullptr);
}

std::optional<CartesianCervenyDiagnostic> CartesianCervenyInfluence::accumulateIntensityPrepared(
    IntensityWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, std::complex<double> epsilon,
    const CartesianCervenyPrepared& prepared,
    std::optional<std::span<const std::size_t>> candidateRightPointIndices,
    const IntensityContributionWeight* intensityWeight) const {
  return accumulatePreparedImpl(nullptr, &workspace, path, frequencyState, epsilon,
      prepared, candidateRightPointIndices, intensityWeight);
}

std::optional<CartesianCervenyDiagnostic> CartesianCervenyInfluence::accumulatePreparedImpl(
    FrequencyWorkspace* pressureWorkspace, IntensityWorkspace* intensityWorkspace,
    const RayGeometryView& path, const RayFrequencyState& frequencyState,
    std::complex<double> epsilon, const CartesianCervenyPrepared& prepared,
    std::optional<std::span<const std::size_t>> candidateRightPointIndices,
    const IntensityContributionWeight* intensityWeight) const {
  if (candidateRightPointIndices.has_value()) {
    if (!settings_.independentPoints) {
      throw ValidationError("Cerveny segment candidates require independent points");
    }
    std::size_t previous = 0U;
    for (const std::size_t right : *candidateRightPointIndices) {
      recordInfluenceSegmentVisit();
      if (right <= previous || right >= path.points.size()) {
        throw ValidationError("Cerveny candidates must be sorted unique valid right-point indices");
      }
      previous = right;
    }
  }
  const std::size_t required = activePrefixOrDefault(frequencyState, frequencyState.points.size());
  if (!prepared.geometry.sameStorage(path.points) ||
      path.points.size() > prepared.geometry.size() || prepared.epsilon != epsilon ||
      prepared.widthMode != widthMode_ || prepared.kmah.size() < required ||
      (!prepared.kmahOnly &&
       (prepared.q.size() < required || prepared.gamma.size() < required))) {
    throw ValidationError("Cerveny prepared state does not match geometry, epsilon, width or prefix");
  }
  validatePrevalidatedInput(pressureWorkspace, intensityWorkspace, path, frequencyState, epsilon,
                            receivers_, widthMode_);
  if (prepared.kmahOnly) {
    if (receivers_.rangeCount() != 1U || receivers_.receiversPerRange() != 1U) {
      throw ValidationError("KMAH-only Cerveny preparation requires single-point independent accumulation");
    }
    const double ratio = sourceGeometry_ == SourceGeometry::Line
                             ? 1.0
                             : std::sqrt(std::abs(std::cos(path.launchAngle)));
    const double angularFrequency = 2.0 * std::numbers::pi * frequencyState.frequency;
    const double radiusMax = 30.0 * path.points.front().soundSpeed / frequencyState.frequency;
    std::complex<double>* pCell =
        pressureWorkspace != nullptr ? &pressureWorkspace->at(0U, 0U) : nullptr;
    accumulatePreparedPoint(pCell, intensityWorkspace, receivers_.ranges().front(),
                            receivers_.depthAt(0U, 0U), path, frequencyState,
                            0U, required, epsilon, ratio, std::abs(epsilon),
                            angularFrequency, radiusMax, prepared, nullptr,
                            candidateRightPointIndices, intensityWeight);
    return std::nullopt;
  }
  return accumulateWithImageCount<false>(pressureWorkspace, intensityWorkspace, path,
      frequencyState, epsilon, std::nullopt, nullptr, &prepared, candidateRightPointIndices, intensityWeight);
}

}  // namespace swift_ray::core
