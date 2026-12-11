#include "swift_ray/core/field/geometric_contribution.hpp"
#include "swift_ray/core/field/depth_index_range.hpp"
#include "swift_ray/core/numerics/equal_spacing.hpp"
#include "swift_ray/core/numerics/floating_spacing.hpp"
#include "swift_ray/core/field/legacy_accumulation.hpp"
#include "swift_ray/core/field/cartesian_beam_delay.hpp"
#include "swift_ray/core/field/geometric_hat_influence.hpp"
#include "swift_ray/core/field/validation_memo.hpp"
#include "swift_ray/core/field/geometric_hat_window.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string>
#include <tuple>
#include <string_view>
#include <utility>
#include <vector>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/finite_checks.hpp"
#include "swift_ray/core/field/influence_work.hpp"
#include "swift_ray/core/field/broadband_arrival_workspace.hpp"
#include "swift_ray/core/field/fused_intensity_workspace.hpp"
#include "swift_ray/core/field/fused_pressure_workspace.hpp"

namespace swift_ray::core {
namespace {

double spacing(double value) { return floatingSpacing(value); }

std::size_t activeCount(const RayFrequencyState& state,
                        std::optional<std::size_t> queryPointCount = std::nullopt) {
  return activeCountOf(state, queryPointCount.value_or(state.points.size()));
}

void validate(const ReceiverGrid& receivers, const RayGeometryView& path,
              const RayFrequencyState& state, double launchSpacing,
              std::optional<std::size_t> queryPointCount = std::nullopt) {
  const auto count = queryPointCount.value_or(path.points.size());
  if (!std::isfinite(launchSpacing) || launchSpacing <= 0.0)
    throw ValidationError(
        "geometric hat launch-angle spacing must be positive and finite");
  if (path.points.size() < 2U || path.points.size() != count ||
      (queryPointCount.has_value() ? !frequencyStateCovers(state, count)
                                   : !frequencyStateMatches(state, count)))
    throw ValidationError(
        "geometric hat geometry and frequency point counts must match");
  if (state.points.front().active == false)
    throw ValidationError("geometric hat source point must be active");
  if (receivers.depthCount() == 0U || receivers.rangeCount() == 0U)
    throw ValidationError("geometric hat requires non-empty receivers");
  const auto storedCount = std::min(count, state.points.size());
  if (validationMemoHit(ValidationCheck::HatFrequencyPoints, state, path, storedCount)) return;
  for (const auto& point : std::span(state.points).first(storedCount)) {
    recordInfluencePointVisit();
    if (!std::isfinite(point.amplitude) || point.amplitude < 0.0 ||
        !std::isfinite(point.reflectionPhase) ||
        !std::isfinite(point.complexTravelTime.real()) ||
        !std::isfinite(point.complexTravelTime.imag()))
      throw ValidationError("geometric hat frequency point is invalid");
  }
  validationMemoRecord(ValidationCheck::HatFrequencyPoints, state, path, storedCount);
}

bool crosses(double previous, double current) {
  return (current <= 0.0 && previous > 0.0) ||
         (current >= 0.0 && previous < 0.0);
}

[[gnu::cold, gnu::noinline]] void validateHatQAndWeight(
    double q, double hatWeight) {
  requireFinite(q, "geometric hat interpolated q");
  requireFinite(hatWeight, "geometric hat weight");
}

[[gnu::cold, gnu::noinline]] void validateHatPressureHit(
    double q, double hatWeight, double amplitudeConstant,
    double phaseAtReceiver, std::complex<double> delay, bool lossless,
    std::complex<double> pressureIncrement,
    std::complex<double> updatedPressure) {
  requireFinite(q, "geometric hat interpolated q");
  requireFinite(hatWeight, "geometric hat weight");
  requireFinite(amplitudeConstant, "geometric hat amplitude constant");
  requireFinite(phaseAtReceiver, "geometric hat caustic phase");
  if (lossless) {
    requireFinite(delay.real(), "geometric hat delay");
  } else {
    requireFiniteComplex(delay, "geometric hat delay");
  }
  requireFiniteComplex(pressureIncrement, "geometric hat pressure increment");
  requireFiniteComplex(updatedPressure, "geometric hat accumulated pressure");
}

[[gnu::cold, gnu::noinline]] void validateHatIntensityHit(
    double q, double hatWeight, double amplitudeConstant,
    double phaseAtReceiver, std::complex<double> delay, bool lossless,
    double intensityIncrement, bool checkUpdated, double updatedIntensity) {
  requireFinite(q, "geometric hat interpolated q");
  requireFinite(hatWeight, "geometric hat weight");
  requireFinite(amplitudeConstant, "geometric hat amplitude constant");
  requireFinite(phaseAtReceiver, "geometric hat caustic phase");
  if (lossless) {
    requireFinite(delay.real(), "geometric hat delay");
  } else {
    requireFiniteComplex(delay, "geometric hat delay");
  }
  if (!std::isfinite(intensityIncrement) || intensityIncrement < 0.0) {
    throw ValidationError(
        "geometric hat intensity increment must be finite and non-negative");
  }
  if (checkUpdated && !std::isfinite(updatedIntensity)) {
    throw ValidationError("accumulated intensity must remain finite");
  }
}

[[gnu::cold, gnu::noinline]] void validateHatArrivalHit(
    double q, double hatWeight, double amplitudeConstant,
    double phaseAtReceiver, std::complex<double> delay) {
  requireFinite(q, "geometric hat interpolated q");
  requireFinite(hatWeight, "geometric hat weight");
  requireFinite(amplitudeConstant, "geometric hat amplitude constant");
  requireFinite(phaseAtReceiver, "geometric hat caustic phase");
  requireFiniteComplex(delay, "geometric hat delay");
}

void validateField(
    const ReceiverGrid& receivers, const FrequencyWorkspace* pressureWorkspace,
    const IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
    const RayFrequencyState& state, double launchSpacing,
    const std::optional<GeometricHatDiagnosticRequest>& diagnosticRequest,
    std::optional<std::size_t> queryPointCount = std::nullopt,
    bool scanWorkspace = true) {
  validate(receivers, path, state, launchSpacing, queryPointCount);
  if ((pressureWorkspace == nullptr) == (intensityWorkspace == nullptr)) {
    throw ValidationError(
        "geometric hat field influence requires exactly one workspace");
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
        "geometric hat workspace metadata must match the run");
  }
  if (!validationMemoHit(ValidationCheck::HatRayInputs, state, path, path.points.size())) {
    bool inactiveSeen = false;
    for (const RayFrequencyPoint& point :
         std::span(state.points).first(path.points.size())) {
      recordInfluencePointVisit();
      if (inactiveSeen && point.active) {
        throw ValidationError("geometric hat active prefix must be contiguous");
      }
      inactiveSeen = inactiveSeen || !point.active;
    }
    for (const auto& point : path.points) {
      recordInfluencePointVisit();
      if (!isFinite(point.position) || !isFinite(point.slowness) ||
          !std::isfinite(point.dynamicQ[0U]) ||
          !std::isfinite(point.soundSpeed) || point.soundSpeed <= 0.0 ||
          !std::isfinite(point.realTravelTime)) {
        throw ValidationError("geometric hat ray path contains an invalid state");
      }
    }
    validationMemoRecord(ValidationCheck::HatRayInputs, state, path, path.points.size());
  }
  // See the Gaussian kernel: the solver that owns the workspace skips the
  // per-ray rescan of its contents.
  if (!scanWorkspace) {
  } else if (pressureWorkspace != nullptr) {
    for (const std::complex<double> pressure : pressureWorkspace->pressure()) {
      requireFiniteComplex(pressure,
                           "geometric hat existing workspace pressure");
    }
  } else {
    for (const double intensity : intensityWorkspace->intensity()) {
      if (!std::isfinite(intensity) || intensity < 0.0) {
        throw ValidationError(
            "geometric hat existing workspace intensity must be finite and "
            "non-negative");
      }
    }
  }
  if (diagnosticRequest.has_value() &&
      (diagnosticRequest->receiverRangeIndex >= receivers.rangeCount() ||
       diagnosticRequest->receiverDepthIndex >=
           receivers.receiversPerRange())) {
    throw ValidationError(
        "geometric hat diagnostic receiver index is out of range");
  }
}

void validateUniformRanges(const ReceiverGrid& receivers, double delta) {
  if (receivers.rangeCount() < 2U) {
    throw ValidationError(
        "ray-centered geometric hat requires at least two receiver ranges");
  }
  if (!isEquallySpaced(receivers.ranges(), delta)) {
    throw ValidationError(
        "ray-centered geometric hat receiver ranges must be equally "
        "spaced");
  }
}

[[gnu::always_inline]] inline std::size_t clampedReceiverIndex1Based(double projectedRange,
                                       const ReceiverGrid& receivers,
                                       double delta) {
  requireFinite(projectedRange, "projected geometric-hat range");
  const double raw =
      std::trunc((projectedRange - receivers.ranges().front()) / delta) + 1.0;
  if (raw <= 0.0) return 0U;
  if (raw >= static_cast<double>(receivers.rangeCount())) {
    return receivers.rangeCount();
  }
  return static_cast<std::size_t>(raw);
}

struct RayCenteredEvaluation {
  std::size_t depthIndex{};
  std::size_t rangeIndex{};
  std::size_t leftIndex{};
  std::size_t rightIndex{};
  double interpolationWeight{};
  double normalOffset{};
  double q{};
  double hatWeight{};
  double amplitudeConstant{};
  double phaseAtReceiver{};
  std::complex<double> delay{};
  double receiverDeclinationDegrees{};
};

void prepareRayCenteredSteps(const RayGeometryView& path,
                             std::size_t pointCount,
                             RayCenteredHatAnchor& anchor,
                             std::vector<RayCenteredHatStep>& steps) {
  steps.clear();
  if (pointCount == 0U) {
    anchor = RayCenteredHatAnchor{.sentinel = true};
    return;
  }
  const std::size_t maxSteps = pointCount > 1U ? pointCount - 1U : 0U;
  if (maxSteps > steps.capacity()) {
    steps.reserve(maxSteps);
  }
  recordInfluencePointVisit();
  const auto& p0 = path.points[0U];
  const Vec2 t0 = p0.soundSpeed * p0.slowness;
  const Vec2 n0{.range = t0.depth, .depth = -t0.range};
  anchor = RayCenteredHatAnchor{
      .sentinel = std::abs(n0.depth) < 1.0e-6,
      .posRange = p0.position.range,
      .posDepth = p0.position.depth,
      .normalRange = n0.range,
      .normalDepth = n0.depth,
  };

  double runningKmah = 0.0;
  double previousRange = p0.position.range;
  double previousQ = p0.dynamicQ[0U];
  for (std::size_t index = 1U; index < pointCount; ++index) {
    recordInfluencePointVisit();
    const auto& pt = path.points[index];
    const double currentRange = pt.position.range;
    const double currentQ = pt.dynamicQ[0U];
    const double stepPhase = runningKmah;
    if (crosses(previousQ, currentQ)) {
      runningKmah += std::numbers::pi / 2.0;
    }
    const Vec2 tangent = pt.soundSpeed * pt.slowness;
    const double normalDepth = -tangent.range;
    if (std::abs(normalDepth) >= 1.0e-10) {
      const bool duplicatePoint =
          std::abs(currentRange - previousRange) <
          1000.0 * spacing(currentRange);
      steps.push_back(RayCenteredHatStep{
          .rightIndex = index,
          .posRange = currentRange,
          .posDepth = pt.position.depth,
          .normalRange = tangent.depth,
          .normalDepth = normalDepth,
          .leftQ = previousQ,
          .rightQ = currentQ,
          .phase = stepPhase,
          .duplicate = duplicatePoint,
      });
    }
    previousRange = currentRange;
    previousQ = currentQ;
  }
}

template <bool IndependentPoints>
class RayCenteredCrossingStepper {
 public:
  RayCenteredCrossingStepper(const ReceiverGrid& receivers,
                             double receiverRangeDelta,
                             std::size_t pointCount, double q0,
                             const RayCenteredHatAnchor& anchor,
                             std::size_t depthRowBegin, std::size_t depthRowEnd,
                             std::size_t rangeBegin, std::size_t rangeEnd)
      : receivers_(receivers),
        receiverRangeDelta_(receiverRangeDelta),
        q0_(q0),
        depthRowBegin_(depthRowBegin),
        clampedDepthEnd_(std::min(depthRowEnd, receivers.depthCount())),
        depthCount_(depthRowBegin_ < clampedDepthEnd_
                        ? clampedDepthEnd_ - depthRowBegin_
                        : 0U),
        active_(depthCount_ > 0U && pointCount >= 2U),
        depths_(receivers.depths().data()),
        zFirst_(active_ ? depths_[depthRowBegin_] : 0.0),
        zLast_(active_ ? depths_[clampedDepthEnd_ - 1U] : 0.0),
        rFirst_(receivers.ranges().front()),
        rLast_(receivers.ranges().back()),
        minActiveRange_(rangeBegin == 0U ? rFirst_
                                         : receivers.ranges()[rangeBegin]),
        maxActiveRange_(receivers.ranges()[rangeEnd - 1U]),
        gridTol_(64.0 * std::numeric_limits<double>::epsilon() *
                 std::max({1.0, std::abs(rFirst_), std::abs(rLast_)})),
        prevIsSentinel_(anchor.sentinel),
        prevPosRange_(anchor.posRange),
        prevPosDepth_(anchor.posDepth),
        prevNormalRange_(anchor.normalRange),
        prevNormalDepth_(anchor.normalDepth) {
    if (!active_) return;
    if (InfluenceWork* work = currentInfluenceWork()) {
      work->segmentVisits += depthCount_ * (pointCount - 1U);
    }
    if constexpr (!IndependentPoints) {
      if (!prevIsSentinel_) {
        prevF0_ = (zFirst_ - prevPosDepth_) / prevNormalDepth_;
        prevA0_ = prevPosRange_ + prevF0_ * prevNormalRange_;
        requireFinite(prevA0_, "projected geometric-hat range");
        if (depthCount_ > 1U) {
          prevF1_ = (zLast_ - prevPosDepth_) / prevNormalDepth_;
          prevA1_ = prevPosRange_ + prevF1_ * prevNormalRange_;
          requireFinite(prevA1_, "projected geometric-hat range");
        } else {
          prevF1_ = prevF0_;
          prevA1_ = prevA0_;
        }
      }
    }
  }

  [[nodiscard]] bool active() const noexcept { return active_; }

  template <typename CrossingConsumer>
  [[gnu::always_inline]] void step(const RayCenteredHatStep& s,
                                   CrossingConsumer&& onCrossing) {
    double g0 = 0.0;
    double b0 = 0.0;
    double g1 = 0.0;
    double b1 = 0.0;

    if constexpr (!IndependentPoints) {
      g0 = (zFirst_ - s.posDepth) / s.normalDepth;
      b0 = s.posRange + g0 * s.normalRange;
      requireFinite(b0, "projected geometric-hat range");
      if (depthCount_ > 1U) {
        g1 = (zLast_ - s.posDepth) / s.normalDepth;
        b1 = s.posRange + g1 * s.normalRange;
        requireFinite(b1, "projected geometric-hat range");
      } else {
        g1 = g0;
        b1 = b0;
      }
    }

    const auto advancePrev = [&]() noexcept {
      prevIsSentinel_ = false;
      prevPosRange_ = s.posRange;
      prevPosDepth_ = s.posDepth;
      prevNormalRange_ = s.normalRange;
      prevNormalDepth_ = s.normalDepth;
      prevF0_ = g0;
      prevA0_ = b0;
      prevF1_ = g1;
      prevA1_ = b1;
    };

    if (s.duplicate) {
      advancePrev();
      return;
    }

    std::size_t dFirst = depthRowBegin_;
    std::size_t dLast = clampedDepthEnd_;

    if constexpr (IndependentPoints) {
      // Single-point independent query: exact weight in [0, 1] whenever a crossing occurs.
      if (!prevIsSentinel_ && prevNormalDepth_ * s.normalDepth > 0.0) {
        const double maxRadius =
            std::max(std::abs(s.leftQ), std::abs(s.rightQ)) / q0_;
        if (std::isfinite(maxRadius)) {
          const double rBound = (1.0 + 1.0e-12) * maxRadius + 1.0e-12;
          const double zLo = std::min(
              prevPosDepth_ - rBound * std::abs(prevNormalDepth_),
              s.posDepth - rBound * std::abs(s.normalDepth));
          const double zHi = std::max(
              prevPosDepth_ + rBound * std::abs(prevNormalDepth_),
              s.posDepth + rBound * std::abs(s.normalDepth));
          if (zFirst_ < zLo || zFirst_ > zHi) {
            advancePrev();
            return;
          }
        }
      }
    } else if (!prevIsSentinel_) {
      const double rLo = std::min({prevA0_, prevA1_, b0, b1});
      const double rHi = std::max({prevA0_, prevA1_, b0, b1});
      // Skip entire segment if projected ranges lie strictly outside the active
      // receiver range partition [rangeBegin, rangeEnd) for every depth.
      if (rHi < minActiveRange_ - 2.0 * receiverRangeDelta_ ||
          rLo > maxActiveRange_ + 2.0 * receiverRangeDelta_) {
        advancePrev();
        return;
      }
      // Provable depth-window pruning: when both endpoints stay >= rFirst_
      // (no negative-trunc wraparound), normals keep the same depth sign,
      // and projected range separation stays strictly bounded away from zero,
      // interpolation weight lies in [-eta, 1 + eta] and any depth outside
      // [zLo, zHi] is guaranteed to satisfy interpolatedNormal >= beamRadius.
      if (prevNormalDepth_ * s.normalDepth > 0.0 && rLo >= rFirst_) {
        const double d0 = b0 - prevA0_;
        const double d1 = b1 - prevA1_;
        if (d0 * d1 > 0.0) {
          const double dMin = std::min(std::abs(d0), std::abs(d1));
          if (dMin > 1.0e4 * gridTol_) {
            const double eta = gridTol_ / dMin;
            const double maxRadius =
                std::max(std::abs(s.leftQ), std::abs(s.rightQ)) / q0_;
            const double mMax = std::max(
                {std::abs(prevF0_), std::abs(prevF1_), std::abs(g0), std::abs(g1)});
            const double rBound =
                (1.0 + 2.0 * eta) * maxRadius + eta * mMax + 1.0e-9;
            if (std::isfinite(rBound)) {
              const double zLo = std::min(
                  prevPosDepth_ - rBound * std::abs(prevNormalDepth_),
                  s.posDepth - rBound * std::abs(s.normalDepth));
              const double zHi = std::max(
                  prevPosDepth_ + rBound * std::abs(prevNormalDepth_),
                  s.posDepth + rBound * std::abs(s.normalDepth));
              if (zHi < zFirst_ || zLo > zLast_) {
                advancePrev();
                return;
              }
              if (depthCount_ > 1U) {
                const auto [relBegin, relEnd] = depthIndexRange(
                    depths_ + depthRowBegin_, depthCount_, zLo, zHi);
                dFirst = depthRowBegin_ + relBegin;
                dLast = depthRowBegin_ + relEnd;
              }
            }
          }
        }
      }
    }

    const auto receiverIndex = [&](double projectedRange) __attribute__((always_inline)) -> std::size_t {
      if constexpr (IndependentPoints) {
        return projectedRange < rFirst_ ? 0U : 1U;
      } else {
        return clampedReceiverIndex1Based(projectedRange, receivers_, receiverRangeDelta_);
      }
    };

    for (std::size_t depthIndex = dFirst; depthIndex < dLast; ++depthIndex) {
      double previousNormalOffset = 1.0e10;
      double previousProjectedRange = 1.0e10;
      std::size_t previousReceiverIndex1Based = 1U;
      double normalOffset = 0.0;
      double projectedRange = 0.0;
      if constexpr (!IndependentPoints) {
        if (depthIndex == depthRowBegin_) {
          if (!prevIsSentinel_) {
            previousNormalOffset = prevF0_;
            previousProjectedRange = prevA0_;
            previousReceiverIndex1Based = receiverIndex(previousProjectedRange);
          }
          normalOffset = g0;
          projectedRange = b0;
        } else if (depthIndex == clampedDepthEnd_ - 1U) {
          if (!prevIsSentinel_) {
            previousNormalOffset = prevF1_;
            previousProjectedRange = prevA1_;
            previousReceiverIndex1Based = receiverIndex(previousProjectedRange);
          }
          normalOffset = g1;
          projectedRange = b1;
        } else {
          const double receiverDepth = depths_[depthIndex];
          if (!prevIsSentinel_) {
            previousNormalOffset =
                (receiverDepth - prevPosDepth_) / prevNormalDepth_;
            previousProjectedRange =
                prevPosRange_ + previousNormalOffset * prevNormalRange_;
            previousReceiverIndex1Based = receiverIndex(previousProjectedRange);
          }
          normalOffset = (receiverDepth - s.posDepth) / s.normalDepth;
          projectedRange = s.posRange + normalOffset * s.normalRange;
        }
      } else {
        const double receiverDepth = depths_[depthIndex];
        if (!prevIsSentinel_) {
          previousNormalOffset =
              (receiverDepth - prevPosDepth_) / prevNormalDepth_;
          previousProjectedRange =
              prevPosRange_ + previousNormalOffset * prevNormalRange_;
          previousReceiverIndex1Based = receiverIndex(previousProjectedRange);
        } else {
          previousReceiverIndex1Based = receiverIndex(previousProjectedRange);
        }
        normalOffset = (receiverDepth - s.posDepth) / s.normalDepth;
        projectedRange = s.posRange + normalOffset * s.normalRange;
      }
      const std::size_t receiverIndex1Based = receiverIndex(projectedRange);
      if (previousReceiverIndex1Based == receiverIndex1Based) {
        continue;
      }
      onCrossing(s, depthIndex, previousProjectedRange, projectedRange,
                 previousNormalOffset, normalOffset,
                 previousReceiverIndex1Based, receiverIndex1Based);
    }

    advancePrev();
  }

 private:
  const ReceiverGrid& receivers_;
  double receiverRangeDelta_;
  double q0_;
  std::size_t depthRowBegin_;
  std::size_t clampedDepthEnd_;
  std::size_t depthCount_;
  bool active_;
  const double* depths_;
  double zFirst_;
  double zLast_;
  double rFirst_;
  double rLast_;
  double minActiveRange_;
  double maxActiveRange_;
  double gridTol_;
  bool prevIsSentinel_;
  double prevPosRange_;
  double prevPosDepth_;
  double prevNormalRange_;
  double prevNormalDepth_;
  double prevF0_{};
  double prevA0_{};
  double prevF1_{};
  double prevA1_{};
};

template <bool IndependentPoints, typename CrossingConsumer>
void forEachRayCenteredCrossingStreaming(
    const ReceiverGrid& receivers, double receiverRangeDelta,
    const RayGeometryView& path, std::size_t pointCount, double q0,
    CrossingConsumer&& onCrossing) {
  if (pointCount == 0U) return;
  recordInfluencePointVisit();
  const auto& p0 = path.points[0U];
  const Vec2 t0 = p0.soundSpeed * p0.slowness;
  const Vec2 n0{.range = t0.depth, .depth = -t0.range};
  const RayCenteredHatAnchor anchor{
      .sentinel = std::abs(n0.depth) < 1.0e-6,
      .posRange = p0.position.range,
      .posDepth = p0.position.depth,
      .normalRange = n0.range,
      .normalDepth = n0.depth,
  };
  RayCenteredCrossingStepper<IndependentPoints> stepper(
      receivers, receiverRangeDelta, pointCount, q0, anchor,
      0U, receivers.depthCount(), 0U, receivers.rangeCount());
  if (!stepper.active()) return;

  double runningKmah = 0.0;
  double previousRange = p0.position.range;
  double previousQ = p0.dynamicQ[0U];
  for (std::size_t index = 1U; index < pointCount; ++index) {
    recordInfluencePointVisit();
    const auto& pt = path.points[index];
    const double currentRange = pt.position.range;
    const double currentQ = pt.dynamicQ[0U];
    const double stepPhase = runningKmah;
    if (crosses(previousQ, currentQ)) {
      runningKmah += std::numbers::pi / 2.0;
    }
    const Vec2 tangent = pt.soundSpeed * pt.slowness;
    const double normalDepth = -tangent.range;
    if (std::abs(normalDepth) >= 1.0e-10) {
      const bool duplicatePoint =
          std::abs(currentRange - previousRange) <
          1000.0 * spacing(currentRange);
      const RayCenteredHatStep step{
          .rightIndex = index,
          .posRange = currentRange,
          .posDepth = pt.position.depth,
          .normalRange = tangent.depth,
          .normalDepth = normalDepth,
          .leftQ = previousQ,
          .rightQ = currentQ,
          .phase = stepPhase,
          .duplicate = duplicatePoint,
      };
      stepper.step(step, onCrossing);
    }
    previousRange = currentRange;
    previousQ = currentQ;
  }
}

template <typename Consumer>
void forEachRayCenteredEvaluation(
    const ReceiverGrid& receivers, double receiverRangeDelta,
    const RayGeometryView& path, const RayFrequencyState& state, double launchSpacing,
    SourceGeometry sourceGeometry, Consumer&& consumer) {
  const std::size_t pointCount = activeCount(state);
  const double q0 = path.points.front().soundSpeed / launchSpacing;
  const double sourceRatio =
      sourceGeometry == SourceGeometry::Line
          ? 1.0
          : std::sqrt(std::abs(std::cos(path.launchAngle)));
  requireFinite(q0, "geometric hat q0");
  requireFinite(sourceRatio, "geometric hat source ratio");

  forEachRayCenteredCrossingStreaming<false>(
      receivers, receiverRangeDelta, path, pointCount, q0,
      [&](const RayCenteredHatStep& step, std::size_t depthIndex,
          double previousProjectedRange, double projectedRange,
          double previousNormalOffset, double normalOffset,
          std::size_t previousReceiverIndex1Based,
          std::size_t receiverIndex1Based) __attribute__((always_inline)) {
        const std::size_t rightIndex = step.rightIndex;
        const std::size_t leftIndex = rightIndex - 1U;
        const double leftQ = step.leftQ;
        const double rightQ = step.rightQ;
        const double phase = step.phase;
        const std::complex<double> leftTau = state.points[leftIndex].complexTravelTime;
        const std::complex<double> rightTau = state.points[rightIndex].complexTravelTime;
        const double segmentPhase = state.points[leftIndex].reflectionPhase + phase;
        bool stepScalarsReady = false;
        double scaledAmplitude = 0.0;
        double receiverDeclinationDegrees = 0.0;

        const auto evaluateReceiver = [&](std::size_t oneBasedRange) {
          recordInfluenceReceiverVisit();
          const std::size_t rangeIndex = oneBasedRange - 1U;
          const auto local = rayCenteredGeometricReceiver(
              receivers.ranges()[rangeIndex], previousProjectedRange, projectedRange,
              previousNormalOffset, normalOffset, leftQ, rightQ);
          const double interpolationWeight = local.interpolationWeight;
          const double interpolatedNormal = local.normalOffset;
          const double q = local.q;
          const double beamRadius = rayCenteredGeometricRadius(q, q0);
          if (interpolatedNormal >= beamRadius) {
            return;
          }
          if (!stepScalarsReady) {
            scaledAmplitude =
                sourceRatio * std::sqrt(path.points[rightIndex].soundSpeed) *
                state.points[rightIndex].amplitude;
            receiverDeclinationDegrees =
                std::atan2(path.points[rightIndex].slowness.depth,
                           path.points[rightIndex].slowness.range) *
                (180.0 / std::numbers::pi);
            stepScalarsReady = true;
          }

          const std::complex<double> delay =
              rayCenteredBeamDelay(leftTau, rightTau, interpolationWeight);
          const double amplitudeConstant =
              rayCenteredHatAmplitude(scaledAmplitude, std::sqrt(std::abs(q)));
          const double hatWeight = geometricHatWeight(beamRadius, interpolatedNormal);
          const double phaseAtReceiver =
              geometricReceiverPhase(segmentPhase, crosses(leftQ, q));

          consumer(RayCenteredEvaluation{
              .depthIndex = depthIndex,
              .rangeIndex = rangeIndex,
              .leftIndex = leftIndex,
              .rightIndex = rightIndex,
              .interpolationWeight = interpolationWeight,
              .normalOffset = interpolatedNormal,
              .q = q,
              .hatWeight = hatWeight,
              .amplitudeConstant = amplitudeConstant,
              .phaseAtReceiver = phaseAtReceiver,
              .delay = delay,
              .receiverDeclinationDegrees = receiverDeclinationDegrees});
        };

        if (receiverIndex1Based > previousReceiverIndex1Based) {
          for (std::size_t oneBasedRange = previousReceiverIndex1Based + 1U;
               oneBasedRange <= receiverIndex1Based; ++oneBasedRange) {
            evaluateReceiver(oneBasedRange);
          }
        } else {
          for (std::size_t oneBasedRange = previousReceiverIndex1Based;
               oneBasedRange >= receiverIndex1Based + 1U; --oneBasedRange) {
            evaluateReceiver(oneBasedRange);
            if (oneBasedRange == receiverIndex1Based + 1U) {
              break;
            }
          }
        }
      });
}

using PrefixBounceCounts = HatBouncePrefixes;

void fillPrefixBounceCounts(const RayGeometryView& path, std::size_t pointCount,
                            PrefixBounceCounts& result) {
  result.top.assign(pointCount, 0);
  result.bottom.assign(pointCount, 0);
  for (const auto& event : path.events) {
    const std::size_t reflected = event.reflectedRayPointIndex;
    if (reflected != event.rayPointIndex + 1U ||
        reflected >= path.points.size()) {
      throw ValidationError(
          "geometric hat reflection event has invalid indices");
    }
    if (reflected >= pointCount) {
      continue;
    }
    auto& count = event.boundary == ReflectionBoundary::SeaSurface
                      ? result.top[reflected]
                      : result.bottom[reflected];
    if (count == std::numeric_limits<std::int32_t>::max()) {
      throw ValidationError("geometric hat bounce count exceeds int32");
    }
    ++count;
  }
  for (std::size_t index = 1U; index < pointCount; ++index) {
    recordInfluencePointVisit();
    result.top[index] += result.top[index - 1U];
    result.bottom[index] += result.bottom[index - 1U];
  }
}

// Fused-kernel entry checks: per-ray checks matching validateField (validate,
// workspace metadata, contiguous active prefix, and ray-state finiteness) with
// fused-prefixed diagnostics. Whole-workspace payload rescans are omitted
// because store-time finiteness checks guard accumulation. Templated over the
// fused workspace kind.
void validateFusedHatInput(std::span<const double> frequencies,
                           const RayGeometryView& path,
                           std::span<const RayFrequencyState> frequencyStates,
                           const ReceiverGrid& receivers,
                           double launchSpacing) {
  const std::size_t frequencyCount = frequencyStates.size();
  if (frequencyCount == 0U) {
    throw ValidationError(
        "fused geometric hat influence requires at least one frequency");
  }
  if (frequencies.size() != frequencyCount) {
    throw ValidationError(
        "fused geometric hat influence requires workspace, frequency, and "
        "frequency-state dimensions of equal size");
  }
  if (!std::isfinite(launchSpacing) || launchSpacing <= 0.0) {
    throw ValidationError(
        "geometric hat launch-angle spacing must be positive and finite");
  }
  if (path.points.size() < 2U) {
    throw ValidationError(
        "fused geometric hat geometry and frequency point counts must match");
  }
  if (receivers.depthCount() == 0U || receivers.rangeCount() == 0U) {
    throw ValidationError("geometric hat requires non-empty receivers");
  }
  for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
       ++frequencyIndex) {
    const RayFrequencyState& state = frequencyStates[frequencyIndex];
    if (frequencies[frequencyIndex] != state.frequency) {
      throw ValidationError(
          "fused geometric hat workspace and ray frequencies must match");
    }
    if (!frequencyStateMatches(state, path.points.size())) {
      throw ValidationError(
          "fused geometric hat geometry and frequency point counts must "
          "match");
    }
    if (state.points.front().active == false) {
      throw ValidationError("geometric hat source point must be active");
    }
    bool inactiveSeen = false;
    for (const RayFrequencyPoint& point : state.points) {
      recordInfluencePointVisit();
      if (inactiveSeen && point.active) {
        throw ValidationError("geometric hat active prefix must be contiguous");
      }
      inactiveSeen = inactiveSeen || !point.active;
      if (!std::isfinite(point.amplitude) || point.amplitude < 0.0 ||
          !std::isfinite(point.reflectionPhase) ||
          !std::isfinite(point.complexTravelTime.real()) ||
          !std::isfinite(point.complexTravelTime.imag())) {
        throw ValidationError("geometric hat frequency point is invalid");
      }
    }
  }
  for (const auto& point : path.points) {
    recordInfluencePointVisit();
    if (!isFinite(point.position) || !isFinite(point.slowness) ||
        !std::isfinite(point.dynamicQ[0U]) ||
        !std::isfinite(point.soundSpeed) || point.soundSpeed <= 0.0 ||
        !std::isfinite(point.realTravelTime)) {
      throw ValidationError("geometric hat ray path contains an invalid state");
    }
  }
}

}  // namespace

GeometricHatInfluence::GeometricHatInfluence(
    ReceiverGrid receivers, CervenyCoordinateSystem coordinates,
    SourceGeometry sourceGeometry, bool independentPoints)
    : receivers_(std::move(receivers)),
      independentPoints_(independentPoints),
      coordinates_(coordinates),
      sourceGeometry_(sourceGeometry),
      receiverRangeDelta_(receivers_.rangeCount() >= 2U
                              ? receivers_.ranges()[1U] -
                                    receivers_.ranges()[0U]
                              : 0.0) {
  if (independentPoints_ && (receivers_.isIrregular() ||
      receivers_.rangeCount() != 1U || receivers_.depthCount() != 1U)) {
    throw ValidationError("independent beam queries require one rectilinear point");
  }

  switch (coordinates_) {
    case CervenyCoordinateSystem::Cartesian:
      break;
    case CervenyCoordinateSystem::RayCentered:
      if (!independentPoints_) {
        validateUniformRanges(receivers_, receiverRangeDelta_);
      }
      break;
    default:
      throw ValidationError("geometric hat coordinate system is invalid");
  }
}

std::optional<GeometricHatDiagnostic> GeometricHatInfluence::accumulate(
    FrequencyWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, double launchAngleSpacingRadians,
    std::optional<GeometricHatDiagnosticRequest> diagnosticRequest,
    std::optional<std::size_t> queryPointCount) const {
  return accumulateField(&workspace, nullptr, path, frequencyState,
                         launchAngleSpacingRadians, diagnosticRequest,
                         queryPointCount);
}

std::optional<GeometricHatDiagnostic>
GeometricHatInfluence::accumulateIntensity(
    IntensityWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState, double launchAngleSpacingRadians,
    std::optional<GeometricHatDiagnosticRequest> diagnosticRequest,
    std::optional<std::size_t> queryPointCount,
    const IntensityContributionWeight* weight) const {
  return accumulateField(nullptr, &workspace, path, frequencyState,
                         launchAngleSpacingRadians, diagnosticRequest,
                         queryPointCount, weight);
}

std::optional<GeometricHatDiagnostic> GeometricHatInfluence::accumulatePrevalidated(
    FrequencyWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState,
    double launchAngleSpacingRadians) const {
  return accumulateField(&workspace, nullptr, path, frequencyState,
                         launchAngleSpacingRadians, std::nullopt, std::nullopt,
                         nullptr, false);
}

std::optional<GeometricHatDiagnostic>
GeometricHatInfluence::accumulateIntensityPrevalidated(
    IntensityWorkspace& workspace, const RayGeometryView& path,
    const RayFrequencyState& frequencyState,
    double launchAngleSpacingRadians) const {
  return accumulateField(nullptr, &workspace, path, frequencyState,
                         launchAngleSpacingRadians, std::nullopt, std::nullopt,
                         nullptr, false);
}

std::optional<GeometricHatDiagnostic> GeometricHatInfluence::accumulateField(
    FrequencyWorkspace* pressureWorkspace,
    IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
    const RayFrequencyState& state, double launchSpacing,
    std::optional<GeometricHatDiagnosticRequest> diagnosticRequest,
    std::optional<std::size_t> queryPointCount,
    const IntensityContributionWeight* weight, bool scanWorkspace) const {
  validateField(receivers_, pressureWorkspace, intensityWorkspace, path, state,
                launchSpacing, diagnosticRequest, queryPointCount,
                scanWorkspace);
  if (coordinates_ == CervenyCoordinateSystem::RayCentered) {
    return accumulateRayCenteredField(pressureWorkspace, intensityWorkspace,
                                      path, state, launchSpacing,
                                      diagnosticRequest, queryPointCount, weight);
  }
  std::optional<GeometricHatDiagnostic> diagnostic;
  if (diagnosticRequest.has_value()) {
    diagnostic.emplace();
    diagnostic->receiverRangeIndex = diagnosticRequest->receiverRangeIndex;
    diagnostic->receiverDepthIndex = diagnosticRequest->receiverDepthIndex;
  }

  const std::size_t pointCount = activeCount(state, queryPointCount);
  const double angularFrequency = 2.0 * std::numbers::pi * state.frequency;
  const double q0 = path.points.front().soundSpeed / launchSpacing;
  const double sourceRatio =
      sourceGeometry_ == SourceGeometry::Line
          ? 1.0
          : std::sqrt(std::abs(std::cos(path.launchAngle)));
  requireFinite(q0, "geometric hat q0");
  requireFinite(sourceRatio, "geometric hat source ratio");

  const std::vector<double>& ranges = receivers_.ranges();
  const auto firstReceiver = std::find_if(
      ranges.begin(), ranges.end(),
      [&](double range) { return range > path.points.front().position.range; });
  std::size_t receiverIndex{};
  if (firstReceiver == ranges.end()) {
    if (!independentPoints_ && path.points.front().slowness.range >= 0.0) {
      return diagnostic;
    }
    receiverIndex = ranges.size() - 1U;
  } else {
    receiverIndex = static_cast<std::size_t>(firstReceiver - ranges.begin());
    if (path.points.front().slowness.range < 0.0 && receiverIndex > 0U) {
      --receiverIndex;
    }
  }

  // Loop invariants of the receiver grid, read once per ray instead of through
  // out-of-line accessors for every receiver. receiverIndex < ranges.size() is
  // maintained by the cursor below, and depthIndex < depthCount by the loop,
  // so the bounds checks of ReceiverGrid::depthAt cannot fire here.
  const std::size_t depthCount = receivers_.receiversPerRange();
  const double* const gridDepths = receivers_.depths().data();
  const std::size_t depthStep = receivers_.isIrregular() ? 0U : 1U;
  const bool hasDiagnostic = diagnosticRequest.has_value();

  const auto runCartesianLoop = [&]<bool PressurePayload, bool Binary32>() {
    double previousRange = path.points.front().position.range;
    double phase = 0.0;
    double previousQ = path.points.front().dynamicQ[0U];
    // Each point is read through the geometry view once; the right point of one
    // segment is the left point of the next (also across skipped segments).
    RayGeometryPoint previousPoint = path.points[0U];
    for (std::size_t rightIndex = 1U; rightIndex < pointCount; ++rightIndex) {
      recordInfluenceSegmentVisit();
      const std::size_t leftIndex = rightIndex - 1U;
      const RayGeometryPoint rightPoint = path.points[rightIndex];
      const RayGeometryPoint& leftPoint = previousPoint;
      struct AdvancePoint {
        RayGeometryPoint& destination;
        const RayGeometryPoint& source;
        ~AdvancePoint() { destination = source; }
      } advancePoint{previousPoint, rightPoint};
      const Vec2 segment = rightPoint.position - leftPoint.position;
      const double rightRange = rightPoint.position.range;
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
      const double leftQ = leftPoint.dynamicQ[0U];
      if (crosses(previousQ, leftQ)) {
        phase += std::numbers::pi / 2.0;
      }
      previousQ = leftQ;

      bool segmentPrepared = false;
      Vec2 tangent{};
      Vec2 normal{};
      GeometricHatDepthWindow depthWindow{};
      std::size_t rectDepthBegin = 0U;
      std::size_t rectDepthEnd = depthCount;
      std::complex<double> leftTau{};
      std::complex<double> rightTau{};
      double deltaTauReal = 0.0;
      double rightAmplitude = 0.0;
      double segmentPhase = 0.0;
      bool segmentLossless = false;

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
            depthWindow = geometricHatDepthWindow(
                leftPoint.position.depth, rightPoint.position.depth,
                leftQ, rightPoint.dynamicQ[0U], q0, tangent.range);
            if (depthStep != 0U) {
              std::tie(rectDepthBegin, rectDepthEnd) =
                  depthIndexRange(gridDepths, depthCount, depthWindow);
            }
            leftTau = state.points[leftIndex].complexTravelTime;
            rightTau = state.points[rightIndex].complexTravelTime;
            deltaTauReal = rightTau.real() - leftTau.real();
            rightAmplitude = state.points[rightIndex].amplitude;
            segmentPhase = state.points[leftIndex].reflectionPhase + phase;
            segmentLossless = (leftTau.imag() == 0.0 && rightTau.imag() == 0.0);
            segmentPrepared = true;
          }
          // BELLHOP InfluenceGeoHatCart pairs each irregular receiver range
          // with Pos%Rz(ir); rectilinear grids keep the shared depth rows.
          // Every iteration below counts exactly one receiver visit, so the
          // counter is advanced once per column.
          if (InfluenceWork* work = currentInfluenceWork()) {
            work->receiverVisits += depthCount;
          }
          const double* const columnDepths =
              gridDepths + (depthStep == 0U ? receiverIndex : 0U);
          const std::size_t depthBegin = depthStep != 0U ? rectDepthBegin : 0U;
          const std::size_t depthEnd = depthStep != 0U ? rectDepthEnd : depthCount;

          const auto runColumn = [&]<bool Lossless>() {
            for (std::size_t depthIndex = depthBegin; depthIndex < depthEnd;
                 ++depthIndex) {
              const Vec2 receiver{
                  .range = receiverRange,
                  .depth = columnDepths[depthIndex * depthStep]};
              if (!depthWindow.contains(receiver.depth)) continue;
              const Vec2 offset = receiver - leftPoint.position;
              const auto local = cartesianGeometricReceiver(
                  offset, tangent, normal, segmentLength, leftQ, rightPoint.dynamicQ[0U]);
              const double interpolationWeight = local.interpolationWeight;
              const double normalOffset = local.normalOffset;
              const double q = local.q;
              const double beamRadius = cartesianGeometricRadius(q, q0);
              if (normalOffset >= beamRadius) {
                continue;
              }

              const double amplitudeConstant =
                  cartesianHatAmplitudeBase(sourceRatio, rightPoint.soundSpeed, q) *
                  rightAmplitude;
              const double hatWeight = geometricHatWeight(beamRadius, normalOffset);
              const double phaseAtReceiver = geometricReceiverPhase(
                  segmentPhase, crosses(previousQ, q));

              std::complex<double> delay{};
              double delayCheckTerm = 0.0;
              if constexpr (Lossless) {
                const double delayReal =
                    leftTau.real() + interpolationWeight * deltaTauReal;
                delay = {delayReal, 0.0};
                delayCheckTerm = delayReal;
              } else {
                delay = cartesianBeamDelay(leftTau, rightTau, interpolationWeight);
                delayCheckTerm = delay.real() + delay.imag();
              }

              std::complex<double> pressureIncrement{};
              double intensityIncrement = 0.0;
              if constexpr (PressurePayload) {
                const double amplitude = amplitudeConstant * hatWeight;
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
                if (!std::isfinite(q + hatWeight + amplitudeConstant +
                                   phaseAtReceiver + delayCheckTerm +
                                   pressureIncrement.real() +
                                   pressureIncrement.imag()) ||
                    !isUpdatedPressureFiniteFast<Binary32>(updated)) [[unlikely]] {
                  validateHatPressureHit(q, hatWeight, amplitudeConstant,
                                         phaseAtReceiver, delay, Lossless,
                                         pressureIncrement, updated);
                }
                cell = updated;
              } else {
                if (weight != nullptr &&
                    !std::isfinite(q + hatWeight + amplitudeConstant +
                                   phaseAtReceiver + delayCheckTerm)) [[unlikely]] {
                  validateHatIntensityHit(q, hatWeight, amplitudeConstant,
                                          phaseAtReceiver, delay, Lossless,
                                          0.0, false, 0.0);
                }
                // BELLHOP squares the attenuated real constant and applies the
                // hat weight once (unlike Cerveny image |contribution|^2).
                const double attenuatedConstant = Lossless
                    ? amplitudeConstant
                    : amplitudeConstant * std::exp((angularFrequency * delay).imag());
                const double power = attenuatedConstant * attenuatedConstant;
                intensityIncrement = power * hatWeight;
                if (weight) {
                  const auto slowness = leftPoint.slowness +
                      interpolationWeight * (rightPoint.slowness - leftPoint.slowness);
                  intensityIncrement = applyIntensityContributionWeight(
                      intensityIncrement, weight, leftIndex, rightIndex,
                      std::atan2(slowness.depth, slowness.range));
                }
                if (!(intensityIncrement >= 0.0) ||
                    !std::isfinite(q + hatWeight + amplitudeConstant +
                                   phaseAtReceiver + delayCheckTerm +
                                   intensityIncrement)) [[unlikely]] {
                  validateHatIntensityHit(q, hatWeight, amplitudeConstant,
                                          phaseAtReceiver, delay, Lossless,
                                          intensityIncrement, false, 0.0);
                }
                intensityWorkspace->addFixed<Binary32>(
                    depthIndex, receiverIndex, intensityIncrement);
              }

              if (hasDiagnostic &&
                  diagnosticRequest->receiverRangeIndex == receiverIndex &&
                  diagnosticRequest->receiverDepthIndex == depthIndex) [[unlikely]] {
                ++diagnostic->evaluationCount;
                if (!diagnostic->evaluated) {
                  diagnostic->evaluated = true;
                  diagnostic->leftPointIndex = leftIndex;
                  diagnostic->rightPointIndex = rightIndex;
                  diagnostic->interpolationWeight = interpolationWeight;
                  diagnostic->normalOffset = normalOffset;
                  diagnostic->qInterpolated = q;
                  diagnostic->hatWeight = hatWeight;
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

        if (ranges[receiverIndex] < rightRange) {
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

  const bool b32 = binary32Accumulation();
  if (pressureWorkspace != nullptr) {
    if (b32) {
      runCartesianLoop.template operator()<true, true>();
    } else {
      runCartesianLoop.template operator()<true, false>();
    }
  } else {
    if (b32) {
      runCartesianLoop.template operator()<false, true>();
    } else {
      runCartesianLoop.template operator()<false, false>();
    }
  }
  return diagnostic;
}

std::optional<GeometricHatDiagnostic>
GeometricHatInfluence::accumulateRayCenteredField(
    FrequencyWorkspace* pressureWorkspace,
    IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
    const RayFrequencyState& state, double launchSpacing,
    std::optional<GeometricHatDiagnosticRequest> diagnosticRequest,
    std::optional<std::size_t> queryPointCount,
    const IntensityContributionWeight* weight) const {
  std::optional<GeometricHatDiagnostic> diagnostic;
  if (diagnosticRequest.has_value()) {
    diagnostic.emplace();
    diagnostic->receiverRangeIndex = diagnosticRequest->receiverRangeIndex;
    diagnostic->receiverDepthIndex = diagnosticRequest->receiverDepthIndex;
  }

  const std::size_t pointCount = activeCount(state, queryPointCount);
  const double angularFrequency = 2.0 * std::numbers::pi * state.frequency;
  const double q0 = path.points.front().soundSpeed / launchSpacing;
  const double sourceRatio =
      sourceGeometry_ == SourceGeometry::Line
          ? 1.0
          : std::sqrt(std::abs(std::cos(path.launchAngle)));
  requireFinite(q0, "geometric hat q0");
  requireFinite(sourceRatio, "geometric hat source ratio");
  const bool hasDiagnostic = diagnosticRequest.has_value();

  const auto runRayCenteredLoop = [&]<bool PressurePayload, bool Binary32>() {
    const auto onCrossing =
        [&](const RayCenteredHatStep& step, std::size_t depthIndex,
            double previousProjectedRange, double projectedRange,
            double previousNormalOffset, double normalOffset,
            std::size_t previousReceiverIndex1Based,
            std::size_t receiverIndex1Based) __attribute__((always_inline)) {
          const std::size_t rightIndex = step.rightIndex;
          const std::size_t leftIndex = rightIndex - 1U;
          const double leftQ = step.leftQ;
          const double rightQ = step.rightQ;
          const double phase = step.phase;
          const std::complex<double> leftTau =
              state.points[leftIndex].complexTravelTime;
          const std::complex<double> rightTau =
              state.points[rightIndex].complexTravelTime;
          const double deltaTauReal = rightTau.real() - leftTau.real();
          const double segmentPhase =
              state.points[leftIndex].reflectionPhase + phase;
          const bool stepLossless =
              (leftTau.imag() == 0.0 && rightTau.imag() == 0.0);
          bool scaledReady = false;
          double scaledAmplitude = 0.0;

          const auto runRanges = [&]<bool Lossless>() __attribute__((always_inline)) {
            const auto evaluateReceiver = [&](std::size_t oneBasedRange) __attribute__((always_inline)) {
              recordInfluenceReceiverVisit();
              const std::size_t rangeIndex = oneBasedRange - 1U;
              const auto local = rayCenteredGeometricReceiver(
                  receivers_.ranges()[rangeIndex], previousProjectedRange, projectedRange,
                  previousNormalOffset, normalOffset, leftQ, rightQ);
              const double interpolationWeight = local.interpolationWeight;
              const double interpolatedNormal = local.normalOffset;
              const double q = local.q;
              const double beamRadius = rayCenteredGeometricRadius(q, q0);
              if (interpolatedNormal >= beamRadius) return;

              if (!scaledReady) {
                scaledAmplitude =
                    sourceRatio * std::sqrt(path.points[rightIndex].soundSpeed) *
                    state.points[rightIndex].amplitude;
                scaledReady = true;
              }
              const double amplitudeConstant =
                  rayCenteredHatAmplitude(scaledAmplitude, std::sqrt(std::abs(q)));
              const double hatWeight = geometricHatWeight(beamRadius, interpolatedNormal);
              const double phaseAtReceiver =
                  geometricReceiverPhase(segmentPhase, crosses(leftQ, q));

              std::complex<double> delay{};
              double delayCheckTerm = 0.0;
              if constexpr (Lossless) {
                const double delayReal =
                    leftTau.real() + interpolationWeight * deltaTauReal;
                delay = {delayReal, 0.0};
                delayCheckTerm = delayReal;
              } else {
                delay = rayCenteredBeamDelay(leftTau, rightTau, interpolationWeight);
                delayCheckTerm = delay.real() + delay.imag();
              }

              std::complex<double> pressureIncrement{};
              double intensityIncrement = 0.0;
              if constexpr (PressurePayload) {
                const double amplitude = amplitudeConstant * hatWeight;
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
                    pressureWorkspace->at(depthIndex, rangeIndex);
                const std::complex<double> updated =
                    accumulateLegacyFixed<Binary32>(cell, pressureIncrement);
                if (!std::isfinite(q + hatWeight + amplitudeConstant +
                                   phaseAtReceiver + delayCheckTerm +
                                   pressureIncrement.real() +
                                   pressureIncrement.imag()) ||
                    !isUpdatedPressureFiniteFast<Binary32>(updated)) [[unlikely]] {
                  validateHatPressureHit(q, hatWeight, amplitudeConstant,
                                         phaseAtReceiver, delay, Lossless,
                                         pressureIncrement, updated);
                }
                cell = updated;
              } else {
                if (weight != nullptr &&
                    !std::isfinite(q + hatWeight + amplitudeConstant +
                                   phaseAtReceiver + delayCheckTerm)) [[unlikely]] {
                  validateHatIntensityHit(q, hatWeight, amplitudeConstant,
                                          phaseAtReceiver, delay, Lossless,
                                          0.0, false, 0.0);
                }
                const double attenuatedConstant = Lossless
                    ? amplitudeConstant
                    : amplitudeConstant * std::exp((angularFrequency * delay).imag());
                const double power = attenuatedConstant * attenuatedConstant;
                intensityIncrement = power * hatWeight;
                if (weight) {
                  const auto slowness = path.points[leftIndex].slowness +
                      interpolationWeight *
                          (path.points[rightIndex].slowness - path.points[leftIndex].slowness);
                  intensityIncrement = applyIntensityContributionWeight(
                      intensityIncrement, weight, leftIndex, rightIndex,
                      std::atan2(slowness.depth, slowness.range));
                }
                if (!(intensityIncrement >= 0.0) ||
                    !std::isfinite(q + hatWeight + amplitudeConstant +
                                   phaseAtReceiver + delayCheckTerm +
                                   intensityIncrement)) [[unlikely]] {
                  validateHatIntensityHit(q, hatWeight, amplitudeConstant,
                                          phaseAtReceiver, delay, Lossless,
                                          intensityIncrement, false, 0.0);
                }
                intensityWorkspace->addFixed<Binary32>(
                    depthIndex, rangeIndex, intensityIncrement);
              }

              if (hasDiagnostic &&
                  diagnosticRequest->receiverRangeIndex == rangeIndex &&
                  diagnosticRequest->receiverDepthIndex == depthIndex) [[unlikely]] {
                ++diagnostic->evaluationCount;
                if (!diagnostic->evaluated) {
                  diagnostic->evaluated = true;
                  diagnostic->leftPointIndex = leftIndex;
                  diagnostic->rightPointIndex = rightIndex;
                  diagnostic->interpolationWeight = interpolationWeight;
                  diagnostic->normalOffset = interpolatedNormal;
                  diagnostic->qInterpolated = q;
                  diagnostic->hatWeight = hatWeight;
                  diagnostic->amplitudeConstant = amplitudeConstant;
                  diagnostic->causticPhase = phaseAtReceiver;
                  diagnostic->delay = delay;
                  diagnostic->pressureIncrement = pressureIncrement;
                  diagnostic->intensityIncrement = intensityIncrement;
                }
              }
            };

            if (receiverIndex1Based > previousReceiverIndex1Based) {
              for (std::size_t oneBasedRange = previousReceiverIndex1Based + 1U;
                   oneBasedRange <= receiverIndex1Based; ++oneBasedRange) {
                evaluateReceiver(oneBasedRange);
              }
            } else {
              for (std::size_t oneBasedRange = previousReceiverIndex1Based;
                   oneBasedRange >= receiverIndex1Based + 1U; --oneBasedRange) {
                evaluateReceiver(oneBasedRange);
                if (oneBasedRange == receiverIndex1Based + 1U) break;
              }
            }
          };

          if (stepLossless) {
            runRanges.template operator()<true>();
          } else {
            runRanges.template operator()<false>();
          }
        };

    if (independentPoints_) {
      forEachRayCenteredCrossingStreaming<true>(
          receivers_, receiverRangeDelta_, path, pointCount, q0, onCrossing);
    } else {
      forEachRayCenteredCrossingStreaming<false>(
          receivers_, receiverRangeDelta_, path, pointCount, q0, onCrossing);
    }
  };

  const bool b32 = binary32Accumulation();
  if (pressureWorkspace != nullptr) {
    if (b32) {
      runRayCenteredLoop.template operator()<true, true>();
    } else {
      runRayCenteredLoop.template operator()<true, false>();
    }
  } else {
    if (b32) {
      runRayCenteredLoop.template operator()<false, true>();
    } else {
      runRayCenteredLoop.template operator()<false, false>();
    }
  }
  return diagnostic;
}

void GeometricHatInfluence::setFusedLaunchAngleStep(double launchAngleStep) {
  fusedLaunchAngleStep_ = launchAngleStep;
}

void GeometricHatInfluence::setFusedDepthRows(std::size_t first,
                                              std::size_t last) {
  fusedDepthRowBegin_ = first;
  fusedDepthRowEnd_ = last;
}

bool GeometricHatInfluence::accumulateFusedPrevalidated(
    FusedPressureWorkspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::size_t rangeBegin, std::size_t rangeEnd,
    CartesianCervenyStatistics* statistics,
    GeometricHatFusedScratch* scratch) const {
  if (independentPoints_) {
    throw ValidationError("independent beam points require scalar field accumulation");
  }

  // Geometric Hat kernels produce no influence counters; the parameter is
  // retained to match the common adapter call signature.
  static_cast<void>(statistics);
  return accumulateFusedImpl<false, false>(
      workspace, frequencies, path, frequencyStates, rangeBegin, rangeEnd, {}, scratch);
}

bool GeometricHatInfluence::accumulateFusedIntensityPrevalidated(
    FusedIntensityWorkspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::size_t rangeBegin, std::size_t rangeEnd,
    CartesianCervenyStatistics* statistics,
    GeometricHatFusedScratch* scratch) const {
  if (independentPoints_) {
    throw ValidationError("independent beam points require scalar field accumulation");
  }

  static_cast<void>(statistics);
  return accumulateFusedImpl<true, false>(
      workspace, frequencies, path, frequencyStates, rangeBegin, rangeEnd, {}, scratch);
}

bool GeometricHatInfluence::accumulateFusedArrivalsPrevalidated(
    BroadbandArrivalWorkspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::size_t rangeBegin, std::size_t rangeEnd,
    ArrivalAccumulationStatistics& statistics,
    GeometricHatFusedScratch* scratch) const {
  std::vector<ArrivalAccumulationStatistics> frequencyStatistics(frequencies.size());
  const bool contributed = accumulateFusedArrivalsPrevalidated(
      workspace, frequencies, path, frequencyStates, rangeBegin, rangeEnd,
      std::span<ArrivalAccumulationStatistics>(frequencyStatistics), scratch);
  for (const auto& value : frequencyStatistics)
    mergeArrivalAccumulationStatistics(statistics, value);
  return contributed;
}

bool GeometricHatInfluence::accumulateFusedArrivalsPrevalidated(
    BroadbandArrivalWorkspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::size_t rangeBegin, std::size_t rangeEnd,
    std::span<ArrivalAccumulationStatistics> statistics,
    GeometricHatFusedScratch* scratch) const {
  if (independentPoints_) {
    throw ValidationError("independent beam points require scalar field accumulation");
  }

  return accumulateFusedImpl<false, true>(workspace, frequencies, path,
                                          frequencyStates, rangeBegin, rangeEnd,
                                          statistics, scratch);
}

// Fused Hat kernel: entry validation plus once-per-ray coordinate routing
// matching accumulateField. Coherent and intensity accumulation share one
// traversal with a per-lane payload branch at the store.
template <bool IntensityPayload, bool ArrivalPayload, typename Workspace>
bool GeometricHatInfluence::accumulateFusedImpl(
    Workspace& workspace, std::span<const double> frequencies,
    const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
    std::size_t rangeBegin, std::size_t rangeEnd,
    std::span<ArrivalAccumulationStatistics> arrivalStatistics,
    GeometricHatFusedScratch* suppliedScratch) const {
  GeometricHatFusedScratch localScratch;
  auto& scratch = suppliedScratch ? *suppliedScratch : localScratch;
  if constexpr (ArrivalPayload) {
    if (arrivalStatistics.size() != frequencies.size())
      throw ValidationError("fused arrival statistics frequency count is invalid");
  }
  if (workspace.frequencyCount() != frequencies.size() ||
      workspace.depthCount() != receivers_.receiversPerRange() ||
      workspace.rangeCount() != receivers_.rangeCount())
    throw ValidationError("fused geometric hat workspace dimensions do not match");
  const auto* shared = scratch.sharedPreparation;
  if (shared != nullptr) {
    if (!shared->matches(path, frequencies, frequencyStates) ||
        shared->launchAngleStep != fusedLaunchAngleStep_ ||
        shared->lineSource != (sourceGeometry_ == SourceGeometry::Line) ||
        shared->activePrefixPointCount.size() != frequencies.size() ||
        shared->angularFrequency.size() != frequencies.size() ||
        shared->rayCenteredPreparedPointCount != shared->unionPrefix ||
        (ArrivalPayload && (shared->bounces.top.size() != shared->unionPrefix ||
                            shared->bounces.bottom.size() != shared->unionPrefix)) ||
        coordinates_ != CervenyCoordinateSystem::RayCentered)
      throw ValidationError("shared ray-centered hat preparation does not match ray or kernel");
  } else if (!scratch.rayInputsPrevalidated) {
    validateFusedHatInput(frequencies, path, frequencyStates, receivers_, fusedLaunchAngleStep_);
  }
  if (rangeBegin >= rangeEnd || rangeEnd > workspace.rangeCount()) {
    throw ValidationError("fused geometric hat range partition is invalid");
  }
  if (coordinates_ == CervenyCoordinateSystem::RayCentered) {
    if (shared == nullptr)
      populateFusedRay(frequencies, path, frequencyStates, ArrivalPayload, scratch.localPreparation);
    const GeometricHatFusedPreparation& prepared =
        shared ? *shared : scratch.localPreparation;
    return accumulateFusedRayCentered<IntensityPayload, ArrivalPayload>(
        workspace, path, frequencyStates, rangeBegin, rangeEnd,
        arrivalStatistics, prepared, scratch);
  }
  return accumulateFusedCartesian<IntensityPayload, ArrivalPayload>(
      workspace, path, frequencyStates, rangeBegin, rangeEnd,
      arrivalStatistics, scratch);
}

// Fused Hat Cartesian traversal: follows the same segment -> monotone range
// cursor -> ascending depths loop as accumulateField. Quantities derived from
// the ray path alone (initial receiver index, cursor movement, segment
// geometry, caustic phase accumulation, interpolation/normal offsets, q,
// beamRadius, hat weight, amplitude base) are frequency-independent and
// computed once; each lane reproduces its own single-frequency loop because
// its active prefix bounds the stored segments and delay, amplitude, and phase
// (reflectionPhase + caustic * pi/2) use the same expressions. Cursor receiver
// runs are intersected with the worker partition [rangeBegin, rangeEnd), while
// cursor anchors keep their full-grid values so later segments match.
template <bool IntensityPayload, bool ArrivalPayload, typename Workspace>
bool GeometricHatInfluence::accumulateFusedCartesian(
    Workspace& workspace, const RayGeometryView& path,
    std::span<const RayFrequencyState> frequencyStates, std::size_t rangeBegin,
    std::size_t rangeEnd,
    std::span<ArrivalAccumulationStatistics> arrivalStatistics,
    GeometricHatFusedScratch& scratch) const {
  const std::size_t frequencyCount = frequencyStates.size();
  auto& activePrefixPointCount = scratch.localPreparation.activePrefixPointCount;
  activePrefixPointCount.resize(frequencyCount);
  auto& angularFrequency = scratch.localPreparation.angularFrequency;
  angularFrequency.resize(frequencyCount);
  auto& segmentLanes = scratch.segmentLanes;
  segmentLanes.reserve(frequencyCount);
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
      sourceGeometry_ == SourceGeometry::Line
          ? 1.0
          : std::sqrt(std::abs(std::cos(path.launchAngle)));
  requireFinite(q0, "geometric hat q0");
  requireFinite(sourceRatio, "geometric hat source ratio");
  [[maybe_unused]] auto& bounces = scratch.localPreparation.bounces;
  if constexpr (ArrivalPayload) {
    fillPrefixBounceCounts(path, unionPrefix, bounces);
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

  const bool irregular = receivers_.isIrregular();
  const std::size_t depthsPerRange = receivers_.receiversPerRange();
  const double* const gridDepths = receivers_.depths().data();
  const std::size_t depthStep = irregular ? 0U : 1U;
  const double sourceDeclinationDegrees =
      ArrivalPayload ? arrivalAngleDegrees(path.launchAngle) : 0.0;

  const auto runFusedCartesian = [&]<bool Binary32>() {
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
      bool segmentLanesReady = false;
      Vec2 tangent{};
      Vec2 normal{};
      double rightQ = 0.0;
      double rightSoundSpeed = 0.0;
      double receiverDeclinationDegrees = 0.0;
      GeometricHatDepthWindow depthWindow{};
      std::size_t rectDepthBegin = 0U;
      std::size_t rectDepthEnd = depthsPerRange;
      bool segmentLossless = false;

      const auto prepareSegmentLanes = [&]() {
        if constexpr (ArrivalPayload) {
          receiverDeclinationDegrees =
              arrivalAngleDegrees(std::atan2(tangent.depth, tangent.range));
        }
        segmentLanes.clear();
        segmentLossless = !ArrivalPayload;
        for (std::size_t frequencyIndex = 0U;
             frequencyIndex < frequencyCount; ++frequencyIndex) {
          if (rightIndex >= activePrefixPointCount[frequencyIndex]) continue;
          const RayFrequencyState& state = frequencyStates[frequencyIndex];
          const RayFrequencyPoint& lp = state.points[leftIndex];
          const RayFrequencyPoint& rp = state.points[rightIndex];
          const std::complex<double> leftTau = lp.complexTravelTime;
          const std::complex<double> rightTau = rp.complexTravelTime;
          if (leftTau.imag() != 0.0 || rightTau.imag() != 0.0) {
            segmentLossless = false;
          }
          segmentLanes.push_back(GeometricHatSegmentLane{
              .frequencyIndex = frequencyIndex,
              .rightAmplitude = rp.amplitude,
              .leftTauReal = leftTau.real(),
              .deltaTauReal = rightTau.real() - leftTau.real(),
              .segmentPhase = lp.reflectionPhase + phase,
              .angularFrequency = angularFrequency[frequencyIndex]});
        }
        segmentLanesReady = true;
      };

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
            rightQ = path.points[rightIndex].dynamicQ[0U];
            rightSoundSpeed = path.points[rightIndex].soundSpeed;
            depthWindow = geometricHatDepthWindow(
                leftPosition.depth, rightPosition.depth, leftQ, rightQ, q0,
                tangent.range);
            if (!irregular) {
              std::tie(rectDepthBegin, rectDepthEnd) =
                  depthIndexRange(gridDepths, depthsPerRange, depthWindow);
            }
            segmentPrepared = true;
          }
          if (InfluenceWork* work = currentInfluenceWork()) {
            work->receiverVisits += depthsPerRange;
          }
          const std::size_t depthBegin = irregular ? 0U : rectDepthBegin;
          const std::size_t depthEnd = irregular ? depthsPerRange : rectDepthEnd;
          if (depthBegin < depthEnd) {
            const double* const columnDepths =
                gridDepths + (irregular ? receiverIndex : 0U);

            const auto applyLanes = [&]<bool Lossless>(
                std::size_t depthIndex, double interpolationWeight, double q,
                double hatWeight, double amplitudeBase,
                bool receiverCausticCross) __attribute__((always_inline)) {
              const GeometricHatSegmentLane* const lanes = segmentLanes.data();
              const std::size_t laneCount = segmentLanes.size();
              std::complex<double>* pressureRow = nullptr;
              double* intensityRow = nullptr;
              if constexpr (!ArrivalPayload && !IntensityPayload) {
                pressureRow = workspace.cell(receiverIndex, depthIndex).data();
              } else if constexpr (!ArrivalPayload && IntensityPayload) {
                intensityRow = workspace.cell(receiverIndex, depthIndex).data();
              }

              for (std::size_t laneIdx = 0U; laneIdx < laneCount; ++laneIdx) {
                const GeometricHatSegmentLane& lane = lanes[laneIdx];
                const std::size_t frequencyIndex = lane.frequencyIndex;
                const double amplitudeConstant =
                    amplitudeBase * lane.rightAmplitude;
                const double phaseAtReceiver = geometricReceiverPhase(
                    lane.segmentPhase, receiverCausticCross);
                if constexpr (Lossless) {
                  const double delayReal =
                      lane.leftTauReal + interpolationWeight * lane.deltaTauReal;
                  if constexpr (IntensityPayload) {
                    const double power = amplitudeConstant * amplitudeConstant;
                    const double intensityIncrement = power * hatWeight;
                    double& intensityValue = intensityRow[frequencyIndex];
                    const double updatedIntensity =
                        accumulateLegacyFixed<Binary32>(intensityValue,
                                                        intensityIncrement);
                    if (!(intensityIncrement >= 0.0) ||
                        !std::isfinite(amplitudeConstant + phaseAtReceiver +
                                       delayReal + intensityIncrement +
                                       updatedIntensity)) [[unlikely]] {
                      validateHatIntensityHit(
                          q, hatWeight, amplitudeConstant, phaseAtReceiver,
                          {delayReal, 0.0}, true, intensityIncrement, true,
                          updatedIntensity);
                    }
                    intensityValue = updatedIntensity;
                  } else {
                    const double amplitude = amplitudeConstant * hatWeight;
                    const double realPhase =
                        lane.angularFrequency * delayReal - phaseAtReceiver;
                    const std::complex<double> pressureIncrement =
                        amplitude *
                        negativeImaginaryExponentialLossless(realPhase);
                    std::complex<double>& pressureValue =
                        pressureRow[frequencyIndex];
                    const std::complex<double> updatedPressure =
                        accumulateLegacyFixed<Binary32>(pressureValue,
                                                        pressureIncrement);
                    if (!std::isfinite(amplitudeConstant + phaseAtReceiver +
                                       delayReal + pressureIncrement.real() +
                                       pressureIncrement.imag()) ||
                        !isUpdatedPressureFiniteFast<Binary32>(
                            updatedPressure)) [[unlikely]] {
                      validateHatPressureHit(
                          q, hatWeight, amplitudeConstant, phaseAtReceiver,
                          {delayReal, 0.0}, true, pressureIncrement,
                          updatedPressure);
                    }
                    pressureValue = updatedPressure;
                  }
                } else {
                  const RayFrequencyState& state = frequencyStates[frequencyIndex];
                  const std::complex<double> delay = cartesianBeamDelay(
                      state.points[leftIndex].complexTravelTime,
                      state.points[rightIndex].complexTravelTime,
                      interpolationWeight);
                  if constexpr (ArrivalPayload) {
                    if (!std::isfinite(amplitudeConstant + phaseAtReceiver +
                                       delay.real() + delay.imag())) [[unlikely]] {
                      validateHatArrivalHit(q, hatWeight, amplitudeConstant,
                                            phaseAtReceiver, delay);
                    }
                    workspace.addCandidate(
                        frequencyIndex,
                        ArrivalCandidate{
                            .amplitude = amplitudeConstant * hatWeight,
                            .phaseRadians = phaseAtReceiver,
                            .delaySeconds = delay,
                            .sourceDeclinationDegrees = sourceDeclinationDegrees,
                            .receiverDeclinationDegrees =
                                receiverDeclinationDegrees,
                            .topBounceCount = bounces.top[rightIndex],
                            .bottomBounceCount = bounces.bottom[rightIndex]},
                        depthIndex, receiverIndex,
                        arrivalStatistics[frequencyIndex]);
                  } else if constexpr (IntensityPayload) {
                    const double attenuatedConstant =
                        amplitudeConstant *
                        std::exp((lane.angularFrequency * delay).imag());
                    const double power = attenuatedConstant * attenuatedConstant;
                    const double intensityIncrement = power * hatWeight;
                    double& intensityValue = intensityRow[frequencyIndex];
                    const double updatedIntensity =
                        accumulateLegacyFixed<Binary32>(intensityValue,
                                                        intensityIncrement);
                    if (!(intensityIncrement >= 0.0) ||
                        !std::isfinite(amplitudeConstant + phaseAtReceiver +
                                       delay.real() + delay.imag() +
                                       intensityIncrement +
                                       updatedIntensity)) [[unlikely]] {
                      validateHatIntensityHit(
                          q, hatWeight, amplitudeConstant, phaseAtReceiver,
                          delay, false, intensityIncrement, true,
                          updatedIntensity);
                    }
                    intensityValue = updatedIntensity;
                  } else {
                    const double amplitude = amplitudeConstant * hatWeight;
                    const std::complex<double> phaseArgument =
                        lane.angularFrequency * delay - phaseAtReceiver;
                    const std::complex<double> pressureIncrement =
                        amplitude *
                        negativeImaginaryExponentialGeometric(phaseArgument);
                    std::complex<double>& pressureValue =
                        pressureRow[frequencyIndex];
                    const std::complex<double> updatedPressure =
                        accumulateLegacyFixed<Binary32>(pressureValue,
                                                        pressureIncrement);
                    if (!std::isfinite(amplitudeConstant + phaseAtReceiver +
                                       delay.real() + delay.imag() +
                                       pressureIncrement.real() +
                                       pressureIncrement.imag()) ||
                        !isUpdatedPressureFiniteFast<Binary32>(
                            updatedPressure)) [[unlikely]] {
                      validateHatPressureHit(
                          q, hatWeight, amplitudeConstant, phaseAtReceiver,
                          delay, false, pressureIncrement, updatedPressure);
                    }
                    pressureValue = updatedPressure;
                  }
                }
              }
            };

            for (std::size_t depthIndex = depthBegin; depthIndex < depthEnd;
                 ++depthIndex) {
              const Vec2 receiver{
                  .range = receiverRange,
                  .depth = columnDepths[depthIndex * depthStep]};
              if (!depthWindow.contains(receiver.depth)) continue;
              const Vec2 offset = receiver - leftPosition;
              const auto local = cartesianGeometricReceiver(
                  offset, tangent, normal, segmentLength, leftQ, rightQ);
              const double interpolationWeight = local.interpolationWeight;
              const double normalOffset = local.normalOffset;
              const double q = local.q;
              const double beamRadius = cartesianGeometricRadius(q, q0);
              if (normalOffset >= beamRadius) {
                continue;
              }
              if (!segmentLanesReady) {
                prepareSegmentLanes();
              }
              const double hatWeight = geometricHatWeight(beamRadius, normalOffset);
              // Shared prefix of the legacy amplitude constant; the lane's own
              // amplitude multiplication preserves the legacy association
              // (sourceRatio * sqrt(...) ) * amplitude.
              const double amplitudeBase =
                  cartesianHatAmplitudeBase(sourceRatio, rightSoundSpeed, q);
              const bool receiverCausticCross = crosses(previousQ, q);
              if (!std::isfinite(q + hatWeight)) [[unlikely]] {
                validateHatQAndWeight(q, hatWeight);
              }
              if (segmentLossless) {
                applyLanes.template operator()<true>(
                    depthIndex, interpolationWeight, q, hatWeight,
                    amplitudeBase, receiverCausticCross);
              } else {
                applyLanes.template operator()<false>(
                    depthIndex, interpolationWeight, q, hatWeight,
                    amplitudeBase, receiverCausticCross);
              }
            }
          }
        }

        if (ranges[receiverIndex] < rightRange) {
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
    runFusedCartesian.template operator()<false>();
  } else if (binary32Accumulation()) {
    runFusedCartesian.template operator()<true>();
  } else {
    runFusedCartesian.template operator()<false>();
  }
  return true;
}

void GeometricHatInfluence::prepareFusedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> states, bool arrivalPayload,
    GeometricHatFusedPreparation& result,
    bool rayInputsPrevalidated) const {
  result.isSharedReady = false;
  if (coordinates_ != CervenyCoordinateSystem::RayCentered)
    throw ValidationError("shared hat preparation requires ray-centered coordinates");
  if (rayInputsPrevalidated) {
    validateFusedProjectedRay(frequencies, path, states);
  } else {
    validateFusedHatInput(frequencies, path, states, receivers_, fusedLaunchAngleStep_);
  }
  populateFusedRay(frequencies, path, states, arrivalPayload, result);
  result.isSharedReady = true;
}

void GeometricHatInfluence::validateFusedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> states) const {
  validateFusedHatInput(frequencies, path, states, receivers_, fusedLaunchAngleStep_);
}

void GeometricHatInfluence::validateFusedProjectedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> states) const {
  const std::size_t frequencyCount = states.size();
  if (frequencyCount == 0U) {
    throw ValidationError(
        "fused geometric hat influence requires at least one frequency");
  }
  if (frequencies.size() != frequencyCount) {
    throw ValidationError(
        "fused geometric hat influence requires workspace, frequency, and "
        "frequency-state dimensions of equal size");
  }
  if (!std::isfinite(fusedLaunchAngleStep_) || fusedLaunchAngleStep_ <= 0.0) {
    throw ValidationError(
        "geometric hat launch-angle spacing must be positive and finite");
  }
  if (path.points.size() < 2U) {
    throw ValidationError(
        "fused geometric hat geometry and frequency point counts must match");
  }
  if (receivers_.depthCount() == 0U || receivers_.rangeCount() == 0U) {
    throw ValidationError("geometric hat requires non-empty receivers");
  }
  for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
       ++frequencyIndex) {
    const RayFrequencyState& state = states[frequencyIndex];
    if (frequencies[frequencyIndex] != state.frequency) {
      throw ValidationError(
          "fused geometric hat workspace and ray frequencies must match");
    }
    if (!frequencyStateMatches(state, path.points.size())) {
      throw ValidationError(
          "fused geometric hat geometry and frequency point counts must match");
    }
    if (!state.points.front().active) {
      throw ValidationError("geometric hat source point must be active");
    }
  }
}

void GeometricHatInfluence::attachSharedFusedPreparation(
    GeometricHatFusedScratch& scratch, const GeometricHatFusedPreparation* prepared) {
  scratch.sharedPreparation = prepared;
}

void GeometricHatInfluence::setFusedRayPrevalidated(
    GeometricHatFusedScratch& scratch, bool prevalidated) noexcept {
  scratch.rayInputsPrevalidated = prevalidated;
}

void GeometricHatInfluence::populateFusedRay(
    std::span<const double> frequencies, const RayGeometryView& path,
    std::span<const RayFrequencyState> frequencyStates, bool arrivalPayload,
    GeometricHatFusedPreparation& result) const {
  const std::size_t frequencyCount = frequencyStates.size();
  auto& activePrefixPointCount = result.activePrefixPointCount;
  if (frequencyCount > activePrefixPointCount.capacity()) activePrefixPointCount.reserve(frequencyCount);
  activePrefixPointCount.resize(frequencyCount);
  auto& angularFrequency = result.angularFrequency;
  if (frequencyCount > angularFrequency.capacity()) angularFrequency.reserve(frequencyCount);
  angularFrequency.resize(frequencyCount);
  std::size_t unionPrefix = 0U;
  for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencyCount;
       ++frequencyIndex) {
    activePrefixPointCount[frequencyIndex] =
        activeCount(frequencyStates[frequencyIndex]);
    unionPrefix = std::max(unionPrefix, activePrefixPointCount[frequencyIndex]);
    angularFrequency[frequencyIndex] =
        2.0 * std::numbers::pi * frequencyStates[frequencyIndex].frequency;
  }
  const double q0 = path.points.front().soundSpeed / fusedLaunchAngleStep_;
  const double sourceRatio =
      sourceGeometry_ == SourceGeometry::Line
          ? 1.0
          : std::sqrt(std::abs(std::cos(path.launchAngle)));
  requireFinite(q0, "geometric hat q0");
  requireFinite(sourceRatio, "geometric hat source ratio");
  if (arrivalPayload) {
    if (unionPrefix > result.bounces.top.capacity()) result.bounces.top.reserve(unionPrefix);
    if (unionPrefix > result.bounces.bottom.capacity()) result.bounces.bottom.reserve(unionPrefix);
    fillPrefixBounceCounts(path, unionPrefix, result.bounces);
  }

  // Compact ray-centered steps (normals, caustic phase, duplicate-range
  // filter) depend only on the ray path and are computed once over the UNION
  // prefix, never per lane.
  prepareRayCenteredSteps(path, unionPrefix,
                          result.rayCenteredAnchor, result.rayCenteredSteps);
  result.rayCenteredPreparedPointCount = unionPrefix;

  result.unionPrefix = unionPrefix;
  result.q0 = q0;
  result.sourceRatio = sourceRatio;
  result.launchAngleStep = fusedLaunchAngleStep_;
  result.lineSource = sourceGeometry_ == SourceGeometry::Line;
  result.bind(path, frequencies, frequencyStates);
}

// Fused Hat ray-centered traversal: shares the exact step table and depth-window
// pruning with the scalar ray-centered path so nonreuse, frequency, and range
// strategies remain bit-for-bit identical. Receiver runs are intersected with
// [rangeBegin, rangeEnd) and depth rows with [fusedDepthRowBegin_, depthRowEnd);
// run anchors keep their full-grid values so interpolation weights match.
template <bool IntensityPayload, bool ArrivalPayload, typename Workspace>
bool GeometricHatInfluence::accumulateFusedRayCentered(
    Workspace& workspace, const RayGeometryView& path,
    std::span<const RayFrequencyState> frequencyStates, std::size_t rangeBegin,
    std::size_t rangeEnd,
    std::span<ArrivalAccumulationStatistics> arrivalStatistics,
    const GeometricHatFusedPreparation& prepared,
    GeometricHatFusedScratch& scratch) const {
  const auto frequencyCount = frequencyStates.size();
  const auto& activePrefixPointCount = prepared.activePrefixPointCount;
  const auto& angularFrequency = prepared.angularFrequency;
  const auto& bounces = prepared.bounces;
  const auto unionPrefix = prepared.unionPrefix;
  const auto q0 = prepared.q0;
  const auto sourceRatio = prepared.sourceRatio;
  const std::size_t depthRowEnd = std::min(fusedDepthRowEnd_, receivers_.depthCount());
  auto& segmentLanes = scratch.segmentLanes;
  segmentLanes.reserve(frequencyCount);
  const double sourceDeclinationDegrees =
      ArrivalPayload ? path.launchAngle * (180.0 / std::numbers::pi) : 0.0;

  RayCenteredCrossingStepper<false> stepper(
      receivers_, receiverRangeDelta_, unionPrefix, q0,
      prepared.rayCenteredAnchor, fusedDepthRowBegin_, depthRowEnd,
      rangeBegin, rangeEnd);
  if (!stepper.active()) return true;

  const auto runFusedRayCentered = [&]<bool Binary32>() {
    bool stepPrepared = false;
    double scaledBaseRight = 0.0;
    double receiverDeclinationDegrees = 0.0;
    bool stepLossless = false;

    const auto onCrossing =
        [&](const RayCenteredHatStep& step, std::size_t depthIndex,
            double previousProjectedRange, double projectedRange,
            double previousNormalOffset, double normalOffset,
            std::size_t previousReceiverIndex1Based,
            std::size_t receiverIndex1Based) __attribute__((always_inline)) {
          const std::size_t rightIndex = step.rightIndex;
          const std::size_t leftIndex = rightIndex - 1U;
          const double leftQ = step.leftQ;
          const double rightQ = step.rightQ;
          const double phase = step.phase;

          const auto evaluateFusedReceiver = [&](std::size_t oneBasedRange) __attribute__((always_inline)) {
            recordInfluenceReceiverVisit();
            const std::size_t rangeIndex = oneBasedRange - 1U;
            const auto local = rayCenteredGeometricReceiver(
                receivers_.ranges()[rangeIndex], previousProjectedRange, projectedRange,
                previousNormalOffset, normalOffset, leftQ, rightQ);
            const double interpolationWeight = local.interpolationWeight;
            const double interpolatedNormal = local.normalOffset;
            const double q = local.q;
            const double beamRadius = rayCenteredGeometricRadius(q, q0);
            if (interpolatedNormal >= beamRadius) {
              return;
            }
            if (!stepPrepared) {
              scaledBaseRight =
                  sourceRatio * std::sqrt(path.points[rightIndex].soundSpeed);
              if constexpr (ArrivalPayload) {
                receiverDeclinationDegrees =
                    std::atan2(path.points[rightIndex].slowness.depth,
                               path.points[rightIndex].slowness.range) *
                    (180.0 / std::numbers::pi);
              }
              segmentLanes.clear();
              stepLossless = !ArrivalPayload;
              for (std::size_t frequencyIndex = 0U;
                   frequencyIndex < frequencyCount; ++frequencyIndex) {
                if (rightIndex >= activePrefixPointCount[frequencyIndex]) continue;
                const RayFrequencyState& state = frequencyStates[frequencyIndex];
                const RayFrequencyPoint& lp = state.points[leftIndex];
                const RayFrequencyPoint& rp = state.points[rightIndex];
                const std::complex<double> leftTau = lp.complexTravelTime;
                const std::complex<double> rightTau = rp.complexTravelTime;
                if (leftTau.imag() != 0.0 || rightTau.imag() != 0.0) {
                  stepLossless = false;
                }
                segmentLanes.push_back(GeometricHatSegmentLane{
                    .frequencyIndex = frequencyIndex,
                    .rightAmplitude = rp.amplitude,
                    .leftTauReal = leftTau.real(),
                    .deltaTauReal = rightTau.real() - leftTau.real(),
                    .segmentPhase = lp.reflectionPhase + phase,
                    .angularFrequency = angularFrequency[frequencyIndex]});
              }
              stepPrepared = true;
            }
            const double hatWeight = geometricHatWeight(beamRadius, interpolatedNormal);
            const double sqrtAbsQ = std::sqrt(std::abs(q));
            const bool receiverCausticCross = crosses(leftQ, q);
            if (!std::isfinite(q + hatWeight)) [[unlikely]] {
              validateHatQAndWeight(q, hatWeight);
            }

            std::complex<double>* pressureRow = nullptr;
            double* intensityRow = nullptr;
            if constexpr (!ArrivalPayload && !IntensityPayload) {
              pressureRow = workspace.cell(rangeIndex, depthIndex).data();
            } else if constexpr (!ArrivalPayload && IntensityPayload) {
              intensityRow = workspace.cell(rangeIndex, depthIndex).data();
            }
            const GeometricHatSegmentLane* const lanes = segmentLanes.data();
            const std::size_t laneCount = segmentLanes.size();

            const auto runLanes = [&]<bool Lossless>() __attribute__((always_inline)) {
              for (std::size_t laneIdx = 0U; laneIdx < laneCount; ++laneIdx) {
                const GeometricHatSegmentLane& lane = lanes[laneIdx];
                const std::size_t frequencyIndex = lane.frequencyIndex;
                // (sourceRatio * sqrt(c)) * amplitude, then divided by
                // sqrt(|q|) to match scaledAmplitudes association.
                const double amplitudeConstant = rayCenteredHatAmplitude(
                    scaledBaseRight * lane.rightAmplitude, sqrtAbsQ);
                const double phaseAtReceiver = geometricReceiverPhase(
                    lane.segmentPhase, receiverCausticCross);
                if constexpr (Lossless) {
                  const double delayReal =
                      lane.leftTauReal + interpolationWeight * lane.deltaTauReal;
                  if constexpr (IntensityPayload) {
                    const double power = amplitudeConstant * amplitudeConstant;
                    const double intensityIncrement = power * hatWeight;
                    double& intensityValue = intensityRow[frequencyIndex];
                    const double updatedIntensity =
                        accumulateLegacyFixed<Binary32>(intensityValue,
                                                        intensityIncrement);
                    if (!(intensityIncrement >= 0.0) ||
                        !std::isfinite(amplitudeConstant + phaseAtReceiver +
                                       delayReal + intensityIncrement +
                                       updatedIntensity)) [[unlikely]] {
                      validateHatIntensityHit(
                          q, hatWeight, amplitudeConstant, phaseAtReceiver,
                          {delayReal, 0.0}, true, intensityIncrement, true,
                          updatedIntensity);
                    }
                    intensityValue = updatedIntensity;
                  } else {
                    const double amplitude = amplitudeConstant * hatWeight;
                    const double realPhase =
                        lane.angularFrequency * delayReal - phaseAtReceiver;
                    const std::complex<double> pressureIncrement =
                        amplitude *
                        negativeImaginaryExponentialLossless(realPhase);
                    std::complex<double>& pressureValue =
                        pressureRow[frequencyIndex];
                    const std::complex<double> updatedPressure =
                        accumulateLegacyFixed<Binary32>(pressureValue,
                                                        pressureIncrement);
                    if (!std::isfinite(amplitudeConstant + phaseAtReceiver +
                                       delayReal + pressureIncrement.real() +
                                       pressureIncrement.imag()) ||
                        !isUpdatedPressureFiniteFast<Binary32>(
                            updatedPressure)) [[unlikely]] {
                      validateHatPressureHit(
                          q, hatWeight, amplitudeConstant, phaseAtReceiver,
                          {delayReal, 0.0}, true, pressureIncrement,
                          updatedPressure);
                    }
                    pressureValue = updatedPressure;
                  }
                } else {
                  const RayFrequencyState& state = frequencyStates[frequencyIndex];
                  const std::complex<double> delay = rayCenteredBeamDelay(
                      state.points[leftIndex].complexTravelTime,
                      state.points[rightIndex].complexTravelTime,
                      interpolationWeight);
                  if constexpr (ArrivalPayload) {
                    if (!std::isfinite(amplitudeConstant + phaseAtReceiver +
                                       delay.real() + delay.imag())) [[unlikely]] {
                      validateHatArrivalHit(q, hatWeight, amplitudeConstant,
                                            phaseAtReceiver, delay);
                    }
                    workspace.addCandidate(
                        frequencyIndex,
                        ArrivalCandidate{
                            .amplitude = amplitudeConstant * hatWeight,
                            .phaseRadians = phaseAtReceiver,
                            .delaySeconds = delay,
                            .sourceDeclinationDegrees = sourceDeclinationDegrees,
                            .receiverDeclinationDegrees =
                                receiverDeclinationDegrees,
                            .topBounceCount = bounces.top[rightIndex],
                            .bottomBounceCount = bounces.bottom[rightIndex]},
                        depthIndex, rangeIndex,
                        arrivalStatistics[frequencyIndex]);
                  } else if constexpr (IntensityPayload) {
                    const double attenuatedConstant =
                        amplitudeConstant *
                        std::exp((lane.angularFrequency * delay).imag());
                    const double power = attenuatedConstant * attenuatedConstant;
                    const double intensityIncrement = power * hatWeight;
                    double& intensityValue = intensityRow[frequencyIndex];
                    const double updatedIntensity =
                        accumulateLegacyFixed<Binary32>(intensityValue,
                                                        intensityIncrement);
                    if (!(intensityIncrement >= 0.0) ||
                        !std::isfinite(amplitudeConstant + phaseAtReceiver +
                                       delay.real() + delay.imag() +
                                       intensityIncrement +
                                       updatedIntensity)) [[unlikely]] {
                      validateHatIntensityHit(
                          q, hatWeight, amplitudeConstant, phaseAtReceiver,
                          delay, false, intensityIncrement, true,
                          updatedIntensity);
                    }
                    intensityValue = updatedIntensity;
                  } else {
                    const double amplitude = amplitudeConstant * hatWeight;
                    const std::complex<double> phaseArgument =
                        lane.angularFrequency * delay - phaseAtReceiver;
                    const std::complex<double> pressureIncrement =
                        amplitude *
                        negativeImaginaryExponentialGeometric(phaseArgument);
                    std::complex<double>& pressureValue =
                        pressureRow[frequencyIndex];
                    const std::complex<double> updatedPressure =
                        accumulateLegacyFixed<Binary32>(pressureValue,
                                                        pressureIncrement);
                    if (!std::isfinite(amplitudeConstant + phaseAtReceiver +
                                       delay.real() + delay.imag() +
                                       pressureIncrement.real() +
                                       pressureIncrement.imag()) ||
                        !isUpdatedPressureFiniteFast<Binary32>(
                            updatedPressure)) [[unlikely]] {
                      validateHatPressureHit(
                          q, hatWeight, amplitudeConstant, phaseAtReceiver,
                          delay, false, pressureIncrement, updatedPressure);
                    }
                    pressureValue = updatedPressure;
                  }
                }
              }
            };

            if (stepLossless) {
              runLanes.template operator()<true>();
            } else {
              runLanes.template operator()<false>();
            }
          };

          // Receiver run of every lane (shared anchors), intersected with the
          // worker's partition [rangeBegin, rangeEnd) in 1-based indices; the
          // legacy ascending/descending order is preserved.
          if (receiverIndex1Based > previousReceiverIndex1Based) {
            const std::size_t firstOneBased =
                std::max(previousReceiverIndex1Based + 1U, rangeBegin + 1U);
            const std::size_t lastOneBased =
                std::min(receiverIndex1Based, rangeEnd);
            for (std::size_t oneBasedRange = firstOneBased;
                 oneBasedRange <= lastOneBased; ++oneBasedRange) {
              evaluateFusedReceiver(oneBasedRange);
            }
          } else {
            const std::size_t firstOneBased =
                std::max(receiverIndex1Based + 1U, rangeBegin + 1U);
            const std::size_t lastOneBased =
                std::min(previousReceiverIndex1Based, rangeEnd);
            if (lastOneBased >= firstOneBased) {
              for (std::size_t oneBasedRange = lastOneBased;; --oneBasedRange) {
                evaluateFusedReceiver(oneBasedRange);
                if (oneBasedRange == firstOneBased) {
                  break;
                }
              }
            }
          }
        };

    for (const RayCenteredHatStep& step : prepared.rayCenteredSteps) {
      stepPrepared = false;
      stepper.step(step, onCrossing);
    }
  };

  if constexpr (ArrivalPayload) {
    runFusedRayCentered.template operator()<false>();
  } else if (binary32Accumulation()) {
    runFusedRayCentered.template operator()<true>();
  } else {
    runFusedRayCentered.template operator()<false>();
  }
  return true;
}

void GeometricHatInfluence::accumulateArrivals(ArrivalWorkspace& workspace,
                                               const RayGeometryView& path,
                                               const RayFrequencyState& state,
                                               double launchSpacing) const {
  if (independentPoints_) {
    throw ValidationError("independent beam points require scalar field accumulation");
  }

  validate(receivers_, path, state, launchSpacing);
  const std::size_t pointCount = activeCount(state);
  const double omega = 2.0 * std::numbers::pi * state.frequency;
  const double q0 = path.points.front().soundSpeed / launchSpacing;
  const double ratio = sourceGeometry_ == SourceGeometry::Line
                           ? 1.0
                           : std::sqrt(std::abs(std::cos(path.launchAngle)));
  if (!std::isfinite(q0) || q0 == 0.0 || !std::isfinite(ratio))
    throw ValidationError("geometric hat source constants are invalid");

  thread_local PrefixBounceCounts bounces;
  fillPrefixBounceCounts(path, pointCount, bounces);
  if (coordinates_ == CervenyCoordinateSystem::RayCentered) {
    const double sourceDeclinationDegrees =
        path.launchAngle * (180.0 / std::numbers::pi);
    forEachRayCenteredEvaluation(
        receivers_, receiverRangeDelta_, path, state, launchSpacing,
        sourceGeometry_, [&](const RayCenteredEvaluation& evaluation) {
          if (!std::isfinite(evaluation.q + evaluation.hatWeight +
                             evaluation.amplitudeConstant +
                             evaluation.phaseAtReceiver +
                             evaluation.delay.real() +
                             evaluation.delay.imag())) [[unlikely]] {
            validateHatArrivalHit(evaluation.q, evaluation.hatWeight,
                                  evaluation.amplitudeConstant,
                                  evaluation.phaseAtReceiver, evaluation.delay);
          }
          workspace.addCandidate(
              state.frequency,
              ArrivalCandidate{
                  .amplitude =
                      evaluation.amplitudeConstant * evaluation.hatWeight,
                  .phaseRadians = evaluation.phaseAtReceiver,
                  .delaySeconds = evaluation.delay,
                  .sourceDeclinationDegrees = sourceDeclinationDegrees,
                  .receiverDeclinationDegrees =
                      evaluation.receiverDeclinationDegrees,
                  .topBounceCount = bounces.top[evaluation.rightIndex],
                  .bottomBounceCount = bounces.bottom[evaluation.rightIndex]},
              evaluation.depthIndex, evaluation.rangeIndex);
        });
    return;
  }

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
  const bool irregular = receivers_.isIrregular();
  const std::size_t depthsPerRange = receivers_.receiversPerRange();
  const double* const gridDepths = receivers_.depths().data();
  const std::size_t depthStep = irregular ? 0U : 1U;
  const double sourceDeclinationDegrees = arrivalAngleDegrees(path.launchAngle);

  double previousRange = path.points.front().position.range;
  double phase = 0.0;
  double previousQ = path.points.front().dynamicQ[0];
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
    double rightAmplitude = 0.0;
    double segmentPhase = 0.0;
    double receiverDeclinationDegrees = 0.0;
    std::complex<double> leftTau{};
    std::complex<double> rightTau{};
    GeometricHatDepthWindow depthWindow{};
    std::size_t rectDepthBegin = 0U;
    std::size_t rectDepthEnd = depthsPerRange;

    for (;;) {
      const double receiverRange = ranges[receiverIndex];
      if (receiverRange >= std::min(previousRange, rightRange) &&
          receiverRange < std::max(previousRange, rightRange)) {
        if (!segmentPrepared) {
          if (length < 0.0) {
            length = std::sqrt(segLenSq);
          }
          const auto frame = geometricSegmentFrame(segment, length);
          tangent = frame.tangent;
          normal = frame.normal;
          rightQ = path.points[right].dynamicQ[0U];
          rightSoundSpeed = path.points[right].soundSpeed;
          rightAmplitude = state.points[right].amplitude;
          segmentPhase = state.points[left].reflectionPhase + phase;
          leftTau = state.points[left].complexTravelTime;
          rightTau = state.points[right].complexTravelTime;
          receiverDeclinationDegrees =
              arrivalAngleDegrees(std::atan2(tangent.depth, tangent.range));
          depthWindow = geometricHatDepthWindow(
              leftPosition.depth, rightPosition.depth, leftQ, rightQ, q0,
              tangent.range);
          if (!irregular) {
            std::tie(rectDepthBegin, rectDepthEnd) =
                depthIndexRange(gridDepths, depthsPerRange, depthWindow);
          }
          segmentPrepared = true;
        }
        const std::size_t depthBegin = irregular ? 0U : rectDepthBegin;
        const std::size_t depthEnd = irregular ? depthsPerRange : rectDepthEnd;
        const double* const columnDepths =
            gridDepths + (irregular ? receiverIndex : 0U);
        if (InfluenceWork* work = currentInfluenceWork()) {
          work->receiverVisits += depthsPerRange;
        }
        for (std::size_t di = depthBegin; di < depthEnd; ++di) {
          const Vec2 receiver{receiverRange, columnDepths[di * depthStep]};
          if (!depthWindow.contains(receiver.depth)) continue;
          const Vec2 offset = receiver - leftPosition;
          const auto local = cartesianGeometricReceiver(
              offset, tangent, normal, length, leftQ, rightQ);
          const double weight = local.interpolationWeight;
          const double normalOffset = local.normalOffset;
          const double q = local.q;
          const double radius = cartesianGeometricRadius(q, q0);
          if (radius == 0.0 || normalOffset >= radius) continue;
          const double hatWeight = (radius - normalOffset) / radius;
          const std::complex<double> delay =
              cartesianBeamDelay(leftTau, rightTau, weight);
          const double amplitude =
              ratio * std::sqrt(rightSoundSpeed / std::abs(q)) *
              rightAmplitude * hatWeight;
          double candidatePhase = segmentPhase;
          if (crosses(previousQ, q)) candidatePhase += std::numbers::pi / 2.0;
          workspace.addCandidate(
              state.frequency,
              ArrivalCandidate{amplitude, candidatePhase, delay,
                               sourceDeclinationDegrees,
                               receiverDeclinationDegrees,
                               bounces.top[right], bounces.bottom[right]},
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
  static_cast<void>(omega);
}

void GeometricHatInfluence::collectEigenrayHits(const EigenrayHitSink& sink,
                                                const RayGeometryView& path,
                                                const RayFrequencyState& state,
                                                double launchSpacing) const {
  if (independentPoints_) {
    throw ValidationError("independent beam points require scalar field accumulation");
  }

  if (!sink) throw ValidationError("geometric hat eigenray hit sink is empty");
  validate(receivers_, path, state, launchSpacing);
  const std::size_t pointCount = activeCount(state);
  if (coordinates_ == CervenyCoordinateSystem::RayCentered) {
    forEachRayCenteredEvaluation(
        receivers_, receiverRangeDelta_, path, state, launchSpacing,
        sourceGeometry_, [&](const RayCenteredEvaluation& evaluation) {
          if (!state.points[evaluation.rightIndex].active) {
            return;
          }
          requireFinite(evaluation.q, "geometric hat interpolated q");
          requireFinite(evaluation.hatWeight, "geometric hat weight");
          requireFinite(evaluation.amplitudeConstant,
                        "geometric hat amplitude constant");
          requireFinite(evaluation.phaseAtReceiver,
                        "geometric hat caustic phase");
          requireFiniteComplex(evaluation.delay, "geometric hat delay");
          const std::size_t prefixPointCount = evaluation.rightIndex + 1U;
          if (prefixPointCount < 2U || prefixPointCount > pointCount) {
            throw ValidationError(
                "geometric hat eigenray prefix is outside the active path");
          }
          sink(EigenrayHit{evaluation.rangeIndex, evaluation.depthIndex,
                           prefixPointCount});
        });
    return;
  }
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
  double previousQ = path.points.front().dynamicQ[0];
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
    const auto depthWindow = geometricHatDepthWindow(
        path.points[left].position.depth, path.points[right].position.depth,
        leftQ, path.points[right].dynamicQ[0U], (path.points.front().soundSpeed / launchSpacing), tangent.range);
    if (crosses(previousQ, leftQ)) previousQ = leftQ;
    const double rightRange = path.points[right].position.range;
    for (;;) {
      const double receiverRange = ranges[receiverIndex];
      if (receiverRange >= std::min(previousRange, rightRange) &&
          receiverRange < std::max(previousRange, rightRange)) {
        // Receiver depths are non-decreasing, so the window is a contiguous index
        // range; depths outside it were skipped one by one with no effect but the
        // visit count, which is added in bulk to keep it unchanged.
        const std::size_t depthsPerRange = receivers_.receiversPerRange();
        std::size_t depthBegin = 0U;
        std::size_t depthEnd = depthsPerRange;
        if (!receivers_.isIrregular()) {
          std::tie(depthBegin, depthEnd) = depthIndexRange(
              receivers_.depths().data(), depthsPerRange, depthWindow);
        }
        if (InfluenceWork* work = currentInfluenceWork()) {
          work->receiverVisits += depthsPerRange;
        }
        for (std::size_t di = depthBegin; di < depthEnd; ++di) {
          const Vec2 receiver{receiverRange,
                              receivers_.depthAt(di, receiverIndex)};
          if (!depthWindow.contains(receiver.depth)) continue;
          const Vec2 offset = receiver - path.points[left].position;
          const auto local = cartesianGeometricReceiver(offset, tangent, normal, length,
              leftQ, path.points[right].dynamicQ[0]);
          if (local.normalOffset < cartesianGeometricRadius(
                  local.q, path.points.front().soundSpeed / launchSpacing))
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

}  // namespace swift_ray::core
