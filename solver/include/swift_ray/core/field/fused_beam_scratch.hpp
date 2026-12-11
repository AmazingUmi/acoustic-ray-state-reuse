#pragma once

#include <complex>
#include <span>
#include <cstdint>
#include <cstddef>
#include <vector>

#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/numerics/vec2.hpp"
#include "swift_ray/core/model/beam_width.hpp"
#include "swift_ray/core/ray/ray_geometry_view.hpp"

namespace swift_ray::core {

class SoundSpeedProfile;

// Scratch belongs to one influence worker. Every call resets the effective
// lengths and initializes all consumed entries; capacities live only as long
// as the owner. A scratch object must not be used concurrently or recursively.
struct CervenyFusedRayValues {
  std::size_t frequencyCount{};
  std::vector<std::complex<double>> q;
  std::vector<std::complex<double>> gamma;
  std::vector<std::int8_t> kmah;

  [[nodiscard]] std::size_t index(std::size_t pointIndex,
                                  std::size_t frequencyIndex) const noexcept {
    return pointIndex * frequencyCount + frequencyIndex;
  }
};

struct CartesianCervenyFusedGeometryPoint {
  Vec2 tangent;
  double soundSpeedSquared{};
  double alongGradient{};
  double normalGradient{};
  double tangentRangeSquared{};
  double tangentDepthSquared{};
};

// Shared preparation borrows immutable input arrays for the duration of a
// completed projection batch. Reusing the backing storage for another batch
// invalidates the preparation even when the addresses would still match.
struct FusedCervenyEpsilonInputs {
  BeamWidthMode widthMode{};
  double sourceSoundSpeed{};
  double sourceDepthGradient{};
  double launchAngleStep{};
  double loopRange{};
  double epsilonMultiplier{};
  bool operator==(const FusedCervenyEpsilonInputs&) const = default;
};


class FusedBeamPreparationIdentity {
 protected:
  void bind(const RayGeometryView& path, std::span<const double> frequencies,
            std::span<const RayFrequencyState> states) noexcept {
    geometryIdentity = path.points;
    events = path.events;
    launchAngle = path.launchAngle;
    frequencyCount = frequencies.size();
    frequencyIdentity = frequencies.data();
    stateIdentity = states.data();
  }
  [[nodiscard]] bool matches(const RayGeometryView& path,
                             std::span<const double> frequencies,
                             std::span<const RayFrequencyState> states) const noexcept {
    return isSharedReady && launchAngle == path.launchAngle &&
           geometryIdentity == path.points &&
           events.data() == path.events.data() && events.size() == path.events.size() &&
           frequencyIdentity == frequencies.data() && stateIdentity == states.data() &&
           frequencies.size() == frequencyCount && states.size() == frequencyCount &&
           unionPrefix > 0U &&
           unionPrefix <= path.points.size();
  }

  template <typename... T>
  static std::size_t capacityOf(const std::vector<T>&... values) noexcept {
    return ((values.capacity() * sizeof(T)) + ...);
  }

  bool isSharedReady{};
  std::size_t unionPrefix{};

 private:
  RayGeometryView::Points geometryIdentity;
  std::span<const ReflectionEvent> events;
  double launchAngle{};
  std::size_t frequencyCount{};
  const RayFrequencyState* stateIdentity{};
  const double* frequencyIdentity{};
};

class CartesianCervenyFusedPreparation : private FusedBeamPreparationIdentity {
 public:
  [[nodiscard]] std::size_t allocatedCapacityBytes() const noexcept {
    return capacityOf(ray.q, ray.gamma, ray.kmah, activePrefixPointCount,
                      angularFrequency, radiusMax, epsilonMagnitude);
  }
  [[nodiscard]] std::span<const std::size_t> activePrefixes() const noexcept {
    return activePrefixPointCount;
  }

 private:
  friend class CartesianCervenyInfluence;
  CervenyFusedRayValues ray;
  std::vector<std::size_t> activePrefixPointCount;
  std::vector<double> angularFrequency, radiusMax, epsilonMagnitude;
  const SoundSpeedProfile* profileIdentity{};
  BeamWidthMode widthMode{};
  FusedCervenyEpsilonInputs epsilonInputs;
};

struct CartesianCervenyRangeLane {
  std::size_t frequencyIndex{};
  double angularFrequency{};
  double radiusMax{};
  double twoRadiusMax{};
  double negOmegaGammaImag{};
  double rightAmplitude{};
  double rightReflectionPhase{};
  std::complex<double> tau;
  std::complex<double> gamma;
  std::complex<double> corrected;
};

struct CartesianCervenyFusedScratch {
  CartesianCervenyFusedPreparation localPreparation;
  std::vector<CartesianCervenyFusedGeometryPoint> geometry;
  std::vector<std::uint8_t> activeMask;
  std::vector<std::uint8_t> rangeEligible;
  std::vector<std::size_t> eligibleLanes;
  std::vector<std::uint8_t> laneHit;
  std::vector<double> negOmegaGammaImag;
  std::vector<double> twoRadiusMax;
  std::vector<double> rightAmplitude;
  std::vector<double> rightReflectionPhase;
  std::vector<std::complex<double>> q, tau, gamma, principal, corrected, imageSum;
  std::vector<CartesianCervenyRangeLane> rangeLanes;

 private:
  friend class CartesianCervenyInfluence;
  const CartesianCervenyFusedPreparation* sharedPreparation{};
  bool rayInputsPrevalidated{false};
};

struct RayCenteredCervenyAcceptedStep {
  std::size_t rightIndex{};
  double posRange{};
  double posDepth{};
  double normalRange{};
  double normalDepth{};
  double maxEffectiveHalfWidth{};
  bool duplicatePoint{};
};

class RayCenteredCervenyFusedPreparation : private FusedBeamPreparationIdentity {
 public:
  [[nodiscard]] std::size_t allocatedCapacityBytes() const noexcept {
    return capacityOf(ray.q, ray.gamma, ray.kmah, activePrefixPointCount,
                      acceptedCountPerFreq, angularFrequency, radiusMax,
                      epsilonMagnitude, acceptedSteps);
  }
  [[nodiscard]] std::span<const std::size_t> activePrefixes() const noexcept {
    return activePrefixPointCount;
  }

 private:
  friend class RayCenteredCervenyInfluence;
  CervenyFusedRayValues ray;
  std::vector<RayCenteredCervenyAcceptedStep> acceptedSteps;
  std::vector<std::size_t> activePrefixPointCount;
  std::vector<std::size_t> acceptedCountPerFreq;
  std::vector<double> angularFrequency, radiusMax, epsilonMagnitude;
  BeamWidthMode widthMode{};
  int beamWindow{};
  bool allSameActivePrefix{};
  bool boundedQGamma{};
  FusedCervenyEpsilonInputs epsilonInputs;
};

struct RayCenteredCervenyFusedScratch {
  RayCenteredCervenyFusedPreparation localPreparation;
  std::vector<double> normalSign;
  std::vector<std::size_t> previousReceiverIndex1Based;
  std::vector<double> previousProjectedRange, previousNormalOffset;

 private:
  friend class RayCenteredCervenyInfluence;
  const RayCenteredCervenyFusedPreparation* sharedPreparation{};
  bool rayInputsPrevalidated{false};
};

struct HatBouncePrefixes {
  std::vector<std::int32_t> top;
  std::vector<std::int32_t> bottom;
};

struct RayCenteredHatAnchor {
  bool sentinel{};
  double posRange{};
  double posDepth{};
  double normalRange{};
  double normalDepth{};
};

struct RayCenteredHatStep {
  std::size_t rightIndex{};
  double posRange{};
  double posDepth{};
  double normalRange{};
  double normalDepth{};
  double leftQ{};
  double rightQ{};
  double phase{};
  bool duplicate{};
};

class GeometricHatFusedPreparation : private FusedBeamPreparationIdentity {
 public:
  [[nodiscard]] std::size_t allocatedCapacityBytes() const noexcept {
    return capacityOf(activePrefixPointCount, angularFrequency,
                      rayCenteredSteps, bounces.top, bounces.bottom);
  }
  [[nodiscard]] std::span<const std::size_t> activePrefixes() const noexcept {
    return activePrefixPointCount;
  }

 private:
  friend class GeometricHatInfluence;
  std::vector<std::size_t> activePrefixPointCount;
  std::vector<double> angularFrequency;
  RayCenteredHatAnchor rayCenteredAnchor{};
  std::vector<RayCenteredHatStep> rayCenteredSteps;
  std::size_t rayCenteredPreparedPointCount{};
  HatBouncePrefixes bounces;
  double q0{};
  double sourceRatio{};
  double launchAngleStep{};
  bool lineSource{};
};

struct GeometricHatSegmentLane {
  std::size_t frequencyIndex{};
  double rightAmplitude{};
  double leftTauReal{};
  double deltaTauReal{};
  double segmentPhase{};
  double angularFrequency{};
};

struct GeometricHatFusedScratch {
  GeometricHatFusedPreparation localPreparation;
  std::vector<GeometricHatSegmentLane> segmentLanes;

 private:
  friend class GeometricHatInfluence;
  const GeometricHatFusedPreparation* sharedPreparation{};
  bool rayInputsPrevalidated{false};
};

struct GeometricGaussianSegmentLane {
  std::size_t frequencyIndex{};
  double minimumDepth{};
  double maximumDepth{};
  double broadeningSigma{};
  double capAmplitudeConstant{};
  double rightAmplitude{};
  double leftTauReal{};
  double deltaTauReal{};
  double segmentPhase{};
  double angularFrequency{};
};

struct GeometricGaussianFusedScratch {
  std::vector<std::size_t> activePrefixPointCount;
  std::vector<double> angularFrequency;
  std::vector<std::int32_t> top;
  std::vector<std::int32_t> bottom;
  std::vector<double> wavelengthSigma;
  std::vector<double> nearFieldSigma;
  std::vector<GeometricGaussianSegmentLane> segmentLanes;

 private:
  friend class GeometricGaussianInfluence;
  bool rayInputsPrevalidated{false};
};

}  // namespace swift_ray::core
