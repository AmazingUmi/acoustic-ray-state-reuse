#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "swift_ray/core/model/beam_curvature.hpp"
#include "swift_ray/core/model/beam_width.hpp"
#include "swift_ray/core/model/environment.hpp"
#include "swift_ray/core/model/launch_fan_planner.hpp"

namespace swift_ray::core {

inline constexpr std::size_t kMaximumReceiverGridValues = 2'000'000U;
inline constexpr std::size_t kMaximumRunRayCount = 2'000'000U;

enum class ReceiverGridLayout {
  Rectilinear,
  Irregular,
};

class ReceiverGrid {
 public:
  ReceiverGrid(std::vector<double> depths, std::vector<double> ranges,
               ReceiverGridLayout layout = ReceiverGridLayout::Rectilinear);

  // Trivial accessors live in the header: influence kernels call them per step.
  [[nodiscard]] const std::vector<double>& depths() const noexcept { return depths_; }
  [[nodiscard]] const std::vector<double>& ranges() const noexcept { return ranges_; }
  [[nodiscard]] std::size_t depthCount() const noexcept { return depths_.size(); }
  [[nodiscard]] std::size_t rangeCount() const noexcept { return ranges_.size(); }
  [[nodiscard]] std::size_t receiversPerRange() const noexcept {
    return isIrregular() ? 1U : depthCount();
  }
  [[nodiscard]] ReceiverGridLayout layout() const noexcept { return layout_; }
  [[nodiscard]] bool isIrregular() const noexcept {
    return layout_ == ReceiverGridLayout::Irregular;
  }
  [[nodiscard]] double depthAt(std::size_t pressureDepthIndex,
                               std::size_t rangeIndex) const {
    if (rangeIndex >= ranges_.size() || pressureDepthIndex >= receiversPerRange()) [[unlikely]] {
      throwIndexOutOfRange();
    }
    return isIrregular() ? depths_[rangeIndex] : depths_[pressureDepthIndex];
  }

 private:
  [[noreturn, gnu::cold, gnu::noinline]] static void throwIndexOutOfRange();

  std::vector<double> depths_;
  std::vector<double> ranges_;
  ReceiverGridLayout layout_{ReceiverGridLayout::Rectilinear};
};

void validateGridArrivalReceiverRanges(const ReceiverGrid& receivers);

class FrequencyGrid {
 public:
  explicit FrequencyGrid(std::vector<double> values);

  [[nodiscard]] const std::vector<double>& values() const noexcept;
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] double designFrequency() const noexcept;

 private:
  std::vector<double> values_;
};

struct Source {
  double depth{};
  double amplitude{1.0};
};

enum class SourceGeometry {
  Point,
  Line,
};

enum class SimulationRunMode {
  Coherent,
  Incoherent,
  SemiCoherent,
  RayTrace,
  Arrivals,
  Eigenray,
};

enum class SimulationValidationScope { Grid, Batch };

enum class FieldAccumulationKind {
  None,
  ComplexPressure,
  Intensity,
};

enum class FieldComponent {
  Pressure,
  Vertical,
  Horizontal,
};

enum class CervenyCoordinateSystem {
  Cartesian,
  RayCentered,
};

[[nodiscard]] bool isTransmissionLossMode(SimulationRunMode mode);
[[nodiscard]] FieldAccumulationKind fieldAccumulationKind(
    SimulationRunMode mode);
[[nodiscard]] bool usesLloydMirror(SimulationRunMode mode);

enum class BeamFamily {
  CervenyGaussian,
  GeometricHat,
  GeometricGaussian,
};

struct SourceBeamPatternSample {
  double angleDegrees{};
  double powerDecibels{};
};

class SourceBeamPattern {
 public:
  bool operator==(const SourceBeamPattern&) const = default;
  [[nodiscard]] static SourceBeamPattern omnidirectional();
  [[nodiscard]] static SourceBeamPattern directional(
      std::vector<SourceBeamPatternSample> samples);

  [[nodiscard]] double amplitudeForLaunchAngle(double launchAngleRadians) const;
  [[nodiscard]] bool isDirectional() const noexcept;
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] std::size_t ownedCapacityBytes() const noexcept {
    return (anglesDegrees_.capacity() + amplitudes_.capacity()) * sizeof(double);
  }
  [[nodiscard]] double minimumAngleDegrees() const noexcept;
  [[nodiscard]] double maximumAngleDegrees() const noexcept;

 private:
  SourceBeamPattern(std::vector<double> anglesDegrees,
                    std::vector<double> amplitudes, bool directional);

  std::vector<double> anglesDegrees_;
  std::vector<double> amplitudes_;
  bool directional_{};
};

struct LaunchFan {
  double minimumAngle{};
  double maximumAngle{};
  std::optional<std::size_t> explicitLaunchAngleCount{};
  std::optional<LaunchAngleDegreeBounds> inputDegreeBounds{};
  LaunchAngleArithmetic angleArithmetic{LaunchAngleArithmetic::ReferenceDegreeSubtab};
  LaunchAngleCountPolicy countPolicy{LaunchAngleCountPolicy::RespectInput};
  // BELLHOP "Nbeams iSingle": trace only this beam (1-based index into the
  // full fan; the angular spacing stays that of the full fan). 0 = all beams.
  std::size_t singleBeamIndex{0U};
};

struct IntegratorSettings {
  double stepLength{};
  double rangeLimit{};
  double depthLimit{};
  std::size_t maximumRayPoints{};
  bool operator==(const IntegratorSettings&) const = default;
};

class SimulationCase {
 public:
  SimulationCase(
      Environment environment, Source source, ReceiverGrid receivers,
      FrequencyGrid frequencies, LaunchFan launchFan,
      IntegratorSettings integrator,
      SourceBeamPattern sourceBeamPattern =
          SourceBeamPattern::omnidirectional(),
      SimulationRunMode runMode = SimulationRunMode::Coherent,
      BeamFamily beamFamily = BeamFamily::CervenyGaussian,
      FieldComponent fieldComponent = FieldComponent::Pressure,
      BoundaryCurvatureMode curvatureMode = BoundaryCurvatureMode::Standard,
      BeamWidthMode beamWidthMode = BeamWidthMode::MinimumWidth,
      CervenyCoordinateSystem cervenyCoordinateSystem =
          CervenyCoordinateSystem::Cartesian,
      SourceGeometry sourceGeometry = SourceGeometry::Point,
      SimulationValidationScope validationScope = SimulationValidationScope::Grid,
      std::optional<BoundaryCurvatureMode> traceCurvatureMode = std::nullopt);
  SimulationCase(
      Environment environment, std::vector<Source> sources,
      ReceiverGrid receivers, FrequencyGrid frequencies, LaunchFan launchFan,
      IntegratorSettings integrator,
      SourceBeamPattern sourceBeamPattern =
          SourceBeamPattern::omnidirectional(),
      SimulationRunMode runMode = SimulationRunMode::Coherent,
      BeamFamily beamFamily = BeamFamily::CervenyGaussian,
      FieldComponent fieldComponent = FieldComponent::Pressure,
      BoundaryCurvatureMode curvatureMode = BoundaryCurvatureMode::Standard,
      BeamWidthMode beamWidthMode = BeamWidthMode::MinimumWidth,
      CervenyCoordinateSystem cervenyCoordinateSystem =
          CervenyCoordinateSystem::Cartesian,
      SourceGeometry sourceGeometry = SourceGeometry::Point,
      SimulationValidationScope validationScope = SimulationValidationScope::Grid,
      std::optional<BoundaryCurvatureMode> traceCurvatureMode = std::nullopt);

  [[nodiscard]] const Environment& environment() const noexcept;
  [[nodiscard]] const Source& source() const noexcept;
  [[nodiscard]] const std::vector<Source>& sources() const noexcept;
  [[nodiscard]] std::size_t sourceCount() const noexcept;
  [[nodiscard]] const ReceiverGrid& receivers() const noexcept;
  [[nodiscard]] const FrequencyGrid& frequencies() const noexcept;
  [[nodiscard]] const LaunchFan& launchFan() const noexcept;
  [[nodiscard]] const LaunchFanPlan& launchFanPlan() const noexcept;
  [[nodiscard]] const IntegratorSettings& integrator() const noexcept;
  [[nodiscard]] const SourceBeamPattern& sourceBeamPattern() const noexcept;
  [[nodiscard]] SimulationRunMode runMode() const noexcept;
  [[nodiscard]] BeamFamily beamFamily() const noexcept;
  [[nodiscard]] FieldComponent fieldComponent() const noexcept;
  [[nodiscard]] SourceGeometry sourceGeometry() const noexcept;
  // Curvature validated against the selected influence family and product.
  [[nodiscard]] BoundaryCurvatureMode curvatureMode() const noexcept;
  // Dynamic reflection condition, including the original ENV setting after
  // overriding its Cerveny influence family.
  [[nodiscard]] BoundaryCurvatureMode traceCurvatureMode() const noexcept;
  [[nodiscard]] BeamWidthMode beamWidthMode() const noexcept;
  [[nodiscard]] CervenyCoordinateSystem cervenyCoordinateSystem()
      const noexcept;

 private:
  Environment environment_;
  std::vector<Source> sources_;
  ReceiverGrid receivers_;
  FrequencyGrid frequencies_;
  LaunchFan launchFan_;
  LaunchFanPlan launchFanPlan_;
  IntegratorSettings integrator_;
  SourceBeamPattern sourceBeamPattern_;
  SimulationRunMode runMode_;
  BeamFamily beamFamily_;
  FieldComponent fieldComponent_;
  SourceGeometry sourceGeometry_{SourceGeometry::Point};
  BoundaryCurvatureMode curvatureMode_;
  BoundaryCurvatureMode traceCurvatureMode_;
  BeamWidthMode beamWidthMode_;
  CervenyCoordinateSystem cervenyCoordinateSystem_;
};

}  // namespace swift_ray::core
