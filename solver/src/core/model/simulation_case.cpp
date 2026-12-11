#include "swift_ray/core/numerics/equal_spacing.hpp"
#include "swift_ray/core/model/simulation_case.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

#include "swift_ray/core/acoustics/attenuation.hpp"
#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/arrival.hpp"
#include "swift_ray/core/model/sound_speed_evaluator.hpp"

namespace swift_ray::core {
namespace {

void requireFinite(double value, const std::string& name) {
  if (!std::isfinite(value)) {
    throw ValidationError(name + " must be finite");
  }
}

void validateStrictlyIncreasing(const std::vector<double>& values,
                                const std::string& name,
                                bool allowRepeats = false) {
  if (values.empty()) {
    throw ValidationError(name + " must not be empty");
  }
  for (std::size_t index = 0; index < values.size(); ++index) {
    requireFinite(values[index], name);
    if (index > 0U && (allowRepeats ? values[index - 1U] > values[index]
                                    : values[index - 1U] >= values[index])) {
      throw ValidationError(name + (allowRepeats ? " must be non-decreasing"
                                                 : " must be strictly increasing"));
    }
  }
}


// BELLHOP traces the real part of the complex N2-linear profile, so with
// volume attenuation the ray geometry itself depends on frequency. Only a
// single-frequency case can carry that geometry; multi-frequency cases keep
// the frequency-independent lossless N2 geometry that reuse requires.
Environment withFrequencyGeometry(Environment environment,
                                  const FrequencyGrid& frequencies) {
  const SoundSpeedProfile& profile = environment.soundSpeedProfile();
  if (profile.interpolationKind() != SspInterpolationKind::N2Linear ||
      frequencies.size() != 1U) {
    return environment;
  }
  const double frequency = frequencies.values().front();
  const AbsorptionModelPrepared absorption(environment.volumeAttenuation());
  std::vector<double> imaginary;
  imaginary.reserve(profile.points().size());
  bool anyLoss = false;
  for (const SoundSpeedPoint& point : profile.points()) {
    const double value =
        absorption
            .convert(point.attenuation, frequency, point.soundSpeed,
                     point.depth)
            .imaginarySoundSpeed;
    anyLoss = anyLoss || value != 0.0;
    imaginary.push_back(value);
  }
  if (!anyLoss) return environment;
  return Environment(profile.withGeometryImaginarySpeeds(std::move(imaginary)),
                     environment.seaSurface(), environment.seabed(),
                     environment.volumeAttenuation());
}

std::size_t checkedProduct(std::size_t left, std::size_t right,
                           const std::string& name) {
  if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
    throw ValidationError(name + " dimensions overflow size_t");
  }
  return left * right;
}

void validateRunMode(SimulationRunMode mode) {
  switch (mode) {
    case SimulationRunMode::Coherent:
    case SimulationRunMode::Incoherent:
    case SimulationRunMode::SemiCoherent:
    case SimulationRunMode::RayTrace:
    case SimulationRunMode::Arrivals:
    case SimulationRunMode::Eigenray:
      return;
  }
  throw ValidationError("simulation run mode is invalid");
}

void validateBeamFamily(BeamFamily family) {
  switch (family) {
    case BeamFamily::CervenyGaussian:
    case BeamFamily::GeometricHat:
    case BeamFamily::GeometricGaussian:
      return;
  }
  throw ValidationError("beam family is invalid");
}

void validateFieldComponent(FieldComponent component) {
  switch (component) {
    case FieldComponent::Pressure:
    case FieldComponent::Vertical:
    case FieldComponent::Horizontal:
      return;
  }
  throw ValidationError("field component is invalid");
}

void validateSourceGeometry(SourceGeometry geometry) {
  switch (geometry) {
    case SourceGeometry::Point:
    case SourceGeometry::Line:
      return;
  }
  throw ValidationError("simulation case source geometry is invalid");
}

void validateCurvatureMode(BoundaryCurvatureMode mode) {
  switch (mode) {
    case BoundaryCurvatureMode::Standard:
    case BoundaryCurvatureMode::Double:
    case BoundaryCurvatureMode::Zero:
      return;
  }
  throw ValidationError("boundary curvature mode is invalid");
}

void validateBeamWidthMode(BeamWidthMode mode) {
  switch (mode) {
    case BeamWidthMode::SpaceFilling:
    case BeamWidthMode::MinimumWidth:
    case BeamWidthMode::Wkb:
      return;
  }
  throw ValidationError("beam width mode is invalid");
}

void validateCervenyCoordinateSystem(CervenyCoordinateSystem coordinates) {
  switch (coordinates) {
    case CervenyCoordinateSystem::Cartesian:
    case CervenyCoordinateSystem::RayCentered:
      return;
  }
  throw ValidationError("Cerveny coordinate system is invalid");
}

void validateRayCenteredReceiverRanges(const ReceiverGrid& receivers) {
  if (receivers.rangeCount() < 2U) {
    throw ValidationError(
        "ray-centered Cerveny requires at least two receiver ranges");
  }
  const std::vector<double>& ranges = receivers.ranges();
  const double delta = ranges[1U] - ranges[0U];
  if (!isEquallySpaced(ranges, delta)) {
    throw ValidationError(
        "ray-centered Cerveny receiver ranges must be equally spaced");
  }
}

}  // namespace

bool isTransmissionLossMode(SimulationRunMode mode) {
  switch (mode) {
    case SimulationRunMode::Coherent:
    case SimulationRunMode::Incoherent:
    case SimulationRunMode::SemiCoherent:
      return true;
    case SimulationRunMode::RayTrace:
    case SimulationRunMode::Arrivals:
    case SimulationRunMode::Eigenray:
      return false;
  }
  throw ValidationError("simulation run mode is invalid");
}

FieldAccumulationKind fieldAccumulationKind(SimulationRunMode mode) {
  switch (mode) {
    case SimulationRunMode::Coherent:
      return FieldAccumulationKind::ComplexPressure;
    case SimulationRunMode::Incoherent:
    case SimulationRunMode::SemiCoherent:
      return FieldAccumulationKind::Intensity;
    case SimulationRunMode::RayTrace:
    case SimulationRunMode::Arrivals:
    case SimulationRunMode::Eigenray:
      return FieldAccumulationKind::None;
  }
  throw ValidationError("simulation run mode is invalid");
}

bool usesLloydMirror(SimulationRunMode mode) {
  switch (mode) {
    case SimulationRunMode::Coherent:
    case SimulationRunMode::Incoherent:
    case SimulationRunMode::RayTrace:
    case SimulationRunMode::Arrivals:
    case SimulationRunMode::Eigenray:
      return false;
    case SimulationRunMode::SemiCoherent:
      return true;
  }
  throw ValidationError("simulation run mode is invalid");
}

ReceiverGrid::ReceiverGrid(std::vector<double> depths,
                           std::vector<double> ranges,
                           ReceiverGridLayout layout)
    : depths_(std::move(depths)), ranges_(std::move(ranges)), layout_(layout) {
  // Depths may repeat: BELLHOP clamps receivers that fall outside the nominal
  // water column onto its bounds, which leaves equal neighbouring depths.
  validateStrictlyIncreasing(depths_, "receiver depths", true);
  validateStrictlyIncreasing(ranges_, "receiver ranges");
  // Negative receiver ranges are accepted as BELLHOP does: beams travel toward
  // increasing range only, so they receive no contribution.
  if (layout_ == ReceiverGridLayout::Irregular &&
      depths_.size() != ranges_.size()) {
    throw ValidationError(
        "irregular receiver depth and range counts must match");
  }
}

void ReceiverGrid::throwIndexOutOfRange() {
  throw std::out_of_range("receiver-grid index is out of range");
}

void validateGridArrivalReceiverRanges(const ReceiverGrid& receivers) {
  // ReceiverGrid guarantees a nonempty, finite, ascending range axis.
  if (receivers.ranges().front() < 0.0) {
    throw ValidationError("ARR receiver range must be finite and non-negative");
  }
}

FrequencyGrid::FrequencyGrid(std::vector<double> values)
    : values_(std::move(values)) {
  if (values_.empty()) {
    throw ValidationError("frequency grid must not be empty");
  }
  for (std::size_t index = 0U; index < values_.size(); ++index) {
    const double value = values_[index];
    requireFinite(value, "frequency");
    if (value <= 0.0) {
      throw ValidationError("frequencies must be positive");
    }
    if (index > 0U && values_[index - 1U] >= value) {
      throw ValidationError("frequency grid must be strictly increasing");
    }
  }
}

const std::vector<double>& FrequencyGrid::values() const noexcept {
  return values_;
}

std::size_t FrequencyGrid::size() const noexcept { return values_.size(); }

double FrequencyGrid::designFrequency() const noexcept {
  return values_.back();
}

SourceBeamPattern::SourceBeamPattern(std::vector<double> anglesDegrees,
                                     std::vector<double> amplitudes,
                                     bool directional)
    : anglesDegrees_(std::move(anglesDegrees)),
      amplitudes_(std::move(amplitudes)),
      directional_(directional) {}

SourceBeamPattern SourceBeamPattern::omnidirectional() {
  return SourceBeamPattern({-180.0, 180.0}, {1.0, 1.0}, false);
}

SourceBeamPattern SourceBeamPattern::directional(
    std::vector<SourceBeamPatternSample> samples) {
  if (samples.size() < 2U) {
    throw ValidationError("source beam pattern requires at least two samples");
  }
  std::vector<double> angles;
  std::vector<double> amplitudes;
  angles.reserve(samples.size());
  amplitudes.reserve(samples.size());
  for (const SourceBeamPatternSample& sample : samples) {
    requireFinite(sample.angleDegrees, "source beam pattern angle");
    requireFinite(sample.powerDecibels, "source beam pattern power");
    if (!angles.empty() && angles.back() >= sample.angleDegrees) {
      throw ValidationError(
          "source beam pattern angles must be strictly increasing");
    }
    const double amplitude = std::pow(10.0, sample.powerDecibels / 20.0);
    if (!std::isfinite(amplitude) || amplitude < 0.0) {
      throw ValidationError(
          "source beam pattern conversion produced an invalid amplitude");
    }
    angles.push_back(sample.angleDegrees);
    amplitudes.push_back(amplitude);
  }
  return SourceBeamPattern(std::move(angles), std::move(amplitudes), true);
}

double SourceBeamPattern::amplitudeForLaunchAngle(
    double launchAngleRadians) const {
  requireFinite(launchAngleRadians, "source beam pattern launch angle");
  const double angleDegrees = launchAngleRadians * (180.0 / std::numbers::pi);
  const auto upper = std::lower_bound(anglesDegrees_.begin(),
                                      anglesDegrees_.end(), angleDegrees);
  std::size_t leftIndex = 0U;
  if (upper == anglesDegrees_.end()) {
    leftIndex = anglesDegrees_.size() - 2U;
  } else if (upper != anglesDegrees_.begin()) {
    leftIndex = static_cast<std::size_t>(
        std::distance(anglesDegrees_.begin(), upper) - 1);
  }
  const double fraction =
      (angleDegrees - anglesDegrees_[leftIndex]) /
      (anglesDegrees_[leftIndex + 1U] - anglesDegrees_[leftIndex]);
  return (1.0 - fraction) * amplitudes_[leftIndex] +
         fraction * amplitudes_[leftIndex + 1U];
}

bool SourceBeamPattern::isDirectional() const noexcept { return directional_; }

std::size_t SourceBeamPattern::size() const noexcept {
  return anglesDegrees_.size();
}

double SourceBeamPattern::minimumAngleDegrees() const noexcept {
  return anglesDegrees_.front();
}

double SourceBeamPattern::maximumAngleDegrees() const noexcept {
  return anglesDegrees_.back();
}

SimulationCase::SimulationCase(Environment environment, Source source,
                               ReceiverGrid receivers,
                               FrequencyGrid frequencies, LaunchFan launchFan,
                               IntegratorSettings integrator,
                               SourceBeamPattern sourceBeamPattern,
                               SimulationRunMode runMode, BeamFamily beamFamily,
                               FieldComponent fieldComponent,
                               BoundaryCurvatureMode curvatureMode,
                               BeamWidthMode beamWidthMode,
                               CervenyCoordinateSystem cervenyCoordinateSystem,
                               SourceGeometry sourceGeometry,
                               SimulationValidationScope validationScope,
                               std::optional<BoundaryCurvatureMode> traceCurvatureMode)
    : SimulationCase(std::move(environment), std::vector<Source>{source},
                     std::move(receivers), std::move(frequencies), launchFan,
                     integrator, std::move(sourceBeamPattern), runMode,
                     beamFamily, fieldComponent, curvatureMode, beamWidthMode,
                     cervenyCoordinateSystem, sourceGeometry, validationScope,
                     traceCurvatureMode) {}

SimulationCase::SimulationCase(
    Environment environment, std::vector<Source> sources,
    ReceiverGrid receivers, FrequencyGrid frequencies, LaunchFan launchFan,
    IntegratorSettings integrator, SourceBeamPattern sourceBeamPattern,
    SimulationRunMode runMode, BeamFamily beamFamily,
    FieldComponent fieldComponent, BoundaryCurvatureMode curvatureMode,
    BeamWidthMode beamWidthMode,
    CervenyCoordinateSystem cervenyCoordinateSystem,
    SourceGeometry sourceGeometry,
    SimulationValidationScope validationScope,
    std::optional<BoundaryCurvatureMode> traceCurvatureMode)
    : environment_(withFrequencyGeometry(std::move(environment), frequencies)),
      sources_(std::move(sources)),
      receivers_(std::move(receivers)),
      frequencies_(std::move(frequencies)),
      launchFan_(launchFan),
      integrator_(integrator),
      sourceBeamPattern_(std::move(sourceBeamPattern)),
      runMode_(runMode),
      beamFamily_(beamFamily),
      fieldComponent_(fieldComponent),
      sourceGeometry_(sourceGeometry),
      curvatureMode_(curvatureMode),
      traceCurvatureMode_(traceCurvatureMode.value_or(curvatureMode)),
      beamWidthMode_(beamWidthMode),
      cervenyCoordinateSystem_(cervenyCoordinateSystem) {
  validateRunMode(runMode_);
  validateBeamFamily(beamFamily_);
  validateFieldComponent(fieldComponent_);
  validateSourceGeometry(sourceGeometry_);
  validateCurvatureMode(curvatureMode_);
  validateCurvatureMode(traceCurvatureMode_);
  validateBeamWidthMode(beamWidthMode_);
  validateCervenyCoordinateSystem(cervenyCoordinateSystem_);
  // As in BELLHOP, arrivals are a product of the geometric hat and Gaussian beams only (Grid, Batch and Timeseries).
  if (runMode_ == SimulationRunMode::Arrivals &&
      beamFamily_ != BeamFamily::GeometricHat &&
      beamFamily_ != BeamFamily::GeometricGaussian) {
    throw ValidationError("arrivals require geometric hat or Gaussian beams");
  }
  const bool gridArrivals = validationScope == SimulationValidationScope::Grid &&
                           runMode_ == SimulationRunMode::Arrivals;
  if (gridArrivals) validateGridArrivalReceiverRanges(receivers_);
  if (validationScope == SimulationValidationScope::Batch &&
      (runMode_ == SimulationRunMode::RayTrace ||
       runMode_ == SimulationRunMode::Eigenray ||
       fieldComponent_ != FieldComponent::Pressure ||
       sourceGeometry_ != SourceGeometry::Point ||
       receivers_.isIrregular() || sourceBeamPattern_.isDirectional())) {
    throw ValidationError("batch C/I/S/ARR requires pressure, point source, "
                          "omnidirectional pattern, and rectilinear receivers");
  }
  const bool rayCenteredCervenyTl =
      isTransmissionLossMode(runMode_) && beamFamily_ == BeamFamily::CervenyGaussian;
  const bool rayCenteredGeometricHat =
      beamFamily_ == BeamFamily::GeometricHat &&
      (isTransmissionLossMode(runMode_) ||
       runMode_ == SimulationRunMode::Arrivals ||
       runMode_ == SimulationRunMode::Eigenray);
  if (cervenyCoordinateSystem_ == CervenyCoordinateSystem::RayCentered &&
      !rayCenteredCervenyTl && !rayCenteredGeometricHat) {
    throw ValidationError(
        "ray-centered coordinates are supported only for Cerveny TL or "
        "geometric-hat TL/arrivals/eigenrays");
  }
  if (cervenyCoordinateSystem_ == CervenyCoordinateSystem::RayCentered &&
      receivers_.isIrregular()) {
    throw ValidationError(
        "ray-centered beam families do not support irregular receiver grids");
  }
  if (validationScope == SimulationValidationScope::Grid &&
      cervenyCoordinateSystem_ == CervenyCoordinateSystem::RayCentered) {
    validateRayCenteredReceiverRanges(receivers_);
  }
  if (fieldComponent_ != FieldComponent::Pressure &&
      (!isTransmissionLossMode(runMode_) ||
       beamFamily_ != BeamFamily::CervenyGaussian)) {
    throw ValidationError("only Cerveny TL supports non-pressure components");
  }
  if (curvatureMode_ != BoundaryCurvatureMode::Standard &&
      (!isTransmissionLossMode(runMode_) ||
       beamFamily_ != BeamFamily::CervenyGaussian)) {
    throw ValidationError(
        "only Cerveny TL supports non-standard curvature modes");
  }
  if (beamWidthMode_ != BeamWidthMode::MinimumWidth &&
      (!isTransmissionLossMode(runMode_) || beamFamily_ != BeamFamily::CervenyGaussian)) {
    throw ValidationError("only Cerveny TL supports non-minimum beam widths");
  }
  if (sources_.empty()) {
    throw ValidationError("at least one source is required");
  }
  if (validationScope == SimulationValidationScope::Batch &&
      sources_.size() != 1U) {
    throw ValidationError("batch requires exactly one source");
  }
  for (const Source& source : sources_) {
    requireFinite(source.depth, "source.depth");
    requireFinite(source.amplitude, "source.amplitude");
    if (source.amplitude < 0.0) {
      throw ValidationError("source amplitude must be non-negative");
    }
  }
  std::stable_sort(sources_.begin(), sources_.end(),
                   [](const Source& left, const Source& right) {
                     return left.depth < right.depth;
                   });
  if (isTransmissionLossMode(runMode_)) {
    const std::size_t receiverValueCount =
        checkedProduct(receivers_.receiversPerRange(), receivers_.rangeCount(),
                       "receiver grid");
    if (checkedProduct(sources_.size(), receiverValueCount,
                       "source/receiver workspace") >
        kMaximumReceiverGridValues) {
      throw ValidationError(
          "source/receiver workspaces exceed the supported pressure-value "
          "limit");
    }
  } else if (runMode_ == SimulationRunMode::Arrivals) {
    // Apply the native ArrivalWorkspace's overflow and int32 limits before
    // visiting every receiver cell. This does not add a separate grid cap.
    const std::size_t receiverCellCount = checkedProduct(
        receivers_.receiversPerRange(), receivers_.rangeCount(),
        "ARR receiver grid");
    static_cast<void>(planArrivalCapacity(receiverCellCount));
  }
  for (const Source& source : sources_) {
    const Vec2 sourcePosition{.range = 0.0, .depth = source.depth};
    if (environment_.seaSurface().geometry().interiorSignedDistance(
            sourcePosition, 0U) <= 0.0 ||
        environment_.seabed().geometry().interiorSignedDistance(sourcePosition,
                                                                0U) <= 0.0) {
      throw ValidationError("source depth must be strictly inside the water");
    }
  }

  // Receivers are not required to lie inside the local water column:
  // BELLHOP only clamps them to the nominal [top, bottom] depth range (done
  // by the environment reader) and accumulates beam influence regardless of
  // local bathymetry or altimetry.

  requireFinite(integrator_.stepLength, "integrator.stepLength");
  requireFinite(integrator_.rangeLimit, "integrator.rangeLimit");
  requireFinite(integrator_.depthLimit, "integrator.depthLimit");
  if (integrator_.stepLength <= 0.0) {
    throw ValidationError("integrator.stepLength must be positive");
  }
  if (integrator_.rangeLimit <= 0.0) {
    throw ValidationError("integrator.rangeLimit must be positive");
  }
  if (integrator_.depthLimit <= 0.0) {
    throw ValidationError("integrator.depthLimit must be positive");
  }
  if (integrator_.maximumRayPoints < 2U) {
    throw ValidationError("integrator.maximumRayPoints must be at least two");
  }

  // BELLHOP builds one angle fan outside the source loop. With multiple
  // sources the automatic-count criterion uses the 1500 m/s reference speed;
  // each source's local speed enters the per-source solver inputs instead.
  double sourceSoundSpeed = 1500.0;
  if (sources_.size() == 1U) {
    const GeometrySspEvaluator soundSpeedProfile(
        environment_.soundSpeedProfile());
    const SoundSpeedSample sourceSample = soundSpeedProfile.evaluate(
        Vec2{.range = 0.0, .depth = sources_.front().depth}, 0U);
    sourceSoundSpeed = sourceSample.soundSpeed;
  }
  launchFanPlan_ = LaunchFanPlanner::plan(LaunchFanPlanningInput{
      .frequencies = frequencies_.values(),
      .sourceSoundSpeed = sourceSoundSpeed,
      .waterDepth = environment_.waterDepth(),
      .maximumRange = receivers_.ranges().back(),
      .minimumLaunchAngle = launchFan.minimumAngle,
      .maximumLaunchAngle = launchFan.maximumAngle,
      .explicitLaunchAngleCount = launchFan.explicitLaunchAngleCount,
      .inputDegreeBounds = launchFan.inputDegreeBounds,
      .rayTraceMode = runMode_ == SimulationRunMode::RayTrace,
      .angleArithmetic = launchFan.angleArithmetic,
      .countPolicy = launchFan.countPolicy,
      .allowZeroMaximumRange = gridArrivals &&
          cervenyCoordinateSystem_ == CervenyCoordinateSystem::Cartesian &&
          receivers_.rangeCount() == 1U && receivers_.receiversPerRange() == 1U,
  }, kMaximumRunRayCount / sources_.size());
  if (launchFan.singleBeamIndex != 0U) {
    if (launchFan.singleBeamIndex > launchFanPlan_.launchAngles.size()) {
      throw ValidationError(
          "single-beam index exceeds the number of launch angles");
    }
    const double only =
        launchFanPlan_.launchAngles[launchFan.singleBeamIndex - 1U];
    launchFanPlan_.launchAngles.assign(1U, only);
    launchFanPlan_.launchAngleCount = 1U;
  }
  for (double launchAngle : launchFanPlan_.launchAngles) {
    const double patternAmplitude =
        sourceBeamPattern_.amplitudeForLaunchAngle(launchAngle);
    if (!std::isfinite(patternAmplitude) || patternAmplitude < 0.0) {
      throw ValidationError(
          "source beam pattern must remain finite and non-negative over "
          "the configured launch fan");
    }
  }
}

const Environment& SimulationCase::environment() const noexcept {
  return environment_;
}

const Source& SimulationCase::source() const noexcept {
  return sources_.front();
}

const std::vector<Source>& SimulationCase::sources() const noexcept {
  return sources_;
}

std::size_t SimulationCase::sourceCount() const noexcept {
  return sources_.size();
}

const ReceiverGrid& SimulationCase::receivers() const noexcept {
  return receivers_;
}

const FrequencyGrid& SimulationCase::frequencies() const noexcept {
  return frequencies_;
}

const LaunchFan& SimulationCase::launchFan() const noexcept {
  return launchFan_;
}

const LaunchFanPlan& SimulationCase::launchFanPlan() const noexcept {
  return launchFanPlan_;
}

const IntegratorSettings& SimulationCase::integrator() const noexcept {
  return integrator_;
}

const SourceBeamPattern& SimulationCase::sourceBeamPattern() const noexcept {
  return sourceBeamPattern_;
}

SimulationRunMode SimulationCase::runMode() const noexcept { return runMode_; }

BeamFamily SimulationCase::beamFamily() const noexcept { return beamFamily_; }

FieldComponent SimulationCase::fieldComponent() const noexcept {
  return fieldComponent_;
}

SourceGeometry SimulationCase::sourceGeometry() const noexcept {
  return sourceGeometry_;
}

BoundaryCurvatureMode SimulationCase::curvatureMode() const noexcept {
  return curvatureMode_;
}

BoundaryCurvatureMode SimulationCase::traceCurvatureMode() const noexcept {
  return traceCurvatureMode_;
}

BeamWidthMode SimulationCase::beamWidthMode() const noexcept {
  return beamWidthMode_;
}

CervenyCoordinateSystem SimulationCase::cervenyCoordinateSystem()
    const noexcept {
  return cervenyCoordinateSystem_;
}

}  // namespace swift_ray::core
