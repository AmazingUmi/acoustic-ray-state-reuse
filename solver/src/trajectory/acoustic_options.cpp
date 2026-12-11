#include "swift_ray/trajectory/acoustic_options.hpp"

#include <algorithm>
#include <stdexcept>
#include <variant>

#include "swift_ray/core/error.hpp"

namespace swift_ray::trajectory {

GatherBeamConfiguration gatherBeamConfiguration(swift_ray::io::AcousticBeamMode mode) {
  using swift_ray::io::AcousticBeamMode;
  using namespace swift_ray::core;
  GatherBeamConfiguration beam;
  switch (mode) {
    case AcousticBeamMode::Hat: beam.family = BeamFamily::GeometricHat; break;
    case AcousticBeamMode::Gaussian: beam.family = BeamFamily::GeometricGaussian; break;
    case AcousticBeamMode::HatRC:
      beam.family = BeamFamily::GeometricHat;
      beam.coordinates = CervenyCoordinateSystem::RayCentered;
      break;
    case AcousticBeamMode::CCM:
    case AcousticBeamMode::CCF:
    case AcousticBeamMode::CCW:
    case AcousticBeamMode::RCM:
    case AcousticBeamMode::RCF:
    case AcousticBeamMode::RCW:
      beam.family = BeamFamily::CervenyGaussian;
      beam.coordinates = mode == AcousticBeamMode::RCM || mode == AcousticBeamMode::RCF || mode == AcousticBeamMode::RCW
                             ? CervenyCoordinateSystem::RayCentered : CervenyCoordinateSystem::Cartesian;
      beam.widthMode = mode == AcousticBeamMode::CCF || mode == AcousticBeamMode::RCF
                           ? BeamWidthMode::SpaceFilling
                           : mode == AcousticBeamMode::CCW || mode == AcousticBeamMode::RCW
                                 ? BeamWidthMode::Wkb : BeamWidthMode::MinimumWidth;
      break;
  }
  return beam;
}

void applyAcousticConfiguration(TrajectoryPipelineOptions& options,
                                const swift_ray::io::RunAcoustic& acoustic) {
  using namespace swift_ray::io;
  if (acoustic.frequenciesHz) options.frequenciesHz = *acoustic.frequenciesHz;
  if (acoustic.beamMode) options.beamModes = {gatherBeamConfiguration(*acoustic.beamMode)};
  if (acoustic.mode) {
    switch (*acoustic.mode) {
      case 'C': options.runMode = swift_ray::core::SimulationRunMode::Coherent; options.tlMode = TlMode::Coherent; break;
      case 'I': options.runMode = swift_ray::core::SimulationRunMode::Incoherent; options.tlMode = TlMode::Incoherent; break;
      case 'S': options.runMode = swift_ray::core::SimulationRunMode::SemiCoherent; options.tlMode = TlMode::SemiCoherent; break;
      case 'A': options.runMode = swift_ray::core::SimulationRunMode::Arrivals; options.mode = ExecutionMode::Arrivals; options.tlMode.reset(); break;
      default: throw std::invalid_argument("trajectory acoustic.mode requires C, I, S, or A");
    }
  }
  if (acoustic.frequencyBand)
    options.validatedFrequencyBand = FanFrequencyBand{acoustic.frequencyBand->minimumHz, acoustic.frequencyBand->maximumHz};
  options.wkbSourcePhase = acoustic.wkbSourcePhase;
  options.rcImageNormals = acoustic.rcImageNormals;
  if (acoustic.wkbSourcePhase) options.canonicalWkbSourcePhase = acoustic.wkbSourcePhase == WkbSourcePhase::Canonical;
  if (acoustic.rcImageNormals) options.fixedImageNormals = acoustic.rcImageNormals == RcImageNormals::Fixed;
}

TrajectoryPipelineOptions makeTrajectoryPipelineOptions(
    const swift_ray::io::ResolvedRunConfiguration& configuration) {
  using namespace swift_ray::io;
  TrajectoryPipelineOptions options;
  options.environmentPath = configuration.inputs.env;
  if (configuration.inputs.arrayDepths)
    options.arrayConfig = ReceiverArrayConfig::vla(*configuration.inputs.arrayDepths);
  options.arrayConfigPath = configuration.inputs.arrayFile;
  if (configuration.inputs.targetPoint) {
    const auto& point = *configuration.inputs.targetPoint;
    options.singleTargetPoint = TargetPoint{
        .rangeMeters=point.range, .depthMeters=point.depth, .timeSeconds=point.time};
  }
  options.trajectoryPath = configuration.inputs.targetTrajectory;
  applyAcousticConfiguration(options, configuration.acoustic);
  options.sourceAmplitude = configuration.program == RunConfigurationProgram::Timeseries
      ? std::optional<double>{1.0} : configuration.source.amplitude;
  const auto& computation = configuration.computation;
  if (const auto* count = std::get_if<std::size_t>(&computation.beamCount))
    options.beamCount = *count;
  options.workers = computation.workers.value_or(1U);
  options.traceWorkers = computation.traceWorkers.value_or(0U);
  options.gatherWorkers = computation.gatherWorkers.value_or(0U);
  options.gatherMode = computation.gatherMode == ComputationGatherMode::FullScan
                           ? GatherCandidateMode::FullScan : GatherCandidateMode::Filtered;
  options.projectionMode = computation.projectionMode == ComputationProjectionMode::Sparse
                               ? GatherProjectionMode::Sparse : GatherProjectionMode::Prefix;
  options.projectionCheckpointStride = computation.projectionCheckpointStride.value_or(64U);
  options.prefixCacheBudgetBytes = computation.prefixCacheBytes.value_or(8U * 1024U * 1024U);
  options.collectCacheLockTimings = computation.profileCacheLocks;
  options.targetBatchSize = computation.targetBatchSize.value_or(0U);
  options.launchAngleArithmetic = swift_ray::core::LaunchAngleArithmetic::ReferenceDegreeSubtab;
  options.launchAngleCountPolicy = std::holds_alternative<AutomaticBeamCount>(computation.beamCount)
                                      ? swift_ray::core::LaunchAngleCountPolicy::Automatic
                                      : swift_ray::core::LaunchAngleCountPolicy::RespectInput;
  options.protectedInputs = configuration.protectedInputs;
  for (const auto& source : configuration.sources)
    options.configurationInputs.push_back(source.path);
  options.configurationMetadata = configuration.provenance;
  return options;
}

void validateGatherComputationOptions(
    const swift_ray::io::ResolvedRunConfiguration& configuration,
    const TrajectoryPipelineOptions& options,
    const swift_ray::io::EnvironmentProductPreFanContext& input) {
  auto beams = options.beamModes;
  if (beams.empty()) beams.push_back(GatherBeamConfiguration{
      .family = input.beamFamily, .coordinates = input.cervenyCoordinateSystem});
  const auto& computation = configuration.computation;
  if (computation.gatherMode && options.mode == ExecutionMode::Arrivals &&
      std::any_of(beams.begin(), beams.end(), [](const auto& beam) {
        return beam.family == swift_ray::core::BeamFamily::GeometricHat &&
               beam.coordinates == swift_ray::core::CervenyCoordinateSystem::RayCentered;
      }))
    throw swift_ray::core::ValidationError(
        "command line: --gather-mode is not supported by native hat-rc ARR (independent receiver-point queries)");
  if (computation.prefixCacheBytes &&
      (input.runMode == swift_ray::core::SimulationRunMode::Coherent ||
       input.runMode == swift_ray::core::SimulationRunMode::Arrivals) &&
      options.projectionMode == GatherProjectionMode::Prefix &&
      options.gatherMode == GatherCandidateMode::FullScan &&
      std::all_of(beams.begin(), beams.end(), [](const auto& beam) {
        return beam.family == swift_ray::core::BeamFamily::GeometricHat &&
               beam.coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian;
      }))
    throw swift_ray::core::ValidationError(
        "command line: --prefix-cache-bytes is not supported by Cartesian hat full-scan prefix (preprepared physics)");
}

void finalizeAcousticBeamOptions(TrajectoryPipelineOptions& options) {
  if (options.beamModes.empty()) return;
  const auto parsed = parseTrajectoryEnvironment(options);
  for (auto& beam : options.beamModes) {
    if (beam.family != swift_ray::core::BeamFamily::CervenyGaussian)
      beam.widthMode = parsed.simulationCase.beamWidthMode();
    if (beam.family != swift_ray::core::BeamFamily::CervenyGaussian ||
        parsed.simulationCase.beamFamily() == swift_ray::core::BeamFamily::CervenyGaussian) {
      beam.epsilonMultiplier = parsed.beam.epsilonMultiplier;
      beam.loopRangeMeters = parsed.beam.loopRange;
      beam.imageCount = parsed.beam.influence.imageCount;
      beam.beamWindow = parsed.beam.influence.beamWindow;
    }
  }
}

std::vector<std::string> beamModeLabels(const TrajectoryPipelineOptions& options) {
  std::vector<std::string> labels;
  for (const auto& beam : options.beamModes) {
    if (beam.family == swift_ray::core::BeamFamily::GeometricHat)
      labels.push_back(beam.coordinates == swift_ray::core::CervenyCoordinateSystem::RayCentered ? "hat-rc" : "hat");
    else if (beam.family == swift_ray::core::BeamFamily::GeometricGaussian) labels.push_back("gaussian");
    else {
      const std::string prefix = beam.coordinates == swift_ray::core::CervenyCoordinateSystem::RayCentered ? "rc-" : "cc-";
      labels.push_back(prefix + (beam.widthMode == swift_ray::core::BeamWidthMode::Wkb ? "w" :
                               beam.widthMode == swift_ray::core::BeamWidthMode::SpaceFilling ? "f" : "m"));
    }
  }
  return labels;
}
}  // namespace swift_ray::trajectory
