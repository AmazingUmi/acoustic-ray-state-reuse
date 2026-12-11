#include "swift_ray/trajectory/trajectory_pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <sys/resource.h>
#ifdef __APPLE__
#include <mach/mach.h>
#elif defined(__linux__)
#include <unistd.h>
#endif
#include <utility>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/geometric_hat_influence.hpp"
#include "swift_ray/io/environment_parser.hpp"
#include "swift_ray/io/file_digest.hpp"
#include "swift_ray/io/output_publication.hpp"
#include "swift_ray/io/hdf5_results_writer.hpp"
#include "../io/async_hdf5_thread.hpp"
#include "swift_ray/io/product_output_path.hpp"

namespace swift_ray::trajectory {
namespace {

std::vector<std::filesystem::path> pipelineInputs(
    const TrajectoryPipelineOptions& o) {
  auto in = swift_ray::io::environmentInputs(o.environmentPath);
  if (o.arrayConfigPath) in.push_back(*o.arrayConfigPath);
  if (o.trajectoryPath) in.push_back(*o.trajectoryPath);
  in.insert(in.end(), o.configurationInputs.begin(), o.configurationInputs.end());
  in.insert(in.end(), o.protectedInputs.begin(), o.protectedInputs.end());
  return in;
}
io::ResultRunContext runContext(const TrajectoryPipelineOptions& o,
                            const swift_ray::io::ParsedEnvironment& p,
                            const swift_ray::core::LaunchFanPlan& fan) {
  io::ResultRunContext c;
  c.runId = std::to_string(
      std::chrono::system_clock::now().time_since_epoch().count());
  c.metadata = o.configurationMetadata;
  c.metadata["command_line"] = o.commandLine;
  c.metadata["requested_workers"] = std::to_string(o.workers);
  c.metadata["effective_trace_workers"] =
      std::to_string(o.effectiveTraceWorkers());
  c.metadata["effective_gather_workers"] =
      std::to_string(o.effectiveGatherWorkers());
  c.metadata["projection_mode"] =
      o.projectionMode == GatherProjectionMode::Sparse ? "sparse" : "prefix";
  c.metadata["projection_checkpoint_stride"] =
      std::to_string(o.projectionCheckpointStride);
  c.metadata["angle_arithmetic"] =
      o.launchAngleArithmetic ==
              swift_ray::core::LaunchAngleArithmetic::ReferenceDegreeSubtab
          ? "reference"
          : "fma";
  c.metadata["beam_count_policy"] =
      p.simulationCase.launchFan().countPolicy ==
              swift_ray::core::LaunchAngleCountPolicy::RespectInput
          ? "input"
          : "auto";
  c.metadata["computation_mapping"] = "reciprocal";
  c.metadata["boundary_curvature_enum"] = std::to_string(static_cast<int>(
      p.traceCurvatureMode.value_or(p.simulationCase.curvatureMode())));
  c.metadata["source_geometry"] =
      std::to_string(static_cast<int>(p.simulationCase.sourceGeometry()));
  io::addResultInput(c, o.environmentPath, "environment");
  for (const auto& input : swift_ray::io::environmentInputs(o.environmentPath))
    if (std::filesystem::canonical(input) != std::filesystem::canonical(o.environmentPath))
      io::addResultInput(c, input, "environment_dependency");
  if (o.arrayConfigPath) io::addResultInput(c, *o.arrayConfigPath, "array");
  if (o.trajectoryPath) io::addResultInput(c, *o.trajectoryPath, "trajectory");
  for (const auto& input : o.configurationInputs)
    io::addResultInput(c, input, "configuration");
  c.numerics["launch_angles_rad"] = fan.launchAngles;
  c.numerics["effective_h_m"] = {p.simulationCase.integrator().stepLength};
  c.numerics["effective_N"] = {static_cast<double>(fan.launchAngleCount)};
  c.numerics["design_frequency_hz"] = {fan.designFrequency};
  return c;
}

void gatherDiagnostics(io::Hdf5ResultsWriter& w, const GatherStatistics& s) {
  w.setDiagnostic("fan_segment_count", s.fanSegmentCount);
  w.setDiagnostic("index_hit_count", s.indexHitCount);
  w.setDiagnostic("exact_geometry_check_count", s.segmentCountExamined);
  w.setDiagnostic("support_check_count", s.supportCheckCount);
  w.setDiagnostic("support_rejected_count", s.supportRejectedCount);
  w.setDiagnostic("candidate_plan_reuse_count", s.candidatePlanReuseCount);
  w.setDiagnostic("candidate_plan_peak_bytes", s.candidatePlanPeakBytes);
  w.setDiagnostic("candidate_plan_budget_overshoot_count", s.candidatePlanBudgetOvershootCount);
  w.setDiagnostic("candidate_plan_build_seconds", s.candidatePlanBuildSeconds);
  w.setDiagnostic("candidate_query_seconds", s.candidateQuerySeconds);
  w.setDiagnostic("geometry_table_hit_count", s.geometryTableHitCount);
  w.setDiagnostic("geometry_table_build_count", s.geometryTableBuildCount);
  w.setDiagnostic("geometry_table_peak_bytes", s.geometryTablePeakBytes);
  w.setDiagnostic("geometry_table_build_seconds", s.geometryTableBuildSeconds);
  w.setDiagnostic("physics_preparation_seconds", s.physicsPreparationSeconds);
  w.setDiagnostic("beam_preparation_seconds", s.beamPreparationSeconds);
  w.setDiagnostic("influence_seconds", s.influenceSeconds);
  w.setDiagnostic("worker_seconds", s.workerSeconds);
  w.setDiagnostic("hot_cache_lock_wait_seconds", s.hotCacheLockWaitSeconds);
  w.setDiagnostic("hot_cache_lock_hold_seconds", s.hotCacheLockHoldSeconds);
  w.setDiagnostic("hot_cache_flight_wait_seconds", s.hotCacheFlightWaitSeconds);
  w.setDiagnostic("hot_cache_insert_seconds", s.hotCacheInsertSeconds);
  w.setDiagnostic("hot_cache_evict_seconds", s.hotCacheEvictSeconds);
  w.setDiagnostic("projected_point_count", s.projectedPointCount);
  w.setDiagnostic("sparse_window_count", s.sparseWindowCount);
  w.setDiagnostic("sparse_replayed_point_count", s.sparseReplayedPointCount);
  w.setDiagnostic("sparse_reconstructed_point_count", s.sparseReconstructedPointCount);
  w.setDiagnostic("hot_cache_bytes", s.hotCacheBytes);
  w.setDiagnostic("hot_cache_peak_bytes", s.hotCachePeakBytes);
  w.setDiagnostic("hot_cache_resident_entries", s.hotCacheResidentEntryCount);
  w.setDiagnostic("range_index_bytes", s.rangeIndexBytes);
  w.setDiagnostic("directory_bytes", s.directoryBytes);
  w.setDiagnostic("copied_point_count", s.copiedPointCount);
  w.setDiagnostic("prepared_capacity_points", s.preparedCapacityPoints);
  w.setDiagnostic("unique_prepared_capacity_points", s.uniquePreparedCapacityPoints);
  w.setDiagnostic("prepared_event_capacity_entries", s.preparedEventCapacityEntries);
  w.setDiagnostic("unique_prepared_event_capacity_entries", s.uniquePreparedEventCapacityEntries);
  w.setDiagnostic("query_scratch_peak_bytes", s.queryScratchPeakBytes);
  w.setDiagnostic("arrival_capacity_per_cell", s.arrivalCapacityPerCell);
  w.setDiagnostic("arrival_query_cell_count", s.arrivalQueryCellCount);
  w.setDiagnostic("arrival_candidate_count",
                  s.arrivalAccumulation.candidateCount);
  w.setDiagnostic("arrival_merge_count", s.arrivalAccumulation.mergeCount);
  w.setDiagnostic("arrival_replacement_count",
                  s.arrivalAccumulation.weakestReplacementCount);
  w.setDiagnostic("arrival_discard_count",
                  s.arrivalAccumulation.capacityDiscardCount);
  w.setDiagnostic("arrival_saturation_count",
                  s.arrivalAccumulation.saturatedCellCount);
}
std::string beamCode(const GatherBeamConfiguration& b) {
  switch (b.family) {
    case swift_ray::core::BeamFamily::GeometricHat:
      return b.coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian
                 ? "G"
                 : "g";
    case swift_ray::core::BeamFamily::GeometricGaussian:
      return "B";
    case swift_ray::core::BeamFamily::CervenyGaussian:
      return b.coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian ? "C" : "R";
  }
  throw std::runtime_error("unknown beam");
}
void beamMetadata(io::Hdf5ResultsWriter& w, std::size_t i,
                  const GatherBeamConfiguration& b) {
  w.setProductAttribute(i, "beam_family", beamCode(b));
  w.setProductAttribute(
      i, "coordinates",
      b.coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian
          ? "cartesian"
          : "ray_centered");
  w.setProductAttribute(i, "beam_width", b.widthMode == swift_ray::core::BeamWidthMode::Wkb ? "W"
      : b.widthMode == swift_ray::core::BeamWidthMode::SpaceFilling ? "F" : "M");
  w.setProductAttribute(i, "epsilon_multiplier", std::to_string(b.epsilonMultiplier));
  w.setProductAttribute(i, "loop_range_m", std::to_string(b.loopRangeMeters));
  w.setProductAttribute(i, "image_count", std::to_string(b.imageCount));
  w.setProductAttribute(i, "beam_window", std::to_string(b.beamWindow));
  w.setProductAttribute(i, "arrival_diagnostics_scope", "aggregated queried target cells");
}

void writeArrivalDiagnostics(std::ostream& os, const GatherStatistics& stats,
                   const std::string& beamConfiguration, const FlatFanCache& cache) {
  os << "{\"arrival_model\":" << std::quoted(arrivalModelName())
     << ",\"beam_configuration\":" << std::quoted(beamConfiguration)
     << ",\"scope\":"
     << std::quoted("aggregated queried target cells")
     << ",\"arrival_capacity_per_cell\":"
     << stats.arrivalCapacityPerCell
     << ",\"arrival_query_cell_count\":"
     << stats.arrivalQueryCellCount << ",\"candidate_count\":"
     << stats.arrivalAccumulation.candidateCount
     << ",\"replacement_count\":"
     << stats.arrivalAccumulation.weakestReplacementCount
     << ",\"discard_count\":"
     << stats.arrivalAccumulation.capacityDiscardCount
     << ",\"saturated_cell_count\":"
     << stats.arrivalAccumulation.saturatedCellCount
     << ",\"candidate_plan_peak_bytes\":" << stats.candidatePlanPeakBytes
     << ",\"candidate_plan_budget_overshoot_count\":" << stats.candidatePlanBudgetOvershootCount
     << ",\"candidate_plan_build_seconds\":" << stats.candidatePlanBuildSeconds
     << ",\"geometry_table_hit_count\":" << stats.geometryTableHitCount
     << ",\"geometry_table_build_count\":" << stats.geometryTableBuildCount
     << ",\"geometry_table_peak_bytes\":" << stats.geometryTablePeakBytes
     << ",\"geometry_table_build_seconds\":" << stats.geometryTableBuildSeconds
     << ",\"sparse_window_count\":" << stats.sparseWindowCount
     << ",\"sparse_replayed_point_count\":"
     << stats.sparseReplayedPointCount
     << ",\"sparse_reconstructed_point_count\":"
     << stats.sparseReconstructedPointCount
     << ",\"sparse_checkpoint_count\":"
     << cache.sparseCheckpointCount()
     << ",\"sparse_checkpoint_bytes\":"
     << cache.sparseCheckpointBytes()
     << ",\"sparse_projected_point_count\":"
     << cache.sparseProjectedPointCount() << "}\n";
  if (!os) throw std::runtime_error("ARR diagnostics output write failed");
}

void validateExecutionMode(ExecutionMode mode) {
  switch (mode) {
    case ExecutionMode::TransmissionLoss:
    case ExecutionMode::Arrivals:
      return;
  }
  throw std::invalid_argument("batch execution mode is invalid");
}

void validateGatherMode(GatherCandidateMode mode) {
  switch (mode) {
    case GatherCandidateMode::Filtered:
    case GatherCandidateMode::FullScan:
      return;
  }
  throw std::invalid_argument("batch gather mode is invalid");
}

void validateProjectionMode(GatherProjectionMode mode) {
  switch (mode) {
    case GatherProjectionMode::Prefix:
    case GatherProjectionMode::Sparse:
      return;
  }
  throw std::invalid_argument("batch projection mode is invalid");
}

GatherOptions makeGatherOptions(const TrajectoryPipelineOptions& options) {
  validateGatherMode(options.gatherMode);
  return GatherOptions{
      .candidateMode = options.gatherMode,
      .hotCacheBudgetBytes = options.prefixCacheBudgetBytes,
      .collectCacheLockTimings = options.collectCacheLockTimings,
      .projectionMode = options.projectionMode,
      .projectionCheckpointStride = options.projectionCheckpointStride,
      .tlMode = options.tlMode.value_or(TlMode::Coherent),
  };
}

bool isNativeArrivalBeam(const GatherBeamConfiguration& beam) {
  return (beam.family == swift_ray::core::BeamFamily::GeometricHat &&
          (beam.coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian ||
           beam.coordinates ==
               swift_ray::core::CervenyCoordinateSystem::RayCentered)) ||
         (beam.family == swift_ray::core::BeamFamily::GeometricGaussian &&
          beam.coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian);
}

// ARR beams: the geometric hat (both coordinate systems) and Gaussian, as in BELLHOP and Grid. Cerveny beams have no
// arrival product.
bool isArrivalBeam(const GatherBeamConfiguration& beam) { return isNativeArrivalBeam(beam); }

TlMode effectiveTlMode(const TrajectoryPipelineOptions& options,
                       const swift_ray::core::SimulationCase& simulation) {
  if (options.tlMode) return *options.tlMode;
  switch (simulation.runMode()) {
    case swift_ray::core::SimulationRunMode::Coherent: return TlMode::Coherent;
    case swift_ray::core::SimulationRunMode::Incoherent: return TlMode::Incoherent;
    case swift_ray::core::SimulationRunMode::SemiCoherent: return TlMode::SemiCoherent;
    default: throw std::invalid_argument("TL requires a C/I/S environment run mode");
  }
}

std::string beamName(const GatherBeamConfiguration& beam) {
  if (beam.family != swift_ray::core::BeamFamily::CervenyGaussian) {
    if (beam.family == swift_ray::core::BeamFamily::GeometricGaussian) return "gaussian";
    return beam.coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian ? "hat" : "hat-rc";
  }
  const std::string prefix = beam.coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian ? "cc-" : "rc-";
  switch (beam.widthMode) {
    case swift_ray::core::BeamWidthMode::MinimumWidth: return prefix + "m";
    case swift_ray::core::BeamWidthMode::SpaceFilling: return prefix + "f";
    case swift_ray::core::BeamWidthMode::Wkb: return prefix + "w";
  }
  throw std::invalid_argument("invalid beam width mode");
}

void validateArrivalOptions(const TrajectoryPipelineOptions& options) {
  if (options.tlMode)
    throw std::invalid_argument("coherence override is valid only with acoustic.mode C/I/S");
  if (options.beamModes.size() > 1U || options.fixedImageNormals ||
      options.canonicalWkbSourcePhase) {
    throw std::invalid_argument(
        "ARR accepts one beam configuration, without TL-only corrections");
  }
  if (!options.beamModes.empty()) {
    const auto& beam = options.beamModes.front();
    if (!isArrivalBeam(beam))
      throw std::invalid_argument(
          "ARR requires geometric hat or Gaussian beams (hat, hat-rc, gaussian); Cerveny beams have no arrivals");
    if (beam.fixedImageNormals || beam.canonicalWkbSourcePhase)
      throw std::invalid_argument("ARR requires a beam without TL-only corrections");
  }
  if (options.sourceAmplitude.value_or(1.0) != 1.0)
    throw std::invalid_argument(
        "non-unit source amplitude is supported only for TL");
}

void validateUniqueArrivalFrequencies(const std::vector<double>& frequencies) {
  auto sorted = frequencies;
  std::sort(sorted.begin(), sorted.end());
  if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
    throw std::invalid_argument("ARR frequencies must be unique for every output format");
}

void validateOptions(const TrajectoryPipelineOptions& options) {
  const unsigned arrayInputs =
      static_cast<unsigned>(options.arrayConfig.has_value()) +
      static_cast<unsigned>(options.arrayDepthsString.has_value()) +
      static_cast<unsigned>(options.arrayConfigPath.has_value());
  if (arrayInputs > 1U)
    throw std::invalid_argument(
        "array configuration inputs are mutually exclusive");
  if (options.singleTargetPoint && options.trajectoryPath)
    throw std::invalid_argument(
        "target point and target trajectory are mutually exclusive");
  if (options.beamCount && *options.beamCount == 0U)
    throw std::invalid_argument("beam count must be positive");
  validateExecutionMode(options.mode);
  if (options.tlMode) static_cast<void>(tlModeCode(*options.tlMode));
  if (options.mode == ExecutionMode::Arrivals) {
    validateArrivalOptions(options);
    validateUniqueArrivalFrequencies(options.frequenciesHz);
  }
  validateGatherMode(options.gatherMode);
  validateProjectionMode(options.projectionMode);
  if (options.projectionCheckpointStride == 0U)
    throw std::invalid_argument("--projection-checkpoint-stride must be greater than zero");
  if (options.sourceAmplitude && (!std::isfinite(*options.sourceAmplitude) ||
                                  *options.sourceAmplitude < 0.0))
    throw std::invalid_argument(
        "source amplitude must be finite and non-negative");
  if (options.workers == 0U) {
    throw std::invalid_argument("--workers must be greater than zero");
  }
  if (options.validatedFrequencyBand.has_value()) {
    const auto band = *options.validatedFrequencyBand;
    if (!std::isfinite(band.minimumHz) || !std::isfinite(band.maximumHz) ||
        band.minimumHz <= 0.0 || band.maximumHz < band.minimumHz) {
      throw std::invalid_argument(
          "validated frequency band requires 0 < min <= max");
    }
  }
  for (const double frequency : options.frequenciesHz) {
    if (!std::isfinite(frequency) || frequency <= 0.0) {
      throw std::invalid_argument(
          "batch frequencies must be finite and greater than zero");
    }
  }
}

void validateGatherInput(const swift_ray::io::EnvironmentProductPreFanContext& input,
                        bool transmissionLoss,
                        const GatherBeamConfiguration* arrivalBeam = nullptr,
                        bool allowArrivalRun = false,
                        bool hasNonUnitSourceAmplitude = false) {
  const swift_ray::core::SimulationRunMode runMode = input.runMode;
  const auto family =
      arrivalBeam ? arrivalBeam->family : input.beamFamily;
  const auto coordinates = arrivalBeam
                               ? arrivalBeam->coordinates
                               : input.cervenyCoordinateSystem;
  const bool supportedRunMode =
      transmissionLoss
          ? (swift_ray::core::isTransmissionLossMode(runMode) ||
             (allowArrivalRun && runMode == swift_ray::core::SimulationRunMode::Arrivals))
          : (swift_ray::core::isTransmissionLossMode(runMode) ||
             runMode == swift_ray::core::SimulationRunMode::Arrivals);
  if (supportedRunMode && !transmissionLoss &&
      !isArrivalBeam(GatherBeamConfiguration{.family = family, .coordinates = coordinates}))
    throw std::runtime_error(
        "ARR requires geometric hat or Gaussian beams (hat, hat-rc, gaussian); Cerveny beams have no arrivals");
  if (!supportedRunMode ||
      input.fieldComponent != swift_ray::core::FieldComponent::Pressure ||
      input.sourceGeometry != swift_ray::core::SourceGeometry::Point ||
      input.directionalSource || input.sourceCount != 1U || input.receivers.isIrregular() ||
      (!transmissionLoss && hasNonUnitSourceAmplitude)) {
    throw std::runtime_error(
        transmissionLoss
            ? "SWIFT batch TL requires supported C/I/S beams "
              "with pressure output, point-source "
              "geometry, one source, and an omnidirectional "
              "source pattern"
            : "SWIFT batch ARR supports C/I/S/arrival "
              "beam cases with pressure output, "
              "point-source geometry, one unit-amplitude source, and an "
              "omnidirectional source pattern");
  }
}

void validateGatherCase(const swift_ray::core::SimulationCase& simulationCase,
                        bool transmissionLoss,
                        const GatherBeamConfiguration* arrivalBeam = nullptr,
                        bool allowArrivalRun = false) {
  const bool hasNonUnitSourceAmplitude = std::any_of(
      simulationCase.sources().begin(), simulationCase.sources().end(),
      [](const swift_ray::core::Source& source) { return source.amplitude != 1.0; });
  const swift_ray::io::EnvironmentProductPreFanContext input{
      .runMode=simulationCase.runMode(),
      .frequencyCount=simulationCase.frequencies().size(),
      .sourceCount=simulationCase.sourceCount(),
      .beamFamily=simulationCase.beamFamily(),
      .cervenyCoordinateSystem=simulationCase.cervenyCoordinateSystem(),
      .receivers=simulationCase.receivers(),
      .fieldComponent=simulationCase.fieldComponent(),
      .sourceGeometry=simulationCase.sourceGeometry(),
      .directionalSource=simulationCase.sourceBeamPattern().isDirectional(),
      .beamWidthMode=simulationCase.beamWidthMode(),
      .frequenciesHz=simulationCase.frequencies().values(),
      .environment=simulationCase.environment(), .sourceDepthsMeters={}};
  validateGatherInput(input, transmissionLoss, arrivalBeam, allowArrivalRun,
                      hasNonUnitSourceAmplitude);
}

void applyFieldCorrections(const TrajectoryPipelineOptions& options,
                          std::vector<GatherBeamConfiguration>& modes) {
  bool foundRC = false, foundWkb = false;
  for (auto& beam : modes) {
    if (beam.family == swift_ray::core::BeamFamily::CervenyGaussian &&
        beam.widthMode == swift_ray::core::BeamWidthMode::Wkb) {
      foundWkb = true;
      beam.canonicalWkbSourcePhase =
          beam.canonicalWkbSourcePhase || options.canonicalWkbSourcePhase;
    }
    if (beam.family == swift_ray::core::BeamFamily::CervenyGaussian &&
        beam.coordinates == swift_ray::core::CervenyCoordinateSystem::RayCentered) {
      foundRC = true;
      beam.fixedImageNormals =
          beam.fixedImageNormals || options.fixedImageNormals;
    }
  }
  if ((options.fixedImageNormals && !foundRC) ||
      (options.canonicalWkbSourcePhase && !foundWkb))
    throw std::invalid_argument(
        "requested numerical correction has no applicable declared beam mode");
}

std::vector<GatherBeamConfiguration> resolveFieldBeams(
    const TrajectoryPipelineOptions& options, const swift_ray::io::ParsedEnvironment& parsedEnv) {
  std::vector<GatherBeamConfiguration> modes = options.beamModes;
  if (modes.empty()) {
    modes.push_back(GatherBeamConfiguration{
        .family = parsedEnv.simulationCase.beamFamily(),
        .coordinates = parsedEnv.simulationCase.cervenyCoordinateSystem(),
        .widthMode = parsedEnv.simulationCase.beamWidthMode(),
        .epsilonMultiplier = parsedEnv.beam.epsilonMultiplier,
        .loopRangeMeters = parsedEnv.beam.loopRange,
        .imageCount = parsedEnv.beam.influence.imageCount,
        .beamWindow = parsedEnv.beam.influence.beamWindow});
  }
  applyFieldCorrections(options, modes);
  return modes;
}

struct PreparedFieldCache {
  FlatFanCache cache;
  double traceSeconds{};
  double sparseSeconds{};
};

PreparedFieldCache prepareFieldCache(
    const TrajectoryPipelineOptions& options, const swift_ray::io::ParsedEnvironment& parsed,
    const swift_ray::core::LaunchFanPlan& fan, const ReceiverArrayConfig& array,
    const std::vector<GatherBeamConfiguration>& beams,
    const std::vector<double>& frequencies,
    const std::function<void(const FlatFanCache&, double)>& onTraceReady = {}) {
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  auto cache = FlatFanCache::buildMultiMode(
      parsed.simulationCase.environment(), parsed.simulationCase.integrator(),
      fan, array, beams, parsed.traceCurvatureMode.value_or(parsed.simulationCase.curvatureMode()),
      options.effectiveTraceWorkers(),
      // A lossless water column never reads the quadrature, and this pipeline never rebinds the physics.
      !FlatFanCache::waterColumnLossless(parsed.simulationCase.environment()),
      // A ray stops once every session frequency is inactive on it: the kernels never read the rest.
      FlatFanCache::TailLimit{frequencies, options.sourceAmplitude.value_or(parsed.simulationCase.source().amplitude)})
          .withSourceAmplitude(options.sourceAmplitude.value_or(parsed.simulationCase.source().amplitude));
  const auto traced = Clock::now();
  const double traceSeconds = std::chrono::duration<double>(traced - start).count();
  if (onTraceReady) onTraceReady(cache, traceSeconds);
  double sparseSeconds = 0.0;
  if (options.projectionMode == GatherProjectionMode::Sparse) {
    cache.prepareSparseFrequencies(frequencies, options.projectionCheckpointStride,
                                   options.effectiveTraceWorkers());
    sparseSeconds = std::chrono::duration<double>(Clock::now() - traced).count();
  }
  return {std::move(cache), traceSeconds, sparseSeconds};
}

// Only Cartesian Hat C/A read this full-frequency store. All other
// Prefix products use Gather's bounded, on-demand projection.
void prepareHatFrequencies(FlatFanCache& cache, const std::vector<double>& frequencies,
                           const GatherBeamConfiguration& beam, const GatherOptions& gatherOptions,
                           std::size_t traceWorkers, double& prefixSeconds) {
  using Clock = std::chrono::high_resolution_clock;
  if (!frequencies.empty() &&
      gatherOptions.projectionMode == GatherProjectionMode::Prefix &&
      gatherOptions.candidateMode == GatherCandidateMode::FullScan &&
      beam.family == swift_ray::core::BeamFamily::GeometricHat &&
      beam.coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian) {
    cache.clearPreparedFrequencies();
    const auto tPrefixStart = Clock::now();
    cache.prepareInfluenceFrequencies(frequencies, traceWorkers);
    prefixSeconds +=
        std::chrono::duration<double>(Clock::now() - tPrefixStart).count();
  }
}

void prepareFieldFrequencies(FlatFanCache& cache, const std::vector<double>& frequencies,
                             const GatherBeamConfiguration& beam, const GatherOptions& gatherOptions,
                             std::size_t traceWorkers, double& prefixSeconds) {
  if (gatherOptions.tlMode == TlMode::Coherent)
    prepareHatFrequencies(cache, frequencies, beam, gatherOptions, traceWorkers, prefixSeconds);
}

TrajectoryFieldResult evaluateField(
    FlatFanCache& cache, ArrayGatherEngine& engine,
    const ReceiverArrayConfig& arrayConfig, const TargetTrajectory& trajectory,
    const std::vector<double>& frequencies, const GatherBeamConfiguration& beam,
    const GatherOptions& gatherOptions,
    std::size_t traceWorkers, std::size_t gatherWorkers,
    double& prefixSeconds, double& gatherSeconds) {
  using Clock = std::chrono::high_resolution_clock;
  prepareFieldFrequencies(cache, frequencies, beam, gatherOptions, traceWorkers, prefixSeconds);
  const auto tGatherStart = Clock::now();
  auto result = engine.evaluateTrajectory(
      cache, arrayConfig, trajectory, frequencies, gatherWorkers);
  gatherSeconds +=
      std::chrono::duration<double>(Clock::now() - tGatherStart).count();
  return result;
}

TrajectoryArrivalsResult evaluateArrivals(
    FlatFanCache& cache, ArrayGatherEngine& engine,
    const ReceiverArrayConfig& arrayConfig, const TargetTrajectory& trajectory,
    const std::vector<double>& frequencies, const GatherBeamConfiguration& beam,
    const GatherOptions& gatherOptions,
    std::size_t traceWorkers, std::size_t gatherWorkers,
    double& prefixSeconds, double& gatherSeconds) {
  using Clock = std::chrono::high_resolution_clock;
  prepareHatFrequencies(cache, frequencies, beam, gatherOptions, traceWorkers, prefixSeconds);
  const auto tGatherStart = Clock::now();
  auto result = engine.evaluateTrajectoryArrivals(
      cache, arrayConfig, trajectory, frequencies, gatherWorkers);
  result.beamConfiguration = beamName(beam);
  gatherSeconds +=
      std::chrono::duration<double>(Clock::now() - tGatherStart).count();
  return result;
}

}  // namespace

void validateArrivalReceiverGrid(
    const swift_ray::core::ReceiverGrid& receivers, const TrajectoryPipelineOptions& options,
    const TargetTrajectory& trajectory, swift_ray::core::BeamFamily inputFamily,
    swift_ray::core::CervenyCoordinateSystem inputCoordinates) {
  const auto family = options.beamModes.empty() ? inputFamily : options.beamModes.front().family;
  const auto coordinates = options.beamModes.empty() ? inputCoordinates : options.beamModes.front().coordinates;
  if (family != swift_ray::core::BeamFamily::GeometricHat ||
      coordinates != swift_ray::core::CervenyCoordinateSystem::RayCentered)
    return;
  // Native g advances phase on the exact input grid; check before planning.
  if (receivers.isIrregular())
    throw std::invalid_argument("ARR g requires a regular receiver range grid");
  static_cast<void>(swift_ray::core::GeometricHatInfluence(receivers, coordinates));
  for (const auto& point : trajectory) {
    if (!std::isfinite(point.rangeMeters) || point.rangeMeters <= 0.0 ||
        !std::isfinite(point.depthMeters) ||
        !std::binary_search(receivers.ranges().begin(), receivers.ranges().end(), point.rangeMeters))
      throw std::invalid_argument(
          "ARR g target range must be positive and exactly match an input receiver range");
  }
}

namespace {
std::optional<swift_ray::io::ParsedEnvironment> readTrajectoryEnvironment(
    const TrajectoryPipelineOptions& options,
    swift_ray::io::EnvironmentPreFanValidation preFanValidation,
    swift_ray::io::EnvironmentProductPreFanValidation productPreFanValidation,
    bool preflightOnly) {
  validateOptions(options);
  std::optional<std::vector<double>> frequencies;
  if (!options.frequenciesHz.empty()) {
    frequencies = options.frequenciesHz;
    std::sort(frequencies->begin(), frequencies->end());
    frequencies->erase(std::unique(frequencies->begin(), frequencies->end()), frequencies->end());
  }
  std::optional<TargetTrajectory> trajectory;
  if (options.mode == ExecutionMode::Arrivals)
    trajectory = TrajectoryExecutionPipeline(options).resolveTrajectory();
  const auto validateBeforeFan = [&](const swift_ray::core::ReceiverGrid& receivers,
                                    swift_ray::core::BeamFamily family,
                                    swift_ray::core::CervenyCoordinateSystem coordinates) {
    if (trajectory)
      validateArrivalReceiverGrid(receivers, options, *trajectory, family, coordinates);
    if (preFanValidation) preFanValidation(receivers, family, coordinates);
  };
  const auto validateProductBeforeFan = [&](const swift_ray::io::EnvironmentProductPreFanContext& input) {
    if (productPreFanValidation) productPreFanValidation(input);
    const bool transmissionLoss = options.mode == ExecutionMode::TransmissionLoss;
    const auto* arrivalBeam = !transmissionLoss && !options.beamModes.empty()
                                  ? &options.beamModes.front() : nullptr;
    validateGatherInput(input, transmissionLoss, arrivalBeam, true);
    if (transmissionLoss) {
      auto beams = options.beamModes;
      if (beams.empty()) beams.push_back(GatherBeamConfiguration{
          .family=input.beamFamily, .coordinates=input.cervenyCoordinateSystem,
          .widthMode=input.beamWidthMode});
      applyFieldCorrections(options, beams);
      if (std::any_of(beams.begin(), beams.end(),
                      [](const auto& beam) { return beam.canonicalWkbSourcePhase; })) {
        const auto array = TrajectoryExecutionPipeline(options).resolveArrayConfig();
        FlatFanCache::validateSourceSupport(input.environment, array, beams);
      }
    }
    if (options.validatedFrequencyBand) {
      const auto band = *options.validatedFrequencyBand;
      for (double frequency : input.frequenciesHz)
        if (frequency < band.minimumHz || frequency > band.maximumHz)
          throw std::invalid_argument("requested frequency lies outside acoustic.frequency-band-hz");
    }
  };
  swift_ray::io::EnvironmentAcousticOverrides overrides;
  overrides.runMode = options.runMode;
  if (!overrides.runMode && options.tlMode) {
    switch (*options.tlMode) {
      case TlMode::Coherent: overrides.runMode = swift_ray::core::SimulationRunMode::Coherent; break;
      case TlMode::Incoherent: overrides.runMode = swift_ray::core::SimulationRunMode::Incoherent; break;
      case TlMode::SemiCoherent: overrides.runMode = swift_ray::core::SimulationRunMode::SemiCoherent; break;
    }
  }
  if (!overrides.runMode && options.mode == ExecutionMode::Arrivals)
    overrides.runMode = swift_ray::core::SimulationRunMode::Arrivals;
  if (!options.beamModes.empty()) {
    const auto& beam = options.beamModes.front();
    overrides.beamFamily = beam.family;
    overrides.coordinates = beam.coordinates;
    if (beam.family == swift_ray::core::BeamFamily::CervenyGaussian) overrides.widthMode = beam.widthMode;
  }
  if (options.sourceAmplitude && *options.sourceAmplitude != 1.0)
    overrides.sourceAmplitude = options.sourceAmplitude;
  overrides.wkbSourcePhase = options.wkbSourcePhase;
  overrides.rcImageNormals = options.rcImageNormals;
  if (preflightOnly) {
    swift_ray::io::EnvironmentParser::preflightFile(
        options.environmentPath, std::move(frequencies), options.launchAngleCountPolicy,
        options.launchAngleArithmetic, options.beamCount, validateBeforeFan,
        swift_ray::core::SimulationValidationScope::Batch, validateProductBeforeFan, overrides);
    return std::nullopt;
  }
  return swift_ray::io::EnvironmentParser::parseFile(
      options.environmentPath, std::move(frequencies), options.launchAngleCountPolicy,
      options.launchAngleArithmetic, options.beamCount, validateBeforeFan,
      swift_ray::core::SimulationValidationScope::Batch, validateProductBeforeFan, overrides);
}
}  // namespace

swift_ray::io::ParsedEnvironment parseTrajectoryEnvironment(
    const TrajectoryPipelineOptions& options,
    swift_ray::io::EnvironmentPreFanValidation preFanValidation,
    swift_ray::io::EnvironmentProductPreFanValidation productPreFanValidation) {
  return std::move(*readTrajectoryEnvironment(options, std::move(preFanValidation),
                                             std::move(productPreFanValidation), false));
}

void preflightTrajectoryEnvironment(
    const TrajectoryPipelineOptions& options,
    swift_ray::io::EnvironmentPreFanValidation preFanValidation,
    swift_ray::io::EnvironmentProductPreFanValidation productPreFanValidation) {
  static_cast<void>(readTrajectoryEnvironment(options, std::move(preFanValidation),
                                             std::move(productPreFanValidation), true));
}

void publishTrajectoryModeCsv(
    const std::vector<TrajectoryModeFieldResult>& modes, const ReceiverArrayConfig& arrayConfig,
    const std::vector<std::filesystem::path>& inputs,
    const std::function<void(std::size_t)>& beforeRename) {
  std::vector<std::filesystem::path> paths;
  paths.reserve(modes.size());
  for (const auto& mode : modes) paths.push_back(mode.outputPath);
  swift_ray::io::OutputPublication publication(std::move(paths), inputs);
  for (std::size_t i = 0; i < modes.size(); ++i)
    swift_ray::io::writeTextFile(publication.stage(i), [&](std::ostream& stream) {
      modes[i].field.writeCsv(stream, arrayConfig);
    });
  publication.publish(beforeRename);
}

GatherStatistics aggregateGatherStatistics(const std::vector<GatherStatistics>& modes) {
  GatherStatistics total;
  for (const auto& mode : modes) {
    total.queryCount += mode.queryCount;
    total.rayCountConsidered += mode.rayCountConsidered;
    total.segmentCountExamined += mode.segmentCountExamined;
    total.fanSegmentCount += mode.fanSegmentCount;
    total.indexHitCount += mode.indexHitCount;
    total.supportCheckCount += mode.supportCheckCount;
    total.supportRejectedCount += mode.supportRejectedCount;
    total.candidatePlanReuseCount += mode.candidatePlanReuseCount;
    total.candidatePlanPeakBytes = std::max(total.candidatePlanPeakBytes, mode.candidatePlanPeakBytes);
    total.candidatePlanBudgetOvershootCount += mode.candidatePlanBudgetOvershootCount;
    total.candidatePlanBuildSeconds += mode.candidatePlanBuildSeconds;
    total.peakGroupedKernelWorkers = std::max(total.peakGroupedKernelWorkers, mode.peakGroupedKernelWorkers);
    total.geometryTableHitCount += mode.geometryTableHitCount;
    total.geometryTableBuildCount += mode.geometryTableBuildCount;
    total.geometryTablePeakBytes = std::max(total.geometryTablePeakBytes, mode.geometryTablePeakBytes);
    total.geometryTableBuildSeconds += mode.geometryTableBuildSeconds;
    total.arrivalQueryCellCount += mode.arrivalQueryCellCount;
    total.candidateSegmentCount += mode.candidateSegmentCount;
    total.duplicateCandidateCount += mode.duplicateCandidateCount;
    total.hotCacheHitCount += mode.hotCacheHitCount;
    total.hotCacheMissCount += mode.hotCacheMissCount;
    total.hotCacheEvictionCount += mode.hotCacheEvictionCount;
    total.prefixResumeCount += mode.prefixResumeCount;
    total.projectedPointCount += mode.projectedPointCount;
    total.sparseWindowCount += mode.sparseWindowCount;
    total.sparseReplayedPointCount += mode.sparseReplayedPointCount;
    total.sparseReconstructedPointCount += mode.sparseReconstructedPointCount;
    total.requestedPointCount += mode.requestedPointCount;
    total.kernelPointCount += mode.kernelPointCount;
    total.copiedPointCount += mode.copiedPointCount;
    total.kernelLoopPointVisits += mode.kernelLoopPointVisits;
    total.kernelLoopSegmentVisits += mode.kernelLoopSegmentVisits;
    total.kernelReceiverVisits += mode.kernelReceiverVisits;
    total.hotCacheLockWaitSeconds += mode.hotCacheLockWaitSeconds;
    total.hotCacheLockHoldSeconds += mode.hotCacheLockHoldSeconds;
    total.hotCacheFlightWaitSeconds += mode.hotCacheFlightWaitSeconds;
    total.hotCacheInsertSeconds += mode.hotCacheInsertSeconds;
    total.hotCacheEvictSeconds += mode.hotCacheEvictSeconds;
    total.physicsPreparationSeconds += mode.physicsPreparationSeconds;
    total.beamPreparationSeconds += mode.beamPreparationSeconds;
    total.influenceSeconds += mode.influenceSeconds;
    total.workerSeconds += mode.workerSeconds;
    total.candidateQuerySeconds += mode.candidateQuerySeconds;
    total.hotCachePeakBytes = std::max(total.hotCachePeakBytes, mode.hotCachePeakBytes);
    total.queryScratchPeakBytes = std::max(total.queryScratchPeakBytes, mode.queryScratchPeakBytes);
    total.concurrentScratchPeakBytes = std::max(total.concurrentScratchPeakBytes, mode.concurrentScratchPeakBytes);
    total.arrivalCapacityPerCell = mode.arrivalCapacityPerCell;
    total.hotCacheBytes = mode.hotCacheBytes;
    total.hotCacheResidentEntryCount = mode.hotCacheResidentEntryCount;
    total.rangeIndexBytes = mode.rangeIndexBytes;
    total.directoryBytes = mode.directoryBytes;
    total.preparedCapacityPoints = mode.preparedCapacityPoints;
    total.uniquePreparedCapacityPoints = mode.uniquePreparedCapacityPoints;
    total.preparedEventCapacityEntries = mode.preparedEventCapacityEntries;
    total.uniquePreparedEventCapacityEntries = mode.uniquePreparedEventCapacityEntries;
    swift_ray::core::mergeArrivalAccumulationStatistics(total.arrivalAccumulation, mode.arrivalAccumulation);
  }
  return total;
}

TrajectoryExecutionPipeline::TrajectoryExecutionPipeline(TrajectoryPipelineOptions options)
    : options_(std::move(options)), gatherEngine_(makeGatherOptions(options_)) {
  validateOptions(options_);
}

ReceiverArrayConfig TrajectoryExecutionPipeline::resolveArrayConfig() const {
  if (options_.arrayConfig.has_value()) {
    if (options_.arrayConfig->elementCount() == 0U)
      throw std::invalid_argument("Explicit array configuration cannot be empty");
    return *options_.arrayConfig;
  }
  if (options_.arrayDepthsString.has_value()) {
    return parseArrayConfig(*options_.arrayDepthsString);
  }
  if (options_.arrayConfigPath.has_value()) {
    return readArrayConfigFile(*options_.arrayConfigPath);
  }
  return parseArrayConfig("50");
}

TargetTrajectory TrajectoryExecutionPipeline::resolveTrajectory() const {
  if (options_.explicitTrajectory.has_value() &&
      !options_.explicitTrajectory->empty()) {
    return *options_.explicitTrajectory;
  }
  if (options_.singleTargetPoint.has_value()) {
    return TargetTrajectory{*options_.singleTargetPoint};
  }
  if (options_.trajectoryPath.has_value() &&
      !options_.trajectoryPath->empty()) {
    return readTrajectoryFile(*options_.trajectoryPath);
  }
  throw std::runtime_error(
      "Target missing: inputs.target-point or inputs.target-trajectory is required.");
}

std::vector<double> TrajectoryExecutionPipeline::resolveFrequencies(
    const swift_ray::io::ParsedEnvironment& parsedEnv) const {
  const auto& frequencies =
      options_.frequenciesHz.empty()
          ? parsedEnv.simulationCase.frequencies().values()
          : options_.frequenciesHz;
  if (frequencies.empty()) {
    throw std::runtime_error(
        "No frequencies provided via CLI or within environment file.");
  }
  if (options_.mode == ExecutionMode::Arrivals)
    validateUniqueArrivalFrequencies(frequencies);
  if (options_.validatedFrequencyBand.has_value()) {
    const auto band = *options_.validatedFrequencyBand;
    for (const double frequency : frequencies) {
      if (frequency < band.minimumHz || frequency > band.maximumHz) {
        throw std::invalid_argument(
            "requested frequency lies outside validated fan band; rerun "
            "independent step/beam refinement before extending the band");
      }
    }
  }
  return frequencies;
}

swift_ray::core::LaunchFanPlan TrajectoryExecutionPipeline::resolveLaunchFanPlan(
    const swift_ray::io::ParsedEnvironment& parsedEnv) const {
  const auto& simCase = parsedEnv.simulationCase;
  const auto& launchFan = simCase.launchFan();
  const std::optional<std::size_t> targetBeams =
      options_.beamCount.has_value() ? options_.beamCount
                                     : launchFan.explicitLaunchAngleCount;
  const auto countPolicy =
      options_.launchAngleCountPolicy == swift_ray::core::LaunchAngleCountPolicy::RespectInput &&
              targetBeams.value_or(0U) == 0U
          ? swift_ray::core::LaunchAngleCountPolicy::Automatic
          : options_.launchAngleCountPolicy;

  const auto frequencies = resolveFrequencies(parsedEnv);
  auto planningFrequencies = frequencies;
  std::sort(planningFrequencies.begin(), planningFrequencies.end());
  planningFrequencies.erase(std::unique(planningFrequencies.begin(), planningFrequencies.end()),
                            planningFrequencies.end());
  if (planningFrequencies == simCase.frequencies().values() &&
      targetBeams == launchFan.explicitLaunchAngleCount &&
      countPolicy == launchFan.countPolicy &&
      options_.launchAngleArithmetic == launchFan.angleArithmetic &&
      simCase.runMode() != swift_ray::core::SimulationRunMode::RayTrace)
    return simCase.launchFanPlan();

  double sourceSoundSpeed = 1500.0;
  if (simCase.sourceCount() > 0U) {
    swift_ray::core::GeometrySspEvaluator ssp(
        simCase.environment().soundSpeedProfile());
    sourceSoundSpeed =
        ssp.evaluate(swift_ray::core::Vec2{0.0, simCase.source().depth}, 0U)
            .soundSpeed;
  }
  // Plan once from the complete requested frequency band.
  // Explicit counts preserve the exact input angle grid across frequency
  // changes.
  auto plan = swift_ray::core::LaunchFanPlanner::plan(swift_ray::core::LaunchFanPlanningInput{
      .frequencies = frequencies,
      .sourceSoundSpeed = sourceSoundSpeed,
      .waterDepth = simCase.environment().waterDepth(),
      .maximumRange = simCase.receivers().ranges().back(),
      .minimumLaunchAngle = launchFan.minimumAngle,
      .maximumLaunchAngle = launchFan.maximumAngle,
      .explicitLaunchAngleCount = targetBeams,
      .inputDegreeBounds = launchFan.inputDegreeBounds,
      .rayTraceMode = false,
      .angleArithmetic = options_.launchAngleArithmetic,
      .countPolicy = countPolicy,
  });
  if (launchFan.singleBeamIndex != 0U) {
    if (launchFan.singleBeamIndex > plan.launchAngles.size())
      throw swift_ray::core::ValidationError(
          "single-beam index exceeds the number of launch angles");
    const double angle = plan.launchAngles[launchFan.singleBeamIndex - 1U];
    plan.launchAngles.assign(1U, angle);
    plan.launchAngleCount = 1U;
  }
  return plan;
}

TrajectoryFieldResult TrajectoryExecutionPipeline::run(TrajectoryPipelineSummary* summary) {
  if (options_.beamModes.size() > 1U)
    throw std::invalid_argument(
        "Multiple declared modes require runMultiMode() to retain every "
        "result");
  switch (options_.mode) {
    case ExecutionMode::TransmissionLoss:
      break;
    case ExecutionMode::Arrivals:
      runArrivals(summary);
      return TrajectoryFieldResult{};
  }

  auto modes = runMultiMode();
  if (summary != nullptr) {
    *summary = modes.front().summary;
  }
  return std::move(modes.front().field);
}

namespace {
struct BatchOutputEntry {
  std::string format;
  std::filesystem::path container;
  std::vector<std::size_t> indices;
};
struct BatchOutputPlan {
  std::vector<std::filesystem::path> paths;
  std::vector<BatchOutputEntry> entries;
  std::optional<std::size_t> diagnosticsIndex;
};
BatchOutputPlan batchOutputPlan(const TrajectoryPipelineOptions& options,
                               const TrajectoryArrivalsResult* arrivals = nullptr) {
  BatchOutputPlan plan;
  auto formats = options.outputFormats;
  // ARR bundle index is the publication anchor; write its format last even
  // when callers declare formats in another order.
  std::stable_sort(formats.begin(), formats.end(), [](const auto& left, const auto& right) {
    return left != "origin" && right == "origin";
  });
  for (const auto& format : formats) {
    const auto kind = format == "hdf5" ? io::ProductOutputFormat::Hdf5
        : format == "csv" ? io::ProductOutputFormat::Csv : io::ProductOutputFormat::Origin;
    if (format != "hdf5" && format != "csv" && (format != "origin" || !arrivals))
      throw std::invalid_argument("unsupported batch product output format: " + format);
    BatchOutputEntry entry{format, io::outputContainerPath(options.outputPath, kind, ".arr"), {}};
    const auto paths = format == "origin" ? arrivals->bellhopArrOutputPaths(entry.container)
        : std::vector<std::filesystem::path>{entry.container};
    // The origin bundle index stays after the shared diagnostics sidecar.
    for (std::size_t index = 0; index < paths.size(); ++index) {
      if (arrivals && format != "hdf5" && !plan.diagnosticsIndex &&
          (format != "origin" || index + 1 == paths.size())) {
        plan.diagnosticsIndex = plan.paths.size();
        plan.paths.push_back(options.outputPath.string() + "_diagnostics.json");
      }
      entry.indices.push_back(plan.paths.size());
      plan.paths.push_back(paths[index]);
    }
    plan.entries.push_back(std::move(entry));
  }
  return plan;
}
}  // namespace

std::vector<TrajectoryModeFieldResult> TrajectoryExecutionPipeline::runMultiMode() {
  if (options_.mode != ExecutionMode::TransmissionLoss) {
    throw std::invalid_argument("multi-mode field execution requires TL mode");
  }
  using Clock = std::chrono::high_resolution_clock;
  const auto tStart = Clock::now();

  if (options_.environmentPath.empty()) {
    throw std::runtime_error("Environment file path (.env) must be specified.");
  }

  const swift_ray::io::ParsedEnvironment parsedEnv =
      parseTrajectoryEnvironment(options_);
  validateGatherCase(parsedEnv.simulationCase, true);
  const TlMode tlMode = effectiveTlMode(options_, parsedEnv.simulationCase);
  auto gatherOptions = makeGatherOptions(options_);
  gatherOptions.tlMode = tlMode;
  gatherEngine_.setOptions(std::move(gatherOptions));
  if (options_.outputFormats.empty() && options_.outputFormat != "hdf5" && options_.outputFormat != "csv")
    throw std::invalid_argument("batch TL output format must be hdf5 or csv");
  if (!options_.outputPath.empty() && !options_.outputFormats.empty()) {
    if (options_.beamModes.size() > 1)
      throw std::invalid_argument("prefix-based batch output requires one beam configuration");
    swift_ray::io::validateOutputPaths(batchOutputPlan(options_).paths, pipelineInputs(options_));
  }
  if (!options_.outputPath.empty() && options_.outputFormats.empty()) {
    std::vector<std::filesystem::path> out{options_.outputPath};
    if (options_.outputFormat == "csv" && !options_.beamModes.empty()) {
      out.clear();
      for (std::size_t i = 0; i < options_.beamModes.size(); ++i)
        out.push_back(options_.outputPath.parent_path() /
                      (options_.outputPath.stem().string() + ".mode-" +
                       std::to_string(i) +
                       options_.outputPath.extension().string()));
    }
    swift_ray::io::validateOutputPaths(out, pipelineInputs(options_));
  }

  const ReceiverArrayConfig arrayConfig = resolveArrayConfig();
  const TargetTrajectory trajectory = resolveTrajectory();
  const std::vector<double> frequencies = resolveFrequencies(parsedEnv);

  const std::size_t traceWorkers = options_.effectiveTraceWorkers();
  const std::size_t gatherWorkers = options_.effectiveGatherWorkers();

  // 1. Build FlatFanCache (parallel ray tracing using traceWorkers)
  const auto launchFanPlan = resolveLaunchFanPlan(parsedEnv);
  const auto modes = resolveFieldBeams(options_, parsedEnv);
  auto prepared = prepareFieldCache(options_, parsedEnv, launchFanPlan,
                                    arrayConfig, modes, frequencies);
  FlatFanCache& sharedCache = prepared.cache;
  const double sparseSeconds = prepared.sparseSeconds;

  // 2. Process all query frequencies in their declared order. The filtered
  // path prepares ray/frequency physics lazily inside Gather. The full-scan
  // Cartesian GeoHat reference lane prepares all query frequencies first. Other
  // kernels enumerate every ray in the reference lane and use Gather's cache;
  // they must not additionally allocate the unused GeoHat prepared store.
  gatherEngine_.clearHotCache();
  std::vector<TrajectoryModeFieldResult> modeResults;
  modeResults.reserve(modes.size());
  const bool hdf5Only = (options_.outputFormats.size() == 1U && options_.outputFormats.front() == "hdf5") ||
                       (options_.outputFormats.empty() && options_.outputFormat == "hdf5");
  const bool streamed = !options_.retainFieldResults && !options_.outputPath.empty() &&
                        hdf5Only && !trajectory.empty();
  const auto cellsPerWaypoint = frequencies.size() * arrayConfig.elementCount();
  const auto fieldBlockSize = std::clamp<std::size_t>(
      32768U / std::max<std::size_t>(1U, cellsPerWaypoint), 1U, 256U);
  const std::size_t fieldBlocksPerMode =
      trajectory.empty() ? 0U : (trajectory.size() + fieldBlockSize - 1U) / fieldBlockSize;
  const std::size_t totalFieldWriteBatches = modes.size() * fieldBlocksPerMode;
  const bool useAsyncFieldHdf5 =
      io::shouldUseAsyncHdf5(streamed, gatherWorkers, totalFieldWriteBatches);
  std::unique_ptr<io::OutputPublication> fieldPublication;
  std::unique_ptr<io::Hdf5ResultsWriter> fieldWriter;
  struct AsyncHdf5FieldWriterGuard {
    std::unique_ptr<io::AsyncHdf5Thread> thread;
    std::unique_ptr<io::Hdf5ResultsWriter>& writer;
    void shutdown() {
      if (!thread) return;
      thread->shutdownWithCleanup([&] { writer.reset(); });
      thread.reset();
    }
    ~AsyncHdf5FieldWriterGuard() { shutdown(); }
  };
  AsyncHdf5FieldWriterGuard asyncFieldHdf5{
      useAsyncFieldHdf5 ? std::make_unique<io::AsyncHdf5Thread>() : nullptr, fieldWriter};
  double streamedWriteSeconds = 0.0;
  if (streamed) {
    const auto startWrite = Clock::now();
    const auto path = options_.outputFormats.empty() ? options_.outputPath : batchOutputPlan(options_).paths.front();
    fieldPublication = std::make_unique<io::OutputPublication>(
        std::vector<std::filesystem::path>{path}, pipelineInputs(options_));
    auto openFieldWriter = [&] {
      fieldWriter = std::make_unique<io::Hdf5ResultsWriter>(
          fieldPublication->stage(0), runContext(options_, parsedEnv, launchFanPlan));
    };
    if (asyncFieldHdf5.thread) asyncFieldHdf5.thread->runSync(openFieldWriter);
    else openFieldWriter();
    streamedWriteSeconds += std::chrono::duration<double>(Clock::now() - startWrite).count();
  }
  for (std::size_t modeIndex = 0U; modeIndex < modes.size(); ++modeIndex) {
    FlatFanCache cache = sharedCache.withBeamConfiguration(modes[modeIndex]);
    TrajectoryPipelineSummary modeSummary;
    TrajectoryPipelineSummary* summary = &modeSummary;
    std::filesystem::path outputPath = options_.outputPath;
    if (options_.outputFormats.empty() && options_.outputFormat == "csv" && !options_.beamModes.empty() &&
        !outputPath.empty()) {
      outputPath =
          outputPath.parent_path() /
          (outputPath.stem().string() + ".mode-" + std::to_string(modeIndex) +
           outputPath.extension().string());
    }
    gatherEngine_.resetStatistics();
    double prefixSeconds = 0.0;
    double gatherSeconds = 0.0;
    TrajectoryFieldResult result;
    result.tlMode = tlMode;
    if (streamed) {
      prepareFieldFrequencies(cache, frequencies, modes[modeIndex], gatherEngine_.options(),
                              traceWorkers, prefixSeconds);
      auto startWrite = Clock::now();
      auto beginField = [&] {
        fieldWriter->beginTrajectoryField(tlMode, trajectory, arrayConfig, frequencies);
      };
      if (asyncFieldHdf5.thread) asyncFieldHdf5.thread->runSync(beginField);
      else beginField();
      streamedWriteSeconds += std::chrono::duration<double>(Clock::now() - startWrite).count();
      for (std::size_t first = 0U; first < trajectory.size(); first += fieldBlockSize) {
        const auto last = std::min(trajectory.size(), first + fieldBlockSize);
        const TargetTrajectory slice(trajectory.begin() + static_cast<std::ptrdiff_t>(first),
                                      trajectory.begin() + static_cast<std::ptrdiff_t>(last));
        const auto startGather = Clock::now();
        auto blockResult = gatherEngine_.evaluateTrajectory(cache, arrayConfig, slice, frequencies, gatherWorkers);
        startWrite = Clock::now();
        gatherSeconds += std::chrono::duration<double>(startWrite - startGather).count();
        if (asyncFieldHdf5.thread) {
          auto owned = std::make_shared<TrajectoryFieldResult>(std::move(blockResult));
          asyncFieldHdf5.thread->submitWrite([writer = fieldWriter.get(), owned = std::move(owned)]() mutable {
            writer->appendTrajectoryField(owned->responses);
            owned.reset();
          });
        } else {
          fieldWriter->appendTrajectoryField(blockResult.responses);
        }
        streamedWriteSeconds += std::chrono::duration<double>(Clock::now() - startWrite).count();
      }
      startWrite = Clock::now();
      auto finishField = [&] {
        fieldWriter->endTrajectoryField();
        beamMetadata(*fieldWriter, modeIndex, modes[modeIndex]);
        fieldWriter->setProductAttribute(modeIndex, "diagnostics_scope",
            "whole run aggregate over all declared modes/waypoints/elements/frequencies; counters sum, memory gauges describe final residency");
      };
      if (asyncFieldHdf5.thread) {
        asyncFieldHdf5.thread->flush();
        asyncFieldHdf5.thread->runSync(finishField);
      } else {
        finishField();
      }
      streamedWriteSeconds += std::chrono::duration<double>(Clock::now() - startWrite).count();
    } else {
      result = evaluateField(cache, gatherEngine_, arrayConfig, trajectory, frequencies, modes[modeIndex],
                             gatherEngine_.options(), traceWorkers, gatherWorkers, prefixSeconds, gatherSeconds);
    }
    // CSV publication is deferred until all declared mode results are ready.
    const auto tWriteEnd = Clock::now();

    if (summary != nullptr) {
      summary->sourceAmplitude = cache.sourceAmplitude();
      summary->beamConfiguration = modes[modeIndex];
      const auto& beam = modes[modeIndex];
      if (beam.family == swift_ray::core::BeamFamily::CervenyGaussian &&
          beam.coordinates == swift_ray::core::CervenyCoordinateSystem::RayCentered &&
          beam.imageCount > 1 && !beam.fixedImageNormals)
        summary->numericalNotes.push_back(
            "legacy-step-parity-image-normals: step refinement can alter image "
            "geometry; use explicit fixed policy for corrected pressure "
            "semantics");
      if (beam.family == swift_ray::core::BeamFamily::CervenyGaussian &&
          beam.widthMode == swift_ray::core::BeamWidthMode::Wkb &&
          !beam.canonicalWkbSourcePhase)
        summary->numericalNotes.push_back(
            "legacy-WKB-source-phase: zero-source-gradient limit carries a "
            "Fresnel +pi/4 source convention");
      summary->mode = ExecutionMode::TransmissionLoss;
      summary->tlMode = tlMode;
      summary->elementCount = arrayConfig.elementCount();
      summary->trajectoryPointCount = trajectory.size();
      summary->frequencyCount = frequencies.size();
      summary->totalRayCount = cache.rays().size();
      summary->totalStepCount = cache.stepsPool().size();
      summary->cacheMemoryBytes = cache.memoryFootprintBytes();
      summary->effectiveTraceWorkers = traceWorkers;
      summary->effectiveGatherWorkers = gatherWorkers;
      summary->gatherMode = options_.gatherMode;
      summary->projectionMode = options_.projectionMode;
      summary->projectionCheckpointStride = options_.projectionCheckpointStride;
      summary->sparseCheckpointCount = cache.sparseCheckpointCount();
      summary->sparseCheckpointBytes = cache.sparseCheckpointBytes();
      summary->sparseProjectedPointCount = cache.sparseProjectedPointCount();
      summary->prefixCacheBudgetBytes = options_.prefixCacheBudgetBytes;
      summary->gatherStatistics = gatherEngine_.statistics();
      summary->preparationStatistics = cache.preparationStatistics();
      const auto [minimumFrequency, maximumFrequency] =
          std::minmax_element(frequencies.begin(), frequencies.end());
      summary->plannedFrequencyBand = {*minimumFrequency, *maximumFrequency};
      summary->validatedFrequencyBand = options_.validatedFrequencyBand;
      summary->launchFanPlan = launchFanPlan;
      summary->launchAngleCountPolicy = parsedEnv.simulationCase.launchFan().countPolicy;
      summary->integrator = parsedEnv.simulationCase.integrator();
      summary->exitedDomainRayCount = 0U;
      summary->numericalFailureRayCount = 0U;
      summary->pointLimitRayCount = 0U;
      for (const auto& ray : cache.rays()) {
        switch (ray.terminationReason) {
          case swift_ray::core::RayTerminationReason::ExitedDomain:
            ++summary->exitedDomainRayCount;
            break;
          case swift_ray::core::RayTerminationReason::NumericalFailure:
            ++summary->numericalFailureRayCount;
            break;
          case swift_ray::core::RayTerminationReason::PointLimit:
            ++summary->pointLimitRayCount;
            break;
        }
      }

      summary->cacheBuildSeconds = prepared.traceSeconds;
      summary->prefixComputeSeconds = prefixSeconds;
      summary->sparseComputeSeconds = sparseSeconds;
      summary->gatherSeconds = gatherSeconds;
      summary->outputWriteSeconds = 0.0;
      summary->totalSeconds =
          std::chrono::duration<double>(tWriteEnd - tStart).count();
    }

    modeResults.push_back(
        TrajectoryModeFieldResult{.beamConfiguration = modes[modeIndex],
                             .outputPath = outputPath,
                             .field = std::move(result),
                             .summary = modeSummary});
  }
  if (streamed) {
    const auto startWrite = Clock::now();
    std::vector<GatherStatistics> statistics;
    for (const auto& mode : modeResults) statistics.push_back(mode.summary.gatherStatistics);
    const auto aggregatedStats = aggregateGatherStatistics(statistics);
    const auto sparseCheckpointCount = sharedCache.sparseCheckpointCount();
    const auto sparseCheckpointBytes = sharedCache.sparseCheckpointBytes();
    const auto sparseProjectedPointCount = sharedCache.sparseProjectedPointCount();
    auto finalizeField = [&] {
      gatherDiagnostics(*fieldWriter, aggregatedStats);
      fieldWriter->setDiagnostic("sparse_checkpoint_count", sparseCheckpointCount);
      fieldWriter->setDiagnostic("sparse_checkpoint_bytes", sparseCheckpointBytes);
      fieldWriter->setDiagnostic("sparse_projected_point_count", sparseProjectedPointCount);
      fieldWriter->finalize();
    };
    if (asyncFieldHdf5.thread) {
      asyncFieldHdf5.thread->runSync(finalizeField);
      asyncFieldHdf5.shutdown();
    } else {
      finalizeField();
    }
    fieldPublication->publish();
    streamedWriteSeconds += std::chrono::duration<double>(Clock::now() - startWrite).count();
    for (auto& mode : modeResults) {
      mode.summary.outputWriteSeconds = streamedWriteSeconds;
      mode.summary.totalSeconds = std::chrono::duration<double>(Clock::now() - tStart).count();
      if (!options_.outputFormats.empty()) mode.outputPath = batchOutputPlan(options_).paths.front();
    }
  }
  if (!streamed && !options_.outputPath.empty() && !options_.outputFormats.empty()) {
    const auto writeBegin = Clock::now();
    const auto plan = batchOutputPlan(options_);
    io::OutputPublication publication(plan.paths, pipelineInputs(options_));
    for (const auto& entry : plan.entries) {
      const auto& stage = publication.stage(entry.indices.front());
      if (entry.format == "csv") {
        io::writeTextFile(stage, [&](std::ostream& stream) {
          modeResults.front().field.writeCsv(stream, arrayConfig);
        });
      } else {
        io::Hdf5ResultsWriter writer(stage, runContext(options_, parsedEnv, launchFanPlan));
        writer.writeTrajectoryField(modeResults.front().field, arrayConfig);
        beamMetadata(writer, 0, modeResults.front().beamConfiguration);
        writer.setProductAttribute(0, "run_mode", tlModeCode(tlMode));
        writer.setProductAttribute(0, "diagnostics_scope", "whole run over waypoints/elements/frequencies; native grid includes all cells");
        gatherDiagnostics(writer, modeResults.front().summary.gatherStatistics);
        writer.setDiagnostic("sparse_checkpoint_count", sharedCache.sparseCheckpointCount());
        writer.setDiagnostic("sparse_checkpoint_bytes", sharedCache.sparseCheckpointBytes());
        writer.setDiagnostic("sparse_projected_point_count", sharedCache.sparseProjectedPointCount());
        writer.finalize();
      }
    }
    publication.publish();
    const auto writeEnd = Clock::now();
    modeResults.front().summary.outputWriteSeconds = std::chrono::duration<double>(writeEnd - writeBegin).count();
    modeResults.front().summary.totalSeconds = std::chrono::duration<double>(writeEnd - tStart).count();
    modeResults.front().outputPath = plan.entries.front().container;
  }
  if (!options_.outputPath.empty() && options_.outputFormats.empty() && options_.outputFormat == "csv") {
    const auto wholeWriteBegin = Clock::now();
    publishTrajectoryModeCsv(modeResults, arrayConfig, pipelineInputs(options_));
    const auto wholeWriteEnd = Clock::now();
    const double writeSeconds = std::chrono::duration<double>(wholeWriteEnd - wholeWriteBegin).count();
    const double totalSeconds = std::chrono::duration<double>(wholeWriteEnd - tStart).count();
    for (auto& mode : modeResults) {
      mode.summary.outputWriteSeconds = writeSeconds;
      mode.summary.totalSeconds = totalSeconds;
    }
  }
  if (!streamed && !options_.outputPath.empty() && options_.outputFormats.empty() && options_.outputFormat == "hdf5") {
    const auto wholeWriteBegin = Clock::now();
    swift_ray::io::OutputPublication publication({options_.outputPath},
                                                 pipelineInputs(options_));
    io::Hdf5ResultsWriter writer(publication.stage(0),
                             runContext(options_, parsedEnv, launchFanPlan));
    for (std::size_t i = 0; i < modeResults.size(); ++i) {
      writer.writeTrajectoryField(modeResults[i].field, arrayConfig);
      beamMetadata(writer, i, modeResults[i].beamConfiguration);
      writer.setProductAttribute(i, "run_mode", tlModeCode(tlMode));
      writer.setProductAttribute(i, "diagnostics_scope",
                                 "whole run aggregate over all declared "
                                 "modes/waypoints/elements/frequencies; queried target cells; counters sum, "
                                 "memory gauges describe final residency");
    }
    std::vector<GatherStatistics> modeStatistics;
    for (const auto& mode : modeResults)
      modeStatistics.push_back(mode.summary.gatherStatistics);
    gatherDiagnostics(writer, aggregateGatherStatistics(modeStatistics));
    writer.setDiagnostic("sparse_checkpoint_count",
                         sharedCache.sparseCheckpointCount());
    writer.setDiagnostic("sparse_checkpoint_bytes",
                         sharedCache.sparseCheckpointBytes());
    writer.setDiagnostic("sparse_projected_point_count",
                         sharedCache.sparseProjectedPointCount());
    writer.finalize();
    publication.publish();
    const auto wholeWriteEnd = Clock::now();
    const double writeSeconds =
        std::chrono::duration<double>(wholeWriteEnd - wholeWriteBegin).count();
    const double totalSeconds =
        std::chrono::duration<double>(wholeWriteEnd - tStart).count();
    for (auto& mode : modeResults) {
      mode.summary.outputWriteSeconds = writeSeconds;
      mode.summary.totalSeconds = totalSeconds;
    }
  }
  return modeResults;
}

TrajectoryCoherentExecutionContext TrajectoryExecutionPipeline::buildCoherentContext() const {
  return buildCoherentContextImpl({});
}

TrajectoryCoherentExecutionContext TrajectoryExecutionPipeline::buildCoherentContextImpl(
    const std::function<void(const FlatFanCache&, double)>& onTraceReady) const {
  if (options_.mode != ExecutionMode::TransmissionLoss)
    throw std::invalid_argument("coherent context requires TL mode");
  if (options_.environmentPath.empty())
    throw std::invalid_argument("Environment file is required");
  const auto parsed = parseTrajectoryEnvironment(options_);
  validateGatherCase(parsed.simulationCase, true, nullptr,
                    options_.tlMode == TlMode::Coherent);
  if (effectiveTlMode(options_, parsed.simulationCase) != TlMode::Coherent)
    throw std::invalid_argument(
        "waveform synthesis requires coherent C pressure; I/S intensity needs an additional stochastic model");
  const auto array = resolveArrayConfig();
  const auto trajectory = options_.explicitTrajectory
                              ? *options_.explicitTrajectory : resolveTrajectory();
  const auto frequencies = resolveFrequencies(parsed);
  const auto fan = resolveLaunchFanPlan(parsed);
  const auto beams = resolveFieldBeams(options_, parsed);
  const auto gatherOptions = makeGatherOptions(options_);
  auto prepared = prepareFieldCache(options_, parsed, fan, array, beams, frequencies, onTraceReady);
  return {parsed, array, trajectory, frequencies, fan, beams, gatherOptions,
          std::move(prepared.cache), ArrayGatherEngine(gatherOptions),
          options_.effectiveTraceWorkers(), options_.effectiveGatherWorkers(),
          prepared.traceSeconds, prepared.sparseSeconds};
}

TrajectoryFieldResult TrajectoryCoherentExecutionContext::evaluate(
    const TargetTrajectory& targets, const std::vector<double>& frequencySubset,
    std::size_t modeIndex) {
  if (modeIndex >= beams.size())
    throw std::out_of_range("coherent context beam mode index out of range");
  for (const double frequency : frequencySubset)
    if (!std::isfinite(frequency) ||
        std::find(frequencies.begin(), frequencies.end(), frequency) == frequencies.end())
      throw std::invalid_argument("query frequency is outside the declared frequency union");
  auto modeCache = cache.withBeamConfiguration(beams[modeIndex]);
  double prefixSeconds = 0.0, gatherSeconds = 0.0;
  return evaluateField(modeCache, gatherEngine, arrayConfig, targets, frequencySubset,
                       beams[modeIndex], gatherOptions, traceWorkers,
                       gatherWorkers, prefixSeconds, gatherSeconds);
}

TrajectoryArrivalExecutionContext TrajectoryExecutionPipeline::buildArrivalContext() const {
  return buildArrivalContextImpl({});
}

TrajectoryArrivalExecutionContext TrajectoryExecutionPipeline::buildArrivalContextImpl(
    const std::function<void(const FlatFanCache&, double)>& onTraceReady) const {
  using Clock = std::chrono::steady_clock;
  const auto preflightStart = Clock::now();
  validateArrivalOptions(options_);
  validateUniqueArrivalFrequencies(options_.frequenciesHz);
  if (options_.outputFormats.empty() && options_.outputFormat != "hdf5" && options_.outputFormat != "csv" &&
      options_.outputFormat != "origin")
    throw std::invalid_argument(
        "batch ARR output format must be hdf5, csv, or origin");
  if (!options_.outputPath.empty() && options_.outputFormats.empty() && options_.outputFormat != "origin")
    swift_ray::io::validateOutputPaths(
        options_.outputFormat == "csv"
            ? std::vector<std::filesystem::path>{options_.outputPath,
                                                 options_.outputPath
                                                         .parent_path() /
                                                     (options_.outputPath.stem()
                                                          .string() +
                                                      "_diagnostics.json")}
            : std::vector<std::filesystem::path>{options_.outputPath},
        pipelineInputs(options_));
  if (options_.environmentPath.empty())
    throw std::invalid_argument("Environment file is required");
  const ReceiverArrayConfig arrayConfig = resolveArrayConfig();
  const TargetTrajectory trajectory = resolveTrajectory();
  auto arrivalParsingOptions = options_;
  arrivalParsingOptions.mode = ExecutionMode::Arrivals;
  arrivalParsingOptions.explicitTrajectory = trajectory;
  const swift_ray::io::ParsedEnvironment parsedEnv = parseTrajectoryEnvironment(arrivalParsingOptions);
  validateGatherCase(
      parsedEnv.simulationCase, false,
      options_.beamModes.empty() ? nullptr : &options_.beamModes.front());

  const std::vector<double> frequencies = resolveFrequencies(parsedEnv);
  validateUniqueArrivalFrequencies(frequencies);

  if (!options_.outputPath.empty() && (!options_.outputFormats.empty() || options_.outputFormat == "origin")) {
    TrajectoryArrivalsResult shape;
    const bool needsOriginShape = (options_.outputFormats.empty() && options_.outputFormat == "origin") ||
        std::find(options_.outputFormats.begin(), options_.outputFormats.end(), "origin") != options_.outputFormats.end();
    if (needsOriginShape) for (const auto& t : trajectory) {
      TargetWaypointArrivals wp;
      wp.targetPoint = t;
      for (double f : frequencies)
        for (std::size_t e = 0; e < arrayConfig.elementCount(); ++e)
          wp.channelArrivals.push_back(
              {.frequencyHz = f,
               .elementIndex = e,
               .elementDepthMeters = arrayConfig.elementDepthsMeters[e],
               .arrivals = {}});
      shape.waypointArrivals.push_back(std::move(wp));
    }
    auto outputs = !options_.outputFormats.empty() ? batchOutputPlan(options_, &shape).paths
        : shape.bellhopArrOutputPaths(options_.outputPath);
    if (options_.outputFormats.empty()) outputs.push_back(
        options_.outputPath.parent_path() /
        (options_.outputPath.stem().string() + "_diagnostics.json"));
    swift_ray::io::validateOutputPaths(outputs, pipelineInputs(options_));
  }
  const std::size_t traceWorkers = options_.effectiveTraceWorkers();
  const GatherBeamConfiguration beam =
      options_.beamModes.empty()
          ? GatherBeamConfiguration{.family =
                                        parsedEnv.simulationCase.beamFamily(),
                                    .coordinates =
                                        parsedEnv.simulationCase
                                            .cervenyCoordinateSystem(),
                                    .widthMode = parsedEnv.simulationCase
                                                     .beamWidthMode(),
                                    .epsilonMultiplier =
                                        parsedEnv.beam.epsilonMultiplier,
                                    .loopRangeMeters = parsedEnv.beam.loopRange,
                                    .imageCount =
                                        parsedEnv.beam.influence.imageCount,
                                    .beamWindow =
                                        parsedEnv.beam.influence.beamWindow}
          : options_.beamModes.front();
  auto arrivalOptions = makeGatherOptions(options_);
  if (beam.coordinates == swift_ray::core::CervenyCoordinateSystem::RayCentered)
    arrivalOptions.arrivalReceiverRangesMeters = parsedEnv.simulationCase.receivers().ranges();

  // 1. Build only after product and receiver-grid validation has succeeded.

  const auto launchFanPlan = resolveLaunchFanPlan(parsedEnv);
  const auto cacheStart = Clock::now();
  FlatFanCache cache = FlatFanCache::build(
      parsedEnv.simulationCase.environment(),
      parsedEnv.simulationCase.integrator(), launchFanPlan, arrayConfig,
      parsedEnv.traceCurvatureMode.value_or(parsedEnv.simulationCase.curvatureMode()), traceWorkers, beam,
      !FlatFanCache::waterColumnLossless(parsedEnv.simulationCase.environment()),
      // ARR requires unit source amplitude; a ray stops once every declared frequency is inactive on it.
      FlatFanCache::TailLimit{frequencies, 1.0});
  const auto cacheEnd = Clock::now();
  const double traceSeconds = std::chrono::duration<double>(cacheEnd - cacheStart).count();
  if (onTraceReady) onTraceReady(cache, traceSeconds);
  double sparseSeconds = 0.0;
  if (options_.projectionMode == GatherProjectionMode::Sparse) {
    const auto tSparseStart = std::chrono::high_resolution_clock::now();
    cache.prepareSparseFrequencies(
        frequencies, options_.projectionCheckpointStride, traceWorkers);
    sparseSeconds = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - tSparseStart).count();
  }
  return {parsedEnv,     arrayConfig, trajectory,     frequencies,
          launchFanPlan, beam,        arrivalOptions, std::move(cache),
          sparseSeconds, ArrayGatherEngine(arrivalOptions), traceWorkers,
          options_.effectiveGatherWorkers(),
          std::chrono::duration<double>(cacheStart - preflightStart).count(),
          traceSeconds};
}

TrajectoryArrivalsResult TrajectoryArrivalExecutionContext::evaluate(
    const TargetTrajectory& targets, const std::vector<double>& frequencySubset) {
  validateUniqueArrivalFrequencies(frequencySubset);
  for (const double frequency : frequencySubset)
    if (!std::isfinite(frequency) ||
        std::find(frequencies.begin(), frequencies.end(), frequency) == frequencies.end())
      throw std::invalid_argument("query frequency is outside the declared frequency union");
  TrajectoryPipelineOptions validationOptions;
  validationOptions.beamModes = {beam};
  validateArrivalReceiverGrid(parsedEnvironment.simulationCase.receivers(),
                             validationOptions, targets, beam.family, beam.coordinates);
  double prefixSeconds = 0.0, gatherSeconds = 0.0;
  return evaluateArrivals(cache, gatherEngine, arrayConfig, targets, frequencySubset,
                          beam, gatherOptions, traceWorkers,
                          gatherWorkers, prefixSeconds, gatherSeconds);
}

TrajectoryArrivalsResult TrajectoryExecutionPipeline::runArrivals(
    TrajectoryPipelineSummary* summary) {
  validateArrivalOptions(options_);
  using Clock = std::chrono::steady_clock;
  const auto tStart = Clock::now();

  if (options_.environmentPath.empty()) {
    throw std::runtime_error("Environment file path (.env) must be specified.");
  }

  auto context = buildArrivalContext();
  const auto& parsedEnv = context.parsedEnvironment;
  const auto& arrayConfig = context.arrayConfig;
  const auto& trajectory = context.trajectory;
  const auto& frequencies = context.frequencies;
  const auto& launchFanPlan = context.launchFanPlan;
  const auto& beam = context.beam;
  auto& cache = context.cache;
  const auto traceWorkers = options_.effectiveTraceWorkers();
  const auto gatherWorkers = options_.effectiveGatherWorkers();
  gatherEngine_.setOptions(context.gatherOptions);

  // 2. Evaluate all query frequencies in their declared frequency/element order.
  gatherEngine_.clearHotCache();
  gatherEngine_.resetStatistics();
  double prefixSeconds = 0.0;
  double gatherSeconds = 0.0;
  // Non-owning execution delivers each waypoint block to every declared format
  // before releasing its arrival records. Publication remains all-or-nothing.
  const bool streamed = !options_.retainArrivals && !options_.outputPath.empty() && !trajectory.empty();
  TrajectoryArrivalsResult result;
  std::size_t streamedArrivals = 0U;
  double stageSetupSeconds = 0.0, serializationSeconds = 0.0, publishSeconds = 0.0;
  const auto publish = [&](io::OutputPublication& publication) {
    const auto start = Clock::now();
    publication.publish();
    publishSeconds += std::chrono::duration<double>(Clock::now() - start).count();
  };
  if (streamed) {
    auto startWrite = Clock::now();
    const bool origin = (options_.outputFormats.empty() && options_.outputFormat == "origin") ||
        std::find(options_.outputFormats.begin(), options_.outputFormats.end(), "origin") != options_.outputFormats.end();
    // The origin output format needs file identities for the bundle. Only its coordinates and
    // channel declarations are retained; no arrival record is kept across blocks.
    TrajectoryArrivalsResult shape;
    shape.beamConfiguration = beamName(beam);
    if (origin) {
      shape.waypointArrivals.reserve(trajectory.size());
      for (const auto& target : trajectory) {
        TargetWaypointArrivals waypoint;
        waypoint.targetPoint = target;
        for (double frequency : frequencies)
          for (std::size_t element = 0; element < arrayConfig.elementCount(); ++element)
            waypoint.channelArrivals.push_back({.frequencyHz = frequency, .elementIndex = element,
                .elementDepthMeters = arrayConfig.elementDepthsMeters[element], .arrivals = {}});
        shape.waypointArrivals.push_back(std::move(waypoint));
      }
    }
    BatchOutputPlan plan;
    if (!options_.outputFormats.empty()) plan = batchOutputPlan(options_, &shape);
    else {
      BatchOutputEntry entry{options_.outputFormat, options_.outputPath, {}};
      const auto paths = origin ? shape.bellhopArrOutputPaths(options_.outputPath)
          : std::vector<std::filesystem::path>{options_.outputPath};
      for (std::size_t index = 0; index < paths.size(); ++index) {
        if (options_.outputFormat != "hdf5" && index + 1U == paths.size() && origin && paths.size() > 1U) {
          plan.diagnosticsIndex = plan.paths.size();
          plan.paths.push_back(options_.outputPath.parent_path() /
              (options_.outputPath.stem().string() + "_diagnostics.json"));
        }
        entry.indices.push_back(plan.paths.size());
        plan.paths.push_back(paths[index]);
      }
      if (options_.outputFormat != "hdf5" && !plan.diagnosticsIndex) {
        plan.diagnosticsIndex = plan.paths.size();
        plan.paths.push_back(options_.outputPath.parent_path() /
            (options_.outputPath.stem().string() + "_diagnostics.json"));
      }
      plan.entries.push_back(std::move(entry));
    }
    io::OutputPublication publication(plan.paths, pipelineInputs(options_));
    stageSetupSeconds += std::chrono::duration<double>(Clock::now() - startWrite).count();
    startWrite = Clock::now();
    std::vector<std::unique_ptr<io::Hdf5ResultsWriter>> writers(plan.entries.size());
    std::vector<std::unique_ptr<std::ofstream>> csvStreams(plan.entries.size());
    constexpr std::size_t kInitialArrivalBlockSize = 16U;
    const bool hdf5OnlyArr =
        plan.entries.size() == 1U && plan.entries.front().format == "hdf5";
    const std::size_t estimatedArrivalBatches =
        (trajectory.size() + kInitialArrivalBlockSize - 1U) / kInitialArrivalBlockSize;
    const bool useAsyncHdf5 =
        io::shouldUseAsyncHdf5(hdf5OnlyArr, gatherWorkers, estimatedArrivalBatches);
    struct AsyncHdf5WriterGuard {
      std::unique_ptr<io::AsyncHdf5Thread> thread;
      std::vector<std::unique_ptr<io::Hdf5ResultsWriter>>& writers;
      void shutdown() {
        if (!thread) return;
        thread->shutdownWithCleanup([&] {
          for (auto& writer : writers) writer.reset();
        });
        thread.reset();
      }
      ~AsyncHdf5WriterGuard() { shutdown(); }
    };
    AsyncHdf5WriterGuard asyncHdf5{
        useAsyncHdf5 ? std::make_unique<io::AsyncHdf5Thread>() : nullptr, writers};
    auto openWriters = [&] {
      for (std::size_t index = 0; index < plan.entries.size(); ++index) {
        const auto& entry = plan.entries[index];
        if (entry.format == "hdf5") {
          writers[index] = std::make_unique<io::Hdf5ResultsWriter>(
              publication.stage(entry.indices.front()), runContext(options_, parsedEnv, launchFanPlan));
          writers[index]->beginTrajectoryArrivals(beamName(beam), trajectory, arrayConfig, frequencies);
        } else if (entry.format == "csv") {
          csvStreams[index] = std::make_unique<std::ofstream>(publication.stage(entry.indices.front()));
          if (!*csvStreams[index]) throw std::runtime_error("cannot open ARR CSV stage");
        }
      }
    };
    if (asyncHdf5.thread) asyncHdf5.thread->runSync(openWriters);
    else openWriters();
    serializationSeconds += std::chrono::duration<double>(Clock::now() - startWrite).count();
    prepareHatFrequencies(cache, frequencies, beam, context.gatherOptions, traceWorkers, prefixSeconds);
    constexpr std::size_t kBlockRecords = std::size_t{1} << 22;
    // Double-buffered async I/O holds at most two live blocks, so halve the per-block
    // target to keep peak RSS within the single-buffered footprint and halve drain tail.
    const std::size_t targetBlockRecords =
        asyncHdf5.thread ? (kBlockRecords / 2U) : kBlockRecords;
    std::size_t blockSize = 16U;
    result.beamConfiguration = beamName(beam);
    for (std::size_t first = 0U; first < trajectory.size();) {
      const std::size_t last = first + std::min(blockSize, trajectory.size() - first);
      const TargetTrajectory slice(trajectory.begin() + static_cast<std::ptrdiff_t>(first),
                                   trajectory.begin() + static_cast<std::ptrdiff_t>(last));
      const auto startGather = Clock::now();
      auto part = gatherEngine_.evaluateTrajectoryArrivals(cache, arrayConfig, slice, frequencies, gatherWorkers);
      part.beamConfiguration = result.beamConfiguration;
      startWrite = Clock::now();
      gatherSeconds += std::chrono::duration<double>(startWrite - startGather).count();
      std::size_t records = 0U;
      if (asyncHdf5.thread) {
        for (const auto& waypoint : part.waypointArrivals)
          for (const auto& channel : waypoint.channelArrivals) records += channel.arrivals.size();
        if (options_.retainArrivalCells) {
          for (const auto& waypoint : part.waypointArrivals) {
            TargetWaypointArrivals shell;
            shell.targetPoint = waypoint.targetPoint;
            shell.channelArrivals.reserve(waypoint.channelArrivals.size());
            for (const auto& channel : waypoint.channelArrivals) {
              shell.channelArrivals.push_back(TargetChannelArrivals{
                  .frequencyHz = channel.frequencyHz,
                  .elementIndex = channel.elementIndex,
                  .elementDepthMeters = channel.elementDepthMeters,
                  .arrivals = {}});
            }
            result.waypointArrivals.push_back(std::move(shell));
          }
        }
        auto owned = std::make_shared<TrajectoryArrivalsResult>(std::move(part));
        asyncHdf5.thread->submitWrite([writer = writers[0].get(), owned = std::move(owned)]() mutable {
          writer->appendTrajectoryArrivals(owned->waypointArrivals);
          owned.reset();
        });
      } else {
        std::optional<NativeBellhopArrExport> nativeExport;
        if (origin) nativeExport.emplace(std::move(part));
        const auto& blockResult = nativeExport ? nativeExport->result() : part;
        for (std::size_t index = 0; index < plan.entries.size(); ++index) {
          const auto& entry = plan.entries[index];
          if (writers[index]) writers[index]->appendTrajectoryArrivals(blockResult.waypointArrivals);
          else if (csvStreams[index]) blockResult.writeCsv(*csvStreams[index], first, first == 0U);
          else {
            // Each native file is one frequency/waypoint and its header needs only
            // this block's cell counts. No whole-trajectory spool is necessary.
            for (std::size_t frequency = 0; frequency < frequencies.size(); ++frequency)
              for (std::size_t waypoint = 0; waypoint < blockResult.waypointArrivals.size(); ++waypoint) {
                const auto file = frequency * trajectory.size() + first + waypoint;
                io::writeTextFile(publication.stage(entry.indices.at(file)), [&](std::ostream& os) {
                  nativeExport->writeStaticBellhopArr(os, waypoint, frequencies[frequency]);
                });
              }
          }
        }
        for (const auto& waypoint : blockResult.waypointArrivals)
          for (const auto& channel : waypoint.channelArrivals) records += channel.arrivals.size();
        if (options_.retainArrivalCells && !origin)
          for (auto& waypoint : part.waypointArrivals) {
            for (auto& channel : waypoint.channelArrivals) std::vector<TrajectoryArrival>().swap(channel.arrivals);
            result.waypointArrivals.push_back(std::move(waypoint));
          }
        // Include release of the serialized block in the output phase. No
        // blockResult reference is used after its owning storage is released.
        nativeExport.reset();
        part = TrajectoryArrivalsResult{};
      }
      streamedArrivals += records;
      serializationSeconds += std::chrono::duration<double>(Clock::now() - startWrite).count();
      blockSize = std::clamp<std::size_t>(targetBlockRecords / std::max<std::size_t>(1U, records / (last - first)), 1U, 4096U);
      first = last;
    }
    startWrite = Clock::now();
    if (asyncHdf5.thread) {
      asyncHdf5.thread->flush();
      const auto stats = gatherEngine_.statistics();
      const auto sparseCheckpointCount = cache.sparseCheckpointCount();
      const auto sparseCheckpointBytes = cache.sparseCheckpointBytes();
      const auto sparseProjectedPointCount = cache.sparseProjectedPointCount();
      asyncHdf5.thread->runSync([&] {
        auto& writer = *writers[0];
        writer.endTrajectoryArrivals();
        beamMetadata(writer, 0, beam);
        writer.setProductAttribute(0, "run_mode", "A");
        gatherDiagnostics(writer, stats);
        writer.setDiagnostic("sparse_checkpoint_count", sparseCheckpointCount);
        writer.setDiagnostic("sparse_checkpoint_bytes", sparseCheckpointBytes);
        writer.setDiagnostic("sparse_projected_point_count", sparseProjectedPointCount);
        writer.finalize();
      });
      asyncHdf5.shutdown();
    } else {
      for (std::size_t index = 0; index < plan.entries.size(); ++index) {
        const auto& entry = plan.entries[index];
        if (writers[index]) {
          auto& writer = *writers[index];
          writer.endTrajectoryArrivals();
          beamMetadata(writer, 0, beam);
          writer.setProductAttribute(0, "run_mode", "A");
          gatherDiagnostics(writer, gatherEngine_.statistics());
          writer.setDiagnostic("sparse_checkpoint_count", cache.sparseCheckpointCount());
          writer.setDiagnostic("sparse_checkpoint_bytes", cache.sparseCheckpointBytes());
          writer.setDiagnostic("sparse_projected_point_count", cache.sparseProjectedPointCount());
          writer.finalize();
        } else if (csvStreams[index]) {
          csvStreams[index]->close();
          if (!*csvStreams[index]) throw std::runtime_error("ARR CSV output close failed");
        } else if (entry.indices.size() > 1U) {
          io::writeTextFile(publication.stage(entry.indices.back()), [&](std::ostream& os) {
            shape.writeBellhopArrIndex(os, entry.container);
          });
        }
      }
    }
    if (plan.diagnosticsIndex)
      io::writeTextFile(publication.stage(*plan.diagnosticsIndex), [&](std::ostream& os) {
        writeArrivalDiagnostics(os, gatherEngine_.statistics(), result.beamConfiguration, cache);
      });
    serializationSeconds += std::chrono::duration<double>(Clock::now() - startWrite).count();
    publish(publication);
    result.publishedOutputPaths = plan.paths;
    if (origin && options_.retainArrivalCells)
      result.waypointArrivals = std::move(shape.waypointArrivals);
  } else {
    result = evaluateArrivals(cache, gatherEngine_, arrayConfig, trajectory, frequencies, beam,
                              context.gatherOptions, traceWorkers, gatherWorkers, prefixSeconds, gatherSeconds);
  }
  // 4. Write output file
  auto outputPhaseStart = Clock::now();
  if (!streamed && !options_.outputPath.empty() && !options_.outputFormats.empty()) {
    const auto plan = batchOutputPlan(options_, &result);
    io::OutputPublication publication(plan.paths, pipelineInputs(options_));
    stageSetupSeconds += std::chrono::duration<double>(Clock::now() - outputPhaseStart).count();
    outputPhaseStart = Clock::now();
    for (const auto& entry : plan.entries) {
      if (entry.format == "hdf5") {
        io::Hdf5ResultsWriter writer(publication.stage(entry.indices.front()),
            runContext(options_, parsedEnv, launchFanPlan));
        writer.writeTrajectoryArrivals(result, arrayConfig, frequencies);
        beamMetadata(writer, 0, beam);
        writer.setProductAttribute(0, "run_mode", "A");
        gatherDiagnostics(writer, gatherEngine_.statistics());
        writer.setDiagnostic("sparse_checkpoint_count", cache.sparseCheckpointCount());
        writer.setDiagnostic("sparse_checkpoint_bytes", cache.sparseCheckpointBytes());
        writer.setDiagnostic("sparse_projected_point_count", cache.sparseProjectedPointCount());
        writer.finalize();
      } else if (entry.format == "csv") {
        io::writeTextFile(publication.stage(entry.indices.front()), [&](std::ostream& stream) { result.writeCsv(stream); });
      } else {
        std::vector<std::filesystem::path> stages;
        for (const auto index : entry.indices) stages.push_back(publication.stage(index));
        result.writeBellhopArrFile(entry.container, parsedEnv.title, pipelineInputs(options_), stages);
      }
    }
    if (plan.diagnosticsIndex) {
      const auto stats = gatherEngine_.statistics();
      swift_ray::io::writeTextFile(
          publication.stage(*plan.diagnosticsIndex), [&](std::ostream& os) {
            writeArrivalDiagnostics(os, stats, result.beamConfiguration, cache);
          });
    }
    serializationSeconds += std::chrono::duration<double>(Clock::now() - outputPhaseStart).count();
    publish(publication);
  }
  if (!streamed && !options_.outputPath.empty() && options_.outputFormats.empty()) {
    if (options_.outputFormat == "origin" || options_.outputFormat == "csv") {
      auto outputs =
          options_.outputFormat == "origin"
              ? result.bellhopArrOutputPaths(options_.outputPath)
              : std::vector<std::filesystem::path>{options_.outputPath};
      const auto sidecar =
          options_.outputPath.parent_path() /
          (options_.outputPath.stem().string() + "_diagnostics.json");
      // Keep the bundle index last: it is the consumer's publication anchor.
      const bool bundle =
          options_.outputFormat == "origin" && outputs.size() > 1;
      const auto insertAt = bundle ? outputs.size() - 1 : outputs.size();
      outputs.insert(outputs.begin() + static_cast<std::ptrdiff_t>(insertAt),
                     sidecar);
      swift_ray::io::OutputPublication publication(outputs,
                                                   pipelineInputs(options_));
      stageSetupSeconds += std::chrono::duration<double>(Clock::now() - outputPhaseStart).count();
      outputPhaseStart = Clock::now();
      if (options_.outputFormat == "csv")
        swift_ray::io::writeTextFile(
            publication.stage(0),
            [&](std::ostream& os) { result.writeCsv(os); });
      else {
        // The canonical exporter owns ARR filenames, per-file coordinates and
        // computation roles; skip only the diagnostics stage added by batch.
        std::vector<std::filesystem::path> arrivalStages;
        arrivalStages.reserve(outputs.size()-1);
        for(std::size_t i=0;i<outputs.size();++i)
          if(i!=insertAt)arrivalStages.push_back(publication.stage(i));
        result.writeBellhopArrFile(options_.outputPath,parsedEnv.title,
                                   pipelineInputs(options_),arrivalStages);
      }
      const auto stats = gatherEngine_.statistics();
      swift_ray::io::writeTextFile(
          publication.stage(insertAt), [&](std::ostream& os) {
            writeArrivalDiagnostics(os, stats, result.beamConfiguration, cache);
          });
      serializationSeconds += std::chrono::duration<double>(Clock::now() - outputPhaseStart).count();
      publish(publication);
    } else if (options_.outputFormat == "hdf5") {
      swift_ray::io::OutputPublication publication({options_.outputPath},
                                                   pipelineInputs(options_));
      stageSetupSeconds += std::chrono::duration<double>(Clock::now() - outputPhaseStart).count();
      outputPhaseStart = Clock::now();
      io::Hdf5ResultsWriter writer(publication.stage(0),
                               runContext(options_, parsedEnv, launchFanPlan));
      writer.writeTrajectoryArrivals(result, arrayConfig, frequencies);
      beamMetadata(writer, 0, beam);
      writer.setProductAttribute(0, "run_mode", "A");
      gatherDiagnostics(writer, gatherEngine_.statistics());
      writer.setDiagnostic("sparse_checkpoint_count",
                           cache.sparseCheckpointCount());
      writer.setDiagnostic("sparse_checkpoint_bytes",
                           cache.sparseCheckpointBytes());
      writer.setDiagnostic("sparse_projected_point_count",
                           cache.sparseProjectedPointCount());
      writer.finalize();
      serializationSeconds += std::chrono::duration<double>(Clock::now() - outputPhaseStart).count();
      publish(publication);
    } else
      throw std::invalid_argument(
          "batch ARR output format must be hdf5, csv, or origin");
  }
  const auto tWriteEnd = Clock::now();

  if (summary != nullptr) {
    summary->mode = ExecutionMode::Arrivals;
    summary->beamConfiguration = beam;
    summary->sourceAmplitude = cache.sourceAmplitude();
    summary->elementCount = arrayConfig.elementCount();
    summary->trajectoryPointCount = trajectory.size();
    summary->frequencyCount = frequencies.size();
    summary->totalRayCount = cache.rays().size();
    summary->totalStepCount = cache.stepsPool().size();
    summary->cacheMemoryBytes = cache.memoryFootprintBytes();
    summary->effectiveTraceWorkers = traceWorkers;
    summary->effectiveGatherWorkers = gatherWorkers;
    summary->gatherMode = options_.gatherMode;
    summary->projectionMode = options_.projectionMode;
    summary->projectionCheckpointStride = options_.projectionCheckpointStride;
    summary->sparseCheckpointCount = cache.sparseCheckpointCount();
    summary->sparseCheckpointBytes = cache.sparseCheckpointBytes();
    summary->sparseProjectedPointCount = cache.sparseProjectedPointCount();
    summary->prefixCacheBudgetBytes = options_.prefixCacheBudgetBytes;
    summary->gatherStatistics = gatherEngine_.statistics();
    summary->preparationStatistics = cache.preparationStatistics();
    const auto [minimumFrequency, maximumFrequency] =
        std::minmax_element(frequencies.begin(), frequencies.end());
    summary->plannedFrequencyBand = {*minimumFrequency, *maximumFrequency};
    summary->validatedFrequencyBand = options_.validatedFrequencyBand;
    summary->launchFanPlan = launchFanPlan;
    summary->launchAngleCountPolicy = parsedEnv.simulationCase.launchFan().countPolicy;
    summary->integrator = parsedEnv.simulationCase.integrator();
    summary->exitedDomainRayCount = 0U;
    summary->numericalFailureRayCount = 0U;
    summary->pointLimitRayCount = 0U;
    for (const auto& ray : cache.rays()) {
      switch (ray.terminationReason) {
        case swift_ray::core::RayTerminationReason::ExitedDomain:
          ++summary->exitedDomainRayCount;
          break;
        case swift_ray::core::RayTerminationReason::NumericalFailure:
          ++summary->numericalFailureRayCount;
          break;
        case swift_ray::core::RayTerminationReason::PointLimit:
          ++summary->pointLimitRayCount;
          break;
      }
    }

    std::size_t totalArrs = streamedArrivals;
    for (const auto& wp : result.waypointArrivals) {
      for (const auto& ch : wp.channelArrivals) {
        totalArrs += ch.arrivals.size();
      }
    }
    summary->totalArrivalsCount = totalArrs;

    summary->preflightSeconds = context.preflightSeconds;
    summary->cacheBuildSeconds = context.cacheBuildSeconds;
    summary->outputStageSetupSeconds = stageSetupSeconds;
    summary->outputSerializationSeconds = serializationSeconds;
    summary->outputPublishSeconds = publishSeconds;
    summary->prefixComputeSeconds = prefixSeconds;
    summary->sparseComputeSeconds = context.sparseComputeSeconds;
    summary->gatherSeconds = gatherSeconds;
    summary->outputWriteSeconds = stageSetupSeconds + serializationSeconds + publishSeconds;
    summary->totalSeconds =
        std::chrono::duration<double>(tWriteEnd - tStart).count();
  }

  return result;
}

namespace {
bool validUtf8(std::u8string_view text) {
  while (!text.empty()) {
    const unsigned char lead = text.front();
    text.remove_prefix(1);
    if (lead <= 0x7fU) continue;

    unsigned int continuation;
    std::uint32_t scalar, minimum;
    if (lead >= 0xc2U && lead <= 0xdfU) {
      continuation = 1;
      scalar = lead & 0x1fU;
      minimum = 0x80U;
    } else if (lead >= 0xe0U && lead <= 0xefU) {
      continuation = 2;
      scalar = lead & 0x0fU;
      minimum = 0x800U;
    } else if (lead >= 0xf0U && lead <= 0xf4U) {
      continuation = 3;
      scalar = lead & 0x07U;
      minimum = 0x10000U;
    } else {
      return false;
    }
    if (text.size() < continuation) return false;
    for (const unsigned char byte : text.substr(0, continuation)) {
      if ((byte & 0xc0U) != 0x80U) return false;
      scalar = (scalar << 6U) | (byte & 0x3fU);
    }
    if (scalar < minimum || scalar > 0x10ffffU || (scalar >= 0xd800U && scalar <= 0xdfffU))
      return false;
    text.remove_prefix(continuation);
  }
  return true;
}

// Each generation owns its directory exclusively. The index is the only
// shared destination when two sessions use the same prefix.
class BatchGeneration {
 public:
  explicit BatchGeneration(const std::filesystem::path& parent) {
    static std::atomic<unsigned long long> next{};
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    for (unsigned int attempt = 0; attempt < 32; ++attempt) {
      auto directory = parent / (".swift-batch-" + std::to_string(nonce) + "-" +
                                 std::to_string(next.fetch_add(1, std::memory_order_relaxed)));
      if (std::filesystem::create_directory(directory)) {
        directory_ = std::move(directory);
        return;
      }
    }
    throw std::runtime_error("unable to create an exclusive batch output generation");
  }
  BatchGeneration(const BatchGeneration&) = delete;
  BatchGeneration& operator=(const BatchGeneration&) = delete;
  ~BatchGeneration() {
    if (committed_) return;
    std::error_code ignored;
    std::filesystem::remove_all(directory_, ignored);
  }

  [[nodiscard]] const std::filesystem::path& directory() const { return directory_; }

  void commit(const std::filesystem::path& stagedIndex,
              const std::filesystem::path& index,
              const std::vector<std::filesystem::path>& inputs) {
    io::validateOutputPaths({index}, inputs);
    // Rename over the old regular file atomically. Readers of the old index
    // may still be using its files and can finish against that generation.
    std::filesystem::rename(stagedIndex, index);
    committed_ = true;
  }

 private:
  std::filesystem::path directory_;
  bool committed_{false};
};

void writeBatchPathJson(std::ostream& os, const std::filesystem::path& path) {
  constexpr char hex[] = "0123456789abcdef";
  os << '"';
  for (const unsigned char byte : path.generic_u8string()) {
    if (byte == '"' || byte == '\\') os << '\\' << static_cast<char>(byte);
    else if (byte < 0x20U) os << "\\u00" << hex[byte >> 4U] << hex[byte & 0x0fU];
    else os << static_cast<char>(byte);
  }
  os << '"';
}

std::size_t processPeakRssBytes() {
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) return 0U;
#ifdef __APPLE__
  return static_cast<std::size_t>(usage.ru_maxrss);          // bytes
#else
  return static_cast<std::size_t>(usage.ru_maxrss) * 1024U;  // kilobytes
#endif
}

std::size_t processCurrentRssBytes() {
#ifdef __APPLE__
  mach_task_basic_info_data_t info{};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
    return 0U;
  return static_cast<std::size_t>(info.resident_size);
#elif defined(__linux__)
  std::ifstream statm("/proc/self/statm");
  std::size_t sizePages = 0U, residentPages = 0U;
  if (!(statm >> sizePages >> residentPages)) return 0U;
  const long pageSize = sysconf(_SC_PAGESIZE);
  return pageSize > 0 ? residentPages * static_cast<std::size_t>(pageSize) : 0U;
#else
  return 0U;
#endif
}

void batchStatisticsJson(std::ostream& os, const GatherStatistics& g) {
  constexpr std::size_t kPointBytes = sizeof(swift_ray::core::RayFrequencyPoint);
  constexpr std::size_t kEventEntryBytes = sizeof(swift_ray::core::ReflectionEventPrefixEntry);
  os << "\"query_count\":" << g.queryCount
     << ",\"candidate_segments\":" << g.candidateSegmentCount
     << ",\"projected_points\":" << g.projectedPointCount
     << ",\"prefix_resumes\":" << g.prefixResumeCount
     << ",\"copied_points\":" << g.copiedPointCount
     << ",\"hot_cache_hits\":" << g.hotCacheHitCount
     << ",\"hot_cache_misses\":" << g.hotCacheMissCount
     << ",\"hot_cache_evictions\":" << g.hotCacheEvictionCount
     << ",\"hot_cache_bytes\":" << g.hotCacheBytes
     << ",\"hot_cache_peak_bytes\":" << g.hotCachePeakBytes
     << ",\"hot_cache_resident_entries\":" << g.hotCacheResidentEntryCount
     << ",\"range_index_bytes\":" << g.rangeIndexBytes
     << ",\"directory_bytes\":" << g.directoryBytes
     << ",\"candidate_plan_peak_bytes\":" << g.candidatePlanPeakBytes
     << ",\"candidate_plan_budget_overshoot_count\":" << g.candidatePlanBudgetOvershootCount
     << ",\"geometry_table_peak_bytes\":" << g.geometryTablePeakBytes
     << ",\"prepared_capacity_points\":" << g.preparedCapacityPoints
     << ",\"unique_prepared_capacity_points\":" << g.uniquePreparedCapacityPoints
     << ",\"prepared_prefix_bytes\":" << (g.preparedCapacityPoints * kPointBytes)
     << ",\"unique_prepared_prefix_bytes\":" << (g.uniquePreparedCapacityPoints * kPointBytes)
     << ",\"prepared_event_capacity_entries\":" << g.preparedEventCapacityEntries
     << ",\"unique_prepared_event_capacity_entries\":" << g.uniquePreparedEventCapacityEntries
     << ",\"prepared_event_prefix_bytes\":" << (g.preparedEventCapacityEntries * kEventEntryBytes)
     << ",\"unique_prepared_event_prefix_bytes\":" << (g.uniquePreparedEventCapacityEntries * kEventEntryBytes)
     << ",\"query_scratch_peak_bytes\":" << g.queryScratchPeakBytes
     << ",\"concurrent_scratch_peak_bytes\":" << g.concurrentScratchPeakBytes
     << ",\"sparse_windows\":" << g.sparseWindowCount
     << ",\"sparse_replayed_points\":" << g.sparseReplayedPointCount
     << ",\"sparse_reconstructed_points\":" << g.sparseReconstructedPointCount
     << ",\"candidate_plan_build_seconds\":" << g.candidatePlanBuildSeconds
     << ",\"candidate_query_seconds\":" << g.candidateQuerySeconds
     << ",\"geometry_table_build_seconds\":" << g.geometryTableBuildSeconds
     << ",\"physics_preparation_seconds\":" << g.physicsPreparationSeconds
     << ",\"beam_preparation_seconds\":" << g.beamPreparationSeconds
     << ",\"influence_seconds\":" << g.influenceSeconds
     << ",\"worker_seconds\":" << g.workerSeconds
     << ",\"hot_cache_lock_wait_seconds\":" << g.hotCacheLockWaitSeconds
     << ",\"hot_cache_lock_hold_seconds\":" << g.hotCacheLockHoldSeconds
     << ",\"hot_cache_flight_wait_seconds\":" << g.hotCacheFlightWaitSeconds
     << ",\"hot_cache_insert_seconds\":" << g.hotCacheInsertSeconds
     << ",\"hot_cache_evict_seconds\":" << g.hotCacheEvictSeconds;
}

class BatchDiagnosticsLogger {
 public:
  explicit BatchDiagnosticsLogger(const std::optional<std::filesystem::path>& path,
                                  const std::vector<std::filesystem::path>& siblingOutputs,
                                  const std::vector<std::filesystem::path>& inputs) {
    if (!path.has_value()) return;
    if (path->empty()) throw std::invalid_argument("batch diagnostics log path must not be empty");
    std::vector<std::filesystem::path> allOutputs = siblingOutputs;
    allOutputs.push_back(*path);
    io::validateOutputPaths(allOutputs, inputs);
    if (!path->parent_path().empty()) std::filesystem::create_directories(path->parent_path());
    stream_.open(*path, std::ios::out | std::ios::trunc);
    if (!stream_) throw std::runtime_error("failed to open batch diagnostics log: " + path->string());
    stream_.imbue(std::locale::classic());
    stream_ << std::setprecision(17);
  }

  template <typename WriteFields>
  void emit(std::string_view stage, std::optional<std::size_t> batchIndex,
            double elapsedSeconds, WriteFields&& writeFields) {
    if (!stream_.is_open()) return;
    stream_ << "{\"stage\":\"" << stage << '"';
    if (batchIndex.has_value()) stream_ << ",\"batch_index\":" << *batchIndex;
    stream_ << ",\"elapsed_seconds\":" << elapsedSeconds
            << ",\"current_rss_bytes\":" << processCurrentRssBytes()
            << ",\"peak_rss_bytes\":" << processPeakRssBytes();
    writeFields(stream_);
    stream_ << "}\n";
    stream_.flush();
    if (!stream_) throw std::runtime_error("failed to write batch diagnostics log");
  }

 private:
  std::ofstream stream_;
};
}  // namespace

std::vector<TrajectoryBatchRecord> TrajectoryExecutionPipeline::runBatches(
    TrajectoryPipelineSummary* summary,
    const std::function<void(TrajectoryBatchStage, std::size_t)>& beforeStage) {
  using Clock = std::chrono::steady_clock;
  const auto tStart = Clock::now();
  const auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - tStart).count(); };
  const std::size_t batchSize = options_.targetBatchSize;
  if (batchSize == 0U) throw std::invalid_argument("runBatches requires targetBatchSize > 0");
  if (options_.environmentPath.empty())
    throw std::runtime_error("Environment file path (.env) must be specified.");
  if (options_.outputPath.empty()) throw std::invalid_argument("batch sessions require an output prefix");
  const auto& outputName = options_.outputPath.native();
  if (outputName.find(std::filesystem::path::value_type{}) != std::filesystem::path::string_type::npos)
    throw std::invalid_argument("batch output prefix must not contain a NUL byte");
  const auto outputBasename = options_.outputPath.filename();
  if (!validUtf8(outputBasename.generic_u8string()))
    throw std::invalid_argument("batch output prefix basename must be valid UTF-8");
  if (!options_.trajectoryPath && !options_.explicitTrajectory)
    throw std::invalid_argument("--target-batch-size requires a target trajectory");
  if (options_.outputFormats.size() != 1U || options_.outputFormats.front() != "hdf5")
    throw std::invalid_argument("--target-batch-size supports hdf5 output only");
  if (options_.beamModes.size() > 1U)
    throw std::invalid_argument("--target-batch-size requires one beam configuration");
  const bool arrivals = options_.mode == ExecutionMode::Arrivals;
  if (!arrivals) {
    const auto parsed = parseTrajectoryEnvironment(options_);
    if (effectiveTlMode(options_, parsed.simulationCase) != TlMode::Coherent)
      throw std::invalid_argument("--target-batch-size supports C and A only");
  }
  const TargetTrajectory all = options_.explicitTrajectory ? *options_.explicitTrajectory : resolveTrajectory();
  if (all.empty()) throw std::invalid_argument("--target-batch-size requires a nonempty trajectory");
  const std::size_t batchCount = 1U + (all.size() - 1U) / batchSize;
  const std::filesystem::path sidecar = options_.outputPath.string() + "_batches.json";
  const auto inputs = pipelineInputs(options_);
  io::validateOutputPaths({sidecar}, inputs);
  BatchDiagnosticsLogger diagLog(options_.batchDiagnosticsLogPath, {sidecar}, inputs);
  diagLog.emit("session_start", std::nullopt, elapsed(), [&](std::ostream& os) {
    os << ",\"mode\":\"" << (arrivals ? "A" : "C") << "\",\"batch_size\":" << batchSize
       << ",\"batch_count\":" << batchCount << ",\"point_count\":" << all.size()
       << ",\"projection_mode\":\""
       << (options_.projectionMode == GatherProjectionMode::Sparse ? "sparse" : "prefix")
       << "\",\"prefix_cache_budget_bytes\":" << options_.prefixCacheBudgetBytes;
  });

  // Geometry and frequency preparation belong to the whole session.
  const auto emitTraceReady = [&](const FlatFanCache& tracedCache, double traceSeconds) {
    diagLog.emit("trace_ready", std::nullopt, elapsed(), [&](std::ostream& os) {
      os << ",\"trace_seconds\":" << traceSeconds
         << ",\"total_ray_count\":" << tracedCache.rays().size()
         << ",\"total_step_count\":" << tracedCache.stepsPool().size()
         << ",\"geometry_memory_bytes\":" << tracedCache.geometryMemoryFootprintBytes()
         << ",\"cache_memory_bytes\":" << tracedCache.memoryFootprintBytes()
         << ",\"absorption_quadrature_capacity_bytes\":"
         << tracedCache.absorptionQuadratureCapacityBytes();
    });
  };
  std::optional<TrajectoryCoherentExecutionContext> field;
  std::optional<TrajectoryArrivalExecutionContext> arrival;
  std::optional<FlatFanCache> beamCache;
  if (arrivals) arrival.emplace(buildArrivalContextImpl(emitTraceReady));
  else {
    field.emplace(buildCoherentContextImpl(emitTraceReady));
    beamCache.emplace(field->cache.withBeamConfiguration(field->beams.front()));
  }
  const auto& parsedEnv = arrivals ? arrival->parsedEnvironment : field->parsedEnvironment;
  const auto& arrayConfig = arrivals ? arrival->arrayConfig : field->arrayConfig;
  const auto& frequencies = arrivals ? arrival->frequencies : field->frequencies;
  const auto& fan = arrivals ? arrival->launchFanPlan : field->launchFanPlan;
  const GatherBeamConfiguration beam = arrivals ? arrival->beam : field->beams.front();
  ArrayGatherEngine& engine = arrivals ? arrival->gatherEngine : field->gatherEngine;
  FlatFanCache& cache = arrivals ? arrival->cache : *beamCache;
  const auto& gatherOptions = arrivals ? arrival->gatherOptions : field->gatherOptions;
  const auto gatherWorkers = options_.effectiveGatherWorkers();
  const double sparseSeconds = arrivals ? arrival->sparseComputeSeconds : field->sparseComputeSeconds;
  engine.clearHotCache();
  engine.resetStatistics();
  if (arrivals)
    validateArrivalReceiverGrid(parsedEnv.simulationCase.receivers(), options_, all,
                                beam.family, beam.coordinates);
  double prefixSeconds = 0.0;
  prepareHatFrequencies(cache, frequencies, beam, gatherOptions, options_.effectiveTraceWorkers(), prefixSeconds);
  auto provenance = runContext(options_, parsedEnv, fan);
  const auto stageStart = Clock::now();
  const double setupSeconds = std::chrono::duration<double>(stageStart - tStart).count();
  diagLog.emit("geometry_ready", std::nullopt, elapsed(), [&](std::ostream& os) {
    os << ",\"setup_seconds\":" << setupSeconds
       << ",\"sparse_precompute_seconds\":" << sparseSeconds
       << ",\"element_count\":" << arrayConfig.elementCount()
       << ",\"frequency_count\":" << frequencies.size()
       << ",\"total_ray_count\":" << cache.rays().size()
       << ",\"total_step_count\":" << cache.stepsPool().size()
       << ",\"geometry_memory_bytes\":" << cache.geometryMemoryFootprintBytes()
       << ",\"cache_memory_bytes\":" << cache.memoryFootprintBytes()
       << ",\"absorption_quadrature_capacity_bytes\":" << cache.absorptionQuadratureCapacityBytes()
       << ",\"sparse_checkpoint_count\":" << cache.sparseCheckpointCount()
       << ",\"sparse_checkpoint_bytes\":" << cache.sparseCheckpointBytes()
       << ",\"sparse_projected_point_count\":" << cache.sparseProjectedPointCount();
  });

  io::OutputPublication indexStage({sidecar}, inputs);
  BatchGeneration generation(sidecar.parent_path());
  const auto generationName = generation.directory().filename();
  provenance.runId = generationName.string();
  provenance.metadata.erase("run_id");
  std::vector<std::filesystem::path> paths;
  paths.reserve(batchCount);
  for (std::size_t k = 0U; k < batchCount; ++k) {
    std::ostringstream stem;
    stem.imbue(std::locale::classic());
    stem << outputBasename.string() << ".batch-" << std::setw(6) << std::setfill('0') << k;
    paths.push_back(io::outputContainerPath(generation.directory() / stem.str(), io::ProductOutputFormat::Hdf5));
  }
  if (options_.batchDiagnosticsLogPath.has_value()) {
    std::vector<std::filesystem::path> allOutputs = paths;
    allOutputs.push_back(sidecar);
    allOutputs.push_back(*options_.batchDiagnosticsLogPath);
    io::validateOutputPaths(allOutputs, inputs);
  } else {
    io::validateOutputPaths(paths, inputs);
  }
  const double stageSetupSeconds = std::chrono::duration<double>(Clock::now() - stageStart).count();

  std::vector<TrajectoryBatchRecord> records;
  records.reserve(batchCount);
  std::size_t totalArrivals = 0U;
  double serializationSeconds = 0.0, publishSeconds = 0.0;
  for (std::size_t k = 0U; k < batchCount; ++k) {
    const std::size_t first = k * batchSize;
    const std::size_t last = first + std::min(all.size() - first, batchSize);
    const TargetTrajectory slice(all.begin() + static_cast<std::ptrdiff_t>(first),
                                 all.begin() + static_cast<std::ptrdiff_t>(last));
    if (beforeStage) beforeStage(TrajectoryBatchStage::ProduceShard, k);
    diagLog.emit("batch_query_start", k, elapsed(), [&](std::ostream& os) {
      os << ",\"first_point\":" << first << ",\"points\":" << (last - first);
    });
    const auto tQuery = Clock::now();
    TrajectoryFieldResult fieldResult;
    TrajectoryArrivalsResult arrivalResult;
    if (arrivals) {
      arrivalResult = engine.evaluateTrajectoryArrivals(cache, arrayConfig, slice, frequencies, gatherWorkers);
      arrivalResult.beamConfiguration = beamName(beam);
    } else {
      fieldResult = engine.evaluateTrajectory(cache, arrayConfig, slice, frequencies, gatherWorkers);
    }
    const auto tWrite = Clock::now();
    std::size_t batchArrivalsCount = 0U;
    std::size_t batchArrivalsCapacityBytes = 0U;
    if (arrivals) {
      batchArrivalsCapacityBytes +=
          arrivalResult.waypointArrivals.capacity() * sizeof(TargetWaypointArrivals);
      for (const auto& wp : arrivalResult.waypointArrivals) {
        batchArrivalsCapacityBytes +=
            wp.channelArrivals.capacity() * sizeof(TargetChannelArrivals);
        for (const auto& ch : wp.channelArrivals) {
          batchArrivalsCount += ch.arrivals.size();
          batchArrivalsCapacityBytes +=
              ch.arrivals.capacity() * sizeof(TrajectoryArrival);
        }
      }
      totalArrivals += batchArrivalsCount;
    }
    const auto tStatsStart = Clock::now();
    const GatherStatistics stats = engine.statistics();
    const double statsSnapshotSeconds = std::chrono::duration<double>(Clock::now() - tStatsStart).count();
    diagLog.emit("batch_query_done", k, elapsed(), [&](std::ostream& os) {
      os << ",\"query_seconds\":" << std::chrono::duration<double>(tWrite - tQuery).count()
         << ",\"stats_snapshot_seconds\":" << statsSnapshotSeconds
         << ",\"batch_arrivals_count\":" << batchArrivalsCount
         << ",\"batch_arrivals_capacity_bytes\":" << batchArrivalsCapacityBytes << ',';
      batchStatisticsJson(os, stats);
    });
    const auto stagePath = indexStage.stage(0).parent_path() / paths[k].filename();
    {
      io::Hdf5ResultsWriter writer(stagePath, provenance);
      if (arrivals) writer.writeTrajectoryArrivals(arrivalResult, arrayConfig, frequencies);
      else writer.writeTrajectoryField(fieldResult, arrayConfig);
      beamMetadata(writer, 0, beam);
      writer.setProductAttribute(0, "run_mode", arrivals ? "A" : tlModeCode(TlMode::Coherent));
      writer.setProductAttribute(0, "diagnostics_scope",
                                 "batch session: Gather counters are cumulative over batches 0..k");
      writer.setProductAttribute(0, "batch_index", std::to_string(k));
      writer.setProductAttribute(0, "batch_first_point", std::to_string(first));
      writer.setProductAttribute(0, "batch_point_count", std::to_string(last - first));
      gatherDiagnostics(writer, stats);
      writer.setDiagnostic("geometry_memory_bytes", cache.geometryMemoryFootprintBytes());
      writer.setDiagnostic("absorption_quadrature_capacity_bytes", cache.absorptionQuadratureCapacityBytes());
      writer.setDiagnostic("sparse_checkpoint_count", cache.sparseCheckpointCount());
      writer.setDiagnostic("sparse_checkpoint_bytes", cache.sparseCheckpointBytes());
      writer.setDiagnostic("sparse_projected_point_count", cache.sparseProjectedPointCount());
      writer.finalize();
    }
    // Release the batch result payload as soon as HDF5 serialization completes.
    arrivalResult = {};
    fieldResult = {};
    const auto publishStart = Clock::now();
    serializationSeconds += std::chrono::duration<double>(publishStart - tWrite).count();
    diagLog.emit("batch_write_done", k, elapsed(), [&](std::ostream& os) {
      os << ",\"serialize_seconds\":" << std::chrono::duration<double>(publishStart - tWrite).count();
    });
    if (beforeStage) beforeStage(TrajectoryBatchStage::PublishShard, k);
    std::filesystem::rename(stagePath, paths[k]);
    const auto tDone = Clock::now();
    publishSeconds += std::chrono::duration<double>(tDone - publishStart).count();
    const std::size_t currentRss = processCurrentRssBytes();
    const std::size_t peakRss = processPeakRssBytes();
    diagLog.emit("batch_publish_done", k, elapsed(), [&](std::ostream& os) {
      os << ",\"write_seconds\":" << std::chrono::duration<double>(tDone - tWrite).count();
    });
    records.push_back(TrajectoryBatchRecord{
        .index = k, .firstPoint = first, .pointCount = last - first,
        .querySeconds = std::chrono::duration<double>(tWrite - tQuery).count(),
        .writeSeconds = std::chrono::duration<double>(tDone - tWrite).count(),
        .statsSnapshotSeconds = statsSnapshotSeconds,
        .currentRssBytes = currentRss,
        .peakRssBytes = peakRss,
        .batchArrivalsCount = batchArrivalsCount,
        .batchArrivalsCapacityBytes = batchArrivalsCapacityBytes,
        .gather = stats, .outputPath = paths[k]});
  }

  double queryTotal = 0.0, writeTotal = 0.0;
  for (const auto& r : records) { queryTotal += r.querySeconds; writeTotal += r.writeSeconds; }
  const auto serializeStart = Clock::now();
  io::writeTextFile(indexStage.stage(0), [&](std::ostream& os) {
    os.imbue(std::locale::classic());
    os << std::setprecision(17);
    os << "{\"schema\":2,\"run_id\":";
    writeBatchPathJson(os, generationName);
    os << ",\"mode\":\"" << (arrivals ? "A" : "C") << "\",\"batch_size\":" << batchSize
       << ",\"batch_count\":" << batchCount << ",\"point_count\":" << all.size()
       << ",\"frequency_count\":" << frequencies.size() << ",\"element_count\":" << arrayConfig.elementCount()
       << ",\"projection_mode\":\"" << (options_.projectionMode == GatherProjectionMode::Sparse ? "sparse" : "prefix")
       << "\",\"projection_checkpoint_stride\":" << options_.projectionCheckpointStride
       << ",\"prefix_cache_budget_bytes\":" << options_.prefixCacheBudgetBytes
       << ",\"profile_cache_locks\":" << (options_.collectCacheLockTimings ? "true" : "false")
       << ",\"trace_workers\":" << options_.effectiveTraceWorkers()
       << ",\"gather_workers\":" << options_.effectiveGatherWorkers()
       << ",\"setup_seconds\":" << setupSeconds << ",\"sparse_precompute_seconds\":" << sparseSeconds
       << ",\"geometry_memory_bytes\":" << cache.geometryMemoryFootprintBytes()
       << ",\"cache_memory_bytes\":" << cache.memoryFootprintBytes()
       << ",\"absorption_quadrature_capacity_bytes\":" << cache.absorptionQuadratureCapacityBytes()
       << ",\"sparse_checkpoint_count\":" << cache.sparseCheckpointCount()
       << ",\"sparse_checkpoint_bytes\":" << cache.sparseCheckpointBytes()
       << ",\"sparse_projected_point_count\":" << cache.sparseProjectedPointCount()
       << ",\"diagnostics_scope\":\"gauges are batch-boundary snapshots; counters are cumulative over batches 0..k; peaks are session maxima; under lossless event-prefix projection, projected_points/copied_points count reflection events and resident event storage is reported in prepared_event_capacity_entries/prepared_event_prefix_bytes; allocator metadata, thread stacks, and nonresident active prefixes are outside tracked counters (covered by current_rss_bytes/peak_rss_bytes)\""
       << ",\"batches\":[";
    for (std::size_t k = 0U; k < records.size(); ++k) {
      const auto& r = records[k];
      os << (k ? "," : "") << "{\"index\":" << r.index << ",\"first_point\":" << r.firstPoint
         << ",\"points\":" << r.pointCount << ",\"query_seconds\":" << r.querySeconds
         << ",\"write_seconds\":" << r.writeSeconds
         << ",\"stats_snapshot_seconds\":" << r.statsSnapshotSeconds
         << ",\"current_rss_bytes\":" << r.currentRssBytes
         << ",\"peak_rss_bytes\":" << r.peakRssBytes
         << ",\"batch_arrivals_count\":" << r.batchArrivalsCount
         << ",\"batch_arrivals_capacity_bytes\":" << r.batchArrivalsCapacityBytes << ',';
      batchStatisticsJson(os, r.gather);
      os << ",\"file\":";
      writeBatchPathJson(os, generationName / r.outputPath.filename());
      os << '}';
    }
    os << "]}\n";
  });
  serializationSeconds += std::chrono::duration<double>(Clock::now() - serializeStart).count();

  if (summary != nullptr) {
    summary->mode = options_.mode;
    summary->tlMode = TlMode::Coherent;
    summary->beamConfiguration = beam;
    summary->sourceAmplitude = cache.sourceAmplitude();
    summary->elementCount = arrayConfig.elementCount();
    summary->trajectoryPointCount = all.size();
    summary->frequencyCount = frequencies.size();
    summary->totalRayCount = cache.rays().size();
    summary->totalStepCount = cache.stepsPool().size();
    summary->totalArrivalsCount = totalArrivals;
    summary->cacheMemoryBytes = cache.memoryFootprintBytes();
    summary->effectiveTraceWorkers = options_.effectiveTraceWorkers();
    summary->effectiveGatherWorkers = options_.effectiveGatherWorkers();
    summary->gatherMode = options_.gatherMode;
    summary->projectionMode = options_.projectionMode;
    summary->projectionCheckpointStride = options_.projectionCheckpointStride;
    summary->sparseCheckpointCount = cache.sparseCheckpointCount();
    summary->sparseCheckpointBytes = cache.sparseCheckpointBytes();
    summary->sparseProjectedPointCount = cache.sparseProjectedPointCount();
    summary->prefixCacheBudgetBytes = options_.prefixCacheBudgetBytes;
    summary->gatherStatistics = records.back().gather;
    summary->preparationStatistics = cache.preparationStatistics();
    const auto [minimumFrequency, maximumFrequency] = std::minmax_element(frequencies.begin(), frequencies.end());
    summary->plannedFrequencyBand = {*minimumFrequency, *maximumFrequency};
    summary->validatedFrequencyBand = options_.validatedFrequencyBand;
    summary->launchFanPlan = fan;
    summary->launchAngleCountPolicy = parsedEnv.simulationCase.launchFan().countPolicy;
    summary->integrator = parsedEnv.simulationCase.integrator();
    summary->exitedDomainRayCount = 0U;
    summary->numericalFailureRayCount = 0U;
    summary->pointLimitRayCount = 0U;
    for (const auto& ray : cache.rays()) {
      switch (ray.terminationReason) {
        case swift_ray::core::RayTerminationReason::ExitedDomain: ++summary->exitedDomainRayCount; break;
        case swift_ray::core::RayTerminationReason::NumericalFailure: ++summary->numericalFailureRayCount; break;
        case swift_ray::core::RayTerminationReason::PointLimit: ++summary->pointLimitRayCount; break;
      }
    }
    summary->cacheBuildSeconds = arrivals ? arrival->cacheBuildSeconds : setupSeconds - prefixSeconds - sparseSeconds;
    summary->preflightSeconds = arrivals ? setupSeconds - prefixSeconds - sparseSeconds - arrival->cacheBuildSeconds : 0.0;
    summary->outputStageSetupSeconds = arrivals ? stageSetupSeconds : 0.0;
    summary->outputSerializationSeconds = arrivals ? serializationSeconds : 0.0;
    summary->prefixComputeSeconds = prefixSeconds;
    summary->sparseComputeSeconds = sparseSeconds;
    summary->gatherSeconds = queryTotal;
  }

  const auto commitStart = Clock::now();
  if (beforeStage) beforeStage(TrajectoryBatchStage::PublishIndex, batchCount);
  generation.commit(indexStage.stage(0), sidecar, inputs);
  const auto tEnd = Clock::now();
  publishSeconds += std::chrono::duration<double>(tEnd - commitStart).count();
  diagLog.emit("session_committed", std::nullopt, elapsed(), [&](std::ostream& os) {
    os << ",\"total_seconds\":" << std::chrono::duration<double>(tEnd - tStart).count()
       << ",\"total_arrivals\":" << totalArrivals;
  });
  if (summary != nullptr) {
    summary->outputPublishSeconds = arrivals ? publishSeconds : 0.0;
    summary->outputWriteSeconds = arrivals ? stageSetupSeconds + serializationSeconds + publishSeconds : writeTotal;
    summary->totalSeconds = std::chrono::duration<double>(tEnd - tStart).count();
  }
  return records;
}

}  // namespace swift_ray::trajectory
