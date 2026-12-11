#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "swift_ray/core/field/legacy_accumulation.hpp"
#include "swift_ray/core/error.hpp"
#include "swift_ray/grid/arrival_writer.hpp"
#include "swift_ray/io/output_publication.hpp"
#include "eigenray_product_solver.hpp"
#include "result_writer.hpp"
#include "swift_ray/grid/application.hpp"
#include "swift_ray/grid/command_line.hpp"
#include "swift_ray/grid/grid_product_paths.hpp"
#include "swift_ray/io/run_configuration.hpp"
#include "swift_ray/grid/eigenray_writer.hpp"
#include "swift_ray/io/environment_parser.hpp"
#include "swift_ray/grid/ray_writer.hpp"
#include "swift_ray/grid/shd_writer.hpp"
#include "swift_ray/grid/arrival_solver.hpp"
#include "swift_ray/grid/eigenray_solver.hpp"
#include "swift_ray/grid/nonreuse_solver.hpp"
#include "swift_ray/grid/ray_trace_product.hpp"
#include "swift_ray/grid/reuse_frequency_parallel_solver.hpp"
#include "swift_ray/grid/reuse_range_parallel_solver.hpp"
#include "swift_ray/grid/reuse_serial_solver.hpp"
#include "swift_ray/grid/single_frequency_solver.hpp"
#include "swift_ray/grid/forward_arrival_pipeline.hpp"
#include "swift_ray/core/launch_policy.hpp"
#include "swift_ray/grid/forward_tl_pipeline.hpp"

namespace swift_ray::grid {
namespace {

using Clock = std::chrono::steady_clock;

void printUsage(std::ostream& stream, bool advanced = false) {
  stream << swift_ray::io::runConfigurationHelp(
      swift_ray::io::RunConfigurationProgram::Grid, advanced);
  if (advanced) stream <<
      "Grid support: R accepts point/line R/X sources with regular layout; ARR/E use G/g/B.\n"
      "R requires a positive env N or --beam-count; auto and unoverridden env N=0 are rejected.\n"
      "Range reuse requires multiple frequencies and a rectilinear receiver grid; TL requires one source, ARR processes each source.\n"
      "Cache verification: R/ARR/E or reuse TL. Influence profiling: Cartesian Cerveny TL.\n";
}

[[nodiscard]] std::string runModeName(swift_ray::core::SimulationRunMode mode) {
  switch (mode) {
    case swift_ray::core::SimulationRunMode::Coherent:
      return "coherent TL (SHD)";
    case swift_ray::core::SimulationRunMode::Incoherent:
      return "incoherent TL (SHD)";
    case swift_ray::core::SimulationRunMode::SemiCoherent:
      return "semi-coherent TL (SHD)";
    case swift_ray::core::SimulationRunMode::RayTrace:
      return "ray trace (RAY)";
    case swift_ray::core::SimulationRunMode::Arrivals:
      return "arrivals (ARR)";
    case swift_ray::core::SimulationRunMode::Eigenray:
      return "eigenray (RAY)";
  }
  throw swift_ray::core::ValidationError("unknown simulation run mode");
}

[[nodiscard]] char fieldComponentToken(swift_ray::core::FieldComponent component) {
  switch (component) {
    case swift_ray::core::FieldComponent::Pressure:
      return 'P';
    case swift_ray::core::FieldComponent::Vertical:
      return 'V';
    case swift_ray::core::FieldComponent::Horizontal:
      return 'H';
  }
  throw swift_ray::core::ValidationError("field component is invalid");
}

[[nodiscard]] std::string_view curvatureModeLabel(
    swift_ray::core::BoundaryCurvatureMode mode) {
  switch (mode) {
    case swift_ray::core::BoundaryCurvatureMode::Double:
      return "Curvature doubling invoked";
    case swift_ray::core::BoundaryCurvatureMode::Standard:
      return "Standard curvature condition";
    case swift_ray::core::BoundaryCurvatureMode::Zero:
      return "Curvature zeroing invoked";
  }
  throw swift_ray::core::ValidationError("boundary curvature mode is invalid");
}

[[nodiscard]] std::string_view beamWidthModeLabel(
    swift_ray::core::BeamWidthMode mode) {
  switch (mode) {
    case swift_ray::core::BeamWidthMode::SpaceFilling:
      return "Space filling beams";
    case swift_ray::core::BeamWidthMode::MinimumWidth:
      return "Minimum width beams";
    case swift_ray::core::BeamWidthMode::Wkb:
      return "WKB beams";
  }
  throw swift_ray::core::ValidationError("beam width mode is invalid");
}

[[nodiscard]] std::string_view attenuationUnitLabel(
    swift_ray::core::AttenuationUnit unit) {
  switch (unit) {
    case swift_ray::core::AttenuationUnit::NepersPerMeter:
      return "nepers/m";
    case swift_ray::core::AttenuationUnit::DecibelsPerMeter:
      return "dB/m";
    case swift_ray::core::AttenuationUnit::DecibelsPerMeterPowerLaw:
      return "dB/m with power law";
    case swift_ray::core::AttenuationUnit::DecibelsPerMeterKilohertz:
      return "dB/mkHz";
    case swift_ray::core::AttenuationUnit::DecibelsPerWavelength:
      return "dB/wavelength";
    case swift_ray::core::AttenuationUnit::QualityFactor:
      return "Q";
    case swift_ray::core::AttenuationUnit::LossParameter:
      return "Loss parameter";
  }
  throw swift_ray::core::ValidationError("attenuation unit is invalid");
}

void validateProductOptions(const swift_ray::io::EnvironmentProductPreFanContext& input,
                            const swift_ray::grid::CommandLineOptions& options) {
  const swift_ray::core::SimulationRunMode mode = input.runMode;
  if (options.rangeProjectionBudgetBytesSpecified &&
      !swift_ray::core::isTransmissionLossMode(mode) &&
      mode != swift_ray::core::SimulationRunMode::Arrivals) {
    throw swift_ray::core::ValidationError(
        "--range-projection-budget-gib is only supported for C/I/S/ARR");
  }
  const bool unsupportedFrequencyReuseTuning =
      options.outputQueueCapacitySpecified;
  if (mode == swift_ray::core::SimulationRunMode::RayTrace) {
    if (input.frequencyCount != 1U) {
      throw swift_ray::core::ValidationError(
          "multi-frequency R products are not supported by the executable");
    }
    if (options.executionMode == swift_ray::grid::ExecutionMode::Reuse) {
      throw swift_ray::core::ValidationError(
          "--execution-mode reuse is not defined for R products");
    }
    if (options.profileInfluence || options.profileFrequencyTasks ||
        unsupportedFrequencyReuseTuning) {
      throw swift_ray::core::ValidationError(
          "profiling and frequency reuse tuning options are only supported for "
          "TL");
    }
    return;
  }
  if (swift_ray::core::isTransmissionLossMode(mode) && options.verifyCache &&
      options.executionMode == swift_ray::grid::ExecutionMode::NonReuse) {
    throw swift_ray::core::ValidationError("--verify-cache requires reuse execution for TL");
  }
  if (swift_ray::core::isTransmissionLossMode(mode) &&
      input.frequencyCount == 1U &&
      options.executionMode == swift_ray::grid::ExecutionMode::Reuse) {
    throw swift_ray::core::ValidationError(
        "--execution-mode reuse requires a multi-frequency TL run");
  }
  if (swift_ray::core::isTransmissionLossMode(mode) &&
      options.executionMode == swift_ray::grid::ExecutionMode::Reuse &&
      options.reuseParallelism == swift_ray::grid::ReuseParallelism::Range) {
    // Range Reuse TL covers all TL run modes (coherent, incoherent,
    // semi-coherent) for Cerveny and geometric hat beams in both coordinate
    // systems, and for Cartesian geometric Gaussian beams.
    if (input.beamFamily !=
            swift_ray::core::BeamFamily::CervenyGaussian &&
        input.beamFamily !=
            swift_ray::core::BeamFamily::GeometricHat &&
        input.beamFamily !=
            swift_ray::core::BeamFamily::GeometricGaussian) {
      throw swift_ray::core::ValidationError(
          "--reuse-parallelism range requires Cerveny Gaussian, geometric hat, "
          "or geometric Gaussian TL");
    }
    if (input.sourceCount != 1U) {
      throw swift_ray::core::ValidationError(
          "--reuse-parallelism range requires a single source");
    }
    if (input.receivers.isIrregular()) {
      throw swift_ray::core::ValidationError(
          "--reuse-parallelism range requires a rectilinear receiver grid");
    }
  }
  if (swift_ray::core::isTransmissionLossMode(mode) && options.profileInfluence &&
      (input.beamFamily !=
           swift_ray::core::BeamFamily::CervenyGaussian ||
       input.cervenyCoordinateSystem !=
           swift_ray::core::CervenyCoordinateSystem::Cartesian)) {
    throw swift_ray::core::ValidationError(
        "--profile-influence is currently defined only for Cartesian "
        "Cerveny TL");
  }
  if (mode == swift_ray::core::SimulationRunMode::Arrivals) {
    if (options.profileInfluence || options.profileFrequencyTasks) {
      throw swift_ray::core::ValidationError(
          "Influence and frequency-task profiling are not supported for arrival products");
    }
    if (options.executionMode == swift_ray::grid::ExecutionMode::Reuse &&
        options.reuseParallelism == swift_ray::grid::ReuseParallelism::Range) {
      if (input.frequencyCount < 2U) {
        throw swift_ray::core::ValidationError(
            "--reuse-parallelism range requires a multi-frequency arrival run");
      }
      if (input.beamFamily !=
              swift_ray::core::BeamFamily::GeometricHat &&
          input.beamFamily !=
              swift_ray::core::BeamFamily::GeometricGaussian) {
        throw swift_ray::core::ValidationError(
            "--reuse-parallelism range arrivals require geometric hat or "
            "geometric Gaussian beams");
      }
      if (input.receivers.isIrregular()) {
        throw swift_ray::core::ValidationError(
            "--reuse-parallelism range arrivals require a rectilinear receiver "
            "grid");
      }
    }
  }
  if (mode == swift_ray::core::SimulationRunMode::Eigenray) {
    if (options.profileInfluence || options.profileFrequencyTasks ||
        unsupportedFrequencyReuseTuning) {
      throw swift_ray::core::ValidationError(
          "Influence profiling and frequency reuse tuning options are not "
          "supported for eigenray products");
    }
    if (options.executionMode == swift_ray::grid::ExecutionMode::Reuse &&
        options.reuseParallelism == swift_ray::grid::ReuseParallelism::Range) {
      throw swift_ray::core::ValidationError(
          "--reuse-parallelism range is not defined for eigenray products");
    }
  }
}

void printVersion(std::ostream& stream) {
  stream << "swift_ray_grid " << SWIFT_RAY_VERSION << '\n';
}

void writeBoundarySummary(std::ostream& stream,
                          const swift_ray::core::BoundaryModel& boundary,
                          std::string_view name) {
  switch (boundary.kind()) {
    case swift_ray::core::BoundaryKind::Vacuum:
      stream << "VACUUM " << name << '\n';
      break;
    case swift_ray::core::BoundaryKind::Rigid:
      stream << "Perfectly RIGID " << name << '\n';
      break;
    case swift_ray::core::BoundaryKind::AcousticHalfSpace:
      stream << "ACOUSTO-ELASTIC half-space " << name << '\n';
      break;
    case swift_ray::core::BoundaryKind::GrainSizeHalfSpace:
      stream << "Grain size to define half-space " << name << '\n'
             << "Grain size = " << boundary.grainSizeMaterial()->meanGrainSize
             << '\n';
      break;
    case swift_ray::core::BoundaryKind::TabulatedReflection:
      stream << "FILE used for reflection loss\n"
             << "Using tabulated " << name << " reflection coef.\n"
             << "Number of points in " << name << " reflection coefficient = "
             << boundary.reflectionTable()->size() << '\n';
      break;
  }
  if (!boundary.geometry().isFlat()) {
    if (boundary.geometry().interpolationKind() ==
        swift_ray::core::BoundaryInterpolationKind::Curvilinear) {
      stream << "Curvilinear Interpolation\n";
    } else {
      stream << "Piecewise linear interpolation\n";
    }
    if (boundary.hasRangeDependentMaterials()) {
      stream << "Long format (bathymetry and geoacoustics)\n";
    }
  }
}

void writeConfigurationSummary(std::ostream& stream,
                               const swift_ray::io::ParsedEnvironment& parsed) {
  const swift_ray::core::SimulationCase& simulation = parsed.simulationCase;
  const swift_ray::core::Environment& environment = simulation.environment();
  stream << "SWIFT_RAY\n"
         << "program version = " << SWIFT_RAY_VERSION << "\n\n"
         << parsed.title << '\n';
  if (simulation.frequencies().size() == 1U) {
    stream << "frequency = " << simulation.frequencies().values().front()
           << " Hz\n";
  } else {
    stream << "frequency count = " << simulation.frequencies().size() << '\n'
           << "frequencies Hz =";
    for (const double frequency : simulation.frequencies().values()) {
      stream << ' ' << frequency;
    }
    stream << '\n';
  }
  stream << "design frequency = " << simulation.frequencies().designFrequency()
         << " Hz\n"
         << "run mode = " << runModeName(simulation.runMode()) << '\n'
         << "beam family = ";
  switch (simulation.beamFamily()) {
    case swift_ray::core::BeamFamily::CervenyGaussian:
      stream << "Cerveny Gaussian\n";
      break;
    case swift_ray::core::BeamFamily::GeometricHat:
      stream << "geometric hat\n";
      break;
    case swift_ray::core::BeamFamily::GeometricGaussian:
      stream << "geometric Gaussian\n";
      break;
  }
  stream << "source beam pattern = "
         << (simulation.sourceBeamPattern().isDirectional() ? "directional"
                                                            : "omnidirectional")
         << '\n';
  if (simulation.beamFamily() == swift_ray::core::BeamFamily::CervenyGaussian ||
      !swift_ray::core::isTransmissionLossMode(simulation.runMode())) {
    stream << (simulation.cervenyCoordinateSystem() ==
                       swift_ray::core::CervenyCoordinateSystem::RayCentered
                   ? "Ray centered beams\n"
                   : "Cartesian beams\n");
  }
  if (simulation.beamFamily() == swift_ray::core::BeamFamily::CervenyGaussian &&
      swift_ray::core::isTransmissionLossMode(simulation.runMode())) {
    stream << "Component = " << fieldComponentToken(simulation.fieldComponent())
           << '\n'
           << beamWidthModeLabel(simulation.beamWidthMode()) << '\n';
  }
  if (simulation.beamFamily() == swift_ray::core::BeamFamily::CervenyGaussian ||
      simulation.traceCurvatureMode() != swift_ray::core::BoundaryCurvatureMode::Standard) {
    stream << curvatureModeLabel(simulation.traceCurvatureMode()) << '\n';
  }
  switch (simulation.runMode()) {
    case swift_ray::core::SimulationRunMode::Coherent:
      stream << "Coherent TL calculation\n";
      break;
    case swift_ray::core::SimulationRunMode::Incoherent:
      stream << "Incoherent TL calculation\n";
      break;
    case swift_ray::core::SimulationRunMode::SemiCoherent:
      stream << "Semi-coherent TL calculation\n";
      break;
    case swift_ray::core::SimulationRunMode::RayTrace:
      stream << "Ray trace run\n";
      break;
    case swift_ray::core::SimulationRunMode::Arrivals:
      stream << "Arrivals calculation\n";
      break;
    case swift_ray::core::SimulationRunMode::Eigenray:
      stream << "Eigenray trace run\n";
      break;
  }
  switch (simulation.beamFamily()) {
    case swift_ray::core::BeamFamily::CervenyGaussian:
      if (simulation.cervenyCoordinateSystem() ==
          swift_ray::core::CervenyCoordinateSystem::RayCentered) {
        stream << "Cerveny beams in ray-centered coordinates\n";
      } else {
        stream << "Cerveny beams in Cartesian coordinates\n";
      }
      break;
    case swift_ray::core::BeamFamily::GeometricHat:
      stream << (simulation.cervenyCoordinateSystem() ==
                         swift_ray::core::CervenyCoordinateSystem::RayCentered
                     ? "Geometric hat beams in ray-centered coordinates\n"
                     : "Geometric hat beams in Cartesian coordinates\n")
             << "Geometric hat beams\n";
      break;
    case swift_ray::core::BeamFamily::GeometricGaussian:
      stream << "Geometric gaussian beams in Cartesian coordinates\n"
             << "Geometric Gaussian beams\n";
      break;
  }
  if (simulation.sourceBeamPattern().isDirectional()) {
    stream << "Using source beam pattern file\n"
           << "Number of source beam pattern points = "
           << simulation.sourceBeamPattern().size() << '\n';
  }
  if (simulation.sourceGeometry() == swift_ray::core::SourceGeometry::Line) {
    stream << "Line source (Cartesian coordinates)\n";
  } else {
    stream << "Point source (cylindrical coordinates)\n";
  }
  if (simulation.receivers().isIrregular()) {
    stream << "Irregular grid: paired receiver ranges and depths\n";
  } else {
    stream << "Rectilinear receiver grid\n";
  }
  writeBoundarySummary(stream, environment.seaSurface(), "top");
  stream
      << "Attenuation units: "
      << attenuationUnitLabel(
             environment.soundSpeedProfile().points().front().attenuation.unit)
      << '\n';
  if (environment.soundSpeedProfile().interpolationKind() ==
      swift_ray::core::SspInterpolationKind::Quadrilateral) {
    stream << "Using range-dependent sound speed\n"
           << "Number of SSP ranges = "
           << environment.soundSpeedProfile().quadrilateralGrid()->rangeCount
           << '\n';
  }
  writeBoundarySummary(stream, environment.seabed(), "bottom");
  const swift_ray::core::VolumeAttenuation& volumeAttenuation =
      environment.volumeAttenuation();
  switch (volumeAttenuation.model) {
    case swift_ray::core::VolumeAttenuationModel::None:
      break;
    case swift_ray::core::VolumeAttenuationModel::Thorp:
      stream << "THORP volume attenuation added\n";
      break;
    case swift_ray::core::VolumeAttenuationModel::FrancoisGarrison:
      stream << "Francois-Garrison volume attenuation added\n";
      break;
    case swift_ray::core::VolumeAttenuationModel::Biological: {
      stream << "Biological attenaution\n";
      const auto& layers =
          *std::get<swift_ray::core::SharedBiologicalAttenuationLayers>(
              volumeAttenuation.parameters);
      stream << "Number of Bio Layers = " << layers.size() << '\n';
      break;
    }
  }
  stream << "launch angle arithmetic = "
         << (simulation.launchFan().angleArithmetic == swift_ray::core::LaunchAngleArithmetic::ReferenceDegreeSubtab ? "reference" : "fma") << '\n'
         << "launch angle count policy = "
         << (simulation.launchFan().countPolicy == swift_ray::core::LaunchAngleCountPolicy::Automatic ? "auto" : "input") << '\n'
         << "requested launch angles = " << simulation.launchFan().explicitLaunchAngleCount.value_or(0) << '\n';
  stream << "effective launch angles radians =";
  for (const auto angle : simulation.launchFanPlan().launchAngles) stream << ' ' << angle;
  stream << '\n';
  stream << "launch angles = " << simulation.launchFanPlan().launchAngleCount
         << '\n'
         << "phase criterion angles = "
         << simulation.launchFanPlan().phaseCriterionCount << '\n'
         << "depth criterion angles = "
         << simulation.launchFanPlan().depthCriterionCount << '\n'
         << "sufficiency check angles = "
         << simulation.launchFanPlan().minimumRecommendedAngleCount << '\n';
  if (simulation.sourceCount() > 1U) {
    // Multi-source runs list every source depth in ascending order (the
    // model sorts sources by depth), matching the BELLHOP PRT summary.
    stream << "source depths = " << simulation.sourceCount() << '\n';
    for (const swift_ray::core::Source& source : simulation.sources()) {
      stream << "source depth = " << source.depth << '\n';
    }
  }
  stream << "receiver depths = " << simulation.receivers().depthCount() << '\n'
         << "receiver ranges = " << simulation.receivers().rangeCount() << '\n'
         << "step length = " << simulation.integrator().stepLength << " m\n"
         << "range limit = " << simulation.integrator().rangeLimit << " m\n"
         << "depth limit = " << simulation.integrator().depthLimit << " m\n\n";
}

void writeInfluenceStatistics(
    std::ostream& stream,
    const swift_ray::core::CartesianCervenyStatistics& statistics) {
  stream
      << "Influence ray accumulations = " << statistics.rayAccumulations << '\n'
      << "Influence validated ray points = " << statistics.validatedRayPoints
      << '\n'
      << "Influence validated workspace values = "
      << statistics.validatedWorkspaceValues << '\n'
      << "Influence active ray points = " << statistics.activeRayPoints << '\n'
      << "Influence segment candidates = " << statistics.segmentCandidates
      << '\n'
      << "Influence eligible segments = " << statistics.eligibleSegments << '\n'
      << "Influence receiver range evaluations = "
      << statistics.receiverRangeEvaluations << '\n'
      << "Influence receiver depth evaluations = "
      << statistics.receiverDepthEvaluations << '\n'
      << "Influence image evaluations = " << statistics.imageEvaluations << '\n'
      << "Influence window rejections = " << statistics.windowRejections << '\n'
      << "Influence taper rejections = " << statistics.taperRejections << '\n'
      << "Influence nonzero image contributions = "
      << statistics.nonzeroImageContributions << '\n'
      << "Influence geometry segment evaluations = "
      << statistics.geometrySegmentEvaluations << '\n'
      << "Influence geometry range evaluations = "
      << statistics.geometryRangeEvaluations << '\n'
      << "Influence geometry depth evaluations = "
      << statistics.geometryDepthEvaluations << '\n'
      << "Influence geometry image geometry evaluations = "
      << statistics.geometryImageGeometryEvaluations << '\n'
      << "Influence frequency range kernel evaluations = "
      << statistics.frequencyRangeKernelEvaluations << '\n'
      << "Influence frequency image kernel evaluations = "
      << statistics.frequencyImageKernelEvaluations << '\n'
      << "Influence validation seconds = " << statistics.validationSeconds
      << '\n'
      << "Influence precompute seconds = " << statistics.precomputeSeconds
      << '\n'
      << "Influence hot loop seconds = " << statistics.hotLoopSeconds << '\n';
}

void writeFrequencyTaskTimings(
    std::ostream& stream, const swift_ray::core::FrequencyGrid& frequencies,
    const std::vector<swift_ray::grid::SingleFrequencyTimings>& timings) {
  if (timings.size() != frequencies.size()) {
    throw swift_ray::core::ValidationError(
        "frequency-task timing count must match frequency count");
  }
  stream << "frequency task count = " << timings.size() << '\n';
  for (std::size_t index = 0U; index < timings.size(); ++index) {
    const swift_ray::grid::SingleFrequencyTimings& timing = timings[index];
    const double totalSeconds =
        timing.projectSeconds + timing.influenceSeconds + timing.scaleSeconds;
    stream << "frequency task " << index
           << " frequency Hz = " << frequencies.values()[index] << '\n'
           << "frequency task " << index
           << " Project seconds = " << timing.projectSeconds << '\n'
           << "frequency task " << index
           << " Influence seconds = " << timing.influenceSeconds << '\n'
           << "frequency task " << index
           << " Scale seconds = " << timing.scaleSeconds << '\n'
           << "frequency task " << index << " total seconds = " << totalSeconds
           << '\n';
  }
}

void writeProductExecutionMode(std::ostream& stream,
                               swift_ray::grid::ExecutionMode mode,
                               swift_ray::grid::ReuseParallelism reuseParallelism,
                               std::size_t frequencyCount,
                               std::size_t sourceCount = 1U,
                               std::optional<std::size_t> tracePasses = std::nullopt) {
  switch (mode) {
    case swift_ray::grid::ExecutionMode::NonReuse:
      // Single-frequency non-reuse keeps the historical line wording.
      stream << (frequencyCount == 1U
                     ? "execution mode = single-frequency non-reuse\n"
                     : "execution mode = broadband nonreuse\n");
      break;
    case swift_ray::grid::ExecutionMode::Reuse:
      // Single-frequency reuse keeps the historical first-line wording, so
      // single-frequency ARR/E runs are not misdescribed as broadband; the
      // reuse-mode line is emitted in both cases.
      stream << (frequencyCount == 1U
                     ? "execution mode = single-frequency reuse\n"
                     : "execution mode = broadband reuse\n");
      switch (reuseParallelism) {
        case swift_ray::grid::ReuseParallelism::Serial:
          stream << "reuse parallelism = serial\n";
          break;
        case swift_ray::grid::ReuseParallelism::Frequency:
          stream << "reuse parallelism = frequency\n";
          break;
        case swift_ray::grid::ReuseParallelism::Range:
          stream << "reuse parallelism = range\n";
          break;
      }
      break;
  }
  // Trace passes count per-source fan traces (non-reuse = Nfreq x NSz, reuse
  // routes = NSz). Eigenray geometry is searched once regardless of mode.
  stream << "Trace passes = "
         << tracePasses.value_or(mode == swift_ray::grid::ExecutionMode::NonReuse
                                     ? frequencyCount * sourceCount
                                     : sourceCount)
         << '\n';
}

void writePerSourceCacheFingerprints(
    std::ostream& stream, const std::vector<std::uint64_t>& fingerprintsBefore,
    const std::vector<std::uint64_t>& fingerprintsAfter,
    std::string_view label) {
  // Multi-source runs list one fingerprint pair per source; single-source
  // output stays byte-identical (no extra lines).
  if (fingerprintsBefore.size() <= 1U) {
    return;
  }
  for (std::size_t sourceIndex = 0U; sourceIndex < fingerprintsBefore.size();
       ++sourceIndex) {
    stream << "source index " << sourceIndex << ' ' << label
           << " before = " << fingerprintsBefore[sourceIndex] << '\n'
           << "source index " << sourceIndex << ' ' << label
           << " after = " << fingerprintsAfter[sourceIndex] << '\n';
  }
}

// Trace-worker PRT lines, emitted only when --trace-workers is specified.
// Non-reuse products re-trace per frequency, so their groups are labeled with
// frequency and source indices; other products report one group per source.
void writeTraceWorkerCounts(std::ostream& stream,
                            std::size_t requestedTraceWorkerCount,
                            std::size_t effectiveTraceWorkerCount) {
  stream << "requested trace worker count = " << requestedTraceWorkerCount
         << '\n'
         << "effective trace worker count = " << effectiveTraceWorkerCount
         << '\n';
}

void writeTraceWorkerSeconds(
    std::ostream& stream,
    const std::vector<std::vector<double>>& traceWorkerSeconds,
    std::size_t sourceCount, bool frequencyTaskGroups) {
  for (std::size_t group = 0U; group < traceWorkerSeconds.size(); ++group) {
    const std::vector<double>& workerSeconds = traceWorkerSeconds[group];
    const std::size_t frequencyTask =
        frequencyTaskGroups && sourceCount > 0U ? group / sourceCount : 0U;
    const std::size_t sourceIndex =
        frequencyTaskGroups && sourceCount > 0U ? group % sourceCount : group;
    for (std::size_t workerIndex = 0U; workerIndex < workerSeconds.size();
         ++workerIndex) {
      if (frequencyTaskGroups) {
        stream << "frequency task " << frequencyTask << " source "
               << sourceIndex << " trace worker " << workerIndex
               << " seconds = " << workerSeconds[workerIndex] << '\n';
      } else {
        stream << "source " << sourceIndex << " trace worker " << workerIndex
               << " seconds = " << workerSeconds[workerIndex] << '\n';
      }
    }
  }
}

// Common run summary of every Grid product and execution route. Each route
// fills what it measured; the PRT keys, their order and the shared HDF5
// diagnostics are the same everywhere.
struct GridRunSummary {
  std::size_t frequencyCount{};
  std::size_t sourceCount{};
  std::size_t rayCount{};
  std::size_t rayPointCount{};
  // All frozen caches resident together (TL reuse, R).
  std::optional<std::size_t> rayCacheBytes;
  // Largest cache held at one time (one source, or one non-reuse frequency).
  std::optional<std::size_t> peakRayCacheBytes;
  std::optional<std::size_t> residentRayCacheBytes;
  std::size_t preparedSspCount{};
  double preparedSspSeconds{};
  double traceSeconds{};
  std::optional<double> projectSeconds;
  std::optional<double> influenceSeconds;
  std::optional<double> scaleSeconds;
  // Wall time of the solver call, including delivery to the writers.
  double solverWallSeconds{};
  // Time spent inside product writers (all selected formats).
  double writerSeconds{};
  bool fingerprintVerified{};
  std::vector<std::uint64_t> fingerprintsBefore;
  std::vector<std::uint64_t> fingerprintsAfter;
  std::size_t requestedTraceWorkers{1U};
  std::size_t effectiveTraceWorkers{1U};
  std::vector<std::vector<double>> traceWorkerSeconds;
  bool traceGroupsPerFrequencyTask{};
};

template <typename Writer>
void writeRunSummary(std::ostream& stream, Writer& writer,
                     const GridRunSummary& summary, bool traceWorkersSpecified) {
  stream << "frequency count = " << summary.frequencyCount << '\n'
         << "source count = " << summary.sourceCount << '\n'
         << "ray count = " << summary.rayCount << '\n'
         << "ray point count = " << summary.rayPointCount << '\n';
  if (summary.rayCacheBytes) stream << "ray cache bytes = " << *summary.rayCacheBytes << '\n';
  if (summary.peakRayCacheBytes)
    stream << "peak ray cache bytes = " << *summary.peakRayCacheBytes << '\n';
  if (summary.residentRayCacheBytes)
    stream << "resident ray cache capacity bytes = " << *summary.residentRayCacheBytes << '\n';
  if (summary.preparedSspCount != 0U)
    stream << "prepared SSP count = " << summary.preparedSspCount << '\n'
           << "SSP preparation seconds = " << summary.preparedSspSeconds << '\n';
  stream << "Trace seconds = " << summary.traceSeconds << '\n';
  if (summary.projectSeconds) stream << "Project seconds = " << *summary.projectSeconds << '\n';
  if (summary.influenceSeconds)
    stream << "Influence seconds = " << *summary.influenceSeconds << '\n';
  if (summary.scaleSeconds) stream << "Scale seconds = " << *summary.scaleSeconds << '\n';
  stream << "Solver wall seconds = " << summary.solverWallSeconds << '\n'
         << "writer seconds = " << summary.writerSeconds << '\n';
  if (summary.fingerprintVerified && !summary.fingerprintsBefore.empty()) {
    stream << "cache fingerprint verification = enabled\n"
           << "solver cache fingerprint before = " << summary.fingerprintsBefore.front() << '\n'
           << "solver cache fingerprint after = " << summary.fingerprintsAfter.front() << '\n';
    writePerSourceCacheFingerprints(stream, summary.fingerprintsBefore,
                                    summary.fingerprintsAfter, "solver cache fingerprint");
  } else {
    stream << "cache fingerprint verification = disabled\n";
  }
  if (traceWorkersSpecified) {
    writeTraceWorkerCounts(stream, summary.requestedTraceWorkers,
                           summary.effectiveTraceWorkers);
    writeTraceWorkerSeconds(stream, summary.traceWorkerSeconds, summary.sourceCount,
                            summary.traceGroupsPerFrequencyTask);
  }
  writer.diagnostic("requested_trace_workers", static_cast<double>(summary.requestedTraceWorkers));
  writer.diagnostic("effective_trace_workers", static_cast<double>(summary.effectiveTraceWorkers));
  writer.diagnostic("ray_count", static_cast<double>(summary.rayCount));
  if (summary.rayCacheBytes)
    writer.diagnostic("ray_cache_bytes", static_cast<double>(*summary.rayCacheBytes));
  if (summary.peakRayCacheBytes)
    writer.diagnostic("peak_ray_cache_bytes", static_cast<double>(*summary.peakRayCacheBytes));
  if (summary.residentRayCacheBytes)
    writer.diagnostic("resident_ray_cache_capacity_bytes", *summary.residentRayCacheBytes);
  if (summary.preparedSspCount != 0U) {
    writer.diagnostic("prepared_ssp_count", summary.preparedSspCount);
    writer.diagnostic("prepared_ssp_seconds", summary.preparedSspSeconds);
  }
}

// Frequency reuse, TL and ARR alike (one effective worker delegates to serial:
// queue capacity and peak are then 0).
template <typename Writer>
void writeFrequencyWorkers(std::ostream& stream, Writer& writer, std::size_t requested,
                           std::size_t effective, std::size_t queueCapacity,
                           std::size_t peakQueued) {
  stream << "requested reuse worker count = " << requested << '\n'
         << "effective reuse worker count = " << effective << '\n'
         << "output queue capacity = " << queueCapacity << '\n'
         << "peak queued results = " << peakQueued << '\n';
  writer.diagnostic("requested_frequency_workers", static_cast<double>(requested));
  writer.diagnostic("effective_frequency_workers", static_cast<double>(effective));
  writer.diagnostic("output_queue_capacity", static_cast<double>(queueCapacity));
  writer.diagnostic("peak_queued_results", static_cast<double>(peakQueued));
}

template <typename Writer>
void writeRangeWorkers(std::ostream& stream, Writer& writer, std::size_t requested,
                       std::size_t effective) {
  stream << "requested reuse worker count = " << requested << '\n'
         << "effective reuse worker count = " << effective << '\n';
  writer.diagnostic("requested_range_workers", static_cast<double>(requested));
  writer.diagnostic("effective_range_workers", static_cast<double>(effective));
}

template <typename Writer, typename Phases>
void writeRangeWorkerSetup(std::ostream& stream, Writer& writer, const Phases& phases) {
  stream << "Range worker launch seconds = " << phases.rangeWorkerLaunchSeconds << '\n'
         << "Range kernel setup worker seconds = " << phases.rangeKernelSetupSeconds << '\n';
  stream << "Range shared beam ray preparations = " << phases.rangePreparedBeamRays << '\n'
         << "Range shared beam peak capacity bytes = " << phases.rangePeakSharedBeamBytes << '\n'
         << "Range shared beam preparation seconds = " << phases.rangeSharedBeamPreparationSeconds << '\n';
  writer.diagnostic("range_worker_launch_seconds", phases.rangeWorkerLaunchSeconds);
  writer.diagnostic("range_kernel_setup_worker_seconds", phases.rangeKernelSetupSeconds);
  writer.diagnostic("range_shared_beam_ray_preparations", phases.rangePreparedBeamRays);
  writer.diagnostic("range_shared_beam_peak_capacity_bytes", phases.rangePeakSharedBeamBytes);
  writer.diagnostic("range_shared_beam_preparation_seconds", phases.rangeSharedBeamPreparationSeconds);
}

template <typename Writer>
void writeRangeProjection(std::ostream& stream, Writer& writer,
                          const swift_ray::grid::RangeProjectionStatistics& projection,
                          const std::string& suffix) {
  const auto report = [&](const char* title, const std::string& name, std::size_t value) {
    stream << title << " = " << value << '\n';
    writer.diagnostic(name + suffix, static_cast<double>(value));
  };
  report("Range projection budget bytes", "range_projection_budget_bytes",
         projection.projectionBudgetBytes);
  report("Range projection buffer peak bytes", "range_projection_buffer_peak_bytes",
         projection.projectionBufferPeakBytes);
  report("Range projection bytes per frequency", "range_projection_bytes_per_frequency",
         projection.projectionBytesPerFrequency);
  report("Range projection batch frequency capacity", "range_projection_batch_frequency_capacity",
         projection.projectionBatchFrequencyCapacity);
  report("Range projection batch count", "range_projection_batch_count",
         projection.projectionBatchCount);
  report("Range projected ray-frequency pairs", "range_projected_ray_frequency_pairs",
         projection.projectedRayFrequencyPairs);
  stream << "Range projection batch frequency counts =";
  for (const auto count : projection.projectionBatchFrequencyCounts) stream << ' ' << count;
  stream << '\n';
}

double secondsSince(Clock::time_point begin) {
  return std::chrono::duration<double>(Clock::now() - begin).count();
}

}  // namespace

int runGridApplication(int argumentCount, char* arguments[]) {
  std::vector<std::string_view> argumentViews;
  argumentViews.reserve(
      argumentCount > 0 ? static_cast<std::size_t>(argumentCount - 1) : 0U);
  for (int index = 1; index < argumentCount; ++index) {
    argumentViews.emplace_back(arguments[index]);
  }

  swift_ray::grid::CommandLineOptions options;
  swift_ray::io::ResolvedRunConfiguration configuration;
  try {
    configuration = swift_ray::io::resolveRunConfiguration(
        argumentViews, swift_ray::io::RunConfigurationProgram::Grid);
    options = swift_ray::grid::makeCommandLineOptions(configuration);
    std::ostringstream originalCommand;
    for (int index = 0; index < argumentCount; ++index) {
      if (index) originalCommand << ' ';
      originalCommand << std::quoted(arguments[index]);
    }
    options.configurationMetadata["original_command_line"] = originalCommand.str();
  } catch (const std::exception& error) {
    printUsage(std::cerr);
    std::cerr << "swift_ray_grid: " << error.what() << '\n';
    return 2;
  }
  if (options.showHelp) {
    printUsage(std::cout, options.showAdvancedHelp);
    return 0;
  }
  if (options.showVersion) {
    printVersion(std::cout);
    return 0;
  }

  // Chosen once before any worker thread exists (process-wide policy).
  swift_ray::core::setBinary32Accumulation(options.binary32Accumulation);
  options.configurationMetadata["accumulation"] =
      options.binary32Accumulation ? "binary32" : "binary64";

  const std::string& fileRoot = options.fileRoot;
  const std::filesystem::path environmentPath(fileRoot + ".env");
  const std::filesystem::path printPath(*options.outputPath + ".prt");
  std::ofstream printLog;
  try {
    auto parsed = swift_ray::io::EnvironmentParser::parseFile(environmentPath,
        options.frequencyOverrideHz, options.launchAngleCountPolicy, options.launchAngleArithmetic,
        options.beamCount, {}, swift_ray::core::SimulationValidationScope::Grid,
        [&](const swift_ray::io::EnvironmentProductPreFanContext& input) {
          validateProductOptions(input, options);
          if (options.canonicalWkbSourcePhase) {
            swift_ray::core::GeometrySspEvaluator ssp(input.environment.soundSpeedProfile());
            for (const auto depth : input.sourceDepthsMeters) {
              const auto sample = ssp.evaluate(swift_ray::core::Vec2{0.0, depth}, 0U);
              if (sample.soundSpeedGradient.depth != 0.0)
                throw swift_ray::core::ValidationError("canonical WKB phase currently requires zero source depth gradient");
            }
          }
        }, swift_ray::io::environmentAcousticOverrides(configuration));
    const auto outputs = swift_ray::grid::gridProductPaths(options,
        parsed.simulationCase.runMode(), parsed.simulationCase.frequencies().values());
    auto protectedInputs = swift_ray::io::environmentInputs(environmentPath);
    protectedInputs.insert(protectedInputs.end(), configuration.protectedInputs.begin(), configuration.protectedInputs.end());
    swift_ray::io::OutputPublication publication(outputs, protectedInputs);
    printLog.open(publication.stage(0), std::ios::out | std::ios::trunc);
    if (!printLog) throw swift_ray::core::SwiftRayError("unable to open staged print output");
    printLog << std::setprecision(17);
    GridResultWriter resultWriter(parsed, options, publication, argumentViews);
    const bool hdf5 = resultWriter.isHdf5();
    const bool origin = resultWriter.isOrigin();
    writeConfigurationSummary(printLog, parsed);
    for (std::size_t i = 1U; i < outputs.size(); ++i)
      printLog << "planned product = " << outputs[i] << '\n';
    for (const auto& [key, value] : configuration.provenance)
      printLog << key << " = " << value << '\n';
    swift_ray::core::CartesianCervenySettings influenceSettings =
        parsed.beam.influence;
    influenceSettings.collectStatistics = options.profileInfluence;
    printLog << "cerveny-wkb-source-phase = " << (options.canonicalWkbSourcePhase ? "canonical" : "legacy") << '\n'
             << "cerveny-ray-centered-image-normals = " << (influenceSettings.fixedImageNormals ? "fixed" : "legacy") << '\n';
    // Shared trace-worker settings across all products; the default of 1 keeps
    // the serial fast path and byte-identical output.
    const swift_ray::core::RayFanTraceSettings traceSettings{
        .workerCount = options.traceWorkerCount};

    const Clock::time_point solveBegin = Clock::now();
    const swift_ray::core::SimulationRunMode runMode =
        parsed.simulationCase.runMode();
    GridRunSummary summary;
    summary.frequencyCount = parsed.simulationCase.frequencies().size();
    summary.sourceCount = parsed.simulationCase.sourceCount();
    // Every route reports each delivered frequency product the same way.
    const auto writeFrequencyProductLine = [&](std::size_t frequencyIndex) {
      printLog << "frequency product index = " << frequencyIndex << " frequency Hz = "
               << parsed.simulationCase.frequencies().values().at(frequencyIndex) << '\n';
    };
    const bool reuseRoute =
        options.executionMode == swift_ray::grid::ExecutionMode::Reuse;
    const bool frequencyRoute =
        reuseRoute && options.reuseParallelism == swift_ray::grid::ReuseParallelism::Frequency;
    const bool rangeRoute =
        reuseRoute && options.reuseParallelism == swift_ray::grid::ReuseParallelism::Range;
    if (runMode == swift_ray::core::SimulationRunMode::RayTrace) {
      const double frequency =
          parsed.simulationCase.frequencies().values().front();
      const Clock::time_point solverBegin = Clock::now();
      // One frozen per-source cache per SimulationCase::sources() entry; the
      // R product carries every source's fan in depth-ascending order.
      const std::vector<swift_ray::core::RayFanTraceResult> sourceTraces =
          swift_ray::grid::traceRayProducts(parsed.simulationCase, traceSettings);
      std::vector<std::uint64_t> fingerprintsBefore;
      fingerprintsBefore.reserve(sourceTraces.size());
      std::size_t rayCacheBytes = 0U;
      for (const swift_ray::core::RayFanTraceResult& trace : sourceTraces) {
        // Fingerprints walk the whole ray cache: only for --verify-cache.
        if (options.verifyCache) {
          fingerprintsBefore.push_back(trace.cache.contentFingerprint());
        }
        summary.rayCount += trace.cache.size();
        summary.rayPointCount += trace.totalRayPointCount;
        summary.traceSeconds += trace.traceSeconds;
        rayCacheBytes += trace.cache.memoryFootprintBytes();
        summary.traceWorkerSeconds.push_back(trace.workerSeconds);
      }
      const Clock::time_point writeBegin = Clock::now();
      std::unique_ptr<swift_ray::grid::RayWriter> writer;
      if (origin) writer = std::make_unique<swift_ray::grid::RayWriter>(publication.stage(resultWriter.originStage()), parsed.title, parsed.simulationCase, frequency);
      // One fan block per source in SimulationCase::sources() order (depth
      // ascending) with the `1 1 NSz` ray-file header (BELLHOP WriteRay).
      for (std::size_t sourceIndex = 0U; sourceIndex < sourceTraces.size();
           ++sourceIndex) {
        resultWriter.writeRays(sourceIndex,0,sourceTraces[sourceIndex].cache);
        if (writer) writer->appendSource(sourceIndex, sourceTraces[sourceIndex].cache);
      }
      if (writer) writer->finalize();
      summary.writerSeconds = secondsSince(writeBegin);
      std::vector<std::uint64_t> fingerprintsAfter;
      fingerprintsAfter.reserve(sourceTraces.size());
      if (options.verifyCache) {
        for (const swift_ray::core::RayFanTraceResult& trace : sourceTraces) {
          fingerprintsAfter.push_back(trace.cache.contentFingerprint());
        }
      }
      if (options.verifyCache && fingerprintsAfter != fingerprintsBefore) {
        throw swift_ray::core::ValidationError(
            "R product modified the frozen ray cache");
      }
      summary.solverWallSeconds = secondsSince(solverBegin);
      summary.rayCacheBytes = rayCacheBytes;
      summary.residentRayCacheBytes = rayCacheBytes;
      summary.fingerprintVerified = options.verifyCache;
      summary.fingerprintsBefore = std::move(fingerprintsBefore);
      summary.fingerprintsAfter = std::move(fingerprintsAfter);
      summary.requestedTraceWorkers = sourceTraces.front().requestedWorkerCount;
      summary.effectiveTraceWorkers = sourceTraces.front().effectiveWorkerCount;
      writeFrequencyProductLine(0U);
      // R products have no execution route: one trace per source.
      printLog << "Trace passes = " << sourceTraces.size() << '\n';
      writeRunSummary(printLog, resultWriter, summary, options.traceWorkerCountSpecified);
    } else if (runMode == swift_ray::core::SimulationRunMode::Arrivals) {
      double writerSeconds = 0.0;
      const auto consumer =
          [&](std::size_t frequencyIndex,
              const std::vector<swift_ray::core::RayPathCache>& caches,
              const std::vector<swift_ray::core::ArrivalWorkspace>& workspaces) {
            std::vector<std::uint64_t> before;
            before.reserve(caches.size());
            // Fingerprints walk the whole ray cache: compute them only when
            // --verify-cache will compare and print them.
            if (options.verifyCache) {
              for (const swift_ray::core::RayPathCache& cache : caches) {
                before.push_back(cache.contentFingerprint());
              }
            }
            // One per-source block in depth-ascending order; the ARR header
            // carries the source count and every source depth (BELLHOP ArrMod).
            const Clock::time_point writeBegin = Clock::now();
            resultWriter.writeArrivals(frequencyIndex, workspaces);
            writerSeconds += secondsSince(writeBegin);
            std::vector<std::uint64_t> after;
            after.reserve(caches.size());
            if (options.verifyCache) {
              for (const swift_ray::core::RayPathCache& cache : caches) {
                after.push_back(cache.contentFingerprint());
              }
            }
            if (options.verifyCache && after != before) {
              throw swift_ray::core::ValidationError(
                  "arrival product modified the frozen ray cache");
            }
            writeFrequencyProductLine(frequencyIndex);
            if (options.verifyCache) {
              printLog << "cache fingerprint before = " << before.front()
                       << '\n'
                       << "cache fingerprint after = " << after.front() << '\n';
              writePerSourceCacheFingerprints(printLog, before, after,
                                              "cache fingerprint");
            }
          };
      swift_ray::grid::ArrivalSolverStatistics statistics;
      const Clock::time_point solverBegin = Clock::now();
      if (options.executionMode == swift_ray::grid::ExecutionMode::NonReuse) {
        if (options.verifyCache) {
          statistics = swift_ray::grid::ArrivalSolver::solveNonReuse(
              parsed.simulationCase, consumer, true, traceSettings);
        } else {
          const swift_ray::grid::StreamingFrequencyArrivalConsumer
              streamingConsumer =
                  [&](std::size_t frequencyIndex,
                      const std::vector<swift_ray::core::ArrivalWorkspace>&
                          workspaces) {
                    const Clock::time_point writeBegin = Clock::now();
                    resultWriter.writeArrivals(frequencyIndex, workspaces);
                    writerSeconds += secondsSince(writeBegin);
                    writeFrequencyProductLine(frequencyIndex);
                  };
          statistics = swift_ray::grid::ArrivalSolver::solveNonReuseStreaming(
              parsed.simulationCase, streamingConsumer, traceSettings);
        }
      } else if (options.reuseParallelism == swift_ray::grid::ReuseParallelism::Serial) {
        statistics =
            swift_ray::grid::ArrivalSolver::solve(parsed.simulationCase, consumer,
                                            options.verifyCache, traceSettings);
      } else if (frequencyRoute) {
        statistics = swift_ray::grid::ArrivalSolver::solveFrequency(
            parsed.simulationCase, consumer, options.reuseWorkerCount,
            options.verifyCache, traceSettings, options.outputQueueCapacity);
      } else {
        // ReuseParallelism::Range: multi-frequency arrivals streamed through the
        // Range Reuse solver, one source at a time.
        const Clock::time_point writerSetupBegin = Clock::now();
        std::unique_ptr<swift_ray::grid::BroadbandArrivalWriterSet> writers;
        if (origin) {
          std::vector<std::filesystem::path> stages;
          for (std::size_t fi=0;fi<parsed.simulationCase.frequencies().size();++fi) stages.push_back(publication.stage(resultWriter.originStage(fi)));
          writers=std::make_unique<swift_ray::grid::BroadbandArrivalWriterSet>(stages, parsed.title, parsed.simulationCase);
        }
        writerSeconds += secondsSince(writerSetupBegin);
        const bool asyncHdf5Arr = resultWriter.isAsyncHdf5();
        const swift_ray::grid::FusedArrivalOwnedBatchConsumer fusedConsumer =
            [&](std::size_t sourceIndex, std::size_t firstFrequencyIndex,
                swift_ray::core::BroadbandArrivalWorkspace&& workspace) {
              const Clock::time_point appendBegin = Clock::now();
              if (writers) writers->appendSourceBatch(sourceIndex, firstFrequencyIndex, workspace);
              resultWriter.writeFusedArrivalsAsync(sourceIndex, firstFrequencyIndex, std::move(workspace));
              writerSeconds += secondsSince(appendBegin);
            };
        statistics = swift_ray::grid::ReuseRangeParallelSolver::solveArrivalBatchesOwned(
            parsed.simulationCase, fusedConsumer, influenceSettings,
            options.verifyCache,
            swift_ray::grid::ReuseRangeParallelExecutionSettings{
                .requestedRangeWorkers = options.reuseWorkerCount,
                .projectionBudgetBytes = options.rangeProjectionBudgetBytes,
                .traceSettings = traceSettings,
                .arrivalWorkspacePipelineDepth = asyncHdf5Arr ? 2U : 1U});
        const Clock::time_point finalizeBegin = Clock::now();
        resultWriter.flushAsync();
        if (writers) writers->finalize();
        writerSeconds += secondsSince(finalizeBegin);
        // Every source has been appended: all frequency products are complete.
        for (std::size_t frequencyIndex = 0U;
             frequencyIndex < parsed.simulationCase.frequencies().size(); ++frequencyIndex)
          writeFrequencyProductLine(frequencyIndex);
      }
      summary.solverWallSeconds = secondsSince(solverBegin);
      writeProductExecutionMode(printLog, options.executionMode,
                                options.reuseParallelism, statistics.frequencyCount,
                                parsed.simulationCase.sourceCount());
      if (frequencyRoute) {
        writeFrequencyWorkers(printLog, resultWriter, statistics.requestedFrequencyWorkerCount,
                              statistics.effectiveFrequencyWorkerCount,
                              statistics.outputQueueCapacity, statistics.peakQueuedResults);
      }
      if (rangeRoute) {
        writeRangeWorkers(printLog, resultWriter, statistics.requestedRangeWorkers,
                          statistics.effectiveRangeWorkers);
        writeRangeWorkerSetup(printLog, resultWriter, statistics);
        for (std::size_t sourceIndex = 0; sourceIndex < statistics.rangeProjectionBySource.size(); ++sourceIndex) {
          const auto suffix = statistics.rangeProjectionBySource.size() == 1U
              ? std::string{} : "_source_" + std::to_string(sourceIndex);
          printLog << "Range projection source index = " << sourceIndex << '\n';
          writeRangeProjection(printLog, resultWriter,
                               statistics.rangeProjectionBySource[sourceIndex], suffix);
        }
      }
      printLog << "peak arrival workspace bytes = "
               << statistics.peakArrivalWorkspaceBytes << '\n'
               << "arrival workspace live capacity upper bound bytes = "
               << statistics.arrivalWorkspaceLiveUpperBoundBytes << '\n';
      resultWriter.diagnostic("peak_arrival_workspace_bytes", statistics.peakArrivalWorkspaceBytes);
      resultWriter.diagnostic("arrival_workspace_live_capacity_upper_bound_bytes",
                              statistics.arrivalWorkspaceLiveUpperBoundBytes);
      printLog << "arrival candidate count = " << statistics.candidateCount << '\n'
               << "arrival saturated cell count = " << statistics.saturatedCellCount << '\n'
               << "arrival consume seconds = " << statistics.consumeSeconds << '\n';
      resultWriter.diagnostic("arrival_candidates", statistics.candidateCount);
      resultWriter.diagnostic("arrival_saturated_cells", statistics.saturatedCellCount);
      summary.rayCount = statistics.rayCount;
      summary.rayPointCount = statistics.totalRayPointCount;
      summary.peakRayCacheBytes = statistics.peakRayCacheBytes;
      summary.residentRayCacheBytes = statistics.peakResidentRayCacheBytes;
      summary.preparedSspCount = statistics.preparedSspCount;
      summary.preparedSspSeconds = statistics.preparedSspSeconds;
      summary.traceSeconds = statistics.traceSeconds;
      summary.projectSeconds = statistics.projectSeconds;
      summary.influenceSeconds = statistics.influenceSeconds;
      summary.writerSeconds = writerSeconds;
      summary.fingerprintVerified = statistics.cacheFingerprintVerified;
      summary.fingerprintsBefore = statistics.sourceCacheFingerprintsBefore;
      summary.fingerprintsAfter = statistics.sourceCacheFingerprintsAfter;
      summary.requestedTraceWorkers = statistics.requestedTraceWorkerCount;
      summary.effectiveTraceWorkers = statistics.effectiveTraceWorkerCount;
      summary.traceWorkerSeconds = statistics.traceWorkerSecondsBySource;
      summary.traceGroupsPerFrequencyTask =
          options.executionMode == swift_ray::grid::ExecutionMode::NonReuse;
      writeRunSummary(printLog, resultWriter, summary, options.traceWorkerCountSpecified);
    } else if (runMode == swift_ray::core::SimulationRunMode::Eigenray) {
      double writerSeconds = 0.0;
      const auto consumer =
          [&](std::size_t frequencyIndex,
              std::span<const swift_ray::core::RayPathSequence> caches,
              const std::vector<swift_ray::grid::EigenraySourceHits>& sourceHits) {
            std::vector<std::uint64_t> before;
            before.reserve(caches.size());
            // Fingerprints walk the whole ray cache: compute them only when
            // --verify-cache will compare and print them.
            if (options.verifyCache) {
              for (const auto& cache : caches) {
                before.push_back(cache.contentFingerprint());
              }
            }
            const double frequency =
                parsed.simulationCase.frequencies().values().at(frequencyIndex);
            // One hit section per source in depth-ascending order under the
            // `1 1 NSz` BELLHOP ray-file header.
            const Clock::time_point writeBegin = Clock::now();
            if (hdf5) {
              // EigenraySolver supplies the same frozen cache for each source
              // in every callback of this solve. Register it at frequency zero.
              for (std::size_t source = 0U; source < caches.size(); ++source) {
                if (frequencyIndex == 0U) {
                  resultWriter.beginFrozenEigenrays(source, caches[source], sourceHits[source]);
                } else {
                  resultWriter.writeEigenrayFrequency(source, frequencyIndex, sourceHits[source]);
                }
              }
            }
            if (origin) {
              swift_ray::grid::EigenrayWriter::write(publication.stage(resultWriter.originStage(frequencyIndex)), parsed.title,
                                           parsed.simulationCase, frequency,
                                           caches, sourceHits);
            }
            writerSeconds += secondsSince(writeBegin);
            std::size_t frequencyHitCount = 0U;
            for (const swift_ray::grid::EigenraySourceHits& hits : sourceHits) {
              frequencyHitCount += hits.size();
            }
            std::vector<std::uint64_t> after;
            after.reserve(caches.size());
            if (options.verifyCache) {
              for (const auto& cache : caches) {
                after.push_back(cache.contentFingerprint());
              }
            }
            if (options.verifyCache && after != before) {
              throw swift_ray::core::ValidationError(
                  "eigenray product modified the frozen ray cache");
            }
            writeFrequencyProductLine(frequencyIndex);
            printLog << "eigenray hit count = " << frequencyHitCount << '\n';
            if (options.verifyCache) {
              printLog << "cache fingerprint before = " << before.front()
                       << '\n'
                       << "cache fingerprint after = " << after.front() << '\n';
              writePerSourceCacheFingerprints(printLog, before, after,
                                              "cache fingerprint");
            }
          };
      // Eigenray geometry does not depend on frequency, so the search runs once
      // whatever the execution mode; frequencies only filter hits.
      const Clock::time_point solverBegin = Clock::now();
      const swift_ray::grid::EigenraySolverStatistics statistics =
          swift_ray::grid::detail::solveEigenrayProduct(
              parsed.simulationCase, consumer, options.verifyCache,
              traceSettings);
      summary.solverWallSeconds = secondsSince(solverBegin);
      writeProductExecutionMode(printLog, options.executionMode,
                                options.reuseParallelism, statistics.frequencyCount,
                                parsed.simulationCase.sourceCount(),
                                parsed.simulationCase.sourceCount());
      resultWriter.diagnostic("eigenray_matched_cache_capacity_bytes", statistics.matchedRayCacheBytes);
      resultWriter.diagnostic("eigenray_matched_geometry_count", statistics.matchedGeometryCount);
      resultWriter.diagnostic("eigenray_projected_geometry_count", statistics.projectedGeometryCount);
      resultWriter.diagnostic("eigenray_projected_point_count", statistics.projectedPointCount);
      resultWriter.diagnostic("eigenray_initial_crossing_seconds", statistics.initialCrossingSeconds);
      resultWriter.diagnostic("eigenray_refinement_seconds", statistics.refinementSeconds);
      printLog << "eigenray count = " << statistics.eigenrayCount << '\n'
               << "eigenray matched cache bytes = " << statistics.matchedRayCacheBytes << '\n'
               << "eigenray matched geometry count = " << statistics.matchedGeometryCount << '\n'
               << "eigenray projected geometry count = " << statistics.projectedGeometryCount << '\n'
               << "eigenray projected point count = " << statistics.projectedPointCount << '\n'
               << "eigenray refinement traces = " << statistics.refinementTraceCount << '\n'
               << "eigenray brackets = " << statistics.bracketCount << '\n'
               << "eigenray extremum searches = " << statistics.extremumSearchCount << '\n'
               << "eigenray unconverged brackets = " << statistics.unconvergedBracketCount << '\n'
               << "eigenray dropped discontinuities = " << statistics.discontinuityCount << '\n'
               << "eigenray search seconds = " << statistics.searchSeconds << '\n'
               << "eigenray initial crossing seconds = "
               << statistics.initialCrossingSeconds << '\n'
               << "eigenray refinement seconds = " << statistics.refinementSeconds << '\n'
               << "eigenray total hit count = " << statistics.totalHitCount << '\n'
               << "eigenray consume seconds = " << statistics.consumeSeconds << '\n';
      summary.rayCount = statistics.rayCount;
      summary.rayPointCount = statistics.totalRayPointCount;
      summary.peakRayCacheBytes = statistics.peakRayCacheBytes;
      summary.residentRayCacheBytes = statistics.peakResidentRayCacheBytes;
      summary.preparedSspCount = statistics.preparedSspCount;
      summary.preparedSspSeconds = statistics.preparedSspSeconds;
      summary.traceSeconds = statistics.traceSeconds;
      summary.projectSeconds = statistics.projectSeconds;
      summary.influenceSeconds = statistics.influenceSeconds;
      summary.writerSeconds = writerSeconds;
      summary.fingerprintVerified = statistics.cacheFingerprintVerified;
      summary.fingerprintsBefore = statistics.sourceCacheFingerprintsBefore;
      summary.fingerprintsAfter = statistics.sourceCacheFingerprintsAfter;
      summary.requestedTraceWorkers = statistics.requestedTraceWorkerCount;
      summary.effectiveTraceWorkers = statistics.effectiveTraceWorkerCount;
      summary.traceWorkerSeconds = statistics.traceWorkerSecondsBySource;
      writeRunSummary(printLog, resultWriter, summary, options.traceWorkerCountSpecified);
    } else {
      // C/I/S. Every route delivers per-frequency workspaces to the same
      // writer call and reports them with the same lines.
      double writerSeconds = 0.0;
      const auto writeTl = [&](std::size_t frequencyIndex,
                               const swift_ray::core::FrequencyWorkspace& first,
                               std::span<const swift_ray::core::FrequencyWorkspace> rest) {
        const Clock::time_point writeBegin = Clock::now();
        // One receiversPerRange-record block per source in the frequency
        // slot (source-major, BELLHOP IRec addressing).
        resultWriter.writeFrequency(frequencyIndex, first, rest);
        writerSeconds += secondsSince(writeBegin);
        writeFrequencyProductLine(frequencyIndex);
      };
      const auto writeTlOwned = [&](std::size_t frequencyIndex,
                                    std::vector<swift_ray::core::FrequencyWorkspace>&& sourceWorkspaces) {
        const Clock::time_point writeBegin = Clock::now();
        resultWriter.writeFrequencyAsync(frequencyIndex, std::move(sourceWorkspaces));
        writerSeconds += secondsSince(writeBegin);
        writeFrequencyProductLine(frequencyIndex);
      };
      const swift_ray::grid::RayReuseFrequencyConsumer reuseConsumer =
          [&](std::size_t frequencyIndex,
              std::vector<swift_ray::core::FrequencyWorkspace>&& sourceWorkspaces,
              const swift_ray::grid::SingleFrequencyTimings&) {
            if (sourceWorkspaces.empty()) throw std::invalid_argument("empty TL frequency block");
            writeTlOwned(frequencyIndex, std::move(sourceWorkspaces));
          };
      std::optional<swift_ray::core::CartesianCervenyStatistics> influenceStatistics;
      const auto takeReuse = [&](const auto& statistics) {
        summary.rayCount = statistics.rayCount;
        summary.rayPointCount = statistics.totalRayPointCount;
        summary.rayCacheBytes = statistics.rayCacheBytes;
        summary.residentRayCacheBytes = statistics.rayCacheBytes;
        summary.preparedSspCount = statistics.phaseTotals.preparedSspCount;
        summary.preparedSspSeconds = statistics.phaseTotals.preparedSspSeconds;
        summary.traceSeconds = statistics.phaseTotals.traceSeconds;
        summary.projectSeconds = statistics.phaseTotals.projectSeconds;
        summary.influenceSeconds = statistics.phaseTotals.influenceSeconds;
        summary.scaleSeconds = statistics.phaseTotals.scaleSeconds;
        summary.solverWallSeconds = statistics.wallSeconds;
        summary.fingerprintVerified = statistics.cacheFingerprintVerified;
        summary.fingerprintsBefore = statistics.sourceCacheFingerprintsBefore;
        summary.fingerprintsAfter = statistics.sourceCacheFingerprintsAfter;
        summary.requestedTraceWorkers = statistics.requestedTraceWorkerCount;
        summary.effectiveTraceWorkers = statistics.effectiveTraceWorkerCount;
        summary.traceWorkerSeconds = statistics.traceWorkerSecondsBySource;
        influenceStatistics = statistics.phaseTotals.influenceStatistics;
      };
      if (parsed.simulationCase.frequencies().size() == 1U) {
        const Clock::time_point solverBegin = Clock::now();
        const swift_ray::grid::SingleFrequencyResult result =
            swift_ray::grid::SingleFrequencySolver::solve(
                parsed.simulationCase, parsed.beam.epsilonMultiplier,
                parsed.beam.loopRange, influenceSettings, traceSettings);
        // Per-source SHD records: one receiversPerRange-record block per source
        // under the NSz-carrying header (BELLHOP: IRec = 10 + NSz per source).
        writeTl(0U, result.workspace, result.additionalSourceWorkspaces);
        summary.solverWallSeconds = secondsSince(solverBegin);
        writeProductExecutionMode(printLog, swift_ray::grid::ExecutionMode::NonReuse,
                                  options.reuseParallelism, 1U, result.sourceCount());
        summary.rayCount = result.rayCount;
        summary.rayPointCount = result.totalRayPointCount;
        summary.rayCacheBytes = result.rayCacheBytes;
        summary.residentRayCacheBytes = result.residentRayCacheBytes;
        summary.preparedSspCount = result.timings.preparedSspCount;
        summary.preparedSspSeconds = result.timings.preparedSspSeconds;
        summary.traceSeconds = result.timings.traceSeconds;
        summary.projectSeconds = result.timings.projectSeconds;
        summary.influenceSeconds = result.timings.influenceSeconds;
        summary.scaleSeconds = result.timings.scaleSeconds;
        summary.requestedTraceWorkers = result.requestedTraceWorkerCount;
        summary.effectiveTraceWorkers = result.effectiveTraceWorkerCount;
        summary.traceWorkerSeconds = result.traceWorkerSecondsBySource;
        influenceStatistics = result.timings.influenceStatistics;
      } else if (options.executionMode == swift_ray::grid::ExecutionMode::NonReuse) {
        const auto statistics = swift_ray::grid::NonReuseSolver::solveStreaming(
            parsed.simulationCase, parsed.beam.epsilonMultiplier, parsed.beam.loopRange,
            [&](std::size_t fi, swift_ray::grid::SingleFrequencyResult&& result) {
              std::vector<swift_ray::core::FrequencyWorkspace> sourceWorkspaces;
              sourceWorkspaces.reserve(1U + result.additionalSourceWorkspaces.size());
              sourceWorkspaces.push_back(std::move(result.workspace));
              for (auto& extra : result.additionalSourceWorkspaces) {
                sourceWorkspaces.push_back(std::move(extra));
              }
              writeTlOwned(fi, std::move(sourceWorkspaces));
              // Non-reuse re-traces every frequency: one group per (frequency, source).
              summary.requestedTraceWorkers = result.requestedTraceWorkerCount;
              summary.effectiveTraceWorkers = result.effectiveTraceWorkerCount;
              for (const auto& group : result.traceWorkerSecondsBySource)
                summary.traceWorkerSeconds.push_back(group);
            }, influenceSettings, traceSettings);
        writeProductExecutionMode(printLog, options.executionMode, options.reuseParallelism,
                                  summary.frequencyCount, summary.sourceCount,
                                  statistics.tracePassCount);
        summary.rayCount = statistics.totalRayCount;
        summary.rayPointCount = statistics.totalRayPointCount;
        summary.peakRayCacheBytes = statistics.peakRayCacheBytes;
        summary.residentRayCacheBytes = statistics.peakResidentRayCacheBytes;
        summary.preparedSspCount = statistics.phaseTotals.preparedSspCount;
        summary.preparedSspSeconds = statistics.phaseTotals.preparedSspSeconds;
        summary.traceSeconds = statistics.phaseTotals.traceSeconds;
        summary.projectSeconds = statistics.phaseTotals.projectSeconds;
        summary.influenceSeconds = statistics.phaseTotals.influenceSeconds;
        summary.scaleSeconds = statistics.phaseTotals.scaleSeconds;
        summary.solverWallSeconds = statistics.wallSeconds;
        summary.traceGroupsPerFrequencyTask = true;
        influenceStatistics = statistics.phaseTotals.influenceStatistics;
      } else if (options.reuseParallelism == swift_ray::grid::ReuseParallelism::Serial) {
        const swift_ray::grid::ReuseSerialStatistics statistics =
            swift_ray::grid::ReuseSerialSolver::solveStreaming(
                parsed.simulationCase, parsed.beam.epsilonMultiplier,
                parsed.beam.loopRange, reuseConsumer, influenceSettings,
                options.verifyCache, traceSettings);
        writeProductExecutionMode(printLog, options.executionMode, options.reuseParallelism,
                                  summary.frequencyCount, summary.sourceCount,
                                  statistics.tracePassCount);
        takeReuse(statistics);
      } else if (rangeRoute) {
        const swift_ray::grid::ReuseRangeParallelStatistics statistics =
            swift_ray::grid::ReuseRangeParallelSolver::solveStreaming(
                parsed.simulationCase, parsed.beam.epsilonMultiplier,
                parsed.beam.loopRange, reuseConsumer, influenceSettings,
                options.verifyCache,
                swift_ray::grid::ReuseRangeParallelExecutionSettings{
                    .requestedRangeWorkers = options.reuseWorkerCount,
                    .projectionBudgetBytes = options.rangeProjectionBudgetBytes,
                    .traceSettings = traceSettings});
        writeProductExecutionMode(printLog, options.executionMode, options.reuseParallelism,
                                  summary.frequencyCount, summary.sourceCount,
                                  statistics.tracePassCount);
        writeRangeWorkers(printLog, resultWriter, statistics.requestedRangeWorkers,
                          statistics.effectiveRangeWorkers);
        writeRangeWorkerSetup(printLog, resultWriter, statistics.phaseTotals);
        writeRangeProjection(printLog, resultWriter,
            swift_ray::grid::RangeProjectionStatistics{
                .projectionBudgetBytes = statistics.projectionBudgetBytes,
                .projectionBufferPeakBytes = statistics.projectionBufferPeakBytes,
                .projectionBytesPerFrequency = statistics.projectionBytesPerFrequency,
                .projectionBatchFrequencyCapacity = statistics.projectionBatchFrequencyCapacity,
                .projectionBatchCount = statistics.projectionBatchCount,
                .projectedRayFrequencyPairs = statistics.projectedRayFrequencyPairs,
                .projectionBatchFrequencyCounts = statistics.projectionBatchFrequencyCounts},
            std::string{});
        takeReuse(statistics);
      } else {
        const swift_ray::grid::ReuseFrequencyParallelSettings settings{
            .workerCount = options.reuseWorkerCount,
            .outputQueueCapacity = options.outputQueueCapacity,
            .traceSettings = traceSettings,
        };
        const swift_ray::grid::ReuseFrequencyParallelStatistics statistics =
            swift_ray::grid::ReuseFrequencyParallelSolver::solveStreaming(
                parsed.simulationCase, parsed.beam.epsilonMultiplier,
                parsed.beam.loopRange, reuseConsumer, settings, influenceSettings,
                options.verifyCache);
        writeProductExecutionMode(printLog, options.executionMode, options.reuseParallelism,
                                  summary.frequencyCount, summary.sourceCount,
                                  statistics.tracePassCount);
        writeFrequencyWorkers(printLog, resultWriter, statistics.requestedWorkerCount,
                              statistics.activeFrequencyLimit, statistics.outputQueueCapacity,
                              statistics.peakQueuedResults);
        printLog << "estimated workspace bytes = " << statistics.estimatedWorkspaceBytes << '\n'
                 << "estimated peak memory bytes = " << statistics.estimatedPeakMemoryBytes
                 << '\n';
        resultWriter.diagnostic("estimated_peak_memory_bytes", statistics.estimatedPeakMemoryBytes);
        takeReuse(statistics);
        if (options.profileFrequencyTasks) {
          writeFrequencyTaskTimings(printLog, parsed.simulationCase.frequencies(),
                                    statistics.frequencyTimings);
        }
      }
      {
        const Clock::time_point flushBegin = Clock::now();
        resultWriter.flushAsync();
        writerSeconds += secondsSince(flushBegin);
      }
      summary.writerSeconds = writerSeconds;
      writeRunSummary(printLog, resultWriter, summary, options.traceWorkerCountSpecified);
      if (options.profileInfluence && influenceStatistics) {
        writeInfluenceStatistics(printLog, *influenceStatistics);
      }
    }

    if (resultWriter.isHdf5()) {
      const auto bytes = resultWriter.hdf5BufferCapacityBytes();
      printLog << "Grid HDF5 write buffer capacity bytes = " << bytes << '\n';
      resultWriter.diagnostic("grid_hdf5_write_buffer_capacity_bytes", bytes);
    }
    const auto finalizeBegin = Clock::now();
    resultWriter.finalize();
    printLog << "writer finalize seconds = " << secondsSince(finalizeBegin) << '\n';

    // Every published product, in planned order (all selected formats).
    for (std::size_t i = 1U; i < outputs.size(); ++i)
      printLog << "product = " << outputs[i] << '\n';

    printLog << "Total solver and product seconds = "
             << std::chrono::duration<double>(Clock::now() - solveBegin).count()
             << '\n'
             << "swift_ray_grid completed successfully\n";
    printLog.close();
    if (!printLog) {
      throw swift_ray::core::SwiftRayError("failed to finalize print output: " +
                                    printPath.string());
    }
    publication.publish();
    return 0;
  } catch (const std::exception& error) {
    printLog << "\nFATAL ERROR: " << error.what() << '\n';
    printLog.close();
    std::cerr << "swift_ray_grid: " << error.what() << '\n';
    return 1;
  }
}

}  // namespace swift_ray::grid
