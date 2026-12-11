#include "swift_ray/trajectory/trajectory_application.hpp"
#include <stdexcept>
#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "swift_ray/trajectory/trajectory_pipeline.hpp"
#include "swift_ray/trajectory/acoustic_options.hpp"
#include "swift_ray/io/run_configuration.hpp"
#include "swift_ray/core/field/legacy_accumulation.hpp"
#include "swift_ray/io/product_output_path.hpp"
#include "swift_ray/trajectory/trajectory_reader.hpp"

namespace {

void printUsage(const char*, bool advanced = false) {
  std::cout << swift_ray::io::runConfigurationHelp(
      swift_ray::io::RunConfigurationProgram::Batch, advanced);
  if (advanced) std::cout <<
      "Batch acoustic.mode inherits C/I/S/A from the environment. One beam configuration per run.\n"
      "ARR uses unit source. Native hat-rc ARR requires targets on the environment regular range grid.\n"
      "Origin output supports A only. All requested formats share one solve and publication group.\n";
}

const char* gatherModeName(swift_ray::trajectory::GatherCandidateMode mode) {
  switch (mode) {
    case swift_ray::trajectory::GatherCandidateMode::Filtered:
      return "filtered";
    case swift_ray::trajectory::GatherCandidateMode::FullScan:
      return "full-scan";
  }
  return "invalid";
}

const char* projectionModeName(swift_ray::trajectory::GatherProjectionMode mode) {
  switch (mode) {
    case swift_ray::trajectory::GatherProjectionMode::Prefix:
      return "prefix";
    case swift_ray::trajectory::GatherProjectionMode::Sparse:
      return "sparse";
  }
  return "invalid";
}

}  // namespace

int swift_ray::trajectory::runTrajectoryApplication(int argc, char** argv) {
  try {
    std::ostringstream originalCommand;
    for (int i = 0; i < argc; ++i) {
      if (i) originalCommand << ' ';
      originalCommand << std::quoted(argv[i]);
    }
    const auto configuration = swift_ray::io::resolveRunConfiguration(
        argc, argv, swift_ray::io::RunConfigurationProgram::Batch);
    if (configuration.query != swift_ray::io::ConfigurationQuery::Run) {
      if (configuration.query == swift_ray::io::ConfigurationQuery::Version)
        std::cout << swift_ray::io::runConfigurationVersion(
            swift_ray::io::RunConfigurationProgram::Batch) << '\n';
      else printUsage(argv[0], configuration.query == swift_ray::io::ConfigurationQuery::HelpAll);
      return EXIT_SUCCESS;
    }
    // Chosen once before any worker thread exists (process-wide policy); batch defaults to binary64.
    const bool binary32 = configuration.computation.accumulation &&
        *configuration.computation.accumulation == swift_ray::io::ComputationAccumulation::Binary32;
    swift_ray::core::setBinary32Accumulation(binary32);
    auto options = swift_ray::trajectory::makeTrajectoryPipelineOptions(configuration);
    if (const char* diagLog = std::getenv("SWIFT_RAY_BATCH_DIAGNOSTICS_LOG");
        diagLog != nullptr && diagLog[0] != '\0') {
      options.batchDiagnosticsLogPath = std::filesystem::path(diagLog);
    }
    options.commandLine = originalCommand.str();
    options.configurationMetadata["accumulation"] = binary32 ? "binary32" : "binary64";
    options.outputPath = *configuration.products.output;
    for (const auto format : configuration.products.outputFormats) {
      switch (format) {
        case swift_ray::io::ProductOutputFormat::Hdf5: options.outputFormats.push_back("hdf5"); break;
        case swift_ray::io::ProductOutputFormat::Csv: options.outputFormats.push_back("csv"); break;
        case swift_ray::io::ProductOutputFormat::Origin: options.outputFormats.push_back("origin"); break;
        default: throw std::invalid_argument("batch products.output-format requires hdf5, csv, or origin");
      }
    }
    swift_ray::trajectory::preflightTrajectoryEnvironment(options, {},
        [&](const swift_ray::io::EnvironmentProductPreFanContext& input) {
          options.mode = input.runMode == swift_ray::core::SimulationRunMode::Arrivals
              ? swift_ray::trajectory::ExecutionMode::Arrivals
              : swift_ray::trajectory::ExecutionMode::TransmissionLoss;
          swift_ray::trajectory::validateGatherComputationOptions(configuration, options, input);
          if (options.mode == swift_ray::trajectory::ExecutionMode::TransmissionLoss &&
              std::find(options.outputFormats.begin(), options.outputFormats.end(), "origin") != options.outputFormats.end())
            throw std::invalid_argument("batch origin output supports acoustic.mode A only");
        });
    swift_ray::trajectory::finalizeAcousticBeamOptions(options);

    std::cout << "========================================================\n";
    std::cout << " SWIFT_Ray Batch Trajectory Gather Engine\n";
    std::cout << "========================================================\n";
    std::cout << "Environment: " << options.environmentPath << "\n";
    std::cout << "Output prefix: " << options.outputPath << "\n";
    std::cout << "Gather mode: " << gatherModeName(options.gatherMode) << "\n";
    std::cout << "Projection mode: " << projectionModeName(options.projectionMode)
              << " (checkpoint stride " << options.projectionCheckpointStride
              << ")\n";
    std::cout << "Prefix cache budget: " << options.prefixCacheBudgetBytes
              << " bytes\n";

    // The CLI reads only the output paths from an ARR result: HDF5-only output is written in blocks of waypoints.
    options.retainArrivals = false;
    options.retainArrivalCells = false;
    options.retainFieldResults = false;
    swift_ray::trajectory::TrajectoryExecutionPipeline pipeline(options);
    swift_ray::trajectory::TrajectoryPipelineSummary summary;
    std::vector<std::filesystem::path> actualOutputs;
    if (options.targetBatchSize > 0U) {
      std::cout << "Target batch size: " << options.targetBatchSize << " points (one session, one result file per batch)\n";
      const auto records = pipeline.runBatches(&summary);
      for (const auto& record : records) {
        std::cout << "Batch " << record.index << ": " << record.pointCount << " points, query "
                  << std::fixed << std::setprecision(4) << record.querySeconds << " s, write "
                  << record.writeSeconds << " s\n";
        actualOutputs.push_back(record.outputPath);
      }
      actualOutputs.push_back(options.outputPath.string() + "_batches.json");
    } else if (options.mode == swift_ray::trajectory::ExecutionMode::Arrivals) {
      auto result = pipeline.runArrivals(&summary);
      if (!result.publishedOutputPaths.empty()) {
        actualOutputs = std::move(result.publishedOutputPaths);
      } else {
        for (const auto& format : options.outputFormats) {
          if (format == "origin") {
            const auto origin = swift_ray::io::outputContainerPath(options.outputPath,
                swift_ray::io::ProductOutputFormat::Origin, ".arr");
            const auto paths = result.bellhopArrOutputPaths(origin);
            actualOutputs.insert(actualOutputs.end(), paths.begin(), paths.end());
          } else {
            actualOutputs.push_back(swift_ray::io::outputContainerPath(options.outputPath,
                format == "hdf5" ? swift_ray::io::ProductOutputFormat::Hdf5 : swift_ray::io::ProductOutputFormat::Csv));
          }
        }
        if (std::any_of(options.outputFormats.begin(), options.outputFormats.end(),
                        [](const auto& format) { return format != "hdf5"; }))
          actualOutputs.push_back(options.outputPath.string() + "_diagnostics.json");
      }
    } else {
      pipeline.run(&summary);
      for (const auto& format : options.outputFormats)
        actualOutputs.push_back(swift_ray::io::outputContainerPath(options.outputPath,
            format == "hdf5" ? swift_ray::io::ProductOutputFormat::Hdf5 : swift_ray::io::ProductOutputFormat::Csv));
    }

    std::cout << "--------------------------------------------------------\n";
    std::cout << "Execution Summary:\n";
    std::cout << "  Execution Mode:        "
              << (summary.mode == swift_ray::trajectory::ExecutionMode::Arrivals
                      ? "ARR (Multipath Arrivals)"
                      : "TL (Transmission Loss & Pressure)")
              << "\n";
    if (summary.mode == swift_ray::trajectory::ExecutionMode::TransmissionLoss)
      std::cout << "  TL accumulation:       " << swift_ray::trajectory::tlModeCode(summary.tlMode) << "\n";
    std::cout << "  Source amplitude:      " << summary.sourceAmplitude << "\n";
    std::cout << "  Beam loop/window/img:  "
              << summary.beamConfiguration.loopRangeMeters << "/"
              << summary.beamConfiguration.beamWindow << "/"
              << summary.beamConfiguration.imageCount << "\n";
    std::cout << "  RC image normals:      "
              << (summary.beamConfiguration.fixedImageNormals ? "fixed"
                                                              : "legacy")
              << "\n";
    std::cout << "  WKB source phase:      "
              << (summary.beamConfiguration.canonicalWkbSourcePhase
                      ? "canonical"
                      : "legacy")
              << "\n";
    for (const auto& note : summary.numericalNotes)
        std::cout << "  Numerical note: " << note << "\n";
    std::cout << "  Array elements:        " << summary.elementCount << "\n";
    std::cout << "  Trajectory waypoints:  " << summary.trajectoryPointCount
              << "\n";
    std::cout << "  Frequencies:           " << summary.frequencyCount << "\n";
    std::cout << "  Trace workers:         " << summary.effectiveTraceWorkers
              << "\n";
    std::cout << "  Gather workers:        " << summary.effectiveGatherWorkers
              << "\n";
    std::cout << "  Gather kernel workers: " << summary.gatherStatistics.peakGroupedKernelWorkers
              << "\n";
    std::cout << "  Gather mode:           "
              << gatherModeName(summary.gatherMode) << "\n";
    std::cout << "  Projection mode/stride: "
              << projectionModeName(summary.projectionMode) << "/"
              << summary.projectionCheckpointStride << "\n";
    std::cout << "  Prefix cache budget:   " << summary.prefixCacheBudgetBytes
              << " bytes\n";
    std::cout << "  Total rays traced:     " << summary.totalRayCount << "\n";
    std::cout << "  Planned band (Hz):     "
              << summary.plannedFrequencyBand.minimumHz << " .. "
              << summary.plannedFrequencyBand.maximumHz << "\n";
    std::cout
        << "  Angle arithmetic:      "
        << (options.launchAngleArithmetic ==
                    swift_ray::core::LaunchAngleArithmetic::ReferenceDegreeSubtab
                ? "reference"
                : "fma")
        << "\n";
    std::cout << "  Beam count policy:     "
              << (summary.launchAngleCountPolicy ==
                          swift_ray::core::LaunchAngleCountPolicy::RespectInput
                      ? "input"
                      : "auto")
              << "\n";
    std::cout << "  Fan count/angle step:  "
              << summary.launchFanPlan.launchAngleCount << "/"
              << summary.launchFanPlan.launchAngleStep << " rad\n";
    std::cout << "  Fan angle bounds:     "
              << summary.launchFanPlan.launchAngles.front() << " .. "
              << summary.launchFanPlan.launchAngles.back() << " rad\n";
    std::cout << "  Trace h/r/z/points:    " << summary.integrator.stepLength
              << "/" << summary.integrator.rangeLimit << "/"
              << summary.integrator.depthLimit << "/"
              << summary.integrator.maximumRayPoints << "\n";
    std::cout << "  Ray exits/fail/limit:  " << summary.exitedDomainRayCount
              << "/" << summary.numericalFailureRayCount << "/"
              << summary.pointLimitRayCount << "\n";
    if (summary.validatedFrequencyBand.has_value()) {
      std::cout << "  Allowed query band: "
                << summary.validatedFrequencyBand->minimumHz << " .. "
                << summary.validatedFrequencyBand->maximumHz << " Hz\n";
    } else {
      std::cout << "  Convergence:           not certified (planning only)\n";
    }
    if (summary.mode == swift_ray::trajectory::ExecutionMode::Arrivals) {
      std::cout << "  Total arrivals found:  " << summary.totalArrivalsCount
                << "\n";
    }
    std::cout << "  Total steps in cache:  " << summary.totalStepCount << " ("
              << std::fixed << std::setprecision(2)
              << (static_cast<double>(summary.cacheMemoryBytes) /
                  (1024.0 * 1024.0))
              << " MB)\n";
    if (summary.mode == swift_ray::trajectory::ExecutionMode::Arrivals) {
      std::cout << "  Preflight time:        " << std::fixed << std::setprecision(4)
                << summary.preflightSeconds << " s (input/output planning)\n"
                << "  Output stage setup:    " << summary.outputStageSetupSeconds << " s\n"
                << "  Output serialization+finalize: " << summary.outputSerializationSeconds << " s\n"
                << "  Output publish time:   " << summary.outputPublishSeconds << " s\n";
    }
    std::cout << "  Cache build time:      " << std::fixed
              << std::setprecision(4) << summary.cacheBuildSeconds << " s\n";
    std::cout << "  Prefix compute time:   " << std::fixed
              << std::setprecision(4) << summary.prefixComputeSeconds << " s\n";
    std::cout << "  Sparse precompute:     " << std::fixed
              << std::setprecision(4) << summary.sparseComputeSeconds << " s\n";
    std::cout << "  Sparse checkpoints/bytes/points: "
              << summary.sparseCheckpointCount << "/"
              << summary.sparseCheckpointBytes << "/"
              << summary.sparseProjectedPointCount << "\n";
    std::cout << "  Gather query time:     " << std::fixed
              << std::setprecision(4) << summary.gatherSeconds << " s\n";
    std::cout << "  Output write time:     " << summary.outputWriteSeconds
              << " s\n";
    std::cout << "  Gather queries:        "
              << summary.gatherStatistics.queryCount << "\n";
    std::cout << "  Rays considered:       "
              << summary.gatherStatistics.rayCountConsidered << "\n";
    std::cout << "  Fan/index/support:     "
              << summary.gatherStatistics.fanSegmentCount << "/"
              << summary.gatherStatistics.indexHitCount << "/"
              << summary.gatherStatistics.supportCheckCount << "\n";
    std::cout
        << "  ARR capacity/repl/discard/saturated: "
        << summary.gatherStatistics.arrivalCapacityPerCell << "/"
        << summary.gatherStatistics.arrivalAccumulation.weakestReplacementCount
        << "/"
        << summary.gatherStatistics.arrivalAccumulation.capacityDiscardCount
        << "/"
        << summary.gatherStatistics.arrivalAccumulation.saturatedCellCount
        << "\n";
    std::cout << "  Segments examined:     "
              << summary.gatherStatistics.segmentCountExamined << "\n";
    std::cout << "  Candidate segments:    "
              << summary.gatherStatistics.candidateSegmentCount << "\n";
    std::cout << "  Prefix resumes/points: "
              << summary.gatherStatistics.prefixResumeCount << "/"
              << summary.gatherStatistics.projectedPointCount << "\n";
    std::cout << "  Sparse windows/replay/reconstructed: "
              << summary.gatherStatistics.sparseWindowCount << "/"
              << summary.gatherStatistics.sparseReplayedPointCount << "/"
              << summary.gatherStatistics.sparseReconstructedPointCount << "\n";
    std::cout << "  Physics/beam prep:     "
              << summary.gatherStatistics.physicsPreparationSeconds << "/"
              << summary.gatherStatistics.beamPreparationSeconds << " s\n";
    std::cout << "  Influence/worker time: "
              << summary.gatherStatistics.influenceSeconds << "/"
              << summary.gatherStatistics.workerSeconds << " s\n";
    std::cout << "  Candidate plan/query:  "
              << summary.gatherStatistics.candidatePlanBuildSeconds << "/"
              << summary.gatherStatistics.candidateQuerySeconds << " s\n";
    if (options.collectCacheLockTimings) {
      std::cout << "  Cache lock wait/hold:  "
                << summary.gatherStatistics.hotCacheLockWaitSeconds << "/"
                << summary.gatherStatistics.hotCacheLockHoldSeconds << " s\n";
      std::cout << "  Cache flight/ins/evct: "
                << summary.gatherStatistics.hotCacheFlightWaitSeconds << "/"
                << summary.gatherStatistics.hotCacheInsertSeconds << "/"
                << summary.gatherStatistics.hotCacheEvictSeconds << " s\n";
    }
    std::cout << "  Index/directory est.: "
              << summary.gatherStatistics.rangeIndexBytes << "/"
              << summary.gatherStatistics.directoryBytes << "\n";
    std::cout << "  Largest scratch block: "
              << summary.gatherStatistics.queryScratchPeakBytes << " bytes\n";
    const auto& preparation = summary.preparationStatistics;
    std::cout << "  SSP hit/miss/replace:  " << preparation.hitCount << "/"
              << preparation.missCount << "/" << preparation.replacementCount
              << "\n";
    std::cout << "  Model/SSP prep time:   "
              << preparation.modelPreparationSeconds << "/"
              << preparation.sspPreparationSeconds << " s\n";
    std::cout << "  SSP retained/peak:     " << preparation.retainedSspBytes
              << "/" << preparation.peakRetainedSspBytes << " bytes\n";
    std::cout << "  Duplicate candidates:  "
              << summary.gatherStatistics.duplicateCandidateCount << "\n";
    std::cout << "  Physics cache H/M/E:   "
              << summary.gatherStatistics.hotCacheHitCount << "/"
              << summary.gatherStatistics.hotCacheMissCount << "/"
              << summary.gatherStatistics.hotCacheEvictionCount << "\n";
    std::cout << "  Physics cache resident/peak: "
              << summary.gatherStatistics.hotCacheBytes << "/"
              << summary.gatherStatistics.hotCachePeakBytes << " bytes\n";
    if (summary.trajectoryPointCount > 0U) {
      const double usPerPoint =
          (summary.gatherSeconds * 1e6) /
          static_cast<double>(summary.trajectoryPointCount);
      std::cout << "  Average Gather rate:   " << std::fixed
                << std::setprecision(2) << usPerPoint << " us/waypoint\n";
    }
    std::cout << "  Total pipeline time:   " << std::fixed
              << std::setprecision(4) << summary.totalSeconds << " s\n";
    std::cout << "========================================================\n";
    if (options.beamModes.empty() ||
        options.mode == swift_ray::trajectory::ExecutionMode::Arrivals) {
      for (const auto& path : actualOutputs)
        std::cout << "Wrote result file: " << path << "\n";
    }

    return EXIT_SUCCESS;
  } catch (const std::exception& ex) {
    std::cerr << "SWIFT_Ray execution failed: " << ex.what() << "\n";
    return EXIT_FAILURE;
  }
}
