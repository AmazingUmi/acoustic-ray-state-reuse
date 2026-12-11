#pragma once

#include <chrono>
#include <filesystem>
#include <functional>
#include <optional>
#include <map>
#include <string>
#include <vector>

#include "swift_ray/io/environment_parser.hpp"
#include "swift_ray/trajectory/array_gather_engine.hpp"
#include "swift_ray/trajectory/flat_fan_cache.hpp"
#include "swift_ray/trajectory/trajectory_reader.hpp"
#include "swift_ray/trajectory/trajectory_types.hpp"

namespace swift_ray::trajectory {

struct FanFrequencyBand {
  double minimumHz{};
  double maximumHz{};
};

struct TrajectoryPipelineOptions {
  ExecutionMode mode{ExecutionMode::TransmissionLoss};
  std::optional<swift_ray::core::SimulationRunMode> runMode;
  std::optional<swift_ray::io::WkbSourcePhase> wkbSourcePhase;
  std::optional<swift_ray::io::RcImageNormals> rcImageNormals;
  // Explicit override; absent inherits C/I/S from the environment.
  std::optional<TlMode> tlMode;
  std::filesystem::path environmentPath;
  std::optional<ReceiverArrayConfig> arrayConfig;
  std::optional<std::string> arrayDepthsString;
  std::optional<std::filesystem::path> arrayConfigPath;

  std::optional<TargetPoint> singleTargetPoint;
  std::optional<std::filesystem::path> trajectoryPath;
  std::optional<TargetTrajectory>
      explicitTrajectory;  // In-memory pre-loaded or resampled trajectory

  std::vector<double> frequenciesHz;
  std::optional<double>
      sourceAmplitude;  // TL only; unset uses the input source amplitude
  // Empty selects the environment beam. TL packs the declared union;
  // ARR accepts exactly one declaration and retains outputPath as-is.
  std::vector<GatherBeamConfiguration> beamModes;
  bool fixedImageNormals{false};  // apply only to declared RC Cerveny modes
  bool canonicalWkbSourcePhase{false};
  // User-declared permitted frequency range; checks actual queries and does
  // not establish numerical convergence. An absent band imposes no bound.
  std::optional<FanFrequencyBand> validatedFrequencyBand;
  std::optional<std::size_t> beamCount;  // Optional beam count override
                                         // (default: from .env explicit count)

  std::size_t workers{1U};  // Default workers for both trace and gather
                            // (default: 1, purely serial)
  std::size_t traceWorkers{
      0U};  // Workers for trace stage (overrides workers if > 0)
  std::size_t gatherWorkers{
      0U};  // Workers for gather stage (overrides workers if > 0)

  // Filtered is the production candidate path. FullScan keeps a
  // deliberately broad reference lane for parity checks. Cartesian GeoHat
  // with Prefix prepares all query frequencies before gathering for C/A;
  // I/S use Gather's bounded per-ray prefix cache.
  GatherCandidateMode gatherMode{GatherCandidateMode::Filtered};

  // Frequency projection is independent of candidate selection.
  // Sparse checkpoints are prepared for the complete requested frequency list.
  GatherProjectionMode projectionMode{GatherProjectionMode::Prefix};
  std::size_t projectionCheckpointStride{64U};

  // Budget for resident per-ray/per-frequency physics owned by Gather.
  // Zero is a supported setting and disables cross-query residency.
  std::size_t prefixCacheBudgetBytes{8U * 1024U * 1024U};
  // Opt-in fine-grained hot-cache lock/flight/insert/eviction timings (off by default).
  bool collectCacheLockTimings{false};

  // Nonzero: runBatches() splits the trajectory into consecutive batches of
  // this many points, traced and prepared once and answered one batch at a time.
  std::size_t targetBatchSize{0U};

  [[nodiscard]] std::size_t effectiveTraceWorkers() const noexcept {
    return traceWorkers > 0U ? traceWorkers : workers;
  }

  [[nodiscard]] std::size_t effectiveGatherWorkers() const noexcept {
    return gatherWorkers > 0U ? gatherWorkers : workers;
  }

  std::string outputFormat{"hdf5"};
  // Public scene output: nonempty formats select prefix-based grouped publication.
  // Empty retains the lower-level single-file/multi-mode writer contract.
  std::vector<std::string> outputFormats;
  // ARR: false writes every requested format in waypoint blocks and releases
  // arrival records after delivery. Library callers keep the owning default.
  bool retainArrivals{true};
  // With non-owning output, false returns beam/publication identities and summary.
  // The default preserves the existing cells-only return of retainArrivals=false.
  bool retainArrivalCells{true};
  // Library callers retain field results; the CLI can release HDF5 waypoint blocks.
  bool retainFieldResults{true};
  swift_ray::core::LaunchAngleArithmetic launchAngleArithmetic{
      swift_ray::core::LaunchAngleArithmetic::ReferenceDegreeSubtab};
  swift_ray::core::LaunchAngleCountPolicy launchAngleCountPolicy{
      swift_ray::core::LaunchAngleCountPolicy::RespectInput};
  std::string commandLine;
  // Actual parsed configuration files; role provenance excludes data inputs.
  std::vector<std::filesystem::path> configurationInputs;
  // All effective references remain protected from output publication.
  std::vector<std::filesystem::path> protectedInputs;
  std::map<std::string, std::string> configurationMetadata;
  std::filesystem::path outputPath{"trajectory_pressure_response.h5"};
  // Optional independent JSONL diagnostics log flushed immediately at runBatches() stage boundaries.
  // Never included in published product outputs; omitted by default.
  std::optional<std::filesystem::path> batchDiagnosticsLogPath;
};

void validateArrivalReceiverGrid(
    const swift_ray::core::ReceiverGrid& receivers, const TrajectoryPipelineOptions& options,
    const TargetTrajectory& trajectory, swift_ray::core::BeamFamily inputFamily,
    swift_ray::core::CervenyCoordinateSystem inputCoordinates);

// Initial planning uses final overrides. FrequencyGrid receives a normalized
// copy; the options retain the caller's output frequency order.
swift_ray::io::ParsedEnvironment parseTrajectoryEnvironment(
    const TrajectoryPipelineOptions& options,
    swift_ray::io::EnvironmentPreFanValidation preFanValidation = {},
    swift_ray::io::EnvironmentProductPreFanValidation productPreFanValidation = {});

// Resolve input facts and validate support without constructing a launch fan.
void preflightTrajectoryEnvironment(
    const TrajectoryPipelineOptions& options,
    swift_ray::io::EnvironmentPreFanValidation preFanValidation = {},
    swift_ray::io::EnvironmentProductPreFanValidation productPreFanValidation = {});

struct TrajectoryPipelineSummary {
  double sourceAmplitude{1.0};
  GatherBeamConfiguration beamConfiguration;
  std::vector<std::string> numericalNotes;
  ExecutionMode mode{ExecutionMode::TransmissionLoss};
  TlMode tlMode{TlMode::Coherent};
  std::size_t elementCount{};
  std::size_t trajectoryPointCount{};
  std::size_t frequencyCount{};
  std::size_t totalRayCount{};
  std::size_t totalStepCount{};
  std::size_t totalArrivalsCount{};
  std::size_t cacheMemoryBytes{};
  std::size_t effectiveTraceWorkers{};
  std::size_t effectiveGatherWorkers{};
  GatherCandidateMode gatherMode{GatherCandidateMode::Filtered};
  GatherProjectionMode projectionMode{GatherProjectionMode::Prefix};
  std::size_t projectionCheckpointStride{64U};
  std::size_t sparseCheckpointCount{};
  std::size_t sparseCheckpointBytes{};
  std::size_t sparseProjectedPointCount{};
  std::size_t prefixCacheBudgetBytes{};
  GatherStatistics gatherStatistics{};
  swift_ray::core::FrequencyPreparationStatistics preparationStatistics{};
  FanFrequencyBand plannedFrequencyBand{};
  std::optional<FanFrequencyBand> validatedFrequencyBand;
  swift_ray::core::LaunchFanPlan launchFanPlan{};
  swift_ray::core::LaunchAngleCountPolicy launchAngleCountPolicy{
      swift_ray::core::LaunchAngleCountPolicy::RespectInput};
  swift_ray::core::IntegratorSettings integrator{};
  std::size_t exitedDomainRayCount{};
  std::size_t numericalFailureRayCount{};
  std::size_t pointLimitRayCount{};
  double cacheBuildSeconds{};
  // ARR phase accounting only; other routes leave these at zero. Preflight
  // includes parsing and input/output planning, separate from tracing/cache.
  double preflightSeconds{};
  double outputStageSetupSeconds{};
  double outputSerializationSeconds{}; // validation, serialization and finalize
  double outputPublishSeconds{};
  double prefixComputeSeconds{};
  double sparseComputeSeconds{};
  double gatherSeconds{};
  double outputWriteSeconds{};
  double totalSeconds{};
};

// Counters/times sum; memory gauges retain the final value and peaks use max.
GatherStatistics aggregateGatherStatistics(const std::vector<GatherStatistics>& modes);

struct TrajectoryModeFieldResult {
  GatherBeamConfiguration beamConfiguration;
  std::filesystem::path outputPath;
  TrajectoryFieldResult field;
  TrajectoryPipelineSummary summary;
};

// Stage and close every CSV before publishing the file set. A reported
// publication failure rolls back prior outputs; process-crash atomicity is not
// promised. The optional beforeRename callback can intercept publication.
void publishTrajectoryModeCsv(
    const std::vector<TrajectoryModeFieldResult>& modes, const ReceiverArrayConfig& arrayConfig,
    const std::vector<std::filesystem::path>& inputs = {},
    const std::function<void(std::size_t)>& beforeRename = {});

// Container-independent ARR setup shared by batch and time-varying sources.
struct TrajectoryArrivalExecutionContext {
  swift_ray::io::ParsedEnvironment parsedEnvironment;
  ReceiverArrayConfig arrayConfig;
  TargetTrajectory trajectory;
  std::vector<double> frequencies;
  swift_ray::core::LaunchFanPlan launchFanPlan;
  GatherBeamConfiguration beam;
  GatherOptions gatherOptions;
  FlatFanCache cache;
  double sparseComputeSeconds{};
  ArrayGatherEngine gatherEngine;
  std::size_t traceWorkers{1U};
  std::size_t gatherWorkers{1U};
  double preflightSeconds{};
  double cacheBuildSeconds{};
  // Shared with runArrivals: prepare and gather all query frequencies, retaining
  // the planned union and native regular-grid semantics for ray-centered hat.
  [[nodiscard]] TrajectoryArrivalsResult evaluate(
      const TargetTrajectory& targets, const std::vector<double>& frequencySubset);

};

// Container-independent field setup. The declared frequency union fixes the
// geometry and sparse checkpoints; subset queries never re-plan or retrace.
// buildCoherentContext rejects I/S because intensity does not define a waveform.
struct TrajectoryCoherentExecutionContext {
  swift_ray::io::ParsedEnvironment parsedEnvironment;
  ReceiverArrayConfig arrayConfig;
  TargetTrajectory trajectory;
  std::vector<double> frequencies;
  swift_ray::core::LaunchFanPlan launchFanPlan;
  std::vector<GatherBeamConfiguration> beams;
  GatherOptions gatherOptions;
  FlatFanCache cache;
  ArrayGatherEngine gatherEngine;
  std::size_t traceWorkers{1U};
  std::size_t gatherWorkers{1U};
  double cacheBuildSeconds{};
  double sparseComputeSeconds{};

  // Preserve query frequency order (including duplicates). Empty frequency
  // subsets return waypoint records with no snapshots. Empty trajectories
  // return an empty result. All frequencies must belong to the planned union.
  [[nodiscard]] TrajectoryFieldResult evaluate(
      const TargetTrajectory& targets, const std::vector<double>& frequencySubset,
      std::size_t modeIndex = 0U);
};

// One answered batch of a runBatches() session. Gather counters are session
// cumulative (hot-cache state persists across batches); subtract the previous
// record for per-batch deltas.
struct TrajectoryBatchRecord {
  std::size_t index{};
  std::size_t firstPoint{};
  std::size_t pointCount{};
  double querySeconds{};   // Gather evaluation of this batch
  double writeSeconds{};   // HDF5 publication of this batch (includes statsSnapshotSeconds)
  double statsSnapshotSeconds{};  // engine.statistics() snapshot cost (sub-item of writeSeconds)
  std::size_t currentRssBytes{};  // process resident set size sampled after the batch
  std::size_t peakRssBytes{};  // process high-water mark after the batch
  std::size_t batchArrivalsCount{};
  std::size_t batchArrivalsCapacityBytes{};
  GatherStatistics gather{};
  std::filesystem::path outputPath;
};

enum class TrajectoryBatchStage { ProduceShard, PublishShard, PublishIndex };

class TrajectoryExecutionPipeline {
 public:
  explicit TrajectoryExecutionPipeline(TrajectoryPipelineOptions options);

  // Executes one mode end-to-end; multiple declarations require runMultiMode().
  TrajectoryFieldResult run(TrajectoryPipelineSummary* summary = nullptr);

  // Declared mode order is retained; one geometry and one Gather budget are
  // shared. Explicit modes write <stem>.mode-<zero-based-index><extension> CSV
  // files.
  std::vector<TrajectoryModeFieldResult> runMultiMode();

  // Executes arrival calculation and saves the output (ARR mode).
  // G/B support point queries; g retains the .env regular range grid and
  // requires every target range to exactly match a grid entry.
  TrajectoryArrivalsResult runArrivals(TrajectoryPipelineSummary* summary = nullptr);

  // Batch session: requires options.targetBatchSize > 0, a trajectory, C or A,
  // and HDF5 output. Geometry, prepared frequencies and the Gather hot cache
  // are kept across batches. All shard files belong to a unique
  // generation, committed by replacing <outputPath>_batches.json after every
  // shard is closed. The index also records setup and per-batch times and
  // counters. Batch results equal the same targets in one run
  // bit for bit (per-target accumulation order does not depend on grouping).
  // The optional callback runs before a shard operation (zero-based shard
  // index) or before the index commit (batch count).
  std::vector<TrajectoryBatchRecord> runBatches(
      TrajectoryPipelineSummary* summary = nullptr,
      const std::function<void(TrajectoryBatchStage, std::size_t)>& beforeStage = {});

  [[nodiscard]] TrajectoryArrivalExecutionContext buildArrivalContext() const;

  // Honors sourceAmplitude (set 1.0 for a unit-source transfer function).
  // An ARR environment requires an explicit C override; I/S are unsupported.
  [[nodiscard]] TrajectoryCoherentExecutionContext buildCoherentContext() const;

  // Resolves effective array configuration
  [[nodiscard]] ReceiverArrayConfig resolveArrayConfig() const;

  // Resolves effective trajectory
  [[nodiscard]] TargetTrajectory resolveTrajectory() const;

  // Resolves effective frequencies
  [[nodiscard]] std::vector<double> resolveFrequencies(
      const swift_ray::io::ParsedEnvironment& parsedEnv) const;

  // Resolves effective launch fan plan
  [[nodiscard]] swift_ray::core::LaunchFanPlan resolveLaunchFanPlan(
      const swift_ray::io::ParsedEnvironment& parsedEnv) const;

 private:
  [[nodiscard]] TrajectoryArrivalExecutionContext buildArrivalContextImpl(
      const std::function<void(const FlatFanCache&, double)>& onTraceReady) const;
  [[nodiscard]] TrajectoryCoherentExecutionContext buildCoherentContextImpl(
      const std::function<void(const FlatFanCache&, double)>& onTraceReady) const;
  TrajectoryPipelineOptions options_;
  ArrayGatherEngine gatherEngine_;
};

}  // namespace swift_ray::trajectory
