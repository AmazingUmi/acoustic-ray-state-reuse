#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "swift_ray/core/field/broadband_arrival_workspace.hpp"
#include "swift_ray/core/field/cartesian_cerveny_influence.hpp"
#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/field/fused_intensity_workspace.hpp"
#include "swift_ray/core/field/fused_pressure_workspace.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
#include "swift_ray/grid/arrival_solver.hpp"
#include "swift_ray/grid/ray_reuse_frequency_consumer.hpp"
#include "swift_ray/grid/single_frequency_solver.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;

// Scientific and receiver-grid support predicate for the Range Reuse solver.
[[nodiscard]] bool supportsReuseRangeParallel(const SimulationCase& simulation);

struct ReuseRangeParallelExecutionSettings {
  std::size_t requestedRangeWorkers{1U};
  // TL streaming and ARR: one projection payload budget for all workers.
  // One worker retains only a single ray's frequency lanes, reusing capacity.
  std::size_t projectionBudgetBytes{std::size_t{4} * 1024U * 1024U * 1024U};
  // Fan-tracing worker settings; orthogonal to the receiver-range worker count
  // above.
  RayFanTraceSettings traceSettings{};
  // Optional library route using the residual projection budget for shared
  // beam data. Defaults to the worker-local preparation path used by CLI.
  bool shareBeamPreparation{};
  // Number of concurrently live ARR batch workspaces when overlapping compute
  // with an asynchronous writer (1 = synchronous, 2 = double-buffered).
  std::size_t arrivalWorkspacePipelineDepth{1U};
};

// Raw (unscaled) fused coherent accumulation result plus block-level timings
// and influence statistics.
struct FusedAccumulationResult {
  // Raw accumulated fields in fused [range][depth][frequency] storage.
  FusedPressureWorkspace rawWorkspace;
  // scaleSeconds == 0; projectSeconds/influenceSeconds are block-level;
  // influenceStatistics holds the fused-run counters.
  SingleFrequencyTimings timings;
  std::size_t rayCount{};
  std::size_t totalRayPointCount{};
  std::size_t rayCacheBytes{};
  std::size_t requestedRangeWorkers{};
  std::size_t effectiveRangeWorkers{};
};

// Raw fused intensity counterpart of FusedAccumulationResult: same fields and
// meanings, with a double-lane FusedIntensityWorkspace payload.
struct FusedIntensityAccumulationResult {
  // Raw accumulated intensity in fused [range][depth][frequency] storage.
  FusedIntensityWorkspace rawIntensityWorkspace;
  SingleFrequencyTimings timings;
  std::size_t rayCount{};
  std::size_t totalRayPointCount{};
  std::size_t rayCacheBytes{};
  std::size_t requestedRangeWorkers{};
  std::size_t effectiveRangeWorkers{};
};

// Raw source-local fused Arrival accumulation result. The executor writes
// directly into the broadband [range][depth][frequency] lanes.
struct FusedArrivalAccumulationResult {
  BroadbandArrivalWorkspace rawWorkspace;
  SingleFrequencyTimings timings;
  ArrivalAccumulationStatistics arrivalStatistics;
  std::size_t rayCount{};
  std::size_t totalRayPointCount{};
  std::size_t rayCacheBytes{};
  std::size_t requestedRangeWorkers{};
  std::size_t effectiveRangeWorkers{};
  RangeProjectionStatistics projection;
  std::size_t peakArrivalWorkspaceBytes{};
};

// Same fields and meanings as ReuseSerialStatistics (fused-run shape, so
// the PRT writer / fingerprint reporting stay reuse-compatible).
struct ReuseRangeParallelStatistics {
  std::size_t tracePassCount{};
  std::size_t rayCount{};
  std::size_t totalRayPointCount{};
  std::size_t rayCacheBytes{};
  SingleFrequencyTimings phaseTotals;
  double wallSeconds{};
  bool cacheFingerprintVerified{};
  std::uint64_t cacheFingerprintBefore{};
  std::uint64_t cacheFingerprintAfter{};
  std::vector<std::uint64_t> sourceCacheFingerprintsBefore;
  std::vector<std::uint64_t> sourceCacheFingerprintsAfter;
  std::size_t requestedRangeWorkers{};
  std::size_t effectiveRangeWorkers{};
  std::size_t requestedTraceWorkerCount{1U};
  std::size_t effectiveTraceWorkerCount{1U};
  std::vector<std::vector<double>> traceWorkerSecondsBySource;
  std::size_t projectionBudgetBytes{};
  std::size_t projectionBufferPeakBytes{};
  std::size_t projectionBytesPerFrequency{};
  std::size_t projectionBatchFrequencyCapacity{};
  std::size_t projectionBatchCount{};
  std::size_t projectedRayFrequencyPairs{};
  std::vector<std::size_t> projectionBatchFrequencyCounts;
};

// Called once per source, in SimulationCase::sources() order. The broadband
// workspace is source-local and valid only for the duration of the callback;
// consumers should append its zero-copy frequency views synchronously.
using FusedArrivalSourceConsumer = std::function<void(
    std::size_t sourceIndex, const BroadbandArrivalWorkspace& workspace)>;

// Calls are ordered by source, then by the first frequency index. The
// workspace has only the current batch's lanes and is valid during delivery.
using FusedArrivalBatchConsumer = std::function<void(
    std::size_t sourceIndex, std::size_t firstFrequencyIndex,
    const BroadbandArrivalWorkspace& workspace)>;

// Move-capable variant transferring ownership of each completed ARR batch
// workspace to the consumer (e.g., an asynchronous HDF5 writer thread).
using FusedArrivalOwnedBatchConsumer = std::function<void(
    std::size_t sourceIndex, std::size_t firstFrequencyIndex,
    BroadbandArrivalWorkspace&& workspace)>;

// Production RayReuse TL/ARR orchestration. Trace each source's fan once.
// Multiple range workers read shared, bounded frequency-batch projections;
// a single worker projects and consumes one ray's frequency lanes at a time.
// Scaling and delivery finish before the projection capacities are reused.
// Shared range/depth partitioning preserves each cell's serial ray order.
class ReuseRangeParallelSolver {
 public:
  // Direct accumulation entry: no tracing, no scaling, no cache mutation, and
  // no consumer. `sourceCache` must be a frozen fan for the first source, with
  // compatible geometry and any activity-dependent projection inputs. Runs the
  // same projection buffer, frequency batches, receiver partitions, and kernels
  // as solveStreaming, keeping the raw unscaled lanes.
  [[nodiscard]] static FusedAccumulationResult accumulateFrequencies(
      const SimulationCase& simulation, const RayPathCache& sourceCache,
      double epsilonMultiplier, double loopRange,
      CartesianCervenySettings influenceSettings = {},
      ReuseRangeParallelExecutionSettings executionSettings = {});

  // Intensity counterpart of accumulateFrequencies for incoherent and
  // semi-coherent runs. Callers select this entry to match the run mode (as
  // solveStreaming does), receiving the raw double-lane
  // FusedIntensityWorkspace.
  [[nodiscard]] static FusedIntensityAccumulationResult
  accumulateFrequenciesIntensity(
      const SimulationCase& simulation, const RayPathCache& sourceCache,
      double epsilonMultiplier, double loopRange,
      CartesianCervenySettings influenceSettings = {},
      ReuseRangeParallelExecutionSettings executionSettings = {});

  // Projects one frozen source cache through bounded batches into all-frequency
  // Arrival lanes. Every pair is projected once, regardless of range workers.
  // This source-aware entry does not require the TL single-source gate, so
  // multi-source arrival runs can stream one source at a time.
  [[nodiscard]] static FusedArrivalAccumulationResult
  accumulateArrivalFrequencies(
      const SimulationCase& simulation, const RayPathCache& sourceCache,
      std::size_t sourceIndex, CartesianCervenySettings influenceSettings = {},
      ReuseRangeParallelExecutionSettings executionSettings = {});

  // Trace one source, accumulate all frequencies into one broadband
  // workspace, consume it, then release both workspace and cache before
  // advancing to the next source.
  [[nodiscard]] static ArrivalSolverStatistics solveArrivalStreaming(
      const SimulationCase& simulation,
      const FusedArrivalSourceConsumer& consumer,
      CartesianCervenySettings influenceSettings = {},
      bool verifyCacheFingerprint = false,
      ReuseRangeParallelExecutionSettings executionSettings = {});

  [[nodiscard]] static ArrivalSolverStatistics solveArrivalBatches(
      const SimulationCase& simulation,
      const FusedArrivalBatchConsumer& consumer,
      CartesianCervenySettings influenceSettings = {},
      bool verifyCacheFingerprint = false,
      ReuseRangeParallelExecutionSettings executionSettings = {});

  [[nodiscard]] static ArrivalSolverStatistics solveArrivalBatchesOwned(
      const SimulationCase& simulation,
      const FusedArrivalOwnedBatchConsumer& consumer,
      CartesianCervenySettings influenceSettings = {},
      bool verifyCacheFingerprint = false,
      ReuseRangeParallelExecutionSettings executionSettings = {});

  // Production entry; mirrors ReuseSerialSolver::solveStreaming semantics
  // (consumer invoked per frequency index after that frequency's scale).
  [[nodiscard]] static ReuseRangeParallelStatistics solveStreaming(
      const SimulationCase& simulation, double epsilonMultiplier,
      double loopRange, const RayReuseFrequencyConsumer& consumer,
      CartesianCervenySettings influenceSettings = {},
      bool verifyCacheFingerprint = false,
      ReuseRangeParallelExecutionSettings executionSettings = {});
};

}  // namespace swift_ray::grid
