#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "swift_ray/core/cache/ray_path_cache.hpp"
#include "swift_ray/core/field/arrival_workspace.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
#include "swift_ray/grid/single_frequency_solver.hpp"
#include "swift_ray/grid/range_projection_statistics.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;

struct ArrivalSolverStatistics {
  std::size_t frequencyCount{};
  std::size_t rayCount{};
  std::size_t projectedRayCount{};
  std::size_t totalRayPointCount{};
  std::size_t candidateCount{};
  std::size_t saturatedCellCount{};
  // Peak single-source frozen cache bytes (maximum over sources), or peak
  // bounded wave-buffer bytes for solveNonReuseStreaming.
  std::size_t peakRayCacheBytes{};
  // Sum of simultaneously held frozen cache storage (counted once per cache),
  // or peak bounded wave-buffer bytes for solveNonReuseStreaming.
  std::size_t peakResidentRayCacheBytes{};
  // Largest solver job's retained workspace capacity (all sources at a
  // frequency, or the source-local range workspace and any active batch).
  std::size_t peakArrivalWorkspaceBytes{};
  // Maximum possible live capacity over worker, queue, and async writer overlap.
  // For serial reuse / non-reuse this equals peakArrivalWorkspaceBytes; for
  // range reuse it scales by min(arrivalWorkspacePipelineDepth,
  // totalSubmittedBatches) with saturation; for frequency reuse it accounts
  // for active workers, bounded queue, and caller overlap.
  std::size_t arrivalWorkspaceLiveUpperBoundBytes{};
  // Frequency reuse: bounded completed queue, plus one result per active
  // worker and one held by the caller. Queue values are zero for serial.
  std::size_t requestedFrequencyWorkerCount{};
  std::size_t effectiveFrequencyWorkerCount{};
  std::size_t outputQueueCapacity{};
  std::size_t peakQueuedResults{};
  // Range reuse only. Effective workers are limited by the receiver partition axis.
  std::size_t requestedRangeWorkers{};
  std::size_t effectiveRangeWorkers{};
  // Range reuse only, in source order; buffers are released between sources.
  std::vector<RangeProjectionStatistics> rangeProjectionBySource;
  double traceSeconds{};
  // Summed per-ray projection / influence durations, excluding workspace and
  // kernel construction. Frequency-parallel runs sum across worker threads.
  // Range reuse with multiple workers reports summed batch phase wall times,
  // including thread and projector/kernel preparation. One range worker sums
  // per-ray durations, with batch SSP preparation included in projection.
  double projectSeconds{};
  std::size_t preparedSspCount{};
  double preparedSspSeconds{};
  double rangeWorkerLaunchSeconds{};
  double rangeKernelSetupSeconds{};
  std::size_t rangePreparedBeamRays{};
  std::size_t rangePeakSharedBeamBytes{};
  double rangeSharedBeamPreparationSeconds{};
  double influenceSeconds{};
  double consumeSeconds{};
  bool cacheFingerprintVerified{};
  // Trace-worker statistics: one per-source group for Serial/Frequency Reuse
  // runs, and Nfreq appended groups for non-reuse runs that re-trace per
  // frequency.
  std::size_t requestedTraceWorkerCount{1U};
  std::size_t effectiveTraceWorkerCount{1U};
  std::vector<std::vector<double>> traceWorkerSecondsBySource;
  // First-source fingerprints (identical to the per-source vectors at
  // index 0); retained so single-source output is unchanged.
  // Non-reuse reports the first frequency's fingerprints and verifies every pass.
  std::uint64_t cacheFingerprintBefore{};
  std::uint64_t cacheFingerprintAfter{};
  // Per-source fingerprints, one entry per SimulationCase::sources() entry.
  std::vector<std::uint64_t> sourceCacheFingerprintsBefore;
  std::vector<std::uint64_t> sourceCacheFingerprintsAfter;
};

// Receives one frequency's per-source product state. Both vectors are indexed
// by SimulationCase::sources() order (depth ascending) and sized
// sourceCount(); the caches stay frozen and the workspaces are
// frequency-local. Workspace references are valid only during the callback.
using FrozenFrequencyArrivalConsumer = std::function<void(
    std::size_t frequencyIndex, const std::vector<RayPathCache>& caches,
    const std::vector<ArrivalWorkspace>& workspaces)>;

// Receives one frequency's per-source arrival workspaces without materializing
// full per-source RayPathCache vectors (bounded streaming ray buffer only).
// Workspace references are valid only during the callback.
using StreamingFrequencyArrivalConsumer = std::function<void(
    std::size_t frequencyIndex,
    const std::vector<ArrivalWorkspace>& workspaces)>;

class ArrivalSolver {
 public:
  [[nodiscard]] static ArrivalSolverStatistics solve(
      const SimulationCase& simulation,
      const FrozenFrequencyArrivalConsumer& consumer, bool verifyCache = false,
      RayFanTraceSettings traceSettings = {});
  [[nodiscard]] static ArrivalSolverStatistics solveNonReuse(
      const SimulationCase& simulation,
      const FrozenFrequencyArrivalConsumer& consumer, bool verifyCache = false,
      RayFanTraceSettings traceSettings = {});
  [[nodiscard]] static ArrivalSolverStatistics solveNonReuseStreaming(
      const SimulationCase& simulation,
      const StreamingFrequencyArrivalConsumer& consumer,
      RayFanTraceSettings traceSettings = {});
  [[nodiscard]] static ArrivalSolverStatistics solveFrequency(
      const SimulationCase& simulation,
      const FrozenFrequencyArrivalConsumer& consumer, std::size_t workerCount,
      bool verifyCache = false, RayFanTraceSettings traceSettings = {},
      std::size_t outputQueueCapacity = 2U);
};

}  // namespace swift_ray::grid
