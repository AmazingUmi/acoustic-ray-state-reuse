#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "swift_ray/core/field/cartesian_cerveny_influence.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
#include "swift_ray/grid/ray_reuse_frequency_consumer.hpp"
#include "swift_ray/grid/single_frequency_solver.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;

struct ReuseFrequencyParallelSettings {
  std::size_t workerCount{1U};
  std::size_t outputQueueCapacity{2U};
  // Fan-tracing worker settings; orthogonal to the frequency worker count above.
  RayFanTraceSettings traceSettings{};
};

struct ReuseFrequencyParallelStatistics {
  // Per-source fan trace count (NSz for Frequency Reuse; 1 when NSz == 1).
  std::size_t tracePassCount{};
  std::size_t rayCount{};
  std::size_t totalRayPointCount{};
  // Sum of the per-source frozen cache bytes.
  std::size_t rayCacheBytes{};
  std::size_t requestedWorkerCount{};
  std::size_t activeFrequencyLimit{};
  // Zero when one effective worker delegates directly to the serial solver.
  std::size_t outputQueueCapacity{};
  std::size_t peakQueuedResults{};
  // Bytes for one frequency's full per-source workspace sequence.
  std::size_t estimatedWorkspaceBytes{};
  // Cache plus active workers, queued results, and one consumer-held result,
  // capped by the total frequency count.
  std::size_t estimatedPeakMemoryBytes{};
  SingleFrequencyTimings phaseTotals;
  std::vector<SingleFrequencyTimings> frequencyTimings;
  double wallSeconds{};
  bool cacheFingerprintVerified{};
  // First-source fingerprints (identical to the per-source vectors at
  // index 0); retained so single-source PRT/statistics output is unchanged.
  std::uint64_t cacheFingerprintBefore{};
  std::uint64_t cacheFingerprintAfter{};
  // Per-source fingerprints, one entry per SimulationCase::sources() entry.
  std::vector<std::uint64_t> sourceCacheFingerprintsBefore;
  std::vector<std::uint64_t> sourceCacheFingerprintsAfter;
  std::size_t requestedTraceWorkerCount{1U};
  std::size_t effectiveTraceWorkerCount{1U};
  std::vector<std::vector<double>> traceWorkerSecondsBySource;
};

class ReuseFrequencyParallelSolver {
 public:
  [[nodiscard]] static ReuseFrequencyParallelStatistics solveStreaming(
      const SimulationCase& simulation, double epsilonMultiplier,
      double loopRange, const RayReuseFrequencyConsumer& consumer,
      ReuseFrequencyParallelSettings settings = {},
      CartesianCervenySettings influenceSettings = {},
      bool verifyCacheFingerprint = false);
};

}  // namespace swift_ray::grid
