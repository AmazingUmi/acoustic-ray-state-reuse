#include "swift_ray/grid/reuse_frequency_parallel_solver.hpp"
#include "swift_ray/grid/reuse_serial_solver.hpp"
#include "bounded_frequency_executor.hpp"

#include <algorithm>
#include <chrono>
#include <complex>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "swift_ray/core/error.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;
namespace {

using Clock = std::chrono::steady_clock;

struct CompletedFrequency {
  // Per-source workspace sequence for the frequency, indexed by
  // SimulationCase::sources() order.
  std::vector<FrequencyWorkspace> workspaces;
  SingleFrequencyTimings timings;
};

[[nodiscard]] double elapsedSeconds(Clock::time_point begin,
                                    Clock::time_point end) {
  return std::chrono::duration<double>(end - begin).count();
}

void accumulateProjectionTimings(SingleFrequencyTimings& total,
                                 const SingleFrequencyTimings& value) {
  total.projectSeconds += value.projectSeconds;
  total.preparedSspCount += value.preparedSspCount;
  total.preparedSspSeconds += value.preparedSspSeconds;
  total.influenceSeconds += value.influenceSeconds;
  total.scaleSeconds += value.scaleSeconds;
  accumulateCartesianCervenyStatistics(total.influenceStatistics,
                                       value.influenceStatistics);
}

[[nodiscard]] std::size_t checkedMultiply(std::size_t left, std::size_t right,
                                          const char* message) {
  if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
    throw ValidationError(message);
  }
  return left * right;
}

[[nodiscard]] std::size_t checkedAdd(std::size_t left, std::size_t right,
                                     const char* message) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    throw ValidationError(message);
  }
  return left + right;
}

[[nodiscard]] std::size_t workspaceBytes(const SimulationCase& simulation) {
  const std::size_t cellCount =
      checkedMultiply(simulation.receivers().receiversPerRange(),
                      simulation.receivers().rangeCount(),
                      "frequency workspace cell count overflows size_t");
  const std::size_t bytesPerCell =
      fieldAccumulationKind(simulation.runMode()) ==
              FieldAccumulationKind::Intensity
          ? sizeof(std::complex<double>) + sizeof(double)
          : sizeof(std::complex<double>);
  return checkedMultiply(cellCount, bytesPerCell,
                         "frequency workspace byte count overflows size_t");
}

[[nodiscard]] std::size_t estimatedPeakBytes(std::size_t rayCacheBytes,
                                             std::size_t workspaceByteCount,
                                             std::size_t frequencyCount,
                                             std::size_t activeFrequencyLimit,
                                             std::size_t queueCapacity) {
  const std::size_t simultaneousWorkspaceCount = std::min(
      frequencyCount,
      checkedAdd(checkedAdd(activeFrequencyLimit, queueCapacity,
                            "Frequency Reuse workspace count overflows size_t"),
                 1U,
                 "Frequency Reuse consumer workspace count overflows size_t"));
  return checkedAdd(
      rayCacheBytes,
      checkedMultiply(
          simultaneousWorkspaceCount, workspaceByteCount,
          "Frequency Reuse workspace memory estimate overflows size_t"),
      "Frequency Reuse peak memory estimate overflows size_t");
}

}  // namespace

ReuseFrequencyParallelStatistics ReuseFrequencyParallelSolver::solveStreaming(
    const SimulationCase& simulation, double epsilonMultiplier,
    double loopRange, const RayReuseFrequencyConsumer& consumer,
    ReuseFrequencyParallelSettings settings, CartesianCervenySettings influenceSettings,
    bool verifyCacheFingerprint) {
  if (!consumer) {
    throw ValidationError(
        "Frequency Reuse frequency consumer must be callable");
  }
  if (settings.workerCount == 0U) {
    throw ValidationError("Frequency Reuse worker count must be positive");
  }
  if (settings.outputQueueCapacity == 0U) {
    throw ValidationError(
        "Frequency Reuse output queue capacity must be positive");
  }
  if (settings.outputQueueCapacity > 2U) {
    throw ValidationError(
        "Frequency Reuse output queue capacity must be 1 or 2");
  }

  // With one active frequency worker there is no frequency parallelism to
  // schedule. Use the serial solver, including its immediate delivery and
  // one-frequency workspace lifetime, without a worker or output queue.
  if (std::min(settings.workerCount, simulation.frequencies().size()) == 1U) {
    ReuseFrequencyParallelStatistics statistics;
    statistics.requestedWorkerCount = settings.workerCount;
    statistics.activeFrequencyLimit = 1U;
    statistics.frequencyTimings.resize(simulation.frequencies().size());
    const auto serial = ReuseSerialSolver::solveStreaming(
        simulation, epsilonMultiplier, loopRange,
        [&](std::size_t index, std::vector<FrequencyWorkspace>&& workspaces,
            const SingleFrequencyTimings& timings) {
          statistics.frequencyTimings[index] = timings;
          consumer(index, std::move(workspaces), timings);
        },
        influenceSettings, verifyCacheFingerprint, settings.traceSettings);
    statistics.tracePassCount = serial.tracePassCount;
    statistics.rayCount = serial.rayCount;
    statistics.totalRayPointCount = serial.totalRayPointCount;
    statistics.rayCacheBytes = serial.rayCacheBytes;
    statistics.estimatedWorkspaceBytes = checkedMultiply(
        workspaceBytes(simulation), simulation.sourceCount(),
        "Frequency Reuse frequency workspace bytes overflows size_t");
    statistics.estimatedPeakMemoryBytes = checkedAdd(
        serial.rayCacheBytes, statistics.estimatedWorkspaceBytes,
        "Frequency Reuse peak memory estimate overflows size_t");
    statistics.phaseTotals = serial.phaseTotals;
    statistics.wallSeconds = serial.wallSeconds;
    statistics.cacheFingerprintVerified = serial.cacheFingerprintVerified;
    statistics.cacheFingerprintBefore = serial.cacheFingerprintBefore;
    statistics.cacheFingerprintAfter = serial.cacheFingerprintAfter;
    statistics.sourceCacheFingerprintsBefore = serial.sourceCacheFingerprintsBefore;
    statistics.sourceCacheFingerprintsAfter = serial.sourceCacheFingerprintsAfter;
    statistics.requestedTraceWorkerCount = serial.requestedTraceWorkerCount;
    statistics.effectiveTraceWorkerCount = serial.effectiveTraceWorkerCount;
    statistics.traceWorkerSecondsBySource = serial.traceWorkerSecondsBySource;
    return statistics;
  }

  const Clock::time_point wallBegin = Clock::now();
  // One frozen cache per source, owned by this orchestration layer; frequency
  // workers read the vector as const.
  const std::vector<RayFanTraceResult> sourceTraces =
      swift_ray::core::RayFanTracer::traceAllSourceFans(simulation,
                                                settings.traceSettings);
  const std::size_t sourceCount = sourceTraces.size();
  std::size_t totalRayCount = 0U;
  std::size_t totalRayPointCount = 0U;
  std::size_t totalCacheBytes = 0U;
  double traceSeconds = 0.0;
  for (const RayFanTraceResult& trace : sourceTraces) {
    totalRayCount += trace.cache.size();
    totalRayPointCount += trace.totalRayPointCount;
    totalCacheBytes += trace.cache.memoryFootprintBytes();
    traceSeconds += trace.traceSeconds;
  }
  const std::size_t frequencyCount = simulation.frequencies().size();
  const std::size_t effectiveQueueCapacity =
      std::min(settings.outputQueueCapacity, frequencyCount);
  // One frequency product now spans every source's workspace.
  const std::size_t frequencyWorkspaceBytes = checkedMultiply(
      workspaceBytes(simulation), sourceCount,
      "Frequency Reuse frequency workspace bytes overflows size_t");
  const std::size_t activeFrequencyLimit = std::min(frequencyCount, settings.workerCount);

  ReuseFrequencyParallelStatistics statistics;
  statistics.tracePassCount = sourceCount;
  statistics.rayCount = totalRayCount;
  statistics.totalRayPointCount = totalRayPointCount;
  statistics.rayCacheBytes = totalCacheBytes;
  statistics.requestedWorkerCount = settings.workerCount;
  statistics.activeFrequencyLimit = activeFrequencyLimit;
  statistics.outputQueueCapacity = effectiveQueueCapacity;
  statistics.estimatedWorkspaceBytes = frequencyWorkspaceBytes;
  statistics.estimatedPeakMemoryBytes = estimatedPeakBytes(
      totalCacheBytes, frequencyWorkspaceBytes, frequencyCount,
      activeFrequencyLimit, effectiveQueueCapacity);
  statistics.phaseTotals.traceSeconds = traceSeconds;
  // Trace-worker statistics recorded from the assembled per-source traces.
  statistics.traceWorkerSecondsBySource.reserve(sourceCount);
  for (const RayFanTraceResult& trace : sourceTraces) {
    statistics.requestedTraceWorkerCount = trace.requestedWorkerCount;
    statistics.effectiveTraceWorkerCount = trace.effectiveWorkerCount;
    statistics.traceWorkerSecondsBySource.push_back(trace.workerSeconds);
  }
  statistics.frequencyTimings.resize(frequencyCount);
  statistics.cacheFingerprintVerified = verifyCacheFingerprint;
  if (verifyCacheFingerprint) {
    statistics.sourceCacheFingerprintsBefore.reserve(sourceCount);
    for (const RayFanTraceResult& trace : sourceTraces) {
      statistics.sourceCacheFingerprintsBefore.push_back(
          trace.cache.contentFingerprint());
    }
    statistics.cacheFingerprintBefore =
        statistics.sourceCacheFingerprintsBefore.front();
  }

  const auto execution = detail::executeFrequencies(
      frequencyCount, activeFrequencyLimit, effectiveQueueCapacity,
      detail::FrequencyDeliveryOrder::Completion,
      [&](std::size_t frequencyIndex) {
        CompletedFrequency result;
        result.workspaces.reserve(sourceCount);
        for (std::size_t sourceIndex = 0U; sourceIndex < sourceCount; ++sourceIndex) {
          auto sourceResult = SingleFrequencySolver::solveFrequencyFromSourceCache(
              simulation, simulation.frequencies().values()[frequencyIndex],
              sourceTraces[sourceIndex].cache, sourceIndex, epsilonMultiplier,
              loopRange, influenceSettings);
          accumulateProjectionTimings(result.timings, sourceResult.timings);
          result.workspaces.push_back(std::move(sourceResult.workspace));
        }
        return result;
      },
      [&](std::size_t index, CompletedFrequency&& completed) {
        statistics.frequencyTimings[index] = completed.timings;
        accumulateProjectionTimings(statistics.phaseTotals, completed.timings);
        consumer(index, std::move(completed.workspaces), completed.timings);
      });

  if (verifyCacheFingerprint) {
    statistics.sourceCacheFingerprintsAfter.reserve(sourceCount);
    for (const RayFanTraceResult& trace : sourceTraces) {
      statistics.sourceCacheFingerprintsAfter.push_back(
          trace.cache.contentFingerprint());
    }
    statistics.cacheFingerprintAfter =
        statistics.sourceCacheFingerprintsAfter.front();
    if (statistics.sourceCacheFingerprintsAfter !=
        statistics.sourceCacheFingerprintsBefore) {
      throw ValidationError("Frequency Reuse modified the frozen ray cache");
    }
  }
  statistics.peakQueuedResults = execution.peakQueuedResults;
  statistics.wallSeconds = elapsedSeconds(wallBegin, Clock::now());
  return statistics;
}

}  // namespace swift_ray::grid
