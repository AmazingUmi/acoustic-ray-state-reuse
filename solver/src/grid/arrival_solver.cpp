#include "swift_ray/grid/arrival_solver.hpp"
#include "bounded_frequency_executor.hpp"
#include "whole_ray_projection.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/frequency_projector.hpp"
#include "swift_ray/core/field/geometric_gaussian_influence.hpp"
#include "swift_ray/core/field/geometric_hat_influence.hpp"
#include "swift_ray/grid/single_frequency_solver.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;
namespace {
using Clock = std::chrono::steady_clock;
void validateArrivalSimulation(const SimulationCase& simulation) {
  if (simulation.runMode() != SimulationRunMode::Arrivals) {
    throw ValidationError(
        "arrival solver requires arrivals mode");
  }
  validateGridArrivalReceiverRanges(simulation.receivers());
}
double elapsed(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double>(end - begin).count();
}
struct ProjectionTimings {
  double projectSeconds{};
  double preparedSspSeconds{};
  double influenceSeconds{};
};
std::size_t checkedAdd(std::size_t a, std::size_t b, const char* label) {
  if (b > std::numeric_limits<std::size_t>::max() - a)
    throw ValidationError(label);
  return a + b;
}
std::size_t workspaceBytes(const std::vector<ArrivalWorkspace>& workspaces) {
  std::size_t bytes = workspaces.capacity() * sizeof(ArrivalWorkspace);
  for (const auto& workspace : workspaces) {
    bytes = checkedAdd(bytes, workspace.allocatedCellStorageBytes(),
                       "arrival workspace bytes");
  }
  return bytes;
}

void recordWorkspaces(ArrivalSolverStatistics& stats,
                      const std::vector<ArrivalWorkspace>& workspaces) {
  for (const auto& workspace : workspaces) {
    stats.candidateCount = checkedAdd(stats.candidateCount,
        workspace.candidateCount(), "arrival candidate count");
    stats.saturatedCellCount = checkedAdd(stats.saturatedCellCount,
        workspace.saturatedCellCount(), "arrival saturated-cell count");
  }
  stats.peakArrivalWorkspaceBytes =
      std::max(stats.peakArrivalWorkspaceBytes, workspaceBytes(workspaces));
  stats.arrivalWorkspaceLiveUpperBoundBytes = stats.peakArrivalWorkspaceBytes;
}

// Per-source fan trace batch: every per-source fan, worker timing summary, and
// arrival-specific abnormal-termination diagnostic comes from
// swift_ray::core::RayFanTracer::traceSourceFan. The batch owns one
// RayFanTraceResult per source; `caches` moves the frozen geometry out of them
// so the const consumer surface keeps a flat RayPathCache vector.
struct ArrivalTraceBatch {
  std::vector<RayFanTraceResult> traces;
  std::vector<RayPathCache> caches;
  std::size_t totalRayPointCount{};
  double traceSeconds{};
  std::size_t peakRayCacheBytes{};
  std::size_t residentRayCacheBytes{};
};

ArrivalTraceBatch traceAllSourceCaches(const SimulationCase& simulation,
    RayFanTraceSettings traceSettings,
    std::optional<double> activityFrequency = std::nullopt) {
  ArrivalTraceBatch batch;
  batch.traces.reserve(simulation.sourceCount());
  batch.caches.reserve(simulation.sourceCount());
  const auto traceBegin = Clock::now();
  for (std::size_t sourceIndex = 0U; sourceIndex < simulation.sourceCount();
       ++sourceIndex) {
    RayFanTraceResult trace = swift_ray::core::RayFanTracer::traceSourceFan(
        simulation, sourceIndex, traceSettings, RayFanTraceProduct::Arrival,
        activityFrequency);
    for (const RayPath& path : trace.cache.paths()) {
      batch.totalRayPointCount = checkedAdd(
          batch.totalRayPointCount, path.points.size(), "arrival point count");
    }
    const auto cacheBytes = trace.cache.memoryFootprintBytes();
    batch.peakRayCacheBytes = std::max(batch.peakRayCacheBytes, cacheBytes);
    batch.residentRayCacheBytes = checkedAdd(
        batch.residentRayCacheBytes, cacheBytes, "arrival cache bytes");
    batch.traces.push_back(std::move(trace));
  }
  batch.traceSeconds = elapsed(traceBegin, Clock::now());
  for (RayFanTraceResult& trace : batch.traces) {
    batch.caches.push_back(std::move(trace.cache));
  }
  return batch;
}

// Records the trace-worker statistics of one trace batch. Non-reuse runs call
// this once per frequency batch (worker second groups accumulate in order);
// the requested/effective counts are identical across batches, so only the
// first assignment is kept.
void recordTraceWorkerStatistics(ArrivalSolverStatistics& stats,
                                 const ArrivalTraceBatch& batch) {
  if (stats.traceWorkerSecondsBySource.empty()) {
    stats.requestedTraceWorkerCount = batch.traces.front().requestedWorkerCount;
    stats.effectiveTraceWorkerCount = batch.traces.front().effectiveWorkerCount;
  }
  for (const RayFanTraceResult& trace : batch.traces) {
    stats.traceWorkerSecondsBySource.push_back(trace.workerSeconds);
  }
}

ArrivalWorkspace projectArrivals(const SimulationCase& simulation,
                                 const RayPathCache& cache,
                                 double frequency, std::size_t sourceIndex,
                                 const FrequencyProjector& projector,
                                 const FrequencySspPrepared& prepared,
                                 WholeRayProjection& projection,
                                 const GeometricHatInfluence& hat,
                                 const GeometricGaussianInfluence& gaussian,
                                 std::size_t& projectedCount,
                                 ProjectionTimings& timings) {
  const Source& source = simulation.sources().at(sourceIndex);
  ArrivalWorkspace workspace(frequency, simulation.receivers());
  for (const RayPath& path : cache.paths()) {
    const auto projectBegin = Clock::now();
    const double sourceAmplitude =
        source.amplitude *
        simulation.sourceBeamPattern().amplitudeForLaunchAngle(
            path.launchAngle);
    if (!std::isfinite(sourceAmplitude) || sourceAmplitude < 0.0)
      throw ValidationError(
          "source beam pattern produced an invalid arrival amplitude");
    const RayFrequencyState& state =
        projection.project(projector, prepared, path, sourceAmplitude);
    const auto projectEnd = Clock::now();
    if (simulation.beamFamily() == BeamFamily::GeometricGaussian)
      gaussian.accumulateArrivals(workspace, path, state,
                                  simulation.launchFanPlan().launchAngleStep);
    else
      hat.accumulateArrivals(workspace, path, state,
                             simulation.launchFanPlan().launchAngleStep);
    timings.projectSeconds += elapsed(projectBegin, projectEnd);
    timings.influenceSeconds += elapsed(projectEnd, Clock::now());
    ++projectedCount;
  }
  return workspace;
}

std::vector<ArrivalWorkspace> projectAllSourceArrivals(
    const SimulationCase& simulation, const std::vector<RayPathCache>& caches,
    std::size_t frequencyIndex, std::size_t& projectedCount,
    ProjectionTimings& timings) {
  const double frequency = simulation.frequencies().values().at(frequencyIndex);
  const auto prepareBegin = Clock::now();
  const FrequencyProjector projector(simulation.environment());
  const auto prepared = projector.prepare(frequency);
  WholeRayProjection projection(ProjectionTail::ElideInactive);
  timings.preparedSspSeconds = elapsed(prepareBegin, Clock::now());
  timings.projectSeconds += timings.preparedSspSeconds;
  const GeometricHatInfluence hat(simulation.receivers(),
                                  simulation.cervenyCoordinateSystem(),
                                  simulation.sourceGeometry());
  const GeometricGaussianInfluence gaussian(simulation.receivers(),
                                             simulation.sourceGeometry());
  std::vector<ArrivalWorkspace> workspaces;
  workspaces.reserve(caches.size());
  for (std::size_t sourceIndex = 0U; sourceIndex < caches.size();
       ++sourceIndex) {
    workspaces.push_back(projectArrivals(simulation, caches[sourceIndex],
        frequency, sourceIndex, projector, *prepared, projection, hat,
        gaussian, projectedCount, timings));
  }
  return workspaces;
}

void verifySourceFingerprints(
    const std::vector<RayPathCache>& caches,
    const std::vector<std::uint64_t>& fingerprintsBefore,
    const char* failureMessage) {
  for (std::size_t sourceIndex = 0U; sourceIndex < caches.size();
       ++sourceIndex) {
    if (caches[sourceIndex].contentFingerprint() !=
        fingerprintsBefore[sourceIndex]) {
      throw ValidationError(failureMessage);
    }
  }
}
}  // namespace

ArrivalSolverStatistics ArrivalSolver::solve(
    const SimulationCase& simulation,
    const FrozenFrequencyArrivalConsumer& consumer, bool verifyCache,
    RayFanTraceSettings traceSettings) {
  validateArrivalSimulation(simulation);
  const BeamFamily beamFamily = simulation.beamFamily();
  if (!consumer)
    throw ValidationError("arrival solver requires a frequency consumer");
  if (beamFamily != BeamFamily::GeometricHat &&
      beamFamily != BeamFamily::GeometricGaussian)
    throw ValidationError(
        "arrival solver supports only geometric beam families");
  // One frozen cache per source, reused across every frequency; the cache
  // vector is owned by this solver and consumed as const.
  ArrivalTraceBatch batch = traceAllSourceCaches(simulation, traceSettings);
  const std::vector<RayPathCache>& caches = batch.caches;
  ArrivalSolverStatistics stats;
  stats.traceSeconds = batch.traceSeconds;
  recordTraceWorkerStatistics(stats, batch);
  std::size_t rayCount = 0U;
  for (const RayPathCache& cache : caches) rayCount += cache.size();
  stats.rayCount = rayCount;
  stats.totalRayPointCount = batch.totalRayPointCount;
  stats.peakRayCacheBytes = batch.peakRayCacheBytes;
  stats.peakResidentRayCacheBytes = batch.residentRayCacheBytes;
  if (verifyCache) {
    stats.cacheFingerprintVerified = true;
    stats.sourceCacheFingerprintsBefore.reserve(caches.size());
    for (const RayPathCache& cache : caches)
      stats.sourceCacheFingerprintsBefore.push_back(cache.contentFingerprint());
    stats.cacheFingerprintBefore = stats.sourceCacheFingerprintsBefore.front();
  }
  for (std::size_t fi = 0U; fi < simulation.frequencies().size(); ++fi) {
    ProjectionTimings timings;
    const auto workspaces =
        projectAllSourceArrivals(simulation, caches, fi, stats.projectedRayCount, timings);
    stats.projectSeconds += timings.projectSeconds;
    ++stats.preparedSspCount;
    stats.preparedSspSeconds += timings.preparedSspSeconds;
    stats.influenceSeconds += timings.influenceSeconds;
    recordWorkspaces(stats, workspaces);
    const auto consumeBegin = Clock::now();
    consumer(fi, caches, workspaces);
    stats.consumeSeconds += elapsed(consumeBegin, Clock::now());
    ++stats.frequencyCount;
  }
  if (verifyCache) {
    stats.sourceCacheFingerprintsAfter.reserve(caches.size());
    for (const RayPathCache& cache : caches)
      stats.sourceCacheFingerprintsAfter.push_back(cache.contentFingerprint());
    stats.cacheFingerprintAfter = stats.sourceCacheFingerprintsAfter.front();
    if (stats.sourceCacheFingerprintsAfter !=
        stats.sourceCacheFingerprintsBefore)
      throw ValidationError("arrival projection modified the frozen ray cache");
  }
  return stats;
}

ArrivalSolverStatistics ArrivalSolver::solveNonReuse(
    const SimulationCase& simulation,
    const FrozenFrequencyArrivalConsumer& consumer, bool verifyCache,
    RayFanTraceSettings traceSettings) {
  validateArrivalSimulation(simulation);
  const BeamFamily beamFamily = simulation.beamFamily();
  if (!consumer)
    throw ValidationError("arrival solver requires a frequency consumer");
  if (beamFamily != BeamFamily::GeometricHat &&
      beamFamily != BeamFamily::GeometricGaussian)
    throw ValidationError(
        "arrival solver supports only geometric beam families");
  ArrivalSolverStatistics stats;
  for (std::size_t fi = 0U; fi < simulation.frequencies().size(); ++fi) {
    // Non-reuse: every frequency re-traces every source's fan (Nfreq x NSz
    // trace passes) and supplies frozen per-source caches to the consumer.
    const auto traceBegin = Clock::now();
    ArrivalTraceBatch batch = traceAllSourceCaches(
        simulation, traceSettings, simulation.frequencies().values()[fi]);
    recordTraceWorkerStatistics(stats, batch);
    const std::vector<RayPathCache>& caches = batch.caches;
    std::vector<std::uint64_t> fingerprintsBefore;
    if (verifyCache) {
      fingerprintsBefore.reserve(caches.size());
      for (const RayPathCache& cache : caches)
        fingerprintsBefore.push_back(cache.contentFingerprint());
      if (fi == 0U) {
        stats.cacheFingerprintVerified = true;
        stats.sourceCacheFingerprintsBefore = fingerprintsBefore;
        stats.cacheFingerprintBefore = fingerprintsBefore.front();
      }
    }
    stats.traceSeconds += elapsed(traceBegin, Clock::now());
    for (const RayPathCache& cache : caches) stats.rayCount += cache.size();
    stats.peakRayCacheBytes =
        std::max(stats.peakRayCacheBytes, batch.peakRayCacheBytes);
    stats.peakResidentRayCacheBytes =
        std::max(stats.peakResidentRayCacheBytes, batch.residentRayCacheBytes);
    stats.totalRayPointCount =
        checkedAdd(stats.totalRayPointCount, batch.totalRayPointCount,
                   "arrival point count");
    std::size_t projected = 0U;
    ProjectionTimings timings;
    std::vector<ArrivalWorkspace> workspaces =
        projectAllSourceArrivals(simulation, caches, fi, projected,
                                 timings);
    stats.projectSeconds += timings.projectSeconds;
    ++stats.preparedSspCount;
    stats.preparedSspSeconds += timings.preparedSspSeconds;
    stats.influenceSeconds += timings.influenceSeconds;
    stats.projectedRayCount += projected;
    recordWorkspaces(stats, workspaces);
    const auto consumeBegin = Clock::now();
    consumer(fi, caches, workspaces);
    if (verifyCache) {
      verifySourceFingerprints(caches, fingerprintsBefore,
                               "arrival projection modified a frozen "
                               "non-reuse cache");
      // Different frequencies can retain different active prefixes. The
      // public summaries report the first trace; every trace is verified.
      if (fi == 0U) {
        stats.sourceCacheFingerprintsAfter = fingerprintsBefore;
        stats.cacheFingerprintAfter = fingerprintsBefore.front();
      }
    }
    stats.consumeSeconds += elapsed(consumeBegin, Clock::now());
    ++stats.frequencyCount;
  }
  return stats;
}

ArrivalSolverStatistics ArrivalSolver::solveNonReuseStreaming(
    const SimulationCase& simulation,
    const StreamingFrequencyArrivalConsumer& consumer,
    RayFanTraceSettings traceSettings) {
  validateArrivalSimulation(simulation);
  const BeamFamily beamFamily = simulation.beamFamily();
  if (!consumer)
    throw ValidationError("arrival solver requires a frequency consumer");
  if (beamFamily != BeamFamily::GeometricHat &&
      beamFamily != BeamFamily::GeometricGaussian)
    throw ValidationError(
        "arrival solver supports only geometric beam families");
  ArrivalSolverStatistics stats;
  const FrequencyProjector projector(simulation.environment());
  const GeometricHatInfluence hat(simulation.receivers(),
                                  simulation.cervenyCoordinateSystem(),
                                  simulation.sourceGeometry());
  const GeometricGaussianInfluence gaussian(simulation.receivers(),
                                            simulation.sourceGeometry());
  const double launchAngleStep = simulation.launchFanPlan().launchAngleStep;
  const bool useGaussian = beamFamily == BeamFamily::GeometricGaussian;
  for (std::size_t fi = 0U; fi < simulation.frequencies().size(); ++fi) {
    const double frequency = simulation.frequencies().values().at(fi);
    const auto prepareBegin = Clock::now();
    const auto prepared = projector.prepare(frequency);
    WholeRayProjection projection(ProjectionTail::ElideInactive);
    const double preparedSspSeconds = elapsed(prepareBegin, Clock::now());
    stats.preparedSspSeconds += preparedSspSeconds;
    stats.projectSeconds += preparedSspSeconds;
    ++stats.preparedSspCount;

    std::vector<ArrivalWorkspace> workspaces;
    workspaces.reserve(simulation.sourceCount());
    for (std::size_t sourceIndex = 0U; sourceIndex < simulation.sourceCount();
         ++sourceIndex) {
      const Source& source = simulation.sources().at(sourceIndex);
      ArrivalWorkspace workspace(frequency, simulation.receivers());
      RayFanStreamResult stream = swift_ray::core::RayFanTracer::streamSourceFan(
          simulation, sourceIndex,
          [&](std::size_t, const RayPath& path) {
            const auto projectBegin = Clock::now();
            const double sourceAmplitude =
                source.amplitude *
                simulation.sourceBeamPattern().amplitudeForLaunchAngle(
                    path.launchAngle);
            if (!std::isfinite(sourceAmplitude) || sourceAmplitude < 0.0)
              throw ValidationError(
                  "source beam pattern produced an invalid arrival amplitude");
            const RayFrequencyState& state =
                projection.project(projector, *prepared, path, sourceAmplitude);
            const auto projectEnd = Clock::now();
            if (useGaussian) {
              gaussian.accumulateArrivals(workspace, path, state, launchAngleStep);
            } else {
              hat.accumulateArrivals(workspace, path, state, launchAngleStep);
            }
            stats.projectSeconds += elapsed(projectBegin, projectEnd);
            stats.influenceSeconds += elapsed(projectEnd, Clock::now());
            ++stats.projectedRayCount;
          },
          traceSettings, RayFanTraceProduct::Arrival, frequency);
      if (stats.traceWorkerSecondsBySource.empty()) {
        stats.requestedTraceWorkerCount = stream.requestedWorkerCount;
        stats.effectiveTraceWorkerCount = stream.effectiveWorkerCount;
      }
      stats.traceWorkerSecondsBySource.push_back(std::move(stream.workerSeconds));
      stats.traceSeconds += stream.traceSeconds;
      stats.rayCount += stream.rayCount;
      stats.totalRayPointCount = checkedAdd(
          stats.totalRayPointCount, stream.totalRayPointCount, "arrival point count");
      stats.peakRayCacheBytes =
          std::max(stats.peakRayCacheBytes, stream.peakRayBufferBytes);
      stats.peakResidentRayCacheBytes =
          std::max(stats.peakResidentRayCacheBytes, stream.peakRayBufferBytes);
      workspaces.push_back(std::move(workspace));
    }
    recordWorkspaces(stats, workspaces);
    const auto consumeBegin = Clock::now();
    consumer(fi, workspaces);
    stats.consumeSeconds += elapsed(consumeBegin, Clock::now());
    ++stats.frequencyCount;
  }
  return stats;
}

ArrivalSolverStatistics ArrivalSolver::solveFrequency(
    const SimulationCase& simulation,
    const FrozenFrequencyArrivalConsumer& consumer, std::size_t workerCount,
    bool verifyCache, RayFanTraceSettings traceSettings,
    std::size_t outputQueueCapacity) {
  validateArrivalSimulation(simulation);
  const BeamFamily beamFamily = simulation.beamFamily();
  if (!consumer)
    throw ValidationError("arrival solver requires a frequency consumer");
  if (beamFamily != BeamFamily::GeometricHat &&
      beamFamily != BeamFamily::GeometricGaussian)
    throw ValidationError(
        "arrival solver supports only geometric beam families");
  if (workerCount == 0U)
    throw ValidationError("arrival worker count must be positive");
  if (outputQueueCapacity == 0U || outputQueueCapacity > 2U)
    throw ValidationError("arrival output queue capacity must be 1 or 2");
  if (std::min(workerCount, simulation.frequencies().size()) == 1U) {
    auto stats = solve(simulation, consumer, verifyCache, traceSettings);
    stats.requestedFrequencyWorkerCount = workerCount;
    stats.effectiveFrequencyWorkerCount = 1U;
    return stats;
  }
  ArrivalTraceBatch batch = traceAllSourceCaches(simulation, traceSettings);
  const std::vector<RayPathCache>& caches = batch.caches;
  const std::vector<std::uint64_t> fingerprintsBefore = [&]() {
    std::vector<std::uint64_t> fingerprints;
    if (verifyCache) {
      fingerprints.reserve(caches.size());
      for (const RayPathCache& cache : caches)
        fingerprints.push_back(cache.contentFingerprint());
    }
    return fingerprints;
  }();
  const std::size_t count = simulation.frequencies().size();
  struct Result {
    std::vector<ArrivalWorkspace> workspaces;
    std::size_t projected{};
    ProjectionTimings timings;
  };
  ArrivalSolverStatistics stats;
  stats.requestedFrequencyWorkerCount = workerCount;
  stats.effectiveFrequencyWorkerCount = std::min(workerCount, count);
  stats.outputQueueCapacity = std::min(outputQueueCapacity, count);
  std::size_t rayCount = 0U;
  for (const RayPathCache& cache : caches) rayCount += cache.size();
  stats.rayCount = rayCount;
  stats.totalRayPointCount = batch.totalRayPointCount;
  stats.peakRayCacheBytes = batch.peakRayCacheBytes;
  stats.peakResidentRayCacheBytes = batch.residentRayCacheBytes;
  stats.traceSeconds = batch.traceSeconds;
  recordTraceWorkerStatistics(stats, batch);
  stats.cacheFingerprintVerified = verifyCache;
  stats.sourceCacheFingerprintsBefore = fingerprintsBefore;
  if (verifyCache) stats.cacheFingerprintBefore = fingerprintsBefore.front();
  const auto execution = detail::executeFrequencies(
      count, stats.effectiveFrequencyWorkerCount, stats.outputQueueCapacity,
      detail::FrequencyDeliveryOrder::Frequency,
      [&](std::size_t index) {
        Result result;
        result.workspaces = projectAllSourceArrivals(
            simulation, caches, index, result.projected, result.timings);
        return result;
      },
      [&](std::size_t index, Result&& result) {
        stats.projectedRayCount += result.projected;
        stats.projectSeconds += result.timings.projectSeconds;
        ++stats.preparedSspCount;
        stats.preparedSspSeconds += result.timings.preparedSspSeconds;
        stats.influenceSeconds += result.timings.influenceSeconds;
        recordWorkspaces(stats, result.workspaces);
        const auto consumeBegin = Clock::now();
        consumer(index, caches, result.workspaces);
        stats.consumeSeconds += elapsed(consumeBegin, Clock::now());
        ++stats.frequencyCount;
      });
  stats.peakQueuedResults = execution.peakQueuedResults;
  const auto possibleOverlap = std::min(count, checkedAdd(
      stats.effectiveFrequencyWorkerCount, stats.peakQueuedResults + 1U,
      "arrival live result count"));
  const auto limit = std::numeric_limits<std::size_t>::max();
  stats.arrivalWorkspaceLiveUpperBoundBytes =
      stats.peakArrivalWorkspaceBytes > limit / possibleOverlap
          ? limit : stats.peakArrivalWorkspaceBytes * possibleOverlap;
  if (verifyCache) {
    verifySourceFingerprints(
        caches, fingerprintsBefore,
        "Frequency Reuse arrival projection modified the frozen "
        "ray cache");
    stats.sourceCacheFingerprintsAfter = fingerprintsBefore;
    stats.cacheFingerprintAfter = fingerprintsBefore.front();
  }
  return stats;
}
}  // namespace swift_ray::grid
