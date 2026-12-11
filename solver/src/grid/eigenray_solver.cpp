#include "swift_ray/grid/eigenray_solver.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "eigenray_fan_crossings.hpp"
#include "eigenray_product_solver.hpp"
#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/frequency_projector.hpp"
#include "swift_ray/core/ray/geometry_tracer.hpp"
#include "swift_ray/grid/eigenray_search.hpp"
#include "swift_ray/grid/single_frequency_solver.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;
namespace {
using Clock = std::chrono::steady_clock;
void validateEigenraySimulation(const SimulationCase& simulation) {
  if (simulation.runMode() != SimulationRunMode::Eigenray)
    throw ValidationError("eigenray solver requires Eigenray mode");
}
double elapsed(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double>(end - begin).count();
}
std::size_t checkedAdd(std::size_t a, std::size_t b, const char* label) {
  if (b > std::numeric_limits<std::size_t>::max() - a)
    throw ValidationError(label);
  return a + b;
}

// Per-source fan trace batch: every per-source fan, worker timing summary, and
// eigenray-specific abnormal-termination diagnostic comes from
// swift_ray::core::RayFanTracer::traceSourceFan. The batch owns one
// RayFanTraceResult per source; `caches` moves the frozen geometry out of them
// so the const consumer surface keeps a flat RayPathCache vector.
struct EigenrayTraceBatch {
  std::vector<RayFanTraceResult> traces;
  std::vector<RayPathCache> caches;
  std::size_t totalRayPointCount{};
  double traceSeconds{};
  std::size_t peakRayCacheBytes{};
  std::size_t residentRayCacheBytes{};
};

EigenrayTraceBatch traceAllSourceCaches(const SimulationCase& simulation,
                                        RayFanTraceSettings traceSettings) {
  EigenrayTraceBatch batch;
  batch.traces.reserve(simulation.sourceCount());
  batch.caches.reserve(simulation.sourceCount());
  const auto traceBegin = Clock::now();
  for (std::size_t sourceIndex = 0U; sourceIndex < simulation.sourceCount();
       ++sourceIndex) {
    RayFanTraceResult trace = swift_ray::core::RayFanTracer::traceSourceFan(
        simulation, sourceIndex, traceSettings, RayFanTraceProduct::Eigenray);
    for (const RayPath& path : trace.cache.paths()) {
      batch.totalRayPointCount = checkedAdd(
          batch.totalRayPointCount, path.points.size(), "eigenray point count");
    }
    const auto cacheBytes = trace.cache.memoryFootprintBytes();
    batch.peakRayCacheBytes = std::max(batch.peakRayCacheBytes, cacheBytes);
    batch.residentRayCacheBytes = checkedAdd(
        batch.residentRayCacheBytes, cacheBytes, "eigenray fan cache bytes");
    batch.traces.push_back(std::move(trace));
  }
  batch.traceSeconds = elapsed(traceBegin, Clock::now());
  for (RayFanTraceResult& trace : batch.traces) {
    batch.caches.push_back(std::move(trace.cache));
  }
  return batch;
}

// Records the trace-worker statistics of the bracketing fan trace.
void recordTraceWorkerStatistics(EigenraySolverStatistics& stats,
                                 const EigenrayTraceBatch& batch) {
  if (stats.traceWorkerSecondsBySource.empty()) {
    stats.requestedTraceWorkerCount = batch.traces.front().requestedWorkerCount;
    stats.effectiveTraceWorkerCount = batch.traces.front().effectiveWorkerCount;
  }
  for (const RayFanTraceResult& trace : batch.traces) {
    stats.traceWorkerSecondsBySource.push_back(trace.workerSeconds);
  }
}

}  // namespace

EigenraySolverStatistics detail::solveEigenrayProduct(
    const SimulationCase& simulation,
    const EigenrayProductConsumer& consumer, bool verifyCache,
    RayFanTraceSettings traceSettings) {
  validateEigenraySimulation(simulation);
  const BeamFamily beamFamily = simulation.beamFamily();
  if (!consumer)
    throw ValidationError("eigenray solver requires a frequency hit consumer");
  if (beamFamily != BeamFamily::GeometricHat &&
      beamFamily != BeamFamily::GeometricGaussian)
    throw ValidationError(
        "eigenray solver supports only geometric beam families");

  // The launch fan only brackets the receivers.
  const EigenrayTraceBatch fan = traceAllSourceCaches(simulation, traceSettings);
  EigenraySolverStatistics stats;
  stats.traceSeconds = fan.traceSeconds;
  recordTraceWorkerStatistics(stats, fan);
  for (const RayPathCache& cache : fan.caches) stats.rayCount += cache.size();
  stats.totalRayPointCount = fan.totalRayPointCount;
  stats.peakRayCacheBytes = fan.peakRayCacheBytes;

  struct MatchedSource {
    RayPathCache geometry;
    std::vector<std::size_t> pathIndices;
    std::vector<EigenrayHit> hits;
    std::vector<std::size_t> lastHitPointCounts;
    // Zero marks a path not yet projected for this frequency.
    std::vector<std::size_t> firstInactivePoints;
  };
  const ReceiverGrid& receivers = simulation.receivers();
  const GeometryTracer tracer(simulation);
  const auto searchBegin = Clock::now();
  std::vector<MatchedSource> matched(simulation.sourceCount());
  std::vector<RayPathSequence> pathsBySource;
  pathsBySource.reserve(matched.size());
  EigenraySearchStatistics searchStats;
  for (std::size_t sourceIndex = 0U; sourceIndex < simulation.sourceCount();
       ++sourceIndex) {
    const Source& source = simulation.sources()[sourceIndex];
    const EigenrayTracer trace = [&](double angle) {
      return tracer.trace(source, angle);
    };
    const std::span<const RayPath> paths = fan.caches[sourceIndex].paths();
    auto& result = matched[sourceIndex];
    struct Match {
      std::size_t pathIndex;
      EigenrayHit hit;
    };
    std::vector<Match> matches;
    // For one source and simulation, the untruncated fan and refinements
    // use the same deterministic tracer. Identical launch-angle bits give
    // the same real path; signed zeros retain their own identities.
    std::unordered_map<std::uint64_t, std::size_t> geometryByAngle;
    for (std::size_t rangeIndex = 0U; rangeIndex < receivers.rangeCount();
         ++rangeIndex) {
      const auto crossingsBegin = Clock::now();
      const detail::EigenrayFanCrossings crossings(
          paths, receivers.ranges()[rangeIndex]);
      stats.initialCrossingSeconds += elapsed(crossingsBegin, Clock::now());
      for (std::size_t depthIndex = 0U;
           depthIndex < receivers.receiversPerRange(); ++depthIndex) {
        const double depth = receivers.depthAt(depthIndex, rangeIndex);
        const auto refinementBegin = Clock::now();
        auto rays = crossings.find(depth, trace, {}, &searchStats);
        stats.refinementSeconds += elapsed(refinementBegin, Clock::now());
        for (Eigenray& ray : rays) {
          const auto [entry, inserted] = geometryByAngle.try_emplace(
              std::bit_cast<std::uint64_t>(ray.path.launchAngle),
              result.geometry.size());
          if (inserted) result.geometry.append(std::move(ray.path));
          matches.push_back({entry->second, EigenrayHit{
              rangeIndex, depthIndex, ray.crossingRightIndex + 1U}});
        }
      }
    }
    // Writers and readers expect rays in launch order.
    result.geometry.freezeAllowingEmpty();
    std::stable_sort(matches.begin(), matches.end(),
                     [&result](const Match& lhs, const Match& rhs) {
                       return result.geometry.at(lhs.pathIndex).launchAngle <
                              result.geometry.at(rhs.pathIndex).launchAngle;
                     });
    result.pathIndices.reserve(matches.size());
    result.hits.reserve(matches.size());
    result.lastHitPointCounts.resize(result.geometry.size());
    for (const Match& match : matches) {
      result.pathIndices.push_back(match.pathIndex);
      result.hits.push_back(match.hit);
      auto& lastHit = result.lastHitPointCounts[match.pathIndex];
      lastHit = std::max(lastHit, match.hit.prefixPointCount);
    }
    pathsBySource.emplace_back(result.geometry.paths(), result.pathIndices);
    result.firstInactivePoints.resize(result.geometry.size());
    stats.matchedRayCacheBytes = checkedAdd(
        stats.matchedRayCacheBytes,
        checkedAdd(result.geometry.memoryFootprintBytes(),
                   result.pathIndices.capacity() * sizeof(std::size_t),
                   "matched eigenray cache bytes"),
                   "matched eigenray cache bytes");
    stats.matchedGeometryCount = checkedAdd(
        stats.matchedGeometryCount, result.geometry.size(), "matched eigenray geometry count");
    stats.eigenrayCount = checkedAdd(stats.eigenrayCount, result.hits.size(),
                                     "eigenray count");
  }
  stats.peakResidentRayCacheBytes =
      checkedAdd(fan.residentRayCacheBytes, stats.matchedRayCacheBytes,
                 "eigenray resident cache bytes");
  stats.refinementTraceCount = searchStats.refinementTraces;
  stats.bracketCount = searchStats.brackets;
  stats.extremumSearchCount = searchStats.extremumSearches;
  stats.unconvergedBracketCount = searchStats.unconverged;
  stats.discontinuityCount = searchStats.discontinuities;
  stats.totalRayPointCount = checkedAdd(
      stats.totalRayPointCount, searchStats.refinementPointCount,
      "eigenray point count");
  stats.searchSeconds = elapsed(searchBegin, Clock::now());
  stats.traceSeconds += stats.searchSeconds;

  if (verifyCache) {
    stats.cacheFingerprintVerified = true;
    for (const RayPathSequence& paths : pathsBySource)
      stats.sourceCacheFingerprintsBefore.push_back(paths.contentFingerprint());
    stats.cacheFingerprintBefore = stats.sourceCacheFingerprintsBefore.front();
  }

  const FrequencyProjector projector(simulation.environment());
  ProjectionPrefix projection;
  for (std::size_t frequencyIndex = 0U;
       frequencyIndex < simulation.frequencies().size(); ++frequencyIndex) {
    const double frequency = simulation.frequencies().values()[frequencyIndex];
    const auto prepareBegin = Clock::now();
    const auto prepared =
        stats.eigenrayCount == 0U ? nullptr : projector.prepare(frequency);
    const auto setupSeconds = elapsed(prepareBegin, Clock::now());
    if (prepared) ++stats.preparedSspCount;
    stats.preparedSspSeconds += setupSeconds;
    stats.projectSeconds += setupSeconds;
    std::vector<EigenraySourceHits> sourceHits(simulation.sourceCount());
    for (std::size_t sourceIndex = 0U; sourceIndex < matched.size();
         ++sourceIndex) {
      const Source& source = simulation.sources()[sourceIndex];
      MatchedSource& result = matched[sourceIndex];
      std::fill(result.firstInactivePoints.begin(), result.firstInactivePoints.end(), 0U);
      for (std::size_t li = 0U; li < result.hits.size(); ++li) {
        const EigenrayHit& hit = result.hits[li];
        const std::size_t pathIndex = result.pathIndices[li];
        std::size_t& firstInactive = result.firstInactivePoints[pathIndex];
        if (firstInactive == 0U) {
          // Project on the first logical occurrence to keep validation errors
          // ordered as in the per-hit projection.
          const RayPath& path = result.geometry.at(pathIndex);
          const auto projectBegin = Clock::now();
          const double sourceAmplitude =
              source.amplitude *
              simulation.sourceBeamPattern().amplitudeForLaunchAngle(path.launchAngle);
          if (!std::isfinite(sourceAmplitude) || sourceAmplitude < 0.0)
            throw ValidationError(
                "source beam pattern produced an invalid eigenray amplitude");
          // Lossless ordinary steps only copy the ray's validated finite time
          // and carry forward finite amplitude and phase. Every reflection
          // still needs projection, even beyond a hit or an inactive point.
          // Lossy ordinary steps can also fail, so keep their full validation.
          std::size_t target = path.points.size();
          if (prepared->lossless) {
            target = result.lastHitPointCounts[pathIndex];
            if (!path.events.empty())
              target = std::max(target, path.events.back().reflectedRayPointIndex + 1U);
          }
          projection.state.points.clear();
          projector.resume(RayGeometryView(path), *prepared, sourceAmplitude, target, projection);
          firstInactive = projection.firstInactivePoint.value_or(path.points.size());
          stats.projectSeconds += elapsed(projectBegin, Clock::now());
          stats.projectedGeometryCount = checkedAdd(
              stats.projectedGeometryCount, 1U, "eigenray projected geometry count");
          stats.projectedPointCount = checkedAdd(
              stats.projectedPointCount, projection.preparedPointCount(),
              "eigenray projected point count");
        }
        stats.projectedRayCount = checkedAdd(stats.projectedRayCount, 1U,
                                             "eigenray projected ray count");
        // The ray reaches the receiver only while its amplitude is above the
        // legacy kill threshold (the same test the fan hit collection applies).
        if (hit.prefixPointCount > firstInactive) continue;
        sourceHits[sourceIndex].emplace_back(li, hit);
        ++stats.totalHitCount;
        stats.totalPrefixPointCount = checkedAdd(
            stats.totalPrefixPointCount, hit.prefixPointCount,
            "eigenray prefix point count");
      }
    }
    const auto consumeBegin = Clock::now();
    consumer(frequencyIndex, pathsBySource, sourceHits);
    stats.consumeSeconds += elapsed(consumeBegin, Clock::now());
    ++stats.frequencyCount;
  }
  if (verifyCache) {
    for (const RayPathSequence& paths : pathsBySource)
      stats.sourceCacheFingerprintsAfter.push_back(paths.contentFingerprint());
    stats.cacheFingerprintAfter = stats.sourceCacheFingerprintsAfter.front();
    if (stats.sourceCacheFingerprintsAfter != stats.sourceCacheFingerprintsBefore)
      throw ValidationError(
          "eigenray projection modified the frozen ray cache");
  }
  return stats;
}

EigenraySolverStatistics EigenraySolver::solve(
    const SimulationCase& simulation,
    const FrozenFrequencyEigenrayConsumer& consumer, bool verifyCache,
    RayFanTraceSettings traceSettings) {
  validateEigenraySimulation(simulation);
  if (!consumer)
    throw ValidationError("eigenray solver requires a frequency hit consumer");
  std::vector<RayPathCache> caches;
  const auto consume = [&](std::size_t frequencyIndex,
                           std::span<const RayPathSequence> pathsBySource,
                           const std::vector<EigenraySourceHits>& sourceHits) {
    if (caches.empty()) {
      caches.resize(pathsBySource.size());
      for (std::size_t source = 0U; source < caches.size(); ++source) {
        RayPathCache& cache = caches[source];
        const auto& paths = pathsBySource[source];
        cache.reserve(paths.size());
        for (std::size_t index = 0U; index < paths.size(); ++index)
          cache.append(paths.at(index));
        cache.freezeAllowingEmpty();
      }
    }
    consumer(frequencyIndex, caches, sourceHits);
  };
  auto stats = detail::solveEigenrayProduct(simulation, consume, verifyCache,
                                            traceSettings);
  for (const auto& cache : caches) {
    stats.peakResidentRayCacheBytes = checkedAdd(
        stats.peakResidentRayCacheBytes, cache.memoryFootprintBytes(),
        "eigenray resident cache bytes");
  }
  if (verifyCache) {
    for (std::size_t source = 0U; source < caches.size(); ++source) {
      if (caches[source].contentFingerprint() != stats.sourceCacheFingerprintsAfter[source])
        throw ValidationError(
            "eigenray consumer modified the frozen ray cache");
    }
  }
  return stats;
}
}  // namespace swift_ray::grid
