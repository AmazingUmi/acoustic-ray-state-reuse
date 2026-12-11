#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "swift_ray/core/cache/ray_path_cache.hpp"
#include "swift_ray/core/field/eigenray_hit.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
#include "swift_ray/grid/single_frequency_solver.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;

struct EigenraySolverStatistics {
  std::size_t frequencyCount{};
  std::size_t rayCount{};
  std::size_t projectedRayCount{};
  // Actual geometry recurrences and states computed across all frequencies.
  std::size_t projectedGeometryCount{};
  std::size_t projectedPointCount{};
  std::size_t totalRayPointCount{};
  std::size_t totalHitCount{};
  std::size_t totalPrefixPointCount{};
  // Peak single-source frozen cache bytes (maximum over sources).
  std::size_t peakRayCacheBytes{};
  // Capacity of the bracketing and matched caches held together.
  std::size_t peakResidentRayCacheBytes{};
  std::size_t matchedRayCacheBytes{};
  std::size_t matchedGeometryCount{};
  double traceSeconds{};
  // Summed per-ray projection / influence durations, excluding hit-container
  // and kernel construction. Frequency-parallel runs sum across workers.
  double projectSeconds{};
  std::size_t preparedSspCount{};
  double preparedSspSeconds{};
  double influenceSeconds{};
  double consumeSeconds{};
  // Eigenrays found, rays traced beyond the bracketing fan, brackets solved,
  // and the time spent searching.
  std::size_t eigenrayCount{};
  std::size_t refinementTraceCount{};
  std::size_t bracketCount{};
  std::size_t extremumSearchCount{};
  std::size_t unconvergedBracketCount{};
  std::size_t discontinuityCount{};
  double searchSeconds{};
  double initialCrossingSeconds{};
  // Per-depth sample assembly and root search after initial crossings.
  double refinementSeconds{};
  bool cacheFingerprintVerified{};
  // Trace-worker statistics: one per-source group for Serial/Frequency Reuse
  // runs, and Nfreq appended groups for non-reuse runs that re-trace per
  // frequency.
  std::size_t requestedTraceWorkerCount{1U};
  std::size_t effectiveTraceWorkerCount{1U};
  std::vector<std::vector<double>> traceWorkerSecondsBySource;
  // First-source fingerprints (identical to the per-source vectors at
  // index 0); retained so single-source output is unchanged.
  std::uint64_t cacheFingerprintBefore{};
  std::uint64_t cacheFingerprintAfter{};
  // Per-source fingerprints, one entry per SimulationCase::sources() entry.
  std::vector<std::uint64_t> sourceCacheFingerprintsBefore;
  std::vector<std::uint64_t> sourceCacheFingerprintsAfter;
};

// Hits of one source's eigenray cache; launch indices are local to that
// source's cache.
using EigenraySourceHits = std::vector<std::pair<std::size_t, EigenrayHit>>;

// Receives one frequency's per-source product state. Both vectors are indexed
// by SimulationCase::sources() order (depth ascending) and sized
// sourceCount(); the caches stay frozen and the hit sets are
// frequency-local.
using FrozenFrequencyEigenrayConsumer = std::function<void(
    std::size_t frequencyIndex, const std::vector<RayPathCache>& caches,
    const std::vector<EigenraySourceHits>& sourceHits)>;

class EigenraySolver {
 public:
  // The launch fan only brackets the receivers; every eigenray is then found by
  // root finding on the launch angle (see eigenray_search.hpp). The consumer
  // receives, per source, a frozen cache that holds exactly the eigenrays found
  // (ordered by launch angle) and hits that reference them. Geometry is
  // frequency independent, so it is searched once whatever the execution mode;
  // a frequency's hits drop eigenrays whose amplitude has fallen below the
  // legacy threshold at the receiver crossing.
  [[nodiscard]] static EigenraySolverStatistics solve(
      const SimulationCase& simulation,
      const FrozenFrequencyEigenrayConsumer& consumer, bool verifyCache = false,
      RayFanTraceSettings traceSettings = {});
};

}  // namespace swift_ray::grid
