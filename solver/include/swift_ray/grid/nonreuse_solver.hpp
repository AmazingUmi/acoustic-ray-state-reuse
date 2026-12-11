#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "swift_ray/core/field/cartesian_cerveny_influence.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
#include "swift_ray/grid/single_frequency_solver.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;

struct NonReuseStatistics {
  std::size_t tracePassCount{};
  std::size_t totalRayCount{};
  std::size_t totalRayPointCount{};
  std::size_t cumulativeRayCacheBytes{};
  std::size_t peakRayCacheBytes{};
  std::size_t peakResidentRayCacheBytes{};
  SingleFrequencyTimings phaseTotals;
  double wallSeconds{};
};

struct NonReuseResult {
  // Input frequency order is preserved. Each element retains its own ray,
  // cache, and phase-timing statistics.
  std::vector<SingleFrequencyResult> frequencyResults;
  NonReuseStatistics statistics;
};

class NonReuseSolver {
 public:
  [[nodiscard]] static NonReuseStatistics solveStreaming(
      const SimulationCase&, double epsilonMultiplier, double loopRange,
      const std::function<void(std::size_t, SingleFrequencyResult&&)>& consumer,
      CartesianCervenySettings influenceSettings = {}, RayFanTraceSettings traceSettings = {});
  [[nodiscard]] static NonReuseResult solve(
      const SimulationCase& simulation, double epsilonMultiplier,
      double loopRange, CartesianCervenySettings influenceSettings = {},
      RayFanTraceSettings traceSettings = {});
};

}  // namespace swift_ray::grid
