#include "swift_ray/grid/nonreuse_solver.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace swift_ray::grid {
using namespace swift_ray::core;
namespace {

using Clock = std::chrono::steady_clock;

[[nodiscard]] double elapsedSeconds(Clock::time_point begin,
                                    Clock::time_point end) {
  return std::chrono::duration<double>(end - begin).count();
}

void accumulateTimings(SingleFrequencyTimings& total,
                       const SingleFrequencyTimings& value) {
  total.traceSeconds += value.traceSeconds;
  total.projectSeconds += value.projectSeconds;
  total.preparedSspCount += value.preparedSspCount;
  total.preparedSspSeconds += value.preparedSspSeconds;
  total.influenceSeconds += value.influenceSeconds;
  total.scaleSeconds += value.scaleSeconds;
  accumulateCartesianCervenyStatistics(total.influenceStatistics,
                                       value.influenceStatistics);
}

}  // namespace

NonReuseResult NonReuseSolver::solve(const SimulationCase& simulation,
                                     double epsilonMultiplier, double loopRange,
                                     CartesianCervenySettings influenceSettings,
                                     RayFanTraceSettings traceSettings) {
  NonReuseResult result;
  result.statistics = solveStreaming(simulation, epsilonMultiplier, loopRange,
      [&](std::size_t, SingleFrequencyResult&& frequency) {
        result.frequencyResults.push_back(std::move(frequency));
      }, influenceSettings, traceSettings);
  return result;
}

NonReuseStatistics NonReuseSolver::solveStreaming(
    const SimulationCase& simulation, double epsilonMultiplier, double loopRange,
    const std::function<void(std::size_t, SingleFrequencyResult&&)>& consumer,
    CartesianCervenySettings influenceSettings, RayFanTraceSettings traceSettings) {
  NonReuseStatistics statistics;
  const Clock::time_point wallBegin = Clock::now();
  for (std::size_t fi=0; fi<simulation.frequencies().size(); ++fi) {
    auto frequencyResult = SingleFrequencySolver::solveAtFrequency(
        simulation, simulation.frequencies().values()[fi], epsilonMultiplier,
        loopRange, influenceSettings, traceSettings);
    statistics.tracePassCount += frequencyResult.sourceCount();
    statistics.totalRayCount += frequencyResult.rayCount;
    statistics.totalRayPointCount += frequencyResult.totalRayPointCount;
    statistics.cumulativeRayCacheBytes += frequencyResult.rayCacheBytes;
    statistics.peakRayCacheBytes = std::max(statistics.peakRayCacheBytes, frequencyResult.rayCacheBytes);
    statistics.peakResidentRayCacheBytes = std::max(
        statistics.peakResidentRayCacheBytes, frequencyResult.residentRayCacheBytes);
    accumulateTimings(statistics.phaseTotals, frequencyResult.timings);
    consumer(fi, std::move(frequencyResult));
  }
  statistics.wallSeconds = elapsedSeconds(wallBegin, Clock::now());
  return statistics;
}

}  // namespace swift_ray::grid
