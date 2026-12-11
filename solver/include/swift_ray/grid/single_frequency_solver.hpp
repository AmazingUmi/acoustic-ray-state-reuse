#pragma once

#include <cstddef>
#include <vector>

#include "swift_ray/core/cache/ray_path_cache.hpp"
#include "swift_ray/core/ray_fan_tracer.hpp"
#include "swift_ray/core/field/cartesian_cerveny_influence.hpp"
#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/model/simulation_case.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;

struct SingleFrequencyTimings {
  double traceSeconds{};
  double projectSeconds{};
  std::size_t preparedSspCount{};
  double preparedSspSeconds{};
  // Only range execution: wall time spent launching worker threads and
  // summed worker setup time for influence kernels.
  double rangeWorkerLaunchSeconds{};
  double rangeKernelSetupSeconds{};
  std::size_t rangePreparedBeamRays{};
  std::size_t rangePeakSharedBeamBytes{};
  double rangeSharedBeamPreparationSeconds{};
  double influenceSeconds{};
  double scaleSeconds{};
  CartesianCervenyStatistics influenceStatistics;
};

// Controls whether coherent post-scaling runs before returning the workspace.
// Scaled (default) runs the coherent post-scale and records scaleSeconds. Raw
// skips only the coherent scale invocation and reports scaleSeconds = 0; the
// FrequencyWorkspace construction/move (and intensity-to-pressure conversion
// for geometric I/S runs) still executes. Guaranteed raw only for Cartesian
// Cerveny coherent runs.
enum class WorkspaceDelivery { Scaled, Raw };

// Per-frequency product state: `workspace` holds the first (shallowest)
// source's field and `additionalSourceWorkspaces` holds sources 1..NSz-1 in
// the model's depth-ascending source order.
struct SingleFrequencyResult {
  FrequencyWorkspace workspace;
  std::vector<FrequencyWorkspace> additionalSourceWorkspaces;
  std::size_t rayCount{};
  std::size_t totalRayPointCount{};
  // Peak per-source frozen cache bytes (solveFrequencyFromSourceCache) or
  // bounded streaming wave-buffer bytes (solve / solveAtFrequency).
  std::size_t rayCacheBytes{};
  std::size_t residentRayCacheBytes{};
  SingleFrequencyTimings timings;
  std::size_t requestedTraceWorkerCount{1U};
  std::size_t effectiveTraceWorkerCount{1U};
  std::vector<std::vector<double>> traceWorkerSecondsBySource;

  [[nodiscard]] std::size_t sourceCount() const noexcept;
  [[nodiscard]] const FrequencyWorkspace& sourceWorkspace(
      std::size_t sourceIndex) const;
};

class SingleFrequencySolver {
 public:
  // Projects one source's frozen fan at `frequency`. Every source-dependent
  // input (source sound speed sample, Lloyd/semi-coherent source term, epsilon
  // inputs, source amplitude, `.sbp` pattern amplitude) is taken from
  // `simulation.sources()[sourceIndex]`.
  // The cache must carry a RayFanTracer fan for this source and geometry.
  // An activity-dependent prefix also requires compatible projection inputs
  // and coverage of the exact requested frequency.
  [[nodiscard]] static SingleFrequencyResult solveFrequencyFromSourceCache(
      const SimulationCase& simulation, double frequency,
      const RayPathCache& rayCache, std::size_t sourceIndex,
      double epsilonMultiplier, double loopRange,
      CartesianCervenySettings influenceSettings = {},
      WorkspaceDelivery delivery = WorkspaceDelivery::Scaled);

  // First-source convenience wrapper over
  // solveFrequencyFromSourceCache(simulation, frequency, rayCache, 0, ...).
  // Retained for the single-source legacy call sites.
  [[nodiscard]] static SingleFrequencyResult solveFrequencyFromCache(
      const SimulationCase& simulation, double frequency,
      const RayPathCache& rayCache, double epsilonMultiplier, double loopRange,
      CartesianCervenySettings influenceSettings = {});

  [[nodiscard]] static SingleFrequencyResult solve(
      const SimulationCase& simulation, double epsilonMultiplier,
      double loopRange, CartesianCervenySettings influenceSettings = {},
      RayFanTraceSettings traceSettings = {});

  // Traces every source's fan once (NSz trace passes) and returns the
  // per-source workspace sequence for `frequency` (first source in
  // `workspace`, the rest in `additionalSourceWorkspaces`).
  [[nodiscard]] static SingleFrequencyResult solveAtFrequency(
      const SimulationCase& simulation, double frequency,
      double epsilonMultiplier, double loopRange,
      CartesianCervenySettings influenceSettings = {},
      RayFanTraceSettings traceSettings = {});

 private:
  struct SourceInfluenceAccumulator;
};

}  // namespace swift_ray::grid
