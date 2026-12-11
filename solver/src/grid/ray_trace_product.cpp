#include "swift_ray/grid/ray_trace_product.hpp"

#include <utility>

#include "swift_ray/core/error.hpp"
#include "swift_ray/grid/single_frequency_solver.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;

namespace {

// The R product delegates fan tracing, worker statistics, and abnormal-
// termination diagnostics to RayFanTracer; only the launch-plan precheck is
// R-local.
RayFanTraceResult traceSourceRayProduct(const SimulationCase& simulation,
                                        std::size_t sourceIndex,
                                        RayFanTraceSettings settings) {
  const LaunchFanPlan& plan = simulation.launchFanPlan();
  if (plan.launchAngles.empty()) {
    throw ValidationError("R launch plan must contain at least one angle");
  }
  return swift_ray::core::RayFanTracer::traceSourceFan(
      simulation, sourceIndex, settings, RayFanTraceProduct::RayTrace);
}

}  // namespace

RayFanTraceResult traceRayProduct(const SimulationCase& simulation,
                                  RayFanTraceSettings settings) {
  if (simulation.runMode() != SimulationRunMode::RayTrace) {
    throw ValidationError("R trace product requires ray-trace run mode");
  }
  return traceSourceRayProduct(simulation, 0U, settings);
}

std::vector<RayFanTraceResult> traceRayProducts(
    const SimulationCase& simulation, RayFanTraceSettings settings) {
  if (simulation.runMode() != SimulationRunMode::RayTrace) {
    throw ValidationError("R trace product requires ray-trace run mode");
  }
  std::vector<RayFanTraceResult> sourceTraces;
  sourceTraces.reserve(simulation.sourceCount());
  for (std::size_t sourceIndex = 0U; sourceIndex < simulation.sourceCount();
       ++sourceIndex) {
    sourceTraces.push_back(
        traceSourceRayProduct(simulation, sourceIndex, settings));
  }
  return sourceTraces;
}

}  // namespace swift_ray::grid
