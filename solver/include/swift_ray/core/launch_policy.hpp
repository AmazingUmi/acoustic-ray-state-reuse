#pragma once

#include "swift_ray/core/model/simulation_case.hpp"

namespace swift_ray::core {

// Rebuild before tracing: all source fans and cache fingerprints then use the
// selected angles. No post-trace geometry mutation or hidden reference override.
[[nodiscard]] inline swift_ray::core::SimulationCase withLaunchAngleArithmetic(
    const swift_ray::core::SimulationCase& simulation,
    swift_ray::core::LaunchAngleArithmetic arithmetic,
    swift_ray::core::LaunchAngleCountPolicy countPolicy = swift_ray::core::LaunchAngleCountPolicy::RespectInput) {
  auto fan = simulation.launchFan();
  fan.angleArithmetic = arithmetic;
  fan.countPolicy = countPolicy;
  return swift_ray::core::SimulationCase{
      simulation.environment(), simulation.sources(), simulation.receivers(),
      simulation.frequencies(), fan, simulation.integrator(),
      simulation.sourceBeamPattern(), simulation.runMode(), simulation.beamFamily(),
      simulation.fieldComponent(), simulation.curvatureMode(), simulation.beamWidthMode(),
      simulation.cervenyCoordinateSystem(), simulation.sourceGeometry(),
      SimulationValidationScope::Grid, simulation.traceCurvatureMode()};
}

}  // namespace swift_ray::core
