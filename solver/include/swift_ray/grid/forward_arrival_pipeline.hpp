#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <vector>

#include "swift_ray/core/field/arrival_accumulator.hpp"
#include "swift_ray/core/field/broadband_arrival_workspace.hpp"
#include "swift_ray/io/environment_parser.hpp"
#include "swift_ray/grid/arrival_solver.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;
using namespace swift_ray::core;

// The native AddArr lane first stores float32 Arrival records. This public
// transport widens those records to double and applies the reference writer's
// source-geometry/range amplitude normalization without another float32 cast.
struct ForwardArrival {
  double rawAmplitude{};  // native float32 Arrival.amplitude widened to double
  double amplitude{};  // normalized with imaginary-delay attenuation absorbed
  double phaseRadians{};
  double delaySeconds{};
  double sourceAngleDegrees{};
  double receiverAngleDegrees{};
  std::int32_t topBounceCount{};
  std::int32_t bottomBounceCount{};
  friend bool operator==(const ForwardArrival&, const ForwardArrival&) = default;
};

// One physical source and one frequency. Cells follow range-major then
// depth-major order. Each lane keeps the native AddArr encounter/order and
// merge/capacity decisions; no trajectory sorting or regrouping is applied.
struct ForwardArrivalBlock {
  std::size_t sourceIndex{};
  double sourceDepthMeters{};
  double sourceAmplitude{};
  std::size_t frequencyIndex{};
  double frequencyHz{};
  swift_ray::core::ArrivalCapacityPlan capacity{};
  swift_ray::core::ArrivalAccumulationStatistics accumulation{};
  std::vector<std::vector<ForwardArrival>> cells{};
};

struct ForwardArrivalResult {
  swift_ray::core::ReceiverGrid receivers;
  swift_ray::core::SimulationRunMode runMode;
  swift_ray::core::BeamFamily beamFamily;
  swift_ray::core::CervenyCoordinateSystem coordinates;
  swift_ray::core::SourceGeometry sourceGeometry;
  std::vector<ForwardArrivalBlock> blocks{};  // source-major, frequency-major
  swift_ray::core::ArrivalAccumulationStatistics totalAccumulation{};
  // ArrivalSolver::solve holds all source-local frozen fans concurrently and
  // reuses them over frequencies. peakRayCacheBytes is the maximum ONE source
  // cache, not the sum across sources or a process RSS bound.
  swift_ray::grid::ArrivalSolverStatistics solverStatistics{};
};

class ForwardArrivalPipeline {
 public:
  [[nodiscard]] static ForwardArrivalResult run(
      const swift_ray::io::ParsedEnvironment& parsed,
      swift_ray::core::RayFanTraceSettings traceSettings = {});
  [[nodiscard]] static ForwardArrivalResult run(
      const swift_ray::core::SimulationCase& simulation,
      swift_ray::core::RayFanTraceSettings traceSettings = {});

  [[nodiscard]] static ForwardArrivalBlock materializeBlock(
      const swift_ray::core::SimulationCase& simulation, std::size_t sourceIndex,
      std::size_t frequencyIndex, const swift_ray::core::ArrivalWorkspace& workspace);
  [[nodiscard]] static ForwardArrivalBlock materializeBlock(
      const swift_ray::core::SimulationCase& simulation, std::size_t sourceIndex,
      std::size_t frequencyIndex, swift_ray::core::BroadbandArrivalWorkspace::FrequencyView workspace);
};

}  // namespace swift_ray::grid
