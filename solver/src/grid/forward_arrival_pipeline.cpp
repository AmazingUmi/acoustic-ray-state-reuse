#include "swift_ray/grid/forward_arrival_pipeline.hpp"

#include "forward_product_values.hpp"
#include "swift_ray/core/field/real_arrival.hpp"

#include <cmath>
#include <complex>
#include <cstddef>
#include <iomanip>
#include <numbers>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace swift_ray::grid {
using namespace swift_ray::core;
using namespace swift_ray::core;
namespace {

void validateBeforeTrace(const swift_ray::core::SimulationCase& simulation,
                         swift_ray::core::RayFanTraceSettings traceSettings) {
  if (simulation.runMode() != swift_ray::core::SimulationRunMode::Arrivals)
    throw std::invalid_argument("forward ARR requires A; TL, R and E are excluded");
  if (!((simulation.beamFamily() == swift_ray::core::BeamFamily::GeometricHat &&
         (simulation.cervenyCoordinateSystem() ==
              swift_ray::core::CervenyCoordinateSystem::Cartesian ||
          simulation.cervenyCoordinateSystem() ==
              swift_ray::core::CervenyCoordinateSystem::RayCentered)) ||
        (simulation.beamFamily() == swift_ray::core::BeamFamily::GeometricGaussian &&
         simulation.cervenyCoordinateSystem() ==
             swift_ray::core::CervenyCoordinateSystem::Cartesian)))
    throw std::invalid_argument("forward ARR supports only G/g/B");
  if (traceSettings.workerCount == 0U)
    throw std::invalid_argument("forward ARR trace worker count must be positive");
  static_cast<void>(swift_ray::core::planArrivalCapacity(
      simulation.receivers().rangeCount() *
      simulation.receivers().receiversPerRange()));
  // ArrivalSolver checks projected amplitude inside its frequency loop. Do
  // the same source x launch-angle check before it traces any frozen fan.
  for (const auto& source : simulation.sources())
    for (const double angle : simulation.launchFanPlan().launchAngles) {
      const double amplitude = source.amplitude *
          simulation.sourceBeamPattern().amplitudeForLaunchAngle(angle);
      if (!std::isfinite(amplitude) || amplitude < 0.0)
        throw std::invalid_argument("forward ARR source-pattern amplitude overflows");
    }
}

}  // namespace

double detail::arrivalOutputScale(SourceGeometry geometry, double rangeMeters) {
  if (!std::isfinite(rangeMeters) || rangeMeters < 0.0)
    throw std::invalid_argument("forward ARR receiver range must be nonnegative");
  switch (geometry) {
    case swift_ray::core::SourceGeometry::Point:
      return rangeMeters == 0.0 ? 1.0e5 : 1.0 / std::sqrt(rangeMeters);
    case swift_ray::core::SourceGeometry::Line:
      return 4.0 * std::sqrt(std::numbers::pi);
  }
  throw std::invalid_argument("forward ARR source geometry is invalid");
}

ForwardArrival detail::forwardArrivalValue(
    const Arrival& arrival, double scale, double frequency) {
  const auto real = realArrivalParameters(
      scale * static_cast<double>(arrival.amplitude),
      static_cast<double>(arrival.phaseRadians),
      std::complex<double>(arrival.delaySeconds), frequency);
  return {
      .rawAmplitude = static_cast<double>(arrival.amplitude),
      .amplitude = real.amplitude,
      .phaseRadians = real.phaseRadians,
      .delaySeconds = real.delaySeconds,
      .sourceAngleDegrees = static_cast<double>(arrival.sourceDeclinationDegrees),
      .receiverAngleDegrees = static_cast<double>(arrival.receiverDeclinationDegrees),
      .topBounceCount = arrival.topBounceCount,
      .bottomBounceCount = arrival.bottomBounceCount};
}

template <typename Workspace>
ForwardArrivalBlock materializeArrivalBlock(const swift_ray::core::SimulationCase& simulation,
                                     std::size_t sourceIndex,
                                     std::size_t frequencyIndex,
                                     const Workspace& workspace) {
  const auto& source = simulation.sources().at(sourceIndex);
  const auto& receivers = simulation.receivers();
  ForwardArrivalBlock block{
      .sourceIndex = sourceIndex,
      .sourceDepthMeters = source.depth,
      .sourceAmplitude = source.amplitude,
      .frequencyIndex = frequencyIndex,
      .frequencyHz = simulation.frequencies().values().at(frequencyIndex),
      .capacity = workspace.capacity(),
  };
  block.accumulation = detail::arrivalOutputStatistics(workspace);
  block.cells.resize(workspace.receiverCellCount());
  for (std::size_t rangeIndex = 0U; rangeIndex < receivers.rangeCount(); ++rangeIndex) {
    const double scale = detail::arrivalOutputScale(simulation.sourceGeometry(),
                                     receivers.ranges()[rangeIndex]);
    for (std::size_t depthIndex = 0U;
         depthIndex < receivers.receiversPerRange(); ++depthIndex) {
      auto& output = block.cells[rangeIndex * receivers.receiversPerRange() +
                                 depthIndex];
      const auto native = workspace.arrivalsAt(depthIndex, rangeIndex);
      output.reserve(native.size());
      for (const auto& arrival : native) {
        output.push_back(detail::forwardArrivalValue(arrival, scale, block.frequencyHz));
      }
    }
  }
  return block;
}

ForwardArrivalBlock ForwardArrivalPipeline::materializeBlock(
    const swift_ray::core::SimulationCase& simulation, std::size_t si, std::size_t fi,
    const swift_ray::core::ArrivalWorkspace& workspace) {
  return materializeArrivalBlock(simulation, si, fi, workspace);
}
ForwardArrivalBlock ForwardArrivalPipeline::materializeBlock(
    const swift_ray::core::SimulationCase& simulation, std::size_t si, std::size_t fi,
    swift_ray::core::BroadbandArrivalWorkspace::FrequencyView workspace) {
  return materializeArrivalBlock(simulation, si, fi, workspace);
}

ForwardArrivalResult ForwardArrivalPipeline::run(
    const swift_ray::io::ParsedEnvironment& parsed,
    swift_ray::core::RayFanTraceSettings traceSettings) {
  return run(parsed.simulationCase, traceSettings);
}

ForwardArrivalResult ForwardArrivalPipeline::run(
    const swift_ray::core::SimulationCase& simulation,
    swift_ray::core::RayFanTraceSettings traceSettings) {
  validateBeforeTrace(simulation, traceSettings);
  ForwardArrivalResult result{
      .receivers = simulation.receivers(),
      .runMode = simulation.runMode(),
      .beamFamily = simulation.beamFamily(),
      .coordinates = simulation.cervenyCoordinateSystem(),
      .sourceGeometry = simulation.sourceGeometry(),
  };
  const std::size_t frequencyCount = simulation.frequencies().size();
  result.blocks.resize(simulation.sourceCount() * frequencyCount);
  result.solverStatistics = swift_ray::grid::ArrivalSolver::solve(
      simulation,
      [&](std::size_t frequencyIndex,
          const std::vector<swift_ray::core::RayPathCache>& caches,
          const std::vector<swift_ray::core::ArrivalWorkspace>& workspaces) {
        if (caches.size() != simulation.sourceCount() ||
            workspaces.size() != simulation.sourceCount())
          throw std::logic_error("forward ARR solver source dimension changed");
        for (std::size_t sourceIndex = 0U;
             sourceIndex < simulation.sourceCount(); ++sourceIndex) {
          auto block = materializeBlock(simulation, sourceIndex,
                                        frequencyIndex, workspaces[sourceIndex]);
          swift_ray::core::mergeArrivalAccumulationStatistics(
              result.totalAccumulation, block.accumulation);
          result.blocks[sourceIndex * frequencyCount + frequencyIndex] =
              std::move(block);
        }
      },
      true, traceSettings);
  return result;
}

}  // namespace swift_ray::grid
