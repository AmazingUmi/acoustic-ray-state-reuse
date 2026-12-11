#pragma once

#include "swift_ray/grid/forward_arrival_pipeline.hpp"
#include "swift_ray/grid/forward_tl_pipeline.hpp"

namespace swift_ray::grid::detail {

[[nodiscard]] ForwardTlQuantity forwardTlQuantity(const SimulationCase& simulation);
[[nodiscard]] bool isForwardTlIntensity(ForwardTlQuantity quantity);
[[nodiscard]] double forwardTlIntensity(std::complex<double> amplitude);

[[nodiscard]] double arrivalOutputScale(SourceGeometry geometry, double receiverRange);
[[nodiscard]] ForwardArrival forwardArrivalValue(
    const Arrival& arrival, double scale, double frequency);

template <typename Workspace>
ArrivalAccumulationStatistics arrivalOutputStatistics(const Workspace& workspace) {
  return {
      .candidateCount = workspace.candidateCount(),
      .appendCount = workspace.appendCount(),
      .mergeCount = workspace.mergeCount(),
      .cuspGuardCount = workspace.cuspGuardCount(),
      .weakestReplacementCount = workspace.weakestReplacementCount(),
      .capacityDiscardCount = workspace.capacityDiscardCount(),
      .saturatedCellCount = workspace.saturatedCellCount()};
}

}  // namespace swift_ray::grid::detail
