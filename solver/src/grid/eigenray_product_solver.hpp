#pragma once

#include <span>

#include "swift_ray/grid/eigenray_solver.hpp"

namespace swift_ray::grid::detail {

// Product writers borrow the logical paths directly, without materializing
// the public consumer's contiguous cache of one RayPath per hit.
using EigenrayProductConsumer = std::function<void(
    std::size_t, std::span<const RayPathSequence>,
    const std::vector<EigenraySourceHits>&)>;

[[nodiscard]] EigenraySolverStatistics solveEigenrayProduct(
    const SimulationCase&, const EigenrayProductConsumer&, bool verifyCache,
    RayFanTraceSettings);

}  // namespace swift_ray::grid::detail
