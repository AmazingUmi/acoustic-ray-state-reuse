#pragma once

#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/grid/single_frequency_solver.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;

// Receives the per-source workspace sequence for one frequency. The vector is
// indexed by SimulationCase::sources() order (depth ascending) and sized
// sourceCount(); the workspaces are frequency-local product state and never
// written back to the frozen caches.
using RayReuseFrequencyConsumer =
    std::function<void(std::size_t frequencyIndex,
                       std::vector<FrequencyWorkspace>&& sourceWorkspaces,
                       const SingleFrequencyTimings& timings)>;

}  // namespace swift_ray::grid
