#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "swift_ray/core/cache/ray_path_cache.hpp"
#include "swift_ray/core/field/eigenray_hit.hpp"
#include "swift_ray/core/model/simulation_case.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;

class EigenrayWriter {
 public:
  static void write(
      const std::filesystem::path& path, std::string_view title,
      const SimulationCase& simulation, double frequency,
      std::span<const RayPathSequence> sourcePaths,
      std::span<const std::vector<std::pair<std::size_t, EigenrayHit>>> sourceHits);

  // Single-source entry. Requires simulation.sourceCount() == 1; multi-source
  // simulations must use the per-source overload below.
  static void write(
      const std::filesystem::path& path, std::string_view title,
      const SimulationCase& simulation, double frequency,
      const RayPathCache& cache,
      const std::vector<std::pair<std::size_t, EigenrayHit>>& hits);

  // Per-source entry. Each source cache holds exactly the eigenrays found (any
  // number, launch angles ascending) and may be empty. The header carries
  // `1 1 NSz` and a beam count equal to the total number of eigenrays in the
  // caches; the body holds one hit section per source in
  // SimulationCase::sources() order (depth ascending), hits in launch order.
  static void write(
      const std::filesystem::path& path, std::string_view title,
      const SimulationCase& simulation, double frequency,
      std::span<const RayPathCache> sourceCaches,
      std::span<const std::vector<std::pair<std::size_t, EigenrayHit>>>
          sourceHits);
};

}  // namespace swift_ray::grid
