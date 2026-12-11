#include "swift_ray/grid/eigenray_writer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "swift_ray/core/error.hpp"
#include "swift_ray/grid/ray_prefix_writer.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;
namespace {
std::int32_t checkedOriginInt32(std::size_t value, const char* label) {
  if (value >
      static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw ValidationError(std::string(label) + " exceeds the E int32 limit");
  }
  return static_cast<std::int32_t>(value);
}
}  // namespace

void EigenrayWriter::write(
    const std::filesystem::path& path, std::string_view title,
    const SimulationCase& simulation, double frequency,
    const RayPathCache& cache,
    const std::vector<std::pair<std::size_t, EigenrayHit>>& hits) {
  write(path, title, simulation, frequency,
        std::span<const RayPathCache>(&cache, 1U),
        std::span<const std::vector<std::pair<std::size_t, EigenrayHit>>>(&hits,
                                                                          1U));
}

void EigenrayWriter::write(
    const std::filesystem::path& path, std::string_view title,
    const SimulationCase& simulation, double frequency,
    std::span<const RayPathCache> sourceCaches,
    std::span<const std::vector<std::pair<std::size_t, EigenrayHit>>>
        sourceHits) {
  std::vector<RayPathSequence> sourcePaths;
  sourcePaths.reserve(sourceCaches.size());
  for (const RayPathCache& cache : sourceCaches) {
    if (!cache.frozen())
      throw ValidationError("eigenray writer requires a frozen cache");
    sourcePaths.emplace_back(cache.paths());
  }
  write(path, title, simulation, frequency, sourcePaths, sourceHits);
}

void EigenrayWriter::write(
    const std::filesystem::path& path, std::string_view title,
    const SimulationCase& simulation, double frequency,
    std::span<const RayPathSequence> sourcePaths,
    std::span<const std::vector<std::pair<std::size_t, EigenrayHit>>>
        sourceHits) {
  if (simulation.runMode() != SimulationRunMode::Eigenray)
    throw ValidationError("eigenray writer requires Eigenray run mode");
  if (!std::isfinite(frequency) || frequency <= 0.0)
    throw ValidationError(
        "eigenray writer frequency must be positive and finite");
  if (std::find(simulation.frequencies().values().begin(),
                simulation.frequencies().values().end(),
                frequency) == simulation.frequencies().values().end())
    throw ValidationError(
        "eigenray writer frequency is not in the simulation grid");
  if (sourcePaths.size() != simulation.sourceCount() ||
      sourceHits.size() != simulation.sourceCount()) {
    throw ValidationError(
        "eigenray writer source count must match the simulation");
  }
  std::size_t headerBeamCount = 0U;
  for (const RayPathSequence& paths : sourcePaths) headerBeamCount += paths.size();
  static_cast<void>(
      checkedOriginInt32(simulation.sourceCount(), "E source count"));
  static_cast<void>(checkedOriginInt32(headerBeamCount, "E launch-angle count"));
  std::filesystem::path temporary = path;
  temporary += ".tmp";
  try {
    std::ofstream output(temporary, std::ios::trunc);
    if (!output)
      throw SwiftRayError("unable to open eigenray output: " +
                         temporary.string());
    std::string outputTitle = "BELLHOP- ";
    outputTitle.append(title);
    if (outputTitle.size() > 70U) outputTitle.resize(70U);
    // BELLHOP ReadEnvironmentBell ray header: NSx NSy NSz (always 1 1 NSz in
    // 2-D runs); the per-source sections follow in source-depth order.
    const double topDepth = simulation.environment().seaSurface().depth();
    const double bottomDepth = simulation.environment().seabed().depth();
    output << '\'' << outputTitle << "'\n"
           << std::setprecision(std::numeric_limits<double>::max_digits10)
           << frequency << "\n1 1 " << simulation.sourceCount() << '\n'
           << headerBeamCount << " 1\n"
           << topDepth << '\n'
           << bottomDepth << "\n'rz'\n";
    std::vector<std::size_t> prefixScratch;
    for (std::size_t sourceIndex = 0U; sourceIndex < sourcePaths.size();
         ++sourceIndex) {
      const RayPathSequence& cache = sourcePaths[sourceIndex];
      std::size_t previousLaunchIndex = 0U;
      double previousLaunchAngle = 0.0;
      bool haveHit = false;
      for (const auto& [launchIndex, hit] : sourceHits[sourceIndex]) {
        if (launchIndex >= cache.size())
          throw ValidationError("eigenray launch index is out of range");
        if (haveHit && launchIndex < previousLaunchIndex)
          throw ValidationError("eigenray writer launch order is invalid");
        const RayPath& pathValue = cache.at(launchIndex);
        if (haveHit && pathValue.launchAngle < previousLaunchAngle)
          throw ValidationError("eigenray writer launch angle is out of order");
        if (hit.receiverRangeIndex >= simulation.receivers().rangeCount() ||
            hit.receiverDepthIndex >=
                simulation.receivers().receiversPerRange())
          throw ValidationError(
              "eigenray writer receiver index is out of range");
        if (hit.prefixPointCount < 2U ||
            hit.prefixPointCount > pathValue.points.size())
          throw ValidationError(
              "eigenray writer prefix point count is invalid");
        const auto encoded = ray_output_detail::prepareRayPrefix(
            pathValue, hit.prefixPointCount, topDepth, bottomDepth, prefixScratch);
        static_cast<void>(
            checkedOriginInt32(encoded.pointCount, "E point count"));
        static_cast<void>(
            checkedOriginInt32(encoded.topBounceCount, "E top bounce count"));
        static_cast<void>(checkedOriginInt32(encoded.bottomBounceCount,
                                             "E bottom bounce count"));
        output << pathValue.launchAngle * (180.0 / std::numbers::pi) << '\n'
               << encoded.pointCount << ' ' << encoded.topBounceCount
               << ' ' << encoded.bottomBounceCount << '\n';
        for (std::size_t i = 0U; i < encoded.pointCount; ++i) {
          const auto& position = pathValue.points[encoded.pointIndex(i)].position;
          output << position.range << ' ' << position.depth << '\n';
        }
        previousLaunchIndex = launchIndex;
        previousLaunchAngle = pathValue.launchAngle;
        haveHit = true;
      }
    }
    if (!output) throw SwiftRayError("failed while writing eigenray output");
    output.close();
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (error)
      throw SwiftRayError("unable to publish eigenray output: " +
                         error.message());
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    throw;
  }
}
}  // namespace swift_ray::grid
