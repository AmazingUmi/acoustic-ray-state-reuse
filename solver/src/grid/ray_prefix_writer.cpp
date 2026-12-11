#include "swift_ray/grid/ray_prefix_writer.hpp"

#include <algorithm>
#include <limits>
#include <numeric>

#include "swift_ray/core/error.hpp"

namespace swift_ray::grid::ray_output_detail {
using namespace swift_ray::core;
namespace {
constexpr std::size_t kMaximumWrittenRayPoints = 500'000U;
}

std::size_t terminalPrefixPointCount(const RayPath& path,
                                     const RayFrequencyState& frequencyState) {
  if (frequencyState.points.size() != path.points.size()) {
    throw ValidationError(
        "ray prefix frequency projection does not match "
        "geometry path");
  }
  std::size_t eventIndex = 0U;
  for (std::size_t pointIndex = 1U; pointIndex < frequencyState.points.size();
       ++pointIndex) {
    while (eventIndex < path.events.size() &&
           path.events[eventIndex].rayPointIndex < pointIndex) {
      ++eventIndex;
    }
    const bool incidentReflectionPoint =
        eventIndex < path.events.size() &&
        path.events[eventIndex].rayPointIndex == pointIndex;
    if (!incidentReflectionPoint && !frequencyState.points[pointIndex].active) {
      return pointIndex + 1U;
    }
  }
  return path.points.size();
}

PreparedRayPrefix prepareRayPrefix(const RayPath& path,
                                   std::size_t prefixPointCount, double topDepth,
                                   double bottomDepth,
                                   std::vector<std::size_t>& scratch) {
  if (path.points.empty()) {
    throw ValidationError("ray writer cannot write an empty ray path");
  }
  if (prefixPointCount == 0U || prefixPointCount > path.points.size()) {
    throw ValidationError("ray writer prefix point count is out of range");
  }
  const std::size_t skip =
      std::max(prefixPointCount / kMaximumWrittenRayPoints, std::size_t{1U});
  scratch.clear();
  if (skip > 1U) {
    scratch.reserve(std::min(prefixPointCount, kMaximumWrittenRayPoints + 2U));
    scratch.push_back(0U);
    for (std::size_t index = 1U; index < prefixPointCount; ++index) {
      const double depth = path.points[index].position.depth;
      const bool nearBoundary =
          std::min(bottomDepth - depth, depth - topDepth) < 0.2;
      const bool stridePoint = ((index + 1U) % skip) == 0U;
      const bool terminal = index + 1U == prefixPointCount;
      if (nearBoundary || stridePoint || terminal) {
        scratch.push_back(index);
      }
    }
  }

  PreparedRayPrefix result{
      .pointCount = scratch.empty() ? prefixPointCount : scratch.size(),
      .sampledIndices = scratch};
  for (const ReflectionEvent& event : path.events) {
    if (event.reflectedRayPointIndex >= prefixPointCount) {
      continue;
    }
    std::size_t* count = event.boundary == ReflectionBoundary::SeaSurface
                             ? &result.topBounceCount
                             : &result.bottomBounceCount;
    if (*count == std::numeric_limits<std::size_t>::max()) {
      throw ValidationError("ray writer bounce count exceeds size_t");
    }
    ++*count;
  }
  return result;
}

EncodedRayPrefix encodeRayPrefix(const RayPath& path,
                                 std::size_t prefixPointCount, double topDepth,
                                 double bottomDepth) {
  EncodedRayPrefix encoded;
  const auto prepared = prepareRayPrefix(path, prefixPointCount, topDepth,
                                         bottomDepth, encoded.pointIndices);
  if (prepared.sampledIndices.empty()) {
    encoded.pointIndices.resize(prepared.pointCount);
    std::iota(encoded.pointIndices.begin(), encoded.pointIndices.end(), std::size_t{0U});
  }
  encoded.topBounceCount = prepared.topBounceCount;
  encoded.bottomBounceCount = prepared.bottomBounceCount;
  return encoded;
}

}  // namespace swift_ray::grid::ray_output_detail
