#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/ray/ray_path.hpp"

namespace swift_ray::grid::ray_output_detail {
using namespace swift_ray::core;

struct EncodedRayPrefix {
  std::vector<std::size_t> pointIndices;
  std::size_t topBounceCount{};
  std::size_t bottomBounceCount{};
};

struct PreparedRayPrefix {
  std::size_t pointCount{};
  std::size_t topBounceCount{};
  std::size_t bottomBounceCount{};
  // Empty means the output contains every point in the prefix.
  std::span<const std::size_t> sampledIndices;

  [[nodiscard]] std::size_t pointIndex(std::size_t outputIndex) const noexcept {
    return sampledIndices.empty() ? outputIndex : sampledIndices[outputIndex];
  }
};

// The sampled view is valid until scratch changes. Contiguous prefixes need
// no index allocation or scan; the writers keep one scratch across rays.
[[nodiscard]] PreparedRayPrefix prepareRayPrefix(
    const RayPath& path, std::size_t prefixPointCount, double topDepth,
    double bottomDepth, std::vector<std::size_t>& scratch);

[[nodiscard]] std::size_t terminalPrefixPointCount(
    const RayPath& path, const RayFrequencyState& frequencyState);

// Encodes the BELLHOP RAY point prefix. prefixPointCount is exclusive and may
// include the first inactive terminal point, but never the inactive suffix.
[[nodiscard]] EncodedRayPrefix encodeRayPrefix(const RayPath& path,
                                               std::size_t prefixPointCount,
                                               double topDepth,
                                               double bottomDepth);

}  // namespace swift_ray::grid::ray_output_detail
