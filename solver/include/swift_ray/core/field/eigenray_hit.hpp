#pragma once

#include <cstddef>

namespace swift_ray::core {

struct EigenrayHit final {
  std::size_t receiverRangeIndex{};
  std::size_t receiverDepthIndex{};
  // Exclusive endpoint of the frozen ray prefix for this hit.
  std::size_t prefixPointCount{};
};

}  // namespace swift_ray::core
