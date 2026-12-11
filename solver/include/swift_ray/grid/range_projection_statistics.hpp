#pragma once

#include <cstddef>
#include <vector>

namespace swift_ray::grid {

// One source's bounded projection buffer: worker-count-invariant 8-ray block
// slots (capped to an 8 MiB target L3 batch buffer) for multiple workers
// (reused across blocks), or longest-ray capacity reused ray by ray for one
// worker. Counts describe actual projector work, independent of worker
// scheduling.
struct RangeProjectionStatistics {
  std::size_t projectionBudgetBytes{};
  std::size_t projectionBufferPeakBytes{};
  // Conservative per-frequency slot capacity charge used for frequency batch
  // admission (ray-block slots for multi-worker, longest ray for one worker).
  // The actual compact payload is reported by projectionBufferPeakBytes.
  std::size_t projectionBytesPerFrequency{};
  std::size_t projectionBatchFrequencyCapacity{};
  std::size_t projectionBatchCount{};
  std::size_t projectedRayFrequencyPairs{};
  std::vector<std::size_t> projectionBatchFrequencyCounts;
};

}  // namespace swift_ray::grid
