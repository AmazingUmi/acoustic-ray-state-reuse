#include "swift_ray/core/field/fused_intensity_workspace.hpp"

#include <limits>
#include <stdexcept>

#include "swift_ray/core/error.hpp"

namespace swift_ray::core {
namespace {

[[nodiscard]] std::size_t checkedProduct(std::size_t lhs, std::size_t rhs) {
  if (lhs != 0U && rhs > std::numeric_limits<std::size_t>::max() / lhs) {
    throw ValidationError(
        "fused intensity-workspace dimensions overflow size_t");
  }
  return lhs * rhs;
}

}  // namespace

FusedIntensityWorkspace::FusedIntensityWorkspace(const ReceiverGrid& receivers,
                                                 std::size_t frequencyCount)
    : rangeCount_(receivers.rangeCount()),
      depthCount_(receivers.receiversPerRange()),
      frequencyCount_(frequencyCount),
      intensity_(checkedProduct(checkedProduct(rangeCount_, depthCount_),
                                frequencyCount_)) {
  if (rangeCount_ == 0U || depthCount_ == 0U || frequencyCount_ == 0U) {
    throw ValidationError(
        "fused intensity workspace requires non-empty dimensions");
  }
}

IntensityWorkspace FusedIntensityWorkspace::materializeIntensityFrequency(
    std::size_t frequencyIndex, double frequency,
    const ReceiverGrid& receivers) const {
  if (frequencyIndex >= frequencyCount_) {
    throw std::out_of_range(
        "fused intensity-workspace frequency index is out of range");
  }
  if (receivers.rangeCount() != rangeCount_ ||
      receivers.receiversPerRange() != depthCount_) {
    throw ValidationError(
        "fused intensity workspace and receiver-grid sizes must match");
  }

  IntensityWorkspace workspace(frequency, receivers);
  // Legacy IntensityWorkspace layout is depth-major
  // (flatIndex = depthIndex * rangeCount + rangeIndex), the same mapping the
  // pressure workspace materializes into FrequencyWorkspace::pressure().
  std::span<double> destination = workspace.intensity_;
  for (std::size_t depthIndex = 0U; depthIndex < depthCount_; ++depthIndex) {
    for (std::size_t rangeIndex = 0U; rangeIndex < rangeCount_; ++rangeIndex) {
      destination[depthIndex * rangeCount_ + rangeIndex] =
          cell(rangeIndex, depthIndex)[frequencyIndex];
    }
  }
  return workspace;
}

void FusedIntensityWorkspace::throwIndexOutOfRange() {
  throw std::out_of_range("fused intensity-workspace index is out of range");
}

}  // namespace swift_ray::core
