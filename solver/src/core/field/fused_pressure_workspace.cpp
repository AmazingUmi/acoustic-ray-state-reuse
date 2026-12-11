#include "swift_ray/core/field/fused_pressure_workspace.hpp"

#include <limits>
#include <stdexcept>

#include "swift_ray/core/error.hpp"

namespace swift_ray::core {
namespace {

[[nodiscard]] std::size_t checkedProduct(std::size_t lhs, std::size_t rhs) {
  if (lhs != 0U && rhs > std::numeric_limits<std::size_t>::max() / lhs) {
    throw ValidationError(
        "fused pressure-workspace dimensions overflow size_t");
  }
  return lhs * rhs;
}

}  // namespace

FusedPressureWorkspace::FusedPressureWorkspace(const ReceiverGrid& receivers,
                                               std::size_t frequencyCount)
    : rangeCount_(receivers.rangeCount()),
      depthCount_(receivers.receiversPerRange()),
      frequencyCount_(frequencyCount),
      pressure_(checkedProduct(checkedProduct(rangeCount_, depthCount_),
                               frequencyCount_)) {
  if (rangeCount_ == 0U || depthCount_ == 0U || frequencyCount_ == 0U) {
    throw ValidationError(
        "fused pressure workspace requires non-empty dimensions");
  }
}

FrequencyWorkspace FusedPressureWorkspace::materializeFrequency(
    std::size_t frequencyIndex, double frequency,
    const ReceiverGrid& receivers) const {
  if (frequencyIndex >= frequencyCount_) {
    throw std::out_of_range(
        "fused pressure-workspace frequency index is out of range");
  }
  if (receivers.rangeCount() != rangeCount_ ||
      receivers.receiversPerRange() != depthCount_) {
    throw ValidationError(
        "fused pressure workspace and receiver-grid sizes must match");
  }

  FrequencyWorkspace workspace(frequency, receivers);
  std::span<std::complex<double>> destination = workspace.pressure();
  for (std::size_t depthIndex = 0U; depthIndex < depthCount_; ++depthIndex) {
    for (std::size_t rangeIndex = 0U; rangeIndex < rangeCount_; ++rangeIndex) {
      destination[depthIndex * rangeCount_ + rangeIndex] =
          cell(rangeIndex, depthIndex)[frequencyIndex];
    }
  }
  return workspace;
}

void FusedPressureWorkspace::throwIndexOutOfRange() {
  throw std::out_of_range("fused pressure-workspace index is out of range");
}

}  // namespace swift_ray::core
