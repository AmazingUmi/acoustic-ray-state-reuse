#pragma once

#include <complex>
#include <cstddef>
#include <span>
#include <vector>

#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/model/simulation_case.hpp"

namespace swift_ray::core {

// Fused-only coherent-pressure destination. At a fixed receiver (range,
// depth), every frequency lane is contiguous:
//   ((range * depthCount) + depth) * frequencyCount + frequency.
class FusedPressureWorkspace {
 public:
  FusedPressureWorkspace(const ReceiverGrid& receivers,
                         std::size_t frequencyCount);

  [[nodiscard]] std::size_t rangeCount() const noexcept { return rangeCount_; }
  [[nodiscard]] std::size_t depthCount() const noexcept { return depthCount_; }
  [[nodiscard]] std::size_t frequencyCount() const noexcept { return frequencyCount_; }
  [[nodiscard]] std::span<std::complex<double>> cell(std::size_t rangeIndex,
                                                     std::size_t depthIndex) {
    return std::span<std::complex<double>>(
        pressure_.data() + cellOffset(rangeIndex, depthIndex), frequencyCount_);
  }
  [[nodiscard]] std::span<const std::complex<double>> cell(
      std::size_t rangeIndex, std::size_t depthIndex) const {
    return std::span<const std::complex<double>>(
        pressure_.data() + cellOffset(rangeIndex, depthIndex), frequencyCount_);
  }

  // Bitwise value copy only: no scaling, reduction, or reassociation.
  [[nodiscard]] FrequencyWorkspace materializeFrequency(
      std::size_t frequencyIndex, double frequency,
      const ReceiverGrid& receivers) const;

 private:
  [[nodiscard]] std::size_t cellOffset(std::size_t rangeIndex,
                                       std::size_t depthIndex) const {
    if (rangeIndex >= rangeCount_ || depthIndex >= depthCount_) [[unlikely]] {
      throwIndexOutOfRange();
    }
    return ((rangeIndex * depthCount_) + depthIndex) * frequencyCount_;
  }
  [[noreturn, gnu::cold, gnu::noinline]] static void throwIndexOutOfRange();

  std::size_t rangeCount_{};
  std::size_t depthCount_{};
  std::size_t frequencyCount_{};
  std::vector<std::complex<double>> pressure_;
};

}  // namespace swift_ray::core
