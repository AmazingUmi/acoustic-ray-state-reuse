#include "swift_ray/core/field/legacy_accumulation.hpp"
#include "swift_ray/core/field/frequency_workspace.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "swift_ray/core/error.hpp"

namespace swift_ray::core {
namespace {

std::size_t checkedProduct(std::size_t lhs, std::size_t rhs) {
  if (lhs != 0U && rhs > std::numeric_limits<std::size_t>::max() / lhs) {
    throw ValidationError("receiver-grid dimensions overflow size_t");
  }
  return lhs * rhs;
}

}  // namespace

FrequencyWorkspace::FrequencyWorkspace(double frequency,
                                       const ReceiverGrid& receivers)
    : frequency_(frequency),
      depthCount_(receivers.receiversPerRange()),
      rangeCount_(receivers.rangeCount()),
      pressure_(checkedProduct(depthCount_, rangeCount_)) {
  if (!std::isfinite(frequency_) || frequency_ <= 0.0) {
    throw ValidationError("workspace frequency must be positive and finite");
  }
}

double FrequencyWorkspace::frequency() const noexcept { return frequency_; }

std::size_t FrequencyWorkspace::depthCount() const noexcept {
  return depthCount_;
}

std::size_t FrequencyWorkspace::rangeCount() const noexcept {
  return rangeCount_;
}

std::span<std::complex<double>> FrequencyWorkspace::pressure() noexcept {
  return pressure_;
}

std::span<const std::complex<double>> FrequencyWorkspace::pressure()
    const noexcept {
  return pressure_;
}

void FrequencyWorkspace::clear() noexcept {
  std::fill(pressure_.begin(), pressure_.end(), std::complex<double>{});
}

void FrequencyWorkspace::throwIndexOutOfRange() {
  throw std::out_of_range("frequency workspace index is out of range");
}

IntensityWorkspace::IntensityWorkspace(double frequency,
                                       const ReceiverGrid& receivers)
    : frequency_(frequency),
      depthCount_(receivers.receiversPerRange()),
      rangeCount_(receivers.rangeCount()),
      intensity_(checkedProduct(depthCount_, rangeCount_)) {
  if (!std::isfinite(frequency_) || frequency_ <= 0.0) {
    throw ValidationError(
        "intensity-workspace frequency must be positive and finite");
  }
}

double IntensityWorkspace::frequency() const noexcept { return frequency_; }

std::size_t IntensityWorkspace::depthCount() const noexcept {
  return depthCount_;
}

std::size_t IntensityWorkspace::rangeCount() const noexcept {
  return rangeCount_;
}

std::span<const double> IntensityWorkspace::intensity() const noexcept {
  return intensity_;
}

void IntensityWorkspace::throwBadContribution() {
  throw ValidationError(
      "intensity contribution must be finite and non-negative");
}

void IntensityWorkspace::throwNotFiniteAccumulation() {
  throw ValidationError("accumulated intensity must remain finite");
}

void IntensityWorkspace::clear() noexcept {
  std::fill(intensity_.begin(), intensity_.end(), 0.0);
}

void IntensityWorkspace::throwIndexOutOfRange() {
  throw std::out_of_range("intensity-workspace index is out of range");
}

}  // namespace swift_ray::core
