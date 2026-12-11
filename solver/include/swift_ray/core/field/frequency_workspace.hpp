#pragma once

#include <complex>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include "swift_ray/core/field/legacy_accumulation.hpp"
#include "swift_ray/core/model/simulation_case.hpp"

namespace swift_ray::core {

struct RayFrequencyPoint {
  std::complex<double> complexTravelTime{};
  double amplitude{};
  double reflectionPhase{};
  bool active{true};
};

struct RayFrequencyState {
  double frequency{};
  std::vector<RayFrequencyPoint> points;
  // Set only on internally prepared influence prefixes. The original geometry
  // extent is independent of the number of stored points. Points through the
  // first inactive point are retained, including that point's physical state.
  std::size_t influenceGeometryPointCount{};
};

class FrequencyWorkspace {
 public:
  FrequencyWorkspace(double frequency, const ReceiverGrid& receivers);

  [[nodiscard]] double frequency() const noexcept;
  [[nodiscard]] std::size_t depthCount() const noexcept;
  [[nodiscard]] std::size_t rangeCount() const noexcept;
  [[nodiscard]] std::span<std::complex<double>> pressure() noexcept;
  [[nodiscard]] std::span<const std::complex<double>> pressure() const noexcept;
  // Accessors are defined here: influence kernels call them per receiver hit.
  [[nodiscard]] std::complex<double>& at(std::size_t depthIndex,
                                         std::size_t rangeIndex) {
    return pressure_[flatIndex(depthIndex, rangeIndex)];
  }
  [[nodiscard]] const std::complex<double>& at(std::size_t depthIndex,
                                               std::size_t rangeIndex) const {
    return pressure_[flatIndex(depthIndex, rangeIndex)];
  }
  void clear() noexcept;

 private:
  [[nodiscard]] std::size_t flatIndex(std::size_t depthIndex,
                                      std::size_t rangeIndex) const {
    if (depthIndex >= depthCount_ || rangeIndex >= rangeCount_) [[unlikely]] {
      throwIndexOutOfRange();
    }
    return depthIndex * rangeCount_ + rangeIndex;
  }
  // Throws std::out_of_range("frequency workspace index is out of range").
  [[noreturn, gnu::cold, gnu::noinline]] static void throwIndexOutOfRange();

  double frequency_;
  std::size_t depthCount_;
  std::size_t rangeCount_;
  std::vector<std::complex<double>> pressure_;
};

// I/S runs accumulate non-negative per-ray power before converting it to a
// pressure amplitude. Keep that state distinct from coherent complex pressure
// so the two accumulation laws cannot be mixed accidentally.
class IntensityWorkspace {
 public:
  IntensityWorkspace(double frequency, const ReceiverGrid& receivers);

  [[nodiscard]] double frequency() const noexcept;
  [[nodiscard]] std::size_t depthCount() const noexcept;
  [[nodiscard]] std::size_t rangeCount() const noexcept;
  [[nodiscard]] std::span<const double> intensity() const noexcept;
  [[nodiscard]] double at(std::size_t depthIndex, std::size_t rangeIndex) const {
    return intensity_[flatIndex(depthIndex, rangeIndex)];
  }
  // Defined here: the Gaussian and hat kernels call it once per receiver hit.
  template <bool Binary32>
  void addFixed(std::size_t depthIndex, std::size_t rangeIndex, double contribution) {
    const std::size_t index = flatIndex(depthIndex, rangeIndex);
    if (!std::isfinite(contribution) || contribution < 0.0) [[unlikely]] {
      throwBadContribution();
    }
    const double updated = accumulateLegacyFixed<Binary32>(intensity_[index], contribution);
    if (!std::isfinite(updated)) [[unlikely]] {
      throwNotFiniteAccumulation();
    }
    intensity_[index] = updated;
  }
  void add(std::size_t depthIndex, std::size_t rangeIndex, double contribution) {
    if (binary32Accumulation()) {
      addFixed<true>(depthIndex, rangeIndex, contribution);
    } else {
      addFixed<false>(depthIndex, rangeIndex, contribution);
    }
  }
  void clear() noexcept;

 private:
  // Fused intensity materialization is a bitwise lane copy into the payload;
  // bypassing add() avoids 0.0 + x reassociation and extra validation.
  friend class FusedIntensityWorkspace;

  [[nodiscard]] std::size_t flatIndex(std::size_t depthIndex,
                                      std::size_t rangeIndex) const {
    if (depthIndex >= depthCount_ || rangeIndex >= rangeCount_) [[unlikely]] {
      throwIndexOutOfRange();
    }
    return depthIndex * rangeCount_ + rangeIndex;
  }
  [[noreturn, gnu::cold, gnu::noinline]] static void throwIndexOutOfRange();
  // ValidationError("intensity contribution must be finite and non-negative").
  [[noreturn, gnu::cold, gnu::noinline]] static void throwBadContribution();
  // ValidationError("accumulated intensity must remain finite").
  [[noreturn, gnu::cold, gnu::noinline]] static void throwNotFiniteAccumulation();

  double frequency_;
  std::size_t depthCount_;
  std::size_t rangeCount_;
  std::vector<double> intensity_;
};

}  // namespace swift_ray::core
