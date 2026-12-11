#pragma once

#include <atomic>
#include <cmath>
#include <complex>

namespace swift_ray::core {

// BELLHOP holds the TL field in single precision (COMPLEX U) and updates it as
//   U(iz,ir) = U(iz,ir) + CMPLX( contribution )
// so every beam contribution is rounded to binary32 and added in binary32,
// and ScalePressure multiplies by SNGL(factor) (I/S first take a binary32
// square root). With a binary64 accumulator the sum differs from BELLHOP by
// the accumulated binary32 rounding noise, which is far above binary32
// resolution whenever many beams reach one receiver (Cerveny beams, coherent
// cancellation). Reproducing the reference means reproducing these roundings.
//
// The policy is process-wide and is chosen once, before any worker thread
// starts, by the application (grid CLI: --accumulation, default binary32).
// Direct library callers keep the binary64 default.
namespace detail {
inline std::atomic<bool> binary32Accumulation{false};
}  // namespace detail

inline void setBinary32Accumulation(bool enabled) noexcept {
  detail::binary32Accumulation.store(enabled, std::memory_order_relaxed);
}

[[nodiscard]] inline bool binary32Accumulation() noexcept {
  return detail::binary32Accumulation.load(std::memory_order_relaxed);
}

[[nodiscard]] inline double accumulateLegacy(double cell,
                                             double increment) noexcept {
  if (binary32Accumulation()) {
    return static_cast<double>(static_cast<float>(cell) +
                               static_cast<float>(increment));
  }
  return cell + increment;
}

[[nodiscard]] inline std::complex<double> accumulateLegacy(
    std::complex<double> cell, std::complex<double> increment) noexcept {
  if (binary32Accumulation()) {
    return {accumulateLegacy(cell.real(), increment.real()),
            accumulateLegacy(cell.imag(), increment.imag())};
  }
  return cell + increment;
}

template <bool Binary32>
[[nodiscard]] [[gnu::always_inline]] inline double accumulateLegacyFixed(
    double cell, double increment) noexcept {
  if constexpr (Binary32) {
    return static_cast<double>(static_cast<float>(cell) +
                               static_cast<float>(increment));
  } else {
    return cell + increment;
  }
}

template <bool Binary32>
[[nodiscard]] [[gnu::always_inline]] inline std::complex<double>
accumulateLegacyFixed(std::complex<double> cell,
                      std::complex<double> increment) noexcept {
  if constexpr (Binary32) {
    return {accumulateLegacyFixed<true>(cell.real(), increment.real()),
            accumulateLegacyFixed<true>(cell.imag(), increment.imag())};
  } else {
    return cell + increment;
  }
}

template <bool Binary32>
[[nodiscard]] [[gnu::always_inline]] inline bool isUpdatedPressureFiniteFast(
    std::complex<double> updatedPressure) noexcept {
  if constexpr (Binary32) {
    // Both components are binary32 values widened to double (|x| <= 3.4e38),
    // so their double sum overflows iff at least one component is non-finite.
    return std::isfinite(updatedPressure.real() + updatedPressure.imag());
  } else {
    return std::isfinite(updatedPressure.real()) &&
           std::isfinite(updatedPressure.imag());
  }
}

// Final multiplication by SNGL(factor) in ScalePressure (binary32 product).
[[nodiscard]] inline double scaleLegacy(double value, double factor) noexcept {
  if (binary32Accumulation()) {
    return static_cast<double>(static_cast<float>(value) *
                               static_cast<float>(factor));
  }
  return value * factor;
}

[[nodiscard]] inline std::complex<double> scaleLegacy(
    std::complex<double> value, double factor) noexcept {
  if (binary32Accumulation()) {
    return {scaleLegacy(value.real(), factor), scaleLegacy(value.imag(), factor)};
  }
  return value * factor;
}

}  // namespace swift_ray::core
