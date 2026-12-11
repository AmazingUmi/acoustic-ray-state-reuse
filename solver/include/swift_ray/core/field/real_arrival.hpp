#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "swift_ray/core/field/arrival.hpp"

namespace swift_ray::core {

struct RealArrivalParameters {
  double amplitude{};
  double phaseRadians{};
  double delaySeconds{};
};

namespace detail {
[[nodiscard]] inline RealArrivalParameters realArrivalFromLogAmplitude(
    long double logAmplitude, double phaseRadians, std::complex<double> delay,
    double frequencyHz) {
  const long double exponent = 2.0L * std::numbers::pi_v<long double> *
      static_cast<long double>(frequencyHz) * static_cast<long double>(delay.imag());
  const long double outputLogAmplitude = logAmplitude + exponent;
  if (outputLogAmplitude > std::log(static_cast<long double>(std::numeric_limits<double>::max())))
    throw std::overflow_error("REAL ARR amplitude overflow");
  const double result = static_cast<double>(std::exp(outputLogAmplitude));
  if (!std::isfinite(result)) throw std::overflow_error("REAL ARR amplitude overflow");
  return {result, phaseRadians, delay.real()};
}
}  // namespace detail

// Preserve A exp(i phase) exp(-i 2 pi f delay) at this frequency while
// absorbing the imaginary delay into the real, nonnegative amplitude.
[[nodiscard]] inline RealArrivalParameters realArrivalParameters(
    double amplitude, double phaseRadians, std::complex<double> delay,
    double frequencyHz) {
  if (!std::isfinite(frequencyHz) || frequencyHz <= 0.0 ||
      !std::isfinite(amplitude) || amplitude < 0.0 ||
      !std::isfinite(phaseRadians) || !std::isfinite(delay.real()) ||
      !std::isfinite(delay.imag()) || hasNegativeArrivalDelay(delay.real()))
    throw std::invalid_argument("REAL ARR requires finite parameters, positive frequency, and nonnegative amplitude and delay");
  // Validate even zero-amplitude records. Zero and final underflow remain zero.
  if (amplitude == 0.0 || delay.imag() == 0.0)
    return {amplitude, phaseRadians, delay.real()};
  return detail::realArrivalFromLogAmplitude(
      std::log(static_cast<long double>(amplitude)), phaseRadians, delay, frequencyHz);
}

[[nodiscard]] inline RealArrivalParameters realArrivalParameters(
    std::complex<double> coefficient, std::complex<double> delay, double frequencyHz) {
  if (!std::isfinite(coefficient.real()) || !std::isfinite(coefficient.imag()))
    throw std::invalid_argument("REAL ARR coefficient must be finite");
  const double amplitude = std::abs(coefficient);
  const double phase = std::arg(coefficient);
  if (std::isfinite(amplitude))
    return realArrivalParameters(amplitude, phase, delay, frequencyHz);
  // Finite components can have a magnitude larger than double. Validate the
  // other inputs, then form its log without overflowing before attenuation.
  static_cast<void>(realArrivalParameters(0.0, phase, delay, frequencyHz));
  const double larger = std::max(std::abs(coefficient.real()), std::abs(coefficient.imag()));
  const double smaller = std::min(std::abs(coefficient.real()), std::abs(coefficient.imag()));
  const long double ratio = static_cast<long double>(smaller) / larger;
  const long double logAmplitude = std::log(static_cast<long double>(larger)) +
      0.5L * std::log1p(ratio * ratio);
  return detail::realArrivalFromLogAmplitude(logAmplitude, phase, delay, frequencyHz);
}

}  // namespace swift_ray::core
