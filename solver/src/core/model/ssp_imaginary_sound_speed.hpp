#pragma once

#include <cmath>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/model/sound_speed_types.hpp"

namespace swift_ray::core::detail {

// The exact converted node values avoid rounding below zero at polynomial
// endpoints. Preserve each backend's interpolation elsewhere, including
// finite non-negative extrapolation.
template <class Interpolate>
[[nodiscard]] double imaginarySoundSpeed(
    double depth, double shallowDepth, double deepDepth,
    double shallowSpeed, double deepSpeed, SspReflectionEdge reflectionEdge,
    Interpolate interpolate) {
  if (depth == shallowDepth) return shallowSpeed;
  if (depth == deepDepth) return deepSpeed;
  const double imaginary = interpolate();
  if (std::isfinite(imaginary)) {
    if (imaginary >= 0.0) return imaginary;
    if (reflectionEdge == SspReflectionEdge::Shallow && depth < shallowDepth) {
      return shallowSpeed;
    }
    if (reflectionEdge == SspReflectionEdge::Deep && depth > deepDepth) {
      return deepSpeed;
    }
  }
  throw ValidationError(
      "interpolated imaginary sound speed must be finite and non-negative");
}

[[nodiscard]] inline double linearImaginarySoundSpeed(
    double depth, double shallowDepth, double deepDepth,
    double shallowSpeed, double deepSpeed, SspReflectionEdge reflectionEdge) {
  return imaginarySoundSpeed(depth, shallowDepth, deepDepth, shallowSpeed,
      deepSpeed, reflectionEdge, [&] {
        const double weight = (depth - shallowDepth) / (deepDepth - shallowDepth);
        return (1.0 - weight) * shallowSpeed + weight * deepSpeed;
      });
}

// Mirrors sspMod.f90 cLinear: cimag = AIMAG(SSP%c(i) + (z - z(i)) * SSP%cz(i)).
// Exact lossless endpoints keep 0.0 so slope rounding cannot produce a tiny
// negative value or spurious non-zero attenuation at a boundary node.
[[nodiscard]] inline double cLinearImaginarySoundSpeed(
    double depth, double shallowDepth, double deepDepth,
    double shallowSpeed, double deepSpeed, double imaginaryGradient,
    SspReflectionEdge reflectionEdge) {
  if (depth == shallowDepth) return shallowSpeed;
  if (depth == deepDepth && deepSpeed == 0.0) return 0.0;
  const double imaginary =
      shallowSpeed + (depth - shallowDepth) * imaginaryGradient;
  if (std::isfinite(imaginary)) {
    if (imaginary >= 0.0) return imaginary;
    if (reflectionEdge == SspReflectionEdge::Shallow && depth < shallowDepth) {
      return shallowSpeed;
    }
    if (reflectionEdge == SspReflectionEdge::Deep && depth > deepDepth) {
      return deepSpeed;
    }
  }
  throw ValidationError(
      "interpolated imaginary sound speed must be finite and non-negative");
}

}  // namespace swift_ray::core::detail
