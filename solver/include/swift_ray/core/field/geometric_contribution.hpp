#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>

#include "swift_ray/core/numerics/vec2.hpp"

namespace swift_ray::core {

// Local mathematics only: callers retain segment/history gates, depth windows,
// active prefixes and product-specific accumulation. In particular Hat I/S
// consumes the unsquared hat weight, independently of coherent pressure.
struct GeometricSegmentFrame {
  Vec2 tangent;
  Vec2 normal;
};

[[nodiscard]] inline GeometricSegmentFrame geometricSegmentFrame(
    Vec2 segment, double length) noexcept {
  const Vec2 tangent = segment / length;
  return {tangent, {.range = -tangent.depth, .depth = tangent.range}};
}

struct GeometricReceiverSample {
  double interpolationWeight;
  double normalOffset;
  double q;
};

[[nodiscard]] inline GeometricReceiverSample cartesianGeometricReceiver(
    Vec2 offset, Vec2 tangent, Vec2 normal, double segmentLength,
    double leftQ, double rightQ) noexcept {
  const double weight = fortranDotProduct2D(offset, tangent) / segmentLength;
  const double normalOffset = std::abs(fortranDotProduct2D(offset, normal));
  return {weight, normalOffset, leftQ + weight * (rightQ - leftQ)};
}

// Receiver mathematics is shared, while the caller supplies its own native
// grid or independent-target predecessor and crossing semantics.
[[nodiscard]] inline GeometricReceiverSample rayCenteredGeometricReceiver(
    double receiverRange, double previousProjectedRange, double projectedRange,
    double previousNormalOffset, double normalOffset, double leftQ,
    double rightQ) noexcept {
  const double weight = (receiverRange - previousProjectedRange) /
                        (projectedRange - previousProjectedRange);
  const double normal = std::abs(previousNormalOffset +
                                 weight * (normalOffset - previousNormalOffset));
  return {weight, normal, leftQ + weight * (rightQ - leftQ)};
}

// These associations deliberately differ; do not fold them into one formula.
[[nodiscard]] inline double cartesianGeometricRadius(double q, double q0) noexcept {
  return std::abs(q / q0);
}
[[nodiscard]] inline double rayCenteredGeometricRadius(double q, double q0) noexcept {
  return std::abs(q) / q0;
}
[[nodiscard]] inline std::complex<double> rayCenteredBeamDelay(
    std::complex<double> left, std::complex<double> right, double weight) noexcept {
  return left + weight * (right - left);
}

struct GaussianFrequencyWidth {
  double wavelength;
  double wavelengthSigma;
  double segmentNearFieldSigma;
  double nearFieldSigma;
  double broadeningSigma;
};
[[nodiscard]] inline GaussianFrequencyWidth gaussianFrequencyWidth(
    double leftSoundSpeed, double frequency, double rightRealDelay) noexcept {
  const double wavelength = leftSoundSpeed / frequency;
  const double wavelengthSigma = std::numbers::pi * wavelength;
  const double segmentNearFieldSigma = static_cast<double>(0.2F) * frequency * rightRealDelay;
  const double nearFieldSigma = segmentNearFieldSigma / wavelength;
  return {wavelength, wavelengthSigma, segmentNearFieldSigma, nearFieldSigma,
          std::min(nearFieldSigma, wavelengthSigma)};
}
[[nodiscard]] inline double gaussianSegmentQTerm(
    double leftQ, double rightQ, double q0, double tangentRange) noexcept {
  return std::max(std::abs(leftQ), std::abs(rightQ)) / q0 / std::abs(tangentRange);
}
[[nodiscard]] inline double gaussianSegmentSigma(
    double segmentQTerm, const GaussianFrequencyWidth& width) noexcept {
  return std::max(segmentQTerm,
                  std::min(width.segmentNearFieldSigma, width.wavelengthSigma));
}

[[nodiscard]] inline double geometricHatWeight(double radius,
                                               double normalOffset) noexcept {
  return (radius - normalOffset) / radius;
}

[[nodiscard]] inline double cartesianHatAmplitudeBase(
    double sourceRatio, double soundSpeed, double q) noexcept {
  return sourceRatio * std::sqrt(soundSpeed / std::abs(q));
}

[[nodiscard]] inline double gaussianAmplitudeBase(
    double sourceRatio, double soundSpeed, double q0, double sigma) noexcept {
  return sourceRatio * std::sqrt(soundSpeed / (q0 * sigma));
}

[[nodiscard]] inline double geometricGaussianWeight(
    double geometricSigma, double sigma, double normalOffset) noexcept {
  const double normalizedOffset = normalOffset / sigma;
  return std::sqrt(geometricSigma / sigma) *
         std::exp(-0.5 * normalizedOffset * normalizedOffset);
}

// The sum reflection+caustic is passed in unchanged; the optional receiver
// crossing is applied afterwards, matching scalar and fused association.
[[nodiscard]] inline double geometricReceiverPhase(double phase,
                                                    bool crosses) noexcept {
  if (crosses) phase += std::numbers::pi / 2.0;
  return phase;
}

[[nodiscard]] inline double rayCenteredHatAmplitude(
    double scaledAmplitude, double sqrtAbsQ) noexcept {
  return scaledAmplitude / sqrtAbsQ;
}

// Geometric beam complex exponential helpers (NEVER used by Cerveny beams,
// whose complex phase includes a non-zero Gaussian attenuation imaginary part).
[[nodiscard]] [[gnu::always_inline]] inline std::complex<double>
negativeImaginaryExponentialLossless(double realPhase) noexcept {
  return {std::cos(realPhase), -std::sin(realPhase)};
}

[[nodiscard]] [[gnu::always_inline]] inline std::complex<double>
negativeImaginaryExponentialGeometric(std::complex<double> phase) noexcept {
  const double magnitude = std::exp(phase.imag());
  return {magnitude * std::cos(phase.real()),
          -magnitude * std::sin(phase.real())};
}

}  // namespace swift_ray::core
