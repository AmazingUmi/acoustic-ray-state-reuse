#include "swift_ray/core/model/cubic_spline_ssp.hpp"

#include <algorithm>
#include <complex>

#include "swift_ray/core/error.hpp"

namespace swift_ray::core {

CubicSplineSsp::CubicSplineSsp(const SoundSpeedProfile& profile) {
  const std::vector<SoundSpeedPoint>& points = profile.points();
  std::vector<std::complex<double>> soundSpeeds;
  depths_.reserve(points.size());
  soundSpeeds.reserve(points.size());
  densitySegments_.reserve(points.size() - 1U);
  for (const SoundSpeedPoint& point : points) {
    depths_.push_back(point.depth);
    soundSpeeds.emplace_back(point.soundSpeed, 0.0);
  }
  for (std::size_t index = 0U; index + 1U < points.size(); ++index) {
    densitySegments_.push_back(
        {.minimumDepth = points[index].depth,
         .maximumDepth = points[index + 1U].depth,
         .densityAtMinimumDepth = points[index].density,
         .densityAtMaximumDepth = points[index + 1U].density});
  }
  const std::vector<ComplexSplinePolynomial> complexCoefficients =
      computeCubicSplineCoefficients(depths_, soundSpeeds);
  coefficients_.reserve(complexCoefficients.size());
  for (const ComplexSplinePolynomial& poly : complexCoefficients) {
    coefficients_.push_back({.value = poly.value.real(),
                             .derivative = poly.derivative.real(),
                             .curvature = poly.curvature.real(),
                             .thirdDerivative = poly.thirdDerivative.real()});
  }
}

void CubicSplineSsp::throwInvalid(const char* message) {
  throw ValidationError(message);
}

std::size_t CubicSplineSsp::locateSegmentOutsideHint(double depth) const {
  if (depth < depths_.front()) {
    return 0U;
  }
  if (depth > depths_.back()) {
    return segmentCount() - 1U;
  }
  const auto upperNode =
      std::lower_bound(depths_.begin(), depths_.end(), depth);
  if (upperNode == depths_.begin()) {
    return 0U;
  }
  const std::size_t upperNodeIndex =
      static_cast<std::size_t>(upperNode - depths_.begin());
  return std::min(upperNodeIndex - 1U, segmentCount() - 1U);
}

SoundSpeedSample CubicSplineSsp::evaluateAtSegment(
    Vec2 position, std::size_t segmentIndex) const {
  if (segmentIndex >= segmentCount()) {
    throw ValidationError("SSP segment index is out of range");
  }
  const DensitySegment& segment = densitySegments_[segmentIndex];
  if (position.depth < segment.minimumDepth ||
      position.depth > segment.maximumDepth) {
    throw ValidationError("SSP query depth is outside the selected segment");
  }
  return evaluatePolynomial(position, segmentIndex);
}

}  // namespace swift_ray::core
