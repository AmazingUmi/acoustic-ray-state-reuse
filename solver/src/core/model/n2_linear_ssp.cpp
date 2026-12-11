#include "swift_ray/core/model/n2_linear_ssp.hpp"

#include <algorithm>
#include <cmath>

#include "swift_ray/core/error.hpp"

namespace swift_ray::core {

N2LinearSsp::N2LinearSsp(const SoundSpeedProfile& profile) {
  const std::vector<SoundSpeedPoint>& points = profile.points();
  depths_.reserve(points.size());
  segments_.reserve(points.size() - 1U);
  for (const SoundSpeedPoint& point : points) {
    depths_.push_back(point.depth);
  }
  const std::vector<double>& imaginary = profile.geometryImaginarySpeeds();
  complexGeometry_ = std::any_of(imaginary.begin(), imaginary.end(),
                                 [](double value) { return value != 0.0; });
  for (std::size_t index = 0U; index + 1U < points.size(); ++index) {
    const double interval = points[index + 1U].depth - points[index].depth;
    const double firstN2 =
        1.0 / (points[index].soundSpeed * points[index].soundSpeed);
    const double secondN2 =
        1.0 / (points[index + 1U].soundSpeed * points[index + 1U].soundSpeed);
    const double gradient = (secondN2 - firstN2) / interval;
    if (!std::isfinite(gradient)) {
      throw ValidationError("N2-linear coefficient must be finite");
    }
    Segment segment{.minimumDepth = points[index].depth,
                    .maximumDepth = points[index + 1U].depth,
                    .n2AtMinimumDepth = firstN2,
                    .n2AtMaximumDepth = secondN2,
                    .n2DepthGradient = gradient,
                    .densityAtMinimumDepth = points[index].density,
                    .densityAtMaximumDepth = points[index + 1U].density};
    if (complexGeometry_) {
      const std::complex<double> firstSpeed{points[index].soundSpeed,
                                            imaginary[index]};
      const std::complex<double> secondSpeed{points[index + 1U].soundSpeed,
                                             imaginary[index + 1U]};
      segment.complexN2AtMinimumDepth = 1.0 / (firstSpeed * firstSpeed);
      segment.complexN2AtMaximumDepth = 1.0 / (secondSpeed * secondSpeed);
      segment.complexN2DepthGradient =
          (segment.complexN2AtMaximumDepth - segment.complexN2AtMinimumDepth) /
          interval;
    }
    segments_.push_back(segment);
  }
}

void N2LinearSsp::throwInvalid(const char* message) {
  throw ValidationError(message);
}

std::size_t N2LinearSsp::locateSegmentOutsideHint(double depth) const {
  if (depth < depths_.front()) {
    return 0U;
  }
  if (depth > depths_.back()) {
    return segmentCount() - 1U;
  }
  // lower_bound produces the segment immediately to the left at an exact
  // node. The hinted segment was tested first, preserving the Fortran GetSegz
  // state semantics when either adjacent segment is current.
  const auto upperNode =
      std::lower_bound(depths_.begin(), depths_.end(), depth);
  if (upperNode == depths_.begin()) {
    return 0U;
  }
  const std::size_t upperNodeIndex =
      static_cast<std::size_t>(upperNode - depths_.begin());
  return std::min(upperNodeIndex - 1U, segmentCount() - 1U);
}

SoundSpeedSample N2LinearSsp::evaluateComplexPolynomial(
    Vec2 position, std::size_t segmentIndex) const {
  const Segment& segment = segments_[segmentIndex];
  const double offset = position.depth - segment.minimumDepth;
  const double weight = offset / (segment.maximumDepth - segment.minimumDepth);
  // Fortran n2Linear: c = REAL(1/SQRT((1-W)*n2(k) + W*n2(k+1))), complex
  // n2; the gradient uses REAL(n2z).
  const std::complex<double> n2 =
      (1.0 - weight) * segment.complexN2AtMinimumDepth +
      weight * segment.complexN2AtMaximumDepth;
  const std::complex<double> complexSpeed = 1.0 / std::sqrt(n2);
  const double soundSpeed = complexSpeed.real();
  if (!std::isfinite(soundSpeed) || soundSpeed <= 0.0) {
    throw ValidationError("interpolated N2 must be finite and positive");
  }
  const double gradient = -0.5 * soundSpeed * soundSpeed * soundSpeed *
                          segment.complexN2DepthGradient.real();
  const double curvature = 3.0 * gradient * gradient / soundSpeed;
  const double density = (1.0 - weight) * segment.densityAtMinimumDepth +
                         weight * segment.densityAtMaximumDepth;
  if (!std::isfinite(soundSpeed) || !std::isfinite(gradient) ||
      !std::isfinite(curvature) || !std::isfinite(density)) {
    throw ValidationError("N2-linear SSP evaluation produced an invalid value");
  }
  return SoundSpeedSample{
      .soundSpeed = soundSpeed,
      .imaginarySoundSpeed = 0.0,
      .soundSpeedGradient = Vec2{.range = 0.0, .depth = gradient},
      .soundSpeedHessian =
          SoundSpeedHessian{
              .rangeRange = 0.0, .rangeDepth = 0.0, .depthDepth = curvature},
      .density = density,
      .segmentIndex = segmentIndex};
}

SoundSpeedSample N2LinearSsp::evaluateAtSegment(
    Vec2 position, std::size_t segmentIndex) const {
  if (segmentIndex >= segmentCount()) {
    throw ValidationError("SSP segment index is out of range");
  }
  const Segment& segment = segments_[segmentIndex];
  if (position.depth < segment.minimumDepth ||
      position.depth > segment.maximumDepth) {
    throw ValidationError("SSP query depth is outside the selected segment");
  }
  return evaluatePolynomial(position, segmentIndex);
}

}  // namespace swift_ray::core
