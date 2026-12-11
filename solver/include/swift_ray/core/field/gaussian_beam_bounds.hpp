#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "swift_ray/core/numerics/vec2.hpp"

namespace swift_ray::core {

// Conservative depth interval of one receiver range column outside which the
// per-receiver beam test `normalOffset >= window * sigma1` must reject.
//
// For a column at offset `offsetRange` from the segment start, both the normal
// distance n(d) = |A + B d| and the interpolated beam half-width
// geometricSigma(d) = |E + F d| are absolute values of linear functions of the
// receiver depth d, and sigma1 = max(geometricSigma, cap). The test accepts
// when n < window * cap (one interval) or n < window * |E + F d| (the
// quadratic (A - wE + (B - wF)d)(A + wE + (B + wF)d) < 0). The hull of those
// sets, widened by a margin far above floating-point error, is returned; the
// per-receiver test still decides every receiver inside it, so skipping the
// rest changes no result. Any degenerate or unbounded case returns the whole
// real line.
struct DepthBounds {
  double low;
  double high;
};

[[nodiscard]] inline DepthBounds beamDepthBounds(double offsetRange, Vec2 leftPosition,
                                          Vec2 tangent, double segmentLength,
                                          double leftQ, double rightQ, double q0,
                                          double cap, double window) noexcept {
  constexpr double inf = std::numeric_limits<double>::infinity();
  constexpr DepthBounds everything{-inf, inf};
  const double a = -offsetRange * tangent.depth - leftPosition.depth * tangent.range;
  const double b = tangent.range;
  const double w0 = (offsetRange * tangent.range - leftPosition.depth * tangent.depth) /
                    segmentLength;
  const double w1 = tangent.depth / segmentLength;
  const double deltaQ = rightQ - leftQ;
  const double e = (leftQ + w0 * deltaQ) / q0;
  const double f = w1 * deltaQ / q0;
  const double reach = window * cap;
  if (!(std::abs(b) > 1.0e-9) || !(reach >= 0.0)) return everything;

  double low = (-a - reach) / b;
  double high = (-a + reach) / b;
  if (low > high) std::swap(low, high);

  const double slopeMinus = b - window * f;
  const double slopePlus = b + window * f;
  if (!(slopeMinus * slopePlus > 0.0) || !(std::abs(slopeMinus) > 1.0e-9) ||
      !(std::abs(slopePlus) > 1.0e-9)) {
    return everything;
  }
  const double rootMinus = -(a - window * e) / slopeMinus;
  const double rootPlus = -(a + window * e) / slopePlus;
  low = std::min({low, rootMinus, rootPlus});
  high = std::max({high, rootMinus, rootPlus});
  if (!std::isfinite(low) || !std::isfinite(high)) return everything;
  const double margin = 1.0e-6 + 1.0e-9 * (std::abs(low) + std::abs(high));
  return {low - margin, high + margin};
}


}  // namespace swift_ray::core
