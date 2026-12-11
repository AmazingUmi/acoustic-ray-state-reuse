#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

#include "swift_ray/core/numerics/vec2.hpp"
#include "swift_ray/core/ray/ray_path.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;

// Eigenray search by bracketing and root finding on the launch angle.
//
// For one receiver, every ray crosses the receiver's range some number of
// times. The signed miss of the k-th crossing, m_k(theta) = (depth of the ray at
// that range) - (receiver depth), is a continuous function of the launch angle
// while the ray keeps the same crossing structure. Two neighbouring fan rays
// whose k-th crossings lie on opposite sides of the receiver therefore bracket
// at least one eigenray, and the root is found by regula falsi (Illinois) with
// periodic bisection. A single bracket can hold several roots; they are found
// where neighbouring fan rays separate them, so the fan must resolve them.
//
// Two situations that sign changes alone would miss are handled explicitly:
//   * Same-sign misses with a sign change of the predicted slope dm_k/dtheta
//     (a caustic touches the receiver range, or a grazing reflection puts a kink
//     in m_k) mean m_k has an extremum in between. If the cubic Hermite model
//     built from the end misses and slopes says the extremum cannot reach zero
//     (a hill, or a valley that stays clear of it) nothing more is traced;
//     otherwise the extremum is located by bisecting on the slope sign, and if
//     m_k changes sign there the interval holds two roots. A slope reversal
//     can also reveal a crossing beside an endpoint already on the receiver.
//   * Neighbouring rays with a different crossing structure (a ray that turns
//     back, or ends before the receiver) are split by bisection until the
//     structure agrees or the interval is below the angle tolerance.
//
// The result is geometric: nothing here depends on frequency or beam width.

struct EigenraySearchSettings {
  // A crossing whose |miss| is at most this (metres) is an eigenray.
  double depthTolerance{1.0e-6};
  // A bracket that closes on a jump of the miss (width below angleTolerance)
  // returns the nearer ray only when its residual is at most this (metres):
  // the tracer's reflection overshoot makes jumps of about 1e-3 m, whereas a
  // ray striking a bathymetry corner jumps by metres and has no eigenray at
  // that angle at all, so the larger residuals are dropped and counted.
  // Brackets and structural splits stop below this width (radians).
  double angleTolerance{1.0e-13};
  double jumpTolerance{1.0e-2};
  // A q-sign-change interval is given up when narrower than this (radians):
  // an extremum that narrow cannot hold a resolvable pair of roots.
  double extremumTolerance{1.0e-9};
  // Cap on new traces per bracket or extremum search. Existing endpoints are
  // reused. Each bracket found by an extremum has its own budget.
  std::size_t maxTracesPerSearch{200};
  // Recursion depth for structure splits.
  std::size_t maxStructuralLevels{48};
  // Skip extremum searches the Hermite model proves cannot reach zero. Turning
  // this off traces every slope-sign change (used to check the pruning).
  bool pruneExtrema{true};
};

struct EigenraySearchStatistics {
  std::size_t refinementTraces{};
  std::size_t brackets{};
  std::size_t extremumSearches{};
  // Slope sign changes whose cubic model never reaches zero (nothing traced).
  std::size_t extremumsSkipped{};
  std::size_t structuralSplits{};
  // Brackets that hit the trace cap before reaching the tolerance.
  std::size_t unconverged{};
  // Brackets that closed on a jump larger than jumpTolerance (no eigenray).
  std::size_t discontinuities{};
  std::size_t refinementPointCount{};
};

struct Eigenray {
  RayPath path;
  // Index of the path point that ends the segment crossing the receiver range;
  // the ray prefix a writer emits is path.points[0, crossingRightIndex + 1).
  std::size_t crossingRightIndex{};
  // Signed miss at the crossing (metres): within depthTolerance when the root
  // finder converged on a smooth stretch. The traced ray is piecewise linear and
  // the tracer may overshoot a reflection by up to 1e-3 of a step, so the
  // discretized miss can jump by about that much between neighbouring launch
  // angles; a bracket that closes on such a jump returns the nearer ray with a
  // residual of the jump's size (about 1e-3 m for a 10 m step).
  double miss{};
};

using EigenrayTracer = std::function<RayPath(double launchAngle)>;

// One crossing of the receiver range by a ray.
struct RangeCrossing {
  std::size_t rightIndex{};
  int direction{};   // +1 forward in range, -1 backward
  double miss{};     // ray depth at the receiver range minus receiver depth
  double q{};        // dynamic q interpolated at the crossing
  // Reflections before the crossing (the sign of q relative to the geometry
  // flips with each one).
  std::size_t reflections{};
  // Predicted dm/dtheta: a neighbouring ray launched dtheta away lies q*dtheta/c0
  // off along the ray normal, which is 1/t_r times that vertically at fixed
  // range (t_r = range component of the unit tangent), and the mirror image of a
  // reflection reverses the normal: slope = (-1)^reflections * q / (c0 * t_r).
  double slope{};
};

[[nodiscard]] std::vector<RangeCrossing> rangeCrossings(const RayPath& path,
                                                        Vec2 receiver);

// `fan` must be sorted by ascending launch angle. Returns the eigenrays of one
// receiver sorted by launch angle.
[[nodiscard]] std::vector<Eigenray> findEigenrays(
    Vec2 receiver, std::span<const RayPath> fan, const EigenrayTracer& trace,
    const EigenraySearchSettings& settings = {},
    EigenraySearchStatistics* statistics = nullptr);

}  // namespace swift_ray::grid
