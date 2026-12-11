#pragma once

#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

namespace swift_ray::core {

// ReferenceDegreeSubtab (default) rounds the degree multiply and add separately,
// matching official BELLHOP built with -ffp-contract=off. FusedMultiplyAdd keeps
// the single-rounded variant for diagnostics.
enum class LaunchAngleArithmetic { FusedMultiplyAdd, ReferenceDegreeSubtab };
enum class LaunchAngleCountPolicy { RespectInput, Automatic };

struct LaunchAngleDegreeBounds {
  double minimum{};
  double maximum{};
};

struct LaunchFanPlanningInput {
  std::vector<double> frequencies;
  double sourceSoundSpeed{};
  double waterDepth{};
  double maximumRange{};
  double minimumLaunchAngle{};
  double maximumLaunchAngle{};

  // Positive input counts are respected unless Automatic is explicitly selected.
  std::optional<std::size_t> explicitLaunchAngleCount{};

  // The parser preserves the original degree endpoints so legacy Bellhop's
  // degree-domain SubTab operation can be reproduced without converting the
  // radian-domain core inputs back to degrees.
  std::optional<LaunchAngleDegreeBounds> inputDegreeBounds{};

  // R products use the requested count as-is (default 50) instead of the
  // broadband automatic fan count. An explicit count of one is a true single ray.
  bool rayTraceMode{};
  LaunchAngleArithmetic angleArithmetic{LaunchAngleArithmetic::ReferenceDegreeSubtab};
  LaunchAngleCountPolicy countPolicy{LaunchAngleCountPolicy::RespectInput};

  // Cartesian Grid ARR can request a single receiver at the source range.
  // The zero-distance case still requires a respected explicit fan count.
  bool allowZeroMaximumRange{};
};

struct LaunchFanPlan {
  double designFrequency{};
  std::size_t phaseCriterionCount{};
  std::size_t depthCriterionCount{};
  std::size_t minimumRecommendedAngleCount{};
  std::size_t launchAngleCount{};
  double launchAngleStep{};
  std::vector<double> launchAngles;
};

class LaunchFanPlanner {
 public:
  [[nodiscard]] static LaunchFanPlan plan(
      const LaunchFanPlanningInput& input,
      std::size_t maximumLaunchAngleCount = std::numeric_limits<std::size_t>::max());
};

}  // namespace swift_ray::core
