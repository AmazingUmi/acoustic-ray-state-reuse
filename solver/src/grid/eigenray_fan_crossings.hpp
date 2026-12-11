#pragma once

#include "swift_ray/grid/eigenray_search.hpp"

namespace swift_ray::grid::detail {

// Receiver-depth-independent initial crossings. One instance borrows one
// frozen source fan and is used for every receiver depth at this range.
class EigenrayFanCrossings {
 public:
  EigenrayFanCrossings(std::span<const RayPath> fan, double range);

  [[nodiscard]] std::vector<Eigenray> find(
      double depth, const EigenrayTracer& trace,
      const EigenraySearchSettings& settings = {},
      EigenraySearchStatistics* statistics = nullptr) const;

  struct Crossing {
    std::size_t rightIndex{};
    int direction{};
    double depth{};
    double q{};
    std::size_t reflections{};
    double slope{};

    [[nodiscard]] RangeCrossing atDepth(double receiverDepth) const noexcept {
      return {rightIndex, direction, depth - receiverDepth, q, reflections,
              slope};
    }
  };

 private:
  std::span<const RayPath> fan_;
  double range_{};
  std::vector<Crossing> crossings_;
  std::vector<std::size_t> offsets_;
};

}  // namespace swift_ray::grid::detail
