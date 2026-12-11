#pragma once

#include <functional>
#include <optional>
#include <vector>

#include "swift_ray/core/model/environment.hpp"
#include "swift_ray/core/model/sound_speed_evaluator.hpp"
#include "swift_ray/core/ray/ray_activity_limit.hpp"

namespace swift_ray::core {

// RayActivityLimit for a fixed set of frequencies. The amplitude multipliers come from projectedReflectionAcoustics,
// the function the projector itself applies, with the frequency's own sound-speed sample.
class FrequencyActivityLimit final : public RayActivityLimit {
 public:
  // `sourceAmplitudeBound(launchAngle)` must be at least the amplitude any projection of that ray starts from, for
  // every frequency (a larger bound only delays the stop).
  FrequencyActivityLimit(Environment environment, std::vector<double> frequencies,
                         std::function<double(double)> sourceAmplitudeBound);

  void begin(RayActivity& activity, double launchAngle) const override;
  void reflect(RayActivity& activity, const ReflectionEvent& event) const override;

  [[nodiscard]] const std::vector<double>& frequencies() const noexcept { return frequencies_; }

 private:
  Environment environment_;
  std::vector<double> frequencies_;
  std::function<double(double)> sourceAmplitudeBound_;
  std::optional<GeometrySspEvaluator> linearWater_;
  std::vector<std::vector<double>> linearImaginarySoundSpeeds_;
  std::vector<FrequencySspEvaluator> nonlinearWater_;
};

}  // namespace swift_ray::core
