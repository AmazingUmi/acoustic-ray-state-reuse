#pragma once

#include <cstdint>
#include <vector>

#include "swift_ray/core/ray/ray_path.hpp"

namespace swift_ray::core {

// Lets the tracer stop a ray once no requested frequency can use any further point of it.
//
// The geometry of a ray does not depend on frequency, but its projected amplitude does: it changes only at
// reflections and the ray is inactive from the first point whose amplitude is below the legacy threshold, for good.
// Every influence kernel stops at the first inactive point, so the points after the LAST of the requested
// frequencies has gone inactive are never read. BELLHOP stops tracing there too. The frequencies may go inactive at
// different points; the tracer only stops when all of them have.
//
// A limit may stop a ray later than necessary but never earlier: it works on an upper bound of the amplitude.
struct RayActivity {
  std::vector<double> amplitude;      // per frequency: upper bound of the projected amplitude
  std::vector<std::uint32_t> alive;   // frequencies that may still be active
  bool disabled{false};               // the limit could not be evaluated for this ray: trace it in full
  [[nodiscard]] bool exhausted() const noexcept { return !disabled && alive.empty(); }
};

class RayActivityLimit {
 public:
  virtual ~RayActivityLimit() = default;
  // Starts a ray: the per-frequency amplitudes at the source (from `launchAngle`).
  virtual void begin(RayActivity& activity, double launchAngle) const = 0;
  // Applies one reflection event of the ray being traced.
  virtual void reflect(RayActivity& activity, const ReflectionEvent& event) const = 0;
};

}  // namespace swift_ray::core
