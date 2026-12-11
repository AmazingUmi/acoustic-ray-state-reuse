#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "swift_ray/core/model/beam_curvature.hpp"
#include "swift_ray/core/model/environment.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
#include "swift_ray/core/model/sound_speed_evaluator.hpp"
#include "swift_ray/core/ray/ray_activity_limit.hpp"
#include "swift_ray/core/ray/ray_path.hpp"

namespace swift_ray::core {

// Traces the frequency-independent centre ray and its two dynamic-ray
// fundamental solutions.
//
// SSP depth-node interfaces (C-linear and N²-linear) are aligned with the same
// reduced-step rule as the Fortran tracer; PCHIP nodes share the rule without a
// gradient jump. The segment hint remains on the arrival side at an exact
// node; the following minimum forward step moves into the adjacent segment and
// updates the hint. Flat sea-surface and seabed crossings retain the integrated
// incident point and append a same-position reflected point, so reflection
// transitions remain distinct from integrated StepQuadrature transitions.
// Vector capacities a fan is expected to need (the tracer's own initial
// reservations, summed over the rays). Estimates, not bounds.
struct FanStorageEstimate {
  std::size_t points{};
  std::size_t events{};
};

class GeometryTracer {
 public:
  GeometryTracer(
      const Environment& environment, IntegratorSettings integrator,
      BoundaryCurvatureMode curvatureMode = BoundaryCurvatureMode::Standard);
  explicit GeometryTracer(const SimulationCase& simulation);

  // `activityLimit` (optional, applies to this and the two other trace entries): the ray stops once the limit says
  // no requested frequency can use a further point (see RayActivityLimit); the retained points, steps and events
  // are the same prefix of the full ray, bit for bit.
  [[nodiscard]] RayPath trace(const Source& source, double launchAngle,
                              const RayActivityLimit* activityLimit = nullptr) const;

  // Same ray, written into `path` (its previous contents are discarded, its
  // vector capacity is reused). Lets a caller that packs each ray elsewhere
  // trace the whole fan through one set of buffers.
  void trace(const Source& source, double launchAngle, RayPath& path,
             const RayActivityLimit* activityLimit = nullptr) const;

  // Traces launchAngles[i] into paths[i] for every i. The result of each ray
  // is bit-identical to trace(source, launchAngles[i]); a few rays are stepped
  // alternately so that their independent floating-point chains overlap.
  // Outputs follow the trace(..., RayPath&) rule (buffers reused). Exceptions
  // thrown for a bad source or a non-finite angle are those of trace(); when
  // one occurs the contents of `paths` are unspecified.
  void traceFan(const Source& source, std::span<const double> launchAngles,
                std::span<RayPath> paths,
                const RayActivityLimit* activityLimit = nullptr) const;

  // Sum of the initial per-ray reservations for these launch angles; callers
  // that collect many rays in shared pools use it to reserve once. Throws what
  // traceFan throws for an invalid source.
  [[nodiscard]] FanStorageEstimate estimateFanStorage(
      const Source& source, std::span<const double> launchAngles) const;

  // Number of rays stepped alternately by traceFan.
  static constexpr std::size_t kTraceLanes = 2U;

 private:
  GeometrySspEvaluator soundSpeedProfile_;
  IntegratorSettings integrator_;
  std::vector<double> profileDepths_;
  BoundaryModel seaSurfaceBoundary_;
  BoundaryModel seabedBoundary_;
  BoundaryCurvatureMode curvatureMode_{BoundaryCurvatureMode::Standard};
};

namespace detail {

// Optional constructor lifecycle hook invoked inside GeometryTracer. Default
// execution sees a single relaxed/acquire pointer load that is null.
class GeometryTracerCtorHook {
 public:
  virtual ~GeometryTracerCtorHook() = default;
  virtual void onConstruct() const = 0;
  virtual void onFirstWaveWait(std::size_t) const noexcept {}
};

[[nodiscard]] const GeometryTracerCtorHook* geometryTracerCtorHookForTesting() noexcept;

class ScopedGeometryTracerCtorHook {
 public:
  explicit ScopedGeometryTracerCtorHook(const GeometryTracerCtorHook* hook) noexcept;
  ~ScopedGeometryTracerCtorHook() noexcept;
  ScopedGeometryTracerCtorHook(const ScopedGeometryTracerCtorHook&) = delete;
  ScopedGeometryTracerCtorHook& operator=(const ScopedGeometryTracerCtorHook&) = delete;

 private:
  const GeometryTracerCtorHook* previous_{nullptr};
};

}  // namespace detail

}  // namespace swift_ray::core
