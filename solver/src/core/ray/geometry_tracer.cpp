#include "swift_ray/core/ray/geometry_tracer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/ray/flat_boundary_reflection.hpp"
#include "swift_ray/core/ray/ray_activity_limit.hpp"
#include "swift_ray/core/ray/ray_stepper.hpp"
#include "ray_stepper_impl.hpp"

namespace swift_ray::core {
namespace {

void requireFinite(double value, const std::string& name) {
  if (!std::isfinite(value)) {
    throw ValidationError(name + " must be finite");
  }
}

[[nodiscard]]
#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
double legacyCosine(double angle) {
  return std::cos(angle);
}

[[nodiscard]]
#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
double legacySine(double angle) {
  return std::sin(angle);
}

void validateIntegrator(const IntegratorSettings& integrator) {
  requireFinite(integrator.stepLength, "integrator.stepLength");
  requireFinite(integrator.rangeLimit, "integrator.rangeLimit");
  requireFinite(integrator.depthLimit, "integrator.depthLimit");
  if (integrator.stepLength <= 0.0) {
    throw ValidationError("integrator.stepLength must be positive");
  }
  if (integrator.rangeLimit <= 0.0) {
    throw ValidationError("integrator.rangeLimit must be positive");
  }
  if (integrator.depthLimit <= 0.0) {
    throw ValidationError("integrator.depthLimit must be positive");
  }
  if (integrator.maximumRayPoints < 2U) {
    throw ValidationError("integrator.maximumRayPoints must be at least two");
  }
}

[[nodiscard]] bool outsideSpatialBox(Vec2 position,
                                     const IntegratorSettings& integrator) {
  // TraceRay2D uses strict comparisons here. A point exactly on the box is
  // retained and the next ReduceStep2D call advances it by the minimum step.
  return std::abs(position.range) > integrator.rangeLimit ||
         std::abs(position.depth) > integrator.depthLimit;
}

[[nodiscard]] double crossingDistance(double initialCoordinate, double tangent,
                                      double boundaryCoordinate) {
  return (boundaryCoordinate - initialCoordinate) / tangent;
}

[[nodiscard]] double boundaryDistance(
    Vec2 position, ReflectionBoundary boundary,
    const BoundaryGeometry& seaSurfaceGeometry,
    const BoundaryGeometry& seabedGeometry, std::size_t boundarySegmentIndex) {
  switch (boundary) {
    case ReflectionBoundary::SeaSurface:
      return seaSurfaceGeometry.interiorSignedDistance(position,
                                                       boundarySegmentIndex);
    case ReflectionBoundary::Seabed:
      return seabedGeometry.interiorSignedDistance(position,
                                                   boundarySegmentIndex);
  }
  return std::numeric_limits<double>::quiet_NaN();
}

// The four signed distances are the same pure functions of (position, segment)
// the caller has already evaluated; passing them avoids recomputing them.
[[nodiscard]] std::optional<ReflectionBoundary> crossedBoundary(
    double initialSurfaceDistance, double endSurfaceDistance,
    double initialSeabedDistance, double endSeabedDistance) {
  if (initialSurfaceDistance > 0.0 && endSurfaceDistance <= 0.0) {
    return ReflectionBoundary::SeaSurface;
  }
  if (initialSeabedDistance > 0.0 && endSeabedDistance <= 0.0) {
    return ReflectionBoundary::Seabed;
  }
  return std::nullopt;
}

class GeometryStepLimiter {
 public:
  GeometryStepLimiter(const IntegratorSettings& integrator,
                      const std::vector<double>& profileDepths,
                      const GeometrySspEvaluator& soundSpeedProfile,
                      const BoundaryGeometry& seaSurfaceGeometry,
                      const BoundaryGeometry& seabedGeometry)
      : integrator_(integrator),
        profileDepths_(profileDepths),
        soundSpeedProfile_(soundSpeedProfile),
        seaSurfaceGeometry_(seaSurfaceGeometry),
        seabedGeometry_(seabedGeometry) {
    // For flat boundaries and range-independent SSPs every sample is a
    // constant of the model (evaluateAtSegment ignores the range and the
    // range-segment bounds are -inf/+inf), so the per-call lookups collapse.
    // Range/segment arguments are still finite and valid at every call site
    // because the stepper has validated the state they come from.
    if (seaSurfaceGeometry.isFlat() && seabedGeometry.isFlat() &&
        soundSpeedProfile.isRangeIndependent()) {
      constantBoundaries_ = true;
      topDepth_ = seaSurfaceGeometry.evaluateAtSegment(0.0, 0U).point.depth;
      bottomDepth_ = seabedGeometry.evaluateAtSegment(0.0, 0U).point.depth;
      topUpper_ = seaSurfaceGeometry.orientation() == BoundaryOrientation::Upper;
      bottomUpper_ = seabedGeometry.orientation() == BoundaryOrientation::Upper;
    }
  }

  [[nodiscard, gnu::always_inline]] inline double operator()(
      const StepLimitRequest& request, std::size_t topSegmentIndex,
      std::size_t bottomSegmentIndex) const {
    double step = request.proposedStepLength;
    const Vec2 trial = request.initialPosition + step * request.unitTangent;

    reduceForSpatialCoordinate(request.initialPosition.range,
                               request.unitTangent.range, trial.range,
                               integrator_.rangeLimit, step);
    reduceForSpatialCoordinate(request.initialPosition.depth,
                               request.unitTangent.depth, trial.depth,
                               integrator_.depthLimit, step);

    reduceForDepthInterface(request, trial, step);
    if (constantBoundaries_) [[likely]] {
      reduceForFlat(request, trial, topUpper_, topDepth_, step);
      reduceForFlat(request, trial, bottomUpper_, bottomDepth_, step);
      return finishStep(request, step);
    }
    return limitNonConstant(request, trial, topSegmentIndex, bottomSegmentIndex,
                            step);
  }

 private:
  [[nodiscard, gnu::noinline]] double limitNonConstant(
      const StepLimitRequest& request, Vec2 trial, std::size_t topSegmentIndex,
      std::size_t bottomSegmentIndex, double step) const {
    // Each boundary sample is a pure function of (range, segment); evaluate
    // it once and share it between the two reductions that need it.
    const BoundaryGeometrySample topSample =
        seaSurfaceGeometry_.evaluateAtSegment(request.initialPosition.range,
                                              topSegmentIndex);
    reduceForBoundary(request, trial, seaSurfaceGeometry_, topSample, step);
    const BoundaryGeometrySample bottomSample =
        seabedGeometry_.evaluateAtSegment(request.initialPosition.range,
                                          bottomSegmentIndex);
    reduceForBoundary(request, trial, seabedGeometry_, bottomSample, step);
    reduceForBoundarySegment(request, trial, topSample, bottomSample, step);
    return finishStep(request, step);
  }
  // This is the final clause in ReduceStep2D. It intentionally may replace
  // an exact zero-distance event with a small forward step.
  static double finishStep(const StepLimitRequest& request, double step) {
    const double minimumStep = 1.0e-3 * request.nominalStepLength;
    if (step < minimumStep) {
      step = minimumStep;
    }
    return step;
  }

  static void reduceForFlat(const StepLimitRequest& request, Vec2 trial,
                            bool upper, double depth, double& step) {
    const bool crosses = upper ? trial.depth < depth : trial.depth > depth;
    if (crosses) {
      reduceAtDepth(request.initialPosition.depth, request.unitTangent.depth,
                    depth, step);
    }
  }

  static void reduceForSpatialCoordinate(double initialCoordinate,
                                         double tangent, double trialCoordinate,
                                         double absoluteLimit, double& step) {
    if (std::abs(trialCoordinate) <= absoluteLimit) {
      return;
    }

    // ReduceStep2D uses the remaining absolute distance to the symmetric box,
    // even when a long trial crosses through the box and exits on the opposite
    // side.  Preserve that legacy subdivision rather than solving directly
    // for the signed exit plane.
    const double boxStep =
        (absoluteLimit - std::abs(initialCoordinate)) / std::abs(tangent);
    step = std::min(step, boxStep);
  }

  void reduceForDepthInterface(const StepLimitRequest& request, Vec2 trial,
                               double& step) const {
    if (request.initialSegmentIndex + 1U >= profileDepths_.size()) {
      return;
    }

    const double tangent = request.unitTangent.depth;
    if (std::abs(tangent) <= std::numeric_limits<double>::epsilon()) {
      return;
    }

    const double segmentTop = profileDepths_[request.initialSegmentIndex];
    const double segmentBottom =
        profileDepths_[request.initialSegmentIndex + 1U];

    if (trial.depth < segmentTop) {
      reduceAtDepth(request.initialPosition.depth, tangent, segmentTop, step);
    } else if (trial.depth > segmentBottom) {
      reduceAtDepth(request.initialPosition.depth, tangent, segmentBottom,
                    step);
    }
  }

  static void reduceForBoundary(const StepLimitRequest& request, Vec2 trial,
                                const BoundaryGeometry& geometry,
                                const BoundaryGeometrySample& sample,
                                double& step) {
    if (geometry.isFlat()) {
      const bool crosses = geometry.orientation() == BoundaryOrientation::Upper
                               ? trial.depth < sample.point.depth
                               : trial.depth > sample.point.depth;
      if (crosses) {
        reduceAtDepth(request.initialPosition.depth, request.unitTangent.depth,
                      sample.point.depth, step);
      }
      return;
    }

    const double trialExteriorDistance =
        fortranDotProduct2D(sample.outwardNormal, trial - sample.point);
    if (trialExteriorDistance <= std::numeric_limits<double>::epsilon()) {
      return;
    }
    const double denominator =
        fortranDotProduct2D(request.unitTangent, sample.outwardNormal);
    if (std::abs(denominator) <= std::numeric_limits<double>::epsilon()) {
      return;
    }
    const double eventStep =
        -fortranDotProduct2D(request.initialPosition - sample.point,
                             sample.outwardNormal) /
        denominator;
    // ReduceStep2D includes a slightly negative boundary-plane distance in
    // the MIN reduction, then replaces it with the minimum forward step.
    // This is how a point rounded a few ulps outside the plane progresses to
    // the actual reflection test instead of skipping the boundary.
    if (eventStep <= step) {
      step = eventStep;
    }
  }

  void reduceForBoundarySegment(const StepLimitRequest& request, Vec2 trial,
                                const BoundaryGeometrySample& top,
                                const BoundaryGeometrySample& bottom,
                                double& step) const {
    const double minimumRange =
        std::max({top.minimumRange, bottom.minimumRange,
                  soundSpeedProfile_.minimumRangeForSegment(
                      request.initialRangeSegmentIndex)});
    const double maximumRange =
        std::min({top.maximumRange, bottom.maximumRange,
                  soundSpeedProfile_.maximumRangeForSegment(
                      request.initialRangeSegmentIndex)});
    if (trial.range < minimumRange) {
      reduceAtRange(request.initialPosition.range, request.unitTangent.range,
                    minimumRange, step);
    } else if (trial.range > maximumRange) {
      reduceAtRange(request.initialPosition.range, request.unitTangent.range,
                    maximumRange, step);
    }
  }

  static void reduceAtDepth(double initialDepth, double tangent,
                            double eventDepth, double& step) {
    const double eventStep =
        crossingDistance(initialDepth, tangent, eventDepth);
    if (eventStep >= 0.0 && eventStep <= step) {
      step = eventStep;
    }
  }

  static void reduceAtRange(double initialRange, double tangent,
                            double eventRange, double& step) {
    if (std::abs(tangent) <= std::numeric_limits<double>::epsilon()) {
      return;
    }
    const double eventStep =
        crossingDistance(initialRange, tangent, eventRange);
    if (eventStep >= 0.0 && eventStep <= step) {
      step = eventStep;
    }
  }

  const IntegratorSettings& integrator_;
  const std::vector<double>& profileDepths_;
  const GeometrySspEvaluator& soundSpeedProfile_;
  const BoundaryGeometry& seaSurfaceGeometry_;
  const BoundaryGeometry& seabedGeometry_;
  bool constantBoundaries_{false};
  bool topUpper_{false};
  bool bottomUpper_{false};
  double topDepth_{0.0};
  double bottomDepth_{0.0};
};

}  // namespace

namespace detail {
namespace {
std::atomic<const GeometryTracerCtorHook*> gGeometryTracerCtorHook{nullptr};
}  // namespace

const GeometryTracerCtorHook* geometryTracerCtorHookForTesting() noexcept {
  return gGeometryTracerCtorHook.load(std::memory_order_acquire);
}

ScopedGeometryTracerCtorHook::ScopedGeometryTracerCtorHook(
    const GeometryTracerCtorHook* hook) noexcept
    : previous_(gGeometryTracerCtorHook.exchange(hook, std::memory_order_acq_rel)) {}

ScopedGeometryTracerCtorHook::~ScopedGeometryTracerCtorHook() noexcept {
  gGeometryTracerCtorHook.store(previous_, std::memory_order_release);
}
}  // namespace detail

GeometryTracer::GeometryTracer(const Environment& environment,
                               IntegratorSettings integrator,
                               BoundaryCurvatureMode curvatureMode)
    : soundSpeedProfile_(environment.soundSpeedProfile()),
      integrator_(integrator),
      seaSurfaceBoundary_(environment.seaSurface()),
      seabedBoundary_(environment.seabed()),
      curvatureMode_(curvatureMode) {
  if (const auto* hook = detail::geometryTracerCtorHookForTesting(); hook != nullptr) [[unlikely]] {
    hook->onConstruct();
  }
  validateIntegrator(integrator_);
  switch (curvatureMode_) {
    case BoundaryCurvatureMode::Standard:
    case BoundaryCurvatureMode::Double:
    case BoundaryCurvatureMode::Zero:
      break;
    default:
      throw ValidationError("unknown boundary curvature mode");
  }
  const std::vector<SoundSpeedPoint>& points =
      environment.soundSpeedProfile().points();
  profileDepths_.reserve(points.size());
  for (const SoundSpeedPoint& point : points) {
    profileDepths_.push_back(point.depth);
  }
}

GeometryTracer::GeometryTracer(const SimulationCase& simulation)
    : GeometryTracer(simulation.environment(), simulation.integrator(),
                     simulation.traceCurvatureMode()) {}

namespace {

// One ray in flight. The step loop of the tracer is written as `step(lane)` so
// that several independent rays can be advanced in turn: a single ray's step is
// a chain of dependent floating-point operations (divisions, square-root-free
// but long), and stepping a few other rays between two steps of the same ray
// lets the core overlap their chains. Each lane executes exactly the operations
// of the one-ray tracer in the same order, so a ray's result does not depend on
// which other rays share the loop.
struct TraceLane {
  RayPath* path{nullptr};
  std::size_t segmentIndex{};
  std::size_t rangeSegmentIndex{};
  std::size_t topSegmentIndex{};
  std::size_t bottomSegmentIndex{};
  // The distances of the last end state to both boundaries, valid only after an
  // ordinary step (a reflection resets them).
  double carriedTopDistance{};
  double carriedBottomDistance{};
  bool haveCarried{false};
  // End-of-step SSP sample carried into the next step: every backend's
  // segment locator is idempotent on the returned segment indices, so the next
  // step's initial sample is bit-identical to the previous step's end sample.
  SoundSpeedSample carriedSample{};
  bool haveCarriedSample{false};
  // True only when the last point is the end state of the previous successful
  // step (skips its repeated validation).
  bool initialValidated{false};
  bool active{false};
  RayActivity activity;  // only used when the fan has an activity limit
};

class FanTracer {
 public:
  FanTracer(const GeometrySspEvaluator& soundSpeedProfile,
            const IntegratorSettings& integrator,
            const std::vector<double>& profileDepths,
            const BoundaryModel& seaSurfaceBoundary,
            const BoundaryModel& seabedBoundary,
            BoundaryCurvatureMode curvatureMode, const Source& source,
            double firstLaunchAngle)
      : soundSpeedProfile_(soundSpeedProfile),
        integrator_(integrator),
        seaSurfaceBoundary_(seaSurfaceBoundary),
        seabedBoundary_(seabedBoundary),
        seaSurfaceGeometry_(seaSurfaceBoundary.geometry()),
        seabedGeometry_(seabedBoundary.geometry()),
        curvatureMode_(curvatureMode),
        geometryLimiter_(integrator, profileDepths, soundSpeedProfile,
                         seaSurfaceBoundary.geometry(),
                         seabedBoundary.geometry()) {
    requireFinite(source.depth, "source.depth");
    requireFinite(source.amplitude, "source.amplitude");
    requireFinite(firstLaunchAngle, "launchAngle");
    sourcePosition_ = Vec2{.range = 0.0, .depth = source.depth};
    sourceTopSegment_ = seaSurfaceGeometry_.locateSegment(sourcePosition_.range, 0U);
    sourceBottomSegment_ = seabedGeometry_.locateSegment(sourcePosition_.range, 0U);
    sourceTopDistance_ = seaSurfaceGeometry_.interiorSignedDistance(
        sourcePosition_, sourceTopSegment_);
    sourceBottomDistance_ = seabedGeometry_.interiorSignedDistance(
        sourcePosition_, sourceBottomSegment_);
    if (sourceTopDistance_ <= 0.0 || sourceBottomDistance_ <= 0.0) {
      throw ValidationError(
          "geometry-tracer source must be strictly inside the water");
    }
    if (source.amplitude < 0.0) {
      throw ValidationError("source.amplitude must be non-negative");
    }

    if (outsideSpatialBox(sourcePosition_, integrator_)) {
      throw ValidationError(
          "geometry-tracer source must lie inside or on the spatial box");
    }

    initialSegment_ = soundSpeedProfile_.locateSegment(source.depth, 0U);
    initialRangeSegment_ =
        soundSpeedProfile_.locateRangeSegment(sourcePosition_.range, 0U);
    sourceSample_ = soundSpeedProfile_.evaluateAtSegments(
        sourcePosition_, initialSegment_, initialRangeSegment_);
    waterDepth_ =
        seabedGeometry_.referenceDepth() - seaSurfaceGeometry_.referenceDepth();

    flatBoundaries_ = seaSurfaceGeometry_.isFlat() && seabedGeometry_.isFlat();
    if (flatBoundaries_) {
      flatTop_ = seaSurfaceGeometry_.evaluateAtSegment(0.0, 0U);
      flatBottom_ = seabedGeometry_.evaluateAtSegment(0.0, 0U);
    }
  }

  // Initial vector capacities of a ray: direct narrow-angle fans stay compact
  // and event storage is reserved only for reflections that can occur.
  [[nodiscard]] FanStorageEstimate storageEstimate(double launchCosine,
                                                   double launchSine) const {
    const double horizontalAdvancePerStep =
        integrator_.stepLength * std::abs(launchCosine);
    const double nominalStepEstimate =
        horizontalAdvancePerStep > std::numeric_limits<double>::min()
            ? std::ceil(integrator_.rangeLimit / horizontalAdvancePerStep)
            : static_cast<double>(integrator_.maximumRayPoints);
    const double verticalTravelEstimate =
        nominalStepEstimate * integrator_.stepLength * std::abs(launchSine);
    const double firstBoundaryDistance =
        launchSine >= 0.0 ? sourceBottomDistance_ : sourceTopDistance_;
    const double reflectionEstimate =
        verticalTravelEstimate < firstBoundaryDistance
            ? 0.0
            : 1.0 + std::floor((verticalTravelEstimate - firstBoundaryDistance) /
                               waterDepth_);
    // Each reflection adds a derived point and usually induces one minimum
    // continuation step. Unlike the former fixed 2*range estimate, this leaves
    // direct narrow-angle fans compact and reserves event storage only for
    // reflections that can actually occur.
    const double pointEstimate =
        std::min(static_cast<double>(integrator_.maximumRayPoints),
                 1.15 * nominalStepEstimate + 2.0 * reflectionEstimate + 8.0);
    const std::size_t points = std::min(
        integrator_.maximumRayPoints,
        std::max(std::size_t{64U}, static_cast<std::size_t>(pointEstimate)));
    const std::size_t events =
        std::min(points / 2U,
                 static_cast<std::size_t>(std::min(
                     reflectionEstimate + 2.0,
                     static_cast<double>(integrator_.maximumRayPoints))));
    return {points, events};
  }

  // Sum of the initial capacities over a set of launch angles.
  [[nodiscard]] FanStorageEstimate totalEstimate(
      std::span<const double> launchAngles) const {
    FanStorageEstimate total;
    for (const double angle : launchAngles) {
      const FanStorageEstimate one =
          storageEstimate(legacyCosine(angle), legacySine(angle));
      total.points += one.points;
      total.events += one.events;
    }
    return total;
  }

  // Rays stop once the limit says no requested frequency can use further points (nullptr: trace to the end).
  void setActivityLimit(const RayActivityLimit* limit) noexcept { activityLimit_ = limit; }

  // Starts a ray: capacity estimate, first point, segment hints.
  void begin(TraceLane& lane, RayPath& path, double launchAngle) const {
    requireFinite(launchAngle, "launchAngle");
    // Keep these as independent calls. Clang otherwise contracts adjacent
    // std::sin/std::cos calls to sincos, whose last bit can differ from the
    // separate libm calls made by the Fortran reference. Near a flat boundary,
    // that one bit can change whether a nominal step lands just inside or just
    // outside and therefore change the reflected point sequence.
    const double launchCosine = legacyCosine(launchAngle);
    const double launchSine = legacySine(launchAngle);

    // The caller may hand in a path from an earlier ray: its buffers are kept,
    // its contents are replaced (same state as a freshly constructed RayPath).
    path.points.clear();
    path.steps.clear();
    path.events.clear();
    path.terminationReason = RayTerminationReason::ExitedDomain;
    path.activityTruncated = false;
    path.launchAngle = launchAngle;
    const FanStorageEstimate capacity = storageEstimate(launchCosine, launchSine);
    const std::size_t initialPointCapacity = capacity.points;
    const std::size_t initialEventCapacity = capacity.events;
    path.points.reserve(initialPointCapacity);
    path.steps.reserve(initialPointCapacity - 1U);
    path.events.reserve(initialEventCapacity);
    path.points.push_back(RayState{
        .position = sourcePosition_,
        .slowness = Vec2{.range = launchCosine / sourceSample_.soundSpeed,
                         .depth = launchSine / sourceSample_.soundSpeed},
        .dynamicP = {1.0, 0.0},
        .dynamicQ = {0.0, 1.0},
        .soundSpeed = sourceSample_.soundSpeed,
        .realTravelTime = 0.0});

    lane.path = &path;
    lane.segmentIndex = initialSegment_;
    lane.rangeSegmentIndex = initialRangeSegment_;
    lane.topSegmentIndex = sourceTopSegment_;
    lane.bottomSegmentIndex = sourceBottomSegment_;
    lane.haveCarried = false;
    lane.carriedSample = sourceSample_;
    lane.haveCarriedSample = true;
    lane.initialValidated = false;
    lane.active = true;
    if (activityLimit_ != nullptr) activityLimit_->begin(lane.activity, launchAngle);
  }

  struct LaneStepLimiter {
    const GeometryStepLimiter* limiter;
    std::size_t topSegmentIndex;
    std::size_t bottomSegmentIndex;

    [[nodiscard, gnu::always_inline]] double operator()(
        const StepLimitRequest& request) const {
      return (*limiter)(request, topSegmentIndex, bottomSegmentIndex);
    }
  };

  // Out-of-line boundary reflection path so the common non-reflection step
  // keeps a small stack frame (no std::optional<FlatBoundaryReflection>
  // zero-initialization on every step) and tight instruction cache footprint.
  [[gnu::noinline]] bool appendReflectedStep(
      TraceLane& lane, RayStepResult& result, Vec2 arrivalSoundSpeedGradient,
      ReflectionBoundary boundary, std::size_t endTopSegment,
      std::size_t endBottomSegment) const {
    RayPath& path = *lane.path;
    // The integrated incident point and its same-position reflected point
    // form one indivisible reflection pair. Do not leave a half-reflection when
    // the caller's point budget has room for only one of them.
    if (integrator_.maximumRayPoints - path.points.size() < 2U) {
      path.terminationReason = RayTerminationReason::PointLimit;
      return false;
    }

    FlatBoundaryReflection reflection;
    try {
      const bool isSurface = boundary == ReflectionBoundary::SeaSurface;
      const std::size_t boundarySegmentIndex =
          isSurface ? endTopSegment : endBottomSegment;
      const BoundaryGeometry& boundaryGeometry =
          isSurface ? seaSurfaceGeometry_ : seabedGeometry_;
      // ReduceStep2D and Distances2D always use the piecewise-linear chord,
      // including for a curvilinear boundary.  Only Reflect2D substitutes
      // the interpolated legacy node frame and its segment curvature.
      const BoundaryGeometrySample collisionSample =
          boundaryGeometry.evaluateAtSegment(result.endState.position.range,
                                             boundarySegmentIndex);
      const BoundaryGeometrySample reflectionSample =
          boundaryGeometry.reflectionSampleAtSegment(result.endState.position,
                                                     boundarySegmentIndex);
      reflection = reflectAtBoundary(
          result.endState, boundary,
          BoundaryReflectionGeometry{
              .collisionPlanePoint = collisionSample.point,
              .collisionPlaneOutwardNormal = collisionSample.outwardNormal,
              .reflectionTangent = reflectionSample.tangent,
              .reflectionOutwardNormal = reflectionSample.outwardNormal,
              .soundSpeedGradient = arrivalSoundSpeedGradient,
              .segmentIndex = reflectionSample.segmentIndex,
              .curvature = reflectionSample.curvature,
              // A step ends at most one full step beyond the collision
              // plane (BELLHOP's minimum-step rule overshoots by up to
              // 1e-3*STEP on straight walls, a corner of a steep or curved
              // boundary by more); BELLHOP applies no check at all.
              .maximumIncidentPlaneDistance = integrator_.stepLength},
          path.points.size(), curvatureMode_);
      const BoundaryModel& boundaryModel =
          isSurface ? seaSurfaceBoundary_ : seabedBoundary_;
      if (boundaryModel.kind() == BoundaryKind::AcousticHalfSpace &&
          boundaryModel.hasRangeDependentMaterials()) {
        reflection.event.longMaterialOverride = FrozenBoundaryMaterial{
            .material = boundaryModel.materialAtSegment(
                reflectionSample.segmentIndex),
            .attenuationEvaluationDepth =
                boundaryModel.materialAttenuationDepthAtSegment(
                    reflectionSample.segmentIndex)};
      }
    } catch (const ValidationError&) {
      path.terminationReason = RayTerminationReason::NumericalFailure;
      return false;
    }

    path.steps.push_back(result.quadrature);
    path.points.push_back(std::move(result.endState));
    lane.segmentIndex = result.segmentIndex;
    lane.rangeSegmentIndex = result.rangeSegmentIndex;
    lane.topSegmentIndex = endTopSegment;
    lane.bottomSegmentIndex = endBottomSegment;
    path.events.push_back(std::move(reflection.event));
    path.points.push_back(std::move(reflection.reflectedState));
    lane.haveCarried = false;
    lane.haveCarriedSample = false;
    lane.initialValidated = false;
    return true;
  }

  // One iteration of the ray loop, specialized on the concrete SSP backend to
  // avoid per-step std::variant and std::function dispatch. Returns false once
  // the ray has ended (its termination reason is set).
  template <typename SspType>
  bool step(const SspType& ssp, TraceLane& lane) const {
    RayPath& path = *lane.path;
    if (path.points.size() >= integrator_.maximumRayPoints) {
      path.terminationReason = RayTerminationReason::PointLimit;
      return false;
    }

    RayStepResult result;
    SoundSpeedSample endSample;
    try {
      const LaneStepLimiter directLimiter{&geometryLimiter_,
                                          lane.topSegmentIndex,
                                          lane.bottomSegmentIndex};
      const SoundSpeedSample* carriedSample = nullptr;
      if constexpr (!std::is_same_v<SspType, CLinearSsp>) {
        carriedSample =
            lane.haveCarriedSample ? &lane.carriedSample : nullptr;
      }
      result = detail::stepRayImplWithSample(
          ssp, path.points.back(), lane.segmentIndex, lane.rangeSegmentIndex,
          integrator_.stepLength, directLimiter, lane.initialValidated,
          carriedSample, &endSample);
    } catch (const ValidationError&) {
      path.terminationReason = RayTerminationReason::NumericalFailure;
      return false;
    }

    // Flat boundaries: the segment is always 0 and the sample is a constant,
    // so the distance is the same fortranDotProduct2D on cached values. The
    // end state was validated finite by the stepper.
    const std::size_t endTopSegment =
        flatBoundaries_ ? 0U
                        : seaSurfaceGeometry_.locateSegment(
                              result.endState.position.range,
                              lane.topSegmentIndex);
    const std::size_t endBottomSegment =
        flatBoundaries_ ? 0U
                        : seabedGeometry_.locateSegment(
                              result.endState.position.range,
                              lane.bottomSegmentIndex);
    // After an ordinary step the previous end state is the next begin state
    // with the same boundary segments, so its distances carry over exactly.
    // After a reflection the last point is the reflected state: recompute.
    const double beginTopDistance =
        lane.haveCarried
            ? lane.carriedTopDistance
            : boundaryDistance(path.points.back().position,
                               ReflectionBoundary::SeaSurface,
                               seaSurfaceGeometry_, seabedGeometry_,
                               lane.topSegmentIndex);
    const double endTopDistance =
        flatBoundaries_
            ? -fortranDotProduct2D(flatTop_.outwardNormal,
                                   result.endState.position - flatTop_.point)
            : boundaryDistance(result.endState.position,
                               ReflectionBoundary::SeaSurface,
                               seaSurfaceGeometry_, seabedGeometry_,
                               endTopSegment);
    const double beginBottomDistance =
        lane.haveCarried
            ? lane.carriedBottomDistance
            : boundaryDistance(path.points.back().position,
                               ReflectionBoundary::Seabed, seaSurfaceGeometry_,
                               seabedGeometry_, lane.bottomSegmentIndex);
    const double endBottomDistance =
        flatBoundaries_
            ? -fortranDotProduct2D(flatBottom_.outwardNormal,
                                   result.endState.position - flatBottom_.point)
            : boundaryDistance(result.endState.position,
                               ReflectionBoundary::Seabed, seaSurfaceGeometry_,
                               seabedGeometry_, endBottomSegment);
    const std::optional<ReflectionBoundary> boundary = crossedBoundary(
        beginTopDistance, endTopDistance, beginBottomDistance,
        endBottomDistance);

    bool reflectionAppended = false;
    if (boundary.has_value()) [[unlikely]] {
      if (!appendReflectedStep(lane, result, endSample.soundSpeedGradient,
                               *boundary, endTopSegment, endBottomSegment)) {
        return false;
      }
      reflectionAppended = true;
    } else {
      path.steps.push_back(result.quadrature);
      path.points.push_back(std::move(result.endState));
      lane.segmentIndex = result.segmentIndex;
      lane.rangeSegmentIndex = result.rangeSegmentIndex;
      lane.topSegmentIndex = endTopSegment;
      lane.bottomSegmentIndex = endBottomSegment;
      lane.carriedTopDistance = endTopDistance;
      lane.carriedBottomDistance = endBottomDistance;
      lane.haveCarried = true;
      if constexpr (!std::is_same_v<SspType, CLinearSsp>) {
        lane.carriedSample = endSample;
        lane.haveCarriedSample = true;
      }
      lane.initialValidated = true;
    }

    if (outsideSpatialBox(path.points.back().position, integrator_)) {
      path.terminationReason = RayTerminationReason::ExitedDomain;
      return false;
    }
    // A curvilinear legacy frame is not unit-normalized, so its reflected
    // point can remain outside the collision chord for another step. The
    // original 2-D tracer stops after two consecutive outside points.
    if (beginTopDistance < 0.0 && endTopDistance < 0.0) {
      path.terminationReason = RayTerminationReason::ExitedDomain;
      return false;
    }
    if (beginBottomDistance < 0.0 && endBottomDistance < 0.0) {
      path.terminationReason = RayTerminationReason::ExitedDomain;
      return false;
    }
    if (std::abs(path.points.back().dynamicQ[0]) > 1.0e100 ||
        std::abs(path.points.back().dynamicQ[1]) > 1.0e100) {
      path.terminationReason = RayTerminationReason::NumericalFailure;
      return false;
    }
    if (activityLimit_ != nullptr) {
      // The point just appended is the first inactive point of the last frequency to go inactive (the reflected point
      // of the killing event, or the first point when the source amplitude is already below the threshold); the
      // kernels read through it and no further.
      if (reflectionAppended) activityLimit_->reflect(lane.activity, path.events.back());
      if (lane.activity.exhausted()) {
        // Reported as ExitedDomain, the reason of the ray the reference would have ended here: callers accept it and
        // their per-reason counts keep their meaning (a ray that died and later left the domain was counted so too).
        path.terminationReason = RayTerminationReason::ExitedDomain;
        path.activityTruncated = true;
        return false;
      }
    }
    return true;
  }

  template <typename SspType>
  [[gnu::noinline]] void traceFanLoop(const SspType& ssp,
                                      std::span<const double> launchAngles,
                                      std::span<RayPath> paths) const {
    std::array<TraceLane, GeometryTracer::kTraceLanes> lanes;
    const std::size_t rayCount = launchAngles.size();
    std::size_t nextRay = 0U;
    std::size_t running = 0U;
    for (TraceLane& lane : lanes) {
      if (nextRay >= rayCount) {
        break;
      }
      begin(lane, paths[nextRay], launchAngles[nextRay]);
      ++nextRay;
      ++running;
    }
    // Round-robin over the lanes, specialized per concrete SSP backend so each
    // backend keeps its own inline budget and tight icache footprint.
    while (running != 0U) {
      for (TraceLane& lane : lanes) {
        if (!lane.active) {
          continue;
        }
        if (step(ssp, lane)) {
          continue;
        }
        lane.active = false;
        --running;
        if (nextRay < rayCount) {
          begin(lane, paths[nextRay], launchAngles[nextRay]);
          ++nextRay;
          ++running;
        }
      }
    }
  }

 private:
  const GeometrySspEvaluator& soundSpeedProfile_;
  const IntegratorSettings& integrator_;
  const RayActivityLimit* activityLimit_{nullptr};
  const BoundaryModel& seaSurfaceBoundary_;
  const BoundaryModel& seabedBoundary_;
  const BoundaryGeometry& seaSurfaceGeometry_;
  const BoundaryGeometry& seabedGeometry_;
  BoundaryCurvatureMode curvatureMode_;
  GeometryStepLimiter geometryLimiter_;
  bool flatBoundaries_{false};
  BoundaryGeometrySample flatTop_{};
  BoundaryGeometrySample flatBottom_{};
  Vec2 sourcePosition_{};
  std::size_t sourceTopSegment_{};
  std::size_t sourceBottomSegment_{};
  double sourceTopDistance_{};
  double sourceBottomDistance_{};
  std::size_t initialSegment_{};
  std::size_t initialRangeSegment_{};
  SoundSpeedSample sourceSample_{};
  double waterDepth_{};
};

}  // namespace

RayPath GeometryTracer::trace(const Source& source, double launchAngle,
                              const RayActivityLimit* activityLimit) const {
  RayPath path;
  traceFan(source, std::span<const double>(&launchAngle, 1U),
           std::span<RayPath>(&path, 1U), activityLimit);
  return path;
}

void GeometryTracer::trace(const Source& source, double launchAngle,
                           RayPath& path,
                           const RayActivityLimit* activityLimit) const {
  traceFan(source, std::span<const double>(&launchAngle, 1U),
           std::span<RayPath>(&path, 1U), activityLimit);
}

FanStorageEstimate GeometryTracer::estimateFanStorage(
    const Source& source, std::span<const double> launchAngles) const {
  if (launchAngles.empty()) {
    return {};
  }
  const FanTracer fan(soundSpeedProfile_, integrator_, profileDepths_,
                      seaSurfaceBoundary_, seabedBoundary_, curvatureMode_,
                      source, launchAngles.front());
  return fan.totalEstimate(launchAngles);
}

void GeometryTracer::traceFan(const Source& source,
                              std::span<const double> launchAngles,
                              std::span<RayPath> paths,
                              const RayActivityLimit* activityLimit) const {
  if (launchAngles.size() != paths.size()) {
    throw ValidationError("traceFan needs one output path per launch angle");
  }
  if (launchAngles.empty()) {
    return;
  }
  FanTracer fan(soundSpeedProfile_, integrator_, profileDepths_,
                seaSurfaceBoundary_, seabedBoundary_, curvatureMode_,
                source, launchAngles.front());
  fan.setActivityLimit(activityLimit);
  soundSpeedProfile_.visitBackend(
      [&](const auto& ssp) { fan.traceFanLoop(ssp, launchAngles, paths); });
}

}  // namespace swift_ray::core
