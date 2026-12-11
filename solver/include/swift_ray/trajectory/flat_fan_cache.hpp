#pragma once

#include <array>
#include <memory>
#include <cmath>
#include "swift_ray/core/field/frequency_projector.hpp"
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include "swift_ray/core/acoustics/boundary_acoustics.hpp"
#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/model/environment.hpp"
#include "swift_ray/core/model/launch_fan_planner.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
#include "swift_ray/core/numerics/vec2.hpp"
#include "swift_ray/core/ray/ray_geometry_view.hpp"
#include "swift_ray/trajectory/trajectory_types.hpp"

namespace swift_ray::trajectory {

namespace detail {
struct FlatFanCacheTestAccess;
struct GatherTestAccess;
}

// Query configuration; changing it never mutates published geometry or physics.
struct GatherBeamConfiguration {
  swift_ray::core::BeamFamily family{swift_ray::core::BeamFamily::GeometricHat};
  swift_ray::core::CervenyCoordinateSystem coordinates{swift_ray::core::CervenyCoordinateSystem::Cartesian};
  swift_ray::core::BeamWidthMode widthMode{swift_ray::core::BeamWidthMode::MinimumWidth};
  double epsilonMultiplier{1.0};
  double loopRangeMeters{1000.0};
  std::size_t imageCount{3U};
  int beamWindow{5};
  // Explicit opt-ins; default preserves the frozen native discrete algorithm.
  bool fixedImageNormals{false};
  bool canonicalWkbSourcePhase{false}; // zero source gradient only; remove legacy Fresnel pi/4
  friend bool operator==(const GatherBeamConfiguration&, const GatherBeamConfiguration&) = default;
};

// Exact, ordered trace inputs (no hash-only compatibility decisions).
struct TraceSignature {
  std::vector<std::uint64_t> words;
  friend bool operator==(const TraceSignature&, const TraceSignature&) = default;
};
struct GeometryCapabilities {
  std::uint32_t schemaVersion{1};
  bool fullPQ{};
  bool geometricMetadata{};
  bool absorptionQuadrature{true};
};

// Immutable real geometry; dynamic capabilities live in disjoint pools.
struct GeometryCore {
  swift_ray::core::Vec2 position;
  swift_ray::core::Vec2 slowness;
  double soundSpeed{};
  double realTravelTime{};
};
using FlatRayStep = GeometryCore;
struct Q1Payload { double q{}; };
struct PQBasisPayload {
  std::array<double, 2> p{};
  std::array<double, 2> q{};
};
// Cartesian geometric hat: what its kernel uses for the segment that starts at this point (this point and the next).
// `causticPhase` is the kernel's accumulated caustic phase for the segment, `segmentLeftRange` the range the kernel
// compares the receiver range with at the segment's left end (the right range of the last segment it kept, as it
// skips micro segments without advancing it; NaN for a skipped segment and for the last point, so that no range
// lies in their interval), and the bounce counts are those through the segment's right point.
struct GeometricPointMetadata {
  double causticPhase{};
  double segmentLeftRange{};
  uint32_t topBounceCount{};
  uint32_t bottomBounceCount{};
};
using FlatReflectionEvent = swift_ray::core::ReflectionEvent;
struct AbsorptionPayload {
  std::vector<swift_ray::core::StepQuadrature> steps;
  std::vector<FlatReflectionEvent> events;
};

// Metadata for a single ray inside the contiguous pool
struct FlatRayInfo {
  double launchAngle{};
  double sourceDepth{};
  double sourceSoundSpeed{};
  double sourceDepthGradient{};
  std::size_t stepOffset{};
  std::size_t stepCount{};
  std::size_t eventOffset{};
  std::size_t eventCount{};
  std::size_t quadratureOffset{};
  std::size_t quadratureCount{};
  swift_ray::core::RayTerminationReason terminationReason{};
};

// Fan range metadata for one calculation source (one hydrophone element depth)
struct SourceFanRange {
  double sourceDepth{};
  double sourceSoundSpeed{};
  double launchAngleStep{};
  std::size_t rayOffset{};
  std::size_t rayCount{};
  std::size_t stepOffset{};
  std::size_t stepCount{};
  std::size_t eventOffset{};
  std::size_t eventCount{};
};

// Cumulative reflection prefix product entry
struct CumulativeReflection {
  double amplitudeMultiplier{1.0};
  double phaseIncrement{0.0};
  bool active{true};
};

// Read-only projected state for one ray at one prepared frequency/source
// amplitude key.  Point indices are identical to the original tracer RayPath and the
// flat geometry point indices.  firstInactivePoint equals points.size() when
// the whole ray is active; otherwise the inactive point itself is retained in
// the view.
struct FrequencyRayView {
  std::span<const swift_ray::core::RayFrequencyPoint> points;
  std::size_t firstInactivePoint{};

  [[nodiscard]] bool fullyActive() const noexcept {
    return firstInactivePoint == points.size();
  }

  [[nodiscard]] const swift_ray::core::RayFrequencyPoint& point(
      std::size_t pointIndex) const {
    return points[pointIndex];
  }
};

// The per-point checks of the frequency state the geometric kernels make on every point they walk (finite travel time,
// amplitude and reflection phase, non-negative amplitude, a contiguous active prefix after `previousActive`). Gather
// applies them once to every point it projects or reconstructs, because its candidate evaluations read only the
// candidate points. Throws swift_ray::core::ValidationError.
void validateProjectedPoints(std::span<const swift_ray::core::RayFrequencyPoint> points, bool previousActive = true);

class FlatFanCache {
 public:
  FlatFanCache() = default;

  // Rays stop once every listed frequency is inactive on them (RayActivityLimit): the points after that are never
  // read at those frequencies. A cache built with it can only be projected at these frequencies and with a source
  // amplitude up to `sourceAmplitude`; anything else (and rebindPhysics) is rejected instead of answered wrongly.
  struct TailLimit {
    std::vector<double> frequenciesHz;
    double sourceAmplitude{1.0};
  };

  // Canonical WKB support depends on every reciprocal source (array element),
  // so consumers can validate it before allocating a fan or tracing geometry.
  static void validateSourceSupport(
      const swift_ray::core::Environment& environment,
      const ReceiverArrayConfig& arrayConfig,
      const std::vector<GatherBeamConfiguration>& modes);

  // Builds cache from broadband Environment, launch fan plan, integrator, and receiver array config
  static FlatFanCache build(
      const swift_ray::core::Environment& environment,
      const swift_ray::core::IntegratorSettings& integrator,
      const swift_ray::core::LaunchFanPlan& launchFanPlan,
      const ReceiverArrayConfig& arrayConfig,
      swift_ray::core::BoundaryCurvatureMode curvatureMode =
          swift_ray::core::BoundaryCurvatureMode::Standard,
      std::size_t workerCount = 1U,
      GatherBeamConfiguration beam = {},
      bool retainAbsorptionQuadrature = true,
      std::optional<TailLimit> tailLimit = std::nullopt);

  // Declare all kernel/coordinate capabilities before tracing. Width/window
  // changes within a declared kernel are allowed by withBeamConfiguration.
  //
  // retainAbsorptionQuadrature = false drops the 40-byte integration quadrature of every ordinary step (about a
  // fifth of the geometry): a lossless water column (waterColumnLossless) never reads it, and projecting such a
  // cache in a lossy column, or rebinding its physics, is rejected instead of answered wrongly.
  static FlatFanCache buildMultiMode(
      const swift_ray::core::Environment& environment,
      const swift_ray::core::IntegratorSettings& integrator,
      const swift_ray::core::LaunchFanPlan& launchFanPlan,
      const ReceiverArrayConfig& arrayConfig,
      const std::vector<GatherBeamConfiguration>& modes,
      swift_ray::core::BoundaryCurvatureMode curvatureMode = swift_ray::core::BoundaryCurvatureMode::Standard,
      std::size_t workerCount = 1U,
      bool retainAbsorptionQuadrature = true,
      std::optional<TailLimit> tailLimit = std::nullopt);

  // True when no frequency can see attenuation in the water column: no volume model, no node attenuation, a depth
  // profile (not the range-dependent quadrilateral grid). Conservative: false means "keep the quadrature".
  [[nodiscard]] static bool waterColumnLossless(const swift_ray::core::Environment& environment);

  // Throws unless the cache may be projected at this frequency and amplitude (always fine without a tail limit).
  void requireTailLimit(double frequencyHz, double sourceAmplitude) const;

  [[nodiscard]] FlatFanCache rebindPhysics(const swift_ray::core::Environment& environment) const;
  // Source amplitude is physical state: changing it preserves geometry and
  // shared SSP preparation but invalidates projected active/reflection state.
  [[nodiscard]] FlatFanCache withSourceAmplitude(double amplitude) const;
  [[nodiscard]] double sourceAmplitude() const noexcept { return sourceAmplitude_; }
  [[nodiscard]] FlatFanCache withBeamConfiguration(GatherBeamConfiguration beam) const;
  [[nodiscard]] bool traceCompatible(const swift_ray::core::Environment& environment,
      const swift_ray::core::IntegratorSettings& integrator,
      const swift_ray::core::LaunchFanPlan& fan, const ReceiverArrayConfig& array,
      swift_ray::core::BoundaryCurvatureMode curvature) const;
  [[nodiscard]] const TraceSignature& traceSignature() const noexcept { return geometry_->signature; }
  [[nodiscard]] GeometryCapabilities capabilities() const noexcept { return geometry_->capabilities; }
  [[nodiscard]] std::uint64_t physicsGeneration() const noexcept { return physicsGeneration_; }
  // Actual trace invocations performed by this context's construction.
  [[nodiscard]] std::size_t tracedRayCount() const noexcept { return tracedRayCount_; }
  [[nodiscard]] std::size_t geometryMemoryFootprintBytes() const noexcept;
  [[nodiscard]] std::size_t absorptionQuadratureCapacityBytes() const noexcept {
    return geometry_->absorption_.steps.capacity() * sizeof(swift_ray::core::StepQuadrature);
  }

  // Builds cache from SimulationCase and array config
  static FlatFanCache build(
      const swift_ray::core::SimulationCase& simulationCase,
      const ReceiverArrayConfig& arrayConfig,
      std::size_t workerCount = 1U,
      GatherBeamConfiguration beam = {});

  // Precalculates O(N_events) cumulative reflection prefix products for frequencies
  void prepareFrequencies(const std::vector<double>& frequenciesHz,
                          std::size_t workerCount = 1U);

  // Prepares the same frequency physics for an explicit source amplitude.
  // Frequency and sourceAmplitude jointly identify a prepared state.
  void prepareFrequencies(const std::vector<double>& frequenciesHz,
                          double sourceAmplitude,
                          std::size_t workerCount);

  // Prepare the frequency store consumed by FullScan Cartesian Hat. The
  // store retains only points through the first inactive point of each ray.
  void prepareInfluenceFrequencies(const std::vector<double>& frequenciesHz,
                                   std::size_t workerCount);

  // Full per-frequency projection, retaining exact recurrence checkpoints at
  // 0, K, 2K, ... and the tail. K changes storage, never precomputation work.
  void prepareSparseFrequencies(const std::vector<double>& frequenciesHz,
                                std::size_t stride = 64U,
                                std::size_t workerCount = 1U);
  [[nodiscard]] bool hasSparseFrequency(double frequencyHz,
                                       std::size_t stride = 64U) const noexcept;
  [[nodiscard]] std::size_t sparseCheckpointBytes() const noexcept;
  [[nodiscard]] std::size_t sparseCheckpointCount() const noexcept;
  // Points projected during construction of the currently retained entries.
  [[nodiscard]] std::size_t sparseProjectedPointCount() const noexcept;
  // Inclusive global endpoints. The returned window may start before leftPoint
  // at its preceding checkpoint; pointOffset describes that global index.
  // Return value counts actual recurrence transitions, excluding saved states.
  std::size_t projectSparseWindow(std::size_t rayIndex, double frequencyHz,
      std::size_t leftPoint, std::size_t rightPoint,
      swift_ray::core::ProjectionPrefix& window) const;
  // Same replay with an inactive suffix omitted. An empty result means
  // the requested window begins on or after the first inactive point, so
  // no segment starting in that window is eligible.
  std::optional<std::size_t> projectSparseInfluenceWindow(
      std::size_t rayIndex, double frequencyHz, std::size_t leftPoint,
      std::size_t rightPoint, swift_ray::core::ProjectionPrefix& window) const;
  [[nodiscard]] swift_ray::core::ProjectionPrefix reconstructSparseRay(
      std::size_t rayIndex, double frequencyHz, std::size_t pointCount,
      std::size_t* replayedTransitions = nullptr) const;
  [[nodiscard]] std::size_t sparseRayFirstInactivePoint(
      std::size_t rayIndex, double frequencyHz) const;

  // Releases all prepared frequency physics while preserving immutable
  // geometry and absorption payload. Call only when no Gather query is
  // reading frequency views; TrajectoryExecutionPipeline uses it before
  // preparing each full-scan reference query's frequencies.
  void clearPreparedFrequencies() noexcept;

  [[nodiscard]] std::size_t sourceCount() const noexcept {
    return geometry_->sourceRanges_.size();
  }
  [[nodiscard]] const SourceFanRange& sourceRange(std::size_t sourceIndex) const {
    return geometry_->sourceRanges_.at(sourceIndex);
  }
  [[nodiscard]] const std::vector<SourceFanRange>& sourceRanges() const noexcept {
    return geometry_->sourceRanges_;
  }

  [[nodiscard]] const std::vector<FlatRayStep>& stepsPool() const noexcept {
    return geometry_->stepsPool_;
  }
  [[nodiscard]] const std::vector<FlatReflectionEvent>& eventsPool() const noexcept {
    return reboundEvents_ ? *reboundEvents_ : geometry_->absorption_.events;
  }
  [[nodiscard]] const std::vector<FlatRayInfo>& rays() const noexcept {
    return geometry_->rays_;
  }

  [[nodiscard]] const std::vector<Q1Payload>& q1Pool() const noexcept { return geometry_->q1Pool_; }
  [[nodiscard]] double q1At(std::size_t index) const {
    return hasFullPQ() ? geometry_->pqPool_.at(index).q[0] : geometry_->q1Pool_.at(index).q;
  }
  [[nodiscard]] const std::vector<PQBasisPayload>& pqPool() const noexcept { return geometry_->pqPool_; }
  [[nodiscard]] const std::vector<GeometricPointMetadata>& geometricMetadata() const noexcept { return geometry_->geometricMetadata_; }
  [[nodiscard]] const GatherBeamConfiguration& beamConfiguration() const noexcept { return beam_; }
  [[nodiscard]] double configuredStepLength() const noexcept { return configuredStepLength_; }
  [[nodiscard]] bool hasFullPQ() const noexcept { return geometry_->fullPQ_; }
  [[nodiscard]] swift_ray::core::RayGeometryView projectionView(std::size_t rayIndex) const;

  [[nodiscard]] const swift_ray::core::Environment& environment() const noexcept {
    return environment_;
  }
  [[nodiscard]] const swift_ray::core::LaunchFanPlan& launchFanPlan() const noexcept {
    return geometry_->launchFanPlan_;
  }
  [[nodiscard]] std::uint64_t geometryGeneration() const noexcept {
    return geometry_->generation;
  }

  // O(1) query for cumulative reflection at given frequency index
  [[nodiscard]] CumulativeReflection cumulativeReflection(
      std::size_t frequencyIndex, std::size_t eventOffset,
      uint32_t eventCount) const;

  // Finds frequency index in prepared frequencies list, or std::nullopt
  [[nodiscard]] std::optional<std::size_t> findFrequencyIndex(
      double frequencyHz) const noexcept;

  // Finds a state using the full frequency/source-amplitude cache key.
  [[nodiscard]] std::optional<std::size_t> findFrequencyIndex(
      double frequencyHz, double sourceAmplitude) const noexcept;
  [[nodiscard]] bool hasPreparedFrequency(double frequencyHz) const noexcept {
    return findFrequencyIndex(frequencyHz).has_value();
  }
  [[nodiscard]] bool hasPreparedFrequency(
      double frequencyHz, double sourceAmplitude) const noexcept {
    return findFrequencyIndex(frequencyHz, sourceAmplitude).has_value();
  }
  [[nodiscard]] bool hasFrequencyRay(std::size_t frequencyIndex,
                                     std::size_t rayIndex) const noexcept;

  [[nodiscard]] const std::vector<double>& preparedFrequencies() const noexcept {
    return preparedFrequencies_;
  }
  [[nodiscard]] const std::vector<double>& preparedSourceAmplitudes()
      const noexcept {
    return preparedSourceAmplitudes_;
  }

  // O(1) read-only access to per-point frequency physics.  Returned views are
  // safe for concurrent reads while the cache is not being prepared/mutated.
  [[nodiscard]] FrequencyRayView frequencyRay(
      std::size_t frequencyIndex, std::size_t rayIndex) const;
  [[nodiscard]] const swift_ray::core::RayFrequencyPoint& frequencyPoint(
      std::size_t frequencyIndex, std::size_t rayIndex,
      std::size_t pointIndex) const;
  [[nodiscard]] std::size_t firstInactivePoint(
      std::size_t frequencyIndex, std::size_t rayIndex) const;

  // Stateless projection helper for a caller-managed on-demand cache.  This
  // never inserts into or otherwise mutates FlatFanCache.
  [[nodiscard]] swift_ray::core::RayFrequencyState projectRay(
      std::size_t rayIndex, double frequencyHz, double sourceAmplitude) const;
  [[nodiscard]] swift_ray::core::RayFrequencyState projectRay(
      std::size_t rayIndex, double frequencyHz) const {
    return projectRay(rayIndex, frequencyHz, sourceAmplitude_);
  }

  // One frequency job can keep this immutable SSP alive across all ray
  // continuations, even when it exceeds the projector's small LRU budget.
  [[nodiscard]] std::shared_ptr<const swift_ray::core::FrequencySspPrepared>
  prepareRayFrequency(double frequencyHz) const;
  void resumeRay(std::size_t rayIndex,
                 const swift_ray::core::FrequencySspPrepared& prepared,
                 std::size_t targetPointCount, swift_ray::core::ProjectionPrefix& prefix) const;
  void resumeRay(std::size_t rayIndex, double frequencyHz,
                 std::size_t targetPointCount, swift_ray::core::ProjectionPrefix& prefix) const;
  void resumeInfluenceRay(std::size_t rayIndex,
      const swift_ray::core::FrequencySspPrepared& prepared,
      std::size_t targetPointCount, swift_ray::core::ProjectionPrefix& prefix) const;
  [[nodiscard]] swift_ray::core::WindowProjectionResult projectInfluenceWindowRay(
      std::size_t rayIndex,
      const swift_ray::core::FrequencySspPrepared& prepared,
      std::size_t windowBegin, std::size_t windowEnd,
      const swift_ray::core::CompactPrefixCheckpoint* startFrom,
      std::size_t anchorTargetPoint, swift_ray::core::ProjectionPrefix& prefix) const;
  void resumeLosslessEventsRay(std::size_t rayIndex,
      const swift_ray::core::FrequencySspPrepared& prepared,
      std::size_t targetPointCount, swift_ray::core::LosslessEventPrefix& prefix) const;
  [[nodiscard]] std::size_t findFirstInactiveRayFrom(
      std::size_t rayIndex,
      const swift_ray::core::FrequencySspPrepared& prepared,
      const swift_ray::core::CompactPrefixCheckpoint& startFrom) const;
  [[nodiscard]] swift_ray::core::FrequencyPreparationStatistics preparationStatistics() const {
    return projector_->preparationStatistics();
  }

  [[nodiscard]] std::size_t memoryFootprintBytes() const noexcept;

 private:
  friend struct detail::FlatFanCacheTestAccess;
  friend struct detail::GatherTestAccess;
  struct ParallelBuildHooks {
    std::function<void(std::size_t blockIndex)> onBlockPacked;
    std::function<void(std::vector<FlatRayStep>&)> beforeAppendSteps;
    std::function<void(std::mutex&)> afterFailedBuildJoin;
  };
  static FlatFanCache buildMultiModeImpl(
      const swift_ray::core::Environment& environment,
      const swift_ray::core::IntegratorSettings& integrator,
      const swift_ray::core::LaunchFanPlan& launchFanPlan,
      const ReceiverArrayConfig& arrayConfig,
      const std::vector<GatherBeamConfiguration>& modes,
      swift_ray::core::BoundaryCurvatureMode curvatureMode, std::size_t workerCount,
      bool retainQuadrature, std::optional<TailLimit> tailLimit,
      const ParallelBuildHooks* hooks);

  struct GeometryStorage {
    std::optional<TailLimit> tailLimit;
    std::uint64_t generation{};
    TraceSignature signature;
    GeometryCapabilities capabilities;
    swift_ray::core::IntegratorSettings integrator;
    swift_ray::core::BoundaryCurvatureMode curvature{};
    ReceiverArrayConfig array;
    swift_ray::core::LaunchFanPlan launchFanPlan_;
    std::vector<GatherBeamConfiguration> declaredModes;
    std::vector<SourceFanRange> sourceRanges_;
    std::vector<FlatRayInfo> rays_;
    std::vector<FlatRayStep> stepsPool_;
    AbsorptionPayload absorption_;
    std::vector<Q1Payload> q1Pool_;
    std::vector<PQBasisPayload> pqPool_;
    std::vector<GeometricPointMetadata> geometricMetadata_;
    bool fullPQ_{};
  };
  std::shared_ptr<const GeometryStorage> geometry_{std::make_shared<GeometryStorage>()};
  std::uint64_t physicsGeneration_{};
  double sourceAmplitude_{1.0};
  // Only event acoustic overrides are rebound; all positions, PQ and original
  // quadrature stay in shared GeometryStorage. Event order/indices stay fixed.
  std::shared_ptr<const std::vector<FlatReflectionEvent>> reboundEvents_;
  std::size_t tracedRayCount_{};
  swift_ray::core::Environment environment_{
      swift_ray::core::SoundSpeedProfile(
          {{.depth = 0.0, .soundSpeed = 1500.0, .density = 1000.0},
           {.depth = 1000.0, .soundSpeed = 1500.0, .density = 1000.0}}),
      swift_ray::core::BoundaryModel::vacuum(0.0),
      swift_ray::core::BoundaryModel::rigid(1000.0)};
  GatherBeamConfiguration beam_;
  double configuredStepLength_{};
  std::shared_ptr<swift_ray::core::FrequencyProjector> projector_;

  std::vector<double> preparedFrequencies_;
  std::vector<double> preparedSourceAmplitudes_;
  // Outer index: frequencyIndex; Inner index: event index in eventsPool_
  std::vector<std::shared_ptr<const std::vector<CumulativeReflection>>> prefixProducts_;

  void prepareFrequenciesImpl(const std::vector<double>& frequenciesHz,
      double sourceAmplitude, std::size_t workerCount, bool influenceOnly);
  std::optional<std::size_t> projectSparseWindowImpl(
      std::size_t rayIndex, double frequencyHz, std::size_t leftPoint,
      std::size_t rightPoint, swift_ray::core::ProjectionPrefix& window,
      bool influenceOnly) const;

  struct PreparedFrequencyPhysics {
    // Full stores are indexed by FlatRayInfo::stepOffset. An influence
    // store has one compact vector per ray, retaining terminal point state.
    std::vector<swift_ray::core::RayFrequencyPoint> pointsPool;
    std::vector<std::vector<swift_ray::core::RayFrequencyPoint>> rayPrefixes;
    // Ray-local point index; ray.stepCount denotes an entirely active ray.
    std::vector<std::size_t> firstInactivePoints;
  };
  std::vector<std::shared_ptr<const PreparedFrequencyPhysics>> frequencyPhysics_;

  using CompactSparseCheckpoint = swift_ray::core::SparseCheckpointRecord;
  static_assert(sizeof(CompactSparseCheckpoint) == 48U,
                "CompactSparseCheckpoint retains full-precision state and event/SSP cursors in 48 bytes");

  struct SparseFrequencyPhysics {
    double frequency{};
    std::size_t stride{};
    std::size_t projectedPointCount{};
    // The frequency's SSP preparation, kept with the checkpoints: a window replay then takes no lock and cannot
    // find it evicted from the projector's small LRU.
    std::shared_ptr<const swift_ray::core::FrequencySspPrepared> prepared;
    // Contiguous per-frequency checkpoint pool; ray r owns
    // checkpoints[rayCheckpointOffsets[r] .. rayCheckpointOffsets[r + 1]).
    std::vector<CompactSparseCheckpoint> checkpoints;
    std::vector<std::size_t> rayCheckpointOffsets;
    // Ray-local global index of the first inactive point, or ray.stepCount if fully active.
    std::vector<std::size_t> rayFirstInactivePoints;
  };
  // Each published entry is immutable. Cache copies for compatible beam modes
  // share it, while physics/source-amplitude rebinding clears the directory.
  std::vector<std::shared_ptr<const SparseFrequencyPhysics>> sparsePhysics_;
};

}  // namespace swift_ray::trajectory
