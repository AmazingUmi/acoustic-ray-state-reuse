#pragma once

#include <algorithm>
#include <memory>
#include <list>
#include <mutex>
#include <optional>

#include "swift_ray/core/acoustics/attenuation.hpp"
#include "swift_ray/core/acoustics/boundary_acoustics.hpp"
#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/model/environment.hpp"
#include "swift_ray/core/model/sound_speed_evaluator.hpp"
#include "swift_ray/core/ray/ray_path.hpp"
#include "swift_ray/core/ray/ray_geometry_view.hpp"

namespace swift_ray::core {

// A ray is inactive from the first point whose projected amplitude is below this (the legacy BELLHOP rule); once
// inactive it stays inactive, and every influence kernel stops at the first inactive point.
inline constexpr double kLegacyActiveAmplitudeThreshold = static_cast<double>(0.005F);

// The amplitude multiplier and phase increment a reflection event applies at `frequency`. `waterSample` is the
// frequency's sound-speed sample at the event position. The projector and the trace-time activity limit both use
// this one function, so they cannot disagree about when a ray goes inactive.
[[nodiscard]] BoundaryAcousticsResult projectedReflectionAcoustics(
    const Environment& environment, const ReflectionEvent& event,
    const SoundSpeedSample& waterSample, double frequency);

[[nodiscard]] SspReflectionEdge reflectionWaterEdge(
    const Environment& environment, const ReflectionEvent& event);

// Converted nodes and interpolation coefficients are immutable and shared.
// All segment hints belong to a projection's private prefix state.
struct FrequencySspPrepared {
  const std::shared_ptr<const AbsorptionModelPrepared> absorption;
  const FrequencySspEvaluator evaluator;
  const bool lossless;
  const std::optional<std::complex<double>> uniformSoundSpeed;

  FrequencySspPrepared(const SoundSpeedProfile& profile, double frequency,
      std::shared_ptr<const AbsorptionModelPrepared> model);
  // Includes the object and every owned vector capacity, excluding the shared
  // absorption object and shared environment grid (count each separately).
  [[nodiscard]] std::size_t memoryFootprintBytes() const noexcept {
    return sizeof(*this) + evaluator.ownedCapacityBytes();
  }

};

struct FrequencyPreparationStatistics {
  std::size_t requestCount{};
  std::size_t hitCount{};
  std::size_t missCount{};
  std::size_t replacementCount{}; // resident SSP objects evicted on a cache miss
  double modelPreparationSeconds{};
  double sspPreparationSeconds{};
  std::size_t modelBytes{};
  std::size_t retainedSspBytes{};
  std::size_t peakRetainedSspBytes{};
  // Only the projector's copied SSP node allocation, not the owner's copy.
  std::size_t environmentSspNodeCapacityBytes{};
  // Allocator/control blocks, shared environment grids and boundary data are
  // outside these preparation payload counters; process RSS covers them.
};

enum class ProjectionTail { Full, ElideInactive };

struct ProjectionContinuation {
  // When set, points after the first inactive point are placeholders (a copy of the last computed point, still
  // inactive) and only the cursors advance. Every influence kernel stops at the first inactive point, so those
  // values are never read; skipping their reflection coefficients saves most of the work of a lossy waveguide.
  // Sparse projection leaves it off: its windows are specified to equal the full projection value for value.
  bool elideInactiveTail{false};
  std::size_t stepIndex{};
  std::size_t eventIndex{};
  std::size_t segmentIndex{};
  // No value means no inactive point found in the PREPARED prefix, not that
  // the unprepared suffix is active.
  std::optional<std::size_t> firstInactivePoint;
  double sourceAmplitude{};
  RayGeometryView::Points geometryIdentity;
  const StepQuadrature* quadratureIdentity{};
  const ReflectionEvent* reflectionIdentity{};
  std::size_t quadratureCount{};
  std::size_t reflectionCount{};
  const AbsorptionModelPrepared* absorptionIdentity{};
};

// A single exact recurrence state, including interpolation and transition
// cursors. No historical point vector is retained.
struct ProjectionCheckpoint : ProjectionContinuation {
  RayFrequencyPoint point;
  double frequency{};
  std::size_t pointIndex{};
};

// Compact single-point recurrence state in 48 bytes for Sparse precomputation
// checkpoint pools. stepIndex = pointIndex - eventIndex (enforced by
// FrequencyProjector); active = (pointIndex < rayFirstInactivePoints[rayIndex]).
struct SparseCheckpointRecord {
  std::complex<double> complexTravelTime{};
  double amplitude{};
  double reflectionPhase{};
  std::size_t eventIndex{};
  std::size_t segmentIndex{};
};
static_assert(sizeof(SparseCheckpointRecord) == 48U,
              "SparseCheckpointRecord fits in 48 bytes");

// Compact single-point recurrence state in 48 bytes (matching SparseCheckpointRecord)
// for on-demand windowed Prefix resumption. stepIndex = pointIndex - eventIndex
// (enforced by FrequencyProjector).
struct CompactPrefixCheckpoint {
  std::complex<double> complexTravelTime{};
  double amplitude{};
  double reflectionPhase{};
  std::uint32_t pointIndex{};
  std::uint32_t eventIndex{};
  std::uint32_t segmentIndex{};
  bool active{true};
};
static_assert(sizeof(CompactPrefixCheckpoint) == 48U,
              "CompactPrefixCheckpoint fits in 48 bytes");

struct WindowProjectionResult {
  std::size_t computedTransitions{};
  std::optional<CompactPrefixCheckpoint> anchorCheckpoint;
  CompactPrefixCheckpoint startCheckpoint{};
  CompactPrefixCheckpoint endCheckpoint{};
};

struct ProjectionPrefix : ProjectionContinuation {
  RayFrequencyState state;
  // Global geometry index of state.points.front(); zero for ordinary prefixes.
  std::size_t pointOffset{};
  // Event and SSP segment cursors at pointOffset so any window can export its
  // left-edge checkpoint in O(1) without rescanning events.
  std::size_t startEventIndex{};
  std::size_t startSegmentIndex{};
  // The vector contains only prepared points: no uninitialized suffix exists.
  [[nodiscard]] std::size_t preparedPointCount() const noexcept {
    return pointOffset + state.points.size();
  }

  // Influence never needs a point after the first inactive one. A terminal
  // compact prefix therefore satisfies every later request on the same ray.
  [[nodiscard]] bool coversInfluence(std::size_t count) const noexcept {
    return count <= preparedPointCount() ||
           (count <= state.influenceGeometryPointCount && firstInactivePoint.has_value());
  }
  [[nodiscard]] bool coversInfluenceWindow(std::size_t begin,
                                           std::size_t end) const noexcept {
    if (begin >= end) return true;
    if (firstInactivePoint.has_value()) {
      if (*firstInactivePoint < begin) return true;
      const std::size_t neededEnd = std::min(end, *firstInactivePoint + 1U);
      return pointOffset <= begin && preparedPointCount() >= neededEnd;
    }
    return pointOffset <= begin && preparedPointCount() >= end;
  }
  [[nodiscard]] std::size_t influencePointCount() const noexcept {
    return firstInactivePoint ? *firstInactivePoint + 1U : preparedPointCount();
  }
  [[nodiscard]] CompactPrefixCheckpoint startCheckpoint() const {
    if (state.points.empty()) [[unlikely]] {
      throw ValidationError("cannot extract start checkpoint from an empty projection prefix");
    }
    const RayFrequencyPoint& pt = state.points.front();
    return CompactPrefixCheckpoint{
        .complexTravelTime = pt.complexTravelTime,
        .amplitude = pt.amplitude,
        .reflectionPhase = pt.reflectionPhase,
        .pointIndex = static_cast<std::uint32_t>(pointOffset),
        .eventIndex = static_cast<std::uint32_t>(startEventIndex),
        .segmentIndex = static_cast<std::uint32_t>(startSegmentIndex),
        .active = pt.active,
    };
  }
  [[nodiscard]] CompactPrefixCheckpoint endCheckpoint() const {
    if (state.points.empty()) [[unlikely]] {
      throw ValidationError("cannot extract end checkpoint from an empty projection prefix");
    }
    const RayFrequencyPoint& pt = state.points.back();
    return CompactPrefixCheckpoint{
        .complexTravelTime = pt.complexTravelTime,
        .amplitude = pt.amplitude,
        .reflectionPhase = pt.reflectionPhase,
        .pointIndex = static_cast<std::uint32_t>(preparedPointCount() - 1U),
        .eventIndex = static_cast<std::uint32_t>(eventIndex),
        .segmentIndex = static_cast<std::uint32_t>(segmentIndex),
        .active = pt.active,
    };
  }
};

// Cumulative reflection state for a lossless water column with unit source amplitude.
// Ordinary steps use the geometry's real travel time and leave amplitude/phase unchanged;
// reflection steps inherit the incident real travel time (including across adjacent reflections).
struct ReflectionEventPrefixEntry {
  double amplitude{1.0};
  double reflectionPhase{0.0};
  double reflectedRealTravelTime{0.0};
  std::size_t reflectedPointIndex{};
};

// Event-based prefix for lossless omitted-quadrature geometric beams. Coverage is tracked
// independently in geometry points: when the next unprocessed reflection has incident index i,
// points 0..i (count i + 1) are covered without evaluating that reflection; when no further
// reflection exists, the entire ray (geometryPointCount) is covered.
struct LosslessEventPrefix {
  std::vector<ReflectionEventPrefixEntry> events;
  std::size_t coveredGeometryPointCount{};
  std::size_t geometryPointCount{};
  std::size_t eventIndex{};
  std::size_t segmentIndex{};
  std::optional<std::size_t> firstInactivePoint;
  double frequency{};
  double sourceAmplitude{1.0};
  RayGeometryView::Points geometryIdentity;
  const ReflectionEvent* reflectionIdentity{};
  std::size_t reflectionCount{};
  const AbsorptionModelPrepared* absorptionIdentity{};

  [[nodiscard]] bool coversInfluence(std::size_t count) const noexcept {
    return count <= coveredGeometryPointCount ||
           (count <= geometryPointCount && firstInactivePoint.has_value());
  }
  [[nodiscard]] std::size_t influencePointCount() const noexcept {
    return firstInactivePoint ? *firstInactivePoint + 1U : coveredGeometryPointCount;
  }
};

// Reconstructs frequency physics from immutable real geometry and original
// integration quadrature. A small LRU bounds retained SSP preparation payload;
// concurrent callers keep evicted frequencies alive only while in use.
class FrequencyProjector {
 public:
  explicit FrequencyProjector(Environment environment);

  static constexpr std::size_t preparedFrequencyCapacity = 4U;
  static constexpr std::size_t preparedSspBudgetBytes = 1024U * 1024U;

  [[nodiscard]] std::shared_ptr<const FrequencySspPrepared> prepare(
      double frequency) const;
  [[nodiscard]] FrequencyPreparationStatistics preparationStatistics() const;
  [[nodiscard]] SoundSpeedSample reflectionWaterSample(
      const FrequencySspEvaluator& profile, const ReflectionEvent& event,
      std::size_t previousSegment) const;

  // Full keeps every point's value (ray/eigenray products and amplitude
  // checks read whole rays). ElideInactive is the TL/ARR form: after the first
  // inactive point only cursors advance and placeholders are appended
  // (ProjectionContinuation::elideInactiveTail); influence kernels never read them.
  [[nodiscard]] RayFrequencyState project(const RayPath& path, double frequency,
      double sourceAmplitude, ProjectionTail tail = ProjectionTail::Full) const;
  [[nodiscard]] RayFrequencyState project(const RayGeometryView& path,
      double frequency, double sourceAmplitude,
      ProjectionTail tail = ProjectionTail::Full) const;
  void resume(const RayGeometryView& path,
      const FrequencySspPrepared& prepared, double sourceAmplitude,
      std::size_t targetPointCount, ProjectionPrefix& prefix) const;
  // Internal influence projection, from the source through targetPointCount
  // or through the first inactive point. Subsequent calls can resume an
  // unfinished prefix and still check the original geometry extent.
  void resumeInfluence(const RayGeometryView& path,
      const FrequencySspPrepared& prepared, double sourceAmplitude,
      std::size_t targetPointCount, ProjectionPrefix& prefix,
      bool geometryPrevalidated = false) const;
  // Zero-allocation fast-forward from `startFrom` (or source point 0 if null)
  // to `windowBegin`, then materializes [windowBegin, windowEnd) into `prefix`
  // (stopping at the first inactive point). When inactive before `windowBegin`,
  // `prefix.state.points` is empty and `prefix.pointOffset = *firstInactivePoint + 1U`.
  [[nodiscard]] WindowProjectionResult projectInfluenceWindow(
      const RayGeometryView& path,
      const FrequencySspPrepared& prepared, double sourceAmplitude,
      std::size_t windowBegin, std::size_t windowEnd,
      const CompactPrefixCheckpoint* startFrom,
      std::size_t anchorTargetPoint, ProjectionPrefix& prefix,
      bool geometryPrevalidated = false) const;
  // Zero-allocation scan from an already-computed checkpoint through the end
  // of the ray, returning the exact first inactive point index (or
  // path.points.size() if the ray remains active to its final point).
  // For lossless water columns this jumps across reflection events in O(N_events).
  [[nodiscard]] std::size_t findFirstInactivePointFrom(
      const RayGeometryView& path,
      const FrequencySspPrepared& prepared, double sourceAmplitude,
      const CompactPrefixCheckpoint& startFrom,
      bool geometryPrevalidated = false) const;
  // Lossless unit-source event-prefix progression through targetPointCount or the
  // first inactive reflection right endpoint.
  void resumeLosslessEvents(const RayGeometryView& path,
      const FrequencySspPrepared& prepared, double sourceAmplitude,
      std::size_t targetPointCount, LosslessEventPrefix& prefix,
      bool geometryPrevalidated = false) const;
  // Validates ray geometry and (when lossless validation is requested) point
  // travel times and retained quadrature weights once across all frequencies.
  void validateSparseRayGeometry(const RayGeometryView& path,
      double sourceAmplitude, bool validateLosslessSteps,
      bool requireQuadrature) const;
  // Direct zero-allocation streaming projection into sparse checkpoints at
  // 0, stride, 2*stride, ... and count - 1. Returns first inactive point index
  // (or path.points.size() if fully active).
  [[nodiscard]] std::size_t projectSparseCheckpoints(
      const RayGeometryView& path, const FrequencySspPrepared& prepared,
      double sourceAmplitude, std::size_t stride,
      std::span<SparseCheckpointRecord> checkpoints,
      bool geometryPrevalidated = false) const;
  // Event-jumping lossless sparse projection reusing frequency-independent
  // source segment and per-event reflection water samples across frequencies.
  [[nodiscard]] std::size_t projectSparseCheckpointsLossless(
      const RayGeometryView& path, const FrequencySspPrepared& prepared,
      double sourceAmplitude, std::size_t stride,
      std::size_t sourceSegmentIndex,
      std::span<const SoundSpeedSample> reflectionWaterSamples,
      std::span<SparseCheckpointRecord> checkpoints,
      bool geometryPrevalidated = false) const;
  // Direct lossless full-ray or influence-prefix materialization reusing
  // pre-evaluated per-event water samples across frequencies (supports arbitrary
  // non-negative sourceAmplitude). Writes all points to `fullPoints` (when
  // non-empty) OR the active influence prefix into `influencePoints` (when
  // non-null; passing both throws ValidationError), and per-event reflected
  // states into `eventPoints` (when non-empty).
  // Returns firstInactivePoint (or path.points.size() if fully active).
  [[nodiscard]] std::size_t projectRayLossless(
      const RayGeometryView& path, const FrequencySspPrepared& prepared,
      double sourceAmplitude,
      std::span<const SoundSpeedSample> reflectionWaterSamples,
      std::span<RayFrequencyPoint> fullPoints,
      std::vector<RayFrequencyPoint>* influencePoints,
      std::span<RayFrequencyPoint> eventPoints,
      bool geometryPrevalidated = false) const;
  // Appends [checkpointPoint, targetPointCount) directly onto `prefix` from a
  // saved sparse checkpoint without temporary ProjectionPrefix allocations.
  [[nodiscard]] std::size_t appendSparseSegment(
      const RayGeometryView& path, const FrequencySspPrepared& prepared,
      double sourceAmplitude, std::size_t checkpointPoint,
      const SparseCheckpointRecord& saved, bool activeAtCheckpoint,
      std::optional<std::size_t> knownFirstInactive,
      std::size_t targetPointCount, bool initializePrefix,
      ProjectionPrefix& prefix, bool geometryPrevalidated = false) const;
  [[nodiscard]] ProjectionCheckpoint checkpoint(const ProjectionPrefix& prefix) const;
  void restore(const RayGeometryView& path,
      const FrequencySspPrepared& prepared, double sourceAmplitude,
      const ProjectionCheckpoint& checkpoint, ProjectionPrefix& prefix) const;

 private:
  void resumeImpl(const RayGeometryView& path, const FrequencySspPrepared& prepared,
      double sourceAmplitude, std::size_t targetPointCount, ProjectionPrefix& prefix,
      bool influenceOnly, bool geometryPrevalidated = false) const;

  Environment environment_;
  std::shared_ptr<const AbsorptionModelPrepared> absorption_;
  mutable std::mutex preparedMutex_;
  mutable std::list<std::shared_ptr<const FrequencySspPrepared>> preparedLru_;
  mutable FrequencyPreparationStatistics preparationStatistics_;
};

}  // namespace swift_ray::core
