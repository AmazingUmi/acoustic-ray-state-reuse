#pragma once

#include <complex>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "swift_ray/trajectory/flat_fan_cache.hpp"
#include "swift_ray/core/field/arrival_accumulator.hpp"
#include "swift_ray/trajectory/trajectory_types.hpp"

namespace swift_ray::trajectory {

namespace detail {
struct GatherTestAccess;
}

enum class GatherCandidateMode {
  Filtered,
  FullScan,
};

enum class GatherProjectionMode {
  Prefix,
  Sparse,
};

struct GatherOptions {
  // Candidate enumeration is independent of projection storage/replay mode.
  GatherCandidateMode candidateMode{GatherCandidateMode::Filtered};

  // Budget for lazily projected ray/frequency physics.  A zero budget keeps
  // the on-demand behavior but disables cross-query residency.
  std::size_t hotCacheBudgetBytes{8U * 1024U * 1024U};
  // Observed-size soft target for candidate blocks, not a process memory bound.
  // A probe/sudden density increase or one oversized waypoint may exceed it.
  std::size_t candidatePlanBudgetBytes{std::size_t{1} << 30};
  std::size_t geometryTableBudgetBytes{8U * 1024U * 1024U}; // block-local retained table payload
  bool collectDetailedStatistics{false}; // opt-in loop/lock/scratch profiling
  // Opt-in hot-cache lock wait/hold, flight wait, insert and eviction timings,
  // independent of collectDetailedStatistics loop and scratch counters.
  bool collectCacheLockTimings{false};
  // Ray-centered GeoHat ARR queries independent receiver points. The ARR
  // product requires each queried range to belong to this equally spaced grid.
  // Cartesian Hat and Gaussian ignore this field.
  std::vector<double> arrivalReceiverRangesMeters{};
  // Sparse requires matching FlatFanCache::prepareSparseFrequencies first.
  // G TL/ARR and B ARR replay candidate windows; history-dependent kernels
  // reconstruct temporary prefixes from checkpoints without LRU residency.
  GatherProjectionMode projectionMode{GatherProjectionMode::Prefix};
  std::size_t projectionCheckpointStride{64U};
  TlMode tlMode{TlMode::Coherent};
};

struct GatherStatistics {
  std::size_t queryCount{};
  std::size_t rayCountConsidered{};
  // Actual exact geometry checks; fanSegmentCount is the available geometry.
  std::size_t segmentCountExamined{};
  std::size_t fanSegmentCount{};
  std::size_t indexHitCount{};
  std::size_t supportCheckCount{};
  std::size_t supportRejectedCount{};
  std::size_t candidatePlanReuseCount{};
  std::size_t candidatePlanPeakBytes{}; // candidate vectors capacity, excludes scratch/RSS
  std::size_t candidatePlanBudgetOvershootCount{};
  double candidatePlanBuildSeconds{};
  // Most workers that took a job in a single grouped kernel dispatch.
  std::size_t peakGroupedKernelWorkers{};
  std::size_t geometryTableHitCount{}, geometryTableBuildCount{}, geometryTablePeakBytes{};
  double geometryTableBuildSeconds{};
  std::size_t arrivalCapacityPerCell{};
  std::size_t arrivalQueryCellCount{}; // evaluated target/frequency/element cells
  swift_ray::core::ArrivalAccumulationStatistics arrivalAccumulation{};
  std::size_t candidateSegmentCount{};
  std::size_t duplicateCandidateCount{};
  std::size_t hotCacheHitCount{}; // includes shared in-flight preparation results
  std::size_t hotCacheMissCount{};
  std::size_t hotCacheEvictionCount{};
  std::size_t hotCacheBytes{};
  std::size_t hotCachePeakBytes{};
  std::size_t hotCacheResidentEntryCount{};
  std::size_t prefixResumeCount{};
  std::size_t projectedPointCount{}; // original Prefix query preparation only
  std::size_t sparseWindowCount{};
  std::size_t sparseReplayedPointCount{}; // actual recurrence transitions, including reconstruction
  std::size_t sparseReconstructedPointCount{}; // history-dependent kernel inputs
  std::size_t requestedPointCount{};
  // Points supplied to contribution kernels (not candidate-index scans).
  std::size_t kernelPointCount{};
  // Explicit immutable-prefix deep copies; excludes vector capacity relocation.
  std::size_t copiedPointCount{};
  std::size_t rangeIndexBytes{};
  // Container payload estimate; allocator/control blocks are covered by RSS.
  std::size_t directoryBytes{};
  // Largest observed temporary payload, not a sum over concurrent workers.
  std::size_t queryScratchPeakBytes{};
  std::size_t kernelLoopPointVisits{};
  std::size_t kernelLoopSegmentVisits{};
  std::size_t kernelReceiverVisits{};
  // Peak of explicitly scoped query scratch and preparation allocations only.
  // Excludes immutable prepared state after the preparer returns (even when
  // nonresident), vector reallocation overlap, allocator metadata and stacks.
  // A tracked subset/lower bound, not the complete concurrent working set/RSS.
  std::size_t concurrentScratchPeakBytes{};
  std::size_t preparedCapacityPoints{}; // conservative owner charge, including beam owners
  std::size_t uniquePreparedCapacityPoints{}; // distinct resident physical prefixes
  std::size_t preparedEventCapacityEntries{}; // conservative owner charge for resident LosslessEventPrefix entries
  std::size_t uniquePreparedEventCapacityEntries{}; // distinct resident LosslessEventPrefix entries
  double hotCacheLockWaitSeconds{}; // physicalState/cache lock acquisition wait (opt-in)
  double hotCacheLockHoldSeconds{}; // hot-cache mutex hold time (opt-in)
  double hotCacheFlightWaitSeconds{}; // in-flight same-key deduplication wait (opt-in)
  double hotCacheInsertSeconds{}; // hot-cache directory/LRU insert time (opt-in)
  double hotCacheEvictSeconds{}; // hot-cache eviction/replacement time (opt-in)
  double physicsPreparationSeconds{};
  double beamPreparationSeconds{};
  double influenceSeconds{}; // cumulative worker contribution + scaling time (excl. physics fetch)
  double workerSeconds{}; // cumulative worker job time across query scopes
  double candidateQuerySeconds{};
};

struct GaussianRayTable;

struct GatherSegmentCandidate {
  std::size_t rayIndex{};
  std::size_t leftPointIndex{};
  std::size_t rightPointIndex{};

  friend bool operator==(const GatherSegmentCandidate&,
                         const GatherSegmentCandidate&) = default;
};

class ArrayGatherEngine {
 public:
  explicit ArrayGatherEngine(GatherOptions options = {});

  // Each query uses the options captured at its start, including on workers.
  // Compatible changes retain projected prefixes. The current byte budget
  // bounds residency, and changes to projection mode or stride invalidate the
  // resident cache and prevent earlier preparations from repopulating it.
  void setOptions(GatherOptions options);
  [[nodiscard]] GatherOptions options() const;

  [[nodiscard]] GatherStatistics statistics() const;
  void resetStatistics() const;
  // Invalidates resident entries and any pending publication from earlier queries.
  void clearHotCache() const;

  // Geometry-only candidate enumeration.  Filtered mode uses a lazily
  // built per-source interval index, then exactly filters the indexed results
  // with the original half-open segment rule.  Turning rays and repeated
  // crossings therefore remain distinct candidates.  FullScan
  // returns every segment and leaves the same half-open test to the
  // contribution kernel.
  [[nodiscard]] std::vector<GatherSegmentCandidate> enumerateCandidateSegments(
      const FlatFanCache& cache,
      std::size_t sourceIndex,
      double targetRangeMeters,
      GatherCandidateMode mode = GatherCandidateMode::Filtered) const;

  // Evaluates broadband acoustic response at a single target point (r, z)
  // across all hydrophone array elements and requested frequencies
  [[nodiscard]] TrajectoryWaypointResponse evaluateTarget(
      const FlatFanCache& cache,
      const ReceiverArrayConfig& arrayConfig,
      const TargetPoint& target,
      const std::vector<double>& frequenciesHz) const;

  // Evaluates broadband acoustic response across full target trajectory, (element, frequency)-major with the rays of
  // each group swept once for all of its waypoints. workerCount 0 means the hardware concurrency.
  [[nodiscard]] TrajectoryFieldResult evaluateTrajectory(
      const FlatFanCache& cache,
      const ReceiverArrayConfig& arrayConfig,
      const TargetTrajectory& trajectory,
      const std::vector<double>& frequenciesHz,
      std::size_t workerCount = 1U) const;

  // Evaluates single element channel response at target point for one frequency
  [[nodiscard]] std::complex<double> evaluateSingleChannel(
      const FlatFanCache& cache,
      std::size_t sourceIndex,
      double targetRangeMeters,
      double targetDepthMeters,
      double frequencyHz,
      std::size_t frequencyIndex) const;

  // I/S have a real normalized intensity and no complex transfer function.
  // S uses the true target's source depth and sound speed and each geometric
  // center-ray receive angle, outside reusable projected physics. Requires a
  // flat pressure-release surface; source depth is relative to that surface.
  // Base-amplitude projection activity is retained before query weighting.
  [[nodiscard]] double evaluateSingleIntensity(
      const FlatFanCache& cache, std::size_t sourceIndex,
      double targetRangeMeters, double targetDepthMeters,
      double frequencyHz, std::size_t frequencyIndex) const;

  // Evaluates multipath arrivals for a single hydrophone element at target point
  [[nodiscard]] std::vector<TrajectoryArrival> evaluateElementArrivals(
      const FlatFanCache& cache,
      std::size_t sourceIndex,
      double targetRangeMeters,
      double targetDepthMeters,
      double frequencyHz,
      std::size_t frequencyIndex) const;

  // Evaluates multipath arrivals across all array elements and frequencies at one target point
  [[nodiscard]] TargetWaypointArrivals evaluateTargetArrivals(
      const FlatFanCache& cache,
      const ReceiverArrayConfig& arrayConfig,
      const TargetPoint& target,
      const std::vector<double>& frequenciesHz) const;

  // Evaluates multipath arrivals across the entire target trajectory (ARR mode); workerCount 0 means the hardware
  // concurrency.
  [[nodiscard]] TrajectoryArrivalsResult evaluateTrajectoryArrivals(
      const FlatFanCache& cache,
      const ReceiverArrayConfig& arrayConfig,
      const TargetTrajectory& trajectory,
      const std::vector<double>& frequenciesHz,
      std::size_t workerCount = 1U) const;

 private:
  friend struct detail::GatherTestAccess;
  enum class QueryEvent { OptionsCaptured, PreparingPrefix, HoldingPrefix };
  struct QueryObserver {
    void (*callback)(QueryEvent, void*){};
    void* context{};
  };
  static thread_local QueryObserver queryObserver_;
  [[nodiscard]] std::size_t joinedPreparationCount() const;
  [[nodiscard]] static std::size_t maxResidentLosslessWindowPoints() noexcept;
  struct QueryOptions;
  [[nodiscard]] QueryOptions captureOptions() const;
  struct CandidatePlan;
  struct CartesianArrivalFrame;
  struct ArrivalCell;
  struct RayProjectionSlot;
  struct HatGroupTarget;
  struct InfluenceTarget;
  struct SharedGeometryTables;
  [[nodiscard]] TrajectoryWaypointResponse evaluateTargetWithOptions(const QueryOptions& query,
      const FlatFanCache& cache, const ReceiverArrayConfig& arrayConfig, const TargetPoint& target,
      const std::vector<double>& frequenciesHz) const;
  [[nodiscard]] TargetWaypointArrivals evaluateTargetArrivalsWithOptions(const QueryOptions& query,
      const FlatFanCache& cache, const ReceiverArrayConfig& arrayConfig, const TargetPoint& target,
      const std::vector<double>& frequenciesHz) const;
  void evaluateInfluenceGroup(const QueryOptions& query,
      const FlatFanCache& cache, std::size_t sourceIndex, double frequencyHz,
      bool intensity, std::vector<InfluenceTarget>& targets,
      SharedGeometryTables* geometryTables = nullptr,
      std::size_t queryFrequencyCount = 1U) const;
  void evaluateGroupedTrajectory(const QueryOptions& query,
      const FlatFanCache& cache, const ReceiverArrayConfig& arrayConfig,
      const TargetTrajectory& trajectory, const std::vector<double>& frequenciesHz,
      std::size_t workers, TrajectoryFieldResult& result) const;
  void evaluateHatGroup(const QueryOptions& query,
      const FlatFanCache& cache, std::size_t sourceIndex, double frequencyHz,
      std::size_t frequencyIndex, std::vector<HatGroupTarget>& targets,
      std::size_t queryFrequencyCount = 1U) const;
  [[nodiscard]] CandidatePlan makeCandidatePlan(const QueryOptions& query, const FlatFanCache& cache,
      std::size_t sourceIndex, double range, double depth,
      std::optional<double> minFrequencyHz = std::nullopt,
      bool retainGaussianEnvelopes = false) const;
  [[nodiscard]] CandidatePlan makeZeroRangeArrivalPlan(const QueryOptions& query, const FlatFanCache& cache,
      std::size_t sourceIndex, double depth,
      std::optional<double> minFrequencyHz = std::nullopt,
      bool retainGaussianEnvelopes = false) const;
  [[nodiscard]] std::complex<double> evaluateSingleChannelWithPlan(
      const QueryOptions& query, const FlatFanCache& cache, std::size_t sourceIndex, double range,
      double depth, double frequency, std::size_t frequencyIndex,
      const CandidatePlan* plan, std::size_t queryFrequencyCount = 1U) const;
  [[nodiscard]] std::complex<double> evaluateInfluenceWithPlan(
      const QueryOptions& query, const FlatFanCache& cache, std::size_t sourceIndex, double range,
      double depth, double frequency, const CandidatePlan* plan,
      double* normalizedIntensity = nullptr, std::size_t queryFrequencyCount = 1U) const;
  [[nodiscard]] double evaluateSingleIntensityWithPlan(
      const QueryOptions& query, const FlatFanCache& cache, std::size_t sourceIndex, double range,
      double depth, double frequency, const CandidatePlan* plan,
      std::size_t queryFrequencyCount = 1U) const;
  [[nodiscard]] std::vector<TrajectoryArrival> evaluateElementArrivalsWithPlan(
      const QueryOptions& query, const FlatFanCache& cache, std::size_t sourceIndex, double range,
      double depth, double frequency, std::size_t frequencyIndex,
      const CandidatePlan* plan, std::size_t queryFrequencyCount = 1U) const;
  [[nodiscard]] bool cartesianArrivalsGroupable(const FlatFanCache& cache, const TargetTrajectory& trajectory,
      const std::vector<double>& frequenciesHz) const;
  [[nodiscard]] TrajectoryArrivalsResult evaluateGroupedTrajectoryArrivals(const QueryOptions& query, const FlatFanCache& cache,
      const ReceiverArrayConfig& arrayConfig, const TargetTrajectory& trajectory,
      const std::vector<double>& frequenciesHz, std::size_t workers) const;
  [[nodiscard]] bool hatRayCentredArrivalsGroupable(const FlatFanCache& cache, const TargetTrajectory& trajectory,
      const std::vector<double>& frequenciesHz, const std::vector<double>& ranges) const;
  [[nodiscard]] TrajectoryArrivalsResult evaluateGroupedHatRayCentredArrivals(const QueryOptions& query, const FlatFanCache& cache,
      const ReceiverArrayConfig& arrayConfig, const TargetTrajectory& trajectory,
      const std::vector<double>& frequenciesHz, std::size_t workers) const;
  struct RayCentredArrivalCell;
  void accumulateRayCentredHatArrivals(const QueryOptions& query,
      const FlatFanCache& cache, std::size_t element, double frequencyHz,
      std::vector<RayCentredArrivalCell>& cells, std::size_t& kernelInputPoints,
      SharedGeometryTables* geometryTables = nullptr,
      std::size_t queryFrequencyCount = 1U) const;
  template <bool IncludeZeroRange = false, typename Process>
  void forEachPlanBlock(const QueryOptions& query, const FlatFanCache& cache, const TargetTrajectory& trajectory,
      std::size_t elements, std::size_t frequencies, std::size_t workers, std::size_t maxBlockWaypoints,
      std::optional<double> minFrequencyHz, Process&& process) const;
  void appendCartesianArrivals(const CartesianArrivalFrame& frame, ArrivalCell& cell,
      std::span<const GatherSegmentCandidate> run, const GaussianRayTable* table,
      RayProjectionSlot& slot) const;
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace swift_ray::trajectory
