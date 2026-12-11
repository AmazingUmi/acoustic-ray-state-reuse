#include "swift_ray/core/numerics/equal_spacing.hpp"
#include "swift_ray/grid/reuse_range_parallel_solver.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <limits>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/frequency_projector.hpp"
#include "swift_ray/core/model/sound_speed_evaluator.hpp"
#include "fused_influence_adapters.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;
namespace {

using Clock = std::chrono::steady_clock;

[[nodiscard]] double elapsedSeconds(Clock::time_point begin,
                                    Clock::time_point end) {
  return std::chrono::duration<double>(end - begin).count();
}

enum class RangeScopeFailure {
  None,
  NotTransmissionLoss,
  UnsupportedBeamFamily,
  NotSingleSource,
  TooFewFrequencies,
  IrregularReceivers,
  TooFewReceiverRanges,
  UnequallySpacedReceiverRanges,
};

[[nodiscard]] RangeScopeFailure rangeScopeFailure(
    const SimulationCase& simulation) {
  if (!isTransmissionLossMode(simulation.runMode())) {
    return RangeScopeFailure::NotTransmissionLoss;
  }
  if (simulation.beamFamily() != BeamFamily::CervenyGaussian &&
      simulation.beamFamily() != BeamFamily::GeometricHat &&
      simulation.beamFamily() != BeamFamily::GeometricGaussian) {
    return RangeScopeFailure::UnsupportedBeamFamily;
  }
  if (simulation.sourceCount() != 1U) {
    return RangeScopeFailure::NotSingleSource;
  }
  if (simulation.frequencies().size() < 2U) {
    return RangeScopeFailure::TooFewFrequencies;
  }
  if (simulation.receivers().isIrregular()) {
    return RangeScopeFailure::IrregularReceivers;
  }
  const std::vector<double>& ranges = simulation.receivers().ranges();
  if (ranges.size() < 2U) {
    return RangeScopeFailure::TooFewReceiverRanges;
  }
  const double rangeDelta = ranges[1U] - ranges[0U];
  if (!isEquallySpaced(ranges, rangeDelta)) {
    return RangeScopeFailure::UnequallySpacedReceiverRanges;
  }
  return RangeScopeFailure::None;
}

// Solver-layer scope validation with a distinct message prefix from the CLI
// layer so the failing layer is identifiable.
void validateRangeScope(const SimulationCase& simulation) {
  switch (rangeScopeFailure(simulation)) {
    case RangeScopeFailure::None:
      return;
    case RangeScopeFailure::NotTransmissionLoss:
      throw ValidationError(
          "Range Reuse solver requires a transmission-loss run mode");
    case RangeScopeFailure::UnsupportedBeamFamily:
      throw ValidationError(
          "Range Reuse solver requires the Cerveny Gaussian, geometric "
          "hat, or geometric Gaussian beam family");
    case RangeScopeFailure::NotSingleSource:
      throw ValidationError("Range Reuse solver requires exactly one source");
    case RangeScopeFailure::TooFewFrequencies:
      throw ValidationError(
          "Range Reuse solver requires at least two frequencies");
    case RangeScopeFailure::IrregularReceivers:
      throw ValidationError(
          "Range Reuse solver requires a rectilinear receiver grid");
    case RangeScopeFailure::TooFewReceiverRanges:
      throw ValidationError(
          "Range Reuse solver requires at least two receiver ranges");
    case RangeScopeFailure::UnequallySpacedReceiverRanges:
      throw ValidationError(
          "Range Reuse solver requires equally spaced receiver ranges");
  }
}

void validateRangeSourceCache(const SimulationCase& simulation,
                              const RayPathCache& sourceCache,
                              std::size_t sourceIndex) {
  sourceCache.validateProjectionInputs(simulation, sourceIndex,
      simulation.frequencies().values(), "Range Reuse solver");
}

void validateRangeArrivalScope(const SimulationCase& simulation,
                               std::size_t sourceIndex) {
  if (simulation.runMode() != SimulationRunMode::Arrivals) {
    throw ValidationError(
        "fused arrival accumulation requires arrivals mode");
  }
  validateGridArrivalReceiverRanges(simulation.receivers());
  if (simulation.beamFamily() != BeamFamily::GeometricHat &&
      simulation.beamFamily() != BeamFamily::GeometricGaussian) {
    throw ValidationError(
        "fused arrival accumulation supports only geometric hat and "
        "geometric Gaussian beam families");
  }
  if (sourceIndex >= simulation.sourceCount()) {
    throw ValidationError("fused arrival source index is out of range");
  }
  if (simulation.frequencies().size() < 2U) {
    throw ValidationError(
        "fused arrival accumulation requires at least two frequencies");
  }
  if (simulation.receivers().isIrregular()) {
    throw ValidationError(
        "fused arrival accumulation requires a rectilinear receiver grid");
  }
  const std::vector<double>& ranges = simulation.receivers().ranges();
  if (ranges.size() < 2U) {
    throw ValidationError(
        "fused arrival accumulation requires at least two receiver ranges");
  }
  const double rangeDelta = ranges[1U] - ranges[0U];
  if (!isEquallySpaced(ranges, rangeDelta)) {
    throw ValidationError(
        "fused arrival accumulation requires equally spaced receiver "
        "ranges");
  }
}

// TL and ARR reject the same execution settings, before any tracing.
void validateRangeExecution(const ReuseRangeParallelExecutionSettings& settings) {
  if (settings.requestedRangeWorkers == 0U)
    throw ValidationError("Range Reuse requested range worker count must be positive");
  if (settings.projectionBudgetBytes == 0U)
    throw ValidationError("Range Reuse projection buffer budget must be positive");
  if (settings.arrivalWorkspacePipelineDepth == 0U)
    throw ValidationError("Range Reuse arrival workspace pipeline depth must be positive");
}

std::size_t checkedProjectionAdd(std::size_t left, std::size_t right) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    throw ValidationError("Range Reuse projection buffer size overflows size_t");
  }
  return left + right;
}

std::size_t checkedProjectionMultiply(std::size_t left, std::size_t right) {
  if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
    throw ValidationError("Range Reuse projection buffer size overflows size_t");
  }
  return left * right;
}

[[noreturn]] void insufficientProjectionBudget(std::size_t budget,
                                              std::size_t minimum) {
  std::ostringstream message;
  message << std::setprecision(17)
          << "Range Reuse projection buffer cannot fit one frequency: budget "
          << budget << " bytes, requires at least " << minimum << " bytes ("
          << static_cast<double>(minimum) / 1073741824.0
          << " GiB); increase --range-projection-budget-gib";
  throw ValidationError(message.str());
}

// Multi-worker Range Reuse streams fixed 8-ray blocks through reusable
// projection slots so projected lanes stay L3-cache-resident (avoiding DRAM
// write-allocate saturation on high-frequency broadband runs), while keeping
// projectionBytesPerFrequency / frequency batch boundaries strictly invariant
// across all multi-worker counts (W >= 2).
constexpr std::size_t kMultiWorkerRayBlockSize = 8U;

// L3-friendly cap on the shared ray-block projection buffer (8 MiB fits inside
// typical 16 MiB+ shared L3 caches alongside workspaces) and conservative
// per-batch output workspace guards so broadband (F = 64..128) runs stay
// L3-resident without OOM-prone batches.
constexpr std::size_t kTargetBatchProjectionBytes = 8ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxBatchTlWorkspaceBytes = 256ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxBatchArrivalWorkspaceBytes = 128ULL * 1024ULL * 1024ULL;

[[nodiscard]] std::size_t plannedRayBlockSize(std::size_t rayCount,
                                              std::size_t workerCount) noexcept {
  if (rayCount == 0U) return 0U;
  if (workerCount <= 1U) return std::min(rayCount, std::size_t{1U});
  return std::min(rayCount, kMultiWorkerRayBlockSize);
}

[[nodiscard]] std::size_t maxWorkspaceBatchFrequencies(
    const ReceiverGrid& receivers, bool arrivals,
    std::size_t arrivalPipelineDepth = 1U) {
  const std::size_t cells = checkedProjectionMultiply(
      receivers.rangeCount(), receivers.receiversPerRange());
  if (cells == 0U) return std::numeric_limits<std::size_t>::max();
  if (!arrivals) {
    const std::size_t perFreq =
        checkedProjectionMultiply(cells, sizeof(std::complex<double>));
    return std::max<std::size_t>(1U, kMaxBatchTlWorkspaceBytes / std::max<std::size_t>(1U, perFreq));
  }
  const auto plan = swift_ray::core::planArrivalCapacity(cells);
  const std::size_t headerBytes =
      checkedProjectionMultiply(cells, sizeof(std::vector<swift_ray::core::Arrival>));
  const std::size_t typicalPerCell = std::min<std::size_t>(plan.arrivalsPerCell, 32U);
  const std::size_t estimatedSlots =
      std::min(plan.logicalSlotCount, checkedProjectionMultiply(cells, typicalPerCell));
  const std::size_t payloadBytes =
      checkedProjectionMultiply(estimatedSlots, sizeof(swift_ray::core::Arrival));
  const std::size_t perFreq = checkedProjectionAdd(headerBytes, payloadBytes);
  const std::size_t workspaceBudget = std::max<std::size_t>(
      1U, kMaxBatchArrivalWorkspaceBytes / std::max<std::size_t>(1U, arrivalPipelineDepth));
  return std::max<std::size_t>(
      1U, workspaceBudget / std::max<std::size_t>(1U, perFreq));
}

// The geometry gives a conservative bound for lane admission, so the
// minimum budget and frequency batch boundaries do not depend on activity or
// on worker scheduling. A lane stores only the points its projection needs.
class RangeProjectionBuffer {
 public:
  RangeProjectionBuffer(const RayPathCache& cache, std::size_t frequencies,
                        std::size_t budget, std::size_t workerCount,
                        std::size_t maxBatchFrequencies = std::numeric_limits<std::size_t>::max())
      : budget_(budget),
        rayBlockSize_(plannedRayBlockSize(cache.size(), workerCount)),
        slotMaxPoints_(rayBlockSize_, 0U) {
    for (std::size_t ray = 0U; ray < cache.size(); ++ray) {
      const std::size_t slot = ray % rayBlockSize_;
      slotMaxPoints_[slot] = std::max(slotMaxPoints_[slot], cache.at(ray).points.size());
    }
    const std::size_t descriptorBytes =
        checkedProjectionMultiply(rayBlockSize_, sizeof(RayFrequencyState));
    std::size_t pointBytes = 0U;
    for (const std::size_t pts : slotMaxPoints_) {
      pointBytes = checkedProjectionAdd(
          pointBytes, checkedProjectionMultiply(pts, sizeof(RayFrequencyPoint)));
    }
    bytesPerFrequency_ = checkedProjectionAdd(descriptorBytes, pointBytes);
    if (bytesPerFrequency_ > budget) {
      insufficientProjectionBudget(budget, bytesPerFrequency_);
    }
    const std::size_t budgetCap = bytesPerFrequency_ == 0U
        ? frequencies
        : std::min(frequencies, budget / bytesPerFrequency_);
    const std::size_t cacheCap = bytesPerFrequency_ == 0U
        ? frequencies
        : std::max<std::size_t>(1U, kTargetBatchProjectionBytes / bytesPerFrequency_);
    const std::size_t workspaceCap = std::max<std::size_t>(1U, maxBatchFrequencies);
    stride_ = std::min({frequencies, budgetCap, cacheCap, workspaceCap});
    stateCount_ = checkedProjectionMultiply(rayBlockSize_, stride_);
    allocatedBytes_ = checkedProjectionMultiply(stateCount_, sizeof(RayFrequencyState));
    states_ = std::make_unique<RayFrequencyState[]>(stateCount_);
  }

  std::span<RayFrequencyState> writableSlot(std::size_t slot, std::size_t count) {
    return {states_.get() + slot * stride_, count};
  }
  std::span<const RayFrequencyState> slot(std::size_t slot,
                                          std::size_t count) const {
    return {states_.get() + slot * stride_, count};
  }

  // Owned capacities are monotone across rays and batches. Count all slots,
  // including unused lanes in the final batch, after the last writer joins.
  void updateCapacity() {
    auto bytes = checkedProjectionMultiply(stateCount_, sizeof(RayFrequencyState));
    for (std::size_t i = 0U; i < stateCount_; ++i) {
      bytes = checkedProjectionAdd(bytes, checkedProjectionMultiply(
          states_[i].points.capacity(), sizeof(RayFrequencyPoint)));
    }
    if (bytes > budget_) {
      throw ValidationError(
          "Range Reuse projection vector capacity exceeds the shared budget; "
          "increase --range-projection-budget-gib");
    }
    allocatedBytes_ = bytes;
  }

  std::size_t rayBlockSize() const { return rayBlockSize_; }
  std::span<const std::size_t> slotMaxPoints() const { return slotMaxPoints_; }
  std::size_t batchCapacity() const { return stride_; }
  std::size_t allocatedBytes() const { return allocatedBytes_; }
  // Future batches can grow any unused projection capacity up to its planned
  // bound. Each batch shares the same allowance for optional beam preparation.
  std::size_t remainingBudget() const { return budget_ - bytesPerFrequency_ * stride_; }
  std::size_t bytesPerFrequency() const { return bytesPerFrequency_; }
  bool rayGeometryValidatedLossless() const noexcept { return rayGeometryValidatedLossless_; }
  bool rayGeometryValidatedLossy() const noexcept { return rayGeometryValidatedLossy_; }
  void markRayGeometryValidated(bool lossless, bool lossy) noexcept {
    rayGeometryValidatedLossless_ = rayGeometryValidatedLossless_ || lossless;
    rayGeometryValidatedLossy_ = rayGeometryValidatedLossy_ || lossy;
  }

 private:
  std::size_t budget_{};
  std::size_t rayBlockSize_{};
  std::vector<std::size_t> slotMaxPoints_;
  std::unique_ptr<RayFrequencyState[]> states_;
  std::size_t stride_{};
  std::size_t stateCount_{};
  std::size_t allocatedBytes_{};
  std::size_t bytesPerFrequency_{};
  bool rayGeometryValidatedLossless_{false};
  bool rayGeometryValidatedLossy_{false};
};

// Calibrated on the Munk fan: with 4 the per-worker influence times of the hat and
// Gaussian kernels agree within ~10% (Gaussian's window is ~4 sigma, hat's 1).
constexpr double kBeamWidthWeight = 4.0;

// Boundaries [0, ..., rangeCount] of `blockCount` contiguous receiver-range blocks of
// roughly equal influence cost. The work of a range column is the number of ray
// segments that cross it, each weighted by the depth rows its vertical extent
// reaches; far ranges are crossed by many more (and steeper, after bounces) segments
// than near ones, so equal-count blocks leave the last worker with most of the work.
// Each block is still walked by one worker over every ray in ray order, so every
// receiver cell keeps its summation order and the result does not depend on where the
// boundaries fall; only the load balance does.
std::vector<std::size_t> balancedRangeBlocks(const RayPathCache& cache,
                                             const ReceiverGrid& receivers,
                                             double launchAngleStep,
                                             std::size_t blockCount,
                                             bool uniformDepthWork) {
  const std::size_t rangeCount = receivers.rangeCount();
  std::vector<std::size_t> bounds(blockCount + 1U, rangeCount);
  bounds.front() = 0U;
  if (blockCount <= 1U) return bounds;
  const std::vector<double>& ranges = receivers.ranges();
  const std::vector<double>& depths = receivers.depths();
  const double depthStep = (!receivers.isIrregular() && depths.size() > 1U)
      ? (depths.back() - depths.front()) / static_cast<double>(depths.size() - 1U)
      : 0.0;
  const double inverseDepthStep = depthStep > 0.0 ? 1.0 / depthStep : 0.0;
  std::vector<double> delta(rangeCount + 1U, 0.0);
  for (std::size_t ray = 0U; ray < cache.size(); ++ray) {
    const auto& points = cache.at(ray).points;
    if (points.empty()) continue;
    const double inverseQ0 = launchAngleStep / points.front().soundSpeed;
    for (std::size_t i = 1U; i < points.size(); ++i) {
      const Vec2 left = points[i - 1U].position;
      const Vec2 right = points[i].position;
      const double low = std::min(left.range, right.range);
      const double high = std::max(left.range, right.range);
      const auto first = std::lower_bound(ranges.begin(), ranges.end(), low);
      const auto last = std::lower_bound(first, ranges.end(), high);
      if (first == last) continue;
      // Cartesian Cerveny prunes depths using frequency-dependent Cerveny beam
      // windows rather than geometric |q|/q0 widths, so every range crossing
      // carries unit column weight in geometry-only range partitioning;
      // geometric Hat/Gaussian scale with vertical beam extent.
      double weight = 1.0;
      if (!uniformDepthWork) {
        const double beamWidth = 0.5 * (std::abs(points[i - 1U].dynamicQ[0U]) +
                                        std::abs(points[i].dynamicQ[0U])) * inverseQ0;
        weight += (std::abs(right.depth - left.depth) +
                   2.0 * kBeamWidthWeight * beamWidth) * inverseDepthStep;
      }
      delta[static_cast<std::size_t>(first - ranges.begin())] += weight;
      delta[static_cast<std::size_t>(last - ranges.begin())] -= weight;
    }
  }
  std::vector<double> cumulative(rangeCount + 1U, 0.0);  // work of ranges [0, j)
  double running = 0.0;
  for (std::size_t j = 0U; j < rangeCount; ++j) {
    running += delta[j];
    cumulative[j + 1U] = cumulative[j] + running;
  }
  const double total = cumulative[rangeCount];
  for (std::size_t block = 1U; block < blockCount; ++block) {
    std::size_t boundary = static_cast<std::size_t>(
        std::lower_bound(cumulative.begin(), cumulative.end(),
                         total * static_cast<double>(block) / static_cast<double>(blockCount)) -
        cumulative.begin());
    if (!(total > 0.0)) boundary = rangeCount * block / blockCount;
    // Every block keeps at least one range.
    boundary = std::max(boundary, bounds[block - 1U] + 1U);
    boundary = std::min(boundary, rangeCount - (blockCount - block));
    bounds[block] = boundary;
  }
  return bounds;
}

struct ReceiverPartitionPlan {
  bool splitByDepth{};
  std::size_t effectiveWorkers{};
  std::vector<std::size_t> boundaries;

  [[nodiscard]] std::size_t workerCount() const noexcept {
    return effectiveWorkers;
  }
  [[nodiscard]] std::size_t tileCount() const noexcept {
    return boundaries.size() - 1U;
  }
};

template <typename Adapter>
[[nodiscard]] bool adapterSplitsByDepth(const SimulationCase& simulation) {
  if constexpr (requires { Adapter::splitsByDepth(simulation); }) {
    static_assert(requires(typename Adapter::Kernel& kernel) {
      Adapter::setDepthRows(kernel, std::size_t{}, std::size_t{});
    });
    return Adapter::splitsByDepth(simulation);
  }
  return false;
}

template <typename Adapter>
[[nodiscard]] std::size_t effectiveRangeWorkerCount(
    const SimulationCase& simulation, std::size_t requestedWorkers) {
  const auto& receivers = simulation.receivers();
  return std::min(requestedWorkers,
                  adapterSplitsByDepth<Adapter>(simulation)
                      ? receivers.depthCount()
                      : receivers.rangeCount());
}

// TL and ARR assign the same disjoint receiver cells to workers. The split
// changes only ownership: every cell still sees rays and segments in order.
// Dynamic Phase-2 tile oversubscription (1..kDynamicTilesPerWorker) is
// governed uniformly across all adapters by the structural cost gate in
// planDynamicTileFactor (receiver-cell x frequency work vs ray-block re-walk
// and preparation cost).
template <typename Adapter>
ReceiverPartitionPlan planReceiverPartitions(const SimulationCase& simulation,
                                             const RayPathCache& cache,
                                             std::size_t workerCount,
                                             std::size_t batchFrequencyCount,
                                             bool arrivals,
                                             bool shareBeamPreparation) {
  ReceiverPartitionPlan plan;
  plan.splitByDepth = adapterSplitsByDepth<Adapter>(simulation);
  const auto& receivers = simulation.receivers();
  plan.effectiveWorkers = workerCount;
  std::size_t totalRayPoints = 0U;
  for (std::size_t ray = 0U; ray < cache.size(); ++ray) {
    totalRayPoints += cache.at(ray).points.size();
  }
  bool repeatsRayPreparationPerTile = false;
  if constexpr (requires { typename Adapter::SharedPreparation; }) {
    if (!shareBeamPreparation && workerCount > 1U && Adapter::sharesPreparation(simulation)) {
      const std::size_t bytesPerPoint =
          Adapter::sharedBytesPerPoint(batchFrequencyCount, arrivals);
      const std::size_t perRayFixed =
          sizeof(typename Adapter::SharedPreparation) +
          batchFrequencyCount * Adapter::sharedBytesPerFrequency;
      const std::size_t blockSize = plannedRayBlockSize(cache.size(), workerCount);
      const double avgPoints = cache.size() > 0U
          ? static_cast<double>(totalRayPoints) / static_cast<double>(cache.size())
          : 0.0;
      const double estimatedBlockBytes =
          static_cast<double>(blockSize) *
          (static_cast<double>(perRayFixed) + avgPoints * static_cast<double>(bytesPerPoint));
      repeatsRayPreparationPerTile =
          estimatedBlockBytes > static_cast<double>(kDynamicBlockPrepByteLimit);
    }
  }
  const std::size_t tileFactor = planDynamicTileFactor(ReceiverPartitionCostInputs{
      .splitByDepth = plan.splitByDepth,
      .rangeCount = receivers.rangeCount(),
      .depthCount = receivers.depthCount(),
      .workerCount = workerCount,
      .batchFrequencyCount = batchFrequencyCount,
      .rayCount = cache.size(),
      .totalRayPoints = totalRayPoints,
      .repeatsRayPreparationPerTile = repeatsRayPreparationPerTile,
  });
  if (plan.splitByDepth) {
    const auto depthCount = receivers.depthCount();
    const std::size_t tileCount = std::min(depthCount, workerCount * tileFactor);
    plan.boundaries.resize(tileCount + 1U);
    for (std::size_t block = 0U; block <= tileCount; ++block)
      plan.boundaries[block] = depthCount * block / tileCount;
  } else {
    bool uniformDepthWork = false;
    if constexpr (requires { Adapter::uniformDepthWorkPerRange; }) {
      uniformDepthWork = Adapter::uniformDepthWorkPerRange;
    }
    const std::size_t tileCount = std::min(receivers.rangeCount(), workerCount * tileFactor);
    plan.boundaries = balancedRangeBlocks(cache, simulation.receivers(),
        simulation.launchFanPlan().launchAngleStep, tileCount, uniformDepthWork);
  }
  return plan;
}

template <typename Adapter>
std::pair<std::size_t, std::size_t> configureReceiverPartition(
    typename Adapter::Kernel& kernel, const ReceiverPartitionPlan& plan,
    std::size_t worker, std::size_t rangeCount) {
  if (plan.splitByDepth) {
    if constexpr (requires { Adapter::setDepthRows(kernel, std::size_t{}, std::size_t{}); })
      Adapter::setDepthRows(kernel, plan.boundaries[worker], plan.boundaries[worker + 1U]);
    return {0U, rangeCount};
  }
  return {plan.boundaries[worker], plan.boundaries[worker + 1U]};
}

// Reusable exception-safe phase barrier for persistent ray-block workers.
// Calling fail() wakes all current and future waiters so worker exceptions
// unwind cleanly without deadlocking remaining participants.
class PhaseBarrier {
 public:
  explicit PhaseBarrier(std::size_t participantCount)
      : total_(participantCount) {}

  [[nodiscard]] bool arriveAndWait() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (failed_) return false;
    const std::size_t myEpoch = epoch_;
    if (++waiting_ == total_) {
      waiting_ = 0U;
      ++epoch_;
      lock.unlock();
      cv_.notify_all();
      return true;
    }
    cv_.wait(lock, [&] { return failed_ || epoch_ != myEpoch; });
    return !failed_;
  }

  void fail() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      failed_ = true;
    }
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  std::size_t total_{};
  std::size_t waiting_{};
  std::size_t epoch_{};
  bool failed_{false};
};

// Prepared SSPs are immutable. Each worker owns the recurrence state and
// output lanes of the ray it is projecting.
class RangeBatchProjector {
 public:
  RangeBatchProjector(const SimulationCase& simulation, const Source& source,
                      double sourceSoundSpeed, std::span<const double> frequencies,
                      bool validatedLossless, bool validatedLossy)
      : projector_(simulation.environment()),
        beamPattern_(simulation.sourceBeamPattern()),
        source_(source),
        sourceSoundSpeed_(sourceSoundSpeed),
        useLloydMirror_(usesLloydMirror(simulation.runMode())) {
    prepared_.reserve(frequencies.size());
    for (const double frequency : frequencies) {
      auto prep = projector_.prepare(frequency);
      if (prep->lossless) {
        if (losslessRef_ == nullptr) losslessRef_ = prep.get();
        anyLossless_ = true;
      } else {
        anyLossy_ = true;
      }
      prepared_.push_back(std::move(prep));
    }
    rayGeometryPrevalidated_ =
        (!anyLossless_ || validatedLossless) && (!anyLossy_ || validatedLossy);
  }

  [[nodiscard]] std::size_t preparationCount() const {
    return projector_.preparationStatistics().missCount;
  }
  [[nodiscard]] bool anyLossless() const noexcept { return anyLossless_; }
  [[nodiscard]] bool anyLossy() const noexcept { return anyLossy_; }

  void projectRay(const RayPath& path, std::span<RayFrequencyState> states) const {
    if (states.empty()) return;
    const RayGeometryView geometry(path);
    const double baseAmplitude =
        source_.amplitude * beamPattern_.amplitudeForLaunchAngle(path.launchAngle);
    const auto laneAmplitude = [&](std::size_t lane) {
      const double amplitude = useLloydMirror_
          ? semiCoherentProjectedSourceAmplitude(
                baseAmplitude, prepared_[lane]->evaluator.frequency(),
                sourceSoundSpeed_, source_.depth, path.launchAngle)
          : baseAmplitude;
      if (!std::isfinite(amplitude) || amplitude < 0.0) {
        throw ValidationError("source beam pattern produced an invalid projected amplitude");
      }
      return amplitude;
    };

    // Validate lane 0 amplitude and ray geometry/quadrature/travel times ONCE
    // per ray across batches instead of repeating up to 128x across frequencies.
    const double amp0 = laneAmplitude(0U);
    if (!rayGeometryPrevalidated_) {
      projector_.validateSparseRayGeometry(geometry, amp0, anyLossless_, anyLossy_);
    }

    thread_local std::vector<SoundSpeedSample> waterSamples;
    if (anyLossless_) {
      // Validate source position against the lossless SSP once per ray, and
      // evaluate frequency-independent reflection water samples once for all
      // lossless frequency lanes. RangeBatchProjector is internal to
      // ReuseRangeParallelSolver and consumes only rays traced in this same
      // environment, so every traced boundary reflection (even beyond an
      // individual lane's early inactivation) lies on a valid SSP boundary.
      const SoundSpeedSample sourceSample =
          losslessRef_->evaluator.evaluate(path.points.front().position, 0U);
      std::size_t seg = sourceSample.segmentIndex;
      waterSamples.clear();
      waterSamples.reserve(path.events.size());
      for (const ReflectionEvent& event : path.events) {
        const SoundSpeedSample sample =
            projector_.reflectionWaterSample(losslessRef_->evaluator, event, seg);
        seg = sample.segmentIndex;
        waterSamples.push_back(sample);
      }
    }

    const std::size_t pointCount = path.points.size();
    for (std::size_t lane = 0U; lane < states.size(); ++lane) {
      const auto& prepared = *prepared_[lane];
      const double amplitude = lane == 0U ? amp0 : laneAmplitude(lane);
      if (prepared.lossless) {
        states[lane].frequency = prepared.evaluator.frequency();
        states[lane].influenceGeometryPointCount = pointCount;
        static_cast<void>(projector_.projectRayLossless(
            geometry, prepared, amplitude, waterSamples, {}, &states[lane].points, {},
            /*geometryPrevalidated=*/true));
      } else {
        ProjectionPrefix prefix;
        prefix.state = std::move(states[lane]);
        prefix.state.points.clear();
        projector_.resumeInfluence(geometry, prepared, amplitude, pointCount, prefix,
                                   /*geometryPrevalidated=*/true);
        states[lane] = std::move(prefix.state);
      }
    }
  }

 private:
  const FrequencyProjector projector_;
  const SourceBeamPattern& beamPattern_;
  const Source& source_;
  const double sourceSoundSpeed_;
  const bool useLloydMirror_;
  bool anyLossless_{false};
  bool anyLossy_{false};
  bool rayGeometryPrevalidated_{false};
  const FrequencySspPrepared* losslessRef_{nullptr};
  std::vector<std::shared_ptr<const FrequencySspPrepared>> prepared_;
};

template <typename Statistics>
void recordProjectionBuffer(const RangeProjectionBuffer& buffer, std::size_t budget,
                            Statistics& statistics) {
  statistics.projectionBudgetBytes = budget;
  statistics.projectionBufferPeakBytes = buffer.allocatedBytes();
  statistics.projectionBytesPerFrequency = buffer.bytesPerFrequency();
  statistics.projectionBatchFrequencyCapacity = buffer.batchCapacity();
}

// One worker walks rays in their original order. Each ray's frequency lanes
// are projected once, consumed together by the fused kernel, and then reused.
template <typename Adapter, typename Sink>
std::size_t accumulateStreamingRays(
    const SimulationCase& simulation, const RayPathCache& cache,
    const RangeBatchProjector& projector, const typename Adapter::PerRayContext& context,
    std::span<const double> batch, RangeProjectionBuffer& buffer,
    typename Sink::Workspace& workspace, CartesianCervenySettings settings,
    SingleFrequencyTimings& timings, std::span<ArrivalAccumulationStatistics> arrivalStatistics) {
  const auto kernelBegin = Clock::now();
  const auto kernel = Adapter::makeKernel(simulation, settings);
  typename Adapter::PerRayScratch scratch;
  Adapter::prepareScratch(scratch, batch.size());
  timings.rangeKernelSetupSeconds += elapsedSeconds(kernelBegin, Clock::now());
  Adapter::setRayPrevalidated(scratch, true);
  for (std::size_t ray = 0U; ray < cache.size(); ++ray) {
    const auto projectBegin = Clock::now();
    const RayPath& path = cache.at(ray);
    projector.projectRay(path, buffer.writableSlot(0U, batch.size()));
    const auto projectEnd = Clock::now();
    const auto readable = buffer.slot(0U, batch.size());
    Adapter::validateProjectedRay(kernel, context, scratch, path, batch, readable);
    static_cast<void>(Sink::template accumulate<Adapter>(
        kernel, scratch, workspace, batch, path, readable,
        0U, simulation.receivers().rangeCount(),
        settings.collectStatistics ? &timings.influenceStatistics : nullptr,
        arrivalStatistics));
    timings.projectSeconds += elapsedSeconds(projectBegin, projectEnd);
    timings.influenceSeconds += elapsedSeconds(projectEnd, Clock::now());
  }
  return checkedProjectionMultiply(cache.size(), batch.size());
}

// Cap retained immutable preparation even when the projection budget has a
// large surplus. Slots outside this prefix reuse each worker's private scratch.
constexpr std::size_t kSharedBeamByteLimit = 32U * 1024U * 1024U;

template <typename Adapter, bool HasShared = requires { typename Adapter::SharedPreparation; }>
struct SharedBlockBeamStorage {
  std::size_t plannedSlots{};
  std::size_t longestPlannedPoints{};
};

template <typename Adapter>
struct SharedBlockBeamStorage<Adapter, true> {
  using Preparation = typename Adapter::SharedPreparation;
  std::unique_ptr<Preparation[]> preparations;
  std::vector<std::size_t> slotPayloadBudgets;
  std::vector<std::uint8_t> slotReady;
  std::size_t plannedSlots{};
  std::size_t longestPlannedPoints{};
  std::size_t budget{};
};

template <typename Adapter>
SharedBlockBeamStorage<Adapter> makeSharedBlockBeamStorage(
    const SimulationCase& simulation, const RangeProjectionBuffer& buffer,
    std::size_t frequencyCount, std::size_t workerCount, bool arrivals,
    std::size_t byteLimit) {
  SharedBlockBeamStorage<Adapter> storage;
  if constexpr (requires { typename Adapter::SharedPreparation; }) {
    using Preparation = typename Adapter::SharedPreparation;
    const std::size_t budget = std::min(byteLimit, buffer.remainingBudget());
    if (budget == 0U || !Adapter::sharesPreparation(simulation)) {
      return storage;
    }
    const auto bytesPerPoint = Adapter::sharedBytesPerPoint(frequencyCount, arrivals);
    const auto perSlotFixed = checkedProjectionMultiply(
        frequencyCount, Adapter::sharedBytesPerFrequency);
    const auto slotMaxPoints = buffer.slotMaxPoints();

    std::size_t plannedSlots = 0U;
    std::size_t plannedBytes = 0U;
    std::size_t longestPoints = 0U;
    std::vector<std::size_t> payloadBudgets;
    payloadBudgets.reserve(slotMaxPoints.size());

    for (const std::size_t maxPoints : slotMaxPoints) {
      const auto pointBytes = checkedProjectionMultiply(maxPoints, bytesPerPoint);
      const auto slotPayload = checkedProjectionAdd(perSlotFixed, pointBytes);
      const auto slotTotal = checkedProjectionAdd(sizeof(Preparation), slotPayload);
      const auto nextBytes = checkedProjectionAdd(plannedBytes, slotTotal);
      const auto nextLongest = std::max(longestPoints, maxPoints);
      const auto scratchPerWorker = Adapter::sharedScratchEstimate(frequencyCount, nextLongest);
      // Dynamic Phase-1 claiming allows any worker to prepare a shared slot.
      const auto totalScratch = checkedProjectionMultiply(workerCount, scratchPerWorker);
      if (nextBytes > budget || totalScratch > budget - nextBytes) break;
      plannedBytes = nextBytes;
      longestPoints = nextLongest;
      payloadBudgets.push_back(slotPayload);
      ++plannedSlots;
    }
    if (plannedSlots == 0U) return storage;

    storage.preparations = std::make_unique<Preparation[]>(plannedSlots);
    storage.slotPayloadBudgets = std::move(payloadBudgets);
    storage.slotReady.assign(plannedSlots, 0U);
    storage.plannedSlots = plannedSlots;
    storage.longestPlannedPoints = longestPoints;
    storage.budget = budget;
  }
  return storage;
}

// One frequency batch of one source into `workspace`, shared by TL streaming,
// the raw TL seams and ARR. One worker streams single rays
// (accumulateStreamingRays); several persistent workers stream fixed-width ray
// blocks through `buffer`: in Phase 1 each worker projects and validates (or
// prepares shared beam state for) its disjoint slots of the block, then after a
// barrier every worker walks the block in exact ascending ray order over its
// own disjoint receiver cells (range blocks, or depth rows for ray-centered
// traversals). Returns the projected ray-frequency pairs.
template <typename Adapter, typename Sink>
std::size_t accumulateRangeBatch(
    const SimulationCase& simulation, const RayPathCache& cache,
    const Source& source, const typename Adapter::PerRayContext& context,
    std::span<const double> batch, RangeProjectionBuffer& buffer,
    typename Sink::Workspace& workspace, const ReceiverPartitionPlan& partitions,
    std::size_t workerCount, CartesianCervenySettings settings,
    SingleFrequencyTimings& timings,
    std::span<ArrivalAccumulationStatistics> frequencyStatistics,
    bool shareBeamPreparation) {
  const std::size_t rangeCount = simulation.receivers().rangeCount();
  const std::size_t count = batch.size();
  const auto projectBegin = Clock::now();
  const RangeBatchProjector projector(simulation, source, context.sourceSoundSpeed, batch,
                                      buffer.rayGeometryValidatedLossless(),
                                      buffer.rayGeometryValidatedLossy());
  const double prepareSeconds = elapsedSeconds(projectBegin, Clock::now());
  timings.preparedSspSeconds += prepareSeconds;
  timings.preparedSspCount += projector.preparationCount();
  if (workerCount == 1U) {
    timings.projectSeconds += prepareSeconds;
    const auto streamedPairs = accumulateStreamingRays<Adapter, Sink>(
        simulation, cache, projector, context, batch, buffer, workspace,
        settings, timings, frequencyStatistics);
    buffer.markRayGeometryValidated(projector.anyLossless(), projector.anyLossy());
    buffer.updateCapacity();
    return streamedPairs;
  }

  const std::size_t pairs = checkedProjectionMultiply(cache.size(), count);
  timings.projectSeconds += prepareSeconds;
  if (cache.size() == 0U) {
    buffer.updateCapacity();
    return pairs;
  }

  constexpr bool kHasSharedPrep = requires { typename Adapter::SharedPreparation; };
  const std::size_t blockSize = buffer.rayBlockSize();
  const bool arrivals = simulation.runMode() == SimulationRunMode::Arrivals;
  const std::size_t tileCount = partitions.tileCount();
  const bool dynamicTiles = tileCount > workerCount;
  // When dynamic Phase-2 tiling is active without explicit shareBeamPreparation,
  // build a single shared read-only block preparation pool (<= 4 MiB, bounded by
  // buffer.remainingBudget()) in Phase 1 instead of duplicating SharedPreparation
  // across every worker. Public shareBeamPreparation counters remain gated on
  // `shareBeamPreparation`.
  const std::size_t sharedBeamLimit =
      shareBeamPreparation ? kSharedBeamByteLimit
                           : (dynamicTiles ? kDynamicBlockPrepByteLimit : 0U);
  auto sharedBeam = makeSharedBlockBeamStorage<Adapter>(
      simulation, buffer, count, workerCount, arrivals, sharedBeamLimit);

  std::vector<CartesianCervenyStatistics> workerStatistics(workerCount);
  std::vector<std::vector<ArrivalAccumulationStatistics>> workerArrivals(
      workerCount, std::vector<ArrivalAccumulationStatistics>(frequencyStatistics.size()));
  std::vector<double> kernelSetupSeconds(workerCount, 0.0);
  std::vector<std::size_t> workerPreparedBeamRays(workerCount, 0U);
  std::vector<std::size_t> workerSharedScratchBytes(workerCount, 0U);
  std::vector<double> workerSharedPrepSeconds(workerCount, 0.0);
  double blockPhase1Seconds = 0.0;
  double blockPhase2Seconds = 0.0;

  std::vector<std::exception_ptr> errors(workerCount);
  PhaseBarrier barrier(workerCount);
  std::atomic<std::size_t> blockNextRay{0U};
  std::atomic<std::size_t> blockNextTile{0U};

  const auto workerBody = [&](std::size_t worker) {
    const auto kernelBegin = Clock::now();
    typename Adapter::Kernel kernel = Adapter::makeKernel(simulation, settings);
    typename Adapter::PerRayScratch scratch;
    Adapter::prepareScratch(scratch, count);
    WorkerBlockRayPreparer<Adapter> workerPrep;
    if (dynamicTiles) {
      workerPrep.initialize(blockSize, count);
    }
    if constexpr (kHasSharedPrep) {
      if (sharedBeam.plannedSlots > 0U) {
        Adapter::prepareSharedScratch(scratch, count, sharedBeam.longestPlannedPoints);
        if (shareBeamPreparation) {
          workerSharedScratchBytes[worker] = Adapter::sharedScratchBytes(scratch);
        }
      }
    }
    const auto [staticBegin, staticEnd] =
        dynamicTiles
            ? std::pair<std::size_t, std::size_t>{0U, rangeCount}
            : configureReceiverPartition<Adapter>(kernel, partitions, worker, rangeCount);
    kernelSetupSeconds[worker] = elapsedSeconds(kernelBegin, Clock::now());
    if (!barrier.arriveAndWait()) return;

    for (std::size_t blockBegin = 0U; blockBegin < cache.size(); blockBegin += blockSize) {
      const std::size_t blockCount = std::min(blockSize, cache.size() - blockBegin);
      const auto phase1Begin = worker == 0U ? Clock::now() : Clock::time_point{};
      if (dynamicTiles && worker == 0U) {
        blockNextTile.store(0U, std::memory_order_relaxed);
      }

      for (std::size_t local = blockNextRay.fetch_add(1U, std::memory_order_relaxed);
           local < blockCount;
           local = blockNextRay.fetch_add(1U, std::memory_order_relaxed)) {
        const RayPath& path = cache.at(blockBegin + local);
        projector.projectRay(path, buffer.writableSlot(local, count));
        const auto readable = buffer.slot(local, count);
        bool preparedShared = false;
        if constexpr (kHasSharedPrep) {
          if (local < sharedBeam.plannedSlots) {
            const auto prepBegin = shareBeamPreparation ? Clock::now() : Clock::time_point{};
            auto& prep = sharedBeam.preparations[local];
            Adapter::prepareSharedRay(kernel, context, scratch, path, batch,
                                      readable, arrivals, prep, true);
            if (Adapter::sharedPreparationBytes(prep) > sharedBeam.slotPayloadBudgets[local]) {
              prep = typename Adapter::SharedPreparation{};
              sharedBeam.slotReady[local] = 0U;
            } else {
              sharedBeam.slotReady[local] = 1U;
              if (shareBeamPreparation) {
                ++workerPreparedBeamRays[worker];
              }
            }
            if (shareBeamPreparation) {
              workerSharedPrepSeconds[worker] += elapsedSeconds(prepBegin, Clock::now());
            }
            preparedShared = true;
          }
        }
        if (!preparedShared) {
          Adapter::validateProjectedRay(kernel, context, scratch, path, batch, readable);
        }
      }

      if (!barrier.arriveAndWait()) return;
      if (worker == 0U) {
        blockNextRay.store(0U, std::memory_order_relaxed);
      }
      const auto phase2Begin = worker == 0U ? Clock::now() : Clock::time_point{};

      // A receiver/frequency lane has exactly one owner per block and sees the
      // same rays, segments and stores in the same ascending ray order as the
      // one-worker walk.
      Adapter::setRayPrevalidated(scratch, true);
      if (dynamicTiles) {
        workerPrep.beginBlock(blockCount);
        for (std::size_t tile = blockNextTile.fetch_add(1U, std::memory_order_relaxed);
             tile < tileCount;
             tile = blockNextTile.fetch_add(1U, std::memory_order_relaxed)) {
          const std::size_t tileBegin = partitions.boundaries[tile];
          const std::size_t tileEnd = partitions.boundaries[tile + 1U];
          std::size_t callRangeBegin = tileBegin;
          std::size_t callRangeEnd = tileEnd;
          if (partitions.splitByDepth) {
            if constexpr (requires {
                            Adapter::setDepthRows(kernel, std::size_t{}, std::size_t{});
                          }) {
              Adapter::setDepthRows(kernel, tileBegin, tileEnd);
            }
            callRangeBegin = 0U;
            callRangeEnd = rangeCount;
          }
          for (std::size_t local = 0U; local < blockCount; ++local) {
            const RayPath& path = cache.at(blockBegin + local);
            const auto readable = buffer.slot(local, count);
            if constexpr (kHasSharedPrep) {
              const bool phase1Prepared =
                  local < sharedBeam.plannedSlots && sharedBeam.slotReady[local] != 0U;
              static_cast<void>(workerPrep.prepareRayForTile(
                  local, context, scratch, path, batch,
                  phase1Prepared ? &sharedBeam.preparations[local] : nullptr));
            } else {
              static_cast<void>(workerPrep.prepareRayForTile(
                  local, context, scratch, path, batch, nullptr));
            }
            static_cast<void>(Sink::template accumulate<Adapter>(
                kernel, scratch, workspace, batch, path, readable,
                callRangeBegin, callRangeEnd,
                settings.collectStatistics ? &workerStatistics[worker] : nullptr,
                workerArrivals[worker]));
          }
        }
      } else {
        for (std::size_t local = 0U; local < blockCount; ++local) {
          const RayPath& path = cache.at(blockBegin + local);
          bool prepared = false;
          if constexpr (kHasSharedPrep) {
            prepared = local < sharedBeam.plannedSlots && sharedBeam.slotReady[local] != 0U;
            Adapter::useSharedPreparation(scratch, context,
                prepared ? &sharedBeam.preparations[local] : nullptr);
          }
          if (!prepared) Adapter::preparePerRay(context, scratch, path, batch);
          static_cast<void>(Sink::template accumulate<Adapter>(
              kernel, scratch, workspace, batch, path, buffer.slot(local, count),
              staticBegin, staticEnd,
              settings.collectStatistics ? &workerStatistics[worker] : nullptr,
              workerArrivals[worker]));
        }
      }

      if (!barrier.arriveAndWait()) return;
      if (worker == 0U) {
        const auto phase2End = Clock::now();
        blockPhase1Seconds += elapsedSeconds(phase1Begin, phase2Begin);
        blockPhase2Seconds += elapsedSeconds(phase2Begin, phase2End);
      }
    }
  };

  const auto guarded = [&](std::size_t worker) {
    try {
      workerBody(worker);
    } catch (...) {
      errors[worker] = std::current_exception();
      barrier.fail();
    }
  };

  {
    std::vector<std::jthread> workers;
    workers.reserve(workerCount - 1U);
    try {
      const auto launchBegin = Clock::now();
      for (std::size_t index = 1U; index < workerCount; ++index) {
        workers.emplace_back(guarded, index);
      }
      timings.rangeWorkerLaunchSeconds += elapsedSeconds(launchBegin, Clock::now());
    } catch (...) {
      barrier.fail();
      for (auto& worker : workers) worker.join();
      throw;
    }
    guarded(0U);
    for (auto& worker : workers) worker.join();
  }
  for (const auto& error : errors) {
    if (error) std::rethrow_exception(error);
  }

  buffer.markRayGeometryValidated(projector.anyLossless(), projector.anyLossy());
  buffer.updateCapacity();

  if (shareBeamPreparation) {
    double maxSharedPrepSeconds = 0.0;
    for (const double seconds : workerSharedPrepSeconds) {
      maxSharedPrepSeconds = std::max(maxSharedPrepSeconds, seconds);
    }
    const double sharedPrepWall = std::min(blockPhase1Seconds, maxSharedPrepSeconds);
    timings.rangeSharedBeamPreparationSeconds += sharedPrepWall;
    timings.projectSeconds += blockPhase1Seconds - sharedPrepWall;
  } else {
    timings.projectSeconds += blockPhase1Seconds;
  }
  timings.influenceSeconds += blockPhase2Seconds;
  for (const double seconds : kernelSetupSeconds) timings.rangeKernelSetupSeconds += seconds;

  if constexpr (kHasSharedPrep) {
    if (shareBeamPreparation && sharedBeam.plannedSlots > 0U) {
      std::size_t preparedRays = 0U;
      for (const std::size_t countForWorker : workerPreparedBeamRays) {
        preparedRays += countForWorker;
      }
      timings.rangePreparedBeamRays += preparedRays;
      std::size_t actualBytes = checkedProjectionMultiply(
          sharedBeam.plannedSlots, sizeof(typename Adapter::SharedPreparation));
      for (std::size_t slot = 0U; slot < sharedBeam.plannedSlots; ++slot) {
        actualBytes = checkedProjectionAdd(
            actualBytes, Adapter::sharedPreparationBytes(sharedBeam.preparations[slot]));
      }
      for (const std::size_t bytes : workerSharedScratchBytes) {
        actualBytes = checkedProjectionAdd(actualBytes, bytes);
      }
      timings.rangePeakSharedBeamBytes =
          std::max(timings.rangePeakSharedBeamBytes, actualBytes);
    }
  }

  for (const auto& counters : workerStatistics)
    accumulateCartesianCervenyStatistics(timings.influenceStatistics, counters);
  for (const auto& counters : workerArrivals)
    for (std::size_t lane = 0U; lane < counters.size(); ++lane)
      mergeArrivalAccumulationStatistics(frequencyStatistics[lane], counters[lane]);
  return pairs;
}

// Per-source invariants of every range route: the source sample (as the
// single-frequency solver computes it) and the per-ray family context.
template <typename Adapter>
struct RangeSourceSetup {
  const Source& source;
  SoundSpeedSample sample;
  typename Adapter::PerRayContext context;
};

template <typename Adapter>
RangeSourceSetup<Adapter> rangeSourceSetup(const SimulationCase& simulation,
                                           std::size_t sourceIndex,
                                           double epsilonMultiplier, double loopRange) {
  const Source& source = simulation.sources().at(sourceIndex);
  const GeometrySspEvaluator soundSpeedProfile(simulation.environment().soundSpeedProfile());
  const SoundSpeedSample sample =
      soundSpeedProfile.evaluate(Vec2{.range = 0.0, .depth = source.depth}, 0U);
  return RangeSourceSetup<Adapter>{
      source, sample,
      typename Adapter::PerRayContext{simulation.beamWidthMode(), sample.soundSpeed,
          sample.soundSpeedGradient.depth, simulation.launchFanPlan().launchAngleStep,
          loopRange, epsilonMultiplier}};
}

// TL production path: each batch is scaled and delivered before the buffer
// capacity is reused for the next batch.
template <typename Adapter, typename Sink>
void solveRangeBatches(const SimulationCase& simulation,
                       const RayPathCache& cache, double epsilonMultiplier,
                       double loopRange, const RayReuseFrequencyConsumer& consumer,
                       CartesianCervenySettings influenceSettings,
                       ReuseRangeParallelExecutionSettings executionSettings,
                       ReuseRangeParallelStatistics& statistics) {
  const auto setup = rangeSourceSetup<Adapter>(simulation, 0U, epsilonMultiplier, loopRange);
  const double sourceSoundSpeed = setup.sample.soundSpeed;
  const LaunchFanPlan& launchFan = simulation.launchFanPlan();
  const std::span<const double> frequencies(simulation.frequencies().values());
  const std::size_t workerCount = effectiveRangeWorkerCount<Adapter>(
      simulation, executionSettings.requestedRangeWorkers);
  RangeProjectionBuffer buffer(
      cache, frequencies.size(), executionSettings.projectionBudgetBytes,
      workerCount, maxWorkspaceBatchFrequencies(simulation.receivers(), /*arrivals=*/false));
  const auto partitions = planReceiverPartitions<Adapter>(
      simulation, cache, workerCount, buffer.batchCapacity(),
      /*arrivals=*/false, executionSettings.shareBeamPreparation);
  statistics.requestedRangeWorkers = executionSettings.requestedRangeWorkers;
  statistics.effectiveRangeWorkers = workerCount;
  static_cast<void>(checkedProjectionMultiply(cache.size(), frequencies.size()));

  for (std::size_t first = 0U; first < frequencies.size();) {
    const std::size_t count =
        std::min(buffer.batchCapacity(), frequencies.size() - first);
    const auto batch = frequencies.subspan(first, count);
    typename Sink::Workspace workspace = Sink::makeWorkspace(simulation.receivers(), batch);
    statistics.projectedRayFrequencyPairs = checkedProjectionAdd(
        statistics.projectedRayFrequencyPairs,
        accumulateRangeBatch<Adapter, Sink>(simulation, cache, setup.source, setup.context,
            batch, buffer, workspace, partitions, workerCount, influenceSettings,
            statistics.phaseTotals, {}, executionSettings.shareBeamPreparation));
    ++statistics.projectionBatchCount;
    statistics.projectionBatchFrequencyCounts.push_back(count);

    for (std::size_t lane = 0U; lane < count; ++lane) {
      const Clock::time_point scaleBegin = Clock::now();
      FrequencyWorkspace scaled = [&] {
        if constexpr (std::is_same_v<Sink, CoherentFusedSink>) {
          FrequencyWorkspace result = workspace.materializeFrequency(lane, batch[lane], simulation.receivers());
          Adapter::scaleFrequency(result, simulation.receivers(), launchFan.launchAngleStep,
                                  sourceSoundSpeed, simulation.sourceGeometry());
          return result;
        } else {
          const IntensityWorkspace result = workspace.materializeIntensityFrequency(
              lane, batch[lane], simulation.receivers());
          return Adapter::scaleIntensityFrequency(result, simulation.receivers(),
              launchFan.launchAngleStep, sourceSoundSpeed, simulation.sourceGeometry());
        }
      }();
      SingleFrequencyTimings timings;
      timings.scaleSeconds = elapsedSeconds(scaleBegin, Clock::now());
      statistics.phaseTotals.scaleSeconds += timings.scaleSeconds;
      std::vector<FrequencyWorkspace> sourceWorkspaces;
      sourceWorkspaces.push_back(std::move(scaled));
      consumer(first + lane, std::move(sourceWorkspaces), timings);
    }
    first += count;
  }
  recordProjectionBuffer(buffer, executionSettings.projectionBudgetBytes, statistics);
}

// Direct raw TL accumulation on the executor: uses the same projection buffer,
// frequency batches, receiver partitions, and kernels as solveRangeBatches,
// keeping every batch's unscaled lanes (bitwise copies) in one workspace.
template <typename Adapter, typename Sink>
typename Sink::Result accumulateRawRange(
    const SimulationCase& simulation, const RayPathCache& cache,
    double epsilonMultiplier, double loopRange,
    CartesianCervenySettings influenceSettings,
    ReuseRangeParallelExecutionSettings executionSettings) {
  validateRangeScope(simulation);
  validateRangeSourceCache(simulation, cache, 0U);
  validateRangeExecution(executionSettings);
  const auto setup = rangeSourceSetup<Adapter>(simulation, 0U, epsilonMultiplier, loopRange);
  const std::span<const double> frequencies(simulation.frequencies().values());
  const std::size_t rangeCount = simulation.receivers().rangeCount();
  const std::size_t workerCount = effectiveRangeWorkerCount<Adapter>(
      simulation, executionSettings.requestedRangeWorkers);
  RangeProjectionBuffer buffer(
      cache, frequencies.size(), executionSettings.projectionBudgetBytes,
      workerCount, maxWorkspaceBatchFrequencies(simulation.receivers(), /*arrivals=*/false));
  const auto partitions = planReceiverPartitions<Adapter>(
      simulation, cache, workerCount, buffer.batchCapacity(),
      /*arrivals=*/false, executionSettings.shareBeamPreparation);
  typename Sink::Workspace workspace = Sink::makeWorkspace(simulation.receivers(), frequencies);
  SingleFrequencyTimings timings;
  for (std::size_t first = 0U; first < frequencies.size();) {
    const std::size_t count = std::min(buffer.batchCapacity(), frequencies.size() - first);
    const auto batch = frequencies.subspan(first, count);
    std::optional<typename Sink::Workspace> partial;
    if (count != frequencies.size()) partial.emplace(Sink::makeWorkspace(simulation.receivers(), batch));
    auto& target = partial ? *partial : workspace;
    static_cast<void>(accumulateRangeBatch<Adapter, Sink>(simulation, cache, setup.source,
        setup.context, batch, buffer, target, partitions, workerCount, influenceSettings,
        timings, {}, executionSettings.shareBeamPreparation));
    if (partial) {
      for (std::size_t r = 0U; r < rangeCount; ++r)
        for (std::size_t d = 0U; d < target.depthCount(); ++d) {
          const auto from = target.cell(r, d);
          std::copy(from.begin(), from.end(), workspace.cell(r, d).begin() + first);
        }
    }
    first += count;
  }
  std::size_t totalRayPointCount = 0U;
  for (const RayPath& path : cache.paths()) totalRayPointCount += path.points.size();
  return Sink::makeResult(std::move(workspace), timings, cache.size(), totalRayPointCount,
                          cache.memoryFootprintBytes(), executionSettings.requestedRangeWorkers,
                          workerCount, ArrivalAccumulationStatistics{});
}

struct RangeArrivalSourceStatistics {
  SingleFrequencyTimings timings;
  ArrivalAccumulationStatistics arrivals;
  RangeProjectionStatistics projection;
  std::size_t effectiveWorkers{};
  std::size_t peakWorkspaceBytes{};
  std::size_t submittedBatchCount{};
  double consumeSeconds{};
};

using ArrivalBatchSink = std::function<void(
    std::size_t, BroadbandArrivalWorkspace&&, const BroadbandArrivalStorageStatistics&)>;

template <typename Adapter>
RangeArrivalSourceStatistics accumulateSharedArrivalBatches(
    const SimulationCase& simulation, const RayPathCache& cache,
    std::size_t sourceIndex, CartesianCervenySettings influenceSettings,
    ReuseRangeParallelExecutionSettings executionSettings,
    const ArrivalBatchSink& consume) {
  const auto frequencies = std::span<const double>(simulation.frequencies().values());
  const auto workers = effectiveRangeWorkerCount<Adapter>(
      simulation, executionSettings.requestedRangeWorkers);
  RangeProjectionBuffer buffer(
      cache, frequencies.size(), executionSettings.projectionBudgetBytes,
      workers, maxWorkspaceBatchFrequencies(simulation.receivers(), /*arrivals=*/true,
                                            executionSettings.arrivalWorkspacePipelineDepth));
  const auto partitions = planReceiverPartitions<Adapter>(
      simulation, cache, workers, buffer.batchCapacity(),
      /*arrivals=*/true, executionSettings.shareBeamPreparation);
  RangeArrivalSourceStatistics result;
  result.effectiveWorkers = workers;
  // Geometric arrivals use launch spacing and have no epsilon lanes.
  const auto setup = rangeSourceSetup<Adapter>(simulation, sourceIndex, 1.0, 0.0);
  for (std::size_t first = 0U; first < frequencies.size();) {
    const auto count = std::min(buffer.batchCapacity(), frequencies.size() - first);
    const auto batch = frequencies.subspan(first, count);
    BroadbandArrivalWorkspace workspace(batch, simulation.receivers());
    std::vector<ArrivalAccumulationStatistics> frequencyStatistics(count);
    result.projection.projectedRayFrequencyPairs = checkedProjectionAdd(
        result.projection.projectedRayFrequencyPairs,
        accumulateRangeBatch<Adapter, ArrivalFusedSink>(simulation, cache, setup.source,
            setup.context, batch, buffer, workspace, partitions, workers, influenceSettings,
            result.timings, frequencyStatistics, executionSettings.shareBeamPreparation));
    for (std::size_t lane = 0U; lane < count; ++lane) {
      workspace.mergeFrequencyStatistics(lane, frequencyStatistics[lane]);
      mergeArrivalAccumulationStatistics(result.arrivals, frequencyStatistics[lane]);
    }
    const auto storage = workspace.storageStatistics();
    result.peakWorkspaceBytes = std::max(result.peakWorkspaceBytes, storage.memoryFootprintBytes);
    const auto consumeBegin = Clock::now();
    consume(first, std::move(workspace), storage);
    result.consumeSeconds += elapsedSeconds(consumeBegin, Clock::now());
    ++result.projection.projectionBatchCount;
    ++result.submittedBatchCount;
    result.projection.projectionBatchFrequencyCounts.push_back(count);
    first += count;
  }
  recordProjectionBuffer(buffer, executionSettings.projectionBudgetBytes, result.projection);
  return result;
}

RangeArrivalSourceStatistics runArrivalBatches(
    const SimulationCase& simulation, const RayPathCache& cache, std::size_t sourceIndex,
    CartesianCervenySettings influenceSettings,
    ReuseRangeParallelExecutionSettings executionSettings,
    const ArrivalBatchSink& consume) {
  validateRangeArrivalScope(simulation, sourceIndex);
  validateRangeSourceCache(simulation, cache, sourceIndex);
  validateRangeExecution(executionSettings);
  if (simulation.beamFamily() == BeamFamily::GeometricHat)
    return accumulateSharedArrivalBatches<GeometricHatFusedAdapter>(
        simulation, cache, sourceIndex, influenceSettings, executionSettings, consume);
  return accumulateSharedArrivalBatches<GeometricGaussianFusedAdapter>(
      simulation, cache, sourceIndex, influenceSettings, executionSettings, consume);
}

}  // namespace

bool supportsReuseRangeParallel(const SimulationCase& simulation) {
  return rangeScopeFailure(simulation) == RangeScopeFailure::None;
}

FusedAccumulationResult ReuseRangeParallelSolver::accumulateFrequencies(
    const SimulationCase& simulation, const RayPathCache& sourceCache,
    double epsilonMultiplier, double loopRange,
    CartesianCervenySettings influenceSettings,
    ReuseRangeParallelExecutionSettings executionSettings) {
  if (simulation.beamFamily() == BeamFamily::GeometricHat) {
    return accumulateRawRange<GeometricHatFusedAdapter,
                                     CoherentFusedSink>(
        simulation, sourceCache, epsilonMultiplier, loopRange,
        influenceSettings, executionSettings);
  }
  if (simulation.beamFamily() == BeamFamily::GeometricGaussian) {
    return accumulateRawRange<GeometricGaussianFusedAdapter,
                                     CoherentFusedSink>(
        simulation, sourceCache, epsilonMultiplier, loopRange,
        influenceSettings, executionSettings);
  }
  if (simulation.cervenyCoordinateSystem() ==
      CervenyCoordinateSystem::RayCentered) {
    return accumulateRawRange<RayCenteredCervenyFusedAdapter,
                                     CoherentFusedSink>(
        simulation, sourceCache, epsilonMultiplier, loopRange,
        influenceSettings, executionSettings);
  }
  return accumulateRawRange<CartesianCervenyFusedAdapter,
                                   CoherentFusedSink>(
      simulation, sourceCache, epsilonMultiplier, loopRange, influenceSettings,
      executionSettings);
}

FusedIntensityAccumulationResult
ReuseRangeParallelSolver::accumulateFrequenciesIntensity(
    const SimulationCase& simulation, const RayPathCache& sourceCache,
    double epsilonMultiplier, double loopRange,
    CartesianCervenySettings influenceSettings,
    ReuseRangeParallelExecutionSettings executionSettings) {
  // Intensity sink dispatch: routes through the same executor and the
  // family-selected kernel, returning a double-lane FusedIntensityWorkspace.
  if (simulation.beamFamily() == BeamFamily::GeometricHat) {
    return accumulateRawRange<GeometricHatFusedAdapter,
                                     IntensityFusedSink>(
        simulation, sourceCache, epsilonMultiplier, loopRange,
        influenceSettings, executionSettings);
  }
  if (simulation.beamFamily() == BeamFamily::GeometricGaussian) {
    return accumulateRawRange<GeometricGaussianFusedAdapter,
                                     IntensityFusedSink>(
        simulation, sourceCache, epsilonMultiplier, loopRange,
        influenceSettings, executionSettings);
  }
  if (simulation.cervenyCoordinateSystem() ==
      CervenyCoordinateSystem::RayCentered) {
    return accumulateRawRange<RayCenteredCervenyFusedAdapter,
                                     IntensityFusedSink>(
        simulation, sourceCache, epsilonMultiplier, loopRange,
        influenceSettings, executionSettings);
  }
  return accumulateRawRange<CartesianCervenyFusedAdapter,
                                   IntensityFusedSink>(
      simulation, sourceCache, epsilonMultiplier, loopRange, influenceSettings,
      executionSettings);
}

FusedArrivalAccumulationResult
ReuseRangeParallelSolver::accumulateArrivalFrequencies(
    const SimulationCase& simulation, const RayPathCache& sourceCache,
    std::size_t sourceIndex, CartesianCervenySettings influenceSettings,
    ReuseRangeParallelExecutionSettings executionSettings) {
  validateRangeExecution(executionSettings);
  executionSettings.arrivalWorkspacePipelineDepth = 1U;
  const auto& frequencies = simulation.frequencies().values();
  std::optional<BroadbandArrivalWorkspace> collected;
  std::size_t peakCollectedBytes = 0U;
  std::size_t retainedBytes = 0U;
  auto accumulated = runArrivalBatches(
      simulation, sourceCache, sourceIndex, influenceSettings, executionSettings,
      [&](std::size_t first, BroadbandArrivalWorkspace&& batch,
          const BroadbandArrivalStorageStatistics& storage) {
        if (batch.frequencyCount() == frequencies.size()) {
          collected.emplace(std::move(batch));
          return;
        }
        if (!collected) {
          collected.emplace(frequencies, simulation.receivers());
          retainedBytes = collected->storageStatistics().memoryFootprintBytes;
        }
        peakCollectedBytes = std::max(peakCollectedBytes,
            checkedProjectionAdd(retainedBytes, storage.memoryFootprintBytes));
        for (std::size_t lane = 0U; lane < batch.frequencyCount(); ++lane) {
          collected->mergeFrequencyStatistics(first + lane, batch.frequencyStatistics(lane));
          for (std::size_t r = 0U; r < batch.rangeCount(); ++r)
            for (std::size_t d = 0U; d < batch.depthCount(); ++d)
              collected->laneAt(r, d, first + lane) = std::move(batch.laneAt(r, d, lane));
        }
        retainedBytes = checkedProjectionAdd(retainedBytes, storage.allocatedArrivalBytes);
      });
  FusedArrivalAccumulationResult result{
      .rawWorkspace = std::move(*collected),
      .timings = accumulated.timings,
      .arrivalStatistics = accumulated.arrivals,
      .rayCount = sourceCache.size(),
      .rayCacheBytes = sourceCache.memoryFootprintBytes(),
      .requestedRangeWorkers = executionSettings.requestedRangeWorkers,
      .effectiveRangeWorkers = accumulated.effectiveWorkers,
      .projection = std::move(accumulated.projection),
      .peakArrivalWorkspaceBytes = std::max(peakCollectedBytes, accumulated.peakWorkspaceBytes)};
  for (const auto& path : sourceCache.paths()) result.totalRayPointCount += path.points.size();
  return result;
}

namespace {

template <typename ProcessSource>
ArrivalSolverStatistics solveArrivalSources(
    const SimulationCase& simulation, bool verifyCacheFingerprint,
    ReuseRangeParallelExecutionSettings executionSettings,
    const ProcessSource& processSource) {
  validateRangeArrivalScope(simulation, 0U);
  validateRangeExecution(executionSettings);

  ArrivalSolverStatistics statistics;
  statistics.frequencyCount = simulation.frequencies().size();
  statistics.cacheFingerprintVerified = verifyCacheFingerprint;
  if (verifyCacheFingerprint) {
    statistics.sourceCacheFingerprintsBefore.reserve(simulation.sourceCount());
    statistics.sourceCacheFingerprintsAfter.reserve(simulation.sourceCount());
  }

  std::size_t totalSubmittedBatches = 0U;
  for (std::size_t sourceIndex = 0U; sourceIndex < simulation.sourceCount();
       ++sourceIndex) {
    // The source fan and its arrival workspaces are released before the next source.
    const RayFanTraceResult trace = swift_ray::core::RayFanTracer::traceSourceFan(
        simulation, sourceIndex, executionSettings.traceSettings,
        RayFanTraceProduct::Arrival);
    statistics.traceSeconds += trace.traceSeconds;
    statistics.rayCount += trace.cache.size();
    statistics.totalRayPointCount += trace.totalRayPointCount;
    statistics.peakRayCacheBytes = std::max(statistics.peakRayCacheBytes,
                                            trace.cache.memoryFootprintBytes());
    statistics.peakResidentRayCacheBytes = statistics.peakRayCacheBytes;
    statistics.requestedTraceWorkerCount = trace.requestedWorkerCount;
    statistics.effectiveTraceWorkerCount = trace.effectiveWorkerCount;
    statistics.traceWorkerSecondsBySource.push_back(trace.workerSeconds);

    std::uint64_t fingerprintBefore = 0U;
    if (verifyCacheFingerprint) {
      fingerprintBefore = trace.cache.contentFingerprint();
      statistics.sourceCacheFingerprintsBefore.push_back(fingerprintBefore);
    }

    auto accumulated = processSource(sourceIndex, trace.cache);
    statistics.requestedRangeWorkers = executionSettings.requestedRangeWorkers;
    statistics.effectiveRangeWorkers = accumulated.effectiveWorkers;
    statistics.projectSeconds += accumulated.timings.projectSeconds;
    statistics.preparedSspCount += accumulated.timings.preparedSspCount;
    statistics.preparedSspSeconds += accumulated.timings.preparedSspSeconds;
    statistics.rangeWorkerLaunchSeconds += accumulated.timings.rangeWorkerLaunchSeconds;
    statistics.rangeKernelSetupSeconds += accumulated.timings.rangeKernelSetupSeconds;
    statistics.rangePreparedBeamRays += accumulated.timings.rangePreparedBeamRays;
    statistics.rangePeakSharedBeamBytes = std::max(
        statistics.rangePeakSharedBeamBytes, accumulated.timings.rangePeakSharedBeamBytes);
    statistics.rangeSharedBeamPreparationSeconds += accumulated.timings.rangeSharedBeamPreparationSeconds;
    statistics.influenceSeconds += accumulated.timings.influenceSeconds;
    statistics.projectedRayCount += accumulated.projection.projectedRayFrequencyPairs;
    statistics.rangeProjectionBySource.push_back(std::move(accumulated.projection));
    statistics.candidateCount += accumulated.arrivals.candidateCount;
    statistics.saturatedCellCount += accumulated.arrivals.saturatedCellCount;
    statistics.peakArrivalWorkspaceBytes = std::max(statistics.peakArrivalWorkspaceBytes,
                                                     accumulated.peakWorkspaceBytes);
    totalSubmittedBatches =
        checkedProjectionAdd(totalSubmittedBatches, accumulated.submittedBatchCount);
    const std::size_t effectiveLiveDepth = std::max<std::size_t>(
        1U, std::min(executionSettings.arrivalWorkspacePipelineDepth,
                     totalSubmittedBatches));
    const std::size_t maxSize = std::numeric_limits<std::size_t>::max();
    statistics.arrivalWorkspaceLiveUpperBoundBytes =
        statistics.peakArrivalWorkspaceBytes > maxSize / effectiveLiveDepth
            ? maxSize
            : statistics.peakArrivalWorkspaceBytes * effectiveLiveDepth;
    statistics.consumeSeconds += accumulated.consumeSeconds;

    if (verifyCacheFingerprint) {
      const std::uint64_t fingerprintAfter = trace.cache.contentFingerprint();
      statistics.sourceCacheFingerprintsAfter.push_back(fingerprintAfter);
      if (fingerprintAfter != fingerprintBefore) {
        throw ValidationError(
            "Range Reuse arrival projection modified the frozen ray cache");
      }
    }
  }

  if (verifyCacheFingerprint) {
    statistics.cacheFingerprintBefore =
        statistics.sourceCacheFingerprintsBefore.front();
    statistics.cacheFingerprintAfter =
        statistics.sourceCacheFingerprintsAfter.front();
  }
  return statistics;
}

}  // namespace

ArrivalSolverStatistics ReuseRangeParallelSolver::solveArrivalStreaming(
    const SimulationCase& simulation,
    const FusedArrivalSourceConsumer& consumer,
    CartesianCervenySettings influenceSettings, bool verifyCacheFingerprint,
    ReuseRangeParallelExecutionSettings executionSettings) {
  if (!consumer)
    throw ValidationError("Range Reuse arrival source consumer must be callable");
  validateRangeExecution(executionSettings);
  executionSettings.arrivalWorkspacePipelineDepth = 1U;
  return solveArrivalSources(simulation, verifyCacheFingerprint, executionSettings,
      [&](std::size_t sourceIndex, const RayPathCache& cache) {
        auto accumulated = accumulateArrivalFrequencies(
            simulation, cache, sourceIndex, influenceSettings, executionSettings);
        const auto consumeBegin = Clock::now();
        consumer(sourceIndex, accumulated.rawWorkspace);
        return RangeArrivalSourceStatistics{
            .timings = accumulated.timings,
            .arrivals = accumulated.arrivalStatistics,
            .projection = std::move(accumulated.projection),
            .effectiveWorkers = accumulated.effectiveRangeWorkers,
            .peakWorkspaceBytes = accumulated.peakArrivalWorkspaceBytes,
            .submittedBatchCount = 1U,
            .consumeSeconds = elapsedSeconds(consumeBegin, Clock::now())};
      });
}

ArrivalSolverStatistics ReuseRangeParallelSolver::solveArrivalBatches(
    const SimulationCase& simulation,
    const FusedArrivalBatchConsumer& consumer,
    CartesianCervenySettings influenceSettings, bool verifyCacheFingerprint,
    ReuseRangeParallelExecutionSettings executionSettings) {
  if (!consumer)
    throw ValidationError("Range Reuse arrival batch consumer must be callable");
  validateRangeExecution(executionSettings);
  executionSettings.arrivalWorkspacePipelineDepth = 1U;
  return solveArrivalSources(simulation, verifyCacheFingerprint, executionSettings,
      [&](std::size_t sourceIndex, const RayPathCache& cache) {
        return runArrivalBatches(simulation, cache, sourceIndex, influenceSettings,
            executionSettings,
            [&](std::size_t first, BroadbandArrivalWorkspace&& workspace,
                const BroadbandArrivalStorageStatistics&) {
              consumer(sourceIndex, first, workspace);
            });
      });
}

ArrivalSolverStatistics ReuseRangeParallelSolver::solveArrivalBatchesOwned(
    const SimulationCase& simulation,
    const FusedArrivalOwnedBatchConsumer& consumer,
    CartesianCervenySettings influenceSettings, bool verifyCacheFingerprint,
    ReuseRangeParallelExecutionSettings executionSettings) {
  if (!consumer)
    throw ValidationError("Range Reuse arrival batch consumer must be callable");
  return solveArrivalSources(simulation, verifyCacheFingerprint, executionSettings,
      [&](std::size_t sourceIndex, const RayPathCache& cache) {
        return runArrivalBatches(simulation, cache, sourceIndex, influenceSettings,
            executionSettings,
            [&](std::size_t first, BroadbandArrivalWorkspace&& workspace,
                const BroadbandArrivalStorageStatistics&) {
              consumer(sourceIndex, first, std::move(workspace));
            });
      });
}

ReuseRangeParallelStatistics ReuseRangeParallelSolver::solveStreaming(
    const SimulationCase& simulation, double epsilonMultiplier,
    double loopRange, const RayReuseFrequencyConsumer& consumer,
    CartesianCervenySettings influenceSettings, bool verifyCacheFingerprint,
    ReuseRangeParallelExecutionSettings executionSettings) {
  if (!consumer) {
    throw ValidationError("Range Reuse frequency consumer must be callable");
  }
  validateRangeScope(simulation);
  validateRangeExecution(executionSettings);

  ReuseRangeParallelStatistics statistics;
  const Clock::time_point wallBegin = Clock::now();
  // One frozen trace pass over the validated single source; the cache is
  // owned here and handed out as const only.
  const RayFanTraceResult trace = swift_ray::core::RayFanTracer::traceSourceFan(
      simulation, 0U, executionSettings.traceSettings);

  statistics.tracePassCount = 1U;
  statistics.rayCount = trace.cache.size();
  statistics.totalRayPointCount = trace.totalRayPointCount;
  statistics.rayCacheBytes = trace.cache.memoryFootprintBytes();
  statistics.phaseTotals.traceSeconds += trace.traceSeconds;
  statistics.requestedTraceWorkerCount = trace.requestedWorkerCount;
  statistics.effectiveTraceWorkerCount = trace.effectiveWorkerCount;
  statistics.traceWorkerSecondsBySource.push_back(trace.workerSeconds);
  statistics.cacheFingerprintVerified = verifyCacheFingerprint;
  if (verifyCacheFingerprint) {
    statistics.sourceCacheFingerprintsBefore.reserve(1U);
    statistics.sourceCacheFingerprintsBefore.push_back(
        trace.cache.contentFingerprint());
    statistics.cacheFingerprintBefore =
        statistics.sourceCacheFingerprintsBefore.front();
  }

  const auto dispatch = [&]<typename Adapter>() {
    if (simulation.runMode() == SimulationRunMode::Coherent) {
      solveRangeBatches<Adapter, CoherentFusedSink>(
          simulation, trace.cache, epsilonMultiplier, loopRange, consumer,
          influenceSettings, executionSettings, statistics);
    } else {
      solveRangeBatches<Adapter, IntensityFusedSink>(
          simulation, trace.cache, epsilonMultiplier, loopRange, consumer,
          influenceSettings, executionSettings, statistics);
    }
  };
  if (simulation.beamFamily() == BeamFamily::GeometricHat) {
    dispatch.template operator()<GeometricHatFusedAdapter>();
  } else if (simulation.beamFamily() == BeamFamily::GeometricGaussian) {
    dispatch.template operator()<GeometricGaussianFusedAdapter>();
  } else if (simulation.cervenyCoordinateSystem() == CervenyCoordinateSystem::RayCentered) {
    dispatch.template operator()<RayCenteredCervenyFusedAdapter>();
  } else {
    dispatch.template operator()<CartesianCervenyFusedAdapter>();
  }

  if (verifyCacheFingerprint) {
    statistics.sourceCacheFingerprintsAfter.reserve(1U);
    statistics.sourceCacheFingerprintsAfter.push_back(
        trace.cache.contentFingerprint());
    statistics.cacheFingerprintAfter =
        statistics.sourceCacheFingerprintsAfter.front();
    if (statistics.sourceCacheFingerprintsAfter !=
        statistics.sourceCacheFingerprintsBefore) {
      throw ValidationError("Range Reuse modified the frozen ray cache");
    }
  }
  statistics.wallSeconds = elapsedSeconds(wallBegin, Clock::now());
  return statistics;
}

}  // namespace swift_ray::grid
