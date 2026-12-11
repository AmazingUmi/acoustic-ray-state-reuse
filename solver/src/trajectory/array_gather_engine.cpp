#include "swift_ray/core/field/geometric_contribution.hpp"
#include "swift_ray/core/field/legacy_accumulation.hpp"
#include "swift_ray/core/field/validation_memo.hpp"
#include "swift_ray/core/numerics/floating_spacing.hpp"
#include "swift_ray/core/numerics/equal_spacing.hpp"
#include "swift_ray/core/field/cartesian_beam_delay.hpp"
#include "swift_ray/core/field/finite_checks.hpp"
#include "swift_ray/core/field/real_arrival.hpp"
#include "swift_ray/core/field/geometric_hat_window.hpp"
#include "swift_ray/trajectory/array_gather_engine.hpp"
#include "swift_ray/trajectory/gather_range_bounds.hpp"
#include "swift_ray/trajectory/detail/preparation_flight.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <chrono>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <list>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include "swift_ray/core/field/influence_work.hpp"
#include <utility>
#include <vector>

#include "swift_ray/core/field/arrival_accumulator.hpp"
#include "swift_ray/core/field/arrival_workspace.hpp"
#include "swift_ray/core/field/beam_epsilon.hpp"
#include "swift_ray/core/field/cartesian_cerveny_influence.hpp"
#include "swift_ray/core/field/cerveny_point_scratch.hpp"
#include "swift_ray/core/field/ray_centered_cerveny_influence.hpp"
#include "swift_ray/core/field/geometric_gaussian_influence.hpp"
#include "swift_ray/core/field/geometric_hat_influence.hpp"
#include "swift_ray/core/field/pressure_scaling.hpp"
#include "swift_ray/core/field/intensity_contribution_weight.hpp"
#include "swift_ray/core/model/sound_speed_evaluator.hpp"
#include "swift_ray/core/ray_fan_tracer.hpp"
#include "swift_ray/core/field/frequency_projector.hpp"
#include "swift_ray/core/field/frequency_workspace.hpp"

namespace swift_ray::trajectory {
namespace {

void validateQueryCoordinates(double range, double depth) {
  if (!std::isfinite(range) || !std::isfinite(depth))
    throw std::invalid_argument("Gather requires finite coordinates and positive frequency");
  if (range < 0.0)
    throw std::invalid_argument("Gather requires non-negative target range");
}

void validateQueryFrequency(double frequency) {
  if (!std::isfinite(frequency) || frequency <= 0.0)
    throw std::invalid_argument("Gather requires finite coordinates and positive frequency");
}

void validateQueryInputs(std::span<const TargetPoint> targets,
                         std::span<const double> frequencies) {
  for (const double frequency : frequencies) validateQueryFrequency(frequency);
  for (const auto& target : targets)
    validateQueryCoordinates(target.rangeMeters, target.depthMeters);
}

void validateCandidateMode(GatherCandidateMode mode) {
  switch (mode) {
    case GatherCandidateMode::Filtered:
    case GatherCandidateMode::FullScan: return;
  }
  throw std::invalid_argument("unsupported Gather candidate mode");
}

void validateProjectionOptions(const GatherOptions& options) {
  if (options.candidatePlanBudgetBytes == 0U)
    throw std::invalid_argument("candidate plan soft budget must be positive");
  switch (options.projectionMode) {
    case GatherProjectionMode::Prefix:
    case GatherProjectionMode::Sparse: break;
    default: throw std::invalid_argument("unsupported Gather projection mode");
  }
  switch (options.tlMode) {
    case TlMode::Coherent:
    case TlMode::Incoherent:
    case TlMode::SemiCoherent: break;
    default: throw std::invalid_argument("unsupported Gather TL mode");
  }
  if (options.projectionCheckpointStride == 0U)
    throw std::invalid_argument("Gather projection checkpoint stride must be positive");
}

void requireSparseFrequency(const FlatFanCache& cache, double frequency,
                            const GatherOptions& options) {
  if (options.projectionMode == GatherProjectionMode::Sparse &&
      !cache.hasSparseFrequency(frequency, options.projectionCheckpointStride))
    throw std::invalid_argument(
        "Gather sparse projection requires matching prepared frequency and checkpoint stride");
}

bool cartesianCerveny(const FlatFanCache& cache) {
  return cache.beamConfiguration().family == swift_ray::core::BeamFamily::CervenyGaussian &&
      cache.beamConfiguration().coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian;
}
bool candidateContains(const FlatFanCache& cache, const FlatRayStep& left,
                       const FlatRayStep& right, double range) {
  const double lo = std::min(left.position.range, right.position.range);
  const double hi = std::max(left.position.range, right.position.range);
  return range >= lo && (cartesianCerveny(cache) ? range <= hi : range < hi);
}

struct PreparedRay {
  std::shared_ptr<const swift_ray::core::ProjectionPrefix> prefix;
  std::shared_ptr<const swift_ray::core::LosslessEventPrefix> eventPrefix;
  std::complex<double> epsilon{};
  // Allocated only for Cerveny rays so Hat/Gaussian entries do not pay 496 B of empty inline beam vectors.
  std::shared_ptr<const swift_ray::core::CartesianCervenyPrepared> cartesian;
  std::shared_ptr<const swift_ray::core::RayCenteredCervenyPrepared> centered;

  [[nodiscard]] bool coversInfluence(std::size_t count) const noexcept {
    if (eventPrefix) return eventPrefix->coversInfluence(count);
    return prefix && prefix->coversInfluence(count);
  }
  [[nodiscard]] bool coversInfluenceWindow(std::size_t begin,
                                           std::size_t end) const noexcept {
    if (eventPrefix) return eventPrefix->coversInfluence(end);
    return prefix && prefix->coversInfluenceWindow(begin, end);
  }
};
static_assert(sizeof(PreparedRay) == 80U, "PreparedRay keeps Cerveny beam tables out of line");

constexpr std::size_t kMaxResidentLosslessWindowBytes = 8U * 1024U;
constexpr std::size_t kMaxResidentLosslessWindowPoints =
    (kMaxResidentLosslessWindowBytes - sizeof(PreparedRay) - sizeof(swift_ray::core::ProjectionPrefix)) /
    sizeof(swift_ray::core::RayFrequencyPoint);

// Confirm exclusive ownership before mutating a shared_ptr pointee in place.
// shared_ptr::use_count() performs a relaxed load, so an acquire fence is
// required to synchronize-with the release decrements of prior concurrent readers.
template <typename T>
[[nodiscard]] inline bool isExclusiveSharedOwner(
    const std::shared_ptr<const T>& ptr) noexcept {
  if (ptr.use_count() != 1) return false;
  std::atomic_thread_fence(std::memory_order_acquire);
  return true;
}

[[nodiscard]] std::size_t locateSspSegment(
    const std::vector<swift_ray::core::SoundSpeedPoint>& nodes,
    double depth, std::size_t previousSegment,
    bool upperBoundOnExactNode) noexcept {
  const std::size_t segCount = nodes.size() - 1U;
  if (depth >= nodes[previousSegment].depth && depth <= nodes[previousSegment + 1U].depth) {
    return previousSegment;
  }
  if (depth < nodes.front().depth) return 0U;
  if (depth > nodes.back().depth) return segCount - 1U;
  const auto upperNode = upperBoundOnExactNode
      ? std::upper_bound(
            nodes.begin(), nodes.end(), depth,
            [](double d, const swift_ray::core::SoundSpeedPoint& pt) { return d < pt.depth; })
      : std::lower_bound(
            nodes.begin(), nodes.end(), depth,
            [](const swift_ray::core::SoundSpeedPoint& pt, double d) { return pt.depth < d; });
  if (upperNode == nodes.begin()) return 0U;
  const std::size_t upperIndex = static_cast<std::size_t>(upperNode - nodes.begin());
  return std::min(upperIndex - 1U, segCount - 1U);
}

std::size_t prepareBeamData(const FlatFanCache& cache, std::size_t rayIndex,
    double frequencyHz, PreparedRay& projected,
    const swift_ray::core::CartesianCervenyInfluence* cc,
    const swift_ray::core::RayCenteredCervenyInfluence* rc,
    bool exclusiveOwner = false) {
  std::size_t bytes = 0U;
  if (cc || rc) {
    const auto path = cache.projectionView(rayIndex);
    const auto& ray = cache.rays()[rayIndex];
    const auto& config = cache.beamConfiguration();
    projected.epsilon = swift_ray::core::pickBeamEpsilon(config.widthMode, frequencyHz,
        ray.sourceSoundSpeed, ray.sourceDepthGradient, ray.launchAngle,
        cache.launchFanPlan().launchAngleStep, config.loopRangeMeters, config.epsilonMultiplier).value;
    const std::size_t activeCount = projected.prefix->influencePointCount();
    if (cc) {
      if (projected.prefix->state.points.empty() &&
          projected.prefix->firstInactivePoint.has_value()) {
        projected.cartesian.reset();
      } else {
        if (projected.cartesian && projected.cartesian->kmahOnly) {
          auto mutableBeam = (exclusiveOwner && isExclusiveSharedOwner(projected.cartesian))
              ? std::const_pointer_cast<swift_ray::core::CartesianCervenyPrepared>(projected.cartesian)
              : std::make_shared<swift_ray::core::CartesianCervenyPrepared>(*projected.cartesian);
          cc->resumePreparedKmah(path, projected.epsilon, activeCount, *mutableBeam);
          projected.cartesian = std::move(mutableBeam);
        } else {
          projected.cartesian = std::make_shared<swift_ray::core::CartesianCervenyPrepared>(
              cc->prepareKmah(path, projected.epsilon, activeCount));
        }
        const auto& b = *projected.cartesian;
        bytes += sizeof(b) + (b.q.capacity() + b.gamma.capacity()) * sizeof(std::complex<double>) +
                 b.kmah.capacity() * sizeof(std::int8_t);
      }
    } else if (rc) {
      if (projected.prefix->state.points.empty() &&
          projected.prefix->firstInactivePoint.has_value()) {
        projected.centered.reset();
      } else {
        if (projected.centered && projected.centered->kmahOnly) {
          auto mutableBeam = (exclusiveOwner && isExclusiveSharedOwner(projected.centered))
              ? std::const_pointer_cast<swift_ray::core::RayCenteredCervenyPrepared>(projected.centered)
              : std::make_shared<swift_ray::core::RayCenteredCervenyPrepared>(*projected.centered);
          rc->resumePreparedKmah(path, projected.epsilon, activeCount, *mutableBeam);
          projected.centered = std::move(mutableBeam);
        } else {
          projected.centered = std::make_shared<swift_ray::core::RayCenteredCervenyPrepared>(
              rc->prepareKmah(path, projected.epsilon, activeCount));
        }
        const auto& b = *projected.centered;
        bytes += sizeof(b) + (b.q.capacity() + b.gamma.capacity()) * sizeof(std::complex<double>) +
                 b.kmah.capacity() * sizeof(std::int8_t) +
                 b.normal.capacity() * sizeof(swift_ray::core::Vec2) +
                 b.acceptedSteps.capacity() * sizeof(std::uint32_t);
      }
    }
  }
  return bytes;
}

std::size_t preparedRayBytes(const PreparedRay& prepared) {
  std::size_t bytes = sizeof(PreparedRay);
  if (prepared.eventPrefix) {
    bytes += sizeof(swift_ray::core::LosslessEventPrefix) +
        prepared.eventPrefix->events.capacity() * sizeof(swift_ray::core::ReflectionEventPrefixEntry);
  } else if (prepared.prefix) {
    bytes += sizeof(swift_ray::core::ProjectionPrefix) +
        prepared.prefix->state.points.capacity() * sizeof(swift_ray::core::RayFrequencyPoint);
  }
  if (prepared.cartesian) {
    const auto& b = *prepared.cartesian;
    bytes += sizeof(b) + (b.q.capacity() + b.gamma.capacity()) *
        sizeof(std::complex<double>) + b.kmah.capacity() * sizeof(std::int8_t);
  }
  if (prepared.centered) {
    const auto& b = *prepared.centered;
    bytes += sizeof(b) + (b.q.capacity() + b.gamma.capacity()) * sizeof(std::complex<double>) +
        b.kmah.capacity() * sizeof(std::int8_t) +
        b.normal.capacity() * sizeof(swift_ray::core::Vec2) +
        b.acceptedSteps.capacity() * sizeof(std::uint32_t);
  }
  return bytes;
}

bool crosses(double previous, double current) noexcept {
  return (current <= 0.0 && previous > 0.0) ||
         (current >= 0.0 && previous < 0.0);
}

double spacing(double value) noexcept { return swift_ray::core::floatingSpacing(value); }

[[gnu::cold, gnu::noinline]] void validateGatherHatInputs(
    double q, double hatWeight, double amplitudeConstant,
    double phaseAtReceiver, const std::complex<double>& delay, bool lossless) {
  swift_ray::core::requireFinite(q, "geometric hat interpolated q");
  swift_ray::core::requireFinite(hatWeight, "geometric hat weight");
  swift_ray::core::requireFinite(amplitudeConstant, "geometric hat amplitude constant");
  swift_ray::core::requireFinite(phaseAtReceiver, "geometric hat caustic phase");
  if (lossless) {
    swift_ray::core::requireFinite(delay.real(), "geometric hat delay");
  } else {
    swift_ray::core::requireFiniteComplex(delay, "geometric hat delay");
  }
}

[[gnu::cold, gnu::noinline]] void validateGatherHatPressure(
    const std::complex<double>& pressureIncrement,
    const std::complex<double>& updated) {
  swift_ray::core::requireFiniteComplex(pressureIncrement, "geometric hat pressure increment");
  swift_ray::core::requireFiniteComplex(updated, "geometric hat accumulated pressure");
}

[[gnu::cold, gnu::noinline]] void validateGatherGaussianIntensityInputs(
    double q, double geometricSigma, double nearFieldSigma,
    double wavelengthSigma, double sigma, double gaussianWeight,
    double amplitudeConstant, double phaseAtReceiver,
    const std::complex<double>& delay, bool lossless) {
  swift_ray::core::requireFinite(q, "geometric Gaussian interpolated q");
  swift_ray::core::requireFinite(geometricSigma, "geometric Gaussian geometric sigma");
  swift_ray::core::requireFinite(nearFieldSigma, "geometric Gaussian near-field sigma");
  swift_ray::core::requireFinite(wavelengthSigma, "geometric Gaussian wavelength sigma");
  swift_ray::core::requireFinite(sigma, "geometric Gaussian sigma1");
  swift_ray::core::requireFinite(gaussianWeight, "geometric Gaussian weight");
  swift_ray::core::requireFinite(amplitudeConstant, "geometric Gaussian amplitude constant");
  swift_ray::core::requireFinite(phaseAtReceiver, "geometric Gaussian caustic phase");
  if (lossless) {
    swift_ray::core::requireFinite(delay.real(), "geometric Gaussian delay");
  } else {
    swift_ray::core::requireFiniteComplex(delay, "geometric Gaussian delay");
  }
}

// Cartesian geometric hat: the kernel's half-open range test for the segment (leftIndex, leftIndex + 1) of a ray. The
// kernel compares with the range it carries across skipped micro segments (GeometricPointMetadata::segmentLeftRange);
// a skipped segment has a NaN left range and contains no range.
bool hatSegmentContains(const FlatFanCache& cache, std::size_t rayIndex, std::size_t leftIndex,
                        double targetRangeMeters) {
  const FlatRayInfo& ray = cache.rays()[rayIndex];
  const double left = cache.geometricMetadata()[ray.stepOffset + leftIndex].segmentLeftRange;
  const double right = cache.stepsPool()[ray.stepOffset + leftIndex + 1U].position.range;
  return targetRangeMeters >= std::min(left, right) && targetRangeMeters < std::max(left, right);
}

struct CandidateScanResult {
  std::vector<GatherSegmentCandidate> candidates;
  std::size_t rayCount{};
  std::size_t segmentCount{};
  std::size_t duplicateCount{};
  std::size_t exactCheckCount{};
  std::size_t indexHitCount{};
  std::size_t supportCheckCount{};
  std::size_t supportRejectedCount{};
};

bool candidateLess(const GatherSegmentCandidate& left,
                   const GatherSegmentCandidate& right) noexcept {
  if (left.rayIndex != right.rayIndex) {
    return left.rayIndex < right.rayIndex;
  }
  if (left.leftPointIndex != right.leftPointIndex) {
    return left.leftPointIndex < right.leftPointIndex;
  }
  return left.rightPointIndex < right.rightPointIndex;
}

struct GaussianCandidateEnvelope {
  double normalOffset{};
  double leftSoundSpeed{};
  bool alwaysKeep{true};
  bool alwaysReject{false};
};

void normalizeCandidates(
    CandidateScanResult& result,
    std::vector<GaussianCandidateEnvelope>* envelopes = nullptr) {
  if (envelopes == nullptr || envelopes->size() != result.candidates.size()) {
    // Indexed scans can already be in canonical order.
    if (!std::is_sorted(result.candidates.begin(), result.candidates.end(), candidateLess))
      std::sort(result.candidates.begin(), result.candidates.end(), candidateLess);
    const auto uniqueEnd =
        std::unique(result.candidates.begin(), result.candidates.end());
    result.duplicateCount =
        static_cast<std::size_t>(result.candidates.end() - uniqueEnd);
    result.candidates.erase(uniqueEnd, result.candidates.end());
    return;
  }
  const std::size_t n = result.candidates.size();
  if (!std::is_sorted(result.candidates.begin(), result.candidates.end(), candidateLess)) {
    std::vector<std::size_t> perm(n);
    for (std::size_t i = 0U; i < n; ++i) perm[i] = i;
    std::sort(perm.begin(), perm.end(), [&](std::size_t a, std::size_t b) {
      return candidateLess(result.candidates[a], result.candidates[b]);
    });
    std::vector<GatherSegmentCandidate> sortedCands;
    std::vector<GaussianCandidateEnvelope> sortedEnvs;
    sortedCands.reserve(n);
    sortedEnvs.reserve(n);
    for (const std::size_t idx : perm) {
      sortedCands.push_back(result.candidates[idx]);
      sortedEnvs.push_back((*envelopes)[idx]);
    }
    result.candidates = std::move(sortedCands);
    *envelopes = std::move(sortedEnvs);
  }
  std::size_t write = 0U;
  for (std::size_t read = 0U; read < n; ++read) {
    if (write > 0U && result.candidates[read] == result.candidates[write - 1U]) continue;
    if (write != read) {
      result.candidates[write] = result.candidates[read];
      (*envelopes)[write] = (*envelopes)[read];
    }
    ++write;
  }
  result.duplicateCount = n - write;
  result.candidates.resize(write);
  envelopes->resize(write);
}

CandidateScanResult scanAllCandidates(const FlatFanCache& cache,
                                      std::size_t sourceIndex) {
  const SourceFanRange& fan = cache.sourceRange(sourceIndex);
  const auto& rays = cache.rays();

  CandidateScanResult result;
  result.rayCount = fan.rayCount;
  result.candidates.reserve(fan.stepCount > fan.rayCount ? fan.stepCount - fan.rayCount : 0U);
  for (std::size_t localRay = 0U; localRay < fan.rayCount; ++localRay) {
    const std::size_t rayIndex = fan.rayOffset + localRay;
    const FlatRayInfo& ray = rays.at(rayIndex);
    if (ray.stepCount < 2U) {
      continue;
    }
    for (std::size_t rightIndex = 1U; rightIndex < ray.stepCount;
         ++rightIndex) {
      ++result.segmentCount;
      result.candidates.push_back(GatherSegmentCandidate{
          .rayIndex = rayIndex,
          .leftPointIndex = rightIndex - 1U,
          .rightPointIndex = rightIndex,
      });
    }
  }

  // Generation visits each segment exactly once in canonical ray/point order.
  result.exactCheckCount = result.segmentCount;
  return result;
}

std::size_t totalCandidateCapacity(const std::vector<CandidateScanResult>& scans) {
  std::size_t bytes = 0U;
  for (const auto& scan : scans)
    bytes += scan.candidates.capacity() * sizeof(GatherSegmentCandidate);
  return bytes;
}

// Ray-centred geometric beams: bounds of the normal projection over consecutive points of a ray, see
// buildNormalBlockIndex. A block covers the points [1 + k * kNormalBlockPoints, ...) of one ray.
constexpr std::size_t kNormalBlockPoints = 64U;
struct NormalBlock {
  double rangeMin{}, rangeMax{};   // range of the points
  double depthMin{}, depthMax{};   // depth of the points
  double slopeMin{}, slopeMax{};   // d(projected range)/d(target depth) of the points
  bool usable{false};              // every point is finite and has a usable normal
};

// The blocks of one source fan: blocks[rayBlockStart[localRay] + k] covers the points of that ray from
// 1 + k * kNormalBlockPoints. Absent (null) for beams that do not use them.
struct NormalBlockView {
  const NormalBlock* blocks{};
  const std::size_t* rayBlockStart{};
};

// The normal projection is affine in receiver depth. Cerveny's historical
// image parity depends on the active suffix, so enclose BOTH signs for every
// enabled image. This geometry-only union is conservative before physics.
// Ray-centred candidates for several targets in one pass over the fan. The envelope of a point depends on the
// target depth only, so each point is read once for the whole group of targets (the scan is bound by the memory
// traffic of the step pool) and the per-target arithmetic is exactly that of a single-target scan; every result
// is the list that scanning that target alone would give.
std::vector<CandidateScanResult> scanNormalCandidatesMulti(const FlatFanCache& cache,
    std::size_t sourceIndex, std::span<const double> ranges, std::span<const double> depths,
    NormalBlockView blockView = {}) {
  const std::size_t targets = ranges.size();
  std::vector<CandidateScanResult> results(targets);
  const auto& fan = cache.sourceRange(sourceIndex);
  for (CandidateScanResult& result : results) result.rayCount = fan.rayCount;
  const bool cerveny = cache.beamConfiguration().family == swift_ray::core::BeamFamily::CervenyGaussian;
  const std::size_t images = cerveny ? cache.beamConfiguration().imageCount : 1U;
  // Constants of the environment: evaluated once, not for every point, target and image.
  const double surfaceDepth = cache.environment().seaSurface().depth();
  const double seabedDepth = cache.environment().seabed().depth();
  const auto envelope = [&](const GeometryCore& point, double depth) {
    const swift_ray::core::Vec2 tangent = point.soundSpeed * point.slowness;
    const swift_ray::core::Vec2 normal{tangent.depth, -tangent.range};
    double low = std::numeric_limits<double>::infinity();
    double high = -low;
    for (std::size_t image = 0; image < images; ++image) {
      const double imageDepth = image == 0 ? point.position.depth : image == 1
          ? 2.0 * surfaceDepth - point.position.depth
          : 2.0 * seabedDepth - point.position.depth;
      const double offset = (depth - imageDepth) / normal.depth;
      for (int sign : {1, -1}) {
        if (!cerveny && sign == -1) continue;
        const double projected = point.position.range + offset * (sign * normal.range);
        if (!std::isfinite(projected)) return std::pair{-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
        low = std::min(low, projected);
        high = std::max(high, projected);
      }
    }
    return std::pair{low, high};
  };
  std::vector<std::pair<double, double>> previous(targets);
  std::vector<char> havePrevious(targets);
  // Targets in ascending range order: a point that can only matter to the targets whose range lies in a window is
  // tested against those alone (geometric beams).
  std::vector<std::size_t> rangeOrder(targets);
  for (std::size_t t = 0U; t < targets; ++t) rangeOrder[t] = t;
  std::stable_sort(rangeOrder.begin(), rangeOrder.end(), [&](std::size_t a, std::size_t b) { return ranges[a] < ranges[b]; });
  std::vector<double> sortedRanges(targets);
  bool finiteRanges = true;
  for (std::size_t i = 0U; i < targets; ++i) {
    sortedRanges[i] = ranges[rangeOrder[i]];
    finiteRanges = finiteRanges && std::isfinite(sortedRanges[i]);
  }
  const double shallowest = *std::min_element(depths.begin(), depths.end());
  const double deepest = *std::max_element(depths.begin(), depths.end());
  const double nearest = *std::min_element(ranges.begin(), ranges.end());
  const double farthestRange = *std::max_element(ranges.begin(), ranges.end());
  // The exact envelope of a geometric beam at one point (the plain scan's expression).
  const auto exactGeometric = [&](const GeometryCore& point, double depth) {
    const swift_ray::core::Vec2 tangent = point.soundSpeed * point.slowness;
    const swift_ray::core::Vec2 normal{tangent.depth, -tangent.range};
    const double projected = point.position.range + ((depth - point.position.depth) / normal.depth) * (1 * normal.range);
    return std::isfinite(projected) ? std::pair{projected, projected}
        : std::pair{-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
  };
  for (std::size_t rayIndex = fan.rayOffset; rayIndex < fan.rayOffset + fan.rayCount; ++rayIndex) {
    const auto& ray = cache.rays()[rayIndex];
    if (ray.stepCount < 2) continue;
    const auto* points = cache.stepsPool().data() + ray.stepOffset;
    // Geometric beams: the previous point's projection (approximate, see below) and which point it came from. A
    // near-horizontal first point starts from the fixed span {1e10, 1e10}, as in the plain scan.
    std::size_t previousIndex = 0U;
    const bool fixedStart = !cerveny && std::abs(points[0].soundSpeed * points[0].slowness.range) < 1e-6;
    double previousMargin = 0.0;
    // Bounds of the previous point's projections over the whole group (the projection is monotone in depth, so
    // the extremes sit at the shallowest and deepest target), and (Cerveny) whether previous[] is out of date
    // because the last points were rejected for the whole group at once.
    double previousLow = 1e10, previousHigh = 1e10;
    // Geometric beams: the previous point's projection is p(d) = previousRange + (d - previousDepth) * previousSlope for
    // target depth d, computed when needed, except that the fixed start of a near-horizontal first point projects to 1e10.
    double previousRange = 0.0, previousDepth = 0.0, previousSlope = 0.0;
    bool previousStale = false;        // Cerveny: previous[] is out of date because the last points were rejected for the whole group
    bool groupHavePrevious = false;   // Cerveny: every target has a previous envelope (the first point never tests)
    for (std::size_t t = 0U; t < targets; ++t) {
      results[t].segmentCount += ray.stepCount - 1;
      havePrevious[t] = !cerveny;
      previous[t] = envelope(points[0], depths[t]);
      if (!cerveny && std::abs(points[0].soundSpeed * points[0].slowness.range) < 1e-6)
        previous[t] = {1e10, 1e10};
    }
    if (!cerveny) {
      if (!fixedStart) {
        const swift_ray::core::Vec2 tangent0 = points[0].soundSpeed * points[0].slowness;
        const double slope0 = tangent0.depth / -tangent0.range;
        previousRange = points[0].position.range;
        previousDepth = points[0].position.depth;
        previousSlope = slope0;
        previousLow = points[0].position.range + (shallowest - points[0].position.depth) * slope0;
        previousHigh = points[0].position.range + (deepest - points[0].position.depth) * slope0;
        if (previousLow > previousHigh) std::swap(previousLow, previousHigh);
        const double farthest0 = std::max(std::abs(shallowest - points[0].position.depth), std::abs(deepest - points[0].position.depth));
        previousMargin = 1e-12 * (std::abs(points[0].position.range) + farthest0 * std::abs(slope0)) + 1e-9;
      }
    }
    const NormalBlock* rayBlocks = blockView.blocks != nullptr && !cerveny
        ? blockView.blocks + blockView.rayBlockStart[rayIndex - fan.rayOffset] : nullptr;
    for (std::size_t right = 1; right < ray.stepCount; ++right) {
      if (rayBlocks != nullptr && (right - 1U) % kNormalBlockPoints == 0U) {
        // Whole-block rejection: the projections of the points of the block lie, for any target depth of the group,
        // beyond every target range (and beyond the previous point's), by more than the margin used below. Then
        // each whole-group rejection of the points inside the block would have succeeded, so they only advance
        // the previous-point state, which is set from the last point of the block exactly as that rejection does.
        const NormalBlock& block = rayBlocks[(right - 1U) / kNormalBlockPoints];
        if (block.usable && std::isfinite(previousLow) && std::isfinite(previousHigh)) {
          const double depthLow = shallowest - block.depthMax, depthHigh = deepest - block.depthMin;
          const double p1 = depthLow * block.slopeMin, p2 = depthLow * block.slopeMax;
          const double p3 = depthHigh * block.slopeMin, p4 = depthHigh * block.slopeMax;
          const double productMin = std::min(std::min(p1, p2), std::min(p3, p4));
          const double productMax = std::max(std::max(p1, p2), std::max(p3, p4));
          const double low = block.rangeMin + productMin, high = block.rangeMax + productMax;
          // Rounding of the bounds and of the point values is far below 1e-12 of the magnitudes involved.
          const double slack = 1e-12 * (std::abs(block.rangeMin) + std::abs(block.rangeMax) + std::abs(productMin) +
                                        std::abs(productMax)) + 1e-9;
          const double farthestDepth = std::max(std::max(std::abs(shallowest - block.depthMin), std::abs(shallowest - block.depthMax)),
                                                std::max(std::abs(deepest - block.depthMin), std::abs(deepest - block.depthMax)));
          const double blockMargin = 2e-12 * (std::max(std::abs(block.rangeMin), std::abs(block.rangeMax)) +
              farthestDepth * std::max(std::abs(block.slopeMin), std::abs(block.slopeMax))) + 2e-9;
          const double both = std::max(blockMargin, previousMargin);
          if (std::isfinite(low) && std::isfinite(high) && std::isfinite(both) &&
              (farthestRange < std::min(previousLow, low - slack) - both || nearest > std::max(previousHigh, high + slack) + both)) {
            const std::size_t last = std::min(right + kNormalBlockPoints, ray.stepCount) - 1U;
            const GeometryCore& point = points[last];
            const swift_ray::core::Vec2 tangent = point.soundSpeed * point.slowness;
            const double slope = tangent.depth / -tangent.range;
            const double farthest = std::max(std::abs(shallowest - point.position.depth), std::abs(deepest - point.position.depth));
            double nowLow = point.position.range + (shallowest - point.position.depth) * slope;
            double nowHigh = point.position.range + (deepest - point.position.depth) * slope;
            if (nowLow > nowHigh) std::swap(nowLow, nowHigh);
            previousLow = nowLow;
            previousHigh = nowHigh;
            previousMargin = 1e-12 * (std::abs(point.position.range) + farthest * std::abs(slope)) + 1e-9;
            previousIndex = last;
            previousRange = point.position.range;
            previousDepth = point.position.depth;
            previousSlope = slope;
            right = last;
            continue;
          }
        }
      }
      const double normalDepth = -points[right].soundSpeed * points[right].slowness.range;
      if (std::abs(normalDepth) < (cerveny ? std::numeric_limits<double>::epsilon() : 1e-10)) continue;
      if (!cerveny) {
        // Geometric beams have a single projection per point, linear in the target depth:
        //   p = r + (d - z) * K,  K = normal.range / normal.depth  (the exact scan divides first and multiplies after).
        // K is shared by all targets, so a target is first tested with that approximation. It is rejected only when
        // its range lies outside the approximate span of the two points by more than a margin that exceeds the
        // rounding error of the approximation by orders of magnitude (1e-12 of the magnitudes involved plus
        // 1e-9 m, against about 4e-16); everything else, and anything non-finite, is decided with the exact
        // expressions of the plain scan, so the candidate lists are identical.
        const GeometryCore& point = points[right];
        const swift_ray::core::Vec2 tangent = point.soundSpeed * point.slowness;
        const double normalRange = tangent.depth;
        const double normalDepthComponent = -tangent.range;
        const double slope = normalRange / normalDepthComponent;
        const double farthest = std::max(std::abs(shallowest - point.position.depth), std::abs(deepest - point.position.depth));
        const double margin = 1e-12 * (std::abs(point.position.range) + farthest * std::abs(slope)) + 1e-9;
        const double both = std::max(margin, previousMargin);
        // Window of target ranges: the projection of both points, for every target depth of the group, lies between
        // the bounds at the shallowest and deepest target (the rounded projection is monotone in depth). A target
        // whose range is beyond the margin outside the union of the two points' bounds is therefore rejected by its
        // own test below as well, so only the targets inside the window are tested; the others just advance.
        double nowLow = point.position.range + (shallowest - point.position.depth) * slope;
        double nowHigh = point.position.range + (deepest - point.position.depth) * slope;
        if (nowLow > nowHigh) std::swap(nowLow, nowHigh);
        std::size_t firstSorted = 0U, lastSorted = targets;
        if (finiteRanges && std::isfinite(nowLow) && std::isfinite(nowHigh) &&
            std::isfinite(previousLow) && std::isfinite(previousHigh)) {
          const double windowLow = std::min(previousLow, nowLow) - both;
          const double windowHigh = std::max(previousHigh, nowHigh) + both;
          if (farthestRange < windowLow || nearest > windowHigh) {
            lastSorted = 0U;
          } else {
            firstSorted = static_cast<std::size_t>(std::lower_bound(sortedRanges.begin(), sortedRanges.end(), windowLow) - sortedRanges.begin());
            lastSorted = static_cast<std::size_t>(std::upper_bound(sortedRanges.begin(), sortedRanges.end(), windowHigh) - sortedRanges.begin());
          }
        }
        const bool sentinelBefore = previousIndex == 0U && fixedStart;
        for (std::size_t i = firstSorted; i < lastSorted; ++i) {
          const std::size_t t = rangeOrder[i];
          const double before = sentinelBefore ? 1e10 : previousRange + (depths[t] - previousDepth) * previousSlope;
          const double now = point.position.range + (depths[t] - point.position.depth) * slope;
          const bool decidedOutside = std::isfinite(now) && std::isfinite(before) &&
              (ranges[t] < std::min(before, now) - both || ranges[t] > std::max(before, now) + both);
          if (!decidedOutside) {
            const auto exactBefore = sentinelBefore ? std::pair{1e10, 1e10} : exactGeometric(points[previousIndex], depths[t]);
            const auto exactNow = exactGeometric(point, depths[t]);
            if (ranges[t] >= std::min(exactBefore.first, exactNow.first) &&
                ranges[t] <= std::max(exactBefore.second, exactNow.second)) {
              results[t].candidates.push_back({rayIndex, right - 1, right});
            }
          }
        }
        previousMargin = margin;
        previousLow = nowLow;
        previousHigh = nowHigh;
        previousIndex = right;
        previousRange = point.position.range;
        previousDepth = point.position.depth;
        previousSlope = slope;
        continue;
      }
      // Whole-group rejection, exact (no margin): each image's projection is monotone in the target depth, also
      // after rounding, so every target's envelope lies inside [low, high] taken at the shallowest and deepest
      // depth. When all target ranges are outside the union of the two points' bounds, no target would test true.
      double currentLow = 0.0, currentHigh = 0.0;
      if (targets > 1U) {
        const auto shallow = envelope(points[right], shallowest);
        const auto deep = envelope(points[right], deepest);
        currentLow = std::min(shallow.first, deep.first);
        currentHigh = std::max(shallow.second, deep.second);
        if (groupHavePrevious && (farthestRange < std::min(previousLow, currentLow) ||
                                   nearest > std::max(previousHigh, currentHigh))) {
          previousStale = true;
          previousLow = currentLow;
          previousHigh = currentHigh;
          previousIndex = right;
          continue;
        }
      }
      if (previousStale) {
        for (std::size_t t = 0U; t < targets; ++t) previous[t] = envelope(points[previousIndex], depths[t]);
        previousStale = false;
      }
      for (std::size_t t = 0U; t < targets; ++t) {
        const auto current = envelope(points[right], depths[t]);
        if (havePrevious[t] && ranges[t] >= std::min(previous[t].first, current.first) &&
            ranges[t] <= std::max(previous[t].second, current.second)) {
          results[t].candidates.push_back({rayIndex, right - 1, right});
        }
        previous[t] = current;
        havePrevious[t] = true;
      }
      groupHavePrevious = true;
      previousLow = currentLow;
      previousHigh = currentHigh;
      previousIndex = right;
    }
  }
#ifdef SWIFT_RAY_VERIFY_SCAN
  // Self-check (build with -DSWIFT_RAY_VERIFY_SCAN): recompute every target with the plain exact scan, one target at
  // a time, and require the very same candidate list.
  for (std::size_t t = 0U; t < targets; ++t) {
    std::vector<GatherSegmentCandidate> reference;
    for (std::size_t rayIndex = fan.rayOffset; rayIndex < fan.rayOffset + fan.rayCount; ++rayIndex) {
      const auto& ray = cache.rays()[rayIndex];
      if (ray.stepCount < 2) continue;
      const auto* points = cache.stepsPool().data() + ray.stepOffset;
      bool havePreviousReference = !cerveny;
      auto previousReference = envelope(points[0], depths[t]);
      if (!cerveny && std::abs(points[0].soundSpeed * points[0].slowness.range) < 1e-6) previousReference = {1e10, 1e10};
      for (std::size_t right = 1; right < ray.stepCount; ++right) {
        const double normalDepth = -points[right].soundSpeed * points[right].slowness.range;
        if (std::abs(normalDepth) < (cerveny ? std::numeric_limits<double>::epsilon() : 1e-10)) continue;
        const auto current = envelope(points[right], depths[t]);
        if (havePreviousReference && ranges[t] >= std::min(previousReference.first, current.first) &&
            ranges[t] <= std::max(previousReference.second, current.second))
          reference.push_back({rayIndex, right - 1, right});
        previousReference = current;
        havePreviousReference = true;
      }
    }
    if (reference != results[t].candidates)
      throw std::logic_error("ray-centred candidate scan differs from the plain exact scan");
  }
#endif
  for (CandidateScanResult& result : results) result.exactCheckCount = result.segmentCount;
  return results;   // each already sorted and unique, including repeated crossings
}

CandidateScanResult scanNormalCandidates(const FlatFanCache& cache,
    std::size_t sourceIndex, double range, double depth, NormalBlockView blockView = {}) {
  return std::move(scanNormalCandidatesMulti(cache, sourceIndex, std::span(&range, 1U), std::span(&depth, 1U), blockView).front());
}

// Stabbing index over the half-open range interval [minimum, maximum) of every segment of one source fan.
// A uniform bucket grid replaces the former interval tree: building is linear counting passes instead of
// an nth_element and two sorts per node, and a query scans one bucket plus the (rare) wide intervals. The
// reported set is exactly {minimum <= r < maximum}; candidate order is restored by normalizeCandidates.
//
// The index keeps no copy of the intervals (40 bytes per segment, as much as the quadrature pool): an entry is the
// pool index of the right point of a segment, and the interval is recomputed from the two points with the
// expressions of the original construction (forEachIndexedInterval). Cartesian geometric Hat and Gaussian carry
// the left range across skipped micro-segments; those few segments are listed in `leftRange`.
struct SourceRangeIndex {
  std::vector<NormalBlock> blocks;            // ray-centred geometric beams only (the other members stay empty)
  std::vector<std::size_t> rayBlockStart;     // rayCount + 1 offsets into blocks
  std::vector<std::uint32_t> bucketStart;    // bucketCount + 1 offsets into bucketEntries
  std::vector<std::uint32_t> bucketEntries;  // pool index of the right point of each segment, grouped by bucket
  std::vector<std::uint32_t> wide;           // non-finite or many-bucket intervals, checked by every query
  std::vector<std::pair<std::uint32_t, double>> leftRange;  // carried geometric left ranges, sorted by pool index
  double lowest{};
  double width{1.0};
  std::size_t bucketCount{};
  std::size_t rayCount{};
  std::size_t segmentCount{};
};

std::size_t rangeIndexBytes(const SourceRangeIndex& index) {
  return sizeof(index) +
      index.blocks.capacity() * sizeof(NormalBlock) + index.rayBlockStart.capacity() * sizeof(std::size_t) +
      index.leftRange.capacity() * sizeof(std::pair<std::uint32_t, double>) +
      (index.bucketStart.capacity() + index.bucketEntries.capacity() + index.wide.capacity()) *
          sizeof(std::uint32_t);
}

NormalBlockView normalBlockViewOf(const SourceRangeIndex& index) {
  return index.blocks.empty() ? NormalBlockView{} : NormalBlockView{index.blocks.data(), index.rayBlockStart.data()};
}

constexpr std::size_t kMaxIndexBuckets = std::size_t{1} << 22;
constexpr std::size_t kMaxBucketsPerInterval = 64U;

// Calls visit(rightPoolIndex, minimum, maximum, carriedLeftRange, adjacentLeftRange) for every segment of the fan the
// original interval construction kept (Cartesian geometric beams skip micro-segments; degenerate and NaN intervals are dropped),
// in ray-major order. This is the single place the intervals are derived, so the build passes and the query agree.
template <class Visit>
void forEachIndexedInterval(const FlatFanCache& cache, const SourceFanRange& fan, Visit&& visit) {
  const auto& rays = cache.rays();
  const auto& steps = cache.stepsPool();
  const bool widenRight = cartesianCerveny(cache);
  for (std::size_t localRay = 0U; localRay < fan.rayCount; ++localRay) {
    const FlatRayInfo& ray = rays.at(fan.rayOffset + localRay);
    if (ray.stepCount < 2U) continue;
    const FlatRayStep* raySteps = steps.data() + ray.stepOffset;
    GatherRangeBounds traversal(cache.beamConfiguration().family, raySteps[0].position.range);
    for (std::size_t rightIndex = 1U; rightIndex < ray.stepCount; ++rightIndex) {
      const auto bounds = traversal.advance(raySteps[rightIndex - 1U].position, raySteps[rightIndex].position);
      if (!bounds) continue;
      const double minimum = bounds->first;
      double maximum = bounds->second;
      if (widenRight) maximum = std::nextafter(maximum, std::numeric_limits<double>::infinity());
      // Degenerate and NaN intervals cannot satisfy the exact half-open test.
      if (!(minimum < maximum)) continue;
      visit(ray.stepOffset + rightIndex, minimum, maximum, traversal.lastLeftRange(),
            raySteps[rightIndex - 1U].position.range);
    }
  }
}

void buildBuckets(const FlatFanCache& cache, const SourceFanRange& fan, SourceRangeIndex& index) {
  if (cache.stepsPool().size() >= std::numeric_limits<std::uint32_t>::max())
    throw std::length_error("Gather range index exceeds 2^32 segments");
  double lowest = std::numeric_limits<double>::infinity();
  double highest = -std::numeric_limits<double>::infinity();
  double totalLength = 0.0;
  std::size_t finiteCount = 0U;
  forEachIndexedInterval(cache, fan, [&](std::size_t, double minimum, double maximum, double, double) {
    if (!std::isfinite(minimum) || !std::isfinite(maximum)) return;
    lowest = std::min(lowest, minimum);
    highest = std::max(highest, maximum);
    totalLength += maximum - minimum;
    ++finiteCount;
  });
  if (finiteCount != 0U) {
    // About one bucket per mean interval length: most segments fall into one or two buckets.
    double width = totalLength / static_cast<double>(finiteCount);
    width = std::max(width, (highest - lowest) / static_cast<double>(kMaxIndexBuckets - 1U));
    if (!(width > 0.0) || !std::isfinite(width)) width = 1.0;
    index.lowest = lowest;
    index.width = width;
    index.bucketCount = static_cast<std::size_t>(std::floor((highest - lowest) / width)) + 1U;
  }
  const auto bucketOf = [&](double range) -> std::size_t {
    const double position = std::floor((range - index.lowest) / index.width);
    return position <= 0.0 ? 0U
         : position >= static_cast<double>(index.bucketCount - 1U) ? index.bucketCount - 1U
         : static_cast<std::size_t>(position);
  };
  index.bucketStart.assign(index.bucketCount + 1U, 0U);
  // The bucket span of an interval is a pure function of the points, so the counting and the filling pass derive it
  // again instead of keeping a span per segment.
  constexpr std::size_t kWide = std::numeric_limits<std::size_t>::max();
  const auto bucketSpan = [&](double minimum, double maximum) -> std::pair<std::size_t, std::size_t> {
    if (!std::isfinite(minimum) || !std::isfinite(maximum)) return {kWide, kWide};
    const std::size_t first = bucketOf(minimum);
    const std::size_t last = bucketOf(maximum);
    if (last - first + 1U > kMaxBucketsPerInterval) return {kWide, kWide};
    return {first, last};
  };
  std::uint64_t entryCount = 0U;
  forEachIndexedInterval(cache, fan, [&](std::size_t right, double minimum, double maximum,
                                         double carriedLeft, double adjacentLeft) {
    if (std::bit_cast<std::uint64_t>(carriedLeft) != std::bit_cast<std::uint64_t>(adjacentLeft))
      index.leftRange.emplace_back(static_cast<std::uint32_t>(right), carriedLeft);
    const auto [first, last] = bucketSpan(minimum, maximum);
    if (first == kWide) {
      index.wide.push_back(static_cast<std::uint32_t>(right));
      return;
    }
    for (std::size_t b = first; b <= last; ++b) ++index.bucketStart[b + 1U];
    entryCount += last - first + 1U;
  });
  if (entryCount >= std::numeric_limits<std::uint32_t>::max())
    throw std::length_error("Gather range index exceeds 2^32 segments");
  for (std::size_t b = 0U; b < index.bucketCount; ++b) index.bucketStart[b + 1U] += index.bucketStart[b];
  index.bucketEntries.resize(index.bucketStart[index.bucketCount]);
  std::vector<std::uint32_t> fill(index.bucketStart.begin(), index.bucketStart.end() - 1);
  forEachIndexedInterval(cache, fan, [&](std::size_t right, double minimum, double maximum, double, double) {
    const auto [first, last] = bucketSpan(minimum, maximum);
    if (first == kWide) return;
    for (std::size_t b = first; b <= last; ++b) index.bucketEntries[fill[b]++] = static_cast<std::uint32_t>(right);
  });
  index.leftRange.shrink_to_fit();
}

// The ray-centred candidate scan of a geometric beam reads every point of the fan for every group of waypoints,
// although the normal of a point projects to a range that is far from the waypoints for most of the fan. The
// bounds of the projection over a block of consecutive points (interval arithmetic on the range, depth and slope of
// the points) let the scan skip a block when no waypoint of the group can lie between the projections of its points.
std::shared_ptr<const SourceRangeIndex> buildNormalBlockIndex(
    const FlatFanCache& cache, std::size_t sourceIndex) {
  const SourceFanRange& fan = cache.sourceRange(sourceIndex);
  auto index = std::make_shared<SourceRangeIndex>();
  index->rayCount = fan.rayCount;
  index->rayBlockStart.assign(fan.rayCount + 1U, 0U);
  if (cache.beamConfiguration().family == swift_ray::core::BeamFamily::CervenyGaussian) return index;
  const auto& rays = cache.rays();
  const auto& steps = cache.stepsPool();
  for (std::size_t localRay = 0U; localRay < fan.rayCount; ++localRay) {
    index->rayBlockStart[localRay] = index->blocks.size();
    const FlatRayInfo& ray = rays.at(fan.rayOffset + localRay);
    if (ray.stepCount < 2U) continue;
    const FlatRayStep* points = steps.data() + ray.stepOffset;
    for (std::size_t first = 1U; first < ray.stepCount; first += kNormalBlockPoints) {
      const std::size_t last = std::min(first + kNormalBlockPoints, ray.stepCount);
      NormalBlock block{.rangeMin = std::numeric_limits<double>::infinity(), .rangeMax = -std::numeric_limits<double>::infinity(),
          .depthMin = std::numeric_limits<double>::infinity(), .depthMax = -std::numeric_limits<double>::infinity(),
          .slopeMin = std::numeric_limits<double>::infinity(), .slopeMax = -std::numeric_limits<double>::infinity(), .usable = true};
      for (std::size_t i = first; i < last && block.usable; ++i) {
        const swift_ray::core::Vec2 tangent = points[i].soundSpeed * points[i].slowness;
        // The scan skips a point whose normal depth component is below 1e-10 without touching its state.
        if (std::abs(-points[i].soundSpeed * points[i].slowness.range) < 1e-10) { block.usable = false; break; }
        const double slope = tangent.depth / -tangent.range;
        const double range = points[i].position.range, depth = points[i].position.depth;
        if (!std::isfinite(range) || !std::isfinite(depth) || !std::isfinite(slope)) { block.usable = false; break; }
        block.rangeMin = std::min(block.rangeMin, range);
        block.rangeMax = std::max(block.rangeMax, range);
        block.depthMin = std::min(block.depthMin, depth);
        block.depthMax = std::max(block.depthMax, depth);
        block.slopeMin = std::min(block.slopeMin, slope);
        block.slopeMax = std::max(block.slopeMax, slope);
      }
      index->blocks.push_back(block);
    }
  }
  index->rayBlockStart[fan.rayCount] = index->blocks.size();
  return index;
}

std::shared_ptr<const SourceRangeIndex> buildSourceRangeIndex(
    const FlatFanCache& cache, std::size_t sourceIndex) {
  if (cache.beamConfiguration().coordinates == swift_ray::core::CervenyCoordinateSystem::RayCentered)
    return buildNormalBlockIndex(cache, sourceIndex);
  const SourceFanRange& fan = cache.sourceRange(sourceIndex);
  const auto& rays = cache.rays();

  std::size_t totalSegmentCount = 0U;
  for (std::size_t localRay = 0U; localRay < fan.rayCount; ++localRay) {
    const FlatRayInfo& ray = rays.at(fan.rayOffset + localRay);
    if (ray.stepCount >= 2U) totalSegmentCount += ray.stepCount - 1U;
  }

  auto index = std::make_shared<SourceRangeIndex>();
  index->rayCount = fan.rayCount;
  index->segmentCount = totalSegmentCount;
  buildBuckets(cache, fan, *index);
  return index;
}

[[nodiscard]] std::optional<double> minimumPositiveFrequency(
    std::span<const double> frequenciesHz) noexcept {
  std::optional<double> minFreq;
  for (const double f : frequenciesHz) {
    if (std::isfinite(f) && f > 0.0) {
      if (!minFreq || f < *minFreq) minFreq = f;
    }
  }
  return minFreq;
}

[[nodiscard]] GaussianCandidateEnvelope computeGaussianCandidateEnvelope(
    const FlatRayStep& left, const FlatRayStep& right, double leftQ, double rightQ,
    double q0, double targetRange, double targetDepth) noexcept {
  constexpr double kBeamWindow = 4.0;
  const swift_ray::core::Vec2 segment = right.position - left.position;
  const double segmentLength = norm(segment);
  if (!(segmentLength > 0.0) || !std::isfinite(segmentLength)) return {};
  const auto frame = swift_ray::core::geometricSegmentFrame(segment, segmentLength);
  const swift_ray::core::Vec2 offset{targetRange - left.position.range, targetDepth - left.position.depth};
  const auto local = swift_ray::core::cartesianGeometricReceiver(
      offset, frame.tangent, frame.normal, segmentLength, leftQ, rightQ);
  const double geometricSigma = swift_ray::core::cartesianGeometricRadius(local.q, q0);
  if (!std::isfinite(local.normalOffset) || !std::isfinite(geometricSigma) ||
      !std::isfinite(left.soundSpeed) || left.soundSpeed <= 0.0)
    return {};
  return GaussianCandidateEnvelope{
      .normalOffset = local.normalOffset,
      .leftSoundSpeed = left.soundSpeed,
      .alwaysKeep = local.normalOffset < kBeamWindow * geometricSigma,
      .alwaysReject = false,
  };
}

[[nodiscard]] bool gaussianEnvelopeRejectsAtFrequency(
    const GaussianCandidateEnvelope& env, double frequencyHz) noexcept {
  if (env.alwaysReject) return true;
  if (env.alwaysKeep) return false;
  constexpr double kBeamWindow = 4.0;
  const double wavelengthSigma = std::numbers::pi * (env.leftSoundSpeed / frequencyHz);
  if (!std::isfinite(wavelengthSigma)) return false;
  return env.normalOffset >= kBeamWindow * wavelengthSigma;
}

// Conservative upper-bound support check for Cartesian geometric Gaussian beams across all frequencies >= minFrequencyHz.
// For every f >= minFrequencyHz, broadeningSigma(f) <= wavelengthSigma(f) <= pi * (c_left / minFrequencyHz), so
// sigma1(f) <= max(|q / q0|, pi * (c_left / minFrequencyHz)). Rejecting when normalOffset >= 4 * sigmaUpper
// never discards any segment that evaluateGaussianCandidate could accept at any f >= minFrequencyHz.
[[nodiscard]] bool gaussianNormalExceedsUpperBound(
    const FlatRayStep& left, const FlatRayStep& right, double leftQ, double rightQ,
    double q0, double targetRange, double targetDepth, double minFrequencyHz) noexcept {
  const auto env = computeGaussianCandidateEnvelope(left, right, leftQ, rightQ, q0, targetRange, targetDepth);
  return gaussianEnvelopeRejectsAtFrequency(env, minFrequencyHz);
}

void queryRangeIndex(const FlatFanCache& cache, const SourceFanRange& fan, const SourceRangeIndex& index,
                     double targetRangeMeters, std::vector<GatherSegmentCandidate>& candidates,
                     std::size_t& examinedCount,
                     std::optional<double> targetDepthMeters,
                     std::optional<double> minFrequencyHz,
                     std::size_t& supportCheckCount,
                     std::size_t& supportRejectedCount,
                     std::vector<GaussianCandidateEnvelope>* gaussianEnvelopes = nullptr) {
  const auto& rays = cache.rays();
  const FlatRayStep* steps = cache.stepsPool().data();
  const bool widenRight = cartesianCerveny(cache);
  const bool gaussianPrescreen =
      cache.beamConfiguration().family == swift_ray::core::BeamFamily::GeometricGaussian &&
      cache.beamConfiguration().coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian &&
      targetDepthMeters.has_value() && std::isfinite(*targetDepthMeters) &&
      minFrequencyHz.has_value() && std::isfinite(*minFrequencyHz) && *minFrequencyHz > 0.0;
  const double q0 = gaussianPrescreen ? (fan.sourceSoundSpeed / fan.launchAngleStep) : 0.0;
  const auto firstRay = rays.begin() + static_cast<std::ptrdiff_t>(fan.rayOffset);
  const auto lastRay = firstRay + static_cast<std::ptrdiff_t>(fan.rayCount);
  // Reconstruct the indexed interval, including the carried left range for Cartesian geometric beams and the
  // widened upper endpoint for Cartesian Cerveny.
  const auto collect = [&](std::uint32_t right) {
    double left = steps[right - 1U].position.range;
    if (!index.leftRange.empty()) {
      const auto carried = std::lower_bound(index.leftRange.begin(), index.leftRange.end(), right,
          [](const std::pair<std::uint32_t, double>& entry, std::uint32_t value) { return entry.first < value; });
      if (carried != index.leftRange.end() && carried->first == right) left = carried->second;
    }
    const double rightRange = steps[right].position.range;
    const double minimum = std::min(left, rightRange);
    double maximum = std::max(left, rightRange);
    if (widenRight) maximum = std::nextafter(maximum, std::numeric_limits<double>::infinity());
    if (minimum <= targetRangeMeters && targetRangeMeters < maximum) {
      ++examinedCount;
      if (gaussianPrescreen) {
        ++supportCheckCount;
        const auto env = computeGaussianCandidateEnvelope(
            steps[right - 1U], steps[right],
            cache.q1At(right - 1U), cache.q1At(right), q0,
            targetRangeMeters, *targetDepthMeters);
        if (gaussianEnvelopeRejectsAtFrequency(env, *minFrequencyHz)) {
          ++supportRejectedCount;
          return;
        }
        if (gaussianEnvelopes != nullptr) {
          gaussianEnvelopes->push_back(env);
        }
      }
      // The ray holding point right - 1 (every ray has at least one point, so the offsets increase strictly).
      const auto owner = std::upper_bound(firstRay, lastRay, static_cast<std::size_t>(right - 1U),
          [](std::size_t value, const FlatRayInfo& ray) { return value < ray.stepOffset; }) - 1;
      const std::size_t leftIndex = static_cast<std::size_t>(right) - 1U - owner->stepOffset;
      candidates.push_back(GatherSegmentCandidate{
          .rayIndex = static_cast<std::size_t>(owner - rays.begin()),
          .leftPointIndex = leftIndex,
          .rightPointIndex = leftIndex + 1U,
      });
    }
  };
  if (index.bucketCount != 0U) {
    const double position = std::floor((targetRangeMeters - index.lowest) / index.width);
    if (position >= 0.0) {
      const std::size_t bucket = position >= static_cast<double>(index.bucketCount - 1U)
          ? index.bucketCount - 1U : static_cast<std::size_t>(position);
      for (std::uint32_t k = index.bucketStart[bucket]; k < index.bucketStart[bucket + 1U]; ++k)
        collect(index.bucketEntries[k]);
    }
  }
  for (const std::uint32_t entry : index.wide) collect(entry);
}

CandidateScanResult queryIndexedCandidates(const FlatFanCache& cache,
                                           std::size_t sourceIndex,
                                           double targetRangeMeters,
                                           const SourceRangeIndex& index,
                                           std::optional<double> targetDepthMeters = std::nullopt,
                                           std::optional<double> minFrequencyHz = std::nullopt,
                                           std::vector<GaussianCandidateEnvelope>* gaussianEnvelopes = nullptr) {
  CandidateScanResult result;
  result.rayCount = index.rayCount;
  result.segmentCount = index.segmentCount;
  if (std::isnan(targetRangeMeters)) {
    return result;
  }

  std::size_t indexHitCount = 0U;
  queryRangeIndex(cache, cache.sourceRange(sourceIndex), index, targetRangeMeters, result.candidates, indexHitCount,
                  targetDepthMeters, minFrequencyHz, result.supportCheckCount, result.supportRejectedCount,
                  gaussianEnvelopes);
  result.indexHitCount = indexHitCount;

  // Recheck Hat with the same effective half-open interval used for contributions. Its lower or upper endpoint
  // can be the last retained point's range after skipping a micro-segment.
  const auto family = cache.beamConfiguration().family;
  const auto& rays = cache.rays();
  const auto& steps = cache.stepsPool();
  const auto exactEnd = std::remove_if(
      result.candidates.begin(), result.candidates.end(),
      [&](const GatherSegmentCandidate& candidate) {
        // The bucket query already tested the exact carried interval for Gaussian.
        if (family == swift_ray::core::BeamFamily::GeometricGaussian) return false;
        ++result.exactCheckCount;
        if (family == swift_ray::core::BeamFamily::GeometricHat)
          return !hatSegmentContains(cache, candidate.rayIndex, candidate.leftPointIndex, targetRangeMeters);
        const FlatRayInfo& ray = rays.at(candidate.rayIndex);
        const FlatRayStep* raySteps = steps.data() + ray.stepOffset;
        return !candidateContains(cache, raySteps[candidate.leftPointIndex],
                                      raySteps[candidate.rightPointIndex],
                                      targetRangeMeters);
      });
  result.candidates.erase(exactEnd, result.candidates.end());
  normalizeCandidates(result, gaussianEnvelopes);
  (void)sourceIndex;
  return result;
}

struct CacheIdentity {
  std::uint64_t geometryGeneration{};
  const FlatRayInfo* raysData{};
  const FlatRayStep* stepsData{};
  std::size_t rayCount{};
  std::size_t stepCount{};
  std::size_t sourceCount{};

  friend bool operator==(const CacheIdentity&, const CacheIdentity&) = default;
};

CacheIdentity identifyCache(const FlatFanCache& cache) noexcept {
  return CacheIdentity{
      .geometryGeneration = cache.geometryGeneration(),
      .raysData = cache.rays().data(),
      .stepsData = cache.stepsPool().data(),
      .rayCount = cache.rays().size(),
      .stepCount = cache.stepsPool().size(),
      .sourceCount = cache.sourceCount(),
  };
}

// Compact per-shard resident key: activeCache and residentGeneration are owned
// once per CacheShard (cleared on cache/generation rebind), and Cerveny beam
// configurations are interned to a small integer beamId (0 = base physical/event).
struct ShardEntryKey {
  std::size_t rayIndex{};
  std::uint64_t frequencyBits{};
  std::uint64_t physicsGeneration{};
  std::uint32_t beamId{};
  bool eventPrefix{false};

  friend bool operator==(const ShardEntryKey&, const ShardEntryKey&) = default;
};
static_assert(sizeof(ShardEntryKey) == 32U,
              "ShardEntryKey keeps per-entry hash directory overhead compact");

struct FlightKey {
  CacheIdentity cache;
  std::uint64_t residentGeneration{};
  ShardEntryKey entry;

  friend bool operator==(const FlightKey&, const FlightKey&) = default;
};

std::size_t mixHash(std::size_t seed, std::size_t value) noexcept {
  constexpr std::size_t kMagic =
      sizeof(std::size_t) == 8U ? 0x9e3779b97f4a7c15ULL : 0x9e3779b9UL;
  return seed ^ (value + kMagic + (seed << 6U) + (seed >> 2U));
}

std::size_t finalizeHash(std::size_t value) noexcept {
  if constexpr (sizeof(std::size_t) == 8U) {
    value ^= value >> 33U;
    value *= 0xff51afd7ed558ccdULL;
    value ^= value >> 33U;
    value *= 0xc4ceb9fe1a85ec53ULL;
    value ^= value >> 33U;
  } else {
    value ^= value >> 16U;
    value *= 0x85ebca6bUL;
    value ^= value >> 13U;
    value *= 0xc2b2ae35UL;
    value ^= value >> 16U;
  }
  return value;
}

std::size_t shardBaseHash(const ShardEntryKey& key) noexcept {
  std::size_t result = mixHash(key.physicsGeneration, key.rayIndex);
  result = mixHash(result, static_cast<std::size_t>(key.frequencyBits));
  result = mixHash(result, static_cast<std::size_t>(key.eventPrefix));
  return result;
}

struct ShardEntryKeyHash {
  std::size_t operator()(const ShardEntryKey& key) const noexcept {
    std::size_t result = shardBaseHash(key);
    if (key.beamId != 0U) {
      result = mixHash(result, static_cast<std::size_t>(key.beamId));
    }
    return finalizeHash(result);
  }
};

struct FlightKeyHash {
  std::size_t operator()(const FlightKey& key) const noexcept {
    std::size_t result = mixHash(
        key.residentGeneration,
        static_cast<std::size_t>(key.cache.geometryGeneration));
    result = mixHash(result, std::hash<const void*>{}(key.cache.raysData));
    result = mixHash(result, std::hash<const void*>{}(key.cache.stepsData));
    result = mixHash(result, key.cache.rayCount);
    result = mixHash(result, key.cache.stepCount);
    result = mixHash(result, key.cache.sourceCount);
    result = mixHash(result, ShardEntryKeyHash{}(key.entry));
    return finalizeHash(result);
  }
};

// A merge directory visits only targets with a run on the current ray. It
// preserves each target's original run order (including repeated crossings),
// and uses target index as the tie break to retain the prior encounter order.
template <typename Targets>
class CandidateRayDirectory {
 public:
  explicit CandidateRayDirectory(const Targets& targets) : targets_(targets) {
    for (std::size_t t = 0; t < targets.size(); ++t) advance(t);
  }
  void advance(std::size_t target) {
    const auto& t = targets_[target];
    if (t.scan && t.cursor < t.scan->candidates.size())
      queue_.push({t.scan->candidates[t.cursor].rayIndex, target});
  }
  std::size_t next(std::vector<std::size_t>& members,
                   std::vector<std::size_t>& endOf) {
    members.clear();
    if (queue_.empty()) return std::numeric_limits<std::size_t>::max();
    const auto ray = queue_.top().first;
    while (!queue_.empty() && queue_.top().first == ray) {
      const auto target = queue_.top().second;
      queue_.pop();
      members.push_back(target);
      const auto& t = targets_[target];
      auto end = t.cursor;
      while (end < t.scan->candidates.size() && t.scan->candidates[end].rayIndex == ray) ++end;
      endOf[target] = end;
    }
    return ray;
  }
 private:
  const Targets& targets_;
  using Entry = std::pair<std::size_t, std::size_t>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue_;
};

struct FrequencyPointData {
  std::complex<double> delay{};
  double reflectionAmplitude{1.0};
  double reflectionPhase{};
  bool active{true};
};

FrequencyPointData eventFrequencyPointData(
    const FlatRayStep* points, const FlatRayInfo& ray,
    const swift_ray::core::LosslessEventPrefix& ep,
    std::size_t localPointIndex, std::size_t cumulativeBounces) {
  if (localPointIndex >= ray.stepCount)
    throw std::out_of_range("Gather frequency point is outside ray geometry");
  if (ep.firstInactivePoint && localPointIndex > *ep.firstInactivePoint)
    return {.active = false};
  const bool active = !ep.firstInactivePoint || localPointIndex < *ep.firstInactivePoint;
  if (cumulativeBounces == 0U) {
    const double t = points[localPointIndex].realTravelTime;
    if (!std::isfinite(t))
      throw swift_ray::core::ValidationError("projected lossless travel time must be finite");
    return FrequencyPointData{
        .delay = {t, 0.0},
        .reflectionAmplitude = 1.0,
        .reflectionPhase = 0.0,
        .active = active,
    };
  }
  const auto& ev = ep.events.at(cumulativeBounces - 1U);
  const double t = localPointIndex == ev.reflectedPointIndex
      ? ev.reflectedRealTravelTime
      : points[localPointIndex].realTravelTime;
  if (!std::isfinite(t))
    throw swift_ray::core::ValidationError("projected lossless travel time must be finite");
  return FrequencyPointData{
      .delay = {t, 0.0},
      .reflectionAmplitude = ev.amplitude,
      .reflectionPhase = ev.reflectionPhase,
      .active = active,
  };
}

// Cartesian geometric hat stores the cumulative bounce count at point k + 1 in
// geometricMetadata()[ray.stepOffset + k] (populated in flat_fan_cache.cpp).
// Point 0 always has 0 bounces; point idx > 0 reads slot idx - 1. Never call
// for hat-rc (whose geometricMetadata() is empty).
[[nodiscard]] inline std::size_t hatPointBounceCount(
    const FlatFanCache& cache, const FlatRayInfo& ray,
    std::size_t localPointIndex) noexcept {
  if (localPointIndex == 0U) return 0U;
  const auto& meta =
      cache.geometricMetadata()[ray.stepOffset + localPointIndex - 1U];
  return static_cast<std::size_t>(meta.topBounceCount) +
         static_cast<std::size_t>(meta.bottomBounceCount);
}

[[nodiscard]] inline FrequencyPointData zeroReflectionPointData(
    const FlatRayStep* points, std::size_t localPointIndex) noexcept {
  return FrequencyPointData{
      .delay = {points[localPointIndex].realTravelTime, 0.0},
      .reflectionAmplitude = 1.0,
      .reflectionPhase = 0.0,
      .active = true,
  };
}

[[nodiscard]] inline std::size_t eventBounceCountAt(
    const swift_ray::core::LosslessEventPrefix& ep, std::size_t idx,
    std::size_t& cursor) noexcept {
  const auto& evs = ep.events;
  const std::size_t n = evs.size();
  if (cursor > n || (cursor > 0U && evs[cursor - 1U].reflectedPointIndex > idx)) {
    cursor = 0U;
  }
  while (cursor < n && evs[cursor].reflectedPointIndex <= idx) ++cursor;
  return cursor;
}

// Uniform beam- and mode-agnostic representation plan for lossless geometric rays:
//   1. Zero-reflection rays bypass state storage altogether (ZeroReflFast).
//   2. When the reflected-ray event-prefix working set fits within 75% of a positive
//      hot-cache budget, retain Fixed-tier LosslessEventPrefix entries across queries.
//   3. Otherwise, when Tier-2 dual checkpoints fit within the checkpoint soft cap of a
//      positive budget:
//      - narrow spans (spanPoints <= kMaxResidentLosslessWindowPoints) use resident
//        sliding windows with continuation checkpoints (DenseWindow);
//      - wide spans (spanPoints > kMaxResidentLosslessWindowPoints) retain compact
//        Fixed-tier LosslessEventPrefix entries in CacheShard under the budget LRU cap
//        (ResidentEventPrefix) to preserve cross-batch/cross-element reuse.
//   4. Otherwise (zero budget or ultra-tight positive budget where checkpoints do not
//      fit), compute a non-resident on-demand LosslessEventPrefix without cache
//      insertion or eviction churn.
enum class LosslessRepresentation : std::uint8_t {
  DenseWindow,
  ZeroReflFast,
  ResidentEventPrefix,
  OnDemandEventPrefix,
};

struct LosslessRepresentationPlan {
  bool eligible{false};
  bool allowZeroReflFast{false};
  bool residentEventPrefixFits{false};
  bool checkpointsFit{false};

  [[nodiscard]] LosslessRepresentation select(
      std::size_t rayEventCount, std::size_t spanPoints) const noexcept {
    if (!eligible) return LosslessRepresentation::DenseWindow;
    if (rayEventCount == 0U && allowZeroReflFast) {
      return LosslessRepresentation::ZeroReflFast;
    }
    if (residentEventPrefixFits) {
      return LosslessRepresentation::ResidentEventPrefix;
    }
    if (checkpointsFit) {
      return spanPoints <= kMaxResidentLosslessWindowPoints
          ? LosslessRepresentation::DenseWindow
          : LosslessRepresentation::ResidentEventPrefix;
    }
    return LosslessRepresentation::OnDemandEventPrefix;
  }
};

FrequencyPointData frequencyPointData(
    const FlatFanCache& cache, const FlatRayInfo& ray, std::size_t rayIndex,
    std::size_t localPointIndex, std::optional<std::size_t> frequencyIndex,
    const swift_ray::core::ProjectionPrefix* projected) {
  if (localPointIndex >= ray.stepCount)
    throw std::out_of_range("Gather frequency point is outside ray geometry");
  if (projected != nullptr) {
    if (projected->firstInactivePoint && localPointIndex > *projected->firstInactivePoint)
      return {.active = false};
    const swift_ray::core::RayFrequencyPoint& point =
        projected->state.points.at(localPointIndex - projected->pointOffset);
    return FrequencyPointData{
        .delay = point.complexTravelTime,
        .reflectionAmplitude = point.amplitude,
        .reflectionPhase = point.reflectionPhase,
        .active = point.active,
    };
  }

  if (!frequencyIndex.has_value()) {
    throw std::logic_error("Gather frequency state is unavailable");
  }

  const auto prepared = cache.frequencyRay(*frequencyIndex, rayIndex);
  if (localPointIndex > prepared.firstInactivePoint) return {.active = false};
  const auto& point = prepared.points[localPointIndex];
  return {point.complexTravelTime, point.amplitude, point.reflectionPhase, point.active};
}

std::vector<TrajectoryArrival> materializeTrajectoryArrivals(
    std::span<const swift_ray::core::Arrival> storedArrivals, double targetRangeMeters,
    double frequencyHz) {
  const double rangeScale =
      targetRangeMeters == 0.0 ? 1.0e5 : 1.0 / std::sqrt(targetRangeMeters);
  std::vector<TrajectoryArrival> arrivals;
  arrivals.reserve(storedArrivals.size());
  for (const swift_ray::core::Arrival& stored : storedArrivals) {
    const auto real = swift_ray::core::realArrivalParameters(
        rangeScale * static_cast<double>(stored.amplitude),
        static_cast<double>(stored.phaseRadians),
        std::complex<double>(stored.delaySeconds), frequencyHz);
    double phaseDegrees = real.phaseRadians * (180.0 / std::numbers::pi);
    while (phaseDegrees > 180.0) phaseDegrees -= 360.0;
    while (phaseDegrees < -180.0) phaseDegrees += 360.0;
    arrivals.push_back(TrajectoryArrival{
        .amplitude = real.amplitude,
        .phaseDegrees = phaseDegrees,
        .delaySeconds = real.delaySeconds,
        .sourceAngleDegrees = static_cast<double>(stored.sourceDeclinationDegrees),
        .receiverAngleDegrees = static_cast<double>(stored.receiverDeclinationDegrees),
        .topBounceCount = static_cast<std::uint32_t>(stored.topBounceCount),
        .bottomBounceCount = static_cast<std::uint32_t>(stored.bottomBounceCount),
    });
  }
  // Public trajectory ARR output is chronological; AddArr storage follows
  // launch-ray encounter order in the native workspace.
  std::sort(arrivals.begin(), arrivals.end(), [](const auto& a, const auto& b) {
    return a.delaySeconds < b.delaySeconds;
  });
  return arrivals;
}

template <typename Emit>
void forEachZeroRangeArrivalCandidate(
    const FlatFanCache& cache, swift_ray::core::BeamFamily family,
    const std::vector<GatherSegmentCandidate>& candidates, Emit&& emit) {
  if (candidates.empty()) return;
  const auto& rays = cache.rays();
  const auto& stepsPool = cache.stepsPool();
  for (std::size_t runBegin = 0U; runBegin < candidates.size();) {
    const std::size_t rayIndex = candidates[runBegin].rayIndex;
    std::size_t runEnd = runBegin + 1U;
    while (runEnd < candidates.size() && candidates[runEnd].rayIndex == rayIndex) ++runEnd;

    const FlatRayInfo& ray = rays.at(rayIndex);
    if (ray.stepCount >= 2U) {
      const FlatRayStep* points = stepsPool.data() + ray.stepOffset;
      GatherRangeBounds traversal(family, points[0].position.range);
      // Match BELLHOP / Grid Cartesian receiver-cursor initialization and transitions
      // for r = 0 on a multi-range grid (0 = Rr(0) < Rr(1)): right-going launches start
      // past r = 0, so r = 0 is only reached when a segment crosses r = 0 or leaves r = 0
      // while the cursor is already at r = 0.
      bool cursorAtZero = (points[0].position.range < 0.0) ||
                          (points[0].position.range == 0.0 && points[0].slowness.range < 0.0);
      std::size_t candIdx = runBegin;
      const std::size_t maxRight =
          std::min(candidates[runEnd - 1U].rightPointIndex, ray.stepCount - 1U);
      for (std::size_t rightIdx = 1U; rightIdx <= maxRight && candIdx < runEnd; ++rightIdx) {
        const auto interval = traversal.advance(points[rightIdx - 1U].position, points[rightIdx].position);
        if (!interval) {
          while (candIdx < runEnd && candidates[candIdx].rightPointIndex <= rightIdx) ++candIdx;
          continue;
        }
        const double rightRange = points[rightIdx].position.range;
        const auto [lo, hi] = *interval;
        const bool hit = (lo < 0.0 && 0.0 < hi) ||
                         (cursorAtZero && 0.0 >= lo && 0.0 < hi);
        if (hit) {
          while (candIdx < runEnd && candidates[candIdx].rightPointIndex < rightIdx) ++candIdx;
          while (candIdx < runEnd && candidates[candIdx].rightPointIndex == rightIdx) {
            emit(candIdx);
            ++candIdx;
          }
        } else {
          while (candIdx < runEnd && candidates[candIdx].rightPointIndex <= rightIdx) ++candIdx;
        }
        if (rightRange < 0.0) {
          cursorAtZero = true;
        } else if (rightRange > 0.0) {
          cursorAtZero = false;
        }
      }
    }
    runBegin = runEnd;
  }
}

void pruneZeroRangeArrivalCandidates(
    const FlatFanCache& cache, swift_ray::core::BeamFamily family,
    CandidateScanResult& scan,
    std::vector<GaussianCandidateEnvelope>* envelopes = nullptr) {
  const auto& candidates = scan.candidates;
  if (candidates.empty()) return;
  const bool keepEnvelopes = envelopes != nullptr && envelopes->size() == candidates.size();
  std::vector<GatherSegmentCandidate> kept;
  std::vector<GaussianCandidateEnvelope> keptEnvelopes;
  forEachZeroRangeArrivalCandidate(cache, family, candidates, [&](std::size_t candIdx) {
    kept.push_back(candidates[candIdx]);
    if (keepEnvelopes) keptEnvelopes.push_back((*envelopes)[candIdx]);
  });
  scan.candidates = std::move(kept);
  if (keepEnvelopes) *envelopes = std::move(keptEnvelopes);
}

CandidateScanResult copyPrunedZeroRangeArrivalScan(
    const FlatFanCache& cache, swift_ray::core::BeamFamily family,
    const CandidateScanResult& source) {
  CandidateScanResult out;
  out.rayCount = source.rayCount;
  out.segmentCount = source.segmentCount;
  out.duplicateCount = source.duplicateCount;
  out.exactCheckCount = source.exactCheckCount;
  out.indexHitCount = source.indexHitCount;
  out.supportCheckCount = source.supportCheckCount;
  out.supportRejectedCount = source.supportRejectedCount;
  forEachZeroRangeArrivalCandidate(cache, family, source.candidates, [&](std::size_t candIdx) {
    out.candidates.push_back(source.candidates[candIdx]);
  });
  return out;
}

struct StageTimingAccumulator {
  double physicsFetchSeconds{};
  double localScanSeconds{};
  double candidateQuerySeconds{};
  double flightWaitSeconds{};
  double hotCacheLockWaitSeconds{};
  double hotCacheLockHoldSeconds{};
  double hotCacheInsertSeconds{};
  double hotCacheEvictSeconds{};
  double physicsPreparationSeconds{};
  double beamPreparationSeconds{};
  std::size_t queryCount{};
  std::size_t rayCountConsidered{};
  std::size_t fanSegmentCount{};
  std::size_t segmentCountExamined{};
  std::size_t indexHitCount{};
  std::size_t supportCheckCount{};
  std::size_t supportRejectedCount{};
  std::size_t candidateSegmentCount{};
  std::size_t duplicateCandidateCount{};
  std::size_t requestedPointCount{};
  std::size_t hotCacheHitCount{};
  std::size_t hotCacheMissCount{};
  std::size_t prefixResumeCount{};
  std::size_t projectedPointCount{};
  std::size_t copiedPointCount{};
  std::size_t sparseWindowCount{};
  std::size_t sparseReplayedPointCount{};
  std::size_t sparseReconstructedPointCount{};
  std::size_t queryScratchPeakBytes{};
  std::uint64_t pendingTier1Hits{};
  std::uint64_t pendingTier1Wastes{};
  std::uint64_t pendingTier1Inserts{};
  std::size_t fetchDepth{};
  bool collectCacheLockTimings{};
};

thread_local StageTimingAccumulator* activeStageTimings = nullptr;

struct FetchTimingScope {
  StageTimingAccumulator* target;
  bool active;
  std::chrono::steady_clock::time_point begin;
  FetchTimingScope()
      : target(activeStageTimings),
        active(target != nullptr && target->collectCacheLockTimings && target->fetchDepth == 0U),
        begin(active ? std::chrono::steady_clock::now()
                     : std::chrono::steady_clock::time_point{}) {
    if (target != nullptr && target->collectCacheLockTimings) ++target->fetchDepth;
  }
  ~FetchTimingScope() {
    if (target == nullptr || !target->collectCacheLockTimings) return;
    --target->fetchDepth;
    if (active) {
      target->physicsFetchSeconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    }
  }
};

}  // namespace

struct ArrayGatherEngine::QueryOptions {
  GatherOptions values;
  std::uint64_t residentGeneration;
  std::uint32_t querySeq;
  QueryObserver observer;

  void observe(QueryEvent event) const {
    if (observer.callback) observer.callback(event, observer.context);
  }
};

thread_local ArrayGatherEngine::QueryObserver ArrayGatherEngine::queryObserver_{};

struct ArrayGatherEngine::Impl {
  // Geometry identity is checked separately. Bucket interval rules depend on
  // family; Cartesian buckets and ray-centred normal blocks are distinct.
  // Width/window/epsilon/fixed normals affect kernel evaluation; image count
  // affects the query-time normal envelope, never the retained index.
  struct RangeIndexBeamKey {
    swift_ray::core::BeamFamily family;
    swift_ray::core::CervenyCoordinateSystem coordinates;
    friend bool operator==(const RangeIndexBeamKey&, const RangeIndexBeamKey&) = default;
  };

  static constexpr std::size_t kCacheShardCount = 64U;
  static_assert((kCacheShardCount & (kCacheShardCount - 1U)) == 0U);
  static constexpr std::uint32_t kNoInactivePoint = std::numeric_limits<std::uint32_t>::max();
  static constexpr std::uint32_t kNoEpoch = std::numeric_limits<std::uint32_t>::max();
  // Opportunistic lower-anchor margin captured during fast-forward (0 extra
  // physics transitions) so vertical dives and mild oscillations replay locally
  // without inflating Tier-2 replay distance on stationary rays.
  static constexpr std::size_t kAnchorMarginPoints = 2U;
  static constexpr std::size_t kCheckpointSyncQuantumBytes = 4096U;

  enum class EntryTier : std::uint8_t {
    Window,      // Tier-1: compactable sliding window + inline DualCheckpoints
    Fixed,       // Tier-1: non-compactable full prefix (Cerveny) or LosslessEventPrefix
    Checkpoint,  // Tier-2: compacted inline DualCheckpoints (state == nullptr)
  };

  struct DualCheckpoints {
    swift_ray::core::CompactPrefixCheckpoint lo{};
    swift_ray::core::CompactPrefixCheckpoint hi{};
    std::uint32_t firstInactivePoint{kNoInactivePoint};
    std::uint32_t geometryPointCount{};
  };
  static_assert(sizeof(DualCheckpoints) == 104U,
                "DualCheckpoints stays compact at 104 bytes");
  // Exact payload charge for one Tier-2 DualCheckpoints record (hash-node
  // directory overhead is accounted separately in directoryBytes).
  static constexpr std::size_t kCheckpointEntryBytes = sizeof(DualCheckpoints);

  static constexpr std::size_t checkpointSoftCapBytes(std::size_t budget) noexcept {
    // Allow up to 87.5% of budget for Tier-2 dual-checkpoint directory so tight
    // budgets (e.g. 64 MiB -> 56 MiB = ~564k checkpoints) keep entire continuous
    // broadband trajectory frontiers resident while reserving headroom for Tier-1.
    return budget - (budget / 8U);
  }

  static LosslessRepresentationPlan planLosslessRepresentation(
      const FlatFanCache& cache, std::size_t frequencyCount,
      std::size_t budgetBytes, bool losslessPrepared,
      bool hasQueryObserver) noexcept {
    LosslessRepresentationPlan plan{};
    if (!losslessPrepared || cache.sourceAmplitude() != 1.0) return plan;
    const std::size_t rayCount = cache.rays().size();
    if (rayCount == 0U || frequencyCount == 0U) return plan;
    plan.eligible = true;
    plan.allowZeroReflFast = !hasQueryObserver;
    if (budgetBytes == 0U) return plan;

    const std::size_t totalEvents = cache.eventsPool().size();
    const std::size_t reflectedRays = std::min(rayCount, totalEvents);
    if (reflectedRays == 0U) {
      // Only reached when a query observer disables ZeroReflFast on an all-zero-event fan.
      plan.checkpointsFit =
          kCheckpointEntryBytes <= checkpointSoftCapBytes(budgetBytes) / frequencyCount / rayCount;
      return plan;
    }

    const auto isLosslessBoundary = [](swift_ray::core::BoundaryKind kind) noexcept {
      return kind == swift_ray::core::BoundaryKind::Vacuum ||
             kind == swift_ray::core::BoundaryKind::Rigid;
    };
    const bool boundariesLossless =
        isLosslessBoundary(cache.environment().seaSurface().kind()) &&
        isLosslessBoundary(cache.environment().seabed().kind());
    const std::size_t rawAvgEvents =
        (totalEvents + reflectedRays - 1U) / reflectedRays;
    // Attenuative half-spaces terminate steep rays early, so raw geometry event
    // counts (including dead-tail bounces) overstate active event-prefix length.
    const std::size_t avgEvents =
        boundariesLossless ? rawAvgEvents : std::min<std::size_t>(rawAvgEvents, 24U);
    const std::size_t bytesPerRay =
        sizeof(PreparedRay) + sizeof(swift_ray::core::LosslessEventPrefix) +
        avgEvents * sizeof(swift_ray::core::ReflectionEventPrefixEntry);
    const std::size_t usableBudget = budgetBytes - budgetBytes / 4U;
    plan.residentEventPrefixFits =
        bytesPerRay <= usableBudget / frequencyCount / reflectedRays;
    plan.checkpointsFit =
        kCheckpointEntryBytes <= checkpointSoftCapBytes(budgetBytes) / frequencyCount / reflectedRays;
    return plan;
  }

  struct ResidentEntry {
    std::shared_ptr<const PreparedRay> state;
    const ShardEntryKey* keyPtr{nullptr};
    ResidentEntry* prev{nullptr};
    ResidentEntry* next{nullptr};
    std::size_t totalBytes{};
    std::size_t windowBytes{};
    std::uint32_t capacityUnits{};
    std::uint32_t lastTouchEpoch{0U};
    std::uint32_t lastTouchQuery{0U};
    EntryTier tier{EntryTier::Window};
    bool isEventPrefix{false};
    bool hasCheckpoints{false};
    bool windowHit{false};
    DualCheckpoints checkpoints{};
  };

  struct IntrusiveQueue {
    ResidentEntry* head{nullptr};
    ResidentEntry* tail{nullptr};
    std::size_t count{0U};

    [[nodiscard]] bool empty() const noexcept { return head == nullptr; }
    void pushFront(ResidentEntry* node) noexcept {
      node->prev = nullptr;
      node->next = head;
      if (head != nullptr) head->prev = node;
      else tail = node;
      head = node;
      ++count;
    }
    void unlink(ResidentEntry* node) noexcept {
      if (node->prev != nullptr) node->prev->next = node->next;
      else head = node->next;
      if (node->next != nullptr) node->next->prev = node->prev;
      else tail = node->prev;
      node->prev = nullptr;
      node->next = nullptr;
      --count;
    }
    void moveToFront(ResidentEntry* node) noexcept {
      if (head == node) return;
      unlink(node);
      pushFront(node);
    }
    void clear() noexcept {
      head = nullptr;
      tail = nullptr;
      count = 0U;
    }
  };

  struct RetiredPayloads {
    std::array<std::shared_ptr<const PreparedRay>, 8U> inlineSlots{};
    std::size_t inlineCount{};
    std::vector<std::shared_ptr<const PreparedRay>> overflow;

    void push(std::shared_ptr<const PreparedRay>&& state) {
      if (!state) return;
      if (inlineCount < inlineSlots.size()) {
        inlineSlots[inlineCount++] = std::move(state);
      } else {
        overflow.push_back(std::move(state));
      }
    }
  };

  struct RetiredDirectory {
    std::vector<std::unordered_map<ShardEntryKey, ResidentEntry, ShardEntryKeyHash>> residents;
    std::vector<std::unordered_map<const swift_ray::core::ProjectionPrefix*,
                                   std::pair<std::size_t, std::size_t>>> prefixRefs;
    std::vector<std::shared_ptr<const SourceRangeIndex>> rangeIndices;
    std::vector<std::shared_ptr<const PreparedRay>> payloads;
  };

  static std::size_t cacheShardIndex(const ShardEntryKey& key) noexcept {
    // Exclude key.beamId so Cerveny beam entries and their base physical prefix
    // always map to the same shard, keeping per-shard unique prefix counts exact.
    return finalizeHash(shardBaseHash(key)) & (kCacheShardCount - 1U);
  }

  static std::size_t computeCreditChunkBytes(std::size_t budget) noexcept {
    if (budget == 0U) return 0U;
    const std::size_t share = budget / (kCacheShardCount * 4U);
    return std::clamp(share, std::min<std::size_t>(budget, std::size_t{256U}),
                      std::size_t{262144U});
  }

  static std::size_t computeReportQuantum(std::size_t chunkBytes) noexcept {
    return std::max<std::size_t>(1U, std::min<std::size_t>(chunkBytes / 2U, std::size_t{16384U}));
  }

  struct alignas(64) CacheShard {
    mutable std::mutex mutex;
    std::atomic<std::size_t> approxWindowBytes{0U};
    std::atomic<std::size_t> approxCheckpointBytes{0U};
    std::atomic<std::size_t> approxLocalCredit{0U};
    std::atomic<std::uint32_t> oldestWindowEpoch{kNoEpoch};
    std::atomic<std::uint32_t> oldestUnprovenWindowEpoch{kNoEpoch};
    std::atomic<std::uint32_t> oldestCheckpointEpoch{kNoEpoch};
    std::atomic<std::uint32_t> oldestCheckpointQuery{kNoEpoch};
    std::atomic<bool> oldestWindowProtected{false};
    std::optional<CacheIdentity> activeCache;
    std::uint64_t residentGeneration{};
    std::uint64_t budgetEpoch{};
    std::size_t budgetBytes{};
    std::size_t creditChunkBytes{};
    std::size_t localCreditBytes{};
    std::size_t residentBytes{};
    std::size_t reportedBytes{};
    std::size_t windowReclaimableBytes{};
    std::size_t checkpointBytes{};
    std::size_t reportedCheckpointBytes{};
    std::size_t evictionCount{};
    std::size_t compactionCount{};
    std::size_t preparedCapacityPoints{};
    std::size_t uniquePreparedCapacityPoints{};
    std::size_t preparedEventCapacityEntries{};
    std::size_t uniquePreparedEventCapacityEntries{};
    std::size_t beamEntryCount{};
    std::unordered_map<const swift_ray::core::ProjectionPrefix*,
                       std::pair<std::size_t, std::size_t>> prefixRefs;
    IntrusiveQueue windowLru;
    IntrusiveQueue checkpointLru;
    std::unordered_map<ShardEntryKey, ResidentEntry, ShardEntryKeyHash> resident;

    void syncApproxLocked() noexcept {
      approxWindowBytes.store(windowReclaimableBytes, std::memory_order_relaxed);
      approxCheckpointBytes.store(checkpointBytes, std::memory_order_relaxed);
      approxLocalCredit.store(localCreditBytes, std::memory_order_relaxed);
      oldestWindowEpoch.store(
          windowLru.tail != nullptr ? windowLru.tail->lastTouchEpoch : kNoEpoch,
          std::memory_order_relaxed);
      const bool tailProtected =
          windowLru.tail != nullptr &&
          (windowLru.tail->tier == EntryTier::Fixed || windowLru.tail->windowHit);
      oldestWindowProtected.store(tailProtected, std::memory_order_relaxed);
      oldestUnprovenWindowEpoch.store(
          (windowLru.tail != nullptr && !tailProtected) ? windowLru.tail->lastTouchEpoch : kNoEpoch,
          std::memory_order_relaxed);
      oldestCheckpointEpoch.store(
          checkpointLru.tail != nullptr ? checkpointLru.tail->lastTouchEpoch : kNoEpoch,
          std::memory_order_relaxed);
      oldestCheckpointQuery.store(
          checkpointLru.tail != nullptr ? checkpointLru.tail->lastTouchQuery : kNoEpoch,
          std::memory_order_relaxed);
    }

    void resetCapacityLocked() noexcept {
      preparedCapacityPoints = 0U;
      uniquePreparedCapacityPoints = 0U;
      preparedEventCapacityEntries = 0U;
      uniquePreparedEventCapacityEntries = 0U;
      beamEntryCount = 0U;
    }

    void seedPrefixRefsLocked(const ShardEntryKey& excludeKey) {
      prefixRefs.clear();
      prefixRefs.reserve(resident.size() + 1U);
      for (const auto& [entryKey, entry] : resident) {
        if (entryKey == excludeKey) continue;
        if (entry.isEventPrefix || entry.tier == EntryTier::Checkpoint || !entry.state) continue;
        const auto* prefix = entry.state->prefix.get();
        if (!prefix) continue;
        auto& [refs, storedCap] = prefixRefs[prefix];
        if (refs == 0U) storedCap = entry.capacityUnits;
        ++refs;
      }
    }

    void accountInsertLocked(const ShardEntryKey& key, const ResidentEntry& entry) {
      if (entry.tier == EntryTier::Checkpoint || !entry.state) return;
      if (entry.isEventPrefix) {
        preparedEventCapacityEntries += entry.capacityUnits;
        uniquePreparedEventCapacityEntries += entry.capacityUnits;
        return;
      }
      const auto* prefix = entry.state->prefix.get();
      if (!prefix) return;
      if (key.beamId != 0U) {
        if (beamEntryCount == 0U) seedPrefixRefsLocked(key);
        ++beamEntryCount;
      }
      preparedCapacityPoints += entry.capacityUnits;
      if (beamEntryCount == 0U) {
        uniquePreparedCapacityPoints += entry.capacityUnits;
        return;
      }
      auto& [refs, storedCap] = prefixRefs[prefix];
      if (refs == 0U) {
        storedCap = entry.capacityUnits;
        uniquePreparedCapacityPoints += entry.capacityUnits;
      }
      ++refs;
    }

    void accountEraseLocked(const ShardEntryKey& key, const ResidentEntry& entry) {
      if (entry.tier == EntryTier::Checkpoint || !entry.state) return;
      if (entry.isEventPrefix) {
        preparedEventCapacityEntries -= entry.capacityUnits;
        uniquePreparedEventCapacityEntries -= entry.capacityUnits;
        return;
      }
      const auto* prefix = entry.state->prefix.get();
      if (!prefix) return;
      preparedCapacityPoints -= entry.capacityUnits;
      if (beamEntryCount == 0U) {
        uniquePreparedCapacityPoints -= entry.capacityUnits;
        return;
      }
      if (const auto it = prefixRefs.find(prefix); it != prefixRefs.end()) {
        if (--it->second.first == 0U) {
          uniquePreparedCapacityPoints -= it->second.second;
          prefixRefs.erase(it);
        }
      }
      if (key.beamId != 0U) {
        --beamEntryCount;
        if (beamEntryCount == 0U) prefixRefs.clear();
      }
    }

    void drainLocked(RetiredDirectory& retired, std::size_t& freedResidentBytes,
                     std::size_t& freedLocalCredits, std::size_t& freedEntries,
                     std::size_t& freedReportedCheckpointBytes) {
      freedResidentBytes = residentBytes;
      freedLocalCredits = localCreditBytes;
      freedEntries = resident.size();
      freedReportedCheckpointBytes = reportedCheckpointBytes;
      if (!resident.empty()) {
        retired.residents.emplace_back().swap(resident);
        windowLru.clear();
        checkpointLru.clear();
        if (!prefixRefs.empty()) retired.prefixRefs.emplace_back().swap(prefixRefs);
      }
      residentBytes = 0U;
      localCreditBytes = 0U;
      windowReclaimableBytes = 0U;
      checkpointBytes = 0U;
      reportedCheckpointBytes = 0U;
      resetCapacityLocked();
      syncApproxLocked();
    }
  };

  explicit Impl(GatherOptions initialOptions)
      : options(std::move(initialOptions)),
        globalFreeCredits(static_cast<std::int64_t>(options.hotCacheBudgetBytes)),
        cachedBudgetBytes(options.hotCacheBudgetBytes) {
    const std::size_t chunk = computeCreditChunkBytes(options.hotCacheBudgetBytes);
    for (CacheShard& shard : shards) {
      shard.budgetBytes = options.hotCacheBudgetBytes;
      shard.creditChunkBytes = chunk;
    }
  }

  [[nodiscard]] std::uint32_t internBeamId(const GatherBeamConfiguration& config) {
    std::scoped_lock lock(beamRegistryMutex);
    for (std::size_t i = 0U; i < internedBeams.size(); ++i) {
      if (internedBeams[i] == config) return static_cast<std::uint32_t>(i + 1U);
    }
    internedBeams.push_back(config);
    return static_cast<std::uint32_t>(internedBeams.size());
  }

  struct QueryAccounting {
    Impl& owner;
    bool enabled;
    bool ownsTiming;
    std::chrono::steady_clock::time_point begin;
    StageTimingAccumulator timings;
    StageTimingAccumulator* previousTimings;
    swift_ray::core::InfluenceWork work;
    swift_ray::core::InfluenceWorkScope scope;
    QueryAccounting(Impl& engine, bool collectDetailed, bool collectLockTimings = false)
        : owner(engine),
          enabled(collectDetailed),
          ownsTiming(activeStageTimings == nullptr),
          begin(ownsTiming ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{}),
          previousTimings(activeStageTimings),
          scope(collectDetailed ? &work : nullptr,
                collectDetailed ? &engine.scratchTracker : nullptr) {
      timings.collectCacheLockTimings = collectLockTimings || collectDetailed;
      if (ownsTiming) {
        activeStageTimings = &timings;
        owner.globalLruEpoch.fetch_add(1U, std::memory_order_relaxed);
      }
    }
    ~QueryAccounting() {
      if (ownsTiming) activeStageTimings = previousTimings;
      if (!enabled && !ownsTiming) return;
      const double workerElapsed = ownsTiming
          ? std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count()
          : 0.0;
      const double influenceElapsed = (ownsTiming && timings.collectCacheLockTimings)
          ? std::max(0.0, workerElapsed - timings.physicsFetchSeconds - timings.localScanSeconds)
          : 0.0;
      std::scoped_lock lock(owner.mutex);
      if (enabled) {
        owner.statistics.kernelLoopPointVisits += work.pointVisits;
        owner.statistics.kernelLoopSegmentVisits += work.segmentVisits;
        owner.statistics.kernelReceiverVisits += work.receiverVisits;
      }
      if (ownsTiming) {
        if (timings.pendingTier1Hits > 0U) {
          owner.tier1WindowHits.fetch_add(timings.pendingTier1Hits, std::memory_order_relaxed);
        }
        if (timings.pendingTier1Wastes > 0U) {
          owner.tier1WindowWastes.fetch_add(timings.pendingTier1Wastes, std::memory_order_relaxed);
        }
        if (timings.pendingTier1Inserts > 0U) {
          owner.tier1WindowInserts.fetch_add(timings.pendingTier1Inserts, std::memory_order_relaxed);
        }
        owner.statistics.workerSeconds += workerElapsed;
        owner.statistics.influenceSeconds += influenceElapsed;
        owner.statistics.candidateQuerySeconds += timings.candidateQuerySeconds;
        owner.statistics.queryCount += timings.queryCount;
        owner.statistics.rayCountConsidered += timings.rayCountConsidered;
        owner.statistics.fanSegmentCount += timings.fanSegmentCount;
        owner.statistics.segmentCountExamined += timings.segmentCountExamined;
        owner.statistics.indexHitCount += timings.indexHitCount;
        owner.statistics.supportCheckCount += timings.supportCheckCount;
        owner.statistics.supportRejectedCount += timings.supportRejectedCount;
        owner.statistics.candidateSegmentCount += timings.candidateSegmentCount;
        owner.statistics.duplicateCandidateCount += timings.duplicateCandidateCount;
        owner.statistics.hotCacheLockWaitSeconds += timings.hotCacheLockWaitSeconds;
        owner.statistics.hotCacheLockHoldSeconds += timings.hotCacheLockHoldSeconds;
        owner.statistics.hotCacheFlightWaitSeconds += timings.flightWaitSeconds;
        owner.statistics.hotCacheInsertSeconds += timings.hotCacheInsertSeconds;
        owner.statistics.hotCacheEvictSeconds += timings.hotCacheEvictSeconds;
        owner.statistics.physicsPreparationSeconds += timings.physicsPreparationSeconds;
        owner.statistics.beamPreparationSeconds += timings.beamPreparationSeconds;
        owner.statistics.requestedPointCount += timings.requestedPointCount;
        owner.statistics.hotCacheHitCount += timings.hotCacheHitCount;
        owner.statistics.hotCacheMissCount += timings.hotCacheMissCount;
        owner.statistics.prefixResumeCount += timings.prefixResumeCount;
        owner.statistics.projectedPointCount += timings.projectedPointCount;
        owner.statistics.copiedPointCount += timings.copiedPointCount;
        owner.statistics.sparseWindowCount += timings.sparseWindowCount;
        owner.statistics.sparseReplayedPointCount += timings.sparseReplayedPointCount;
        owner.statistics.sparseReconstructedPointCount += timings.sparseReconstructedPointCount;
        owner.statistics.queryScratchPeakBytes =
            std::max(owner.statistics.queryScratchPeakBytes, timings.queryScratchPeakBytes);
      }
    }
  };

  struct ShardCacheLock {
    Impl& owner;
    std::unique_lock<std::mutex> lock;
    bool timed;
    double localWait{};
    std::chrono::steady_clock::time_point holdBegin;
    ShardCacheLock(Impl& target, std::mutex& shardMutex, bool collectTimings)
        : owner(target), lock(shardMutex, std::defer_lock), timed(collectTimings) {
      relock();
    }
    void relock() {
      if (lock.owns_lock()) return;
      if (timed) {
        const auto start = std::chrono::steady_clock::now();
        lock.lock();
        holdBegin = std::chrono::steady_clock::now();
        const double waited = std::chrono::duration<double>(holdBegin - start).count();
        if (activeStageTimings != nullptr) {
          activeStageTimings->hotCacheLockWaitSeconds += waited;
        } else {
          localWait += waited;
        }
      } else {
        lock.lock();
      }
    }
    void unlock() {
      if (!lock.owns_lock()) return;
      double held = 0.0;
      if (timed) {
        held = std::chrono::duration<double>(std::chrono::steady_clock::now() - holdBegin).count();
      }
      lock.unlock();
      if (timed) {
        if (activeStageTimings != nullptr) {
          activeStageTimings->hotCacheLockHoldSeconds += held;
        } else {
          std::scoped_lock statsLock(owner.mutex);
          owner.statistics.hotCacheLockWaitSeconds += localWait;
          owner.statistics.hotCacheLockHoldSeconds += held;
          localWait = 0.0;
        }
      }
    }
    ~ShardCacheLock() { unlock(); }
  };

  // RAII holder for byte credits currently detached from globalFreeCredits and
  // outside any shard. Any uncommitted bytes automatically return on exit.
  struct CreditGuard {
    Impl* owner{nullptr};
    std::size_t bytes{0U};
    std::uint64_t budgetEpoch{0U};

    void init(Impl& target, std::uint64_t epoch) noexcept {
      owner = &target;
      budgetEpoch = epoch;
    }
    void add(std::size_t amount) noexcept { bytes += amount; }
    std::size_t releaseAll() noexcept {
      const std::size_t out = bytes;
      bytes = 0U;
      return out;
    }
    void rollback() noexcept {
      if (owner != nullptr && bytes > 0U) {
        owner->globalFreeCredits.fetch_add(static_cast<std::int64_t>(bytes),
                                           std::memory_order_acq_rel);
      }
      bytes = 0U;
    }
    ~CreditGuard() { rollback(); }
  };

  [[nodiscard]] std::uint32_t nextLruEpoch() noexcept {
    thread_local std::uint32_t ops = 0U;
    if ((++ops & 63U) == 0U) {
      return globalLruEpoch.fetch_add(1U, std::memory_order_relaxed) + 1U;
    }
    return globalLruEpoch.load(std::memory_order_relaxed);
  }

  // Power-of-D lock-free victim selection using coarse LRU epochs.
  // tierMode: 0 = checkpoint, 1 = any window/fixed, 2 = unproven Tier-1 window only.
  [[nodiscard]] std::optional<std::size_t> pickOldestShard(
      int tierMode, std::size_t sampleCount, std::size_t startIdx) const noexcept {
    std::uint32_t bestEpoch = kNoEpoch;
    std::optional<std::size_t> bestShard;
    for (std::size_t i = 0U; i < sampleCount; ++i) {
      const std::size_t idx = (startIdx + i) & (kCacheShardCount - 1U);
      const CacheShard& s = shards[idx];
      const std::uint32_t ep = tierMode == 0
          ? s.oldestCheckpointEpoch.load(std::memory_order_relaxed)
          : (tierMode == 2
                 ? s.oldestUnprovenWindowEpoch.load(std::memory_order_relaxed)
                 : s.oldestWindowEpoch.load(std::memory_order_relaxed));
      if (ep < bestEpoch) {
        bestEpoch = ep;
        bestShard = idx;
      }
    }
    return bestShard;
  }

  void updatePeakBytes(std::size_t value) noexcept {
    std::size_t peak = hotCachePeakBytes.load(std::memory_order_relaxed);
    while (value > peak &&
           !hotCachePeakBytes.compare_exchange_weak(
               peak, value, std::memory_order_relaxed, std::memory_order_relaxed)) {}
  }

  // Maintains shard.reportedBytes <= shard.residentBytes + shard.localCreditBytes
  // so sum(reportedBytes) <= budgetBytes holds strictly at all times while
  // reporting exact peak resident bytes (never inflated by idle credit chunks).
  void flushReportedLocked(CacheShard& shard) noexcept {
    if (shard.residentBytes > shard.reportedBytes) {
      const std::size_t delta = shard.residentBytes - shard.reportedBytes;
      shard.reportedBytes = shard.residentBytes;
      const std::size_t now =
          globalReportedBytes.fetch_add(delta, std::memory_order_acq_rel) + delta;
      updatePeakBytes(now);
    } else if (shard.residentBytes < shard.reportedBytes) {
      const std::size_t delta = shard.reportedBytes - shard.residentBytes;
      shard.reportedBytes = shard.residentBytes;
      globalReportedBytes.fetch_sub(delta, std::memory_order_acq_rel);
    }
  }

  void maybeFlushDeltaLocked(CacheShard& shard) noexcept {
    const std::size_t quantum = computeReportQuantum(shard.creditChunkBytes);
    if (shard.residentBytes >= shard.reportedBytes + quantum ||
        shard.reportedBytes >= shard.residentBytes + quantum) {
      flushReportedLocked(shard);
    }
  }

  void syncCheckpointBytesLocked(CacheShard& shard, bool force = false) noexcept {
    if (shard.checkpointBytes > shard.reportedCheckpointBytes) {
      const std::size_t delta = shard.checkpointBytes - shard.reportedCheckpointBytes;
      if (force || delta >= kCheckpointSyncQuantumBytes) {
        shard.reportedCheckpointBytes = shard.checkpointBytes;
        totalCheckpointBytes.fetch_add(delta, std::memory_order_relaxed);
      }
    } else if (shard.checkpointBytes < shard.reportedCheckpointBytes) {
      const std::size_t delta = shard.reportedCheckpointBytes - shard.checkpointBytes;
      if (force || delta >= kCheckpointSyncQuantumBytes) {
        shard.reportedCheckpointBytes = shard.checkpointBytes;
        totalCheckpointBytes.fetch_sub(delta, std::memory_order_relaxed);
      }
    }
  }

  [[nodiscard]] static std::size_t nextLocalProbeStart(std::size_t seed) noexcept {
    thread_local std::uint32_t cursor = 0U;
    cursor += 11U;
    return (seed + static_cast<std::size_t>(cursor)) & (kCacheShardCount - 1U);
  }

  [[nodiscard]] std::size_t tryBorrowGlobalCredits(std::size_t minNeed,
                                                   std::size_t preferred) noexcept {
    std::int64_t cur = globalFreeCredits.load(std::memory_order_acquire);
    while (cur > 0) {
      const std::size_t avail = static_cast<std::size_t>(cur);
      const std::size_t take = std::min(avail, std::max(minNeed, preferred));
      if (globalFreeCredits.compare_exchange_weak(
              cur, cur - static_cast<std::int64_t>(take),
              std::memory_order_acq_rel, std::memory_order_acquire)) {
        return take;
      }
    }
    return 0U;
  }

  void returnExcessLocalCreditsLocked(CacheShard& shard) noexcept {
    const std::size_t keep = shard.creditChunkBytes;
    if (shard.localCreditBytes > keep * 2U) {
      flushReportedLocked(shard);
      const std::size_t excess = shard.localCreditBytes - keep;
      shard.localCreditBytes = keep;
      shard.approxLocalCredit.store(shard.localCreditBytes, std::memory_order_relaxed);
      globalFreeCredits.fetch_add(static_cast<std::int64_t>(excess),
                                  std::memory_order_acq_rel);
    }
  }

  void eraseResidentLocked(
      CacheShard& shard,
      std::unordered_map<ShardEntryKey, ResidentEntry, ShardEntryKeyHash>::iterator it,
      RetiredPayloads& retired, bool countEviction, std::size_t& freedBytesOut) {
    ResidentEntry& entry = it->second;
    const std::size_t freed = entry.totalBytes;
    if (entry.tier == EntryTier::Checkpoint) {
      shard.checkpointLru.unlink(&entry);
      shard.checkpointBytes -= freed;
      syncCheckpointBytesLocked(shard);
    } else {
      shard.windowLru.unlink(&entry);
      const std::size_t reclaimable =
          entry.tier == EntryTier::Window ? entry.windowBytes : freed;
      shard.windowReclaimableBytes -= reclaimable;
      shard.accountEraseLocked(it->first, entry);
      retired.push(std::move(entry.state));
    }
    shard.residentBytes -= freed;
    shard.resident.erase(it);
    if (countEviction) {
      ++shard.evictionCount;
    }
    shard.syncApproxLocked();
    freedBytesOut += freed;
  }

  void recordTier1WindowHit() noexcept {
    if (activeStageTimings != nullptr) {
      if (++activeStageTimings->pendingTier1Hits >= 16U) {
        tier1WindowHits.fetch_add(activeStageTimings->pendingTier1Hits, std::memory_order_relaxed);
        activeStageTimings->pendingTier1Hits = 0U;
      }
    } else {
      tier1WindowHits.fetch_add(1U, std::memory_order_relaxed);
    }
  }

  void recordTier1WindowWaste() noexcept {
    if (activeStageTimings != nullptr) {
      if (++activeStageTimings->pendingTier1Wastes >= 16U) {
        tier1WindowWastes.fetch_add(activeStageTimings->pendingTier1Wastes, std::memory_order_relaxed);
        activeStageTimings->pendingTier1Wastes = 0U;
      }
    } else {
      tier1WindowWastes.fetch_add(1U, std::memory_order_relaxed);
    }
  }

  void recordTier1WindowInsert() noexcept {
    if (activeStageTimings != nullptr) {
      if (++activeStageTimings->pendingTier1Inserts >= 16U) {
        tier1WindowInserts.fetch_add(activeStageTimings->pendingTier1Inserts, std::memory_order_relaxed);
        activeStageTimings->pendingTier1Inserts = 0U;
      }
    } else {
      tier1WindowInserts.fetch_add(1U, std::memory_order_relaxed);
    }
  }

  void resetTier1Telemetry() noexcept {
    tier1WindowHits.store(0U, std::memory_order_relaxed);
    tier1WindowWastes.store(0U, std::memory_order_relaxed);
    tier1WindowInserts.store(0U, std::memory_order_relaxed);
    tier1ProbeCounter.store(0U, std::memory_order_relaxed);
  }

  void decayTier1TelemetryLocked() noexcept {
    const auto halfDecay = [](std::atomic<std::uint64_t>& counter) noexcept {
      const std::uint64_t cur = counter.load(std::memory_order_relaxed);
      if (cur > 0U) {
        counter.fetch_sub(cur >> 1U, std::memory_order_relaxed);
      }
    };
    halfDecay(tier1WindowHits);
    halfDecay(tier1WindowWastes);
    halfDecay(tier1WindowInserts);
  }

  // Pass 1 reclaim inside one shard: compacts oldest Tier-1 Window -> Tier-2
  // DualCheckpoints (preserving lastTouchEpoch so Tier-2 LRU reflects true age)
  // or evicts oldest non-compactable Fixed (Cerveny / LosslessEventPrefix) entry.
  bool compactOneWindowLocked(CacheShard& shard, RetiredPayloads& retired,
                              std::size_t& freedBytesOut) {
    ResidentEntry* victim = shard.windowLru.tail;
    if (victim == nullptr) return false;
    if (victim->tier == EntryTier::Window) {
      const bool unhit = !victim->windowHit;
      const std::size_t freed = victim->windowBytes;
      shard.windowLru.unlink(victim);
      shard.accountEraseLocked(*victim->keyPtr, *victim);
      retired.push(std::move(victim->state));
      victim->tier = EntryTier::Checkpoint;
      victim->windowBytes = 0U;
      victim->totalBytes = kCheckpointEntryBytes;
      victim->capacityUnits = 0U;
      victim->windowHit = false;
      shard.checkpointLru.pushFront(victim);
      shard.residentBytes -= freed;
      shard.windowReclaimableBytes -= freed;
      shard.checkpointBytes += kCheckpointEntryBytes;
      syncCheckpointBytesLocked(shard);
      ++shard.compactionCount;
      shard.syncApproxLocked();
      freedBytesOut += freed;
      if (unhit) recordTier1WindowWaste();
      return true;
    }
    const ShardEntryKey victimKey = *victim->keyPtr;
    const auto it = shard.resident.find(victimKey);
    eraseResidentLocked(shard, it, retired, /*countEviction=*/true, freedBytesOut);
    return true;
  }

  // Pass 2 reclaim inside one shard: evicts oldest Tier-2 DualCheckpoints entry.
  bool evictOneCheckpointLocked(CacheShard& shard, RetiredPayloads& retired,
                                std::size_t& freedBytesOut) {
    ResidentEntry* victim = shard.checkpointLru.tail;
    if (victim == nullptr) return false;
    const ShardEntryKey victimKey = *victim->keyPtr;
    const auto it = shard.resident.find(victimKey);
    eraseResidentLocked(shard, it, retired, /*countEviction=*/true, freedBytesOut);
    return true;
  }

  static std::pair<std::size_t, bool> entryCapacityMeta(const PreparedRay& state) noexcept {
    if (const auto* ep = state.eventPrefix.get()) {
      return {ep->events.capacity(), true};
    }
    if (const auto* prefix = state.prefix.get()) {
      return {prefix->state.points.capacity(), false};
    }
    return {0U, false};
  }

  void activateCacheLocked(const CacheIdentity& identity, RetiredDirectory& retired) {
    retired.rangeIndices.swap(sourceRangeIndices);
    std::size_t totalReturnedCredits = 0U;
    std::size_t totalFreedCp = 0U;
    for (CacheShard& shard : shards) {
      std::scoped_lock shardLock(shard.mutex);
      std::size_t freedResident = 0U;
      std::size_t freedLocal = 0U;
      std::size_t freedEntries = 0U;
      std::size_t freedCp = 0U;
      shard.drainLocked(retired, freedResident, freedLocal, freedEntries, freedCp);
      flushReportedLocked(shard);
      totalReturnedCredits += freedResident + freedLocal;
      totalFreedCp += freedCp;
      shard.activeCache = identity;
      shard.residentGeneration = residentGeneration;
    }
    if (totalReturnedCredits > 0U) {
      globalFreeCredits.fetch_add(static_cast<std::int64_t>(totalReturnedCredits),
                                  std::memory_order_acq_rel);
    }
    if (totalFreedCp > 0U) {
      totalCheckpointBytes.fetch_sub(totalFreedCp, std::memory_order_relaxed);
    }
    cachedHasResidents.store(false, std::memory_order_release);
    resetTier1Telemetry();
    statistics.hotCacheBytes = 0U;
    statistics.rangeIndexBytes = 0;
    sourceRangeIndices.resize(identity.sourceCount);
    activeCache = identity;
    indexBeam.reset();
  }

  [[nodiscard]] bool canRebindCacheLocked(std::optional<std::uint64_t> generation) const {
    return !generation || *generation == residentGeneration;
  }

  void ensureCache(const FlatFanCache& cache, std::optional<std::uint64_t> generation = std::nullopt) {
    const CacheIdentity identity = identifyCache(cache);
    RetiredDirectory retired;
    std::scoped_lock lock(mutex);
    if (activeCache != identity && canRebindCacheLocked(generation)) {
      activateCacheLocked(identity, retired);
    }
  }

  [[nodiscard]] std::shared_ptr<const SourceRangeIndex> rangeIndex(
      const FlatFanCache& cache, std::size_t sourceIndex, std::optional<std::uint64_t> generation) {
    const CacheIdentity identity = identifyCache(cache);
    const RangeIndexBeamKey beamKey{cache.beamConfiguration().family, cache.beamConfiguration().coordinates};
    RetiredDirectory retired;
    std::unique_lock lock(mutex);
    if ((activeCache != identity || indexBeam != beamKey) && !canRebindCacheLocked(generation)) {
      // The old query can still scan its own geometry, independently of the
      // currently bound indices and resident prefixes.
      lock.unlock();
      return buildSourceRangeIndex(cache, sourceIndex);
    }
    if (activeCache != identity) {
      activateCacheLocked(identity, retired);
    }
    if (!indexBeam || *indexBeam != beamKey) {
      retired.rangeIndices.insert(retired.rangeIndices.end(),
          std::make_move_iterator(sourceRangeIndices.begin()),
          std::make_move_iterator(sourceRangeIndices.end()));
      sourceRangeIndices.assign(identity.sourceCount, {});
      statistics.rangeIndexBytes = 0;
      indexBeam = beamKey;
    }
    if (sourceIndex >= sourceRangeIndices.size()) {
      // Preserve FlatFanCache::sourceRange's public bounds-check behavior.
      static_cast<void>(cache.sourceRange(sourceIndex));
    }
    if (sourceRangeIndices[sourceIndex]) return sourceRangeIndices[sourceIndex];
    // Build outside the lock so that other elements' indices (and queries that already have theirs) are not
    // held up. The index is a deterministic function of the cache, so a concurrent duplicate build is harmless:
    // the first published one wins.
    lock.unlock();
    auto built = buildSourceRangeIndex(cache, sourceIndex);
    lock.lock();
    if (!activeCache.has_value() || *activeCache != identity || !indexBeam ||
        *indexBeam != beamKey || sourceIndex >= sourceRangeIndices.size())
      return built;   // the cache was rebound meanwhile: use the index, do not publish it
    if (!sourceRangeIndices[sourceIndex]) {
      sourceRangeIndices[sourceIndex] = std::move(built);
      statistics.rangeIndexBytes += rangeIndexBytes(*sourceRangeIndices[sourceIndex]);
    }
    return sourceRangeIndices[sourceIndex];
  }

  [[nodiscard]] CandidateScanResult scanCandidates(
      const FlatFanCache& cache, std::size_t sourceIndex,
      double targetRangeMeters, GatherCandidateMode mode,
      std::optional<double> targetDepth = std::nullopt,
      std::optional<std::uint64_t> generation = std::nullopt,
      std::optional<double> minFrequencyHz = std::nullopt,
      std::vector<GaussianCandidateEnvelope>* gaussianEnvelopes = nullptr) {
    validateCandidateMode(mode);
    const auto start = std::chrono::steady_clock::now();
    CandidateScanResult scan;
    if (mode == GatherCandidateMode::FullScan) {
      scan = scanAllCandidates(cache, sourceIndex);
    } else if (cache.beamConfiguration().coordinates == swift_ray::core::CervenyCoordinateSystem::RayCentered) {
      if (targetDepth) {
        const auto blocks = rangeIndex(cache, sourceIndex, generation); // geometric beam block bounds (empty otherwise)
        scan = scanNormalCandidates(cache, sourceIndex, targetRangeMeters, *targetDepth, normalBlockViewOf(*blocks));
      } else {
        scan = scanAllCandidates(cache, sourceIndex);
      }
    } else {
      const auto index = rangeIndex(cache, sourceIndex, generation);
      scan = queryIndexedCandidates(cache, sourceIndex, targetRangeMeters, *index, targetDepth,
                                    minFrequencyHz, gaussianEnvelopes);
    }
    // G support is entirely geometric. Apply the original arithmetic and
    // boundary predicate before projecting any frequency-dependent physics.
    if (targetDepth && mode == GatherCandidateMode::Filtered &&
        cache.beamConfiguration().family == swift_ray::core::BeamFamily::GeometricHat &&
        cache.beamConfiguration().coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian) {
      const double q0 = cache.sourceRange(sourceIndex).sourceSoundSpeed /
                        cache.sourceRange(sourceIndex).launchAngleStep;
      const auto end = std::remove_if(scan.candidates.begin(), scan.candidates.end(),
          [&](const GatherSegmentCandidate& candidate) {
        ++scan.supportCheckCount;
        const auto& ray = cache.rays().at(candidate.rayIndex);
        const auto* points = cache.stepsPool().data() + ray.stepOffset;
        const auto& left = points[candidate.leftPointIndex];
        const auto& right = points[candidate.rightPointIndex];
        const auto segment = right.position - left.position;
        const double length = norm(segment);
        if (length < 1000.0 * spacing(right.position.range)) {
          ++scan.supportRejectedCount; return true;
        }
        const auto tangent = segment / length;
        const swift_ray::core::Vec2 normal{-tangent.depth, tangent.range};
        const swift_ray::core::Vec2 offset{targetRangeMeters - left.position.range,
                                     *targetDepth - left.position.depth};
        const double weight = (offset.range * tangent.range + offset.depth * tangent.depth) / length;
        const double distance = std::abs(offset.range * normal.range + offset.depth * normal.depth);
        const double leftQ = cache.q1At(ray.stepOffset + candidate.leftPointIndex);
        const double rightQ = cache.q1At(ray.stepOffset + candidate.rightPointIndex);
        const double q = leftQ + weight * (rightQ - leftQ);
        const bool rejected = distance >= std::abs(q / q0);
        if (rejected) ++scan.supportRejectedCount;
        return rejected;
      });
      scan.candidates.erase(end, scan.candidates.end());
    }
    {
      const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      const std::size_t scratchBytes = scan.candidates.capacity() * sizeof(GatherSegmentCandidate);
      if (activeStageTimings != nullptr) {
        activeStageTimings->localScanSeconds += elapsed;
        activeStageTimings->candidateQuerySeconds += elapsed;
        activeStageTimings->queryScratchPeakBytes =
            std::max(activeStageTimings->queryScratchPeakBytes, scratchBytes);
      } else {
        std::scoped_lock lock(mutex);
        statistics.candidateQuerySeconds += elapsed;
        statistics.queryScratchPeakBytes = std::max(statistics.queryScratchPeakBytes, scratchBytes);
      }
    }
    return scan;
  }

  [[nodiscard]] std::vector<CandidateScanResult> scanFullFans(
      const FlatFanCache& cache, std::size_t workers);

  void recordScan(const CandidateScanResult& scan, std::size_t queries = 1U) {
    if (activeStageTimings != nullptr) {
      activeStageTimings->queryCount += queries;
      activeStageTimings->rayCountConsidered += queries * scan.rayCount;
      activeStageTimings->fanSegmentCount += queries * scan.segmentCount;
      activeStageTimings->segmentCountExamined += queries * scan.exactCheckCount;
      activeStageTimings->indexHitCount += queries * scan.indexHitCount;
      activeStageTimings->supportCheckCount += queries * scan.supportCheckCount;
      activeStageTimings->supportRejectedCount += queries * scan.supportRejectedCount;
      activeStageTimings->candidateSegmentCount += queries * scan.candidates.size();
      activeStageTimings->duplicateCandidateCount += queries * scan.duplicateCount;
      return;
    }
    std::scoped_lock lock(mutex);
    statistics.queryCount += queries;
    statistics.rayCountConsidered += queries * scan.rayCount;
    statistics.fanSegmentCount += queries * scan.segmentCount;
    statistics.segmentCountExamined += queries * scan.exactCheckCount;
    statistics.indexHitCount += queries * scan.indexHitCount;
    statistics.supportCheckCount += queries * scan.supportCheckCount;
    statistics.supportRejectedCount += queries * scan.supportRejectedCount;
    statistics.candidateSegmentCount += queries * scan.candidates.size();
    statistics.duplicateCandidateCount += queries * scan.duplicateCount;
  }

  [[nodiscard]] bool sparseWindow(const FlatFanCache& cache, std::size_t rayIndex,
      double frequencyHz, std::size_t left, std::size_t right,
      swift_ray::core::ProjectionPrefix& prefix) {
    FetchTimingScope fetchTiming;
    const bool timed = activeStageTimings != nullptr && activeStageTimings->collectCacheLockTimings;
    const auto start = timed ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
    const auto replayed = cache.projectSparseInfluenceWindow(rayIndex, frequencyHz, left, right, prefix);
    if (!replayed) return false;
    validateProjectedPoints(prefix.state.points, true);
    const double elapsed = timed
        ? std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
        : 0.0;
    const std::size_t scratchBytes =
        sizeof(prefix) + prefix.state.points.capacity() * sizeof(swift_ray::core::RayFrequencyPoint);
    if (activeStageTimings != nullptr) {
      ++activeStageTimings->sparseWindowCount;
      activeStageTimings->sparseReplayedPointCount += *replayed;
      activeStageTimings->requestedPointCount += right - left + 1U;
      activeStageTimings->physicsPreparationSeconds += elapsed;
      activeStageTimings->queryScratchPeakBytes =
          std::max(activeStageTimings->queryScratchPeakBytes, scratchBytes);
    } else {
      std::scoped_lock lock(mutex);
      ++statistics.sparseWindowCount;
      statistics.sparseReplayedPointCount += *replayed;
      statistics.requestedPointCount += right - left + 1U;
      statistics.physicsPreparationSeconds += elapsed;
      statistics.queryScratchPeakBytes = std::max(statistics.queryScratchPeakBytes, scratchBytes);
    }
    return true;
  }

  [[nodiscard]] std::shared_ptr<const PreparedRay> sparseState(
      const FlatFanCache& cache, std::size_t rayIndex, double frequencyHz,
      const swift_ray::core::CartesianCervenyInfluence* cc,
      const swift_ray::core::RayCenteredCervenyInfluence* rc, std::size_t requiredPoints,
      std::size_t minPoint = 0U) {
    FetchTimingScope fetchTiming;
    const auto rayPointCount = cache.rays().at(rayIndex).stepCount;
    requiredPoints = std::min(requiredPoints, rayPointCount);
    const auto requestedPoints = requiredPoints;
    const bool windowed = (cc != nullptr || rc != nullptr) && minPoint > 0U && minPoint < requiredPoints;
    const std::size_t reqBegin = windowed ? minPoint : 0U;
    if (!windowed) {
      // Preserve the existing beam preparation extent and its image conventions.
      constexpr std::size_t blockPoints = 64U;
      if (requiredPoints % blockPoints != 0U)
        requiredPoints += std::min(blockPoints - requiredPoints % blockPoints,
                                   rayPointCount - requiredPoints);
    }
    const bool timed = activeStageTimings != nullptr && activeStageTimings->collectCacheLockTimings;
    const auto start = timed ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
    auto projected = std::make_shared<PreparedRay>();
    auto prefix = std::make_shared<swift_ray::core::ProjectionPrefix>();
    const auto replayed = cache.projectSparseInfluenceWindow(
        rayIndex, frequencyHz, reqBegin, requiredPoints - 1U, *prefix);
    if (!replayed) {
      if (windowed) {
        const std::size_t fi = cache.sparseRayFirstInactivePoint(rayIndex, frequencyHz);
        if (activeStageTimings != nullptr) {
          activeStageTimings->requestedPointCount += requestedPoints;
        } else {
          std::scoped_lock lock(mutex);
          statistics.requestedPointCount += requestedPoints;
        }
        return makeTerminalInactiveState(frequencyHz, fi, rayPointCount);
      }
      throw std::logic_error("Gather sparse projection has no source point");
    }
    projected->prefix = std::move(prefix);
    validateProjectedPoints(projected->prefix->state.points);
    swift_ray::core::InfluenceScratchScope projectionScratch(preparedRayBytes(*projected));
    const auto beamStart = timed ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
    const auto beamBytes = prepareBeamData(cache, rayIndex, frequencyHz, *projected, cc, rc);
    swift_ray::core::InfluenceScratchScope beamScratch(beamBytes);
    const auto end = timed ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};
    const auto bytes = sizeof(PreparedRay) + sizeof(swift_ray::core::ProjectionPrefix) +
        projected->prefix->state.points.capacity() * sizeof(swift_ray::core::RayFrequencyPoint) + beamBytes;
    const double physElapsed = timed ? std::chrono::duration<double>(beamStart - start).count() : 0.0;
    const double beamElapsed = timed ? std::chrono::duration<double>(end - beamStart).count() : 0.0;
    if (activeStageTimings != nullptr) {
      activeStageTimings->requestedPointCount += requestedPoints;
      activeStageTimings->sparseReplayedPointCount += *replayed;
      activeStageTimings->sparseReconstructedPointCount += projected->prefix->state.points.size();
      activeStageTimings->physicsPreparationSeconds += physElapsed;
      activeStageTimings->beamPreparationSeconds += beamElapsed;
      activeStageTimings->queryScratchPeakBytes =
          std::max(activeStageTimings->queryScratchPeakBytes, bytes);
    } else {
      std::scoped_lock lock(mutex);
      statistics.requestedPointCount += requestedPoints;
      statistics.sparseReplayedPointCount += *replayed;
      statistics.sparseReconstructedPointCount += projected->prefix->state.points.size();
      statistics.physicsPreparationSeconds += physElapsed;
      statistics.beamPreparationSeconds += beamElapsed;
      statistics.queryScratchPeakBytes = std::max(statistics.queryScratchPeakBytes, bytes);
    }
    return projected;
  }

  [[nodiscard]] std::size_t resolveTotalActivePointCount(
      const QueryOptions& query, const FlatFanCache& cache, std::size_t rayIndex,
      double frequencyHz, const swift_ray::core::ProjectionPrefix& prefix,
      const swift_ray::core::FrequencySspPrepared* frequencyPrepared) {
    const std::size_t rayPointCount = cache.rays().at(rayIndex).stepCount;
    if (prefix.firstInactivePoint.has_value()) {
      return std::min(rayPointCount, *prefix.firstInactivePoint + 1U);
    }
    const std::size_t preparedEnd = prefix.preparedPointCount();
    if (preparedEnd >= rayPointCount) {
      return rayPointCount;
    }
    if (const auto freqIdx = cache.findFrequencyIndex(frequencyHz);
        freqIdx && cache.hasFrequencyRay(*freqIdx, rayIndex)) {
      const std::size_t fi = cache.firstInactivePoint(*freqIdx, rayIndex);
      return fi < rayPointCount ? fi + 1U : rayPointCount;
    }

    const ShardEntryKey baseKey{
        .rayIndex = rayIndex,
        .frequencyBits = std::bit_cast<std::uint64_t>(frequencyHz),
        .physicsGeneration = cache.physicsGeneration(),
        .beamId = 0U,
        .eventPrefix = false,
    };
    const std::size_t shardIdx = cacheShardIndex(baseKey);
    CacheShard& shard = shards[shardIdx];
    const bool timedLocks = query.values.collectCacheLockTimings || query.values.collectDetailedStatistics;
    const bool hasResidents =
        cachedBudgetBytes.load(std::memory_order_acquire) > 0U &&
        cachedHasResidents.load(std::memory_order_acquire);
    if (hasResidents) {
      ShardCacheLock lock(*this, shard.mutex, timedLocks);
      if (const auto found = shard.resident.find(baseKey);
          found != shard.resident.end() && found->second.hasCheckpoints &&
          found->second.checkpoints.firstInactivePoint != kNoInactivePoint) {
        const std::size_t fi = static_cast<std::size_t>(found->second.checkpoints.firstInactivePoint);
        return fi < rayPointCount ? fi + 1U : rayPointCount;
      }
    }

    const auto preparedSsp = frequencyPrepared ? nullptr : cache.prepareRayFrequency(frequencyHz);
    const swift_ray::core::FrequencySspPrepared& sspRef =
        frequencyPrepared ? *frequencyPrepared : *preparedSsp;
    const std::size_t fi = cache.findFirstInactiveRayFrom(rayIndex, sspRef, prefix.endCheckpoint());
    if (cachedBudgetBytes.load(std::memory_order_acquire) > 0U &&
        rayPointCount < static_cast<std::size_t>(kNoInactivePoint)) {
      ShardCacheLock lock(*this, shard.mutex, timedLocks);
      if (const auto found = shard.resident.find(baseKey);
          found != shard.resident.end() && found->second.hasCheckpoints &&
          found->second.checkpoints.firstInactivePoint == kNoInactivePoint) {
        found->second.checkpoints.firstInactivePoint = static_cast<std::uint32_t>(fi);
      }
    }
    return fi < rayPointCount ? fi + 1U : rayPointCount;
  }

  [[nodiscard]] static std::shared_ptr<const PreparedRay> makeTerminalInactiveState(
      double frequencyHz, std::size_t firstInactivePoint, std::size_t geometryPointCount) {
    auto state = std::make_shared<PreparedRay>();
    auto prefix = std::make_shared<swift_ray::core::ProjectionPrefix>();
    prefix->firstInactivePoint = firstInactivePoint;
    prefix->pointOffset = firstInactivePoint + 1U;
    prefix->state.frequency = frequencyHz;
    prefix->state.influenceGeometryPointCount = geometryPointCount;
    state->prefix = std::move(prefix);
    return state;
  }

  // Non-resident on-demand lossless event prefix: avoids cache insertion, shard locking,
  // and eviction churn under zero budget, ultra-tight budgets, or wide ray spans.
  [[nodiscard]] std::shared_ptr<const PreparedRay> onDemandEventPrefixState(
      const QueryOptions& query, const FlatFanCache& cache, std::size_t rayIndex,
      double frequencyHz, std::size_t requiredPoints,
      const swift_ray::core::FrequencySspPrepared* frequencyPrepared) {
    FetchTimingScope fetchTiming;
    const bool timedLocks =
        query.values.collectCacheLockTimings || query.values.collectDetailedStatistics;
    const auto rayPointCount = cache.rays().at(rayIndex).stepCount;
    requiredPoints = std::min(requiredPoints, rayPointCount);
    const auto requestedPoints = requiredPoints;

    query.observe(QueryEvent::PreparingPrefix);
    const auto preparationStart = timedLocks ? std::chrono::steady_clock::now()
                                             : std::chrono::steady_clock::time_point{};
    auto projected = std::make_shared<PreparedRay>();
    auto ep = std::make_shared<swift_ray::core::LosslessEventPrefix>();
    const auto preparedSsp = frequencyPrepared ? nullptr : cache.prepareRayFrequency(frequencyHz);
    cache.resumeLosslessEventsRay(
        rayIndex, frequencyPrepared ? *frequencyPrepared : *preparedSsp, requiredPoints, *ep);
    const std::size_t newlyProjected = ep->events.size();
    const std::size_t epBytes =
        sizeof(swift_ray::core::LosslessEventPrefix) +
        ep->events.capacity() * sizeof(swift_ray::core::ReflectionEventPrefixEntry);
    swift_ray::core::InfluenceScratchScope physicsScratch(epBytes);
    projected->eventPrefix = std::move(ep);
    const std::size_t payloadBytes = preparedRayBytes(*projected);
    const double physElapsed = timedLocks
        ? std::chrono::duration<double>(std::chrono::steady_clock::now() - preparationStart).count()
        : 0.0;
    if (activeStageTimings != nullptr) {
      activeStageTimings->requestedPointCount += requestedPoints;
      ++activeStageTimings->hotCacheMissCount;
      activeStageTimings->projectedPointCount += newlyProjected;
      activeStageTimings->physicsPreparationSeconds += physElapsed;
      activeStageTimings->queryScratchPeakBytes =
          std::max(activeStageTimings->queryScratchPeakBytes, payloadBytes);
    } else {
      std::scoped_lock statsLock(mutex);
      statistics.requestedPointCount += requestedPoints;
      ++statistics.hotCacheMissCount;
      statistics.projectedPointCount += newlyProjected;
      statistics.physicsPreparationSeconds += physElapsed;
      statistics.queryScratchPeakBytes =
          std::max(statistics.queryScratchPeakBytes, payloadBytes);
    }
    return projected;
  }

  [[nodiscard]] std::shared_ptr<const PreparedRay>
  physicalState(const QueryOptions& query, const FlatFanCache& cache, std::size_t rayIndex,
                double frequencyHz,
                std::optional<std::size_t> frequencyIndex,
                const swift_ray::core::CartesianCervenyInfluence* cc = nullptr,
                const swift_ray::core::RayCenteredCervenyInfluence* rc = nullptr,
                std::size_t requiredPoints = std::numeric_limits<std::size_t>::max(),
                const swift_ray::core::FrequencySspPrepared* frequencyPrepared = nullptr,
                bool useEventPrefix = false,
                std::size_t minPoint = 0U,
                bool allowCheckpoints = true) {
    FetchTimingScope fetchTiming;
    const bool timedLocks = query.values.collectCacheLockTimings || query.values.collectDetailedStatistics;
    const auto rayPointCount = cache.rays().at(rayIndex).stepCount;
    requiredPoints = std::min(requiredPoints, rayPointCount);
    const bool compactAllowed =
        allowCheckpoints && rayPointCount < static_cast<std::size_t>(kNoInactivePoint);
    const bool useWindow = compactAllowed && !useEventPrefix;
    const std::size_t reqBegin = useWindow ? std::min(minPoint, requiredPoints > 0U ? requiredPoints - 1U : 0U) : 0U;
    const auto requestedPoints = requiredPoints;
    if (!cc && !rc && !compactAllowed) {
      // Non-compact callers require full prefixes [0, requiredPoints); align
      // to 64-point blocks to amortize continuation.
      constexpr std::size_t blockPoints = 64U;
      if (requiredPoints % blockPoints != 0U)
        requiredPoints += std::min(blockPoints - requiredPoints % blockPoints,
                                   rayPointCount - requiredPoints);
    }
    if (frequencyIndex.has_value() &&
        cache.hasFrequencyRay(*frequencyIndex, rayIndex)) {
      if (activeStageTimings != nullptr) {
        activeStageTimings->requestedPointCount += requestedPoints;
        ++activeStageTimings->hotCacheHitCount;
      } else {
        std::scoped_lock statsLock(mutex);
        statistics.requestedPointCount += requestedPoints;
        ++statistics.hotCacheHitCount;
      }
      return {};
    }

    const std::uint32_t beamId = (cc || rc) ? internBeamId(cache.beamConfiguration()) : 0U;
    const ShardEntryKey entryKey{
        .rayIndex = rayIndex,
        .frequencyBits = std::bit_cast<std::uint64_t>(frequencyHz),
        .physicsGeneration = cache.physicsGeneration(),
        .beamId = beamId,
        .eventPrefix = useEventPrefix,
    };
    const FlightKey flightKey{
        .cache = identifyCache(cache),
        .residentGeneration = query.residentGeneration,
        .entry = entryKey,
    };
    const std::size_t shardIdx = cacheShardIndex(entryKey);
    CacheShard& shard = shards[shardIdx];
    bool accountRequest = true;
    for (;;) {
      if (accountRequest && !cc && !rc) {
        if (activeStageTimings != nullptr) {
          activeStageTimings->requestedPointCount += requestedPoints;
        } else {
          std::scoped_lock statsLock(mutex);
          statistics.requestedPointCount += requestedPoints;
        }
      }
      accountRequest = false;
      const bool emptyZeroBudget =
          cachedBudgetBytes.load(std::memory_order_acquire) == 0U &&
          !cachedHasResidents.load(std::memory_order_acquire);
      if (!emptyZeroBudget) {
        std::shared_ptr<const PreparedRay> hit;
        std::optional<std::pair<std::size_t, std::size_t>> terminalInactive;
        {
          ShardCacheLock lock(*this, shard.mutex, timedLocks);
          const auto found = shard.resident.find(entryKey);
          if (found != shard.resident.end()) {
            ResidentEntry& entry = found->second;
            if (entry.tier != EntryTier::Checkpoint) {
              if (entry.state->coversInfluenceWindow(reqBegin, requiredPoints)) {
                const bool crossBatch = entry.lastTouchQuery < query.querySeq;
                const bool terminalInactiveWindow =
                    entry.state->prefix && entry.state->prefix->firstInactivePoint.has_value() &&
                    *entry.state->prefix->firstInactivePoint < reqBegin;
                entry.lastTouchEpoch = nextLruEpoch();
                entry.lastTouchQuery = query.querySeq;
                if (!terminalInactiveWindow) entry.windowHit = true;
                shard.windowLru.moveToFront(&entry);
                shard.syncApproxLocked();
                hit = entry.state;
                if (entry.tier == EntryTier::Window && crossBatch && !terminalInactiveWindow) {
                  recordTier1WindowHit();
                }
              } else if (entry.hasCheckpoints &&
                         entry.checkpoints.firstInactivePoint < reqBegin) {
                entry.lastTouchEpoch = nextLruEpoch();
                entry.lastTouchQuery = query.querySeq;
                shard.windowLru.moveToFront(&entry);
                shard.syncApproxLocked();
                terminalInactive.emplace(entry.checkpoints.firstInactivePoint,
                                         entry.checkpoints.geometryPointCount);
              }
            } else if (entry.hasCheckpoints &&
                       entry.checkpoints.firstInactivePoint < reqBegin) {
              entry.lastTouchEpoch = nextLruEpoch();
              entry.lastTouchQuery = query.querySeq;
              shard.checkpointLru.moveToFront(&entry);
              shard.syncApproxLocked();
              terminalInactive.emplace(entry.checkpoints.firstInactivePoint,
                                       entry.checkpoints.geometryPointCount);
            }
          }
        }
        if (terminalInactive) {
          hit = makeTerminalInactiveState(frequencyHz, terminalInactive->first,
                                          terminalInactive->second);
        }
        if (hit) {
          if (activeStageTimings != nullptr) ++activeStageTimings->hotCacheHitCount;
          else {
            std::scoped_lock statsLock(mutex);
            ++statistics.hotCacheHitCount;
          }
          return hit;
        }
      }
      bool joined = false;
      double localFlightWait = 0.0;
      double* flightWaitTarget = timedLocks
          ? (activeStageTimings ? &activeStageTimings->flightWaitSeconds : &localFlightWait)
          : nullptr;
      const auto prepared = preparations.run(flightKey, [&] {
        return preparePhysicalState(query, cache, flightKey, shardIdx, rayIndex, frequencyHz, cc, rc,
                                    reqBegin, requiredPoints, frequencyPrepared, useEventPrefix,
                                    compactAllowed);
      }, joined, flightWaitTarget);
      if (timedLocks && !activeStageTimings && localFlightWait > 0.0) {
        std::scoped_lock lock(mutex);
        statistics.hotCacheFlightWaitSeconds += localFlightWait;
      }
      if (prepared->coversInfluenceWindow(reqBegin, requiredPoints)) {
        if (joined) {
          if (activeStageTimings != nullptr) ++activeStageTimings->hotCacheHitCount;
          else {
            std::scoped_lock statsLock(mutex);
            ++statistics.hotCacheHitCount;
          }
        }
        return prepared;
      }
      // A different in-flight window may have won; loop to resume from its published state.
    }
  }

  [[nodiscard]] std::shared_ptr<const PreparedRay>
  preparePhysicalState(const QueryOptions& query, const FlatFanCache& cache, const FlightKey& flightKey,
      std::size_t shardIdx, std::size_t rayIndex, double frequencyHz,
      const swift_ray::core::CartesianCervenyInfluence* cc,
      const swift_ray::core::RayCenteredCervenyInfluence* rc,
      std::size_t reqBegin, std::size_t requiredPoints,
      const swift_ray::core::FrequencySspPrepared* frequencyPrepared,
      bool useEventPrefix = false,
      bool allowCheckpoints = true) {
    const bool timedLocks = query.values.collectCacheLockTimings || query.values.collectDetailedStatistics;
    const ShardEntryKey& key = flightKey.entry;
    CacheShard& shard = shards[shardIdx];
    std::shared_ptr<const PreparedRay> previous;
    std::shared_ptr<PreparedRay> reusable;
    std::optional<DualCheckpoints> priorCheckpoints;
    std::optional<swift_ray::core::CompactPrefixCheckpoint> priorWindowStartCp;
    bool priorHadWindow = false;
    bool countedAsResume = false;

    const bool emptyZeroBudget =
        !cachedHasResidents.load(std::memory_order_acquire) &&
        cachedBudgetBytes.load(std::memory_order_acquire) == 0U;
    if (emptyZeroBudget) {
      if (activeStageTimings != nullptr) ++activeStageTimings->hotCacheMissCount;
      else {
        std::scoped_lock statsLock(mutex);
        ++statistics.hotCacheMissCount;
      }
    } else {
      std::shared_ptr<const PreparedRay> hit;
      std::optional<std::pair<std::size_t, std::size_t>> terminalInactive;
      {
        ShardCacheLock lock(*this, shard.mutex, timedLocks);
        const auto found = shard.resident.find(key);
        if (found != shard.resident.end()) {
          ResidentEntry& entry = found->second;
          if (entry.tier != EntryTier::Checkpoint) {
            if (entry.state->coversInfluenceWindow(reqBegin, requiredPoints)) {
              const bool crossBatch = entry.lastTouchQuery < query.querySeq;
              const bool terminalInactiveWindow =
                  entry.state->prefix && entry.state->prefix->firstInactivePoint.has_value() &&
                  *entry.state->prefix->firstInactivePoint < reqBegin;
              entry.lastTouchEpoch = nextLruEpoch();
              entry.lastTouchQuery = query.querySeq;
              if (!terminalInactiveWindow) entry.windowHit = true;
              shard.windowLru.moveToFront(&entry);
              shard.syncApproxLocked();
              hit = entry.state;
              if (entry.tier == EntryTier::Window && crossBatch && !terminalInactiveWindow) {
                recordTier1WindowHit();
              }
            } else if (entry.hasCheckpoints &&
                       entry.checkpoints.firstInactivePoint < reqBegin) {
              entry.lastTouchEpoch = nextLruEpoch();
              entry.lastTouchQuery = query.querySeq;
              shard.windowLru.moveToFront(&entry);
              shard.syncApproxLocked();
              terminalInactive.emplace(entry.checkpoints.firstInactivePoint,
                                       entry.checkpoints.geometryPointCount);
            } else {
              bool overlapsForward = false;
              if (entry.hasCheckpoints) {
                priorCheckpoints = entry.checkpoints;
                priorHadWindow = entry.state && entry.state->prefix && !entry.state->prefix->state.points.empty();
                if (priorHadWindow) {
                  priorWindowStartCp = entry.state->prefix->startCheckpoint();
                }
                overlapsForward =
                    priorHadWindow &&
                    !entry.state->prefix->firstInactivePoint.has_value() &&
                    entry.state->prefix->pointOffset <= reqBegin &&
                    reqBegin < entry.state->prefix->preparedPointCount() &&
                    entry.state->prefix->preparedPointCount() < requiredPoints;
                countedAsResume = overlapsForward ||
                    entry.checkpoints.hi.pointIndex <= reqBegin ||
                    entry.checkpoints.lo.pointIndex <= reqBegin;
              } else {
                countedAsResume = true;
              }
              if (entry.tier == EntryTier::Window) {
                if (overlapsForward && entry.lastTouchQuery < query.querySeq) {
                  recordTier1WindowHit();
                } else if (!overlapsForward && !entry.windowHit) {
                  recordTier1WindowWaste();
                }
              }
              const bool exclusiveState = isExclusiveSharedOwner(entry.state);
              const bool exclusivePayload = exclusiveState && (useEventPrefix
                  ? isExclusiveSharedOwner(entry.state->eventPrefix)
                  : isExclusiveSharedOwner(entry.state->prefix));
              if (exclusiveState && (cc || rc || exclusivePayload)) {
                reusable = std::const_pointer_cast<PreparedRay>(entry.state);
                const std::size_t removedBytes = entry.totalBytes;
                shard.windowLru.unlink(&entry);
                const std::size_t reclaimable =
                    entry.tier == EntryTier::Window ? entry.windowBytes : removedBytes;
                shard.windowReclaimableBytes -= reclaimable;
                shard.accountEraseLocked(found->first, entry);
                shard.residentBytes -= removedBytes;
                shard.localCreditBytes += removedBytes;
                shard.resident.erase(found);
                shard.syncApproxLocked();
                returnExcessLocalCreditsLocked(shard);
              } else {
                entry.lastTouchEpoch = nextLruEpoch();
                entry.lastTouchQuery = query.querySeq;
                shard.windowLru.moveToFront(&entry);
                shard.syncApproxLocked();
                previous = entry.state;
              }
            }
          } else if (entry.hasCheckpoints) {
            if (entry.checkpoints.firstInactivePoint < reqBegin) {
              entry.lastTouchEpoch = nextLruEpoch();
              entry.lastTouchQuery = query.querySeq;
              shard.checkpointLru.moveToFront(&entry);
              shard.syncApproxLocked();
              terminalInactive.emplace(entry.checkpoints.firstInactivePoint,
                                       entry.checkpoints.geometryPointCount);
            } else {
              priorCheckpoints = entry.checkpoints;
              countedAsResume =
                  entry.checkpoints.hi.pointIndex <= reqBegin ||
                  entry.checkpoints.lo.pointIndex <= reqBegin;
              entry.lastTouchEpoch = nextLruEpoch();
              entry.lastTouchQuery = query.querySeq;
              shard.checkpointLru.moveToFront(&entry);
              shard.syncApproxLocked();
            }
          }
        }
      }
      if (terminalInactive) {
        hit = makeTerminalInactiveState(frequencyHz, terminalInactive->first,
                                        terminalInactive->second);
      }
      if (hit) {
        if (activeStageTimings != nullptr) ++activeStageTimings->hotCacheHitCount;
        else {
          std::scoped_lock statsLock(mutex);
          ++statistics.hotCacheHitCount;
        }
        return hit;
      }
      if (countedAsResume) {
        if (activeStageTimings != nullptr) ++activeStageTimings->prefixResumeCount;
        else {
          std::scoped_lock statsLock(mutex);
          ++statistics.prefixResumeCount;
        }
      } else {
        if (activeStageTimings != nullptr) ++activeStageTimings->hotCacheMissCount;
        else {
          std::scoped_lock statsLock(mutex);
          ++statistics.hotCacheMissCount;
        }
      }
    }

    swift_ray::core::InfluenceScratchScope physicsScratch(0);
    const bool exclusiveOwner = static_cast<bool>(reusable);
    std::shared_ptr<PreparedRay> projected;
    if (cc || rc || useEventPrefix) {
      projected = reusable ? std::move(reusable)
          : previous ? std::make_shared<PreparedRay>(*previous)
                     : std::make_shared<PreparedRay>();
    } else {
      projected = reusable ? std::move(reusable) : std::make_shared<PreparedRay>();
    }

    const auto preparationStart = timedLocks ? std::chrono::steady_clock::now()
                                             : std::chrono::steady_clock::time_point{};
    std::size_t newlyProjected = 0U;
    std::size_t copied = 0U;
    DualCheckpoints updatedCheckpoints{};
    bool hasUpdatedCheckpoints = false;
    bool markWindowHit = false;
    bool isLosslessWindow = false;

    if (cc || rc) {
      projected->prefix = physicalState(query, cache, rayIndex, frequencyHz, std::nullopt,
                                        nullptr, nullptr, requiredPoints, frequencyPrepared,
                                        /*useEventPrefix=*/false, reqBegin,
                                        /*allowCheckpoints=*/allowCheckpoints)->prefix;
    } else if (useEventPrefix) {
      query.observe(QueryEvent::PreparingPrefix);
      auto ep = previous ? std::make_shared<swift_ray::core::LosslessEventPrefix>(*previous->eventPrefix)
          : projected->eventPrefix ? std::const_pointer_cast<swift_ray::core::LosslessEventPrefix>(projected->eventPrefix)
                                   : std::make_shared<swift_ray::core::LosslessEventPrefix>();
      const auto oldEvents = ep->events.size();
      copied = previous ? oldEvents : 0U;
      const auto prepared = frequencyPrepared ? nullptr : cache.prepareRayFrequency(frequencyHz);
      cache.resumeLosslessEventsRay(rayIndex, frequencyPrepared ? *frequencyPrepared : *prepared,
                                    requiredPoints, *ep);
      physicsScratch.setBytes(sizeof(swift_ray::core::LosslessEventPrefix) +
          ep->events.capacity() * sizeof(swift_ray::core::ReflectionEventPrefixEntry));
      newlyProjected = ep->events.size() - oldEvents;
      projected->eventPrefix = std::move(ep);
    } else {
      query.observe(QueryEvent::PreparingPrefix);
      const auto preparedSsp = frequencyPrepared ? nullptr : cache.prepareRayFrequency(frequencyHz);
      const swift_ray::core::FrequencySspPrepared& sspRef =
          frequencyPrepared ? *frequencyPrepared : *preparedSsp;
      isLosslessWindow = sspRef.lossless;
      const auto rayPointCount = cache.rays().at(rayIndex).stepCount;

      const swift_ray::core::ProjectionPrefix* sourceWindow =
          previous && previous->prefix ? previous->prefix.get()
          : (projected->prefix ? projected->prefix.get() : nullptr);
      const bool canExtendOverlap =
          sourceWindow != nullptr &&
          !sourceWindow->state.points.empty() &&
          !sourceWindow->firstInactivePoint.has_value() &&
          sourceWindow->pointOffset <= reqBegin &&
          reqBegin < sourceWindow->preparedPointCount() &&
          sourceWindow->preparedPointCount() < requiredPoints;

      std::shared_ptr<swift_ray::core::ProjectionPrefix> prefix;
      if (canExtendOverlap) {
        const std::size_t oldStart = sourceWindow->pointOffset;
        const std::size_t oldEnd = sourceWindow->preparedPointCount();
        const std::size_t oldStartEventIndex = sourceWindow->startEventIndex;
        const std::size_t oldStartSegmentIndex = sourceWindow->startSegmentIndex;
        const std::size_t shift = reqBegin - oldStart;
        const std::size_t overlapCount = oldEnd - reqBegin;
        const auto oldStartCp = sourceWindow->startCheckpoint();
        const auto path = cache.projectionView(rayIndex);
        if (previous) {
          // Shared reader holds `previous->prefix`: copy only the overlapping
          // slice [reqBegin, oldEnd) instead of historical [0, oldEnd).
          prefix = std::make_shared<swift_ray::core::ProjectionPrefix>();
          static_cast<swift_ray::core::ProjectionContinuation&>(*prefix) = *sourceWindow;
          prefix->state.frequency = sourceWindow->state.frequency;
          prefix->state.influenceGeometryPointCount = sourceWindow->state.influenceGeometryPointCount;
          prefix->pointOffset = reqBegin;
          prefix->state.points.reserve(requiredPoints - reqBegin);
          prefix->state.points.assign(
              sourceWindow->state.points.begin() + static_cast<std::ptrdiff_t>(shift),
              sourceWindow->state.points.end());
          copied = overlapCount;
        } else {
          // Exclusive ownership + acquire fence already confirmed on `reusable->prefix`.
          prefix = std::const_pointer_cast<swift_ray::core::ProjectionPrefix>(projected->prefix);
          if (shift > 0U) {
            std::move(prefix->state.points.begin() + static_cast<std::ptrdiff_t>(shift),
                      prefix->state.points.end(), prefix->state.points.begin());
            prefix->state.points.resize(overlapCount);
            prefix->pointOffset = reqBegin;
          }
          if (prefix->state.points.capacity() < requiredPoints - reqBegin) {
            prefix->state.points.reserve(requiredPoints - reqBegin);
          }
        }
        if (shift > 0U) {
          std::size_t evIdx = oldStartEventIndex;
          std::size_t seg = oldStartSegmentIndex;
          const auto& sspProfile = cache.environment().soundSpeedProfile();
          const auto& sspNodes = sspProfile.points();
          const bool multiSegment = sspNodes.size() > 2U;
          const bool quadSsp =
              sspProfile.interpolationKind() == swift_ray::core::SspInterpolationKind::Quadrilateral;
          if (sspRef.lossless || sspRef.uniformSoundSpeed.has_value()) {
            while (evIdx < path.events.size() && path.events[evIdx].rayPointIndex < reqBegin) {
              if (multiSegment) {
                seg = locateSspSegment(sspNodes, path.events[evIdx].position.depth, seg, quadSsp);
              }
              ++evIdx;
            }
          } else if (multiSegment) {
            for (std::size_t edge = oldStart; edge < reqBegin; ++edge) {
              if (evIdx < path.events.size() && path.events[evIdx].rayPointIndex == edge) {
                seg = locateSspSegment(sspNodes, path.events[evIdx].position.depth, seg, quadSsp);
                ++evIdx;
              } else {
                const std::size_t startSeg =
                    locateSspSegment(sspNodes, path.points[edge].position.depth, seg, quadSsp);
                seg = locateSspSegment(sspNodes, path.points[edge + 1U].position.depth, startSeg, quadSsp);
              }
            }
          } else {
            while (evIdx < path.events.size() && path.events[evIdx].rayPointIndex < reqBegin) {
              ++evIdx;
            }
          }
          prefix->startEventIndex = evIdx;
          prefix->startSegmentIndex = seg;
        } else {
          prefix->startEventIndex = oldStartEventIndex;
          prefix->startSegmentIndex = oldStartSegmentIndex;
        }
        cache.resumeInfluenceRay(rayIndex, sspRef, requiredPoints, *prefix);
        newlyProjected = prefix->preparedPointCount() - oldEnd;
        validateProjectedPoints(
            std::span(prefix->state.points).subspan(oldEnd - prefix->pointOffset),
            prefix->state.points[oldEnd - prefix->pointOffset - 1U].active);
        updatedCheckpoints.lo = shift > 0U
            ? oldStartCp
            : (priorCheckpoints && priorCheckpoints->lo.pointIndex <= reqBegin
                   ? priorCheckpoints->lo
                   : prefix->startCheckpoint());
        updatedCheckpoints.hi = prefix->endCheckpoint();
        updatedCheckpoints.firstInactivePoint = prefix->firstInactivePoint.has_value()
            ? static_cast<std::uint32_t>(*prefix->firstInactivePoint)
            : (prefix->preparedPointCount() >= rayPointCount
                   ? static_cast<std::uint32_t>(rayPointCount)
                   : (priorCheckpoints && priorCheckpoints->firstInactivePoint != kNoInactivePoint
                          ? priorCheckpoints->firstInactivePoint
                          : kNoInactivePoint));
        updatedCheckpoints.geometryPointCount = static_cast<std::uint32_t>(rayPointCount);
        hasUpdatedCheckpoints = true;
      } else {
        // Select the closest cached checkpoint at or before reqBegin (hiCp for
        // forward sail/cruise, loCp for dive jitter / patrol reversal, or null
        // to fast-forward from 0 on cold miss or large backward jump).
        const swift_ray::core::CompactPrefixCheckpoint* startFrom = nullptr;
        if (priorCheckpoints) {
          if (priorCheckpoints->hi.pointIndex <= reqBegin) {
            startFrom = &priorCheckpoints->hi;
          } else if (priorCheckpoints->lo.pointIndex <= reqBegin) {
            startFrom = &priorCheckpoints->lo;
          }
        }
        const std::size_t startIdx = startFrom != nullptr ? startFrom->pointIndex : 0U;
        const std::size_t anchorTarget =
            reqBegin > startIdx + kAnchorMarginPoints ? reqBegin - kAnchorMarginPoints : startIdx;

        if (!previous && projected->prefix) {
          prefix = std::const_pointer_cast<swift_ray::core::ProjectionPrefix>(projected->prefix);
        } else {
          prefix = std::make_shared<swift_ray::core::ProjectionPrefix>();
        }
        const auto winResult = cache.projectInfluenceWindowRay(
            rayIndex, sspRef, reqBegin, requiredPoints, startFrom, anchorTarget, *prefix);
        newlyProjected = (startFrom == nullptr ? 1U : 0U) + winResult.computedTransitions;

        // Update DualCheckpoints (lo, hi):
        // - Forward motion trails lo 1 batch behind (oldWindowStartCp or stable loCp/anchor);
        // - Mild backward oscillation within [lo, hi) keeps lo stable and preserves max(oldHi, newEnd).
        const swift_ray::core::CompactPrefixCheckpoint fallbackLo =
            winResult.anchorCheckpoint.value_or(winResult.startCheckpoint);
        if (priorCheckpoints && startFrom != nullptr) {
          if (startFrom == &priorCheckpoints->hi && reqBegin > priorCheckpoints->lo.pointIndex) {
            if (priorWindowStartCp && priorWindowStartCp->pointIndex < reqBegin &&
                reqBegin - priorWindowStartCp->pointIndex <= 256U) {
              updatedCheckpoints.lo = *priorWindowStartCp;
            } else if (priorCheckpoints->lo.pointIndex <= reqBegin &&
                       reqBegin - priorCheckpoints->lo.pointIndex <= 64U) {
              updatedCheckpoints.lo = priorCheckpoints->lo;
            } else {
              updatedCheckpoints.lo = fallbackLo;
            }
            updatedCheckpoints.hi = winResult.endCheckpoint;
          } else {
            // Replayed compact local region from loCp (vertical dive, patrol
            // reversal, or repeated localized sweeps): protect promoted Tier-1
            // window against stale (untouched >= 2 batches) Tier-2 checkpoints
            // without falsely protecting wide scattered windows or inflating
            // Tier-1 hits.
            if (reqBegin >= priorCheckpoints->lo.pointIndex &&
                reqBegin - priorCheckpoints->lo.pointIndex <= 256U &&
                prefix->state.points.size() <= 192U) {
              markWindowHit = true;
            }
            updatedCheckpoints.lo = priorCheckpoints->lo;
            updatedCheckpoints.hi =
                (priorCheckpoints->hi.pointIndex > winResult.endCheckpoint.pointIndex &&
                 !prefix->firstInactivePoint.has_value())
                    ? priorCheckpoints->hi
                    : winResult.endCheckpoint;
          }
        } else {
          updatedCheckpoints.lo = fallbackLo;
          updatedCheckpoints.hi = winResult.endCheckpoint;
        }
        if (prefix->firstInactivePoint.has_value()) {
          updatedCheckpoints.firstInactivePoint =
              static_cast<std::uint32_t>(*prefix->firstInactivePoint);
        } else if (prefix->preparedPointCount() >= rayPointCount) {
          updatedCheckpoints.firstInactivePoint = static_cast<std::uint32_t>(rayPointCount);
        } else if (priorCheckpoints && priorCheckpoints->firstInactivePoint != kNoInactivePoint) {
          updatedCheckpoints.firstInactivePoint = priorCheckpoints->firstInactivePoint;
        } else {
          updatedCheckpoints.firstInactivePoint = kNoInactivePoint;
        }
        updatedCheckpoints.geometryPointCount = static_cast<std::uint32_t>(rayPointCount);
        hasUpdatedCheckpoints = true;
      }

      physicsScratch.setBytes(sizeof(swift_ray::core::ProjectionPrefix) +
          prefix->state.points.capacity() * sizeof(swift_ray::core::RayFrequencyPoint));
      projected->prefix = std::move(prefix);
    }

    const auto beamStart = timedLocks ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
    swift_ray::core::InfluenceScratchScope beamScratch(0);
    const std::size_t beamBytes = prepareBeamData(cache, rayIndex, frequencyHz, *projected, cc, rc, exclusiveOwner);
    if (cc || rc) beamScratch.setBytes(beamBytes);

    const std::size_t payloadBytes = preparedRayBytes(*projected);
    const bool keepCheckpoints = hasUpdatedCheckpoints && allowCheckpoints;
    const bool terminalInactiveOnly =
        keepCheckpoints && projected->prefix &&
        projected->prefix->state.points.empty() &&
        projected->prefix->firstInactivePoint.has_value();
    EntryTier targetTier = !keepCheckpoints
        ? EntryTier::Fixed
        : (terminalInactiveOnly ? EntryTier::Checkpoint : EntryTier::Window);
    if (targetTier == EntryTier::Window && !markWindowHit) {
      const std::size_t budget = cachedBudgetBytes.load(std::memory_order_relaxed);
      if (budget > 0U) {
        if (isLosslessWindow && payloadBytes > kMaxResidentLosslessWindowBytes) {
          // Oversized lossless windows (> 8 KiB / ~200 points) pollute L3 and
          // glibc cross-thread arenas more than lossless L1/L2 re-projection
          // saves; retain only the 104-byte Tier-2 DualCheckpoints (preserving
          // O(1) terminal-inactive hits and checkpoint resumes).
          targetTier = EntryTier::Checkpoint;
        } else {
          const std::uint64_t hits = tier1WindowHits.load(std::memory_order_relaxed);
          const std::uint64_t wastes = tier1WindowWastes.load(std::memory_order_relaxed);
          const std::uint64_t inserts = tier1WindowInserts.load(std::memory_order_relaxed);
          const std::size_t reported = globalReportedBytes.load(std::memory_order_relaxed);
          const bool highWaste =
              wastes >= 128U && (hits + 1U) * 4U < wastes &&
              (payloadBytes > 4096U ||
               reported >= std::min(budget / 2U, std::size_t{32U * 1024U * 1024U}));
          const bool oversizedLossy =
              !isLosslessWindow && payloadBytes > 16384U &&
              ((inserts >= 256U && (hits + 1U) * 4U < inserts) ||
               (reported >= budget / 8U && (hits + 1U) * 4U < inserts));
          if ((highWaste || oversizedLossy) &&
              (tier1ProbeCounter.fetch_add(1U, std::memory_order_relaxed) & 63U) != 0U) {
            targetTier = EntryTier::Checkpoint;
          }
        }
      }
    }
    if (targetTier == EntryTier::Window) {
      const std::size_t budget = cachedBudgetBytes.load(std::memory_order_relaxed);
      if (budget > 0U && kCheckpointEntryBytes + payloadBytes > budget &&
          kCheckpointEntryBytes <= budget) {
        targetTier = EntryTier::Checkpoint;
      }
    }
    const std::size_t entryWindowBytes =
        targetTier == EntryTier::Window ? payloadBytes : 0U;
    const std::size_t entryTotalBytes = !keepCheckpoints
        ? payloadBytes
        : (kCheckpointEntryBytes + entryWindowBytes);

    const auto preparationEnd = timedLocks ? std::chrono::steady_clock::now()
                                           : std::chrono::steady_clock::time_point{};
    const double physElapsed = (timedLocks && !cc && !rc)
        ? std::chrono::duration<double>(beamStart - preparationStart).count()
        : 0.0;
    const double beamElapsed = timedLocks
        ? std::chrono::duration<double>(preparationEnd - beamStart).count()
        : 0.0;
    if (activeStageTimings != nullptr) {
      activeStageTimings->projectedPointCount += newlyProjected;
      activeStageTimings->copiedPointCount += copied;
      activeStageTimings->physicsPreparationSeconds += physElapsed;
      activeStageTimings->beamPreparationSeconds += beamElapsed;
      activeStageTimings->queryScratchPeakBytes =
          std::max(activeStageTimings->queryScratchPeakBytes, payloadBytes);
    } else {
      std::scoped_lock statsLock(mutex);
      statistics.projectedPointCount += newlyProjected;
      statistics.copiedPointCount += copied;
      statistics.physicsPreparationSeconds += physElapsed;
      statistics.beamPreparationSeconds += beamElapsed;
      statistics.queryScratchPeakBytes = std::max(statistics.queryScratchPeakBytes, payloadBytes);
    }
    if (cachedBudgetBytes.load(std::memory_order_acquire) == 0U) {
      return projected;
    }

    const auto [capacityUnits, isEventPrefix] =
        targetTier == EntryTier::Checkpoint
            ? std::pair<std::size_t, bool>{0U, false}
            : entryCapacityMeta(*projected);

    double localEvictSeconds = 0.0;
    double localInsertSeconds = 0.0;
    struct LocalOpTimerFlush {
      Impl& owner;
      bool enabled;
      double& evict;
      double& insert;
      ~LocalOpTimerFlush() {
        if (!enabled || (evict == 0.0 && insert == 0.0)) return;
        if (activeStageTimings != nullptr) {
          activeStageTimings->hotCacheEvictSeconds += evict;
          activeStageTimings->hotCacheInsertSeconds += insert;
        } else {
          std::scoped_lock statsLock(owner.mutex);
          owner.statistics.hotCacheEvictSeconds += evict;
          owner.statistics.hotCacheInsertSeconds += insert;
        }
      }
    } opFlush{*this, timedLocks, localEvictSeconds, localInsertSeconds};

    // Retired payloads are destroyed after all shard locks are released.
    RetiredPayloads retired;
    CreditGuard externalCredits;
    ShardCacheLock lock(*this, shard.mutex, timedLocks);
    const std::size_t budget = shard.budgetBytes;
    if (!shard.activeCache.has_value() || *shard.activeCache != flightKey.cache ||
        shard.residentGeneration != flightKey.residentGeneration || entryTotalBytes > budget) {
      return projected;
    }

    std::optional<std::pair<std::size_t, std::size_t>> racedTerminalInactive;
    const auto handleRacedLocked = [&]() -> std::shared_ptr<const PreparedRay> {
      const auto raced = shard.resident.find(key);
      if (raced == shard.resident.end()) return {};
      ResidentEntry& existing = raced->second;
      if (existing.tier != EntryTier::Checkpoint &&
          existing.state->coversInfluenceWindow(reqBegin, requiredPoints)) {
        shard.windowLru.moveToFront(&existing);
        return existing.state;
      }
      if (existing.hasCheckpoints &&
          existing.checkpoints.firstInactivePoint < reqBegin) {
        existing.lastTouchEpoch = nextLruEpoch();
        existing.lastTouchQuery = query.querySeq;
        if (existing.tier == EntryTier::Checkpoint) {
          shard.checkpointLru.moveToFront(&existing);
        } else {
          shard.windowLru.moveToFront(&existing);
        }
        shard.syncApproxLocked();
        racedTerminalInactive.emplace(existing.checkpoints.firstInactivePoint,
                                      existing.checkpoints.geometryPointCount);
        return {};
      }
      if (keepCheckpoints && existing.hasCheckpoints &&
          existing.checkpoints.firstInactivePoint != kNoInactivePoint &&
          updatedCheckpoints.firstInactivePoint == kNoInactivePoint) {
        updatedCheckpoints.firstInactivePoint = existing.checkpoints.firstInactivePoint;
      }
      if (existing.tier == EntryTier::Checkpoint &&
          targetTier == EntryTier::Checkpoint && keepCheckpoints) {
        existing.checkpoints = updatedCheckpoints;
        existing.hasCheckpoints = true;
        existing.lastTouchEpoch = nextLruEpoch();
        existing.lastTouchQuery = query.querySeq;
        shard.checkpointLru.moveToFront(&existing);
        shard.syncApproxLocked();
        return projected;
      }
      const auto replaceBegin = timedLocks ? std::chrono::steady_clock::now()
                                           : std::chrono::steady_clock::time_point{};
      const bool unhitWindow = existing.tier == EntryTier::Window && !existing.windowHit;
      std::size_t freed = 0U;
      eraseResidentLocked(shard, raced, retired, /*countEviction=*/false, freed);
      if (unhitWindow) recordTier1WindowWaste();
      shard.localCreditBytes += freed;
      shard.approxLocalCredit.store(shard.localCreditBytes, std::memory_order_relaxed);
      if (timedLocks) {
        localEvictSeconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - replaceBegin).count();
      }
      return {};
    };
    if (auto winner = handleRacedLocked()) return winner;
    if (racedTerminalInactive) {
      lock.unlock();
      return makeTerminalInactiveState(frequencyHz, racedTerminalInactive->first,
                                       racedTerminalInactive->second);
    }

    if (shard.localCreditBytes < entryTotalBytes) {
      // Step 1: borrow a chunk from the global free credit pool (amortizes atomics).
      const std::size_t deficit = entryTotalBytes - shard.localCreditBytes;
      const std::size_t borrowed = tryBorrowGlobalCredits(deficit, shard.creditChunkBytes);
      if (borrowed > 0U) {
        shard.localCreditBytes += borrowed;
        shard.approxLocalCredit.store(shard.localCreditBytes, std::memory_order_relaxed);
      }
    }

    if (shard.localCreditBytes < entryTotalBytes) {
      const auto evictBegin = timedLocks ? std::chrono::steady_clock::now()
                                         : std::chrono::steady_clock::time_point{};
      constexpr std::size_t kLocalSample = 4U;
      constexpr std::size_t kPowerOfD = 8U;
      const std::size_t cpCap = checkpointSoftCapBytes(budget);
      const std::size_t batchCap =
          std::min<std::size_t>(16384U, std::max(entryTotalBytes, budget / 32U));
      const std::size_t chunkGoal =
          std::max(entryTotalBytes, std::min(shard.creditChunkBytes, batchCap));

      // Step 2: Fast lock-kept local chunk compaction/eviction when this shard's
      // oldest entry is at least as old as sampled peers (works for both Window
      // compaction and Fixed/Checkpoint eviction, amortizing over ~16 KiB).
      {
        const std::size_t localProbe = nextLocalProbeStart(shardIdx + 1U);
        const auto peerWin = pickOldestShard(/*tierMode=*/1, kLocalSample, localProbe);
        const auto peerCp = pickOldestShard(/*tierMode=*/0, kLocalSample, localProbe);
        const std::uint32_t peerWinEp = peerWin.has_value()
            ? shards[*peerWin].oldestWindowEpoch.load(std::memory_order_relaxed)
            : kNoEpoch;
        const std::uint32_t peerCpEp = peerCp.has_value()
            ? shards[*peerCp].oldestCheckpointEpoch.load(std::memory_order_relaxed)
            : kNoEpoch;
        while (shard.localCreditBytes < chunkGoal) {
          const bool cpOverCap =
              totalCheckpointBytes.load(std::memory_order_relaxed) > cpCap;
          std::size_t freed = 0U;
          if (cpOverCap && shard.checkpointLru.tail != nullptr &&
              shard.checkpointLru.tail->lastTouchEpoch <= peerCpEp) {
            if (!evictOneCheckpointLocked(shard, retired, freed)) break;
          } else if (shard.windowLru.tail != nullptr) {
            const ResidentEntry* tail = shard.windowLru.tail;
            if (tail->tier == EntryTier::Window && !tail->windowHit && !cpOverCap &&
                tail->lastTouchEpoch <= peerWinEp) {
              if (!compactOneWindowLocked(shard, retired, freed)) break;
            } else if (tail->tier == EntryTier::Fixed &&
                       tail->lastTouchEpoch <= peerWinEp &&
                       tail->lastTouchEpoch <= peerCpEp) {
              if (!compactOneWindowLocked(shard, retired, freed)) break;
            } else {
              break;
            }
          } else {
            break;
          }
          shard.localCreditBytes += freed;
        }
        shard.approxLocalCredit.store(shard.localCreditBytes, std::memory_order_relaxed);
      }

      if (shard.localCreditBytes < entryTotalBytes) {
        // Step 3: release target shard lock and reclaim a chunk across shards in
        // global LRU order (strictly one shard lock held at a time).
        const std::size_t neededFromPeers = entryTotalBytes - shard.localCreditBytes;
        const std::size_t reclaimGoal =
            std::max(neededFromPeers, std::min(shard.creditChunkBytes, batchCap));
        const std::uint64_t expectedEpoch = shard.budgetEpoch;
        externalCredits.init(*this, expectedEpoch);
        lock.unlock();

        const auto harvestIdlePeers = [&](std::size_t probeCount, std::size_t targetBytes) {
          const std::size_t harvestStart = nextLocalProbeStart(shardIdx + 1U);
          for (std::size_t probe = 0U;
               probe < probeCount && externalCredits.bytes < targetBytes; ++probe) {
            const std::size_t peerIdx = (harvestStart + probe) & (kCacheShardCount - 1U);
            if (peerIdx == shardIdx) continue;
            CacheShard& peer = shards[peerIdx];
            if (peer.approxLocalCredit.load(std::memory_order_relaxed) == 0U) continue;
            ShardCacheLock peerLock(*this, peer.mutex, timedLocks);
            if (peer.budgetEpoch != expectedEpoch) break;
            if (peer.localCreditBytes > 0U) {
              flushReportedLocked(peer);
              const std::size_t grab = std::min(peer.localCreditBytes,
                                                targetBytes - externalCredits.bytes);
              peer.localCreditBytes -= grab;
              peer.syncApproxLocked();
              externalCredits.add(grab);
            }
          }
        };

        // Pass 3a-0: quick 8-shard probe for idle peer local credits.
        harvestIdlePeers(kPowerOfD, reclaimGoal);

        // Pass 3: Unified Global-LRU Two-Tier Chunked Reclaim:
        // Priority 1 (when !cpOverCap): compact any unproven Tier-1 window across
        //   all shards before touching any Tier-2 checkpoint.
        // Priority 2: compare oldest Tier-2 checkpoint vs oldest protected/Fixed
        //   Tier-1 entry (evict stale Tier-2 if cpOverCap or strictly older).
        std::size_t emptyAttempts = 0U;
        for (std::size_t attempt = 0U;
             attempt < 2U * kCacheShardCount && externalCredits.bytes < reclaimGoal;
             ++attempt) {
          const std::size_t creditsBefore = externalCredits.bytes;
          const std::size_t start = nextLocalProbeStart(shardIdx + attempt);
          const std::size_t width = attempt < 8U ? kPowerOfD : kCacheShardCount;
          const bool cpOverCap =
              totalCheckpointBytes.load(std::memory_order_relaxed) > cpCap;

          std::optional<std::size_t> bestWin;
          std::optional<std::size_t> bestCp;
          bool evictCp = false;
          std::uint32_t winEp = kNoEpoch;
          std::uint32_t cpEp = kNoEpoch;

          if (!cpOverCap) {
            bestWin = pickOldestShard(/*tierMode=*/2, width, start);
            if (!bestWin.has_value() && width < kCacheShardCount) {
              bestWin = pickOldestShard(/*tierMode=*/2, kCacheShardCount, start);
            }
          }
          if (bestWin.has_value()) {
            winEp = shards[*bestWin].oldestUnprovenWindowEpoch.load(std::memory_order_relaxed);
            evictCp = false;
          } else {
            bestWin = pickOldestShard(/*tierMode=*/1, width, start);
            if (!bestWin.has_value() && width < kCacheShardCount) {
              bestWin = pickOldestShard(/*tierMode=*/1, kCacheShardCount, start);
            }
            bestCp = pickOldestShard(/*tierMode=*/0, width, start);
            if (!bestWin.has_value() && !bestCp.has_value()) break;
            winEp = bestWin.has_value()
                ? shards[*bestWin].oldestWindowEpoch.load(std::memory_order_relaxed)
                : kNoEpoch;
            const bool winProtected = bestWin.has_value() &&
                shards[*bestWin].oldestWindowProtected.load(std::memory_order_relaxed);
            cpEp = bestCp.has_value()
                ? shards[*bestCp].oldestCheckpointEpoch.load(std::memory_order_relaxed)
                : kNoEpoch;
            const std::uint32_t cpQuery = bestCp.has_value()
                ? shards[*bestCp].oldestCheckpointQuery.load(std::memory_order_relaxed)
                : kNoEpoch;
            // A Tier-2 checkpoint touched in this or the immediately preceding
            // query/batch is still active; only evict Tier-2 below cpCap when
            // it has been untouched for >= 2 full queries/batches (stale).
            const bool cpStale = cpQuery != kNoEpoch && query.querySeq >= cpQuery + 2U;
            evictCp = !bestWin.has_value() ||
                (bestCp.has_value() && cpEp < winEp &&
                 (cpOverCap || (winProtected && cpStale)));
          }
          if (evictCp && externalCredits.bytes >= neededFromPeers) {
            // Never speculatively destroy extra Tier-2 checkpoints once we
            // already hold enough credits to publish the current entry.
            break;
          }
          const std::size_t goalNow = evictCp ? neededFromPeers : reclaimGoal;
          const std::size_t remainingGoal =
              goalNow > externalCredits.bytes ? goalNow - externalCredits.bytes : 0U;
          const std::size_t perVictimTarget = std::min<std::size_t>(remainingGoal, 8192U);
          if (evictCp) {
            CacheShard& victim = shards[*bestCp];
            ShardCacheLock victimLock(*this, victim.mutex, timedLocks);
            if (victim.budgetEpoch != expectedEpoch) break;
            std::size_t batchFreed = 0U;
            for (std::size_t k = 0U; k < 8U && batchFreed < perVictimTarget; ++k) {
              if (victim.checkpointLru.tail == nullptr) break;
              if (k > 0U && victim.checkpointLru.tail->lastTouchEpoch > cpEp + 1U) break;
              if (!evictOneCheckpointLocked(victim, retired, batchFreed)) break;
            }
            if (batchFreed > 0U) {
              flushReportedLocked(victim);
              syncCheckpointBytesLocked(victim);
              externalCredits.add(batchFreed);
            }
          } else {
            CacheShard& victim = shards[*bestWin];
            ShardCacheLock victimLock(*this, victim.mutex, timedLocks);
            if (victim.budgetEpoch != expectedEpoch) break;
            std::size_t batchFreed = 0U;
            for (std::size_t k = 0U; k < 8U && batchFreed < perVictimTarget; ++k) {
              if (victim.windowLru.tail == nullptr) break;
              if (k > 0U && victim.windowLru.tail->lastTouchEpoch > winEp + 1U) break;
              if (!compactOneWindowLocked(victim, retired, batchFreed)) break;
            }
            if (batchFreed > 0U) {
              flushReportedLocked(victim);
              syncCheckpointBytesLocked(victim);
              externalCredits.add(batchFreed);
            }
          }
          if (externalCredits.bytes == creditsBefore) {
            if (++emptyAttempts >= 2U && attempt >= 8U) break;
          } else {
            emptyAttempts = 0U;
          }
          if (externalCredits.bytes >= neededFromPeers && attempt >= 4U) break;
        }

        // Full idle-credit sweep fallback if neededFromPeers was not yet met.
        if (externalCredits.bytes < neededFromPeers) {
          harvestIdlePeers(kCacheShardCount, neededFromPeers);
        }

        if (timedLocks) {
          localEvictSeconds +=
              std::chrono::duration<double>(std::chrono::steady_clock::now() - evictBegin).count();
        }
        lock.relock();
        if (!shard.activeCache.has_value() || *shard.activeCache != flightKey.cache ||
            shard.residentGeneration != flightKey.residentGeneration ||
            shard.budgetEpoch != expectedEpoch || entryTotalBytes > shard.budgetBytes) {
          externalCredits.rollback();
          return projected;
        }
        shard.localCreditBytes += externalCredits.releaseAll();
        shard.approxLocalCredit.store(shard.localCreditBytes, std::memory_order_relaxed);
        if (auto winner = handleRacedLocked()) {
          returnExcessLocalCreditsLocked(shard);
          return winner;
        }
        if (racedTerminalInactive) {
          returnExcessLocalCreditsLocked(shard);
          lock.unlock();
          return makeTerminalInactiveState(frequencyHz, racedTerminalInactive->first,
                                           racedTerminalInactive->second);
        }
        while (shard.localCreditBytes < entryTotalBytes) {
          std::size_t freed = 0U;
          if (!compactOneWindowLocked(shard, retired, freed) &&
              !evictOneCheckpointLocked(shard, retired, freed)) {
            break;
          }
          shard.localCreditBytes += freed;
        }
        if (shard.localCreditBytes < entryTotalBytes) {
          const std::size_t lastBorrow =
              tryBorrowGlobalCredits(entryTotalBytes - shard.localCreditBytes, shard.creditChunkBytes);
          shard.localCreditBytes += lastBorrow;
        }
        if (shard.localCreditBytes < entryTotalBytes) {
          shard.syncApproxLocked();
          returnExcessLocalCreditsLocked(shard);
          return projected;
        }
      } else if (timedLocks) {
        localEvictSeconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - evictBegin).count();
      }
    }

    const auto insertBegin = timedLocks ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
    const std::uint32_t touchEpoch = nextLruEpoch();
    const auto [insertedIt, inserted] = shard.resident.emplace(
        key, ResidentEntry{
                 .state = targetTier == EntryTier::Checkpoint ? nullptr : projected,
                 .totalBytes = entryTotalBytes,
                 .windowBytes = entryWindowBytes,
                 .capacityUnits = static_cast<std::uint32_t>(capacityUnits),
                 .lastTouchEpoch = touchEpoch,
                 .lastTouchQuery = query.querySeq,
                 .tier = targetTier,
                 .isEventPrefix = isEventPrefix,
                 .hasCheckpoints = keepCheckpoints,
                 .windowHit = markWindowHit && targetTier == EntryTier::Window,
                 .checkpoints = updatedCheckpoints,
             });
    if (inserted) {
      ResidentEntry& entry = insertedIt->second;
      entry.keyPtr = &insertedIt->first;
      shard.localCreditBytes -= entryTotalBytes;
      shard.residentBytes += entryTotalBytes;
      if (targetTier == EntryTier::Checkpoint) {
        shard.checkpointLru.pushFront(&entry);
        shard.checkpointBytes += entryTotalBytes;
        syncCheckpointBytesLocked(shard);
      } else {
        shard.windowLru.pushFront(&entry);
        shard.windowReclaimableBytes +=
            targetTier == EntryTier::Window ? entryWindowBytes : entryTotalBytes;
        shard.accountInsertLocked(insertedIt->first, entry);
        if (targetTier == EntryTier::Window) recordTier1WindowInsert();
      }
      shard.syncApproxLocked();
      maybeFlushDeltaLocked(shard);
      returnExcessLocalCreditsLocked(shard);
      if (!cachedHasResidents.load(std::memory_order_relaxed)) {
        cachedHasResidents.store(true, std::memory_order_release);
      }
    }
    if (timedLocks) {
      localInsertSeconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - insertBegin).count();
    }
    return projected;
  }

  void updateBudgetAndEvictLocked(std::size_t oldBudget, std::size_t targetBudget,
                                  RetiredDirectory& retired) {
    const bool timed = options.collectCacheLockTimings || options.collectDetailedStatistics;
    if (targetBudget > oldBudget) {
      const std::size_t chunk = computeCreditChunkBytes(targetBudget);
      for (CacheShard& shard : shards) {
        std::scoped_lock shardLock(shard.mutex);
        shard.budgetBytes = targetBudget;
        shard.creditChunkBytes = chunk;
      }
      globalFreeCredits.fetch_add(static_cast<std::int64_t>(targetBudget - oldBudget),
                                  std::memory_order_acq_rel);
      return;
    }

    const auto evictBegin = timed ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
    if (targetBudget < oldBudget) {
      globalFreeCredits.fetch_sub(static_cast<std::int64_t>(oldBudget - targetBudget),
                                  std::memory_order_acq_rel);
      ++globalBudgetEpoch;
    }
    const std::size_t chunk = computeCreditChunkBytes(targetBudget);

    if (targetBudget == 0U) {
      std::size_t returnedCredits = 0U;
      std::size_t evictedEntries = 0U;
      std::size_t freedCpTotal = 0U;
      for (CacheShard& shard : shards) {
        std::scoped_lock shardLock(shard.mutex);
        shard.budgetBytes = 0U;
        shard.creditChunkBytes = 0U;
        shard.budgetEpoch = globalBudgetEpoch;
        std::size_t freedResident = 0U;
        std::size_t freedLocal = 0U;
        std::size_t freedEntries = 0U;
        std::size_t freedCp = 0U;
        shard.drainLocked(retired, freedResident, freedLocal, freedEntries, freedCp);
        flushReportedLocked(shard);
        returnedCredits += freedResident + freedLocal;
        freedCpTotal += freedCp;
        shard.evictionCount += freedEntries;
        evictedEntries += freedEntries;
      }
      if (returnedCredits > 0U) {
        globalFreeCredits.fetch_add(static_cast<std::int64_t>(returnedCredits),
                                    std::memory_order_acq_rel);
      }
      if (freedCpTotal > 0U) {
        totalCheckpointBytes.fetch_sub(freedCpTotal, std::memory_order_relaxed);
      }
      cachedHasResidents.store(false, std::memory_order_release);
      resetTier1Telemetry();
      if (timed && evictedEntries > 0U) {
        statistics.hotCacheEvictSeconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - evictBegin).count();
      }
      statistics.hotCacheBytes = 0U;
      return;
    }

    // Reclaim idle local credits and measure exact current residency.
    std::size_t totalResident = 0U;
    std::size_t reclaimedCredits = 0U;
    for (CacheShard& shard : shards) {
      std::scoped_lock shardLock(shard.mutex);
      shard.budgetBytes = targetBudget;
      shard.creditChunkBytes = chunk;
      shard.budgetEpoch = globalBudgetEpoch;
      if (shard.localCreditBytes > 0U) {
        flushReportedLocked(shard);
        reclaimedCredits += shard.localCreditBytes;
        shard.localCreditBytes = 0U;
        shard.syncApproxLocked();
      }
      totalResident += shard.residentBytes;
    }
    if (reclaimedCredits > 0U) {
      globalFreeCredits.fetch_add(static_cast<std::int64_t>(reclaimedCredits),
                                  std::memory_order_acq_rel);
    }

    if (totalResident > targetBudget) {
      RetiredPayloads retiredPayloads;
      bool changedAny = false;
      // Pass 1: compact Tier-1 windows across shards before evicting Tier-2 checkpoints.
      while (totalResident > targetBudget) {
        bool progress = false;
        for (CacheShard& shard : shards) {
          if (totalResident <= targetBudget) break;
          if (shard.approxWindowBytes.load(std::memory_order_relaxed) == 0U) continue;
          std::scoped_lock shardLock(shard.mutex);
          std::size_t freed = 0U;
          if (compactOneWindowLocked(shard, retiredPayloads, freed)) {
            flushReportedLocked(shard);
            syncCheckpointBytesLocked(shard, /*force=*/true);
            globalFreeCredits.fetch_add(static_cast<std::int64_t>(freed),
                                        std::memory_order_acq_rel);
            totalResident = totalResident > freed ? totalResident - freed : 0U;
            progress = true;
            changedAny = true;
          }
        }
        if (!progress) break;
      }
      // Pass 2: evict Tier-2 checkpoints if compacted residency still exceeds budget.
      while (totalResident > targetBudget) {
        bool progress = false;
        for (CacheShard& shard : shards) {
          if (totalResident <= targetBudget) break;
          if (shard.approxCheckpointBytes.load(std::memory_order_relaxed) == 0U &&
              shard.approxWindowBytes.load(std::memory_order_relaxed) == 0U) {
            continue;
          }
          std::scoped_lock shardLock(shard.mutex);
          std::size_t freed = 0U;
          if (evictOneCheckpointLocked(shard, retiredPayloads, freed) ||
              compactOneWindowLocked(shard, retiredPayloads, freed)) {
            flushReportedLocked(shard);
            syncCheckpointBytesLocked(shard, /*force=*/true);
            globalFreeCredits.fetch_add(static_cast<std::int64_t>(freed),
                                        std::memory_order_acq_rel);
            totalResident = totalResident > freed ? totalResident - freed : 0U;
            progress = true;
            changedAny = true;
          }
        }
        if (!progress) break;
      }
      for (std::size_t i = 0U; i < retiredPayloads.inlineCount; ++i) {
        retired.payloads.push_back(std::move(retiredPayloads.inlineSlots[i]));
      }
      for (auto& payload : retiredPayloads.overflow) {
        retired.payloads.push_back(std::move(payload));
      }
      if (timed && changedAny) {
        statistics.hotCacheEvictSeconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - evictBegin).count();
      }
    }
    statistics.hotCacheBytes = totalResident;
  }

  void clearHotCacheLocked(RetiredDirectory& retired) {
    const bool timed = options.collectCacheLockTimings || options.collectDetailedStatistics;
    const auto evictBegin = timed ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
    ++residentGeneration;
    std::size_t returnedCredits = 0U;
    std::size_t clearedEntries = 0U;
    std::size_t freedCpTotal = 0U;
    for (CacheShard& shard : shards) {
      std::scoped_lock shardLock(shard.mutex);
      std::size_t freedResident = 0U;
      std::size_t freedLocal = 0U;
      std::size_t freedEntries = 0U;
      std::size_t freedCp = 0U;
      shard.drainLocked(retired, freedResident, freedLocal, freedEntries, freedCp);
      flushReportedLocked(shard);
      returnedCredits += freedResident + freedLocal;
      freedCpTotal += freedCp;
      clearedEntries += freedEntries;
      shard.residentGeneration = residentGeneration;
    }
    if (returnedCredits > 0U) {
      globalFreeCredits.fetch_add(static_cast<std::int64_t>(returnedCredits),
                                  std::memory_order_acq_rel);
    }
    if (freedCpTotal > 0U) {
      totalCheckpointBytes.fetch_sub(freedCpTotal, std::memory_order_relaxed);
    }
    cachedHasResidents.store(false, std::memory_order_release);
    resetTier1Telemetry();
    if (timed && clearedEntries > 0U) {
      statistics.hotCacheEvictSeconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - evictBegin).count();
    }
    statistics.hotCacheBytes = 0U;
  }

  mutable std::mutex mutex;
  mutable std::mutex beamRegistryMutex;
  std::vector<GatherBeamConfiguration> internedBeams;
  GatherOptions options;
  alignas(64) std::atomic<std::int64_t> globalFreeCredits{};
  alignas(64) std::atomic<std::size_t> globalReportedBytes{0U};
  alignas(64) std::atomic<std::size_t> totalCheckpointBytes{0U};
  alignas(64) std::atomic<std::size_t> hotCachePeakBytes{0U};
  alignas(64) std::atomic<std::uint32_t> globalLruEpoch{1U};
  alignas(64) std::atomic<std::size_t> cachedBudgetBytes{};
  alignas(64) std::atomic<bool> cachedHasResidents{false};
  alignas(64) std::atomic<std::uint64_t> tier1WindowHits{0U};
  alignas(64) std::atomic<std::uint64_t> tier1WindowWastes{0U};
  alignas(64) std::atomic<std::uint64_t> tier1WindowInserts{0U};
  alignas(64) std::atomic<std::uint64_t> tier1ProbeCounter{0U};
  std::uint64_t residentGeneration{};
  std::uint64_t globalBudgetEpoch{};
  std::uint32_t querySequence{0U};
  GatherStatistics statistics;
  swift_ray::core::InfluenceScratchTracker scratchTracker;
  std::optional<CacheIdentity> activeCache;
  std::optional<RangeIndexBeamKey> indexBeam;
  std::array<CacheShard, kCacheShardCount> shards;
  detail::PreparationFlights<FlightKey, std::shared_ptr<const PreparedRay>, FlightKeyHash> preparations;
  std::vector<std::shared_ptr<const SourceRangeIndex>> sourceRangeIndices;
};

ArrayGatherEngine::ArrayGatherEngine(GatherOptions options)
    : impl_(std::make_shared<Impl>(options)) {
  validateCandidateMode(options.candidateMode);
  validateProjectionOptions(options);
}

void ArrayGatherEngine::setOptions(GatherOptions options) {
  validateCandidateMode(options.candidateMode);
  validateProjectionOptions(options);
  Impl::RetiredDirectory retired;
  std::scoped_lock lock(impl_->mutex);
  if (impl_->options.projectionMode != options.projectionMode ||
      impl_->options.projectionCheckpointStride != options.projectionCheckpointStride) {
    impl_->clearHotCacheLocked(retired);
  }
  const std::size_t oldBudget = impl_->options.hotCacheBudgetBytes;
  impl_->options = std::move(options);
  const std::size_t newBudget = impl_->options.hotCacheBudgetBytes;
  impl_->cachedBudgetBytes.store(newBudget, std::memory_order_release);
  if (newBudget != oldBudget) {
    impl_->updateBudgetAndEvictLocked(oldBudget, newBudget, retired);
  }
}

GatherOptions ArrayGatherEngine::options() const {
  std::scoped_lock lock(impl_->mutex);
  return impl_->options;
}

std::size_t ArrayGatherEngine::maxResidentLosslessWindowPoints() noexcept {
  return kMaxResidentLosslessWindowPoints;
}

ArrayGatherEngine::QueryOptions ArrayGatherEngine::captureOptions() const {
  const auto query = [&] {
    std::scoped_lock lock(impl_->mutex);
    const std::uint32_t seq = ++impl_->querySequence;
    impl_->decayTier1TelemetryLocked();
    return QueryOptions{impl_->options, impl_->residentGeneration, seq, queryObserver_};
  }();
  query.observe(QueryEvent::OptionsCaptured);
  return query;
}

GatherStatistics ArrayGatherEngine::statistics() const {
  std::scoped_lock lock(impl_->mutex);
  GatherStatistics result = impl_->statistics;
  std::size_t sumBytes = 0U;
  std::size_t sumEntries = 0U;
  std::size_t sumEvictions = 0U;
  std::size_t sumPreparedCap = 0U;
  std::size_t sumUniquePreparedCap = 0U;
  std::size_t sumEventCap = 0U;
  std::size_t sumUniqueEventCap = 0U;
  std::size_t sumDirectoryBytes = 0U;
  constexpr std::size_t kEntryDirectoryOverhead =
      sizeof(ShardEntryKey) + sizeof(Impl::ResidentEntry) - sizeof(Impl::DualCheckpoints);
  for (const Impl::CacheShard& shard : impl_->shards) {
    std::scoped_lock shardLock(shard.mutex);
    sumBytes += shard.residentBytes;
    sumEntries += shard.resident.size();
    sumEvictions += shard.evictionCount;
    sumPreparedCap += shard.preparedCapacityPoints;
    sumUniquePreparedCap += shard.uniquePreparedCapacityPoints;
    sumEventCap += shard.preparedEventCapacityEntries;
    sumUniqueEventCap += shard.uniquePreparedEventCapacityEntries;
    sumDirectoryBytes += shard.resident.bucket_count() * sizeof(void*) +
        shard.resident.size() * kEntryDirectoryOverhead +
        shard.prefixRefs.bucket_count() * sizeof(void*) +
        shard.prefixRefs.size() *
            (sizeof(const swift_ray::core::ProjectionPrefix*) + sizeof(std::pair<std::size_t, std::size_t>));
  }
  result.hotCacheBytes = sumBytes;
  result.hotCachePeakBytes =
      std::max(impl_->hotCachePeakBytes.load(std::memory_order_acquire), sumBytes);
  result.hotCacheEvictionCount = sumEvictions;
  result.hotCacheResidentEntryCount = sumEntries;
  result.concurrentScratchPeakBytes = impl_->scratchTracker.peakBytes.load(std::memory_order_relaxed);
  result.preparedCapacityPoints = sumPreparedCap;
  result.uniquePreparedCapacityPoints = sumUniquePreparedCap;
  result.preparedEventCapacityEntries = sumEventCap;
  result.uniquePreparedEventCapacityEntries = sumUniqueEventCap;
  result.directoryBytes = sumDirectoryBytes + impl_->preparations.directoryBytes();
  return result;
}

void ArrayGatherEngine::resetStatistics() const {
  std::scoped_lock lock(impl_->mutex);
  impl_->scratchTracker.peakBytes.store(
      impl_->scratchTracker.liveBytes.load(std::memory_order_relaxed), std::memory_order_relaxed);
  const auto indexBytes = impl_->statistics.rangeIndexBytes;
  std::size_t currentBytes = 0U;
  for (Impl::CacheShard& shard : impl_->shards) {
    std::scoped_lock shardLock(shard.mutex);
    impl_->flushReportedLocked(shard);
    shard.evictionCount = 0U;
    shard.compactionCount = 0U;
    currentBytes += shard.residentBytes;
  }
  impl_->statistics = GatherStatistics{};
  impl_->statistics.rangeIndexBytes = indexBytes;
  impl_->statistics.hotCacheBytes = currentBytes;
  impl_->statistics.hotCachePeakBytes = currentBytes;
  impl_->hotCachePeakBytes.store(currentBytes, std::memory_order_release);
}

std::size_t ArrayGatherEngine::joinedPreparationCount() const {
  return impl_->preparations.joinedCount();
}

void ArrayGatherEngine::clearHotCache() const {
  Impl::RetiredDirectory retired;
  std::scoped_lock lock(impl_->mutex);
  impl_->clearHotCacheLocked(retired);
}

std::vector<GatherSegmentCandidate>
ArrayGatherEngine::enumerateCandidateSegments(
    const FlatFanCache& cache, std::size_t sourceIndex,
    double targetRangeMeters, GatherCandidateMode mode) const {
  impl_->ensureCache(cache);
  CandidateScanResult scan =
      impl_->scanCandidates(cache, sourceIndex, targetRangeMeters, mode);
  impl_->recordScan(scan);
  return std::move(scan.candidates);
}

// What the geometric-Gaussian walk derives for one ray from the geometry alone: the range interval each segment is
// credited with after skipped micro segments, the caustic phase accumulated up to it and (for ARR) the bounce counts
// up to each point. One table serves every frequency and every target that sweeps the ray, in the field (C/I/S) and
// the arrival (A) evaluation alike.
struct GaussianRayTable {
  std::size_t rayIndex{};
  std::vector<double> low, high;   // the credited interval [low, high); low > high marks a skipped micro segment
  std::vector<double> phase;
  std::vector<std::int32_t> top, bottom;   // empty unless built with bounce counts
  [[nodiscard]] bool covers(std::size_t rightIndex, double range) const noexcept {
    return range >= low[rightIndex] && range < high[rightIndex];
  }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return (low.capacity() + high.capacity() + phase.capacity()) * sizeof(double) +
           (top.capacity() + bottom.capacity()) * sizeof(std::int32_t);
  }
};

namespace {

// Fixed cost of one sparse window (restore, scratch, bookkeeping) in units of replayed points.
constexpr std::size_t kWindowOverheadPoints = 32U;

// Points a sparse window replays for a candidate: from the checkpoint at or before its left end through its right end.
std::size_t windowReplayPoints(std::size_t leftPointIndex, std::size_t rightPointIndex, std::size_t stride) noexcept {
  return rightPointIndex + 1U - leftPointIndex / stride * stride + kWindowOverheadPoints;
}

// Relative cost of one replayed window point to one point of a full rebuild: a window restores a checkpoint, replays
// and fills a fresh prefix per candidate, so a replayed point costs several rebuilt ones. Measured on the shallow-water
// reference trajectory (hat, Gaussian, hat-rc; C and A; strides 1, 3, 16, 64): 1 rebuilt far too often at strides
// 1-3 (hat C stride 1: 1.35 s against 0.53 s), 2-8 were equal within noise at every stride, 4 is used.
constexpr std::size_t kWindowCostRatio = 4U;

// Sparse physics of a ray: true when the windows around the candidates (replaying `replay` points in all) are cheaper
// than one rebuild of the ray's state through its first `needed` points. Both give the same state point for point.
inline bool windowsCheaper(std::size_t replay, std::size_t needed) noexcept {
  return replay < kWindowCostRatio * needed;
}

// The q of the points of one ray (local point index), read through raw pointers: the per-point accessor of the cache
// checks its bounds and is not inlined, which matters in the per-candidate loops.
class RayQ1 {
 public:
  RayQ1(const FlatFanCache& cache, const FlatRayInfo& ray)
      : q1_(cache.hasFullPQ() ? nullptr : cache.q1Pool().data() + ray.stepOffset),
        pq_(cache.hasFullPQ() ? cache.pqPool().data() + ray.stepOffset : nullptr) {}
  [[nodiscard]] double operator[](std::size_t index) const noexcept { return pq_ ? pq_[index].q[0] : q1_[index].q; }
 private:
  const Q1Payload* q1_;
  const PQBasisPayload* pq_;
};

// The geometry-only tables of one ray, valid for the first `needed` points. B uses the previous non-micro endpoint for
// range crossings, but its caustic accumulator advances only across non-micro segments.
// `table` is overwritten; its vectors keep their capacity, so a caller sweeping many rays reuses one table.
void fillGaussianRayTable(GaussianRayTable& table, const FlatFanCache& cache, std::size_t rayIndex,
                          std::size_t needed, bool withBounces) {
  table.rayIndex = rayIndex;
  const FlatRayInfo& ray = cache.rays().at(rayIndex);
  const FlatRayStep* points = cache.stepsPool().data() + ray.stepOffset;
  table.low.assign(needed, std::numeric_limits<double>::infinity());
  table.high.assign(needed, -std::numeric_limits<double>::infinity());
  table.phase.assign(needed, 0.0);
  if (withBounces) {
    table.top.assign(needed, 0);
    table.bottom.assign(needed, 0);
  } else {
    table.top.clear();
    table.bottom.clear();
  }
  GatherRangeBounds traversal(swift_ray::core::BeamFamily::GeometricGaussian, points[0].position.range);
  const auto path = cache.projectionView(rayIndex);
  const auto events = path.events;
  std::size_t eventIndex = 0U;
  double phase = 0.0;
  const RayQ1 q1(cache, ray);
  double previousQ = q1[0];
  for (std::size_t i = 1U; i < needed; ++i) {
    if (withBounces) {
      table.top[i] = table.top[i - 1U]; table.bottom[i] = table.bottom[i - 1U];
      while (eventIndex < events.size() && events[eventIndex].reflectedRayPointIndex <= i) {
        if (events[eventIndex].boundary == swift_ray::core::ReflectionBoundary::SeaSurface)
          ++table.top[i];
        else ++table.bottom[i];
        ++eventIndex;
      }
    }
    if (const auto interval = traversal.advance(points[i - 1U].position, points[i].position)) {
      table.low[i] = interval->first;
      table.high[i] = interval->second;
      const double leftQ = q1[i - 1U];
      if (crosses(previousQ, leftQ)) phase += std::numbers::pi / 2.0;
      previousQ = leftQ;
    }
    table.phase[i] = phase;
  }
}

GaussianRayTable makeGaussianRayTable(const FlatFanCache& cache, std::size_t rayIndex, std::size_t needed,
                                      bool withBounces) {
  GaussianRayTable table;
  fillGaussianRayTable(table, cache, rayIndex, needed, withBounces);
  return table;
}

// One Cartesian geometric-hat candidate segment as every consumer (C, I/S, A) needs it. The expressions are those of
// the geometric-hat kernel; the callers differ only in what they do with the values.
struct HatCandidate {
  swift_ray::core::Vec2 tangent;
  double interpolationWeight{}, normalOffset{}, leftQ{}, rightQ{}, q{}, beamRadius{}, hatWeight{};
  double sourceRatio{}, amplitudeConstant{}, amplitude{}, phaseAtReceiver{};
  std::complex<double> delay;
};

// False when the segment does not reach the receiver (degenerate, outside the depth window or the beam radius).
[[gnu::always_inline]] inline bool evaluateHatCandidate(const FlatRayStep& left, const FlatRayStep& right, double leftQ, double rightQ, double q0,
                          double launchAngle, double leftCausticPhase, const FrequencyPointData& physicsLeft,
                          const FrequencyPointData& physicsRight, double targetRange, double targetDepth,
                          HatCandidate& out) {
  const swift_ray::core::Vec2 segVec = right.position - left.position;
  const double segLen = norm(segVec);
  if (segLen < 1000.0 * spacing(right.position.range)) return false;
  const auto frame = swift_ray::core::geometricSegmentFrame(segVec, segLen);
  const auto tangent = frame.tangent;
  const auto normal = frame.normal;
  if (!swift_ray::core::geometricHatDepthWindow(
          left.position.depth, right.position.depth, leftQ, rightQ, q0, tangent.range).contains(targetDepth))
    return false;
  const swift_ray::core::Vec2 offset{targetRange - left.position.range, targetDepth - left.position.depth};
  const auto local = swift_ray::core::cartesianGeometricReceiver(
      offset, tangent, normal, segLen, leftQ, rightQ);
  const double interpWeight = local.interpolationWeight;
  const double normalOffset = local.normalOffset;
  const double q = local.q;
  const double beamRadius = swift_ray::core::cartesianGeometricRadius(q, q0);
  if (normalOffset >= beamRadius) return false;

  const double hatWeight = swift_ray::core::geometricHatWeight(beamRadius, normalOffset);
  const double sourceRatio = std::sqrt(std::abs(std::cos(launchAngle)));
  const double ampConst = swift_ray::core::cartesianHatAmplitudeBase(sourceRatio, right.soundSpeed, q) * physicsRight.reflectionAmplitude;
  const double phaseAtReceiver = swift_ray::core::geometricReceiverPhase(physicsLeft.reflectionPhase + leftCausticPhase, crosses(leftQ, q));
  out = HatCandidate{.tangent = tangent, .interpolationWeight = interpWeight, .normalOffset = normalOffset,
                     .leftQ = leftQ, .rightQ = rightQ, .q = q, .beamRadius = beamRadius, .hatWeight = hatWeight,
                     .sourceRatio = sourceRatio, .amplitudeConstant = ampConst, .amplitude = ampConst * hatWeight,
                     .phaseAtReceiver = phaseAtReceiver,
                     .delay = swift_ray::core::cartesianBeamDelay(physicsLeft.delay, physicsRight.delay, interpWeight)};
  return true;
}

// Ray-centred geometric hat at one receiver (an independent point): the step evaluation of the native kernel, shared by
// C, I/S and A. The kernel compares the projection of step `right` along its normal with that of the nearest earlier
// step with a usable normal (else the source point, a fixed 1e10 when its normal is near-horizontal), and evaluates the
// step when the receiver range lies between the two (index 0 below it, 1 at or above it) and the step is not a
// duplicate point; the receiver must then lie inside the beam radius at the interpolated q.
struct RayCentredHatCrossing {
  double interpolationWeight{}, interpolatedNormal{}, leftQ{}, q{}, beamRadius{};
};

[[gnu::always_inline]] inline bool rayCentredHatCrossing(const swift_ray::core::RayGeometryView& path, std::size_t right,
                                                         double receiverRange, double receiverDepth, double q0,
                                                         RayCentredHatCrossing& out) {
  const auto normalOf = [&](std::size_t index) {
    const swift_ray::core::Vec2 tangent = path.points[index].soundSpeed * path.points[index].slowness;
    return swift_ray::core::Vec2{.range = tangent.depth, .depth = -tangent.range};
  };
  swift_ray::core::recordInfluenceSegmentVisit();
  swift_ray::core::recordInfluencePointVisit();
  const swift_ray::core::Vec2 normalRight = normalOf(right);
  if (std::abs(normalRight.depth) < 1.0e-10) return false;
  const double normalOffset = (receiverDepth - path.points[right].position.depth) / normalRight.depth;
  const double projectedRange = path.points[right].position.range + normalOffset * normalRight.range;
  const std::size_t receiverIndex = projectedRange < receiverRange ? 0U : 1U;
  // The point the kernel compares with: it skips steps whose normal is unusable without updating its state.
  std::size_t before = right - 1U;
  while (before > 0U && std::abs(normalOf(before).depth) < 1.0e-10) --before;
  double previousNormalOffset = 0.0;
  double previousProjectedRange = 0.0;
  const swift_ray::core::Vec2 normalBefore = normalOf(before);
  if (before == 0U && std::abs(normalBefore.depth) < 1.0e-6) {
    previousNormalOffset = 1.0e10;
    previousProjectedRange = 1.0e10;
  } else {
    previousNormalOffset = (receiverDepth - path.points[before].position.depth) / normalBefore.depth;
    previousProjectedRange = path.points[before].position.range + previousNormalOffset * normalBefore.range;
  }
  const std::size_t previousReceiverIndex = previousProjectedRange < receiverRange ? 0U : 1U;
  const bool duplicatePoint =
      std::abs(path.points[right].position.range - path.points[right - 1U].position.range) <
      1000.0 * spacing(path.points[right].position.range);
  if (duplicatePoint || previousReceiverIndex == receiverIndex) return false;
  swift_ray::core::recordInfluenceReceiverVisit();
  out.leftQ = path.points[right - 1U].dynamicQ[0U];
  const auto local = swift_ray::core::rayCenteredGeometricReceiver(
      receiverRange, previousProjectedRange, projectedRange, previousNormalOffset,
      normalOffset, out.leftQ, path.points[right].dynamicQ[0U]);
  out.interpolationWeight = local.interpolationWeight;
  out.interpolatedNormal = local.normalOffset;
  out.q = local.q;
  out.beamRadius = swift_ray::core::rayCenteredGeometricRadius(out.q, q0);
  return out.interpolatedNormal < out.beamRadius;
}

// The physics of a crossing step: delay, amplitude constant, hat weight and phase, with the kernel's finite checks.
// `causticPhaseLeft` is the KMAH phase accumulated through the left point (geometry only).
struct RayCentredHatEvaluation {
  double amplitudeConstant{}, hatWeight{}, phaseAtReceiver{};
  std::complex<double> delay;
};

[[gnu::always_inline]] inline RayCentredHatEvaluation rayCentredHatPhysics(
    const swift_ray::core::RayGeometryView& path, std::size_t right, const RayCentredHatCrossing& crossing,
    double sourceRatio, double causticPhaseLeft, const FrequencyPointData& left, const FrequencyPointData& rightPoint) {
  RayCentredHatEvaluation out;
  out.delay = swift_ray::core::rayCenteredBeamDelay(left.delay, rightPoint.delay, crossing.interpolationWeight);
  const double scaledAmplitude = sourceRatio * std::sqrt(path.points[right].soundSpeed) * rightPoint.reflectionAmplitude;
  out.amplitudeConstant = swift_ray::core::rayCenteredHatAmplitude(scaledAmplitude, std::sqrt(std::abs(crossing.q)));
  out.hatWeight = swift_ray::core::geometricHatWeight(crossing.beamRadius, crossing.interpolatedNormal);
  out.phaseAtReceiver = swift_ray::core::geometricReceiverPhase(
      left.reflectionPhase + causticPhaseLeft, crosses(crossing.leftQ, crossing.q));
  if (!std::isfinite(crossing.q + out.hatWeight + out.amplitudeConstant +
                     out.phaseAtReceiver + out.delay.real() +
                     out.delay.imag())) [[unlikely]] {
    validateGatherHatInputs(crossing.q, out.hatWeight, out.amplitudeConstant,
                            out.phaseAtReceiver, out.delay, false);
  }
  return out;
}

// One Cartesian geometric-Gaussian candidate segment (the segment between points rightIndex-1 and rightIndex).
struct GaussianCandidate {
  swift_ray::core::Vec2 tangent;
  double interpolationWeight{}, normalOffset{}, q{}, geometricSigma{}, nearFieldSigma{}, wavelengthSigma{}, sigma{};
  double gaussianWeight{}, amplitudeConstant{}, amplitude{}, phaseAtReceiver{};
  std::complex<double> delay;
};

// False when the segment does not reach the receiver (outside the segment's depth window or the Gaussian window).
// `sourceRatio` is sqrt(|cos(launch angle)|)/sqrt(2 pi); `tablePhase` the ray table's caustic phase at the right point.
[[gnu::always_inline]] inline bool evaluateGaussianCandidate(const FlatRayStep& left, const FlatRayStep& right, double leftQ, double rightQ,
                               double q0, double frequency, double sourceRatio, double tablePhase,
                               const FrequencyPointData& physicsLeft, const FrequencyPointData& physicsRight,
                               double targetRange, double targetDepth, GaussianCandidate& out) {
  constexpr double kBeamWindow = 4.0;
  const swift_ray::core::Vec2 segment = right.position - left.position;
  const double segmentLength = norm(segment);
  const auto frame = swift_ray::core::geometricSegmentFrame(segment, segmentLength);
  const auto tangent = frame.tangent;
  const auto normal = frame.normal;
  const auto width = swift_ray::core::gaussianFrequencyWidth(
      left.soundSpeed, frequency, physicsRight.delay.real());
  const double wavelengthSigma = width.wavelengthSigma;
  const double segmentSigma = swift_ray::core::gaussianSegmentSigma(
      swift_ray::core::gaussianSegmentQTerm(leftQ, rightQ, q0, tangent.range), width);
  const double segmentRadius = kBeamWindow * segmentSigma;
  double minimumDepth = -std::numeric_limits<double>::infinity();
  double maximumDepth = std::numeric_limits<double>::infinity();
  if (std::abs(tangent.range) > 0.5) {
    minimumDepth = std::min(left.position.depth, right.position.depth) - segmentRadius;
    maximumDepth = std::max(left.position.depth, right.position.depth) + segmentRadius;
  }
  if (!(minimumDepth <= maximumDepth) || targetDepth < minimumDepth || targetDepth > maximumDepth) return false;
  // BELLHOP B uses /lambda only for the receiver sigma1; the segment envelope above keeps the undivided expression.
  const double nearFieldSigma = width.nearFieldSigma;
  const double nearFieldCap = width.broadeningSigma;
  const swift_ray::core::Vec2 offset{targetRange - left.position.range, targetDepth - left.position.depth};
  const auto local = swift_ray::core::cartesianGeometricReceiver(
      offset, tangent, normal, segmentLength, leftQ, rightQ);
  const double interpolationWeight = local.interpolationWeight;
  const double normalOffset = local.normalOffset;
  const double q = local.q;
  const double geometricSigma = swift_ray::core::cartesianGeometricRadius(q, q0);
  const double sigma1 = std::max(geometricSigma, nearFieldCap);
  if (sigma1 <= 0.0 || normalOffset >= kBeamWindow * sigma1) return false;
  const double amplitudeConstant = swift_ray::core::gaussianAmplitudeBase(sourceRatio, right.soundSpeed, q0, sigma1) *
      physicsRight.reflectionAmplitude;
  const double gaussianWeight = swift_ray::core::geometricGaussianWeight(geometricSigma, sigma1, normalOffset);
  const double phaseAtReceiver = swift_ray::core::geometricReceiverPhase(physicsLeft.reflectionPhase + tablePhase, crosses(leftQ, q));
  out = GaussianCandidate{.tangent = tangent, .interpolationWeight = interpolationWeight, .normalOffset = normalOffset,
                          .q = q, .geometricSigma = geometricSigma, .nearFieldSigma = nearFieldSigma,
                          .wavelengthSigma = wavelengthSigma, .sigma = sigma1, .gaussianWeight = gaussianWeight,
                          .amplitudeConstant = amplitudeConstant, .amplitude = amplitudeConstant * gaussianWeight,
                          .phaseAtReceiver = phaseAtReceiver,
                          .delay = swift_ray::core::cartesianBeamDelay(physicsLeft.delay, physicsRight.delay,
                                                                       interpolationWeight)};
  return true;
}

// Points the sparse windows of the candidates of `run` that can contribute to a target at `range` would replay (a
// Gaussian table makes the test, otherwise the half-open range of the segment). A ray's physics is reconstructed per
// candidate window when this is below the number of points one rebuild of the ray's state needs.
std::size_t arrivalWindowReplayPoints(const FlatFanCache& cache, const GaussianRayTable* table, double range,
                                      std::span<const GatherSegmentCandidate> run, std::size_t stride) {
  std::size_t replay = 0U;
  for (const GatherSegmentCandidate& candidate : run) {
    if (table) {
      if (candidate.rightPointIndex == 0U || !table->covers(candidate.rightPointIndex, range)) continue;
      replay += windowReplayPoints(candidate.rightPointIndex - 1U, candidate.rightPointIndex, stride);
    } else {
      if (!hatSegmentContains(cache, candidate.rayIndex, candidate.leftPointIndex, range)) continue;
      replay += windowReplayPoints(candidate.leftPointIndex, candidate.rightPointIndex, stride);
    }
  }
  return replay;
}

}  // namespace

// Retained payload is bounded per query block. Published entries are immutable;
// active workers may retain an evicted entry until their current ray finishes.
// Sharded by ray index and built outside any lock so concurrent broadband C/I/S
// workers never serialize on Gaussian/hat-rc geometry table construction.
struct ArrayGatherEngine::SharedGeometryTables {
  static constexpr std::size_t kShardCount = 64U;
  static_assert((kShardCount & (kShardCount - 1U)) == 0U);

  struct Entry {
    std::shared_ptr<const GaussianRayTable> table;
    std::shared_ptr<const swift_ray::core::CartesianCervenyRayGeometry> cerveny;
    std::shared_ptr<const swift_ray::core::RayCenteredCervenyRayGeometry> rcCerveny;
    std::size_t bytes{};
    std::list<std::size_t>::iterator orderIt;
  };

  struct alignas(64) Shard {
    std::mutex mutex;
    std::unordered_map<std::size_t, Entry> tables;
    std::list<std::size_t> order;
    std::atomic<std::size_t> approxRetained{0U};
    std::size_t retained{};
    std::size_t hits{};
    std::size_t builds{};
    double buildSeconds{};
  };

  struct CreditGuard {
    std::atomic<std::size_t>& pool;
    std::size_t bytes{};
    ~CreditGuard() {
      if (bytes > 0U) pool.fetch_add(bytes, std::memory_order_acq_rel);
    }
  };

  const FlatFanCache& cache;
  swift_ray::core::GeometrySspEvaluator sspEvaluator;
  std::size_t budget;
  alignas(64) std::atomic<std::size_t> freeBudget;
  alignas(64) std::atomic<std::size_t> retainedBytes{0U};
  alignas(64) std::atomic<std::size_t> peakBytes{0U};
  std::array<Shard, kShardCount> shards;

  SharedGeometryTables(const FlatFanCache& c, std::size_t b)
      : cache(c), sspEvaluator(c.environment().soundSpeedProfile()), budget(b), freeBudget(b) {}

  void updatePeak(std::size_t now) noexcept {
    std::size_t p = peakBytes.load(std::memory_order_relaxed);
    while (now > p &&
           !peakBytes.compare_exchange_weak(p, now, std::memory_order_relaxed,
                                            std::memory_order_relaxed)) {}
  }

  std::size_t borrowFree(std::size_t need) noexcept {
    std::size_t cur = freeBudget.load(std::memory_order_acquire);
    while (cur > 0U) {
      const std::size_t take = std::min(cur, need);
      if (freeBudget.compare_exchange_weak(cur, cur - take, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
        return take;
      }
    }
    return 0U;
  }

  std::shared_ptr<const GaussianRayTable> get(
      std::size_t ray, std::size_t needed, bool gaussian, bool includeBounces = false) {
    const std::size_t shardIdx = ray & (kShardCount - 1U);
    Shard& shard = shards[shardIdx];
    const auto tableSatisfies = [&](const std::shared_ptr<const GaussianRayTable>& candidate) noexcept {
      return candidate && candidate->phase.size() >= needed &&
             (!includeBounces || candidate->top.size() >= needed);
    };
    {
      std::scoped_lock lock(shard.mutex);
      if (const auto found = shard.tables.find(ray); found != shard.tables.end()) {
        if (tableSatisfies(found->second.table)) {
          ++shard.hits;
          return found->second.table;
        }
      }
    }

    // Build completely outside any lock.
    const auto begin = std::chrono::steady_clock::now();
    auto table = std::make_shared<GaussianRayTable>();
    if (gaussian) {
      fillGaussianRayTable(*table, cache, ray, needed, includeBounces);
    } else {
      table->rayIndex = ray;
      table->phase.assign(needed, 0.0);
      const auto path = cache.projectionView(ray);
      if (includeBounces) {
        table->top.assign(needed, 0);
        table->bottom.assign(needed, 0);
        for (const auto& event : path.events) {
          const std::size_t reflected = event.reflectedRayPointIndex;
          if (reflected != event.rayPointIndex + 1U || reflected >= path.points.size())
            throw swift_ray::core::ValidationError("geometric hat reflection event has invalid indices");
          if (reflected >= needed) continue;
          ++(event.boundary == swift_ray::core::ReflectionBoundary::SeaSurface ? table->top : table->bottom)[reflected];
        }
      }
      for (std::size_t i = 1U; i < needed; ++i) {
        table->phase[i] = table->phase[i - 1U];
        if (crosses(path.points[i - 1U].dynamicQ[0U], path.points[i].dynamicQ[0U]))
          table->phase[i] += std::numbers::pi / 2.0;
        if (includeBounces) {
          table->top[i] += table->top[i - 1U];
          table->bottom[i] += table->bottom[i - 1U];
        }
      }
    }
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const std::size_t bytes = sizeof(GaussianRayTable) + table->bytes();
    if (bytes > budget) {
      std::scoped_lock lock(shard.mutex);
      ++shard.builds;
      shard.buildSeconds += elapsed;
      return table;
    }

    std::vector<std::shared_ptr<const GaussianRayTable>> retired;
    std::vector<std::shared_ptr<const swift_ray::core::CartesianCervenyRayGeometry>> retiredCerveny;
    std::vector<std::shared_ptr<const swift_ray::core::RayCenteredCervenyRayGeometry>> retiredRc;
    CreditGuard credit{freeBudget, 0U};

    const auto eraseEntryLocked = [&](Shard& s,
                                      std::unordered_map<std::size_t, Entry>::iterator it) {
      const std::size_t freed = it->second.bytes;
      if (it->second.table) retired.push_back(std::move(it->second.table));
      if (it->second.cerveny) retiredCerveny.push_back(std::move(it->second.cerveny));
      if (it->second.rcCerveny) retiredRc.push_back(std::move(it->second.rcCerveny));
      s.order.erase(it->second.orderIt);
      s.tables.erase(it);
      s.retained -= freed;
      s.approxRetained.store(s.retained, std::memory_order_relaxed);
      retainedBytes.fetch_sub(freed, std::memory_order_acq_rel);
      credit.bytes += freed;
    };

    std::unique_lock lock(shard.mutex);
    ++shard.builds;
    shard.buildSeconds += elapsed;
    if (const auto found = shard.tables.find(ray); found != shard.tables.end()) {
      if (tableSatisfies(found->second.table)) {
        return found->second.table;
      }
      eraseEntryLocked(shard, found);
    }
    if (credit.bytes < bytes) {
      credit.bytes += borrowFree(bytes - credit.bytes);
    }
    while (credit.bytes < bytes && !shard.order.empty()) {
      eraseEntryLocked(shard, shard.tables.find(shard.order.front()));
    }
    if (credit.bytes < bytes) {
      lock.unlock();
      thread_local std::uint32_t probe = 0U;
      const std::size_t start =
          (shardIdx + 1U + static_cast<std::size_t>(probe += 11U)) & (kShardCount - 1U);
      for (std::size_t pass = 0U; pass < 2U && credit.bytes < bytes; ++pass) {
        for (std::size_t i = 0U; i < kShardCount && credit.bytes < bytes; ++i) {
          const std::size_t peerIdx = (start + i) & (kShardCount - 1U);
          if (peerIdx == shardIdx) continue;
          Shard& peer = shards[peerIdx];
          if (peer.approxRetained.load(std::memory_order_relaxed) == 0U) continue;
          std::scoped_lock peerLock(peer.mutex);
          while (credit.bytes < bytes && !peer.order.empty()) {
            eraseEntryLocked(peer, peer.tables.find(peer.order.front()));
          }
        }
        if (credit.bytes < bytes) {
          credit.bytes += borrowFree(bytes - credit.bytes);
        }
      }
      lock.lock();
      if (const auto found = shard.tables.find(ray); found != shard.tables.end()) {
        if (tableSatisfies(found->second.table)) {
          return found->second.table;
        }
        eraseEntryLocked(shard, found);
      }
      while (credit.bytes < bytes && !shard.order.empty()) {
        eraseEntryLocked(shard, shard.tables.find(shard.order.front()));
      }
    }
    if (credit.bytes >= bytes) {
      credit.bytes -= bytes;
      shard.order.push_back(ray);
      auto orderIt = std::prev(shard.order.end());
      shard.tables.emplace(ray, Entry{.table = table, .cerveny = nullptr, .rcCerveny = nullptr, .bytes = bytes, .orderIt = orderIt});
      shard.retained += bytes;
      shard.approxRetained.store(shard.retained, std::memory_order_relaxed);
      const std::size_t now =
          retainedBytes.fetch_add(bytes, std::memory_order_acq_rel) + bytes;
      updatePeak(now);
    }
    return table;
  }

  std::shared_ptr<const swift_ray::core::CartesianCervenyRayGeometry> getCerveny(
      std::size_t ray, std::size_t pointBegin, std::size_t pointEnd) {
    const std::size_t shardIdx = ray & (kShardCount - 1U);
    Shard& shard = shards[shardIdx];
    std::size_t buildBegin = pointBegin;
    std::size_t buildEnd = pointEnd;
    {
      std::scoped_lock lock(shard.mutex);
      if (const auto found = shard.tables.find(ray); found != shard.tables.end()) {
        if (found->second.cerveny) {
          if (found->second.cerveny->covers(pointBegin, pointEnd)) {
            ++shard.hits;
            return found->second.cerveny;
          }
          buildBegin = std::min(pointBegin, found->second.cerveny->pointOffset);
          buildEnd = std::max(pointEnd,
                              found->second.cerveny->pointOffset + found->second.cerveny->points.size());
        }
      }
    }

    const auto begin = std::chrono::steady_clock::now();
    auto geom = std::make_shared<swift_ray::core::CartesianCervenyRayGeometry>();
    swift_ray::core::CartesianCervenyInfluence::computeRayGeometry(
        sspEvaluator, cache.projectionView(ray), buildBegin, buildEnd, *geom);
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const std::size_t bytes = geom->bytes();
    if (bytes > budget) {
      std::scoped_lock lock(shard.mutex);
      ++shard.builds;
      shard.buildSeconds += elapsed;
      return geom;
    }

    std::vector<std::shared_ptr<const GaussianRayTable>> retired;
    std::vector<std::shared_ptr<const swift_ray::core::CartesianCervenyRayGeometry>> retiredCerveny;
    std::vector<std::shared_ptr<const swift_ray::core::RayCenteredCervenyRayGeometry>> retiredRc;
    CreditGuard credit{freeBudget, 0U};

    const auto eraseEntryLocked = [&](Shard& s,
                                      std::unordered_map<std::size_t, Entry>::iterator it) {
      const std::size_t freed = it->second.bytes;
      if (it->second.table) retired.push_back(std::move(it->second.table));
      if (it->second.cerveny) retiredCerveny.push_back(std::move(it->second.cerveny));
      if (it->second.rcCerveny) retiredRc.push_back(std::move(it->second.rcCerveny));
      s.order.erase(it->second.orderIt);
      s.tables.erase(it);
      s.retained -= freed;
      s.approxRetained.store(s.retained, std::memory_order_relaxed);
      retainedBytes.fetch_sub(freed, std::memory_order_acq_rel);
      credit.bytes += freed;
    };

    std::unique_lock lock(shard.mutex);
    ++shard.builds;
    shard.buildSeconds += elapsed;
    if (const auto found = shard.tables.find(ray); found != shard.tables.end()) {
      if (found->second.cerveny && found->second.cerveny->covers(pointBegin, pointEnd)) {
        return found->second.cerveny;
      }
      eraseEntryLocked(shard, found);
    }
    if (credit.bytes < bytes) {
      credit.bytes += borrowFree(bytes - credit.bytes);
    }
    while (credit.bytes < bytes && !shard.order.empty()) {
      eraseEntryLocked(shard, shard.tables.find(shard.order.front()));
    }
    if (credit.bytes < bytes) {
      lock.unlock();
      thread_local std::uint32_t probe = 0U;
      const std::size_t start =
          (shardIdx + 1U + static_cast<std::size_t>(probe += 11U)) & (kShardCount - 1U);
      for (std::size_t pass = 0U; pass < 2U && credit.bytes < bytes; ++pass) {
        for (std::size_t i = 0U; i < kShardCount && credit.bytes < bytes; ++i) {
          const std::size_t peerIdx = (start + i) & (kShardCount - 1U);
          if (peerIdx == shardIdx) continue;
          Shard& peer = shards[peerIdx];
          if (peer.approxRetained.load(std::memory_order_relaxed) == 0U) continue;
          std::scoped_lock peerLock(peer.mutex);
          while (credit.bytes < bytes && !peer.order.empty()) {
            eraseEntryLocked(peer, peer.tables.find(peer.order.front()));
          }
        }
        if (credit.bytes < bytes) {
          credit.bytes += borrowFree(bytes - credit.bytes);
        }
      }
      lock.lock();
      if (const auto found = shard.tables.find(ray); found != shard.tables.end()) {
        if (found->second.cerveny && found->second.cerveny->covers(pointBegin, pointEnd)) {
          return found->second.cerveny;
        }
        eraseEntryLocked(shard, found);
      }
      while (credit.bytes < bytes && !shard.order.empty()) {
        eraseEntryLocked(shard, shard.tables.find(shard.order.front()));
      }
    }
    if (credit.bytes >= bytes) {
      credit.bytes -= bytes;
      shard.order.push_back(ray);
      auto orderIt = std::prev(shard.order.end());
      shard.tables.emplace(ray, Entry{.table = nullptr, .cerveny = geom, .rcCerveny = nullptr, .bytes = bytes, .orderIt = orderIt});
      shard.retained += bytes;
      shard.approxRetained.store(shard.retained, std::memory_order_relaxed);
      const std::size_t now =
          retainedBytes.fetch_add(bytes, std::memory_order_acq_rel) + bytes;
      updatePeak(now);
    }
    return geom;
  }

  std::shared_ptr<const swift_ray::core::RayCenteredCervenyRayGeometry> getRcCerveny(
      std::size_t ray, std::size_t needed) {
    const std::size_t shardIdx = ray & (kShardCount - 1U);
    Shard& shard = shards[shardIdx];
    std::shared_ptr<const swift_ray::core::RayCenteredCervenyRayGeometry> prior;
    {
      std::scoped_lock lock(shard.mutex);
      if (const auto found = shard.tables.find(ray); found != shard.tables.end()) {
        if (found->second.rcCerveny) {
          if (found->second.rcCerveny->size() >= needed) {
            ++shard.hits;
            return found->second.rcCerveny;
          }
          prior = found->second.rcCerveny;
        }
      }
    }

    const auto begin = std::chrono::steady_clock::now();
    auto geom = prior
        ? std::make_shared<swift_ray::core::RayCenteredCervenyRayGeometry>(*prior)
        : std::make_shared<swift_ray::core::RayCenteredCervenyRayGeometry>();
    swift_ray::core::RayCenteredCervenyInfluence::computeRayGeometry(
        cache.projectionView(ray), needed, *geom);
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const std::size_t bytes = geom->bytes();
    if (bytes > budget) {
      std::scoped_lock lock(shard.mutex);
      ++shard.builds;
      shard.buildSeconds += elapsed;
      return geom;
    }

    std::vector<std::shared_ptr<const GaussianRayTable>> retired;
    std::vector<std::shared_ptr<const swift_ray::core::CartesianCervenyRayGeometry>> retiredCerveny;
    std::vector<std::shared_ptr<const swift_ray::core::RayCenteredCervenyRayGeometry>> retiredRc;
    CreditGuard credit{freeBudget, 0U};

    const auto eraseEntryLocked = [&](Shard& s,
                                      std::unordered_map<std::size_t, Entry>::iterator it) {
      const std::size_t freed = it->second.bytes;
      if (it->second.table) retired.push_back(std::move(it->second.table));
      if (it->second.cerveny) retiredCerveny.push_back(std::move(it->second.cerveny));
      if (it->second.rcCerveny) retiredRc.push_back(std::move(it->second.rcCerveny));
      s.order.erase(it->second.orderIt);
      s.tables.erase(it);
      s.retained -= freed;
      s.approxRetained.store(s.retained, std::memory_order_relaxed);
      retainedBytes.fetch_sub(freed, std::memory_order_acq_rel);
      credit.bytes += freed;
    };

    std::unique_lock lock(shard.mutex);
    ++shard.builds;
    shard.buildSeconds += elapsed;
    if (const auto found = shard.tables.find(ray); found != shard.tables.end()) {
      if (found->second.rcCerveny && found->second.rcCerveny->size() >= needed) {
        return found->second.rcCerveny;
      }
      eraseEntryLocked(shard, found);
    }
    if (credit.bytes < bytes) {
      credit.bytes += borrowFree(bytes - credit.bytes);
    }
    while (credit.bytes < bytes && !shard.order.empty()) {
      eraseEntryLocked(shard, shard.tables.find(shard.order.front()));
    }
    if (credit.bytes < bytes) {
      lock.unlock();
      thread_local std::uint32_t probe = 0U;
      const std::size_t start =
          (shardIdx + 1U + static_cast<std::size_t>(probe += 11U)) & (kShardCount - 1U);
      for (std::size_t pass = 0U; pass < 2U && credit.bytes < bytes; ++pass) {
        for (std::size_t i = 0U; i < kShardCount && credit.bytes < bytes; ++i) {
          const std::size_t peerIdx = (start + i) & (kShardCount - 1U);
          if (peerIdx == shardIdx) continue;
          Shard& peer = shards[peerIdx];
          if (peer.approxRetained.load(std::memory_order_relaxed) == 0U) continue;
          std::scoped_lock peerLock(peer.mutex);
          while (credit.bytes < bytes && !peer.order.empty()) {
            eraseEntryLocked(peer, peer.tables.find(peer.order.front()));
          }
        }
        if (credit.bytes < bytes) {
          credit.bytes += borrowFree(bytes - credit.bytes);
        }
      }
      lock.lock();
      if (const auto found = shard.tables.find(ray); found != shard.tables.end()) {
        if (found->second.rcCerveny && found->second.rcCerveny->size() >= needed) {
          return found->second.rcCerveny;
        }
        eraseEntryLocked(shard, found);
      }
      while (credit.bytes < bytes && !shard.order.empty()) {
        eraseEntryLocked(shard, shard.tables.find(shard.order.front()));
      }
    }
    if (credit.bytes >= bytes) {
      credit.bytes -= bytes;
      shard.order.push_back(ray);
      auto orderIt = std::prev(shard.order.end());
      shard.tables.emplace(ray, Entry{.table = nullptr, .cerveny = nullptr, .rcCerveny = geom, .bytes = bytes, .orderIt = orderIt});
      shard.retained += bytes;
      shard.approxRetained.store(shard.retained, std::memory_order_relaxed);
      const std::size_t now =
          retainedBytes.fetch_add(bytes, std::memory_order_acq_rel) + bytes;
      updatePeak(now);
    }
    return geom;
  }

  struct Summary {
    std::size_t hits{};
    std::size_t builds{};
    std::size_t peak{};
    double buildSeconds{};
  };

  [[nodiscard]] Summary summarize() const noexcept {
    Summary out{.peak = peakBytes.load(std::memory_order_acquire)};
    for (const Shard& s : shards) {
      out.hits += s.hits;
      out.builds += s.builds;
      out.buildSeconds += s.buildSeconds;
    }
    return out;
  }
};

struct ArrayGatherEngine::CandidatePlan {
  CandidateScanResult scan;
  // Built on the first ARR query of the plan and then reused by the other frequencies. A plan belongs to one target
  // evaluated by one thread, so no locking is needed.
  mutable std::vector<GaussianRayTable> gaussianArrivalRays;
  mutable bool gaussianArrivalRaysBuilt{false};
  // Immutable frequency-independent Gaussian envelopes aligned 1-to-1 with scan.candidates
  // for broadband Filtered queries so secondary filtering avoids F*x frame recomputation.
  std::vector<GaussianCandidateEnvelope> gaussianEnvelopes;
  const CandidateScanResult* sharedScan{};
  std::optional<double> prescreenedMinFrequencyHz;

  [[nodiscard]] const CandidateScanResult& scanResult() const noexcept {
    return sharedScan ? *sharedScan : scan;
  }
};

// One target of a hat gather group: its candidate list, a cursor into it and the running sum.
struct ArrayGatherEngine::HatGroupTarget {
  double range{};
  double depth{};
  const CandidatePlan* plan{};
  CandidateScanResult localScan;
  const CandidateScanResult* scan{};
  std::size_t cursor{};
  std::complex<double> total{};
  std::complex<double> result{};
};

// One (element, frequency) of the Cartesian geometric ARR kernels (hat, Gaussian).
struct ArrayGatherEngine::CartesianArrivalFrame {
  const FlatFanCache& cache;
  const QueryOptions& query;
  bool gaussian{};
  bool sparse{};
  double frequencyHz{};
  double omega{};
  double q0{};
  std::optional<std::size_t> preparedFrequencyIndex;
  std::size_t arrivalsPerCell{};
  std::shared_ptr<const swift_ray::core::FrequencySspPrepared> frequencyPrepared;
  std::size_t queryFrequencyCount{1U};
  LosslessRepresentationPlan losslessPlan{};
};

// One target of a frame: the stored arrivals of its cell and their accumulation counters.
struct ArrayGatherEngine::ArrivalCell {
  double range{};
  double depth{};
  std::vector<swift_ray::core::Arrival> stored;
  swift_ray::core::ArrivalAccumulationStatistics statistics;
};

// The physics of one ray at the frame's frequency, shared by the targets that sweep the ray. In prefix mode the
// prefix is fetched when a candidate first needs it and covers `needed` points (the largest need of the sharing
// targets: a point's physics does not depend on how far the projection goes). Sparse mode either reconstructs a window
// per candidate (`windows`) or, when those windows would replay more points than one rebuild, the state of the ray
// once; both give the same state point for point.
struct ArrayGatherEngine::RayProjectionSlot {
  std::size_t minPoint{};
  std::size_t needed{};
  bool windows{true};
  std::shared_ptr<const PreparedRay> prepared;
  swift_ray::core::ProjectionPrefix sparsePrefix;
  swift_ray::core::InfluenceScratchScope sparseScratch{0U};
};

// One ray-centred hat ARR target: its candidates (scan), the AddArr lane it fills and that lane's counters.
struct ArrayGatherEngine::RayCentredArrivalCell {
  double range{};
  double depth{};
  const CandidateScanResult* scan{};
  std::size_t cursor{}, end{};
  std::vector<swift_ray::core::Arrival> stored;
  swift_ray::core::ArrivalAccumulationStatistics statistics;
};

// Applies the candidates `run` (all on one ray) of one target to its cell. `table` is the Gaussian ray table
// (null for the hat kernel). The single-query and the grouped ARR paths both come through here.
void ArrayGatherEngine::appendCartesianArrivals(
    const CartesianArrivalFrame& frame, ArrivalCell& cell, std::span<const GatherSegmentCandidate> run,
    const GaussianRayTable* table, RayProjectionSlot& slot) const {
  const FlatFanCache& cache = frame.cache;
  const std::size_t rayIndex = run.front().rayIndex;
  const FlatRayInfo& ray = cache.rays().at(rayIndex);
  const FlatRayStep* points = cache.stepsPool().data() + ray.stepOffset;
  const bool windows = frame.sparse && slot.windows;
  const double frequencyHz = frame.frequencyHz;
  const double q0 = frame.q0;
  const auto& preparedFrequencyIndex = frame.preparedFrequencyIndex;
  auto& sparsePrefix = slot.sparsePrefix;
  auto& sparseScratch = slot.sparseScratch;
  const auto prefixOf = [&]() -> const swift_ray::core::ProjectionPrefix* {
    if (windows) return &sparsePrefix;
    if (!slot.prepared) {
      slot.prepared = frame.sparse
          ? impl_->sparseState(cache, rayIndex, frequencyHz, nullptr, nullptr, slot.needed)
          : impl_->physicalState(frame.query, cache, rayIndex, frequencyHz, preparedFrequencyIndex,
                                 nullptr, nullptr, slot.needed, frame.frequencyPrepared.get(),
                                 /*useEventPrefix=*/false, slot.minPoint);
      if (frame.sparse && slot.prepared) sparseScratch.setBytes(preparedRayBytes(*slot.prepared));
      if (slot.prepared) frame.query.observe(QueryEvent::HoldingPrefix);
    }
    return slot.prepared ? slot.prepared->prefix.get() : nullptr;
  };
  const auto store = [&](double amplitude, double phase, const std::complex<double>& delay, double receiverAngle,
                         std::int32_t top, std::int32_t bottom) {
    swift_ray::core::addArrivalCandidate(cell.stored, frame.arrivalsPerCell, frame.omega,
        swift_ray::core::ArrivalCandidate{
            .amplitude = amplitude, .phaseRadians = phase, .delaySeconds = delay,
            .sourceDeclinationDegrees = swift_ray::core::arrivalAngleDegrees(ray.launchAngle),
            .receiverDeclinationDegrees = swift_ray::core::arrivalAngleDegrees(receiverAngle),
            .topBounceCount = top, .bottomBounceCount = bottom},
        cell.statistics);
  };

  const std::size_t spanPoints =
      slot.needed > slot.minPoint ? slot.needed - slot.minPoint : 0U;
  const LosslessRepresentation rep = frame.sparse
      ? LosslessRepresentation::DenseWindow
      : frame.losslessPlan.select(ray.eventCount, spanPoints);
  const bool zeroReflFast = rep == LosslessRepresentation::ZeroReflFast;
  const bool useEventPrefix =
      rep == LosslessRepresentation::ResidentEventPrefix ||
      rep == LosslessRepresentation::OnDemandEventPrefix;
  const auto eventPrefixOf = [&]() -> const swift_ray::core::LosslessEventPrefix& {
    if (!slot.prepared) {
      slot.prepared = rep == LosslessRepresentation::OnDemandEventPrefix
          ? impl_->onDemandEventPrefixState(frame.query, cache, rayIndex, frequencyHz,
                                            slot.needed, frame.frequencyPrepared.get())
          : impl_->physicalState(frame.query, cache, rayIndex, frequencyHz, preparedFrequencyIndex,
                                 nullptr, nullptr, slot.needed, frame.frequencyPrepared.get(),
                                 /*useEventPrefix=*/true);
      if (slot.prepared) frame.query.observe(QueryEvent::HoldingPrefix);
    }
    return *slot.prepared->eventPrefix;
  };

  if (frame.gaussian) {
    const double sourceRatio = std::sqrt(std::abs(std::cos(ray.launchAngle))) / std::sqrt(2.0 * std::numbers::pi);
    const RayQ1 q1(cache, ray);
    for (const auto& candidate : run) {
      const std::size_t rightIndex = candidate.rightPointIndex;
      if (!table->covers(rightIndex, cell.range)) continue;
      if (windows) {
        if (!impl_->sparseWindow(cache, rayIndex, frequencyHz, rightIndex - 1U, rightIndex, sparsePrefix))
          continue;
        sparseScratch.setBytes(sizeof(sparsePrefix) + sparsePrefix.state.points.capacity() *
            sizeof(swift_ray::core::RayFrequencyPoint));
      }
      FrequencyPointData physicsLeft;
      FrequencyPointData physicsRight;
      if (zeroReflFast) {
        physicsLeft = zeroReflectionPointData(points, rightIndex - 1U);
        physicsRight = zeroReflectionPointData(points, rightIndex);
      } else if (useEventPrefix) {
        const auto& ep = eventPrefixOf();
        const std::size_t leftBounces =
            static_cast<std::size_t>(table->top[rightIndex - 1U]) +
            static_cast<std::size_t>(table->bottom[rightIndex - 1U]);
        physicsLeft = eventFrequencyPointData(points, ray, ep, rightIndex - 1U, leftBounces);
        if (!physicsLeft.active) continue;
        const std::size_t rightBounces =
            static_cast<std::size_t>(table->top[rightIndex]) +
            static_cast<std::size_t>(table->bottom[rightIndex]);
        physicsRight = eventFrequencyPointData(points, ray, ep, rightIndex, rightBounces);
      } else {
        physicsLeft = frequencyPointData(cache, ray, rayIndex, rightIndex - 1U,
                                         preparedFrequencyIndex, prefixOf());
        if (!physicsLeft.active) continue;
        physicsRight = frequencyPointData(cache, ray, rayIndex, rightIndex,
                                          preparedFrequencyIndex, prefixOf());
      }
      GaussianCandidate g;
      if (!evaluateGaussianCandidate(points[rightIndex - 1U], points[rightIndex],
              q1[rightIndex - 1U], q1[rightIndex], q0, frequencyHz,
              sourceRatio, table->phase[rightIndex], physicsLeft, physicsRight, cell.range, cell.depth, g)) continue;
      store(g.amplitude, g.phaseAtReceiver, g.delay, std::atan2(g.tangent.depth, g.tangent.range),
            table->top[rightIndex], table->bottom[rightIndex]);
    }
    return;
  }

  const RayQ1 q1(cache, ray);
  for (const GatherSegmentCandidate& candidate : run) {
    const FlatRayStep& left = points[candidate.leftPointIndex];
    const FlatRayStep& right = points[candidate.rightPointIndex];
    if (!hatSegmentContains(cache, rayIndex, candidate.leftPointIndex, cell.range)) continue;
    if (windows) {
      if (!impl_->sparseWindow(cache, rayIndex, frequencyHz, candidate.leftPointIndex,
                              candidate.rightPointIndex, sparsePrefix))
        continue;
      sparseScratch.setBytes(sizeof(sparsePrefix) + sparsePrefix.state.points.capacity() *
          sizeof(swift_ray::core::RayFrequencyPoint));
    }
    FrequencyPointData physicsLeft;
    FrequencyPointData physicsRight;
    if (zeroReflFast) {
      physicsLeft = zeroReflectionPointData(points, candidate.leftPointIndex);
      physicsRight = zeroReflectionPointData(points, candidate.rightPointIndex);
    } else if (useEventPrefix) {
      const auto& ep = eventPrefixOf();
      physicsLeft = eventFrequencyPointData(
          points, ray, ep, candidate.leftPointIndex,
          hatPointBounceCount(cache, ray, candidate.leftPointIndex));
      if (!physicsLeft.active) continue;
      physicsRight = eventFrequencyPointData(
          points, ray, ep, candidate.rightPointIndex,
          hatPointBounceCount(cache, ray, candidate.rightPointIndex));
    } else {
      physicsLeft = frequencyPointData(cache, ray, rayIndex, candidate.leftPointIndex,
                                       preparedFrequencyIndex, prefixOf());
      if (!physicsLeft.active) continue;
      physicsRight = frequencyPointData(cache, ray, rayIndex, candidate.rightPointIndex,
                                        preparedFrequencyIndex, prefixOf());
    }
    const auto& leftMetadata = cache.geometricMetadata().at(ray.stepOffset + candidate.leftPointIndex);
    HatCandidate h;
    if (!evaluateHatCandidate(left, right, q1[candidate.leftPointIndex], q1[candidate.rightPointIndex], q0,
            ray.launchAngle, leftMetadata.causticPhase, physicsLeft, physicsRight, cell.range, cell.depth, h)) continue;
    if (leftMetadata.topBounceCount > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        leftMetadata.bottomBounceCount > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()))
      throw std::overflow_error("Gather ARR bounce count exceeds int32");
    store(h.amplitude, h.phaseAtReceiver, h.delay, std::atan2(h.tangent.depth, h.tangent.range),
          static_cast<std::int32_t>(leftMetadata.topBounceCount),
          static_cast<std::int32_t>(leftMetadata.bottomBounceCount));
  }
}

ArrayGatherEngine::CandidatePlan ArrayGatherEngine::makeCandidatePlan(
    const QueryOptions& query, const FlatFanCache& cache, std::size_t sourceIndex, double range, double depth,
    std::optional<double> minFrequencyHz, bool retainGaussianEnvelopes) const {
  impl_->ensureCache(cache, query.residentGeneration);
  std::vector<GaussianCandidateEnvelope> envelopes;
  const bool captureEnvelopes =
      retainGaussianEnvelopes &&
      query.values.candidateMode == GatherCandidateMode::Filtered &&
      cache.beamConfiguration().family == swift_ray::core::BeamFamily::GeometricGaussian &&
      cache.beamConfiguration().coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian;
  auto scan = impl_->scanCandidates(cache, sourceIndex, range, query.values.candidateMode, depth,
                                    query.residentGeneration, minFrequencyHz,
                                    captureEnvelopes ? &envelopes : nullptr);
  impl_->recordScan(scan);
  return CandidatePlan{
      .scan = std::move(scan),
      .gaussianEnvelopes = std::move(envelopes),
      .prescreenedMinFrequencyHz = minFrequencyHz,
  };
}

ArrayGatherEngine::CandidatePlan ArrayGatherEngine::makeZeroRangeArrivalPlan(
    const QueryOptions& query, const FlatFanCache& cache, std::size_t sourceIndex, double depth,
    std::optional<double> minFrequencyHz, bool retainGaussianEnvelopes) const {
  impl_->ensureCache(cache, query.residentGeneration);
  std::vector<GaussianCandidateEnvelope> envelopes;
  const bool captureEnvelopes =
      retainGaussianEnvelopes &&
      query.values.candidateMode == GatherCandidateMode::Filtered &&
      cache.beamConfiguration().family == swift_ray::core::BeamFamily::GeometricGaussian &&
      cache.beamConfiguration().coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian;
  auto scan = impl_->scanCandidates(cache, sourceIndex, 0.0, query.values.candidateMode, depth,
                                    query.residentGeneration, minFrequencyHz,
                                    captureEnvelopes ? &envelopes : nullptr);
  pruneZeroRangeArrivalCandidates(cache, cache.beamConfiguration().family, scan,
                                  captureEnvelopes ? &envelopes : nullptr);
  impl_->recordScan(scan);
  CandidatePlan plan;
  plan.scan = std::move(scan);
  plan.gaussianEnvelopes = std::move(envelopes);
  plan.prescreenedMinFrequencyHz = minFrequencyHz;
  return plan;
}

std::complex<double> ArrayGatherEngine::evaluateSingleChannel(
    const FlatFanCache& cache, std::size_t sourceIndex, double range,
    double depth, double frequency, std::size_t frequencyIndex) const {
  const auto query = captureOptions();
  if (query.values.tlMode != TlMode::Coherent)
    throw std::invalid_argument("I/S has no complex transfer function; use evaluateSingleIntensity");
  return evaluateSingleChannelWithPlan(query, cache, sourceIndex, range, depth, frequency, frequencyIndex, nullptr);
}

std::complex<double> ArrayGatherEngine::evaluateSingleChannelWithPlan(
    const QueryOptions& query,
    const FlatFanCache& cache,
    std::size_t sourceIndex,
    double targetRangeMeters,
    double targetDepthMeters,
    double frequencyHz,
    std::size_t frequencyIndex, const CandidatePlan* plan,
    std::size_t queryFrequencyCount) const {
  validateQueryCoordinates(targetRangeMeters, targetDepthMeters);
  validateQueryFrequency(frequencyHz);
  const auto& queryOptions = query.values;
  requireSparseFrequency(cache, frequencyHz, queryOptions);
  if (targetRangeMeters == 0.0) {
    return std::complex<double>{0.0, 0.0};
  }

  Impl::QueryAccounting accounting(*impl_, queryOptions.collectDetailedStatistics, queryOptions.collectCacheLockTimings);
  impl_->ensureCache(cache, query.residentGeneration);
  const auto& beam = cache.beamConfiguration();
  if (beam.family != swift_ray::core::BeamFamily::GeometricHat ||
      beam.coordinates != swift_ray::core::CervenyCoordinateSystem::Cartesian) {
    return evaluateInfluenceWithPlan(query, cache, sourceIndex, targetRangeMeters,
        targetDepthMeters, frequencyHz, plan, nullptr, queryFrequencyCount);
  }
  HatGroupTarget target;
  target.range = targetRangeMeters;
  target.depth = targetDepthMeters;
  target.plan = plan;
  std::vector<HatGroupTarget> group;
  group.push_back(std::move(target));
  evaluateHatGroup(query, cache, sourceIndex, frequencyHz, frequencyIndex, group, queryFrequencyCount);
  return group.front().result;
}

void ArrayGatherEngine::evaluateHatGroup(
    const QueryOptions& query, const FlatFanCache& cache, std::size_t sourceIndex, double frequencyHz,
    std::size_t frequencyIndex, std::vector<HatGroupTarget>& targets,
    std::size_t queryFrequencyCount) const {
  // The caller holds a QueryAccounting scope. Contributions reach each target in ascending ray order, exactly
  // as in a sequential single-target query, but each ray's physical prefix is fetched once for the whole group.
  const auto& queryOptions = query.values;
  const bool sparse = queryOptions.projectionMode == GatherProjectionMode::Sparse;
  const auto frequencyPrepared = sparse || cache.findFrequencyIndex(frequencyHz)
      ? nullptr : cache.prepareRayFrequency(frequencyHz);
  const auto& fan = cache.sourceRange(sourceIndex);
  const double q0 = fan.sourceSoundSpeed / fan.launchAngleStep;
  const double angularFreq = 2.0 * std::numbers::pi * frequencyHz;
  const auto& rays = cache.rays();
  const auto& stepsPool = cache.stepsPool();

  std::optional<std::size_t> preparedFrequencyIndex;
  if (frequencyIndex < cache.preparedFrequencies().size() &&
      cache.preparedFrequencies()[frequencyIndex] == frequencyHz &&
      cache.preparedSourceAmplitudes()[frequencyIndex] == cache.sourceAmplitude()) {
    preparedFrequencyIndex = frequencyIndex;
  } else {
    preparedFrequencyIndex = cache.findFrequencyIndex(frequencyHz);
  }
  const GatherCandidateMode candidateMode = queryOptions.candidateMode;
  const bool isFiltered = candidateMode == GatherCandidateMode::Filtered;
  const bool losslessPrepared =
      isFiltered && !sparse && !preparedFrequencyIndex.has_value() &&
      frequencyPrepared && frequencyPrepared->lossless;
  const LosslessRepresentationPlan losslessPlan = Impl::planLosslessRepresentation(
      cache, queryFrequencyCount, queryOptions.hotCacheBudgetBytes,
      losslessPrepared, static_cast<bool>(query.observer.callback));
  std::size_t scanBytes = 0U;
  for (HatGroupTarget& target : targets) {
    target.total = {0.0, 0.0};
    target.result = {0.0, 0.0};
    target.cursor = 0U;
    target.scan = nullptr;
    if (!std::isfinite(target.range) || !std::isfinite(target.depth))
      throw std::invalid_argument("Gather requires finite coordinates and positive frequency");
    if (target.range < 0.0)
      throw std::invalid_argument("Gather requires non-negative target range");
    if (target.range == 0.0) continue;
    if (target.plan) {
      target.scan = &target.plan->scanResult();
    } else {
      target.localScan = impl_->scanCandidates(cache, sourceIndex, target.range, candidateMode, target.depth,
                                               query.residentGeneration);
      impl_->recordScan(target.localScan);
      target.scan = &target.localScan;
    }
    if (!target.plan || !target.plan->sharedScan)
      scanBytes += target.scan->candidates.capacity() * sizeof(GatherSegmentCandidate);
  }
  swift_ray::core::InfluenceScratchScope candidateScratch(scanBytes);

  swift_ray::core::ProjectionPrefix sparsePrefix;
  swift_ray::core::InfluenceScratchScope sparseScratch(0U);

  const bool losslessColumn = FlatFanCache::waterColumnLossless(cache.environment());
  const bool b32 = swift_ray::core::binary32Accumulation();

  const auto consume = [&](HatGroupTarget& target, const GatherSegmentCandidate& candidate,
                           const swift_ray::core::ProjectionPrefix* prefix,
                           const swift_ray::core::LosslessEventPrefix* eventPrefix,
                           bool zeroReflFast) {
    const FlatRayInfo& ray = rays.at(candidate.rayIndex);
    const FlatRayStep* raySteps = stepsPool.data() + ray.stepOffset;
    const FlatRayStep& left = raySteps[candidate.leftPointIndex];
    const FlatRayStep& right = raySteps[candidate.rightPointIndex];

    FrequencyPointData physicsLeft;
    FrequencyPointData physicsRight;
    if (zeroReflFast) {
      physicsLeft = zeroReflectionPointData(raySteps, candidate.leftPointIndex);
      physicsRight = zeroReflectionPointData(raySteps, candidate.rightPointIndex);
    } else if (eventPrefix != nullptr) {
      physicsLeft = eventFrequencyPointData(
          raySteps, ray, *eventPrefix, candidate.leftPointIndex,
          hatPointBounceCount(cache, ray, candidate.leftPointIndex));
      if (!physicsLeft.active) return;
      physicsRight = eventFrequencyPointData(
          raySteps, ray, *eventPrefix, candidate.rightPointIndex,
          hatPointBounceCount(cache, ray, candidate.rightPointIndex));
    } else {
      physicsLeft = frequencyPointData(
          cache, ray, candidate.rayIndex, candidate.leftPointIndex,
          preparedFrequencyIndex, prefix);
      if (!physicsLeft.active) {
        return;
      }
      physicsRight = frequencyPointData(
          cache, ray, candidate.rayIndex, candidate.rightPointIndex,
          preparedFrequencyIndex, prefix);
    }

    const auto& leftMetadata = cache.geometricMetadata().at(ray.stepOffset + candidate.leftPointIndex);
    const RayQ1 q1(cache, ray);
    const double leftQ = q1[candidate.leftPointIndex];
    const double rightQ = q1[candidate.rightPointIndex];
    HatCandidate hat;
    if (!evaluateHatCandidate(left, right, leftQ, rightQ, q0, ray.launchAngle, leftMetadata.causticPhase,
                              physicsLeft, physicsRight, target.range, target.depth, hat)) return;
    const std::complex<double> delay = hat.delay;
    const double amplitude = hat.amplitude;
    const double phaseAtReceiver = hat.phaseAtReceiver;
    swift_ray::core::recordInfluenceReceiverVisit();
    const std::complex<double> contribution = losslessColumn
        ? amplitude * swift_ray::core::negativeImaginaryExponentialLossless(
                          angularFreq * delay.real() - phaseAtReceiver)
        : amplitude * swift_ray::core::negativeImaginaryExponentialGeometric(
                          angularFreq * delay - phaseAtReceiver);
    target.total = b32
        ? swift_ray::core::accumulateLegacyFixed<true>(target.total, contribution)
        : swift_ray::core::accumulateLegacyFixed<false>(target.total, contribution);
  };

  // FullScan deliberately enumerates every segment. Applying the same half-open rule here makes it an
  // independent reference for the filtered enumerator without creating a second contribution kernel.
  const auto passes = [&](const HatGroupTarget& target, const GatherSegmentCandidate& candidate) {
    return hatSegmentContains(cache, candidate.rayIndex, candidate.leftPointIndex, target.range);
  };

  {
    // Ray-major sweep over the group. endOf[t] is the end of target t's run of candidates on the current ray.
    std::vector<std::size_t> endOf(targets.size()), members;
    CandidateRayDirectory directory(targets);
    const std::size_t stride = std::max<std::size_t>(queryOptions.projectionCheckpointStride, 1U);
    for (;;) {
      const auto ray = directory.next(members, endOf);
      if (ray == std::numeric_limits<std::size_t>::max()) break;
      std::size_t minPoint = std::numeric_limits<std::size_t>::max();
      std::size_t needed = 0U;
      std::size_t windowReplay = 0U;
      bool any = false;
      for (const std::size_t t : members) {
        const HatGroupTarget& target = targets[t];
        const auto& list = target.scan->candidates;
        std::size_t end = target.cursor;
        bool passing = false;
        while (end < list.size() && list[end].rayIndex == ray) {
          if (passes(target, list[end])) {
            passing = true;
            minPoint = std::min(minPoint, list[end].leftPointIndex);
            needed = std::max(needed, list[end].rightPointIndex + 1U);
            if (sparse) {
              // Points a window replays for this candidate: from the checkpoint at or before its left end.
              windowReplay += windowReplayPoints(list[end].leftPointIndex, list[end].rightPointIndex, stride);
            }
          }
          ++end;
        }
        endOf[t] = end;
        if (passing) any = true;
      }
      // sparse: the state of the ray is rebuilt once for the whole group, unless the few windows around its
      // candidates replay fewer points than that rebuild. Both give the same state point for point.
      const bool useWindows = sparse && any && windowsCheaper(windowReplay, needed);
      const bool fullScan = queryOptions.candidateMode == GatherCandidateMode::FullScan;
      const std::size_t fetchBegin = fullScan ? 0U : minPoint;
      const std::size_t fetchEnd = fullScan
          ? cache.rays().at(ray).stepCount
          : needed;
      const std::size_t spanPoints = fetchEnd > fetchBegin ? fetchEnd - fetchBegin : 0U;
      const LosslessRepresentation rep =
          (any && !useWindows)
              ? losslessPlan.select(rays[ray].eventCount, spanPoints)
              : LosslessRepresentation::DenseWindow;
      const bool zeroReflFast = rep == LosslessRepresentation::ZeroReflFast;
      std::shared_ptr<const PreparedRay> state;
      if (any && !useWindows && !zeroReflFast) {
        if (sparse) {
          state = impl_->sparseState(cache, ray, frequencyHz, nullptr, nullptr, needed);
        } else if (rep == LosslessRepresentation::OnDemandEventPrefix) {
          state = impl_->onDemandEventPrefixState(
              query, cache, ray, frequencyHz, fetchEnd, frequencyPrepared.get());
        } else {
          state = impl_->physicalState(
              query, cache, ray, frequencyHz, preparedFrequencyIndex,
              nullptr, nullptr, fetchEnd, frequencyPrepared.get(),
              rep == LosslessRepresentation::ResidentEventPrefix, fetchBegin);
        }
      }
      for (const std::size_t t : members) {
        HatGroupTarget& target = targets[t];
        for (std::size_t c = target.cursor; c < endOf[t]; ++c) {
          const GatherSegmentCandidate& candidate = target.scan->candidates[c];
          swift_ray::core::recordInfluenceSegmentVisit();
          if (!passes(target, candidate)) continue;
          if (useWindows) {
            if (!impl_->sparseWindow(cache, candidate.rayIndex, frequencyHz,
                candidate.leftPointIndex, candidate.rightPointIndex, sparsePrefix))
              continue;
            sparseScratch.setBytes(sizeof(sparsePrefix) + sparsePrefix.state.points.capacity() *
                sizeof(swift_ray::core::RayFrequencyPoint));
            consume(target, candidate, &sparsePrefix, nullptr, false);
          } else {
            consume(target, candidate, state ? state->prefix.get() : nullptr,
                    state ? state->eventPrefix.get() : nullptr, zeroReflFast);
          }
        }
        target.cursor = endOf[t];
        directory.advance(t);
      }
    }
  }

  for (HatGroupTarget& target : targets) {
    if (!target.scan) continue;
    // Cylindrical spreading factor: -1.0 / sqrt(R)
    const double rangeFactor = -1.0 / std::sqrt(target.range);
    target.result = swift_ray::core::scaleLegacy(target.total, rangeFactor);
    swift_ray::core::requireFiniteComplex(target.result, "Gather coherent pressure");
  }
}


double ArrayGatherEngine::evaluateSingleIntensity(
    const FlatFanCache& cache, std::size_t sourceIndex, double range,
    double depth, double frequency, std::size_t) const {
  return evaluateSingleIntensityWithPlan(captureOptions(), cache, sourceIndex, range, depth, frequency, nullptr);
}

double ArrayGatherEngine::evaluateSingleIntensityWithPlan(
    const QueryOptions& query, const FlatFanCache& cache, std::size_t sourceIndex, double range,
    double depth, double frequency, const CandidatePlan* plan,
    std::size_t queryFrequencyCount) const {
  const auto& queryOptions = query.values;
  if (queryOptions.tlMode == TlMode::Coherent)
    throw std::invalid_argument("normalized intensity requires I or S TL mode");
  validateQueryCoordinates(range, depth);
  validateQueryFrequency(frequency);
  requireSparseFrequency(cache, frequency, queryOptions);
  if (queryOptions.tlMode == TlMode::SemiCoherent &&
      (cache.environment().seaSurface().kind() != swift_ray::core::BoundaryKind::Vacuum ||
       !cache.environment().seaSurface().geometry().isFlat()))
    throw std::invalid_argument("Gather S requires a flat pressure-release sea surface");
  if (range == 0.0) return 0.0;
  impl_->ensureCache(cache, query.residentGeneration);
  Impl::QueryAccounting accounting(*impl_, queryOptions.collectDetailedStatistics, queryOptions.collectCacheLockTimings);
  double normalizedIntensity = 0.0;
  static_cast<void>(evaluateInfluenceWithPlan(query, cache, sourceIndex, range, depth,
      frequency, plan, &normalizedIntensity, queryFrequencyCount));
  return normalizedIntensity;
}

// One target of a general gather group: its kernels, workspaces and candidate list.
struct ArrayGatherEngine::InfluenceTarget {
  double range{};
  double depth{};
  const CandidatePlan* plan{};
  CandidateScanResult localScan;
  const CandidateScanResult* scan{};
  std::size_t cursor{};
  std::optional<swift_ray::core::ReceiverGrid> receivers;
  std::optional<swift_ray::core::FrequencyWorkspace> workspace;
  std::optional<swift_ray::core::IntensityWorkspace> intensityWorkspace;
  swift_ray::core::IntensityContributionWeight weight;
  std::optional<swift_ray::core::GeometricGaussianInfluence> gaussian;
  std::optional<swift_ray::core::GeometricHatInfluence> hat;
  std::size_t kernelInputPoints{};
  std::complex<double> result{};
  double intensity{};
};

std::complex<double> ArrayGatherEngine::evaluateInfluenceWithPlan(
    const QueryOptions& query, const FlatFanCache& cache, std::size_t sourceIndex,
    double targetRangeMeters, double targetDepthMeters, double frequencyHz,
    const CandidatePlan* plan, double* normalizedIntensity,
    std::size_t queryFrequencyCount) const {
  std::vector<InfluenceTarget> group(1U);
  group.front().range = targetRangeMeters;
  group.front().depth = targetDepthMeters;
  group.front().plan = plan;
  evaluateInfluenceGroup(query, cache, sourceIndex, frequencyHz, normalizedIntensity != nullptr, group,
                         nullptr, queryFrequencyCount);
  if (normalizedIntensity) {
    *normalizedIntensity = group.front().intensity;
    return {};
  }
  return group.front().result;
}

void ArrayGatherEngine::evaluateInfluenceGroup(
    const QueryOptions& query, const FlatFanCache& cache, std::size_t sourceIndex, double frequencyHz, bool intensity,
    std::vector<InfluenceTarget>& targets, SharedGeometryTables* geometryTables,
    std::size_t queryFrequencyCount) const {
  // The caller holds a QueryAccounting scope. As in evaluateHatGroup, rays are swept once for the whole group
  // and every target accumulates in ascending ray order; a group of one is the single-target query.
  const auto& queryOptions = query.values;
  const bool sparse = queryOptions.projectionMode == GatherProjectionMode::Sparse;
  const auto frequencyPrepared = sparse || cache.findFrequencyIndex(frequencyHz)
      ? nullptr : cache.prepareRayFrequency(frequencyHz);
  const auto& fan = cache.sourceRange(sourceIndex);
  const auto& beam = cache.beamConfiguration();
  const bool isFiltered = queryOptions.candidateMode == GatherCandidateMode::Filtered;
  const bool losslessPrepared =
      isFiltered && !sparse && frequencyPrepared && frequencyPrepared->lossless;
  const LosslessRepresentationPlan losslessPlan =
      beam.family == swift_ray::core::BeamFamily::CervenyGaussian
          ? LosslessRepresentationPlan{}
          : Impl::planLosslessRepresentation(
                cache, queryFrequencyCount, queryOptions.hotCacheBudgetBytes,
                losslessPrepared, static_cast<bool>(query.observer.callback));
  swift_ray::core::CartesianCervenySettings settings;
  settings.imageCount = beam.imageCount;
  settings.beamWindow = beam.beamWindow;
  settings.independentPoints = true;
  settings.fixedImageNormals = beam.fixedImageNormals;

  std::optional<swift_ray::core::CartesianCervenyInfluence> groupCc;
  std::optional<swift_ray::core::RayCenteredCervenyInfluence> groupRc;
  if (beam.family == swift_ray::core::BeamFamily::CervenyGaussian) {
    if (cartesianCerveny(cache)) {
      groupCc.emplace(cache.environment(),
                      swift_ray::core::ReceiverGrid(std::vector<double>{0.0}, std::vector<double>{1.0}),
                      settings, beam.widthMode);
    } else {
      groupRc.emplace(cache.environment(),
                      swift_ray::core::ReceiverGrid(std::vector<double>{0.0}, std::vector<double>{1.0}),
                      settings, beam.widthMode,
                      intensity ? swift_ray::core::SimulationRunMode::Incoherent
                                : swift_ray::core::SimulationRunMode::Coherent);
    }
  }

  std::size_t scanBytes = 0U;
  std::size_t activeTargets = 0U;
  for (InfluenceTarget& t : targets) {
    t.cursor = 0U;
    t.scan = nullptr;
    t.kernelInputPoints = 0U;
    t.result = {};
    t.intensity = 0.0;
    if (!std::isfinite(t.range) || !std::isfinite(t.depth))
      throw std::invalid_argument("Gather requires finite coordinates and positive frequency");
    if (t.range < 0.0)
      throw std::invalid_argument("Gather requires non-negative target range");
    if (t.range == 0.0) continue;
    ++activeTargets;
    t.receivers.emplace(std::vector<double>{t.depth}, std::vector<double>{t.range});
    t.workspace.emplace(frequencyHz, *t.receivers);
    if (intensity) t.intensityWorkspace.emplace(frequencyHz, *t.receivers);
    if (intensity && queryOptions.tlMode == TlMode::SemiCoherent) {
      const swift_ray::core::GeometrySspEvaluator evaluator(cache.environment().soundSpeedProfile());
      const double targetSoundSpeed = evaluator.evaluate({t.range, t.depth}, 0U).soundSpeed;
      const double targetSourceDepth = t.depth - cache.environment().seaSurface().depth();
      if (targetSourceDepth < 0.0)
        throw std::invalid_argument("Gather S target source must lie at or below the sea surface");
      // Activity is decided by the base-amplitude projection. In particular,
      // Lloyd zeros never mutate cache entries shared with other target queries.
      t.weight = [=](std::size_t, std::size_t, double receiveAngle) {
        // Time reversal changes launch direction by pi. Lloyd's sin^2
        // is invariant to that reversal, so use the geometric center angle.
        const double amplitude = swift_ray::core::semiCoherentLloydMirrorFactor(
            frequencyHz, targetSoundSpeed, targetSourceDepth, receiveAngle);
        return amplitude * amplitude;
      };
    }
    switch (beam.family) {
      case swift_ray::core::BeamFamily::CervenyGaussian:
        break;
      case swift_ray::core::BeamFamily::GeometricGaussian:
        t.gaussian.emplace(*t.receivers, swift_ray::core::SourceGeometry::Point, true); break;
      case swift_ray::core::BeamFamily::GeometricHat:
        t.hat.emplace(*t.receivers, beam.coordinates, swift_ray::core::SourceGeometry::Point, true); break;
      default: throw std::invalid_argument("unsupported Gather kernel");
    }
    if (t.plan) {
      t.scan = &t.plan->scanResult();
    } else {
      t.localScan = impl_->scanCandidates(cache, sourceIndex, t.range, queryOptions.candidateMode, t.depth,
                                          query.residentGeneration, frequencyHz);
      impl_->recordScan(t.localScan);
      t.scan = &t.localScan;
    }
    if (!t.plan || !t.plan->sharedScan)
      scanBytes += t.scan->candidates.capacity() * sizeof(GatherSegmentCandidate);
  }
  swift_ray::core::InfluenceScratchScope workspaceScratch(
      activeTargets * (sizeof(std::complex<double>) + 2 * sizeof(double)));
  swift_ray::core::InfluenceScratchScope candidateScratch(scanBytes);

  const auto neededPoints = [&](const InfluenceTarget& t, std::size_t, std::size_t end) {
    return t.scan->candidates[end - 1U].rightPointIndex + 1U;
  };

  std::vector<std::size_t> rightIndices;

  const auto kernelPointers = [&](const InfluenceTarget&) {
    return std::pair{groupCc ? &*groupCc : nullptr, groupRc ? &*groupRc : nullptr};
  };

  // Geometric Gaussian, one receiver per target (C, and I/S through the kernel's intensity branch): the kernel walks
  // the whole ray for every target and does the per-segment set-up before it tests the receiver range. The segments
  // that can contribute are exactly the candidates, so they are evaluated one by one with the kernel's own
  // expressions (evaluateGaussianCandidate, shared with the arrival evaluation). What the kernel derives from the walk
  // (the range interval each segment is credited with after skipped micro segments, and the caustic phase
  // accumulated up to it) depends on the geometry only, so it is built once per ray for the whole group
  // (GaussianRayTable) and shared by all targets; the frequency enters only through the per-candidate window, width,
  // activity and physics.
  const auto candidateGaussian = [&](const InfluenceTarget& t) { return static_cast<bool>(t.gaussian); };
  const bool losslessColumn = FlatFanCache::waterColumnLossless(cache.environment());
  const bool b32 = swift_ray::core::binary32Accumulation();
  const auto dispatchLosslessB32 = [&]<typename Fn>(Fn&& fn) {
    if (losslessColumn) {
      if (b32) {
        fn.template operator()<true, true>();
      } else {
        fn.template operator()<true, false>();
      }
    } else {
      if (b32) {
        fn.template operator()<false, true>();
      } else {
        fn.template operator()<false, false>();
      }
    }
  };

  // The finite checks and the intensity branch (attenuated power, optional S weight, workspace add) of the hat kernels;
  // the ray-centred and the Cartesian hat consumers share them.
  const auto addHatIntensity = [&]<bool Lossless, bool Binary32>(
      InfluenceTarget& t, double hatWeight, double amplitudeConstant,
      const std::complex<double>& delay, double angularFrequency,
      double interpolationWeight, std::size_t leftIndex, std::size_t rightIndex,
      const swift_ray::core::Vec2& leftSlowness, const swift_ray::core::Vec2& rightSlowness) {
    const double attenuatedConstant = Lossless
        ? amplitudeConstant
        : amplitudeConstant * std::exp((angularFrequency * delay).imag());
    const double power = attenuatedConstant * attenuatedConstant;
    double intensityIncrement = power * hatWeight;
    if (t.weight) {
      const auto slowness = leftSlowness + interpolationWeight * (rightSlowness - leftSlowness);
      intensityIncrement = swift_ray::core::applyIntensityContributionWeight(intensityIncrement, &t.weight,
          leftIndex, rightIndex, std::atan2(slowness.depth, slowness.range));
    }
    if (!std::isfinite(intensityIncrement) || intensityIncrement < 0.0) [[unlikely]]
      throw swift_ray::core::ValidationError(
          "geometric hat intensity increment must be finite and non-negative");
    t.intensityWorkspace->addFixed<Binary32>(0U, 0U, intensityIncrement);
  };
  // Applies the candidates [begin, end) of one ray of target t. With a prepared prefix, `limit` is the number of
  // points the kernel would use (through the first inactive one). Without one (sparse windows) the physics of each
  // candidate comes from a window reconstructed around its two points; a candidate is used exactly when its left
  // point is active, because activity never returns once lost, so the first inactive point is at or after the
  // right point iff the left point is still active.
  swift_ray::core::ProjectionPrefix sparseWindowPrefix;
  const auto consumeGaussian = [&](InfluenceTarget& t, std::span<const GatherSegmentCandidate> candidates,
                                   std::size_t needed, const PreparedRay* prepared, const GaussianRayTable& table,
                                   std::size_t limit, std::size_t rayIndex, bool zeroReflFast) {
    if (candidates.empty()) return;
    t.kernelInputPoints += needed;
    const FlatRayInfo& ray = cache.rays().at(rayIndex);
    const FlatRayStep* points = cache.stepsPool().data() + ray.stepOffset;
    const swift_ray::core::ProjectionPrefix* full = prepared ? prepared->prefix.get() : nullptr;
    const swift_ray::core::LosslessEventPrefix* eventPrefix = prepared ? prepared->eventPrefix.get() : nullptr;
    const bool hasWholeState = zeroReflFast || full != nullptr || eventPrefix != nullptr;
    const double frequency = full ? full->state.frequency : frequencyHz;
    const double q0 = points[0].soundSpeed / fan.launchAngleStep;
    const double sourceRatio = std::sqrt(std::abs(std::cos(ray.launchAngle))) / std::sqrt(2.0 * std::numbers::pi);
    const double angularFrequency = 2.0 * std::numbers::pi * frequency;
    const double receiverRange = t.receivers->ranges().front();
    const double receiverDepth = t.receivers->depthAt(0U, 0U);
    const RayQ1 q1(cache, ray);
    std::size_t evCursor = 0U;
    dispatchLosslessB32([&]<bool Lossless, bool Binary32>() {
      for (const GatherSegmentCandidate& candidate : candidates) {
        const std::size_t rightIndex = candidate.rightPointIndex;
        if (rightIndex == 0U || (hasWholeState && rightIndex >= limit)) continue;
        if (!table.covers(rightIndex, receiverRange)) continue;
        const std::size_t leftIndex = rightIndex - 1U;
        FrequencyPointData physicsLeft;
        FrequencyPointData physicsRight;
        if (zeroReflFast) {
          physicsLeft = zeroReflectionPointData(points, leftIndex);
          physicsRight = zeroReflectionPointData(points, rightIndex);
        } else if (eventPrefix != nullptr) {
          const std::size_t leftBounces = eventBounceCountAt(*eventPrefix, leftIndex, evCursor);
          physicsLeft = eventFrequencyPointData(points, ray, *eventPrefix, leftIndex, leftBounces);
          if (!physicsLeft.active) continue;
          const std::size_t rightBounces =
              leftBounces + (evCursor < eventPrefix->events.size() &&
                             eventPrefix->events[evCursor].reflectedPointIndex == rightIndex
                                 ? 1U
                                 : 0U);
          physicsRight = eventFrequencyPointData(points, ray, *eventPrefix, rightIndex, rightBounces);
        } else {
          if (!full && !impl_->sparseWindow(cache, rayIndex, frequencyHz, leftIndex, rightIndex, sparseWindowPrefix))
            continue;
          const swift_ray::core::ProjectionPrefix* prefix = full ? full : &sparseWindowPrefix;
          physicsLeft = frequencyPointData(cache, ray, rayIndex, leftIndex, std::nullopt, prefix);
          if (!full && !physicsLeft.active) continue;
          physicsRight = frequencyPointData(cache, ray, rayIndex, rightIndex, std::nullopt, prefix);
        }
        GaussianCandidate g;
        if (!evaluateGaussianCandidate(points[leftIndex], points[rightIndex], q1[leftIndex], q1[rightIndex], q0, frequency, sourceRatio, table.phase[rightIndex],
                physicsLeft, physicsRight, receiverRange, receiverDepth, g))
          continue;
        if (intensity) {
          const double delayTerm = Lossless ? g.delay.real() : g.delay.real() + g.delay.imag();
          if (!std::isfinite(g.q + g.geometricSigma + g.nearFieldSigma +
                             g.wavelengthSigma + g.sigma + g.gaussianWeight +
                             g.amplitudeConstant + g.phaseAtReceiver +
                             delayTerm)) [[unlikely]] {
            validateGatherGaussianIntensityInputs(
                g.q, g.geometricSigma, g.nearFieldSigma, g.wavelengthSigma,
                g.sigma, g.gaussianWeight, g.amplitudeConstant,
                g.phaseAtReceiver, g.delay, Lossless);
          }
          swift_ray::core::recordInfluenceSegmentVisit();
          const double attenuatedConstant = Lossless
              ? g.amplitudeConstant
              : g.amplitudeConstant * std::exp((angularFrequency * g.delay).imag());
          const double power = attenuatedConstant * attenuatedConstant;
          double intensityIncrement = std::sqrt(2.0 * std::numbers::pi) * power * g.gaussianWeight;
          if (t.weight) {
            const auto slowness = points[leftIndex].slowness +
                g.interpolationWeight * (points[rightIndex].slowness - points[leftIndex].slowness);
            intensityIncrement = swift_ray::core::applyIntensityContributionWeight(intensityIncrement, &t.weight,
                leftIndex, rightIndex, std::atan2(slowness.depth, slowness.range));
          }
          if (!std::isfinite(intensityIncrement) || intensityIncrement < 0.0) [[unlikely]]
            throw swift_ray::core::ValidationError(
                "geometric Gaussian intensity increment must be finite and non-negative");
          t.intensityWorkspace->addFixed<Binary32>(0U, 0U, intensityIncrement);
          continue;
        }
        std::complex<double> increment;
        if constexpr (Lossless) {
          const double realPhase = angularFrequency * g.delay.real() - g.phaseAtReceiver;
          increment = g.amplitude * swift_ray::core::negativeImaginaryExponentialLossless(realPhase);
        } else {
          const std::complex<double> phaseArgument = angularFrequency * g.delay - g.phaseAtReceiver;
          increment = g.amplitude * swift_ray::core::negativeImaginaryExponentialGeometric(phaseArgument);
        }
        std::complex<double>& cell = t.workspace->at(0U, 0U);
        cell = swift_ray::core::accumulateLegacyFixed<Binary32>(cell, increment);
        if (!swift_ray::core::isUpdatedPressureFiniteFast<Binary32>(cell)) [[unlikely]]
          throw swift_ray::core::ValidationError("geometric Gaussian accumulated pressure must be finite");
      }
    });
  };

  // Geometric hat in Cartesian coordinates, normalized intensity (I/S) at one receiver per target. Coherent pressure
  // has its own sweep (evaluateHatGroup). As for the Gaussian, only the candidates can contribute, and each is
  // evaluated with the kernel's expressions (evaluateHatCandidate, shared with C and the arrival evaluation).
  const auto candidateHatCartesian = [&](const InfluenceTarget& t) {
    return intensity && t.hat && beam.coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian;
  };
  const auto consumeHatCartesian = [&](InfluenceTarget& t, std::size_t begin, std::size_t end, std::size_t needed,
                                       const PreparedRay* prepared, std::size_t rayIndex, bool zeroReflFast) {
    const auto& list = t.scan->candidates;
    t.kernelInputPoints += needed;
    const FlatRayInfo& ray = cache.rays().at(rayIndex);
    const FlatRayStep* points = cache.stepsPool().data() + ray.stepOffset;
    const swift_ray::core::ProjectionPrefix* full = prepared ? prepared->prefix.get() : nullptr;
    const swift_ray::core::LosslessEventPrefix* eventPrefix = prepared ? prepared->eventPrefix.get() : nullptr;
    swift_ray::core::InfluenceScratchScope windowScratch(0U);
    const double frequency = full ? full->state.frequency : frequencyHz;
    const double q0 = points[0].soundSpeed / fan.launchAngleStep;
    swift_ray::core::requireFinite(q0, "geometric hat q0");
    const double angularFrequency = 2.0 * std::numbers::pi * frequency;
    const double receiverRange = t.receivers->ranges().front();
    const double receiverDepth = t.receivers->depths().front();
    const RayQ1 q1(cache, ray);
    dispatchLosslessB32([&]<bool Lossless, bool Binary32>() {
      for (std::size_t k = begin; k < end; ++k) {
        const GatherSegmentCandidate& candidate = list[k];
        swift_ray::core::recordInfluenceSegmentVisit();
        const FlatRayStep& left = points[candidate.leftPointIndex];
        const FlatRayStep& right = points[candidate.rightPointIndex];
        // FullScan enumerates every segment; the half-open rule makes it an independent reference for the filter.
        if (!hatSegmentContains(cache, rayIndex, candidate.leftPointIndex, receiverRange)) continue;
        FrequencyPointData physicsLeft;
        FrequencyPointData physicsRight;
        if (zeroReflFast) {
          physicsLeft = zeroReflectionPointData(points, candidate.leftPointIndex);
          physicsRight = zeroReflectionPointData(points, candidate.rightPointIndex);
        } else if (eventPrefix != nullptr) {
          physicsLeft = eventFrequencyPointData(
              points, ray, *eventPrefix, candidate.leftPointIndex,
              hatPointBounceCount(cache, ray, candidate.leftPointIndex));
          if (!physicsLeft.active) continue;
          physicsRight = eventFrequencyPointData(
              points, ray, *eventPrefix, candidate.rightPointIndex,
              hatPointBounceCount(cache, ray, candidate.rightPointIndex));
        } else {
          if (!full) {
            if (!impl_->sparseWindow(cache, rayIndex, frequencyHz, candidate.leftPointIndex, candidate.rightPointIndex, sparseWindowPrefix))
              continue;
            windowScratch.setBytes(sizeof(sparseWindowPrefix) + sparseWindowPrefix.state.points.capacity() *
                sizeof(swift_ray::core::RayFrequencyPoint));
          }
          const swift_ray::core::ProjectionPrefix* prefix = full ? full : &sparseWindowPrefix;
          physicsLeft = frequencyPointData(cache, ray, rayIndex, candidate.leftPointIndex,
                                           std::nullopt, prefix);
          if (!physicsLeft.active) continue;
          physicsRight = frequencyPointData(cache, ray, rayIndex, candidate.rightPointIndex,
                                            std::nullopt, prefix);
        }
        const auto& leftMetadata = cache.geometricMetadata().at(ray.stepOffset + candidate.leftPointIndex);
        HatCandidate hat;
        if (!evaluateHatCandidate(left, right, q1[candidate.leftPointIndex], q1[candidate.rightPointIndex], q0,
                ray.launchAngle, leftMetadata.causticPhase, physicsLeft, physicsRight, receiverRange, receiverDepth, hat))
          continue;
        swift_ray::core::recordInfluenceReceiverVisit();
        const double delayTerm = Lossless ? hat.delay.real() : hat.delay.real() + hat.delay.imag();
        if (!std::isfinite(hat.q + hat.hatWeight + hat.amplitudeConstant +
                           hat.phaseAtReceiver + delayTerm)) [[unlikely]] {
          validateGatherHatInputs(hat.q, hat.hatWeight, hat.amplitudeConstant,
                                  hat.phaseAtReceiver, hat.delay, Lossless);
        }
        addHatIntensity.template operator()<Lossless, Binary32>(
            t, hat.hatWeight, hat.amplitudeConstant, hat.delay, angularFrequency,
            hat.interpolationWeight, candidate.leftPointIndex,
            candidate.rightPointIndex, left.slowness, right.slowness);
      }
    });
  };

  // Geometric hat in ray-centred coordinates, coherent pressure at one receiver per target. The kernel walks the
  // whole active ray for every target, building the normals, scaled amplitudes and caustic phases of all its points
  // first, although only the steps where the projected range crosses the target range contribute. Those are
  // exactly the candidates (the scan uses the kernel's own projection expressions, and a candidate is a superset
  // of the crossings), so each candidate is decided and evaluated with the kernel's expressions: the crossing test
  // against the previous point the kernel compares with (the nearest earlier point with a usable normal, else the
  // source point), then the hat weight, delay, caustic phase and physics. The caustic phase of every step depends
  // on the geometry only and is built once per ray for the whole group.
  const auto candidateHatRayCentered = [&](const InfluenceTarget& t) {
    return t.hat && beam.coordinates == swift_ray::core::CervenyCoordinateSystem::RayCentered;
  };
  std::vector<double> localHatCausticPhase;
  std::span<const double> hatCausticPhase;
  std::shared_ptr<const GaussianRayTable> sharedHatTable;
  const auto buildHatCausticPhase = [&](const swift_ray::core::RayGeometryView& path,
                                        std::size_t count, std::size_t ray) {
    if (geometryTables) {
      sharedHatTable = geometryTables->get(ray, count, false, false);
      hatCausticPhase = sharedHatTable->phase;
      return;
    }
    localHatCausticPhase.assign(count, 0.0);
    for (std::size_t index = 1U; index < count; ++index) {
      localHatCausticPhase[index] = localHatCausticPhase[index - 1U];
      if (crosses(path.points[index - 1U].dynamicQ[0U], path.points[index].dynamicQ[0U]))
        localHatCausticPhase[index] += std::numbers::pi / 2.0;
    }
    hatCausticPhase = localHatCausticPhase;
  };
  const auto consumeHatRayCentered = [&](InfluenceTarget& t, std::size_t begin, std::size_t end, std::size_t needed,
                                         const PreparedRay* prepared, const swift_ray::core::RayGeometryView& path,
                                         std::size_t limit, bool zeroReflFast) {
    if (begin >= end) return;
    const auto& list = t.scan->candidates;
    t.kernelInputPoints += needed;
    const swift_ray::core::ProjectionPrefix* full = prepared ? prepared->prefix.get() : nullptr;
    const swift_ray::core::LosslessEventPrefix* eventPrefix = prepared ? prepared->eventPrefix.get() : nullptr;
    const bool hasWholeState = zeroReflFast || full != nullptr || eventPrefix != nullptr;
    swift_ray::core::InfluenceScratchScope windowScratch(0U);
    const double frequency = full ? full->state.frequency : frequencyHz;
    const double angularFrequency = 2.0 * std::numbers::pi * frequency;
    const double q0 = path.points.front().soundSpeed / fan.launchAngleStep;
    const double sourceRatio = std::sqrt(std::abs(std::cos(path.launchAngle)));
    swift_ray::core::requireFinite(q0, "geometric hat q0");
    swift_ray::core::requireFinite(sourceRatio, "geometric hat source ratio");
    const double receiverRange = t.receivers->ranges().front();
    const double receiverDepth = t.receivers->depths().front();
    const std::size_t rayIdx = list[begin].rayIndex;
    const FlatRayInfo& rayInfo = cache.rays()[rayIdx];
    const FlatRayStep* rayPoints = cache.stepsPool().data() + rayInfo.stepOffset;
    std::size_t evCursor = 0U;
    dispatchLosslessB32([&]<bool Lossless, bool Binary32>() {
      for (std::size_t k = begin; k < end; ++k) {
        const std::size_t right = list[k].rightPointIndex;
        if (right == 0U || (hasWholeState && right >= limit)) continue;
        RayCentredHatCrossing crossing;
        if (!rayCentredHatCrossing(path, right, receiverRange, receiverDepth, q0, crossing)) continue;
        FrequencyPointData left;
        FrequencyPointData rightPoint;
        if (zeroReflFast) {
          left = zeroReflectionPointData(rayPoints, right - 1U);
          rightPoint = zeroReflectionPointData(rayPoints, right);
        } else if (eventPrefix != nullptr) {
          const std::size_t leftBounces = eventBounceCountAt(*eventPrefix, right - 1U, evCursor);
          left = eventFrequencyPointData(rayPoints, rayInfo, *eventPrefix, right - 1U, leftBounces);
          if (!left.active) continue;
          const std::size_t rightBounces =
              leftBounces + (evCursor < eventPrefix->events.size() &&
                             eventPrefix->events[evCursor].reflectedPointIndex == right
                                 ? 1U
                                 : 0U);
          rightPoint = eventFrequencyPointData(rayPoints, rayInfo, *eventPrefix, right, rightBounces);
        } else {
          const swift_ray::core::ProjectionPrefix* prefix = full;
          if (!full) {
            if (!impl_->sparseWindow(cache, rayIdx, frequencyHz, right - 1U, right, sparseWindowPrefix))
              continue;
            windowScratch.setBytes(sizeof(sparseWindowPrefix) + sparseWindowPrefix.state.points.capacity() *
                sizeof(swift_ray::core::RayFrequencyPoint));
            prefix = &sparseWindowPrefix;
          }
          left = frequencyPointData(cache, rayInfo, rayIdx, right - 1U, std::nullopt, prefix);
          if (!full && !left.active) continue;
          rightPoint = frequencyPointData(cache, rayInfo, rayIdx, right, std::nullopt, prefix);
        }
        const RayCentredHatEvaluation hat = rayCentredHatPhysics(path, right, crossing, sourceRatio,
                                                                 hatCausticPhase[right - 1U], left, rightPoint);
        if (intensity) {
          addHatIntensity.template operator()<Lossless, Binary32>(
              t, hat.hatWeight, hat.amplitudeConstant, hat.delay,
              angularFrequency, crossing.interpolationWeight, right - 1U, right,
              path.points[right - 1U].slowness, path.points[right].slowness);
          continue;
        }
        const double amplitude = hat.amplitudeConstant * hat.hatWeight;
        std::complex<double> pressureIncrement;
        if constexpr (Lossless) {
          const double realPhase = angularFrequency * hat.delay.real() - hat.phaseAtReceiver;
          pressureIncrement = amplitude * swift_ray::core::negativeImaginaryExponentialLossless(realPhase);
        } else {
          const std::complex<double> phaseArgument = angularFrequency * hat.delay - hat.phaseAtReceiver;
          pressureIncrement = amplitude * swift_ray::core::negativeImaginaryExponentialGeometric(phaseArgument);
        }
        std::complex<double>& cell = t.workspace->at(0U, 0U);
        const std::complex<double> updated =
            swift_ray::core::accumulateLegacyFixed<Binary32>(cell, pressureIncrement);
        if (!std::isfinite(pressureIncrement.real() + pressureIncrement.imag()) ||
            !swift_ray::core::isUpdatedPressureFiniteFast<Binary32>(updated)) [[unlikely]] {
          validateGatherHatPressure(pressureIncrement, updated);
        }
        cell = updated;
      }
    });
  };

  std::vector<std::size_t> endOf(targets.size());
  std::vector<std::size_t> order, needKey, members;
  std::vector<GatherSegmentCandidate> freqFilteredGaussian;
  std::vector<std::pair<std::size_t, std::size_t>> freqFilteredRanges(targets.size());
  CandidateRayDirectory directory(targets);
  order.reserve(targets.size());
  GaussianRayTable localGaussianTable;   // rebuilt for every ray that has Gaussian candidates, keeping its capacity
  swift_ray::core::CervenyPointScratch cervenyPointScratch;
  swift_ray::core::InfluenceScratchScope cervenyScratchUsage(0U);
  for (;;) {
    const auto ray = directory.next(members, endOf);
    if (ray == std::numeric_limits<std::size_t>::max()) break;
    std::size_t needed = 0U;
    const InfluenceTarget* owner = &targets[members.front()];
    for (const std::size_t k : members)
      needed = std::max(needed, neededPoints(targets[k], targets[k].cursor, endOf[k]));
    // The prepared beam data does not depend on the receiver, so any target's kernel prepares it for all.
    const auto [cc, rc] = kernelPointers(*owner);
    // The targets are independent of each other, so the longest request goes first: its check covers the
    // shorter ones that follow.
    order.assign(members.begin(), members.end());
    // Only the Gaussian and hat kernels check the ray's inputs point by point; the Cerveny kernels read a prepared state.
    if (beam.family != swift_ray::core::BeamFamily::CervenyGaussian) {
      needKey.assign(targets.size(), 0U);
      for (const std::size_t k : order) needKey[k] = neededPoints(targets[k], targets[k].cursor, endOf[k]);
      std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return needKey[a] > needKey[b]; });
    }
    bool candidateGaussianKernel = false, candidateHatKernel = false, kernelFree = true;
    for (const std::size_t k : order) {
      candidateGaussianKernel = candidateGaussianKernel || candidateGaussian(targets[k]);
      candidateHatKernel = candidateHatKernel || candidateHatRayCentered(targets[k]);
      kernelFree = kernelFree && (candidateGaussian(targets[k]) ||
                                  candidateHatCartesian(targets[k]) ||
                                  candidateHatRayCentered(targets[k]));
    }
    // Secondary per-frequency upper-bound filter when consuming a shared broadband plan
    // prescreened at a strictly lower frequency than this query.
    const auto needsSecondaryGaussianFilter = [&](const InfluenceTarget& t) {
      return candidateGaussian(t) && t.plan != nullptr &&
          (!t.plan->prescreenedMinFrequencyHz || frequencyHz > *t.plan->prescreenedMinFrequencyHz);
    };
    const bool secondaryGaussianFilter =
        candidateGaussianKernel && queryOptions.candidateMode == GatherCandidateMode::Filtered &&
        std::any_of(order.begin(), order.end(), [&](std::size_t k) {
          return needsSecondaryGaussianFilter(targets[k]);
        });
    if (secondaryGaussianFilter) {
      freqFilteredGaussian.clear();
      const FlatRayInfo& rayInfo = cache.rays().at(ray);
      const FlatRayStep* points = cache.stepsPool().data() + rayInfo.stepOffset;
      const double q0 = points[0].soundSpeed / fan.launchAngleStep;
      const RayQ1 q1(cache, rayInfo);
      std::size_t tightenedNeeded = 0U;
      for (const std::size_t k : order) {
        const InfluenceTarget& t = targets[k];
        const std::size_t startIdx = freqFilteredGaussian.size();
        const auto& list = t.scan->candidates;
        if (needsSecondaryGaussianFilter(t)) {
          if (t.plan->gaussianEnvelopes.size() == list.size()) {
            const auto& envs = t.plan->gaussianEnvelopes;
            for (std::size_t c = t.cursor; c < endOf[k]; ++c) {
              const GatherSegmentCandidate& cand = list[c];
              const std::size_t rightIdx = cand.rightPointIndex;
              if (rightIdx == 0U) continue;
              if (gaussianEnvelopeRejectsAtFrequency(envs[c], frequencyHz)) continue;
              freqFilteredGaussian.push_back(cand);
              tightenedNeeded = std::max(tightenedNeeded, rightIdx + 1U);
            }
          } else {
            const double r = t.receivers->ranges().front();
            const double z = t.receivers->depthAt(0U, 0U);
            for (std::size_t c = t.cursor; c < endOf[k]; ++c) {
              const GatherSegmentCandidate& cand = list[c];
              const std::size_t rightIdx = cand.rightPointIndex;
              if (rightIdx == 0U) continue;
              if (gaussianNormalExceedsUpperBound(points[rightIdx - 1U], points[rightIdx],
                      q1[rightIdx - 1U], q1[rightIdx], q0, r, z, frequencyHz))
                continue;
              freqFilteredGaussian.push_back(cand);
              tightenedNeeded = std::max(tightenedNeeded, rightIdx + 1U);
            }
          }
          freqFilteredRanges[k] = {startIdx, freqFilteredGaussian.size()};
        } else {
          tightenedNeeded = std::max(tightenedNeeded, neededPoints(t, t.cursor, endOf[k]));
          freqFilteredRanges[k] = {0U, 0U};
        }
      }
      needed = tightenedNeeded;
      if (needed == 0U) {
        for (const std::size_t k : order) {
          targets[k].cursor = endOf[k];
          directory.advance(k);
        }
        continue;
      }
    }
    const bool allEventPrefixCapable =
        !groupCc && !groupRc &&
        std::all_of(order.begin(), order.end(), [&](std::size_t k) {
          return candidateGaussian(targets[k]) ||
                 candidateHatCartesian(targets[k]) ||
                 candidateHatRayCentered(targets[k]);
        });

    swift_ray::core::RayGeometryView candidatePath = cache.projectionView(ray);
    std::shared_ptr<const GaussianRayTable> sharedGaussianTable;
    if (candidateGaussianKernel) {
      if (geometryTables) sharedGaussianTable = geometryTables->get(ray, needed, true, false);
      else fillGaussianRayTable(localGaussianTable, cache, ray, needed, false);
    }
    const auto& gaussianTable = sharedGaussianTable ? *sharedGaussianTable : localGaussianTable;
    // The state of a ray (its prefix, or its reconstruction from the sparse checkpoints) is fetched once for the group.
    // Geometric candidates need only the points around each candidate: in sparse mode they take their physics from
    // small windows instead, unless those windows replay more points than one rebuild of the state (both give the same
    // state point for point).
    bool windows = false;
    if (sparse && kernelFree) {
      const std::size_t stride = std::max<std::size_t>(queryOptions.projectionCheckpointStride, 1U);
      std::size_t replay = 0U;
      for (const std::size_t k : order) {
        const InfluenceTarget& t = targets[k];
        const double range = t.receivers->ranges().front();
        if (candidateGaussian(t)) {
          const auto span = (secondaryGaussianFilter && needsSecondaryGaussianFilter(t))
              ? std::span<const GatherSegmentCandidate>(
                    freqFilteredGaussian.data() + freqFilteredRanges[k].first,
                    freqFilteredRanges[k].second - freqFilteredRanges[k].first)
              : std::span<const GatherSegmentCandidate>(
                    t.scan->candidates.data() + t.cursor, endOf[k] - t.cursor);
          for (const GatherSegmentCandidate& candidate : span) {
            if (candidate.rightPointIndex != 0U && gaussianTable.covers(candidate.rightPointIndex, range))
              replay += windowReplayPoints(candidate.rightPointIndex - 1U, candidate.rightPointIndex, stride);
          }
        } else if (candidateHatCartesian(t)) {
          for (std::size_t c = t.cursor; c < endOf[k]; ++c) {
            const GatherSegmentCandidate& candidate = t.scan->candidates[c];
            if (hatSegmentContains(cache, ray, candidate.leftPointIndex, range))
              replay += windowReplayPoints(candidate.leftPointIndex, candidate.rightPointIndex, stride);
          }
        } else {
          for (std::size_t c = t.cursor; c < endOf[k]; ++c) {
            const std::size_t rightIdx = t.scan->candidates[c].rightPointIndex;
            if (rightIdx != 0U)
              replay += windowReplayPoints(rightIdx - 1U, rightIdx, stride);
          }
        }
      }
      windows = windowsCheaper(replay, needed);
    }
    const bool fastEventOrZero =
        allEventPrefixCapable && !sparse && losslessPlan.eligible &&
        ((cache.rays()[ray].eventCount == 0U && losslessPlan.allowZeroReflFast) ||
         losslessPlan.residentEventPrefixFits || !losslessPlan.checkpointsFit);
    const bool computeWindowBounds =
        !fastEventOrZero &&
        queryOptions.candidateMode == GatherCandidateMode::Filtered &&
        (static_cast<bool>(groupCc) || static_cast<bool>(groupRc) ||
         (!sparse && allEventPrefixCapable));
    std::size_t windowMinPoint = 0U;
    std::size_t windowMaxPoint = needed;
    bool skipRayNoEligibleCerveny = false;
    if (computeWindowBounds) {
      std::size_t minPt = std::numeric_limits<std::size_t>::max();
      std::size_t maxPt = 0U;
      for (const std::size_t k : order) {
        const InfluenceTarget& t = targets[k];
        const double range = t.receivers->ranges().front();
        if (groupCc || groupRc) {
          for (std::size_t c = t.cursor; c < endOf[k]; ++c) {
            const std::size_t rightIdx = t.scan->candidates[c].rightPointIndex;
            if (rightIdx >= 2U) {
              minPt = std::min(minPt, rightIdx - 1U);
              maxPt = std::max(maxPt, rightIdx + 1U);
            }
          }
        } else if (candidateGaussian(t)) {
          const auto span = (secondaryGaussianFilter && needsSecondaryGaussianFilter(t))
              ? std::span<const GatherSegmentCandidate>(
                    freqFilteredGaussian.data() + freqFilteredRanges[k].first,
                    freqFilteredRanges[k].second - freqFilteredRanges[k].first)
              : std::span<const GatherSegmentCandidate>(
                    t.scan->candidates.data() + t.cursor, endOf[k] - t.cursor);
          for (const GatherSegmentCandidate& candidate : span) {
            if (candidate.rightPointIndex != 0U && gaussianTable.covers(candidate.rightPointIndex, range)) {
              minPt = std::min(minPt, candidate.rightPointIndex - 1U);
              maxPt = std::max(maxPt, candidate.rightPointIndex + 1U);
            }
          }
        } else if (candidateHatCartesian(t)) {
          for (std::size_t c = t.cursor; c < endOf[k]; ++c) {
            const GatherSegmentCandidate& candidate = t.scan->candidates[c];
            if (hatSegmentContains(cache, ray, candidate.leftPointIndex, range)) {
              minPt = std::min(minPt, candidate.leftPointIndex);
              maxPt = std::max(maxPt, candidate.rightPointIndex + 1U);
            }
          }
        } else {
          for (std::size_t c = t.cursor; c < endOf[k]; ++c) {
            const std::size_t rightIdx = t.scan->candidates[c].rightPointIndex;
            if (rightIdx != 0U) {
              minPt = std::min(minPt, rightIdx - 1U);
              maxPt = std::max(maxPt, rightIdx + 1U);
            }
          }
        }
      }
      if (maxPt > 0U) {
        windowMinPoint = minPt;
        windowMaxPoint = maxPt;
      } else if (groupCc || groupRc) {
        skipRayNoEligibleCerveny = true;
      } else {
        windowMinPoint = 0U;
        windowMaxPoint = 1U;
      }
    }
    if (skipRayNoEligibleCerveny) {
      for (const std::size_t k : order) {
        targets[k].cursor = endOf[k];
        directory.advance(k);
      }
      continue;
    }
    const std::size_t spanPoints =
        windowMaxPoint > windowMinPoint ? windowMaxPoint - windowMinPoint : 0U;
    const LosslessRepresentation rep =
        (allEventPrefixCapable && !sparse)
            ? losslessPlan.select(cache.rays()[ray].eventCount, spanPoints)
            : LosslessRepresentation::DenseWindow;
    const bool zeroReflFast = rep == LosslessRepresentation::ZeroReflFast;
    const bool useEventPrefix = rep == LosslessRepresentation::ResidentEventPrefix;
    const bool onDemandEventPrefix = rep == LosslessRepresentation::OnDemandEventPrefix;
    const bool useWindowPrefix =
        computeWindowBounds && rep == LosslessRepresentation::DenseWindow;
    const std::shared_ptr<const PreparedRay> prepared = (windows || zeroReflFast) ? nullptr : sparse
        ? impl_->sparseState(cache, ray, frequencyHz, cc, rc,
                             useWindowPrefix ? windowMaxPoint : needed,
                             useWindowPrefix ? windowMinPoint : 0U)
        : onDemandEventPrefix
            ? impl_->onDemandEventPrefixState(
                  query, cache, ray, frequencyHz,
                  computeWindowBounds ? windowMaxPoint : needed,
                  frequencyPrepared.get())
            : impl_->physicalState(query, cache, ray, frequencyHz, std::nullopt, cc, rc,
                                   useWindowPrefix ? windowMaxPoint : needed,
                                   frequencyPrepared.get(), useEventPrefix, windowMinPoint,
                                   /*allowCheckpoints=*/(!groupCc && !groupRc) ||
                                       queryOptions.candidateMode == GatherCandidateMode::Filtered);
    const PreparedRay* const preparedPtr = prepared.get();
    swift_ray::core::InfluenceScratchScope rebuildScratch(
        sparse && kernelFree && prepared ? preparedRayBytes(*prepared) : 0U);
    if (groupCc) {
      if (prepared->prefix->state.points.empty() &&
          prepared->prefix->firstInactivePoint.has_value()) {
        for (const std::size_t k : order) {
          InfluenceTarget& t = targets[k];
          const std::size_t neededHere = neededPoints(t, t.cursor, endOf[k]);
          t.kernelInputPoints += std::max(neededHere, prepared->prefix->preparedPointCount());
          t.cursor = endOf[k];
          directory.advance(k);
        }
        continue;
      }
      swift_ray::core::InfluenceScratchScope sparseScratch(sparse ? preparedRayBytes(*prepared) : 0U);
      const std::size_t activePrefixPointCount = prepared->prefix->influencePointCount();
      const std::size_t effectivePoints = std::max(needed, prepared->prefix->preparedPointCount());
      auto rayPath = cache.projectionView(ray);
      rayPath.points = rayPath.points.prefix(effectivePoints);
      groupCc->validatePreparedRay(rayPath, prepared->prefix->state,
                                   prepared->prefix->pointOffset, activePrefixPointCount,
                                   prepared->epsilon, *prepared->cartesian);
      std::shared_ptr<const swift_ray::core::CartesianCervenyRayGeometry> sharedCervenyGeom;
      const std::size_t geomBegin = useWindowPrefix ? windowMinPoint : 0U;
      const std::size_t geomEnd =
          std::min(useWindowPrefix ? windowMaxPoint : needed, activePrefixPointCount);
      if (geometryTables != nullptr && geomBegin < geomEnd) {
        sharedCervenyGeom = geometryTables->getCerveny(ray, geomBegin, geomEnd);
      }
      const double ratio = std::sqrt(std::abs(std::cos(rayPath.launchAngle)));
      const double epsilonMagnitude = std::abs(prepared->epsilon);
      const double angularFrequency = 2.0 * std::numbers::pi * frequencyHz;
      const double radiusMax = 30.0 * rayPath.points.front().soundSpeed / frequencyHz;
      swift_ray::core::CervenyPointScratch* const ccScratchPtr =
          prepared->cartesian->kmahOnly ? &cervenyPointScratch : nullptr;
      if (ccScratchPtr != nullptr) {
        ccScratchPtr->beginRay(activePrefixPointCount);
        cervenyScratchUsage.setBytes(ccScratchPtr->bytes());
      }
      for (const std::size_t k : order) {
        InfluenceTarget& t = targets[k];
        const std::size_t neededHere = neededPoints(t, t.cursor, endOf[k]);
        t.kernelInputPoints += std::max(neededHere, prepared->prefix->preparedPointCount());
        rightIndices.clear();
        if (isFiltered) {
          const auto& list = t.scan->candidates;
          rightIndices.reserve(endOf[k] - t.cursor);
          for (std::size_t c = t.cursor; c < endOf[k]; ++c) {
            rightIndices.push_back(list[c].rightPointIndex);
          }
        }
        swift_ray::core::InfluenceScratchScope selectionScratch(
            rightIndices.capacity() * sizeof(std::size_t));
        const auto selected = isFiltered
            ? std::optional<std::span<const std::size_t>>(rightIndices)
            : std::nullopt;
        const auto* intensityWeight = t.weight ? &t.weight : nullptr;
        std::complex<double>* pCell = intensity ? nullptr : &t.workspace->at(0U, 0U);
        swift_ray::core::IntensityWorkspace* iWs = intensity ? &*t.intensityWorkspace : nullptr;
        groupCc->accumulatePreparedPoint(
            pCell, iWs, t.range, t.depth, rayPath, prepared->prefix->state,
            prepared->prefix->pointOffset, activePrefixPointCount, prepared->epsilon,
            ratio, epsilonMagnitude, angularFrequency, radiusMax, *prepared->cartesian,
            sharedCervenyGeom.get(), selected, intensityWeight, ccScratchPtr);
        t.cursor = endOf[k];
        directory.advance(k);
      }
      continue;
    }
    if (groupRc) {
      if (prepared->prefix->state.points.empty() &&
          prepared->prefix->firstInactivePoint.has_value()) {
        for (const std::size_t k : order) {
          InfluenceTarget& t = targets[k];
          const std::size_t neededHere = neededPoints(t, t.cursor, endOf[k]);
          t.kernelInputPoints += std::max(neededHere, prepared->prefix->preparedPointCount());
          t.cursor = endOf[k];
          directory.advance(k);
        }
        continue;
      }
      swift_ray::core::InfluenceScratchScope sparseScratch(sparse ? preparedRayBytes(*prepared) : 0U);
      const std::size_t rayStepCount = cache.rays()[ray].stepCount;
      const std::size_t activePrefixPointCount = prepared->prefix->influencePointCount();
      const bool rcNeedsTotalActive =
          isFiltered && !settings.fixedImageNormals && settings.imageCount >= 3U;
      std::size_t totalActivePointCount = activePrefixPointCount;
      if (rcNeedsTotalActive) {
        if (prepared->prefix->firstInactivePoint.has_value()) {
          totalActivePointCount = std::min(rayStepCount, *prepared->prefix->firstInactivePoint + 1U);
        } else if (activePrefixPointCount >= rayStepCount) {
          totalActivePointCount = rayStepCount;
        } else if (sparse) {
          const std::size_t fi = cache.sparseRayFirstInactivePoint(ray, frequencyHz);
          totalActivePointCount = fi < rayStepCount ? fi + 1U : rayStepCount;
        } else {
          totalActivePointCount = impl_->resolveTotalActivePointCount(
              query, cache, ray, frequencyHz, *prepared->prefix, frequencyPrepared.get());
        }
      }
      const std::size_t geomPoints = std::max(activePrefixPointCount, totalActivePointCount);
      auto rayPath = cache.projectionView(ray);
      rayPath.points = rayPath.points.prefix(std::max(needed, geomPoints));
      std::shared_ptr<const swift_ray::core::RayCenteredCervenyRayGeometry> sharedRcGeom;
      swift_ray::core::RayCenteredCervenyRayGeometry localRcGeom;
      const swift_ray::core::RayCenteredCervenyRayGeometry* rcGeomPtr = nullptr;
      if (geometryTables != nullptr) {
        sharedRcGeom = geometryTables->getRcCerveny(ray, geomPoints);
        rcGeomPtr = sharedRcGeom.get();
      } else {
        swift_ray::core::RayCenteredCervenyInfluence::computeRayGeometry(
            rayPath, geomPoints, localRcGeom);
        rcGeomPtr = &localRcGeom;
      }
      groupRc->validatePreparedRay(rayPath, prepared->prefix->state,
                                   prepared->prefix->pointOffset, activePrefixPointCount,
                                   prepared->epsilon, *prepared->centered, rcGeomPtr);
      const double ratio = std::sqrt(std::abs(std::cos(rayPath.launchAngle)));
      const double epsilonMagnitude = std::abs(prepared->epsilon);
      const double angularFrequency = 2.0 * std::numbers::pi * frequencyHz;
      const double radiusMax = 30.0 * rayPath.points.front().soundSpeed / frequencyHz;
      swift_ray::core::CervenyPointScratch* const rcScratchPtr =
          prepared->centered->kmahOnly ? &cervenyPointScratch : nullptr;
      if (rcScratchPtr != nullptr) {
        rcScratchPtr->beginRay(activePrefixPointCount);
        cervenyScratchUsage.setBytes(rcScratchPtr->bytes());
      }
      for (const std::size_t k : order) {
        InfluenceTarget& t = targets[k];
        const std::size_t neededHere = neededPoints(t, t.cursor, endOf[k]);
        t.kernelInputPoints += std::max(neededHere, prepared->prefix->preparedPointCount());
        rightIndices.clear();
        if (isFiltered) {
          const auto& list = t.scan->candidates;
          rightIndices.reserve(endOf[k] - t.cursor);
          for (std::size_t c = t.cursor; c < endOf[k]; ++c) {
            rightIndices.push_back(list[c].rightPointIndex);
          }
        }
        swift_ray::core::InfluenceScratchScope selectionScratch(
            rightIndices.capacity() * sizeof(std::size_t));
        const auto selected = isFiltered
            ? std::optional<std::span<const std::size_t>>(rightIndices)
            : std::nullopt;
        const auto* intensityWeight = t.weight ? &t.weight : nullptr;
        std::complex<double>* pCell = intensity ? nullptr : &t.workspace->at(0U, 0U);
        swift_ray::core::IntensityWorkspace* iWs = intensity ? &*t.intensityWorkspace : nullptr;
        groupRc->accumulatePreparedPoint(
            pCell, iWs, t.range, t.depth, rayPath, prepared->prefix->state,
            prepared->prefix->pointOffset, activePrefixPointCount, totalActivePointCount,
            prepared->epsilon, ratio, epsilonMagnitude, angularFrequency, radiusMax,
            *prepared->centered, rcGeomPtr, selected, intensityWeight, rcScratchPtr);
        t.cursor = endOf[k];
        directory.advance(k);
      }
      continue;
    }
    // The kernels check the ray's state and geometry point by point; the same ray is applied to every target of
    // the group, so that check is made once.
    swift_ray::core::ValidationMemoScope validated;
    std::size_t candidateLimit = needed;   // the points the kernels would use: through the first inactive one
    if (candidateGaussianKernel || candidateHatKernel) {
      candidatePath.points = candidatePath.points.prefix(needed);
      if (preparedPtr) {
        candidateLimit = preparedPtr->eventPrefix
            ? std::min(needed, preparedPtr->eventPrefix->influencePointCount())
            : std::min(needed, preparedPtr->prefix->influencePointCount());
      }
      if (candidateHatKernel) buildHatCausticPhase(candidatePath, needed, ray);
    }
    for (const std::size_t k : order) {
      InfluenceTarget& t = targets[k];
      if (candidateGaussian(t)) {
        const auto span = (secondaryGaussianFilter && needsSecondaryGaussianFilter(t))
            ? std::span<const GatherSegmentCandidate>(
                  freqFilteredGaussian.data() + freqFilteredRanges[k].first,
                  freqFilteredRanges[k].second - freqFilteredRanges[k].first)
            : std::span<const GatherSegmentCandidate>(
                  t.scan->candidates.data() + t.cursor, endOf[k] - t.cursor);
        const std::size_t neededHere = span.empty() ? 0U : span.back().rightPointIndex + 1U;
        consumeGaussian(t, span, neededHere, preparedPtr, gaussianTable, candidateLimit, ray, zeroReflFast);
      } else {
        const std::size_t neededHere = neededPoints(t, t.cursor, endOf[k]);
        if (candidateHatCartesian(t)) consumeHatCartesian(t, t.cursor, endOf[k], neededHere, preparedPtr, ray, zeroReflFast);
        else if (candidateHatRayCentered(t)) consumeHatRayCentered(t, t.cursor, endOf[k], neededHere, preparedPtr, candidatePath, candidateLimit, zeroReflFast);
        else throw std::logic_error("unreachable Gather influence dispatch");
      }
      t.cursor = endOf[k];
      directory.advance(k);
    }
  }
  {
    std::size_t points = 0U;
    for (const InfluenceTarget& t : targets) points += t.kernelInputPoints;
    std::scoped_lock lock(impl_->mutex);
    impl_->statistics.kernelPointCount += points;
  }

  for (InfluenceTarget& t : targets) {
    if (!t.scan) continue;
    const swift_ray::core::ReceiverGrid& receivers = *t.receivers;
    const bool cartesian = static_cast<bool>(groupCc) || static_cast<bool>(groupRc);
    if (intensity) {
      swift_ray::core::FrequencyWorkspace unit(frequencyHz, receivers);
      unit.at(0U, 0U) = {1.0, 0.0};
      if (cartesian) swift_ray::core::scaleCoherentCartesianPressure(unit, receivers,
          fan.launchAngleStep, fan.sourceSoundSpeed);
      else swift_ray::core::scaleCoherentGeometricPressure(unit, receivers,
          fan.launchAngleStep, fan.sourceSoundSpeed);
      const double scale = unit.at(0U, 0U).real();
      // Evaluate the product in wider precision to avoid avoidable
      // intermediate overflow/underflow; the public result remains double.
      if (swift_ray::core::binary32Accumulation()) {
        // Official ScalePressure: U = SQRT(REAL(U)) in binary32, then SNGL(factor)*U in binary32.
        const double root = static_cast<double>(std::sqrt(static_cast<float>(t.intensityWorkspace->at(0U, 0U))));
        const double amplitude = swift_ray::core::scaleLegacy(root, scale);
        t.intensity = amplitude * amplitude;
      } else {
        const long double product = static_cast<long double>(t.intensityWorkspace->at(0U, 0U)) * scale * scale;
        t.intensity = static_cast<double>(product);
      }
      if (!std::isfinite(t.intensity) || t.intensity < 0.0)
        throw std::overflow_error("Gather normalized intensity must be finite and non-negative");
      continue;
    }
    if (cartesian) swift_ray::core::scaleCoherentCartesianPressure(*t.workspace, receivers,
        fan.launchAngleStep, fan.sourceSoundSpeed);
    else swift_ray::core::scaleCoherentGeometricPressure(*t.workspace, receivers,
        fan.launchAngleStep, fan.sourceSoundSpeed);
    // Real WKB epsilon at zero source gradient retains a Fresnel +pi/4
    // source convention. The explicit canonical policy removes that fixed,
    // analytically derived phase; no target-dependent fit or gain is applied.
    t.result = beam.canonicalWkbSourcePhase
        ? t.workspace->at(0U, 0U) * std::complex<double>{std::numbers::sqrt2/2.0, -std::numbers::sqrt2/2.0}
        : t.workspace->at(0U, 0U);
    swift_ray::core::requireFiniteComplex(t.result, "Gather coherent pressure");
  }
}

TrajectoryWaypointResponse ArrayGatherEngine::evaluateTarget(
    const FlatFanCache& cache,
    const ReceiverArrayConfig& arrayConfig,
    const TargetPoint& target,
    const std::vector<double>& frequenciesHz) const {
  return evaluateTargetWithOptions(captureOptions(), cache, arrayConfig, target, frequenciesHz);
}

TrajectoryWaypointResponse ArrayGatherEngine::evaluateTargetWithOptions(
    const QueryOptions& query,
    const FlatFanCache& cache,
    const ReceiverArrayConfig& arrayConfig,
    const TargetPoint& target,
    const std::vector<double>& frequenciesHz) const {
  validateQueryInputs(std::span(&target, 1U), frequenciesHz);
  if (arrayConfig.elementCount() != cache.sourceCount())
    throw std::invalid_argument("Gather array count differs from frozen geometry");
  for (std::size_t i = 0; i < arrayConfig.elementCount(); ++i)
    if (arrayConfig.elementDepthsMeters[i] != cache.sourceRange(i).sourceDepth)
      throw std::invalid_argument("Gather array ordering/depth differs from frozen geometry");
  TrajectoryWaypointResponse response;
  response.targetPoint = target;
  response.frequenciesHz = frequenciesHz;
  response.snapshots.reserve(frequenciesHz.size());

  const std::size_t nElements = arrayConfig.elementCount();
  std::vector<CandidatePlan> plans;
  plans.reserve(nElements);
  if (target.rangeMeters > 0 && !frequenciesHz.empty()) {
    const auto minFreq = minimumPositiveFrequency(frequenciesHz);
    for (std::size_t element = 0; element < nElements; ++element)
      plans.push_back(makeCandidatePlan(query, cache, element, target.rangeMeters, target.depthMeters,
                                        minFreq, frequenciesHz.size() > 1U));
  }
  {
    std::scoped_lock lock(impl_->mutex);
    if (!frequenciesHz.empty()) impl_->statistics.candidatePlanReuseCount +=
        plans.size() * (frequenciesHz.size() - 1);
  }

  for (std::size_t fIdx = 0U; fIdx < frequenciesHz.size(); ++fIdx) {
    const double freq = frequenciesHz[fIdx];
    auto optIdx = cache.findFrequencyIndex(freq);
    const std::size_t cacheFreqIdx = optIdx.value_or(
        std::numeric_limits<std::size_t>::max());

    ArrayChannelSnapshot snap;
    snap.frequencyHz = freq;
    snap.tlMode = query.values.tlMode;
    snap.transmissionLossDb.resize(nElements);
    if (snap.tlMode == TlMode::Coherent) {
      snap.channelTransferFunctions.resize(nElements);
      snap.phaseRad.resize(nElements);
    } else {
      snap.representation = FieldRepresentation::NormalizedIntensity;
      snap.normalizedIntensity.resize(nElements);
    }

    for (std::size_t elemIdx = 0U; elemIdx < nElements; ++elemIdx) {
      if (snap.tlMode != TlMode::Coherent) {
        const double intensity = evaluateSingleIntensityWithPlan(query, cache, elemIdx,
            target.rangeMeters, target.depthMeters, freq, plans.empty() ? nullptr : &plans[elemIdx],
            frequenciesHz.size());
        snap.normalizedIntensity[elemIdx] = intensity;
        snap.transmissionLossDb[elemIdx] = computeIntensityTransmissionLossDb(intensity);
        continue;
      }
      const std::complex<double> p = evaluateSingleChannelWithPlan(
          query, cache, elemIdx, target.rangeMeters, target.depthMeters, freq,
          cacheFreqIdx, plans.empty() ? nullptr : &plans[elemIdx], frequenciesHz.size());

      snap.channelTransferFunctions[elemIdx] = p;
      snap.transmissionLossDb[elemIdx] = computeTransmissionLossDb(p);
      snap.phaseRad[elemIdx] = computePhaseRad(p);
    }

    response.snapshots.push_back(std::move(snap));
  }

  return response;
}

namespace {

// Runs fn(0..count-1) on up to `workers` threads; the first exception is rethrown after all threads join.
// CountWorkers reports how many workers claimed a job in this dispatch.
template <bool CountWorkers = false, typename Fn>
std::size_t parallelForEach(std::size_t count, std::size_t workers, Fn&& fn) {
  const std::size_t threads = std::min(std::max<std::size_t>(workers, 1U), count);
  if (threads <= 1U) {
    for (std::size_t i = 0U; i < count; ++i) fn(i);
    return threads;
  }
  std::atomic<std::size_t> next{0U};
  std::atomic<std::size_t> participating{0U};
  std::vector<std::exception_ptr> failures(threads);
  {
    std::vector<std::jthread> pool;
    pool.reserve(threads);
    if (count == threads) {
      for (std::size_t w = 0U; w < threads; ++w)
        pool.emplace_back([&, w]() {
          try {
            if constexpr (CountWorkers) participating.fetch_add(1U, std::memory_order_relaxed);
            fn(w);
          } catch (...) { failures[w] = std::current_exception(); }
        });
    } else {
      for (std::size_t w = 0U; w < threads; ++w)
        pool.emplace_back([&, w]() {
          try {
            std::size_t job = next.fetch_add(1U);
            if constexpr (CountWorkers) {
              if (job < count) participating.fetch_add(1U, std::memory_order_relaxed);
            }
            for (; job < count; job = next.fetch_add(1U)) fn(job);
          } catch (...) { failures[w] = std::current_exception(); next.store(count); }
        });
    }
  }
  for (const auto& failure : failures) if (failure) std::rethrow_exception(failure);
  return participating.load(std::memory_order_relaxed);
}

// The worker count of a trajectory query: 0 means the hardware concurrency (at least one).
std::size_t resolveWorkerCount(std::size_t workerCount) {
  return workerCount == 0U ? std::max<std::size_t>(1U, std::thread::hardware_concurrency()) : workerCount;
}

// Candidate plans use an observed-size soft target. A probe or a density
// increase can overshoot it; a single target is never truncated.
constexpr std::size_t kPlanBlockWaypoints = 64U;
constexpr std::size_t kScanChunk = 32U;   // targets sharing one ray-centred candidate scan


}  // namespace

std::vector<CandidateScanResult> ArrayGatherEngine::Impl::scanFullFans(
    const FlatFanCache& cache, std::size_t workers) {
  const auto start = std::chrono::steady_clock::now();
  std::vector<CandidateScanResult> scans(cache.sourceCount());
  parallelForEach(scans.size(), workers, [&](std::size_t element) {
    scans[element] = scanCandidates(cache, element, 0.0, GatherCandidateMode::FullScan);
  });
  std::scoped_lock lock(mutex);
  statistics.candidatePlanBuildSeconds +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return scans;
}

template <bool IncludeZeroRange, typename Process>
void ArrayGatherEngine::forEachPlanBlock(const QueryOptions& query,
                                         const FlatFanCache& cache, const TargetTrajectory& trajectory,
                                         std::size_t elements, std::size_t frequencies, std::size_t workers,
                                         std::size_t maxBlockWaypoints,
                                         std::optional<double> minFrequencyHz, Process&& process) const {
  // Candidate plans (one row per waypoint, one plan per element) are built for blocks of waypoints that fit the plan
  // budget (and at most maxBlockWaypoints); process(blockBegin, blockEnd, plans) then evaluates the block.
  const std::size_t points = trajectory.size();
  const auto& queryOptions = query.values;
  const std::size_t planBudget = queryOptions.candidatePlanBudgetBytes;
  // The same ordered scan serves every positive-range waypoint for an element,
  // including later blocks. Workers read these scans after the build has joined.
  const bool shareFullScans = queryOptions.candidateMode == GatherCandidateMode::FullScan &&
      frequencies != 0U && std::any_of(trajectory.begin(), trajectory.end(), [](const TargetPoint& target) {
        return target.rangeMeters > 0.0;
      });
  const auto fullScans = shareFullScans ? impl_->scanFullFans(cache, workers)
                                       : std::vector<CandidateScanResult>{};
  const auto sharedPlanBytes = totalCandidateCapacity(fullScans);
  std::vector<CandidateScanResult> zeroFullScans;
  std::size_t zeroSharedPlanBytes = 0U;
  if constexpr (IncludeZeroRange) {
    const bool shareZeroFullScans = queryOptions.candidateMode == GatherCandidateMode::FullScan &&
        frequencies != 0U && std::any_of(trajectory.begin(), trajectory.end(), [](const TargetPoint& target) {
          return target.rangeMeters == 0.0;
        });
    if (shareZeroFullScans) {
      const auto family = cache.beamConfiguration().family;
      if (fullScans.empty()) {
        zeroFullScans = impl_->scanFullFans(cache, workers);
        parallelForEach(zeroFullScans.size(), workers, [&](std::size_t element) {
          pruneZeroRangeArrivalCandidates(cache, family, zeroFullScans[element]);
        });
      } else {
        zeroFullScans.resize(fullScans.size());
        parallelForEach(fullScans.size(), workers, [&](std::size_t element) {
          zeroFullScans[element] = copyPrunedZeroRangeArrivalScan(cache, family, fullScans[element]);
        });
      }
      zeroSharedPlanBytes = totalCandidateCapacity(zeroFullScans);
    }
  }
  const bool hasSharedFullScans = !fullScans.empty() || !zeroFullScans.empty();
  if (queryOptions.candidateMode == GatherCandidateMode::Filtered &&
      (cache.beamConfiguration().coordinates != swift_ray::core::CervenyCoordinateSystem::RayCentered ||
       cache.beamConfiguration().family != swift_ray::core::BeamFamily::CervenyGaussian)) {
    // The range index (or, for a ray-centred geometric beam, the normal block bounds) of every element, built in
    // parallel before the first plan needs it.
    parallelForEach(elements, workers, [&](std::size_t element) {
      static_cast<void>(impl_->rangeIndex(cache, element, query.residentGeneration));
    });
  }

  const bool rayCentredFiltered = queryOptions.candidateMode == GatherCandidateMode::Filtered &&
      cache.beamConfiguration().coordinates == swift_ray::core::CervenyCoordinateSystem::RayCentered;

  std::vector<std::vector<CandidatePlan>> plans;   // plans[w - blockBegin][element]; an empty row has no range to evaluate
  for (std::size_t blockBegin = 0U; blockBegin < points;) {
    // Plans for as many waypoints as the plan budget allows (at least one block's worth is tried first).
    const auto buildBegin = std::chrono::steady_clock::now();
    std::size_t blockEnd = blockBegin;
    std::size_t blockBytes = 0U;
    std::size_t bytesPerWaypoint = 0U;   // largest plan size per waypoint seen so far; 0 until probed
    plans.clear();
    while (blockEnd < points && blockEnd - blockBegin < maxBlockWaypoints &&
           (blockEnd == blockBegin || blockBytes < planBudget)) {
      // The first waypoint is a probe; later steps fit the remaining budget.
      std::size_t step = 1U;
      if (bytesPerWaypoint != 0U)
        step = std::clamp((planBudget - blockBytes) / bytesPerWaypoint, std::size_t{1}, kPlanBlockWaypoints);
      step = std::min(step, maxBlockWaypoints - (blockEnd - blockBegin));
      const std::size_t stop = std::min(points, blockEnd + step);
      plans.resize(stop - blockBegin);
      if (hasSharedFullScans) {
        if (!fullScans.empty()) {
          std::size_t queries = 0U;
          for (std::size_t w = blockEnd; w < stop; ++w) {
            if (trajectory[w].rangeMeters <= 0.0) continue;
            ++queries;
            auto& row = plans[w - blockBegin];
            row.resize(elements);
            for (std::size_t e = 0U; e < elements; ++e) row[e].sharedScan = &fullScans[e];
          }
          if (queries != 0U) {
            for (const auto& scan : fullScans) impl_->recordScan(scan, queries);
            // Use the logical unshared size for scheduling to preserve the
            // existing grouping, especially the SSP preparation per kernel job.
            blockBytes += queries * sharedPlanBytes;
            bytesPerWaypoint = sharedPlanBytes;
          }
        }
        if constexpr (IncludeZeroRange) {
          if (!zeroFullScans.empty()) {
            std::size_t zeroQueries = 0U;
            for (std::size_t w = blockEnd; w < stop; ++w) {
              if (trajectory[w].rangeMeters != 0.0) continue;
              ++zeroQueries;
              auto& row = plans[w - blockBegin];
              row.resize(elements);
              for (std::size_t e = 0U; e < elements; ++e) row[e].sharedScan = &zeroFullScans[e];
            }
            if (zeroQueries != 0U) {
              for (const auto& scan : zeroFullScans) impl_->recordScan(scan, zeroQueries);
              blockBytes += zeroQueries * zeroSharedPlanBytes;
              bytesPerWaypoint = std::max(bytesPerWaypoint, zeroSharedPlanBytes);
            }
          }
        }
      } else if (rayCentredFiltered) {
        // One scan of an element's fan serves up to kScanChunk waypoints.
        for (std::size_t w = blockEnd; w < stop; ++w)
          if (trajectory[w].rangeMeters > 0 && frequencies != 0U) plans[w - blockBegin].resize(elements);
        const std::size_t count = stop - blockEnd;
        const std::size_t chunks = (count + kScanChunk - 1U) / kScanChunk;
        parallelForEach(elements * chunks, workers, [&](std::size_t job) {
          const std::size_t element = job / chunks;
          const std::size_t first = blockEnd + (job % chunks) * kScanChunk;
          const std::size_t last = std::min(stop, first + kScanChunk);
          std::vector<std::size_t> waypoints;
          std::vector<double> ranges, depths;
          for (std::size_t w = first; w < last; ++w) {
            if (plans[w - blockBegin].empty()) continue;
            waypoints.push_back(w);
            ranges.push_back(trajectory[w].rangeMeters);
            depths.push_back(trajectory[w].depthMeters);
          }
          if (waypoints.empty()) return;
          const auto blocks = impl_->rangeIndex(cache, element, query.residentGeneration);
          auto scans = scanNormalCandidatesMulti(cache, element, ranges, depths, normalBlockViewOf(*blocks));
          for (std::size_t k = 0U; k < waypoints.size(); ++k) {
            impl_->recordScan(scans[k]);
            plans[waypoints[k] - blockBegin][element].scan = std::move(scans[k]);
          }
        });
      } else
      parallelForEach(stop - blockEnd, workers, [&](std::size_t k) {
        const std::size_t w = blockEnd + k;
        const auto& target = trajectory[w];
        auto& row = plans[w - blockBegin];
        if (target.rangeMeters > 0 && frequencies != 0U)
          for (std::size_t element = 0U; element < elements; ++element)
            row.push_back(makeCandidatePlan(query, cache, element, target.rangeMeters, target.depthMeters,
                                            minFrequencyHz, frequencies > 1U));
        else if constexpr (IncludeZeroRange)
          if (target.rangeMeters == 0.0 && frequencies != 0U)
            for (std::size_t element = 0U; element < elements; ++element)
              row.push_back(makeZeroRangeArrivalPlan(query, cache, element, target.depthMeters,
                                                     minFrequencyHz, frequencies > 1U));
      });
      if (!hasSharedFullScans) {
        for (std::size_t w = blockEnd; w < stop; ++w) {
          std::size_t waypointBytes = 0U;
          for (const auto& plan : plans[w - blockBegin])
            waypointBytes += plan.scan.candidates.capacity() * sizeof(GatherSegmentCandidate);
          blockBytes += waypointBytes;
          bytesPerWaypoint = std::max(bytesPerWaypoint, waypointBytes);
        }
      }
      blockEnd = stop;
    }
    {
      std::scoped_lock lock(impl_->mutex);
      // This is candidate vector capacity only, separate from grouped scratch
      // and process RSS; container headers and scheduling directories are excluded.
      const auto capacityBytes = !hasSharedFullScans ? blockBytes : (sharedPlanBytes + zeroSharedPlanBytes);
      impl_->statistics.candidatePlanPeakBytes = std::max(
          impl_->statistics.candidatePlanPeakBytes, capacityBytes);
      impl_->statistics.candidatePlanBudgetOvershootCount += capacityBytes > planBudget;
      impl_->statistics.candidatePlanBuildSeconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - buildBegin).count();
      for (std::size_t w = blockBegin; w < blockEnd; ++w)
        if (frequencies != 0U) impl_->statistics.candidatePlanReuseCount +=
            plans[w - blockBegin].size() * (frequencies - 1U);
    }
    process(blockBegin, blockEnd, plans);
    blockBegin = blockEnd;
  }
}

void ArrayGatherEngine::evaluateGroupedTrajectory(
    const QueryOptions& query,
    const FlatFanCache& cache, const ReceiverArrayConfig& arrayConfig,
    const TargetTrajectory& trajectory, const std::vector<double>& frequenciesHz,
    std::size_t workers, TrajectoryFieldResult& result) const {
  // Same results as evaluateTarget for every waypoint, computed (element, frequency)-major with the rays of
  // each group swept once for all of its waypoints. The per-target sums still receive their contributions in
  // ascending ray order, so the output is bit-identical; the physical prefix of a ray is no longer needed twice.
  if (arrayConfig.elementCount() != cache.sourceCount())
    throw std::invalid_argument("Gather array count differs from frozen geometry");
  for (std::size_t i = 0; i < arrayConfig.elementCount(); ++i)
    if (arrayConfig.elementDepthsMeters[i] != cache.sourceRange(i).sourceDepth)
      throw std::invalid_argument("Gather array ordering/depth differs from frozen geometry");
  const auto& queryOptions = query.values;
  const std::size_t elements = arrayConfig.elementCount();
  const std::size_t frequencies = frequenciesHz.size();
  const std::size_t points = trajectory.size();
  impl_->ensureCache(cache, query.residentGeneration);

  std::vector<std::optional<std::size_t>> frequencyIndex(frequencies);
  for (std::size_t f = 0U; f < frequencies; ++f) frequencyIndex[f] = cache.findFrequencyIndex(frequenciesHz[f]);
  for (std::size_t w = 0U; w < points; ++w) {
    auto& response = result.responses[w];
    response.targetPoint = trajectory[w];
    response.frequenciesHz = frequenciesHz;
    response.snapshots.resize(frequencies);
    for (std::size_t f = 0U; f < frequencies; ++f) {
      auto& snap = response.snapshots[f];
      snap.frequencyHz = frequenciesHz[f];
      snap.tlMode = queryOptions.tlMode;
      snap.transmissionLossDb.resize(elements);
      if (queryOptions.tlMode == TlMode::Coherent) {
        snap.channelTransferFunctions.resize(elements);
        snap.phaseRad.resize(elements);
      } else {
        snap.representation = FieldRepresentation::NormalizedIntensity;
        snap.normalizedIntensity.resize(elements);
      }
    }
  }
  const bool coherent = queryOptions.tlMode == TlMode::Coherent;
  const auto& beam = cache.beamConfiguration();
  const bool bespokeHat = coherent && beam.family == swift_ray::core::BeamFamily::GeometricHat &&
                          beam.coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian;
  if (!coherent) {
    for (std::size_t f = 0U; f < frequencies; ++f)
      requireSparseFrequency(cache, frequenciesHz[f], queryOptions);
    if (queryOptions.tlMode == TlMode::SemiCoherent &&
        (cache.environment().seaSurface().kind() != swift_ray::core::BoundaryKind::Vacuum ||
         !cache.environment().seaSurface().geometry().isFlat()))
      throw std::invalid_argument("Gather S requires a flat pressure-release sea surface");
  }

  forEachPlanBlock(query, cache, trajectory, elements, frequencies, workers,
      std::numeric_limits<std::size_t>::max(), minimumPositiveFrequency(frequenciesHz),
      [&](std::size_t blockBegin, std::size_t blockEnd, const std::vector<std::vector<CandidatePlan>>& plans) {
    SharedGeometryTables geometryTables(cache, queryOptions.geometryTableBudgetBytes);
    // Jobs: one per (element, frequency) and waypoint slice; slices only when there are fewer groups than workers.
    const std::size_t groups = elements * frequencies;
    const std::size_t count = blockEnd - blockBegin;
    const std::size_t slices = std::min(count, std::max<std::size_t>(1U, (workers + groups - 1U) / std::max<std::size_t>(groups, 1U)));
    const auto participating = parallelForEach<true>(groups * slices, workers, [&](std::size_t job) {
      const std::size_t slice = job % slices;
      const std::size_t group = job / slices;
      const std::size_t element = group / frequencies;
      const std::size_t f = group % frequencies;
      const std::size_t first = blockBegin + slice * count / slices;
      const std::size_t last = blockBegin + (slice + 1U) * count / slices;
      Impl::QueryAccounting accounting(*impl_, queryOptions.collectDetailedStatistics, queryOptions.collectCacheLockTimings);
      requireSparseFrequency(cache, frequenciesHz[f], queryOptions);
      const std::size_t cacheFrequency = frequencyIndex[f].value_or(std::numeric_limits<std::size_t>::max());
      const auto planOf = [&](std::size_t w) -> const CandidatePlan* {
        const auto& row = plans[w - blockBegin];
        return row.empty() ? nullptr : &row[element];
      };
      if (bespokeHat) {
        std::vector<HatGroupTarget> targets(last - first);
        for (std::size_t k = 0U; k < targets.size(); ++k) {
          targets[k].range = trajectory[first + k].rangeMeters;
          targets[k].depth = trajectory[first + k].depthMeters;
          targets[k].plan = planOf(first + k);
        }
        evaluateHatGroup(query, cache, element, frequenciesHz[f], cacheFrequency, targets, frequencies);
        for (std::size_t k = 0U; k < targets.size(); ++k) {
          auto& snap = result.responses[first + k].snapshots[f];
          const std::complex<double> p = targets[k].result;
          snap.channelTransferFunctions[element] = p;
          snap.transmissionLossDb[element] = computeTransmissionLossDb(p);
          snap.phaseRad[element] = computePhaseRad(p);
        }
        return;
      }
      std::vector<InfluenceTarget> targets(last - first);
      for (std::size_t k = 0U; k < targets.size(); ++k) {
        targets[k].range = trajectory[first + k].rangeMeters;
        targets[k].depth = trajectory[first + k].depthMeters;
        targets[k].plan = planOf(first + k);
      }
      evaluateInfluenceGroup(query, cache, element, frequenciesHz[f], !coherent, targets,
          queryOptions.geometryTableBudgetBytes == 0U ? nullptr : &geometryTables, frequencies);
      for (std::size_t k = 0U; k < targets.size(); ++k) {
        auto& snap = result.responses[first + k].snapshots[f];
        if (coherent) {
          const std::complex<double> p = targets[k].result;
          snap.channelTransferFunctions[element] = p;
          snap.transmissionLossDb[element] = computeTransmissionLossDb(p);
          snap.phaseRad[element] = computePhaseRad(p);
        } else {
          snap.normalizedIntensity[element] = targets[k].intensity;
          snap.transmissionLossDb[element] = computeIntensityTransmissionLossDb(targets[k].intensity);
        }
      }
    });
    {
      const auto geomSummary = geometryTables.summarize();
      std::scoped_lock lock(impl_->mutex);
      impl_->statistics.peakGroupedKernelWorkers =
          std::max(impl_->statistics.peakGroupedKernelWorkers, participating);
      impl_->statistics.geometryTableHitCount += geomSummary.hits;
      impl_->statistics.geometryTableBuildCount += geomSummary.builds;
      impl_->statistics.geometryTablePeakBytes = std::max(
          impl_->statistics.geometryTablePeakBytes, geomSummary.peak);
      impl_->statistics.geometryTableBuildSeconds += geomSummary.buildSeconds;
    }
  });
}

TrajectoryFieldResult ArrayGatherEngine::evaluateTrajectory(
    const FlatFanCache& cache,
    const ReceiverArrayConfig& arrayConfig,
    const TargetTrajectory& trajectory,
    const std::vector<double>& frequenciesHz,
    std::size_t workerCount) const {
  const auto query = captureOptions();
  // Validate before grouping or candidate selection: empty plans must not turn
  // invalid frequencies into apparently valid zero responses.
  validateQueryInputs(trajectory, frequenciesHz);
  TrajectoryFieldResult result;
  result.tlMode = query.values.tlMode;
  const std::size_t totalPoints = trajectory.size();
  result.responses.resize(totalPoints);
  if (totalPoints == 0U) return result;

  if (frequenciesHz.empty()) {
    // Nothing to evaluate per waypoint: only the array-configuration checks and the empty responses.
    for (std::size_t i = 0U; i < totalPoints; ++i)
      result.responses[i] = evaluateTargetWithOptions(query, cache, arrayConfig, trajectory[i], frequenciesHz);
    return result;
  }
  evaluateGroupedTrajectory(query, cache, arrayConfig, trajectory, frequenciesHz, resolveWorkerCount(workerCount), result);
  return result;
}

std::vector<TrajectoryArrival> ArrayGatherEngine::evaluateElementArrivals(
    const FlatFanCache& cache, std::size_t sourceIndex, double range,
    double depth, double frequency, std::size_t frequencyIndex) const {
  return evaluateElementArrivalsWithPlan(captureOptions(), cache, sourceIndex, range, depth, frequency,
                                         frequencyIndex, nullptr);
}

std::vector<TrajectoryArrival> ArrayGatherEngine::evaluateElementArrivalsWithPlan(
    const QueryOptions& query,
    const FlatFanCache& cache,
    std::size_t sourceIndex,
    double targetRangeMeters,
    double targetDepthMeters,
    double frequencyHz,
    std::size_t frequencyIndex, const CandidatePlan* plan,
    std::size_t queryFrequencyCount) const {
  if (cache.sourceAmplitude() != 1.0)
    throw std::invalid_argument("Gather ARR currently requires unit source amplitude");
  const auto& beam = cache.beamConfiguration();
  const bool gaussian = beam.family == swift_ray::core::BeamFamily::GeometricGaussian;
  const bool rayCentered = beam.family == swift_ray::core::BeamFamily::GeometricHat &&
      beam.coordinates == swift_ray::core::CervenyCoordinateSystem::RayCentered;
  if (!(rayCentered ||
        ((gaussian || beam.family == swift_ray::core::BeamFamily::GeometricHat) &&
         beam.coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian)))
    throw std::invalid_argument("unsupported Gather ARR beam configuration (arrivals require geometric hat or Gaussian beams)");
  validateQueryCoordinates(targetRangeMeters, targetDepthMeters);
  validateQueryFrequency(frequencyHz);
  if (rayCentered && targetRangeMeters <= 0.0)
    throw std::invalid_argument("ray-centered ARR requires a positive target range");
  const auto& queryOptions = query.values;
  requireSparseFrequency(cache, frequencyHz, queryOptions);
  const bool sparse = queryOptions.projectionMode == GatherProjectionMode::Sparse;
  if (rayCentered) {
    // Product contract: native ray-centred ARR answers the cells of the environment's regular range grid (the official
    // program's receivers). The evaluation itself is that of an independent point, as for C and I/S.
    const auto& ranges = queryOptions.arrivalReceiverRangesMeters;
    if (ranges.size() < 2U || std::find(ranges.begin(), ranges.end(), targetRangeMeters) == ranges.end())
      throw std::invalid_argument(
          "ray-centered ARR requires a regular receiver grid containing the exact target range");
    const swift_ray::core::ReceiverGrid grid(std::vector<double>{targetDepthMeters}, ranges);
    static_cast<void>(swift_ray::core::GeometricHatInfluence(grid,
        swift_ray::core::CervenyCoordinateSystem::RayCentered, swift_ray::core::SourceGeometry::Point));
  }

  impl_->ensureCache(cache, query.residentGeneration);
  const auto& fan = cache.sourceRange(sourceIndex);
  Impl::QueryAccounting accounting(*impl_, queryOptions.collectDetailedStatistics, queryOptions.collectCacheLockTimings);
  if (rayCentered) {
    // One target through the trajectory's cell routine (the step evaluation C and I/S use).
    const CandidateScanResult localScan = plan ? CandidateScanResult{}
        : impl_->scanCandidates(cache, sourceIndex, targetRangeMeters, queryOptions.candidateMode,
                                targetDepthMeters, query.residentGeneration);
    if (!plan) impl_->recordScan(localScan);
    std::vector<RayCentredArrivalCell> cells(1U);
    cells.front().range = targetRangeMeters;
    cells.front().depth = targetDepthMeters;
    cells.front().scan = plan ? &plan->scanResult() : &localScan;
    std::size_t kernelInputPoints = 0U;
    accumulateRayCentredHatArrivals(query, cache, sourceIndex, frequencyHz, cells, kernelInputPoints,
                                    nullptr, queryFrequencyCount);
    const std::size_t arrivalScratchBytes = cells.front().stored.size() * sizeof(swift_ray::core::Arrival) +
        sizeof(std::vector<swift_ray::core::Arrival>);
    swift_ray::core::InfluenceScratchScope arrivalScratch(arrivalScratchBytes);
    {
      std::scoped_lock lock(impl_->mutex);
      impl_->statistics.kernelPointCount += kernelInputPoints;
      impl_->statistics.queryScratchPeakBytes = std::max(impl_->statistics.queryScratchPeakBytes, arrivalScratchBytes);
      impl_->statistics.arrivalCapacityPerCell = swift_ray::core::planArrivalCapacity(1U).arrivalsPerCell;
      ++impl_->statistics.arrivalQueryCellCount;
      swift_ray::core::mergeArrivalAccumulationStatistics(impl_->statistics.arrivalAccumulation,
                                                          cells.front().statistics);
    }
    return materializeTrajectoryArrivals(cells.front().stored, targetRangeMeters, frequencyHz);
  }
  const double q0 = fan.sourceSoundSpeed / fan.launchAngleStep;
  const double omega = 2.0 * std::numbers::pi * frequencyHz;
  const auto& rays = cache.rays();
  const auto& stepsPool = cache.stepsPool();
  static_cast<void>(rays); static_cast<void>(stepsPool);

  std::optional<std::size_t> preparedFrequencyIndex;
  if (frequencyIndex < cache.preparedFrequencies().size() &&
      cache.preparedFrequencies()[frequencyIndex] == frequencyHz &&
      cache.preparedSourceAmplitudes()[frequencyIndex] == cache.sourceAmplitude()) {
    preparedFrequencyIndex = frequencyIndex;
  } else {
    preparedFrequencyIndex = cache.findFrequencyIndex(frequencyHz);
  }
  const GatherCandidateMode candidateMode = queryOptions.candidateMode;
  auto localScan = plan ? CandidateScanResult{} :
      impl_->scanCandidates(cache, sourceIndex, targetRangeMeters,
                            candidateMode, targetDepthMeters, query.residentGeneration, frequencyHz);
  if (!plan && targetRangeMeters == 0.0) {
    pruneZeroRangeArrivalCandidates(cache, beam.family, localScan);
  }
  const auto& scan = plan ? plan->scanResult() : localScan;
  if (!plan) impl_->recordScan(scan);

  // Preserve the canonical native ARR materialization contract.  In
  // particular, addArrivalCandidate owns the float32 storage, tail grouping,
  // cusp guard, and capacity/replacement semantics used by ArrivalWorkspace.
  // TrajectoryArrival is a double-valued transport type, but widening must
  // happen only after the canonical ARR lane has been materialized.
  const auto frequencyPrepared =
      sparse || preparedFrequencyIndex ? nullptr : cache.prepareRayFrequency(frequencyHz);
  const bool isFiltered = candidateMode == GatherCandidateMode::Filtered;
  const bool losslessPrepared =
      isFiltered && !sparse && !preparedFrequencyIndex.has_value() &&
      frequencyPrepared && frequencyPrepared->lossless;
  const CartesianArrivalFrame frame{
      cache, query, gaussian, sparse, frequencyHz, omega, q0, preparedFrequencyIndex,
      swift_ray::core::planArrivalCapacity(1U).arrivalsPerCell,
      frequencyPrepared, queryFrequencyCount,
      Impl::planLosslessRepresentation(cache, queryFrequencyCount, queryOptions.hotCacheBudgetBytes,
                                       losslessPrepared, static_cast<bool>(query.observer.callback))};
  ArrivalCell cell{.range = targetRangeMeters, .depth = targetDepthMeters};

  // The Gaussian ray tables depend on the geometry only: with a plan they are built once for all frequencies.
  std::vector<GaussianRayTable> localTables;
  std::vector<GaussianRayTable>& tables = plan ? plan->gaussianArrivalRays : localTables;
  if (gaussian && (!plan || !plan->gaussianArrivalRaysBuilt)) {
    std::size_t tableBytes = 0U;
    for (auto first = scan.candidates.data(), last = first + scan.candidates.size(); first != last;) {
      auto end = first + 1;
      while (end != last && end->rayIndex == first->rayIndex) ++end;
      tables.push_back(makeGaussianRayTable(cache, first->rayIndex, (end - 1)->rightPointIndex + 1U, true));
      tableBytes += tables.back().bytes();
      first = end;
    }
    if (plan) plan->gaussianArrivalRaysBuilt = true;
    std::scoped_lock lock(impl_->mutex);
    impl_->statistics.queryScratchPeakBytes = std::max(impl_->statistics.queryScratchPeakBytes, tableBytes);
  }
  RayProjectionSlot slot;
  const std::size_t stride = std::max<std::size_t>(queryOptions.projectionCheckpointStride, 1U);
  std::size_t tableIndex = 0U;
  for (auto first = scan.candidates.data(), last = first + scan.candidates.size(); first != last;) {
    auto end = first + 1;
    while (end != last && end->rayIndex == first->rayIndex) ++end;
    const GaussianRayTable* table = gaussian ? &tables[tableIndex++] : nullptr;
    const std::span<const GatherSegmentCandidate> run(first, end);
    std::size_t minPoint = std::numeric_limits<std::size_t>::max();
    std::size_t needed = 0U;
    for (const auto& cand : run) {
      if (gaussian) {
        if (cand.rightPointIndex == 0U || !table->covers(cand.rightPointIndex, cell.range)) continue;
        minPoint = std::min(minPoint, cand.rightPointIndex - 1U);
        needed = std::max(needed, cand.rightPointIndex + 1U);
      } else {
        if (!hatSegmentContains(cache, cand.rayIndex, cand.leftPointIndex, cell.range)) continue;
        minPoint = std::min(minPoint, cand.leftPointIndex);
        needed = std::max(needed, cand.rightPointIndex + 1U);
      }
    }
    if (needed == 0U) {
      first = end;
      continue;
    }
    slot.minPoint = minPoint;
    slot.needed = needed;
    slot.prepared.reset();
    if (sparse)
      slot.windows = windowsCheaper(arrivalWindowReplayPoints(cache, table, cell.range, run, stride), slot.needed);
    appendCartesianArrivals(frame, cell, run, table, slot);
    first = end;
  }

  {
    std::scoped_lock lock(impl_->mutex);
    impl_->statistics.arrivalCapacityPerCell = frame.arrivalsPerCell;
    ++impl_->statistics.arrivalQueryCellCount;
    swift_ray::core::mergeArrivalAccumulationStatistics(impl_->statistics.arrivalAccumulation, cell.statistics);
  }
  return materializeTrajectoryArrivals(cell.stored, targetRangeMeters, frequencyHz);
}

TargetWaypointArrivals ArrayGatherEngine::evaluateTargetArrivals(
    const FlatFanCache& cache,
    const ReceiverArrayConfig& arrayConfig,
    const TargetPoint& target,
    const std::vector<double>& frequenciesHz) const {
  return evaluateTargetArrivalsWithOptions(captureOptions(), cache, arrayConfig, target, frequenciesHz);
}

TargetWaypointArrivals ArrayGatherEngine::evaluateTargetArrivalsWithOptions(
    const QueryOptions& query,
    const FlatFanCache& cache,
    const ReceiverArrayConfig& arrayConfig,
    const TargetPoint& target,
    const std::vector<double>& frequenciesHz) const {
  validateQueryInputs(std::span(&target, 1U), frequenciesHz);
  if (arrayConfig.elementCount() != cache.sourceCount())
    throw std::invalid_argument("Gather array count differs from frozen geometry");
  for (std::size_t i = 0; i < arrayConfig.elementCount(); ++i)
    if (arrayConfig.elementDepthsMeters[i] != cache.sourceRange(i).sourceDepth)
      throw std::invalid_argument("Gather array ordering/depth differs from frozen geometry");
  TargetWaypointArrivals result;
  result.targetPoint = target;
  result.channelArrivals.reserve(arrayConfig.elementCount() * frequenciesHz.size());
  std::vector<CandidatePlan> plans;
  // Native g must replay the full receiver-grid caustic history at each frequency.
  const bool nativeGrid = cache.beamConfiguration().family == swift_ray::core::BeamFamily::GeometricHat &&
      cache.beamConfiguration().coordinates == swift_ray::core::CervenyCoordinateSystem::RayCentered;
  if (!nativeGrid && target.rangeMeters > 0 && !frequenciesHz.empty()) {
    plans.reserve(arrayConfig.elementCount());
    const auto minFreq = minimumPositiveFrequency(frequenciesHz);
    for (std::size_t element = 0; element < arrayConfig.elementCount(); ++element)
      plans.push_back(makeCandidatePlan(query, cache, element, target.rangeMeters, target.depthMeters, minFreq));
    std::scoped_lock lock(impl_->mutex);
    impl_->statistics.candidatePlanReuseCount += plans.size() * (frequenciesHz.size() - 1);
  } else if (!nativeGrid && target.rangeMeters == 0.0 && !frequenciesHz.empty()) {
    plans.reserve(arrayConfig.elementCount());
    const auto minFreq = minimumPositiveFrequency(frequenciesHz);
    for (std::size_t element = 0; element < arrayConfig.elementCount(); ++element)
      plans.push_back(makeZeroRangeArrivalPlan(query, cache, element, target.depthMeters, minFreq));
    std::scoped_lock lock(impl_->mutex);
    impl_->statistics.candidatePlanReuseCount += plans.size() * (frequenciesHz.size() - 1);
  }

  for (const double freq : frequenciesHz) {
    const auto optIdx = cache.findFrequencyIndex(freq);
    const std::size_t fIdx = optIdx.value_or(
        std::numeric_limits<std::size_t>::max());

    for (std::size_t elemIdx = 0U; elemIdx < arrayConfig.elementCount(); ++elemIdx) {
      const double elemDepth = arrayConfig.elementDepthsMeters[elemIdx];
      auto arrs = evaluateElementArrivalsWithPlan(
          query, cache, elemIdx, target.rangeMeters, target.depthMeters, freq, fIdx,
          plans.empty() ? nullptr : &plans[elemIdx], frequenciesHz.size());

      result.channelArrivals.push_back(TargetChannelArrivals{
          .frequencyHz = freq,
          .elementIndex = elemIdx,
          .elementDepthMeters = elemDepth,
          .arrivals = std::move(arrs),
      });
    }
  }

  return result;
}

bool ArrayGatherEngine::cartesianArrivalsGroupable(const FlatFanCache& cache, const TargetTrajectory& trajectory,
                                                   const std::vector<double>& frequenciesHz) const {
  // The grouped sweep serves the Cartesian geometric kernels; everything else, and every input the single-target path
  // would reject, stays on that path so its checks and errors are unchanged.
  const auto& beam = cache.beamConfiguration();
  if (beam.coordinates != swift_ray::core::CervenyCoordinateSystem::Cartesian) return false;
  if (beam.family != swift_ray::core::BeamFamily::GeometricHat &&
      beam.family != swift_ray::core::BeamFamily::GeometricGaussian) return false;
  if (cache.sourceAmplitude() != 1.0 || frequenciesHz.empty()) return false;
  for (const double frequency : frequenciesHz)
    if (!std::isfinite(frequency) || frequency <= 0.0) return false;
  for (const auto& target : trajectory)
    if (!std::isfinite(target.rangeMeters) || target.rangeMeters < 0.0 || !std::isfinite(target.depthMeters))
      return false;
  return true;
}

TrajectoryArrivalsResult ArrayGatherEngine::evaluateGroupedTrajectoryArrivals(
    const QueryOptions& query, const FlatFanCache& cache, const ReceiverArrayConfig& arrayConfig,
    const TargetTrajectory& trajectory,
    const std::vector<double>& frequenciesHz, std::size_t workers) const {
  // Same arrivals as evaluateTargetArrivals for every waypoint, computed per (element, slice of waypoints): the rays
  // are swept once for all targets of the slice and all frequencies, so a ray's geometry tables and its physical
  // prefix (per frequency) are built once instead of once per target and frequency. Each cell still receives its
  // candidates in the plan's ray order, so the output is bit-identical.
  if (arrayConfig.elementCount() != cache.sourceCount())
    throw std::invalid_argument("Gather array count differs from frozen geometry");
  for (std::size_t i = 0; i < arrayConfig.elementCount(); ++i)
    if (arrayConfig.elementDepthsMeters[i] != cache.sourceRange(i).sourceDepth)
      throw std::invalid_argument("Gather array ordering/depth differs from frozen geometry");
  const auto& queryOptions = query.values;
  const std::size_t elements = arrayConfig.elementCount();
  const std::size_t frequencies = frequenciesHz.size();
  const std::size_t points = trajectory.size();
  const bool gaussian = cache.beamConfiguration().family == swift_ray::core::BeamFamily::GeometricGaussian;
  const bool sparse = queryOptions.projectionMode == GatherProjectionMode::Sparse;
  const std::size_t arrivalsPerCell = swift_ray::core::planArrivalCapacity(1U).arrivalsPerCell;
  impl_->ensureCache(cache, query.residentGeneration);
  for (const double frequency : frequenciesHz) requireSparseFrequency(cache, frequency, queryOptions);

  TrajectoryArrivalsResult result;
  result.waypointArrivals.resize(points);
  for (std::size_t w = 0U; w < points; ++w) {
    auto& waypoint = result.waypointArrivals[w];
    waypoint.targetPoint = trajectory[w];
    waypoint.channelArrivals.resize(frequencies * elements);
    for (std::size_t f = 0U; f < frequencies; ++f)
      for (std::size_t e = 0U; e < elements; ++e) {
        auto& channel = waypoint.channelArrivals[f * elements + e];
        channel.frequencyHz = frequenciesHz[f];
        channel.elementIndex = e;
        channel.elementDepthMeters = arrayConfig.elementDepthsMeters[e];
      }
  }
  // The prepared-frequency lookup of evaluateElementArrivalsWithPlan (a found index always names the prepared entry).
  std::vector<std::optional<std::size_t>> preparedIndex(frequencies);
  for (std::size_t f = 0U; f < frequencies; ++f) preparedIndex[f] = cache.findFrequencyIndex(frequenciesHz[f]);

  forEachPlanBlock<true>(query, cache, trajectory, elements, frequencies, workers,
      std::numeric_limits<std::size_t>::max(), minimumPositiveFrequency(frequenciesHz),
      [&](std::size_t blockBegin, std::size_t blockEnd,
          const std::vector<std::vector<CandidatePlan>>& plans) {
    // Deduplicate and share immutable FrequencySspPrepared across all (element, slice) workers
    // in this candidate block; references are released as soon as the block finishes.
    std::vector<std::shared_ptr<const swift_ray::core::FrequencySspPrepared>> blockFrequencyPrepared(frequencies);
    if (!sparse) {
      const bool blockHasTargets = std::any_of(plans.begin(), plans.end(),
          [](const std::vector<CandidatePlan>& row) { return !row.empty(); });
      if (blockHasTargets) {
        std::unordered_map<std::uint64_t, std::shared_ptr<const swift_ray::core::FrequencySspPrepared>> byFreq;
        byFreq.reserve(frequencies);
        for (std::size_t f = 0U; f < frequencies; ++f) {
          if (preparedIndex[f]) continue;
          const auto bits = std::bit_cast<std::uint64_t>(frequenciesHz[f]);
          auto [it, inserted] = byFreq.emplace(bits, nullptr);
          if (inserted) it->second = cache.prepareRayFrequency(frequenciesHz[f]);
          blockFrequencyPrepared[f] = it->second;
        }
      }
    }
    // One job per (element, slice of waypoints); about one job per worker.
    const std::size_t count = blockEnd - blockBegin;
    const std::size_t slices = std::clamp((std::max<std::size_t>(workers, 1U) + elements - 1U) / elements,
                                          std::size_t{1}, count);
    const auto participating = parallelForEach<true>(elements * slices, workers, [&](std::size_t jobIndex) {
      const std::size_t element = jobIndex / slices;
      const std::size_t slice = jobIndex % slices;
      const std::size_t first = blockBegin + slice * count / slices;
      const std::size_t last = blockBegin + (slice + 1U) * count / slices;
      const std::size_t targets = last - first;
      Impl::QueryAccounting accounting(*impl_, queryOptions.collectDetailedStatistics, queryOptions.collectCacheLockTimings);
      const auto& fan = cache.sourceRange(element);
      const double q0 = fan.sourceSoundSpeed / fan.launchAngleStep;

      std::vector<CartesianArrivalFrame> frames;
      frames.reserve(frequencies);
      const bool isFiltered = queryOptions.candidateMode == GatherCandidateMode::Filtered;
      for (std::size_t f = 0U; f < frequencies; ++f) {
        const bool losslessPrepared =
            isFiltered && !sparse && !preparedIndex[f].has_value() &&
            blockFrequencyPrepared[f] && blockFrequencyPrepared[f]->lossless;
        frames.push_back(CartesianArrivalFrame{
            cache, query, gaussian, sparse, frequenciesHz[f],
            2.0 * std::numbers::pi * frequenciesHz[f], q0, preparedIndex[f],
            arrivalsPerCell, blockFrequencyPrepared[f], frequencies,
            Impl::planLosslessRepresentation(cache, frequencies, queryOptions.hotCacheBudgetBytes,
                                             losslessPrepared,
                                             static_cast<bool>(query.observer.callback))});
      }

      // The candidate runs (one per ray) of every target. Grouping needs each target's rays in ascending order;
      // otherwise the targets are evaluated one by one.
      struct Run {
        std::size_t ray{};
        const GatherSegmentCandidate* begin{};
        const GatherSegmentCandidate* end{};
      };
      std::vector<std::vector<Run>> runs(targets);
      bool ascending = true;
      for (std::size_t k = 0U; k < targets; ++k) {
        const auto& row = plans[first + k - blockBegin];
        if (row.empty()) continue;
        const auto& candidates = row[element].scanResult().candidates;
        for (auto begin = candidates.data(), stop = begin + candidates.size(); begin != stop;) {
          auto end = begin + 1;
          while (end != stop && end->rayIndex == begin->rayIndex) ++end;
          if (!runs[k].empty() && runs[k].back().ray >= begin->rayIndex) ascending = false;
          runs[k].push_back(Run{begin->rayIndex, begin, end});
          begin = end;
        }
      }

      if (!ascending) {
        for (std::size_t k = 0U; k < targets; ++k) {
          const auto& row = plans[first + k - blockBegin];
          const auto& target = trajectory[first + k];
          for (std::size_t f = 0U; f < frequencies; ++f) {
            const std::size_t fIdx = preparedIndex[f].value_or(std::numeric_limits<std::size_t>::max());
            result.waypointArrivals[first + k].channelArrivals[f * elements + element].arrivals =
                evaluateElementArrivalsWithPlan(query, cache, element, target.rangeMeters, target.depthMeters,
                                                frequenciesHz[f], fIdx, row.empty() ? nullptr : &row[element],
                                                frequencies);
          }
        }
        return;
      }

      std::vector<ArrivalCell> cells(targets * frequencies);
      for (std::size_t k = 0U; k < targets; ++k)
        for (std::size_t f = 0U; f < frequencies; ++f) {
          cells[k * frequencies + f].range = trajectory[first + k].rangeMeters;
          cells[k * frequencies + f].depth = trajectory[first + k].depthMeters;
        }
      std::vector<std::size_t> cursor(targets, 0U);
      using RayTarget = std::pair<std::size_t, std::size_t>;
      std::priority_queue<RayTarget, std::vector<RayTarget>, std::greater<RayTarget>> pending;
      for (std::size_t k = 0; k < targets; ++k)
        if (!runs[k].empty()) pending.push({runs[k].front().ray, k});
      std::vector<std::size_t> members;
      const std::size_t stride = std::max<std::size_t>(queryOptions.projectionCheckpointStride, 1U);
      std::size_t tableBytes = 0U;
      GaussianRayTable table;   // rebuilt for every ray, keeping its capacity
      swift_ray::core::ProjectionPrefix reusableSparsePrefix;
      const bool perFrequencyGaussianFilter =
          gaussian && queryOptions.candidateMode == GatherCandidateMode::Filtered && frequencies > 1U;
      std::vector<GaussianCandidateEnvelope> rayEnvelopes;
      std::vector<std::size_t> memberEnvelopeOffsets;
      std::vector<GatherSegmentCandidate> freqCandidates;
      std::vector<std::pair<std::size_t, std::size_t>> memberFreqRanges;
      const std::size_t freqOffset =
          (slices > 1U && frequencies > 1U) ? (slice * frequencies) / slices : 0U;
      for (;;) {
        if (pending.empty()) break;
        const auto ray = pending.top().first;
        members.clear();
        std::size_t needed = 0U;
        while (!pending.empty() && pending.top().first == ray) {
          const auto k = pending.top().second;
          pending.pop();
          members.push_back(k);
          needed = std::max(needed, (runs[k][cursor[k]].end - 1)->rightPointIndex + 1U);
        }
        if (gaussian) {
          fillGaussianRayTable(table, cache, ray, needed, true);
          tableBytes = std::max(tableBytes, table.bytes());
        }
        if (perFrequencyGaussianFilter) {
          const FlatRayInfo& rayInfo = cache.rays().at(ray);
          const FlatRayStep* raySteps = cache.stepsPool().data() + rayInfo.stepOffset;
          const RayQ1 q1(cache, rayInfo);
          rayEnvelopes.clear();
          memberEnvelopeOffsets.clear();
          memberEnvelopeOffsets.reserve(members.size() + 1U);
          bool anyFilterable = false;
          for (const std::size_t k : members) {
            memberEnvelopeOffsets.push_back(rayEnvelopes.size());
            const Run& run = runs[k][cursor[k]];
            const double targetRange = cells[k * frequencies].range;
            const double targetDepth = cells[k * frequencies].depth;
            const auto& row = plans[first + k - blockBegin];
            const auto& plan = row[element];
            const auto& planCands = plan.scanResult().candidates;
            const bool hasCachedEnvs = plan.gaussianEnvelopes.size() == planCands.size();
            const std::size_t runOffset =
                hasCachedEnvs ? static_cast<std::size_t>(run.begin - planCands.data()) : 0U;
            const std::size_t runSize = static_cast<std::size_t>(run.end - run.begin);
            for (std::size_t i = 0U; i < runSize; ++i) {
              const std::size_t rightIdx = run.begin[i].rightPointIndex;
              if (rightIdx == 0U || !table.covers(rightIdx, targetRange)) {
                rayEnvelopes.push_back(GaussianCandidateEnvelope{
                    .alwaysKeep = false,
                    .alwaysReject = true});
                anyFilterable = true;
                continue;
              }
              const auto env = hasCachedEnvs
                  ? plan.gaussianEnvelopes[runOffset + i]
                  : computeGaussianCandidateEnvelope(
                        raySteps[rightIdx - 1U], raySteps[rightIdx],
                        q1[rightIdx - 1U], q1[rightIdx],
                        q0, targetRange, targetDepth);
              anyFilterable = anyFilterable || !env.alwaysKeep;
              rayEnvelopes.push_back(env);
            }
          }
          memberEnvelopeOffsets.push_back(rayEnvelopes.size());
          if (!anyFilterable) {
            std::size_t groupMinPoint = std::numeric_limits<std::size_t>::max();
            std::size_t groupNeeded = 0U;
            std::size_t replay = 0U;
            for (const std::size_t k : members) {
              const Run& run = runs[k][cursor[k]];
              const double targetRange = cells[k * frequencies].range;
              for (auto it = run.begin; it != run.end; ++it) {
                if (it->rightPointIndex == 0U || !table.covers(it->rightPointIndex, targetRange)) continue;
                groupMinPoint = std::min(groupMinPoint, it->rightPointIndex - 1U);
                groupNeeded = std::max(groupNeeded, it->rightPointIndex + 1U);
              }
              if (sparse) {
                replay += arrivalWindowReplayPoints(cache, &table, targetRange,
                                                    std::span<const GatherSegmentCandidate>(run.begin, run.end), stride);
              }
            }
            if (groupNeeded > 0U) {
              const bool windows = sparse ? windowsCheaper(replay, groupNeeded) : false;
              for (std::size_t fi = 0U; fi < frequencies; ++fi) {
                const std::size_t f = (fi + freqOffset) % frequencies;
                RayProjectionSlot slot;
                slot.minPoint = groupMinPoint;
                slot.needed = groupNeeded;
                slot.windows = windows;
                slot.sparsePrefix = std::move(reusableSparsePrefix);
                for (const std::size_t k : members) {
                  const Run& run = runs[k][cursor[k]];
                  appendCartesianArrivals(frames[f], cells[k * frequencies + f],
                                          std::span<const GatherSegmentCandidate>(run.begin, run.end),
                                          &table, slot);
                }
                reusableSparsePrefix = std::move(slot.sparsePrefix);
              }
            }
          } else {
            memberFreqRanges.resize(members.size());
            for (std::size_t fi = 0U; fi < frequencies; ++fi) {
              const std::size_t f = (fi + freqOffset) % frequencies;
              freqCandidates.clear();
              std::size_t freqMinPoint = std::numeric_limits<std::size_t>::max();
              std::size_t freqNeeded = 0U;
              std::size_t freqReplay = 0U;
              const double freqHz = frequenciesHz[f];
              for (std::size_t m = 0U; m < members.size(); ++m) {
                const std::size_t k = members[m];
                const Run& run = runs[k][cursor[k]];
                const std::size_t envBase = memberEnvelopeOffsets[m];
                const std::size_t outStart = freqCandidates.size();
                const std::size_t runSize = static_cast<std::size_t>(run.end - run.begin);
                for (std::size_t i = 0U; i < runSize; ++i) {
                  const auto& env = rayEnvelopes[envBase + i];
                  if (gaussianEnvelopeRejectsAtFrequency(env, freqHz)) continue;
                  const auto& cand = run.begin[i];
                  freqCandidates.push_back(cand);
                  freqMinPoint = std::min(freqMinPoint, cand.rightPointIndex - 1U);
                  freqNeeded = std::max(freqNeeded, cand.rightPointIndex + 1U);
                  if (sparse)
                    freqReplay += windowReplayPoints(cand.rightPointIndex - 1U, cand.rightPointIndex, stride);
                }
                memberFreqRanges[m] = {outStart, freqCandidates.size()};
              }
              if (freqNeeded == 0U) continue;
              RayProjectionSlot slot;
              slot.minPoint = freqMinPoint;
              slot.needed = freqNeeded;
              slot.windows = sparse ? windowsCheaper(freqReplay, freqNeeded) : false;
              slot.sparsePrefix = std::move(reusableSparsePrefix);
              for (std::size_t m = 0U; m < members.size(); ++m) {
                const auto [b, e] = memberFreqRanges[m];
                if (b == e) continue;
                const std::size_t k = members[m];
                appendCartesianArrivals(frames[f], cells[k * frequencies + f],
                                        std::span<const GatherSegmentCandidate>(freqCandidates.data() + b, e - b),
                                        &table, slot);
              }
              reusableSparsePrefix = std::move(slot.sparsePrefix);
            }
          }
        } else {
          // sparse: one rebuild of the ray's state per frequency, unless the windows around the candidates of all
          // members replay fewer points (the choice does not depend on the frequency).
          std::size_t groupMinPoint = std::numeric_limits<std::size_t>::max();
          std::size_t groupNeeded = 0U;
          std::size_t replay = 0U;
          for (const std::size_t k : members) {
            const Run& run = runs[k][cursor[k]];
            const double targetRange = cells[k * frequencies].range;
            for (auto it = run.begin; it != run.end; ++it) {
              if (gaussian) {
                if (it->rightPointIndex == 0U || !table.covers(it->rightPointIndex, targetRange)) continue;
                groupMinPoint = std::min(groupMinPoint, it->rightPointIndex - 1U);
                groupNeeded = std::max(groupNeeded, it->rightPointIndex + 1U);
              } else {
                if (!hatSegmentContains(cache, it->rayIndex, it->leftPointIndex, targetRange)) continue;
                groupMinPoint = std::min(groupMinPoint, it->leftPointIndex);
                groupNeeded = std::max(groupNeeded, it->rightPointIndex + 1U);
              }
            }
            if (sparse) {
              replay += arrivalWindowReplayPoints(cache, gaussian ? &table : nullptr, targetRange,
                                                  std::span<const GatherSegmentCandidate>(run.begin, run.end), stride);
            }
          }
          if (groupNeeded > 0U) {
            const bool windows = sparse ? windowsCheaper(replay, groupNeeded) : false;
            for (std::size_t fi = 0U; fi < frequencies; ++fi) {
              const std::size_t f = (fi + freqOffset) % frequencies;
              RayProjectionSlot slot;
              slot.minPoint = groupMinPoint;
              slot.needed = groupNeeded;
              slot.windows = windows;
              slot.sparsePrefix = std::move(reusableSparsePrefix);
              for (const std::size_t k : members) {
                const Run& run = runs[k][cursor[k]];
                appendCartesianArrivals(frames[f], cells[k * frequencies + f],
                                        std::span<const GatherSegmentCandidate>(run.begin, run.end),
                                        gaussian ? &table : nullptr, slot);
              }
              reusableSparsePrefix = std::move(slot.sparsePrefix);
            }
          }
        }
        for (const std::size_t k : members) {
          ++cursor[k];
          if (cursor[k] < runs[k].size()) pending.push({runs[k][cursor[k]].ray, k});
        }
      }

      for (std::size_t k = 0U; k < targets; ++k) {
        if (plans[first + k - blockBegin].empty()) continue;
        for (std::size_t f = 0U; f < frequencies; ++f) {
          ArrivalCell& cell = cells[k * frequencies + f];
          result.waypointArrivals[first + k].channelArrivals[f * elements + element].arrivals =
              materializeTrajectoryArrivals(cell.stored, cell.range, frequenciesHz[f]);
          std::vector<swift_ray::core::Arrival>().swap(cell.stored);
        }
      }
      {
        std::scoped_lock lock(impl_->mutex);
        impl_->statistics.queryScratchPeakBytes = std::max(impl_->statistics.queryScratchPeakBytes, tableBytes);
        for (std::size_t k = 0U; k < targets; ++k) {
          if (plans[first + k - blockBegin].empty()) continue;
          for (std::size_t f = 0U; f < frequencies; ++f) {
            impl_->statistics.arrivalCapacityPerCell = arrivalsPerCell;
            ++impl_->statistics.arrivalQueryCellCount;
            swift_ray::core::mergeArrivalAccumulationStatistics(impl_->statistics.arrivalAccumulation,
                                                                cells[k * frequencies + f].statistics);
          }
        }
      }
    });
    std::scoped_lock lock(impl_->mutex);
    impl_->statistics.peakGroupedKernelWorkers =
        std::max(impl_->statistics.peakGroupedKernelWorkers, participating);
  });
  return result;
}

bool ArrayGatherEngine::hatRayCentredArrivalsGroupable(const FlatFanCache& cache, const TargetTrajectory& trajectory,
                                                       const std::vector<double>& frequenciesHz,
                                                       const std::vector<double>& ranges) const {
  // Native ray-centred hat ARR on a regular range grid holding every target range exactly; everything the
  // single-target path would reject (and its errors) stays there.
  const auto& beam = cache.beamConfiguration();
  if (beam.family != swift_ray::core::BeamFamily::GeometricHat ||
      beam.coordinates != swift_ray::core::CervenyCoordinateSystem::RayCentered) return false;
  if (cache.sourceAmplitude() != 1.0 || frequenciesHz.empty()) return false;
  for (const double frequency : frequenciesHz)
    if (!std::isfinite(frequency) || frequency <= 0.0) return false;
  if (ranges.size() < 2U) return false;
  for (const auto& target : trajectory) {
    if (!std::isfinite(target.rangeMeters) || !std::isfinite(target.depthMeters) || target.rangeMeters <= 0.0)
      return false;
    if (std::find(ranges.begin(), ranges.end(), target.rangeMeters) == ranges.end()) return false;
  }
  // The candidate evaluation needs the kernel's increasing regular grid; anything else is the kernel's to reject.
  const double delta = ranges[1U] - ranges[0U];
  return std::isfinite(delta) && delta > 0.0 && swift_ray::core::isEquallySpaced(ranges, delta);
}

void ArrayGatherEngine::accumulateRayCentredHatArrivals(const QueryOptions& query,
    const FlatFanCache& cache, std::size_t element,
    double frequencyHz, std::vector<RayCentredArrivalCell>& cells, std::size_t& kernelInputPoints,
    SharedGeometryTables* geometryTables, std::size_t queryFrequencyCount) const {
  // The arrivals of ray-centred hat targets, one AddArr lane each, from their candidate steps. Each step is decided and
  // evaluated by the step evaluation C and I/S use (rayCentredHatCrossing, rayCentredHatPhysics), so a target receives
  // the same contributions in every mode; they enter its lane in ray and step order through the official AddArr rules
  // (addArrivalCandidate: capacity, merging, cusp guard). The rays of the fan are swept once for all the cells: a ray's
  // physical state and caustic phases are fetched once and shared.
  const auto& queryOptions = query.values;
  const bool sparse = queryOptions.projectionMode == GatherProjectionMode::Sparse;
  const auto frequencyPrepared = sparse || cache.findFrequencyIndex(frequencyHz)
      ? nullptr : cache.prepareRayFrequency(frequencyHz);
  const bool isFiltered = queryOptions.candidateMode == GatherCandidateMode::Filtered;
  const bool losslessPrepared =
      isFiltered && !sparse && frequencyPrepared && frequencyPrepared->lossless;
  const LosslessRepresentationPlan losslessPlan = Impl::planLosslessRepresentation(
      cache, queryFrequencyCount, queryOptions.hotCacheBudgetBytes,
      losslessPrepared, static_cast<bool>(query.observer.callback));
  const std::size_t stride = std::max<std::size_t>(queryOptions.projectionCheckpointStride, 1U);
  const std::size_t arrivalsPerCell = swift_ray::core::planArrivalCapacity(1U).arrivalsPerCell;
  const double omega = 2.0 * std::numbers::pi * frequencyHz;   // ArrivalWorkspace::omega
  const auto& fan = cache.sourceRange(element);
  std::vector<double> localCausticPhase;
  std::vector<std::int32_t> localTop, localBottom;
  swift_ray::core::ProjectionPrefix window;
  swift_ray::core::InfluenceScratchScope windowScratch(0U);
  for (RayCentredArrivalCell& cell : cells) cell.cursor = 0U;
  std::vector<std::size_t> endOf(cells.size()), members;
  CandidateRayDirectory<std::vector<RayCentredArrivalCell>> directory(cells);
  for (;;) {
    const std::size_t rayIndex = directory.next(members, endOf);
    if (rayIndex == std::numeric_limits<std::size_t>::max()) break;
    const auto path = cache.projectionView(rayIndex);
    const FlatRayInfo& rayInfo = cache.rays()[rayIndex];
    const FlatRayStep* rayPoints = cache.stepsPool().data() + rayInfo.stepOffset;
    std::size_t minPoint = std::numeric_limits<std::size_t>::max();
    std::size_t needed = 1U;
    std::size_t replay = 0U;
    for (const std::size_t cellIdx : members) {
      RayCentredArrivalCell& cell = cells[cellIdx];
      const auto& list = cell.scan->candidates;
      cell.end = endOf[cellIdx];
      if (cell.end != cell.cursor) needed = std::max(needed, list[cell.end - 1U].rightPointIndex + 1U);
      for (std::size_t c = cell.cursor; c < cell.end; ++c) {
        if (list[c].rightPointIndex != 0U) {
          minPoint = std::min(minPoint, list[c].rightPointIndex - 1U);
          if (sparse) {
            replay += windowReplayPoints(list[c].rightPointIndex - 1U, list[c].rightPointIndex, stride);
          }
        }
      }
    }
    needed = std::min(needed, path.points.size());
    if (minPoint == std::numeric_limits<std::size_t>::max()) minPoint = 0U;
    // The physics of the ray: its prefix, or in sparse mode its reconstruction or a window per evaluated step
    // (whichever replays fewer points; both give the same state point for point).
    const bool windows = sparse && windowsCheaper(replay, needed);
    const std::size_t spanPoints = needed > minPoint ? needed - minPoint : 0U;
    const LosslessRepresentation rep = windows
        ? LosslessRepresentation::DenseWindow
        : losslessPlan.select(rayInfo.eventCount, spanPoints);
    const bool zeroReflFast = rep == LosslessRepresentation::ZeroReflFast;
    const std::shared_ptr<const PreparedRay> prepared = (windows || zeroReflFast) ? nullptr : sparse
        ? impl_->sparseState(cache, rayIndex, frequencyHz, nullptr, nullptr, needed)
        : rep == LosslessRepresentation::OnDemandEventPrefix
            ? impl_->onDemandEventPrefixState(
                  query, cache, rayIndex, frequencyHz, needed, frequencyPrepared.get())
            : impl_->physicalState(query, cache, rayIndex, frequencyHz, std::nullopt,
                                   nullptr, nullptr, needed, frequencyPrepared.get(),
                                   rep == LosslessRepresentation::ResidentEventPrefix, minPoint);
    swift_ray::core::InfluenceScratchScope sparseScratch(sparse && prepared ? preparedRayBytes(*prepared) : 0U);
    const swift_ray::core::ProjectionPrefix* full = prepared ? prepared->prefix.get() : nullptr;
    const swift_ray::core::LosslessEventPrefix* eventPrefix = prepared ? prepared->eventPrefix.get() : nullptr;
    const bool hasWholeState = zeroReflFast || full != nullptr || eventPrefix != nullptr;
    // The points the kernel uses: through the first inactive one. Activity never returns once lost, so with a window
    // a step is used exactly when its left point is active.
    const std::size_t limit = eventPrefix
        ? std::min(needed, eventPrefix->influencePointCount())
        : (full ? std::min(needed, full->influencePointCount()) : needed);
    // Geometry of the steps: the caustic phase (KMAHphase) and the bounces through each point.
    std::shared_ptr<const GaussianRayTable> sharedTable;
    std::span<const double> causticPhase;
    std::span<const std::int32_t> top, bottom;
    if (geometryTables != nullptr) {
      sharedTable = geometryTables->get(rayIndex, needed, /*gaussian=*/false, /*includeBounces=*/true);
      causticPhase = sharedTable->phase;
      top = sharedTable->top;
      bottom = sharedTable->bottom;
    } else {
      localCausticPhase.assign(needed, 0.0);
      localTop.assign(needed, 0);
      localBottom.assign(needed, 0);
      for (const auto& event : path.events) {
        const std::size_t reflected = event.reflectedRayPointIndex;
        if (reflected != event.rayPointIndex + 1U || reflected >= path.points.size())
          throw swift_ray::core::ValidationError("geometric hat reflection event has invalid indices");
        if (reflected >= needed) continue;
        ++(event.boundary == swift_ray::core::ReflectionBoundary::SeaSurface ? localTop : localBottom)[reflected];
      }
      for (std::size_t i = 1U; i < needed; ++i) {
        localCausticPhase[i] = localCausticPhase[i - 1U];
        if (crosses(path.points[i - 1U].dynamicQ[0U], path.points[i].dynamicQ[0U]))
          localCausticPhase[i] += std::numbers::pi / 2.0;
        localTop[i] += localTop[i - 1U];
        localBottom[i] += localBottom[i - 1U];
      }
      causticPhase = localCausticPhase;
      top = localTop;
      bottom = localBottom;
    }
    const double q0 = path.points.front().soundSpeed / fan.launchAngleStep;
    const double sourceRatio = std::sqrt(std::abs(std::cos(path.launchAngle)));
    if (!std::isfinite(q0) || q0 == 0.0 || !std::isfinite(sourceRatio))
      throw swift_ray::core::ValidationError("geometric hat source constants are invalid");
    const double sourceDeclination = path.launchAngle * (180.0 / std::numbers::pi);
    for (const std::size_t cellIdx : members) {
      RayCentredArrivalCell& cell = cells[cellIdx];
      kernelInputPoints += needed;
      for (std::size_t c = cell.cursor; c < cell.end; ++c) {
        const std::size_t right = cell.scan->candidates[c].rightPointIndex;
        if (right == 0U || (hasWholeState && right >= limit)) continue;
        RayCentredHatCrossing crossing;
        if (!rayCentredHatCrossing(path, right, cell.range, cell.depth, q0, crossing)) continue;
        FrequencyPointData left;
        FrequencyPointData rightPoint;
        if (zeroReflFast) {
          left = zeroReflectionPointData(rayPoints, right - 1U);
          rightPoint = zeroReflectionPointData(rayPoints, right);
        } else if (eventPrefix != nullptr) {
          const std::size_t leftBounces =
              static_cast<std::size_t>(top[right - 1U]) +
              static_cast<std::size_t>(bottom[right - 1U]);
          left = eventFrequencyPointData(rayPoints, rayInfo, *eventPrefix, right - 1U, leftBounces);
          if (!left.active) continue;
          const std::size_t rightBounces =
              static_cast<std::size_t>(top[right]) +
              static_cast<std::size_t>(bottom[right]);
          rightPoint = eventFrequencyPointData(rayPoints, rayInfo, *eventPrefix, right, rightBounces);
        } else {
          const swift_ray::core::ProjectionPrefix* prefix = full;
          if (!full) {
            if (!impl_->sparseWindow(cache, rayIndex, frequencyHz, right - 1U, right, window))
              continue;
            windowScratch.setBytes(sizeof(window) + window.state.points.capacity() *
                sizeof(swift_ray::core::RayFrequencyPoint));
            prefix = &window;
          }
          left = frequencyPointData(cache, rayInfo, rayIndex, right - 1U, std::nullopt, prefix);
          if (!full && !left.active) continue;
          rightPoint = frequencyPointData(cache, rayInfo, rayIndex, right, std::nullopt, prefix);
        }
        const RayCentredHatEvaluation hat = rayCentredHatPhysics(path, right, crossing, sourceRatio,
                                                                 causticPhase[right - 1U], left, rightPoint);
        const swift_ray::core::ArrivalCandidate candidate{
            .amplitude = hat.amplitudeConstant * hat.hatWeight,
            .phaseRadians = hat.phaseAtReceiver,
            .delaySeconds = hat.delay,
            .sourceDeclinationDegrees = sourceDeclination,
            .receiverDeclinationDegrees = std::atan2(path.points[right].slowness.depth,
                                                     path.points[right].slowness.range) * (180.0 / std::numbers::pi),
            .topBounceCount = top[right],
            .bottomBounceCount = bottom[right]};
        swift_ray::core::validateArrivalCandidate(candidate);
        swift_ray::core::addArrivalCandidate(cell.stored, arrivalsPerCell, omega, candidate, cell.statistics);
      }
      cell.cursor = cell.end;
      directory.advance(cellIdx);
    }
  }
}

TrajectoryArrivalsResult ArrayGatherEngine::evaluateGroupedHatRayCentredArrivals(
    const QueryOptions& query, const FlatFanCache& cache, const ReceiverArrayConfig& arrayConfig,
    const TargetTrajectory& trajectory,
    const std::vector<double>& frequenciesHz, std::size_t workers) const {
  // The single-target arrivals (evaluateElementArrivals) of every waypoint, for (element, frequency, waypoint chunk)
  // groups that share one sweep of the fan. Filtered scans are per (element, waypoint), and FullScan shares one
  // immutable scan per element across all waypoints and frequencies.
  if (arrayConfig.elementCount() != cache.sourceCount())
    throw std::invalid_argument("Gather array count differs from frozen geometry");
  for (std::size_t i = 0; i < arrayConfig.elementCount(); ++i)
    if (arrayConfig.elementDepthsMeters[i] != cache.sourceRange(i).sourceDepth)
      throw std::invalid_argument("Gather array ordering/depth differs from frozen geometry");
  const auto& queryOptions = query.values;
  const std::size_t elements = arrayConfig.elementCount();
  const std::size_t frequencies = frequenciesHz.size();
  const std::size_t points = trajectory.size();
  impl_->ensureCache(cache, query.residentGeneration);
  for (const double frequency : frequenciesHz) requireSparseFrequency(cache, frequency, queryOptions);

  TrajectoryArrivalsResult result;
  result.waypointArrivals.resize(points);
  for (std::size_t w = 0U; w < points; ++w) {
    auto& waypoint = result.waypointArrivals[w];
    waypoint.targetPoint = trajectory[w];
    waypoint.channelArrivals.resize(frequencies * elements);
    for (std::size_t f = 0U; f < frequencies; ++f)
      for (std::size_t e = 0U; e < elements; ++e) {
        auto& channel = waypoint.channelArrivals[f * elements + e];
        channel.frequencyHz = frequenciesHz[f];
        channel.elementIndex = e;
        channel.elementDepthMeters = arrayConfig.elementDepthsMeters[e];
      }
  }
  if (points == 0U || frequencies == 0U) return result;

  const bool fullScan = queryOptions.candidateMode == GatherCandidateMode::FullScan;
  const auto fullScans = fullScan ? impl_->scanFullFans(cache, workers) : std::vector<CandidateScanResult>{};
  const auto sharedPlanBytes = totalCandidateCapacity(fullScans);
  if (!fullScan) {
    // Build each element's normal block bounds before the first filtered scan.
    parallelForEach(elements, workers, [&](std::size_t element) {
      static_cast<void>(impl_->rangeIndex(cache, element, query.residentGeneration));
    });
  }

  // Waypoints whose candidate lists are held at once (bounds their memory), and per evaluation job (bounds the
  // per-ray work that is not per candidate).
  constexpr std::size_t kBlockWaypoints = 1024U;
  constexpr std::size_t kMaxChunkWaypoints = 128U;
  std::vector<std::vector<CandidateScanResult>> scans(fullScan ? 0U : elements);   // scans[element][w - blockBegin]
  for (std::size_t blockBegin = 0U; blockBegin < points; blockBegin += kBlockWaypoints) {
    const auto planBuildBegin = std::chrono::steady_clock::now();
    const std::size_t blockEnd = std::min(points, blockBegin + kBlockWaypoints);
    const std::size_t count = blockEnd - blockBegin;
    if (fullScan) {
      for (const auto& scan : fullScans) impl_->recordScan(scan, count);
    } else {
      for (auto& row : scans) { row.clear(); row.resize(count); }
      const std::size_t scanChunks = (count + kScanChunk - 1U) / kScanChunk;
      parallelForEach(elements * scanChunks, workers, [&](std::size_t job) {
        const std::size_t element = job / scanChunks;
        const std::size_t first = blockBegin + (job % scanChunks) * kScanChunk;
        const std::size_t last = std::min(blockEnd, first + kScanChunk);
        std::vector<double> ranges, depths;
        for (std::size_t w = first; w < last; ++w) {
          ranges.push_back(trajectory[w].rangeMeters);
          depths.push_back(trajectory[w].depthMeters);
        }
        const auto blocks = impl_->rangeIndex(cache, element, query.residentGeneration);
        auto found = scanNormalCandidatesMulti(cache, element, ranges, depths, normalBlockViewOf(*blocks));
        for (std::size_t k = 0U; k < found.size(); ++k) {
          impl_->recordScan(found[k]);
          scans[element][first - blockBegin + k] = std::move(found[k]);
        }
      });
    }
    {
      std::scoped_lock lock(impl_->mutex);
      impl_->statistics.candidatePlanBuildSeconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - planBuildBegin).count();
      impl_->statistics.candidatePlanReuseCount += count * elements * (frequencies - 1U);
      if (fullScan) {
        impl_->statistics.candidatePlanPeakBytes =
            std::max(impl_->statistics.candidatePlanPeakBytes, sharedPlanBytes);
        impl_->statistics.candidatePlanBudgetOvershootCount +=
            sharedPlanBytes > queryOptions.candidatePlanBudgetBytes;
      }
    }

    SharedGeometryTables geometryTables(cache, queryOptions.geometryTableBudgetBytes);
    const std::size_t groups = elements * frequencies;
    const std::size_t minChunks = std::max<std::size_t>(1U, (std::max<std::size_t>(workers, 1U) + groups - 1U) / groups);
    const std::size_t chunks = std::max((count + kMaxChunkWaypoints - 1U) / kMaxChunkWaypoints,
                                        std::min(count, minChunks));
    const auto participating = parallelForEach<true>(groups * chunks, workers, [&](std::size_t job) {
      const std::size_t chunk = job % chunks;
      const std::size_t group = job / chunks;
      const std::size_t element = group / frequencies;
      const std::size_t f = group % frequencies;
      const std::size_t first = blockBegin + chunk * count / chunks;
      const std::size_t last = blockBegin + (chunk + 1U) * count / chunks;
      if (first == last) return;
      const double frequencyHz = frequenciesHz[f];
      Impl::QueryAccounting accounting(*impl_, queryOptions.collectDetailedStatistics, queryOptions.collectCacheLockTimings);
      std::vector<RayCentredArrivalCell> cells(last - first);
      for (std::size_t w = first; w < last; ++w) {
        auto& cell = cells[w - first];
        cell.range = trajectory[w].rangeMeters;
        cell.depth = trajectory[w].depthMeters;
        cell.scan = fullScan ? &fullScans[element] : &scans[element][w - blockBegin];
      }
      std::size_t kernelInputPoints = 0U;
      accumulateRayCentredHatArrivals(
          query, cache, element, frequencyHz, cells, kernelInputPoints,
          queryOptions.geometryTableBudgetBytes == 0U ? nullptr : &geometryTables,
          frequencies);

      std::size_t peakBytes = 0U;
      swift_ray::core::ArrivalAccumulationStatistics accumulation;
      for (std::size_t c = 0U; c < cells.size(); ++c) {
        const std::size_t w = first + c;
        const std::size_t storedCount = cells[c].stored.size();
        result.waypointArrivals[w].channelArrivals[f * elements + element].arrivals =
            materializeTrajectoryArrivals(cells[c].stored, trajectory[w].rangeMeters, frequencyHz);
        std::vector<swift_ray::core::Arrival>().swap(cells[c].stored);
        peakBytes = std::max(peakBytes, storedCount * sizeof(swift_ray::core::Arrival) +
                                            sizeof(std::vector<swift_ray::core::Arrival>));
        swift_ray::core::mergeArrivalAccumulationStatistics(accumulation, cells[c].statistics);
      }
      std::scoped_lock lock(impl_->mutex);
      impl_->statistics.kernelPointCount += kernelInputPoints;
      impl_->statistics.queryScratchPeakBytes = std::max(impl_->statistics.queryScratchPeakBytes, peakBytes);
      impl_->statistics.arrivalCapacityPerCell = swift_ray::core::planArrivalCapacity(1U).arrivalsPerCell;
      impl_->statistics.arrivalQueryCellCount += cells.size();
      swift_ray::core::mergeArrivalAccumulationStatistics(impl_->statistics.arrivalAccumulation, accumulation);
    });
    const auto geomSummary = geometryTables.summarize();
    std::scoped_lock lock(impl_->mutex);
    impl_->statistics.peakGroupedKernelWorkers =
        std::max(impl_->statistics.peakGroupedKernelWorkers, participating);
    impl_->statistics.geometryTableHitCount += geomSummary.hits;
    impl_->statistics.geometryTableBuildCount += geomSummary.builds;
    impl_->statistics.geometryTablePeakBytes = std::max(
        impl_->statistics.geometryTablePeakBytes, geomSummary.peak);
    impl_->statistics.geometryTableBuildSeconds += geomSummary.buildSeconds;
  }
  return result;
}

TrajectoryArrivalsResult ArrayGatherEngine::evaluateTrajectoryArrivals(
    const FlatFanCache& cache,
    const ReceiverArrayConfig& arrayConfig,
    const TargetTrajectory& trajectory,
    const std::vector<double>& frequenciesHz,
    std::size_t workerCount) const {
  const auto query = captureOptions();
  validateQueryInputs(trajectory, frequenciesHz);
  TrajectoryArrivalsResult result;
  const std::size_t totalPoints = trajectory.size();
  result.waypointArrivals.resize(totalPoints);
  if (totalPoints == 0U) return result;

  const std::size_t effectiveWorkers = resolveWorkerCount(workerCount);
  if (cartesianArrivalsGroupable(cache, trajectory, frequenciesHz))
    return evaluateGroupedTrajectoryArrivals(query, cache, arrayConfig, trajectory, frequenciesHz, effectiveWorkers);
  if (hatRayCentredArrivalsGroupable(cache, trajectory, frequenciesHz, query.values.arrivalReceiverRangesMeters))
    return evaluateGroupedHatRayCentredArrivals(query, cache, arrayConfig, trajectory, frequenciesHz, effectiveWorkers);
  const std::size_t numSegments = std::min(effectiveWorkers, totalPoints);

  if (numSegments <= 1U) {
    for (std::size_t i = 0U; i < totalPoints; ++i) {
      result.waypointArrivals[i] = evaluateTargetArrivalsWithOptions(
          query, cache, arrayConfig, trajectory[i], frequenciesHz);
    }
    return result;
  }

  const std::size_t quotient = totalPoints / numSegments;
  const std::size_t remainder = totalPoints % numSegments;

  std::vector<std::exception_ptr> failures(numSegments);
  // Destruction order must join workers before releasing their error slots.
  std::vector<std::jthread> workers;
  workers.reserve(numSegments);

  for (std::size_t w = 0U; w < numSegments; ++w) {
    const std::size_t startIdx = w * quotient + std::min(w, remainder);
    const std::size_t count = quotient + (w < remainder ? 1U : 0U);
    const std::size_t endIdx = startIdx + count;

    workers.emplace_back([&, w, startIdx, endIdx]() {
      try {
      for (std::size_t i = startIdx; i < endIdx; ++i) {
        result.waypointArrivals[i] = evaluateTargetArrivalsWithOptions(
            query, cache, arrayConfig, trajectory[i], frequenciesHz);
      }
      } catch (...) { failures[w] = std::current_exception(); }
    });
  }

  workers.clear();
  for (const auto& failure : failures) if (failure) std::rethrow_exception(failure);

  return result;
}

}  // namespace swift_ray::trajectory
