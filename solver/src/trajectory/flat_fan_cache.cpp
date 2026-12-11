#include "swift_ray/trajectory/flat_fan_cache.hpp"
#include "swift_ray/trajectory/gather_range_bounds.hpp"
#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/frequency_activity_limit.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <limits>
#include <mutex>
#include <new>
#include <numbers>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "swift_ray/core/field/frequency_projector.hpp"
#include "swift_ray/core/numerics/floating_spacing.hpp"
#include "swift_ray/core/field/beam_epsilon.hpp"
#include "swift_ray/core/field/influence_work.hpp"
#include "swift_ray/core/model/launch_fan_planner.hpp"
#include "swift_ray/core/model/sound_speed_evaluator.hpp"
#include "swift_ray/core/ray/geometry_tracer.hpp"

namespace swift_ray::trajectory {
namespace {

std::uint64_t nextGeometryGeneration() noexcept {
  static std::atomic<std::uint64_t> generation{1U};
  return generation.fetch_add(1U, std::memory_order_relaxed);
}

void validateBeam(const GatherBeamConfiguration& beam, const swift_ray::core::LaunchFanPlan& launchFanPlan) {
  if (beam.fixedImageNormals && (beam.family != swift_ray::core::BeamFamily::CervenyGaussian ||
      beam.coordinates != swift_ray::core::CervenyCoordinateSystem::RayCentered))
    throw std::invalid_argument("fixed image normals require ray-centered Cerveny");
  if (beam.canonicalWkbSourcePhase && (beam.family != swift_ray::core::BeamFamily::CervenyGaussian ||
      beam.widthMode != swift_ray::core::BeamWidthMode::Wkb))
    throw std::invalid_argument("canonical WKB source phase requires Cerveny Wkb");
  switch (beam.family) {
    case swift_ray::core::BeamFamily::GeometricHat:
    case swift_ray::core::BeamFamily::CervenyGaussian: break;
    case swift_ray::core::BeamFamily::GeometricGaussian:
      if (beam.coordinates != swift_ray::core::CervenyCoordinateSystem::Cartesian)
        throw std::invalid_argument("Gaussian B Gather requires Cartesian coordinates");
      break;
    default: throw std::invalid_argument("unsupported Gather beam family");
  }
  if (beam.coordinates != swift_ray::core::CervenyCoordinateSystem::Cartesian &&
      beam.coordinates != swift_ray::core::CervenyCoordinateSystem::RayCentered)
    throw std::invalid_argument("unsupported Gather coordinates");
  if (beam.family == swift_ray::core::BeamFamily::CervenyGaussian) {
    if (beam.imageCount < 1 || beam.imageCount > 3 || beam.beamWindow <= 0)
      throw std::invalid_argument("invalid Gather Cerveny image/window configuration");
    // Validate mode, epsilon and loop range before tracing any geometry.
    static_cast<void>(swift_ray::core::pickBeamEpsilon(beam.widthMode, 1.0, 1500.0,
        0.0, 0.1, launchFanPlan.launchAngleStep, beam.loopRangeMeters,
        beam.epsilonMultiplier));
  }
}

// Content equivalence is exact. The converted N² geometry nodes are trace
// inputs. Other attenuation and uniform boundary acoustics are physics inputs;
// frozen long materials are checked separately before rebinding.
TraceSignature makeTraceSignature(const swift_ray::core::Environment& environment,
    const swift_ray::core::IntegratorSettings& integrator,
    const swift_ray::core::LaunchFanPlan& fan, const ReceiverArrayConfig& array,
    swift_ray::core::BoundaryCurvatureMode curvature) {
  TraceSignature result;
  const auto integer = [&](auto value) { result.words.push_back(static_cast<std::uint64_t>(value)); };
  const auto real = [&](double value) { result.words.push_back(std::bit_cast<std::uint64_t>(value)); };
  integer(2U); // trace schema, including fixed unit point source and dynamic PQ equations
  const auto& profile = environment.soundSpeedProfile();
  integer(profile.interpolationKind()); integer(profile.points().size());
  for (const auto& p : profile.points()) { real(p.depth); real(p.soundSpeed); real(p.density); }
  if (profile.interpolationKind() == swift_ray::core::SspInterpolationKind::N2Linear) {
    const auto& imaginary = profile.geometryImaginarySpeeds();
    // The tracer uses real N² arithmetic for an empty or all-zero vector.
    const bool complexGeometry =
        std::any_of(imaginary.begin(), imaginary.end(), [](double speed) { return speed != 0.0; });
    integer(complexGeometry);
    if (complexGeometry)
      for (double speed : imaginary) real(speed);
  }
  integer(bool(profile.quadrilateralGrid()));
  if (const auto& grid = profile.quadrilateralGrid()) {
    integer(grid->depthCount); integer(grid->rangeCount);
    integer(grid->rangesMeters.size()); for (auto r : grid->rangesMeters) real(r);
    integer(grid->speedsDepthMajor.size()); for (auto c : grid->speedsDepthMajor) real(c);
  }
  for (const auto* boundary : {&environment.seaSurface(), &environment.seabed()}) {
    const auto& g = boundary->geometry();
    integer(g.orientation()); integer(g.interpolationKind()); integer(g.isFlat());
    real(g.referenceDepth()); integer(g.nodes().size());
    for (auto p : g.nodes()) { real(p.range); real(p.depth); }
  }
  real(integrator.stepLength); real(integrator.rangeLimit); real(integrator.depthLimit);
  integer(integrator.maximumRayPoints); integer(curvature);
  integer(array.elementDepthsMeters.size()); for (auto depth : array.elementDepthsMeters) real(depth);
  integer(fan.launchAngles.size()); for (auto angle : fan.launchAngles) real(angle);
  real(fan.launchAngleStep);
  return result;
}

bool sameAttenuation(const swift_ray::core::RawAttenuation& a, const swift_ray::core::RawAttenuation& b) {
  return a.value == b.value && a.unit == b.unit && a.referenceFrequency == b.referenceFrequency &&
      a.powerLawExponent == b.powerLawExponent && a.transitionFrequency == b.transitionFrequency &&
      a.volumeModel == b.volumeModel;
}
bool sameMaterial(const swift_ray::core::AcousticMaterial& a, const swift_ray::core::AcousticMaterial& b) {
  return a.compressionalSoundSpeed == b.compressionalSoundSpeed && a.shearSoundSpeed == b.shearSoundSpeed &&
      a.density == b.density && sameAttenuation(a.compressionalAttenuation, b.compressionalAttenuation) &&
      sameAttenuation(a.shearAttenuation, b.shearAttenuation);
}
bool sameFrozenMaterials(const swift_ray::core::BoundaryModel& a, const swift_ray::core::BoundaryModel& b) {
  if (a.hasRangeDependentMaterials() != b.hasRangeDependentMaterials()) return false;
  if (!a.hasRangeDependentMaterials()) return true;
  if (a.kind() != b.kind() || a.geometry().segmentCount() != b.geometry().segmentCount()) return false;
  for (std::size_t i = 0; i < a.geometry().segmentCount(); ++i)
    if (!sameMaterial(a.materialAtSegment(i), b.materialAtSegment(i)) ||
        a.materialAttenuationDepthAtSegment(i) != b.materialAttenuationDepthAtSegment(i)) return false;
  return true;
}

bool crosses(double previous, double current) noexcept {
  return (current <= 0.0 && previous > 0.0) ||
         (current >= 0.0 && previous < 0.0);
}

void packRayPath(
    const swift_ray::core::RayPath& path,
    double sourceDepth,
    double sourceSoundSpeed,
    double sourceDepthGradient,
    std::vector<FlatRayInfo>& rays,
    std::vector<FlatRayStep>& stepsPool,
    AbsorptionPayload& absorption,
    std::vector<Q1Payload>& q1,
    std::vector<PQBasisPayload>& pq,
    std::vector<GeometricPointMetadata>& metadata,
    bool fullPQ, bool retainMetadata, bool retainQuadrature) {
  if (path.points.empty() ||
      path.points.size() - 1U != path.steps.size() + path.events.size()) {
    throw std::runtime_error(
        "Cannot pack ray path without one propagation step or reflection "
        "event per point transition.");
  }

  auto& eventsPool = absorption.events;
  FlatRayInfo rayInfo{
      .launchAngle = path.launchAngle,
      .sourceDepth = sourceDepth,
      .sourceSoundSpeed = sourceSoundSpeed,
      .sourceDepthGradient = sourceDepthGradient,
      .stepOffset = stepsPool.size(),
      .stepCount = path.points.size(),
      .eventOffset = eventsPool.size(),
      .eventCount = path.events.size(),
      .quadratureOffset = absorption.steps.size(),
      .quadratureCount = path.steps.size(),
      .terminationReason = path.terminationReason,
  };

  // quadratureCount stays the number of ordinary steps even when they are not stored (projectionView reports it).
  if (retainQuadrature) {
    for (const auto& q : path.steps) {
      if (!std::isfinite(q.startWeight) || !std::isfinite(q.midpointWeight) ||
          q.startWeight < 0.0 || q.midpointWeight < 0.0) {
        throw swift_ray::core::ValidationError(
            "projection quadrature weights must be finite and non-negative");
      }
    }
    absorption.steps.insert(absorption.steps.end(), path.steps.begin(), path.steps.end());
  }
  {
    std::size_t previousEventIndex = 0U;
    bool havePreviousEvent = false;
    for (const auto& ev : path.events) {
      if (ev.rayPointIndex >= path.points.size() - 1U) {
        throw swift_ray::core::ValidationError(
            "projection reflection event index is out of range");
      }
      if (havePreviousEvent && ev.rayPointIndex <= previousEventIndex) {
        throw swift_ray::core::ValidationError(
            "projection reflection events must be strictly ordered");
      }
      previousEventIndex = ev.rayPointIndex;
      havePreviousEvent = true;
    }
  }
  eventsPool.insert(eventsPool.end(), path.events.begin(), path.events.end());

  // Pack steps and, for Cartesian geometric hat, the per-segment metadata of its kernel (see GeometricPointMetadata):
  // the kernel skips micro segments (shorter than 1000 ulp of the right range) without advancing the range it compares
  // with or its caustic state, so a segment after a skipped one is credited from the last kept right point and its
  // caustic phase counts q sign changes between the left points of kept segments only.
  double kernelPhase = 0.0;
  double kernelPreviousQ = path.points.front().dynamicQ[0U];
  // The range interval of each segment comes from the traversal the range index uses (one rule for both).
  GatherRangeBounds traversal(swift_ray::core::BeamFamily::GeometricHat, path.points.front().position.range);
  std::size_t eventIdx = 0U;
  uint32_t topCount = 0U;
  uint32_t bottomCount = 0U;
  for (std::size_t ptIdx = 0U; ptIdx < path.points.size(); ++ptIdx) {
    const auto& pt = path.points[ptIdx];
    // Every kernel requires finite geometry on the points it walks; the Gather candidate paths read only some of them,
    // so a frozen ray is checked whole, once.
    if (!swift_ray::core::isFinite(pt.position) || !swift_ray::core::isFinite(pt.slowness) ||
        !std::isfinite(pt.soundSpeed) || pt.soundSpeed <= 0.0 || !std::isfinite(pt.realTravelTime) ||
        !std::isfinite(pt.dynamicQ[0U]) || !std::isfinite(pt.dynamicQ[1U]) ||
        !std::isfinite(pt.dynamicP[0U]) || !std::isfinite(pt.dynamicP[1U]))
      throw swift_ray::core::ValidationError("frozen ray geometry contains an invalid point");

    while (eventIdx < path.events.size() &&
           path.events[eventIdx].rayPointIndex < ptIdx) {
      if (path.events[eventIdx].boundary ==
          swift_ray::core::ReflectionBoundary::SeaSurface) {
        ++topCount;
      } else {
        ++bottomCount;
      }
      ++eventIdx;
    }

    if (retainMetadata && ptIdx > 0U) {
      // The segment (ptIdx - 1, ptIdx), recorded at its left point.
      const auto& prevPt = path.points[ptIdx - 1U];
      GeometricPointMetadata& segment = metadata.back();
      if (!traversal.advance(prevPt.position, pt.position)) {   // a micro segment the kernel skips
        segment = {kernelPhase, std::numeric_limits<double>::quiet_NaN(), topCount, bottomCount};
      } else {
        if (crosses(kernelPreviousQ, prevPt.dynamicQ[0U])) kernelPhase += std::numbers::pi / 2.0;
        kernelPreviousQ = prevPt.dynamicQ[0U];
        segment = {kernelPhase, traversal.lastLeftRange(), topCount, bottomCount};
      }
    }

    stepsPool.push_back(FlatRayStep{
        .position = pt.position,
        .slowness = pt.slowness,
        .soundSpeed = pt.soundSpeed,
        .realTravelTime = pt.realTravelTime,
    });
    if (fullPQ) pq.push_back({pt.dynamicP, pt.dynamicQ});
    else q1.push_back({pt.dynamicQ[0]});
    // The last point starts no segment: its range interval is empty.
    if (retainMetadata)
      metadata.push_back({kernelPhase, std::numeric_limits<double>::quiet_NaN(), topCount, bottomCount});

  }

  rays.push_back(rayInfo);
}

}  // namespace

void validateProjectedPoints(std::span<const swift_ray::core::RayFrequencyPoint> points, bool previousActive) {
  for (const auto& point : points) {
    if (!std::isfinite(point.amplitude) || point.amplitude < 0.0 || !std::isfinite(point.reflectionPhase) ||
        !std::isfinite(point.complexTravelTime.real()) || !std::isfinite(point.complexTravelTime.imag()))
      throw swift_ray::core::ValidationError("Gather frequency point is invalid");
    if (point.active && !previousActive)
      throw swift_ray::core::ValidationError("Gather active prefix must be contiguous");
    previousActive = point.active;
  }
}

void FlatFanCache::validateSourceSupport(
    const swift_ray::core::Environment& environment,
    const ReceiverArrayConfig& arrayConfig,
    const std::vector<GatherBeamConfiguration>& modes) {
  if (!std::any_of(modes.begin(), modes.end(),
                   [](const auto& mode) { return mode.canonicalWkbSourcePhase; }))
    return;

  swift_ray::core::GeometrySspEvaluator ssp(environment.soundSpeedProfile());
  for (const double sourceDepth : arrayConfig.elementDepthsMeters) {
    const auto sample = ssp.evaluate(swift_ray::core::Vec2{0.0, sourceDepth}, 0U);
    if (sample.soundSpeedGradient.depth != 0.0)
      throw std::invalid_argument(
          "canonical WKB phase currently requires zero source depth gradient");
  }
}

FlatFanCache FlatFanCache::build(
    const swift_ray::core::Environment& environment,
    const swift_ray::core::IntegratorSettings& integrator,
    const swift_ray::core::LaunchFanPlan& launchFanPlan,
    const ReceiverArrayConfig& arrayConfig,
    swift_ray::core::BoundaryCurvatureMode curvatureMode,
    std::size_t workerCount, GatherBeamConfiguration beam, bool retainAbsorptionQuadrature,
    std::optional<TailLimit> tailLimit) {
  return buildMultiMode(environment, integrator, launchFanPlan, arrayConfig,
                        {beam}, curvatureMode, workerCount, retainAbsorptionQuadrature, std::move(tailLimit));
}

bool FlatFanCache::waterColumnLossless(const swift_ray::core::Environment& environment) {
  const auto& profile = environment.soundSpeedProfile();
  if (environment.volumeAttenuation().model != swift_ray::core::VolumeAttenuationModel::None) return false;
  if (profile.interpolationKind() == swift_ray::core::SspInterpolationKind::Quadrilateral) return false;
  if (!profile.geometryImaginarySpeeds().empty()) return false;
  return std::all_of(profile.points().begin(), profile.points().end(), [](const swift_ray::core::SoundSpeedPoint& point) {
    return point.attenuation.value == 0.0 &&
           point.attenuation.volumeModel == swift_ray::core::VolumeAttenuationModel::None;
  });
}

FlatFanCache FlatFanCache::buildMultiMode(
    const swift_ray::core::Environment& environment,
    const swift_ray::core::IntegratorSettings& integrator,
    const swift_ray::core::LaunchFanPlan& launchFanPlan,
    const ReceiverArrayConfig& arrayConfig,
    const std::vector<GatherBeamConfiguration>& modes,
    swift_ray::core::BoundaryCurvatureMode curvatureMode, std::size_t workerCount,
    bool retainQuadrature, std::optional<TailLimit> tailLimit) {
  return buildMultiModeImpl(environment, integrator, launchFanPlan, arrayConfig,
                            modes, curvatureMode, workerCount, retainQuadrature,
                            std::move(tailLimit), nullptr);
}

FlatFanCache FlatFanCache::buildMultiModeImpl(
    const swift_ray::core::Environment& environment,
    const swift_ray::core::IntegratorSettings& integrator,
    const swift_ray::core::LaunchFanPlan& launchFanPlan,
    const ReceiverArrayConfig& arrayConfig,
    const std::vector<GatherBeamConfiguration>& modes,
    swift_ray::core::BoundaryCurvatureMode curvatureMode, std::size_t workerCount,
    bool retainQuadrature, std::optional<TailLimit> tailLimit,
    const ParallelBuildHooks* hooks) {
  if (modes.empty()) throw std::invalid_argument("Gather modes must not be empty");
  std::unique_ptr<swift_ray::core::FrequencyActivityLimit> activityLimit;
  if (tailLimit) {
    if (tailLimit->frequenciesHz.empty())
      throw std::invalid_argument("A tail limit needs at least one frequency");
    // The source amplitude of a projection never exceeds the limit's, so this bound only delays the stop.
    const double amplitude = tailLimit->sourceAmplitude;
    if (!std::isfinite(amplitude) || amplitude < 0.0)
      throw std::invalid_argument("Tail limit source amplitude must be finite and non-negative");
    activityLimit = std::make_unique<swift_ray::core::FrequencyActivityLimit>(
        environment, tailLimit->frequenciesHz, [amplitude](double) { return amplitude; });
  }
  for (const auto& beam : modes) validateBeam(beam, launchFanPlan);
  const auto& beam = modes.front();
  if (arrayConfig.elementCount() == 0U) {
    throw std::runtime_error("Cannot build FlatFanCache with empty receiver array.");
  }
  validateSourceSupport(environment, arrayConfig, modes);

  const std::size_t effectiveWorkers = workerCount == 0U ? 1U : workerCount;

  FlatFanCache cache;
  auto storage = std::make_shared<GeometryStorage>();
  cache.geometry_ = storage;
  storage->generation = nextGeometryGeneration();
  storage->tailLimit = std::move(tailLimit);
  // Kept sorted: every projection call checks its frequency against this set.
  if (storage->tailLimit) std::sort(storage->tailLimit->frequenciesHz.begin(), storage->tailLimit->frequenciesHz.end());
  cache.physicsGeneration_ = nextGeometryGeneration();
  storage->integrator = integrator;
  storage->curvature = curvatureMode;
  storage->array = arrayConfig;
  storage->declaredModes = modes;
  storage->signature = makeTraceSignature(environment, integrator, launchFanPlan, arrayConfig, curvatureMode);
  cache.environment_ = environment;
  cache.beam_ = beam;
  cache.configuredStepLength_ = integrator.stepLength;
  const bool fullPQ = std::any_of(modes.begin(), modes.end(), [](const auto& m) { return m.family == swift_ray::core::BeamFamily::CervenyGaussian; });
  storage->fullPQ_ = fullPQ;
  const bool retainMetadata = std::any_of(modes.begin(), modes.end(), [](const auto& m) {
    return m.family == swift_ray::core::BeamFamily::GeometricHat &&
           m.coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian;
  });
  storage->capabilities = {1U, fullPQ, retainMetadata, retainQuadrature};
  cache.projector_ = std::make_shared<swift_ray::core::FrequencyProjector>(environment);
  storage->launchFanPlan_ = launchFanPlan;

  swift_ray::core::GeometrySspEvaluator ssp(environment.soundSpeedProfile());

  {
    // Reserve the shared pools once for the whole array from the tracer's own per-ray estimate (every element
    // traces the same fan, only the source depth differs), instead of growing them geometrically or copying them
    // to a larger block after the first element. Reserved pages are not touched until written; an estimate that
    // proves too small only costs the usual growth, one that is far too large is released by the trim below.
    const swift_ray::core::Source firstSource{.depth = arrayConfig.elementDepthsMeters.front(), .amplitude = 1.0};
    const auto estimate = swift_ray::core::GeometryTracer(environment, integrator, curvatureMode)
                              .estimateFanStorage(firstSource, launchFanPlan.launchAngles);
    const std::size_t elements = arrayConfig.elementCount();
    const auto reserveFor = [elements](auto& pool, std::size_t perElement) {
      if (perElement == 0U) return;
      try {
        pool.reserve(perElement * elements);
      } catch (const std::bad_alloc&) {
      } catch (const std::length_error&) {
      }
    };
    reserveFor(storage->rays_, launchFanPlan.launchAngles.size());
    reserveFor(storage->stepsPool_, estimate.points);
    if (retainQuadrature) reserveFor(storage->absorption_.steps, estimate.points);
    reserveFor(storage->absorption_.events, estimate.events);
    if (fullPQ) reserveFor(storage->pqPool_, estimate.points);
    else reserveFor(storage->q1Pool_, estimate.points);
    if (retainMetadata) reserveFor(storage->geometricMetadata_, estimate.points);
  }

  for (std::size_t srcIdx = 0U; srcIdx < arrayConfig.elementCount(); ++srcIdx) {
    const double sourceDepth = arrayConfig.elementDepthsMeters[srcIdx];
    const swift_ray::core::SoundSpeedSample srcSample =
        ssp.evaluate(swift_ray::core::Vec2{0.0, sourceDepth}, 0U);
    const double sourceSoundSpeed = srcSample.soundSpeed;

    SourceFanRange fanRange{
        .sourceDepth = sourceDepth,
        .sourceSoundSpeed = sourceSoundSpeed,
        .launchAngleStep = launchFanPlan.launchAngleStep,
        .rayOffset = storage->rays_.size(),
        .rayCount = launchFanPlan.launchAngles.size(),
        .stepOffset = storage->stepsPool_.size(),
        .stepCount = 0U,
        .eventOffset = storage->absorption_.events.size(),
        .eventCount = 0U,
    };

    const swift_ray::core::Source source{.depth = sourceDepth, .amplitude = 1.0};
    const std::size_t launchCount = launchFanPlan.launchAngles.size();
    const std::size_t nWorkers = std::min(effectiveWorkers, launchCount);

    if (nWorkers <= 1U) {
      // Default purely serial ray tracing path: stream directly into pools (zero allPaths overhead)
      swift_ray::core::GeometryTracer tracer(environment, integrator, curvatureMode);
      constexpr std::size_t kGroup = 16U;
      std::array<swift_ray::core::RayPath, kGroup> group;
      for (std::size_t first = 0U; first < launchCount; first += kGroup) {
        const std::size_t count = std::min(kGroup, launchCount - first);
        tracer.traceFan(source, std::span<const double>(launchFanPlan.launchAngles).subspan(first, count),
                        std::span<swift_ray::core::RayPath>(group.data(), count), activityLimit.get());
        for (std::size_t k = 0U; k < count; ++k) {
          packRayPath(group[k], sourceDepth, sourceSoundSpeed, srcSample.soundSpeedGradient.depth,
                      storage->rays_, storage->stepsPool_, storage->absorption_,
                      storage->q1Pool_, storage->pqPool_, storage->geometricMetadata_, fullPQ, retainMetadata,
                      retainQuadrature);
          fanRange.stepCount += storage->rays_.back().stepCount;
          fanRange.eventCount += storage->rays_.back().eventCount;
        }
      }
    } else {
      // Parallel ray tracing: workers claim blocks of launch angles in launch order (so the load stays balanced
      // although steep rays are far longer than flat ones), trace and pack a block into block-local flat pools,
      // and whichever worker finds the next block in launch order ready appends it to the shared pools. The
      // appending is serialized by a mutex but overlaps with the tracing of the other workers; the pool layout is
      // the same as appending each ray in launch order.
      constexpr std::size_t kBlockRays = 16U;
      constexpr std::size_t kBacklogPerWorker = 8U;  // traced-but-unmerged blocks a worker may run ahead
      struct Block {
        std::vector<FlatRayInfo> rays;
        std::vector<FlatRayStep> steps;
        AbsorptionPayload absorption;
        std::vector<Q1Payload> q1;
        std::vector<PQBasisPayload> pq;
        std::vector<GeometricPointMetadata> metadata;
        std::atomic<bool> ready{false};
      };
      const std::size_t blockCount = (launchCount + kBlockRays - 1U) / kBlockRays;
      std::vector<Block> blocks(blockCount);
      std::atomic<std::size_t> nextBlock{0U};
      std::atomic<std::size_t> mergedBlocks{0U};
      std::atomic<bool> aborted{false};
      std::mutex mergeMutex;
      std::mutex failureMutex;
      std::exception_ptr failure;

      const auto appendBlock = [&](Block& block) {
        const std::size_t baseStepOffset = storage->stepsPool_.size();
        const std::size_t baseEventOffset = storage->absorption_.events.size();
        const std::size_t baseQuadratureOffset = storage->absorption_.steps.size();
        for (auto& r : block.rays) {
          r.stepOffset += baseStepOffset;
          r.eventOffset += baseEventOffset;
          r.quadratureOffset += baseQuadratureOffset;
          storage->rays_.push_back(r);
          fanRange.stepCount += r.stepCount;
          fanRange.eventCount += r.eventCount;
        }
        if (hooks && hooks->beforeAppendSteps) hooks->beforeAppendSteps(storage->stepsPool_);
        storage->stepsPool_.insert(storage->stepsPool_.end(), block.steps.begin(), block.steps.end());
        storage->absorption_.events.insert(storage->absorption_.events.end(),
                                           std::make_move_iterator(block.absorption.events.begin()),
                                           std::make_move_iterator(block.absorption.events.end()));
        storage->absorption_.steps.insert(storage->absorption_.steps.end(), block.absorption.steps.begin(),
                                          block.absorption.steps.end());
        storage->q1Pool_.insert(storage->q1Pool_.end(), block.q1.begin(), block.q1.end());
        storage->pqPool_.insert(storage->pqPool_.end(), block.pq.begin(), block.pq.end());
        storage->geometricMetadata_.insert(storage->geometricMetadata_.end(), block.metadata.begin(),
                                           block.metadata.end());
        // Free the block's buffers now rather than at the end of the element.
        std::vector<FlatRayInfo>().swap(block.rays);
        std::vector<FlatRayStep>().swap(block.steps);
        std::vector<swift_ray::core::StepQuadrature>().swap(block.absorption.steps);
        std::vector<FlatReflectionEvent>().swap(block.absorption.events);
        std::vector<Q1Payload>().swap(block.q1);
        std::vector<PQBasisPayload>().swap(block.pq);
        std::vector<GeometricPointMetadata>().swap(block.metadata);
      };

      // Appends every block that is ready in launch order. Returns without waiting if another thread is merging.
      const auto mergeReady = [&] {
        while (true) {
          std::unique_lock lock(mergeMutex, std::try_to_lock);
          if (!lock.owns_lock() || aborted.load(std::memory_order_relaxed)) return;
          std::size_t merged = mergedBlocks.load(std::memory_order_relaxed);
          try {
            while (merged < blockCount && blocks[merged].ready.load(std::memory_order_acquire)) {
              appendBlock(blocks[merged]);
              ++merged;
              mergedBlocks.store(merged, std::memory_order_release);
            }
          } catch (...) {
            // A failed append may have changed some pools. Stop other mergers
            // before the lock is released and discard the whole build.
            aborted.store(true, std::memory_order_relaxed);
            throw;
          }
          lock.unlock();
          // A block that became ready while this thread held the lock was left to us by its (failed) try_lock.
          if (merged >= blockCount || !blocks[merged].ready.load(std::memory_order_acquire)) return;
        }
      };

      const auto work = [&] {
        try {
          swift_ray::core::GeometryTracer tracer(environment, integrator, curvatureMode);
          std::array<swift_ray::core::RayPath, kBlockRays> group;
          while (!aborted.load(std::memory_order_relaxed)) {
            const std::size_t b = nextBlock.fetch_add(1U, std::memory_order_relaxed);
            if (b >= blockCount) break;
            // Bound the traced-but-unmerged backlog; while waiting, help merging.
            while (b >= mergedBlocks.load(std::memory_order_acquire) + kBacklogPerWorker * nWorkers &&
                   !aborted.load(std::memory_order_relaxed)) {
              mergeReady();
              std::this_thread::yield();
            }
            if (aborted.load(std::memory_order_relaxed)) break;
            const std::size_t first = b * kBlockRays;
            const std::size_t count = std::min(kBlockRays, launchCount - first);
            tracer.traceFan(source, std::span<const double>(launchFanPlan.launchAngles).subspan(first, count),
                            std::span<swift_ray::core::RayPath>(group.data(), count), activityLimit.get());
            std::size_t points = 0U, quadrature = 0U, events = 0U;
            for (std::size_t k = 0U; k < count; ++k) {
              points += group[k].points.size();
              quadrature += group[k].steps.size();
              events += group[k].events.size();
            }
            Block& block = blocks[b];
            block.rays.reserve(count);
            block.steps.reserve(points);
            if (retainQuadrature) block.absorption.steps.reserve(quadrature);
            block.absorption.events.reserve(events);
            if (fullPQ) block.pq.reserve(points);
            else block.q1.reserve(points);
            if (retainMetadata) block.metadata.reserve(points);
            for (std::size_t k = 0U; k < count; ++k) {
              packRayPath(group[k], sourceDepth, sourceSoundSpeed, srcSample.soundSpeedGradient.depth,
                          block.rays, block.steps, block.absorption, block.q1, block.pq, block.metadata,
                          fullPQ, retainMetadata, retainQuadrature);
            }
            if (hooks && hooks->onBlockPacked) hooks->onBlockPacked(b);
            block.ready.store(true, std::memory_order_release);
            mergeReady();
          }
        } catch (...) {
          const std::lock_guard<std::mutex> lock(failureMutex);
          if (!failure) failure = std::current_exception();
          aborted.store(true, std::memory_order_relaxed);
        }
      };

      {
        std::vector<std::jthread> workers;
        workers.reserve(nWorkers);
        for (std::size_t w = 0U; w < nWorkers; ++w) workers.emplace_back(work);
      }  // joins
      if (failure) {
        if (hooks && hooks->afterFailedBuildJoin) hooks->afterFailedBuildJoin(mergeMutex);
        std::rethrow_exception(failure);
      }
      mergeReady();  // blocks whose merge was left to a thread that had already finished
      if (mergedBlocks.load() != blockCount)
        throw std::logic_error("FlatFanCache parallel build left unmerged ray blocks");
    }
    storage->sourceRanges_.push_back(fanRange);

    if (srcIdx == 0U && arrayConfig.elementCount() > 1U) {
      // The elements trace the same fan from other depths, so their pools are about as large as the first
      // one's: reserve once instead of doubling (and copying) the pools again for every element.
      const std::size_t elements = arrayConfig.elementCount();
      const auto reserveForAll = [elements](auto& pool) {
        const std::size_t size = pool.size();
        if (size != 0U && pool.capacity() < size * elements) pool.reserve(size * elements + size * elements / 16U);
      };
      reserveForAll(storage->rays_);
      reserveForAll(storage->stepsPool_);
      reserveForAll(storage->q1Pool_);
      reserveForAll(storage->pqPool_);
      reserveForAll(storage->geometricMetadata_);
      reserveForAll(storage->absorption_.steps);
      reserveForAll(storage->absorption_.events);
    }
  }

  // Reserved capacity that was never written is not resident, so slack costs address space only, while
  // shrink_to_fit copies the whole pool: it touches every page of a second buffer and leaves the freed one
  // resident (the allocator does not return it), which is a multi-hundred-megabyte loss for the quadrature pool
  // (reserved by point count, but a reflection transition has no quadrature step). Only slack of more than half
  // the pool, which an estimate this close to the tracer's own cannot produce, is still returned.
  const auto trim = [](auto& pool) {
    if (pool.capacity() - pool.size() > pool.size() / 2U) pool.shrink_to_fit();
  };
  trim(storage->rays_);
  trim(storage->stepsPool_);
  trim(storage->q1Pool_);
  trim(storage->pqPool_);
  trim(storage->geometricMetadata_);
  trim(storage->absorption_.steps);
  trim(storage->absorption_.events);
  cache.tracedRayCount_ = storage->rays_.size();
  return cache;
}

FlatFanCache FlatFanCache::build(
    const swift_ray::core::SimulationCase& simulationCase,
    const ReceiverArrayConfig& arrayConfig,
    std::size_t workerCount, GatherBeamConfiguration beam) {
  if (simulationCase.sourceCount() != 1U ||
      simulationCase.sourceGeometry() != swift_ray::core::SourceGeometry::Point ||
      simulationCase.sourceBeamPattern().isDirectional() ||
      simulationCase.fieldComponent() != swift_ray::core::FieldComponent::Pressure ||
      simulationCase.runMode() != swift_ray::core::SimulationRunMode::Coherent)
    throw std::invalid_argument("Gather SimulationCase requires one omnidirectional point source and coherent pressure");
  beam.family = simulationCase.beamFamily();
  beam.coordinates = simulationCase.cervenyCoordinateSystem();
  beam.widthMode = simulationCase.beamWidthMode();
  auto cache = build(simulationCase.environment(), simulationCase.integrator(),
               simulationCase.launchFanPlan(), arrayConfig,
               simulationCase.traceCurvatureMode(), workerCount, beam);
  cache.sourceAmplitude_ = simulationCase.source().amplitude;
  return cache;
}

bool FlatFanCache::traceCompatible(const swift_ray::core::Environment& environment,
    const swift_ray::core::IntegratorSettings& integrator, const swift_ray::core::LaunchFanPlan& fan,
    const ReceiverArrayConfig& array, swift_ray::core::BoundaryCurvatureMode curvature) const {
  return geometry_->signature == makeTraceSignature(environment, integrator, fan, array, curvature);
}

void FlatFanCache::requireTailLimit(double frequencyHz, double sourceAmplitude) const {
  if (!geometry_->tailLimit) return;
  const TailLimit& limit = *geometry_->tailLimit;
  if (sourceAmplitude > limit.sourceAmplitude)
    throw std::invalid_argument(
        "Source amplitude exceeds the one the traced ray tails were limited for; rebuild the geometry");
  if (!std::binary_search(limit.frequenciesHz.begin(), limit.frequenciesHz.end(), frequencyHz))
    throw std::invalid_argument(
        "Frequency is not one the traced ray tails were limited for; rebuild the geometry with it");
}

FlatFanCache FlatFanCache::rebindPhysics(const swift_ray::core::Environment& environment) const {
  if (geometry_->tailLimit)
    throw std::invalid_argument("Physics rebinding is not possible once ray tails were limited; rebuild geometry");
  if (!geometry_->capabilities.absorptionQuadrature)
    throw std::invalid_argument("Physics rebinding requires retained absorption quadrature; rebuild geometry");
  if (!traceCompatible(environment, geometry_->integrator, geometry_->launchFanPlan_, geometry_->array, geometry_->curvature))
    throw std::invalid_argument("Trace inputs changed; rebuild geometry");
  FlatFanCache result = *this;
  if (!sameFrozenMaterials(environment_.seaSurface(), environment.seaSurface()) ||
      !sameFrozenMaterials(environment_.seabed(), environment.seabed())) {
    auto events = std::make_shared<std::vector<FlatReflectionEvent>>(eventsPool());
    for (auto& event : *events) {
      const auto& boundary = event.boundary == swift_ray::core::ReflectionBoundary::SeaSurface
          ? environment.seaSurface() : environment.seabed();
      if (boundary.kind() == swift_ray::core::BoundaryKind::AcousticHalfSpace &&
          boundary.hasRangeDependentMaterials()) {
        event.longMaterialOverride = swift_ray::core::FrozenBoundaryMaterial{
            boundary.materialAtSegment(event.boundarySegmentIndex),
            boundary.materialAttenuationDepthAtSegment(event.boundarySegmentIndex)};
      } else {
        event.longMaterialOverride.reset();
      }
    }
    result.reboundEvents_ = std::move(events);
  }
  result.environment_ = environment;
  result.physicsGeneration_ = nextGeometryGeneration();
  result.tracedRayCount_ = 0;
  result.projector_ = std::make_shared<swift_ray::core::FrequencyProjector>(environment);
  result.clearPreparedFrequencies();
  return result;
}

FlatFanCache FlatFanCache::withSourceAmplitude(double amplitude) const {
  if (!std::isfinite(amplitude) || amplitude < 0.0)
    throw std::invalid_argument("Gather source amplitude must be finite and non-negative");
  if (geometry_->tailLimit && amplitude > geometry_->tailLimit->sourceAmplitude)
    throw std::invalid_argument(
        "Source amplitude exceeds the one the traced ray tails were limited for; rebuild the geometry");
  FlatFanCache result = *this;
  result.tracedRayCount_ = 0;
  if (amplitude != sourceAmplitude_) {
    result.sourceAmplitude_ = amplitude;
    result.physicsGeneration_ = nextGeometryGeneration();
    result.clearPreparedFrequencies();
  }
  return result;
}

FlatFanCache FlatFanCache::withBeamConfiguration(GatherBeamConfiguration beam) const {
  validateBeam(beam, launchFanPlan());
  const auto declared = std::any_of(geometry_->declaredModes.begin(), geometry_->declaredModes.end(),
      [&](const auto& mode) { return mode.family == beam.family && mode.coordinates == beam.coordinates; });
  if (!declared) throw std::invalid_argument("Gather kernel/coordinates were not declared at build time");
  if (beam.canonicalWkbSourcePhase && std::any_of(rays().begin(),rays().end(),
      [](const auto& ray){return ray.sourceDepthGradient != 0.0;}))
    throw std::invalid_argument("canonical WKB phase currently requires zero source depth gradient");
  FlatFanCache result = *this;
  result.beam_ = beam;
  result.tracedRayCount_ = 0;
  return result;
}

void FlatFanCache::prepareFrequencies(const std::vector<double>& frequenciesHz,
                                      std::size_t workerCount) {
  prepareFrequencies(frequenciesHz, sourceAmplitude_, workerCount);
}

void FlatFanCache::prepareFrequencies(const std::vector<double>& frequenciesHz,
                                      double sourceAmplitude,
                                      std::size_t workerCount) {
  prepareFrequenciesImpl(frequenciesHz, sourceAmplitude, workerCount, false);
}

void FlatFanCache::prepareInfluenceFrequencies(
    const std::vector<double>& frequenciesHz, std::size_t workerCount) {
  prepareFrequenciesImpl(frequenciesHz, sourceAmplitude_, workerCount, true);
}

void FlatFanCache::prepareFrequenciesImpl(const std::vector<double>& frequenciesHz,
    double sourceAmplitude, std::size_t workerCount, bool influenceOnly) {
  if (!std::isfinite(sourceAmplitude) || sourceAmplitude < 0.0) {
    throw std::invalid_argument(
        "FlatFanCache source amplitude must be finite and non-negative.");
  }
  const std::size_t effectiveWorkers = workerCount == 0U ? 1U : workerCount;

  struct PendingFrequency {
    double frequency{};
    std::optional<std::size_t> existingIndex;
    std::shared_ptr<const swift_ray::core::FrequencySspPrepared> preparedSsp;
    std::vector<CumulativeReflection> prefixes;
    PreparedFrequencyPhysics physics;
  };

  std::vector<PendingFrequency> pending;
  pending.reserve(frequenciesHz.size());
  for (const double freq : frequenciesHz) {
    if (!std::isfinite(freq) || freq <= 0.0) {
      throw std::invalid_argument(
          "FlatFanCache frequency must be finite and positive.");
    }
    const auto existing = findFrequencyIndex(freq, sourceAmplitude);
    if (existing && (influenceOnly || frequencyPhysics_[*existing]->rayPrefixes.empty())) {
      continue;
    }
    if (std::any_of(pending.begin(), pending.end(),
                    [freq](const PendingFrequency& item) { return item.frequency == freq; })) {
      continue;
    }
    requireTailLimit(freq, sourceAmplitude);
    PendingFrequency item;
    item.frequency = freq;
    item.existingIndex = existing;
    item.preparedSsp = projector_->prepare(freq);
    pending.push_back(std::move(item));
  }
  if (pending.empty()) return;

  const std::size_t freqCount = pending.size();
  const std::size_t rayCount = geometry_->rays_.size();
  const std::size_t totalEvents = geometry_->absorption_.events.size();
  const std::size_t totalSteps = geometry_->stepsPool_.size();

  std::vector<std::size_t> losslessIndices;
  std::vector<std::size_t> lossyIndices;
  losslessIndices.reserve(freqCount);
  lossyIndices.reserve(freqCount);
  for (std::size_t fi = 0U; fi < freqCount; ++fi) {
    if (pending[fi].preparedSsp->lossless) {
      losslessIndices.push_back(fi);
    } else {
      lossyIndices.push_back(fi);
    }
  }
  const bool anyLossless = !losslessIndices.empty();
  const bool anyLossy = !lossyIndices.empty();
  const swift_ray::core::FrequencySspPrepared* const losslessRef =
      anyLossless ? pending[losslessIndices.front()].preparedSsp.get() : nullptr;

  constexpr std::size_t kRayBlockSize = 16U;
  constexpr std::size_t kFreqTileSize = 16U;

  struct WorkerScratch {
    std::vector<std::size_t> sampleOffsets;
    std::vector<swift_ray::core::SoundSpeedSample> waterSamples;
    std::vector<swift_ray::core::RayFrequencyPoint> eventPoints;
    swift_ray::core::ProjectionPrefix lossyPrefix;
  };

  const auto projectRayBlock = [&](std::size_t rBegin, std::size_t rEnd,
                                   WorkerScratch& scratch) {
    const std::size_t blockRays = rEnd - rBegin;
    if (anyLossless) {
      scratch.sampleOffsets.resize(blockRays + 1U);
      scratch.waterSamples.clear();
      for (std::size_t local = 0U; local < blockRays; ++local) {
        const std::size_t r = rBegin + local;
        const auto path = projectionView(r);
        projector_->validateSparseRayGeometry(path, sourceAmplitude,
                                              /*validateLosslessSteps=*/true,
                                              /*requireQuadrature=*/false);
        scratch.sampleOffsets[local] = scratch.waterSamples.size();
        std::size_t seg =
            losslessRef->evaluator.evaluate(path.points.front().position, 0U)
                .segmentIndex;
        for (const auto& event : path.events) {
          const auto sample =
              projector_->reflectionWaterSample(losslessRef->evaluator, event, seg);
          seg = sample.segmentIndex;
          scratch.waterSamples.push_back(sample);
        }
      }
      scratch.sampleOffsets[blockRays] = scratch.waterSamples.size();

      for (std::size_t tileBegin = 0U; tileBegin < losslessIndices.size();
           tileBegin += kFreqTileSize) {
        const std::size_t tileEnd =
            std::min(tileBegin + kFreqTileSize, losslessIndices.size());
        for (std::size_t local = 0U; local < blockRays; ++local) {
          const std::size_t r = rBegin + local;
          const FlatRayInfo& ray = geometry_->rays_[r];
          const auto path = projectionView(r);
          if (path.points.size() != ray.stepCount ||
              path.events.size() != ray.eventCount) {
            throw std::runtime_error(
                "Projected ray state is not aligned with FlatFanCache geometry.");
          }
          const std::span<const swift_ray::core::SoundSpeedSample> samples(
              scratch.waterSamples.data() + scratch.sampleOffsets[local],
              scratch.sampleOffsets[local + 1U] - scratch.sampleOffsets[local]);
          scratch.eventPoints.resize(ray.eventCount);
          for (std::size_t t = tileBegin; t < tileEnd; ++t) {
            auto& item = pending[losslessIndices[t]];
            const std::span<swift_ray::core::RayFrequencyPoint> fullSpan =
                influenceOnly
                    ? std::span<swift_ray::core::RayFrequencyPoint>{}
                    : std::span<swift_ray::core::RayFrequencyPoint>(
                          item.physics.pointsPool.data() + ray.stepOffset,
                          ray.stepCount);
            std::vector<swift_ray::core::RayFrequencyPoint>* influenceOut =
                influenceOnly ? &item.physics.rayPrefixes[r] : nullptr;
            item.physics.firstInactivePoints[r] = projector_->projectRayLossless(
                path, *item.preparedSsp, sourceAmplitude, samples,
                fullSpan, influenceOut, scratch.eventPoints,
                /*geometryPrevalidated=*/true);
            for (std::size_t eventIndex = 0U; eventIndex < ray.eventCount; ++eventIndex) {
              if (path.events[eventIndex].rayPointIndex + 1U >= ray.stepCount) {
                throw std::runtime_error(
                    "Projected reflection event point is out of range.");
              }
              const auto& ep = scratch.eventPoints[eventIndex];
              item.prefixes[ray.eventOffset + eventIndex] = CumulativeReflection{
                  .amplitudeMultiplier = ep.amplitude,
                  .phaseIncrement = ep.reflectionPhase,
                  .active = ep.active,
              };
            }
          }
        }
      }
    }

    if (anyLossy) {
      for (std::size_t tileBegin = 0U; tileBegin < lossyIndices.size();
           tileBegin += kFreqTileSize) {
        const std::size_t tileEnd =
            std::min(tileBegin + kFreqTileSize, lossyIndices.size());
        for (std::size_t local = 0U; local < blockRays; ++local) {
          const std::size_t r = rBegin + local;
          const FlatRayInfo& ray = geometry_->rays_[r];
          const auto path = projectionView(r);
          for (std::size_t t = tileBegin; t < tileEnd; ++t) {
            auto& item = pending[lossyIndices[t]];
            scratch.lossyPrefix.state.points.clear();
            projector_->resume(path, *item.preparedSsp, sourceAmplitude,
                               path.points.size(), scratch.lossyPrefix);
            const auto& projected = scratch.lossyPrefix.state;
            if (projected.points.size() != ray.stepCount ||
                path.events.size() != ray.eventCount) {
              throw std::runtime_error(
                  "Projected ray state is not aligned with FlatFanCache geometry.");
            }
            validateProjectedPoints(projected.points);
            item.physics.firstInactivePoints[r] =
                scratch.lossyPrefix.firstInactivePoint.value_or(ray.stepCount);
            if (influenceOnly) {
              auto& points = item.physics.rayPrefixes[r];
              points.assign(projected.points.begin(),
                            projected.points.begin() +
                                static_cast<std::ptrdiff_t>(
                                    scratch.lossyPrefix.influencePointCount()));
            } else {
              std::copy(projected.points.begin(), projected.points.end(),
                        item.physics.pointsPool.begin() +
                            static_cast<std::ptrdiff_t>(ray.stepOffset));
            }
            for (std::size_t eventIndex = 0U; eventIndex < ray.eventCount; ++eventIndex) {
              const std::size_t eventPointIndex =
                  path.events[eventIndex].rayPointIndex + 1U;
              if (eventPointIndex >= projected.points.size()) {
                throw std::runtime_error(
                    "Projected reflection event point is out of range.");
              }
              const swift_ray::core::RayFrequencyPoint& eventPoint =
                  projected.points[eventPointIndex];
              item.prefixes[ray.eventOffset + eventIndex] = CumulativeReflection{
                  .amplitudeMultiplier = eventPoint.amplitude,
                  .phaseIncrement = eventPoint.reflectionPhase,
                  .active = eventPoint.active,
              };
            }
          }
        }
      }
    }
  };

  const auto allocFrequency = [&](std::size_t fi) {
    auto& item = pending[fi];
    item.prefixes.resize(totalEvents);
    if (influenceOnly) item.physics.rayPrefixes.resize(rayCount);
    else item.physics.pointsPool.resize(totalSteps);
    item.physics.firstInactivePoints.resize(rayCount);
  };

  const std::size_t nWorkers = std::min(
      effectiveWorkers, std::max<std::size_t>(1U, std::max(rayCount, freqCount)));
  if (nWorkers <= 1U || (rayCount < 32U && freqCount == 1U)) {
    for (std::size_t fi = 0U; fi < freqCount; ++fi) allocFrequency(fi);
    WorkerScratch scratch;
    for (std::size_t rBegin = 0U; rBegin < rayCount; rBegin += kRayBlockSize) {
      projectRayBlock(rBegin, std::min(rBegin + kRayBlockSize, rayCount), scratch);
    }
  } else {
    struct SyncBarrier {
      explicit SyncBarrier(std::size_t count) : total(count) {}
      [[nodiscard]] bool arriveAndWait() {
        std::unique_lock<std::mutex> lock(mutex);
        if (failed) return false;
        const std::size_t myEpoch = epoch;
        if (++waiting == total) {
          waiting = 0U;
          ++epoch;
          lock.unlock();
          cv.notify_all();
          return true;
        }
        cv.wait(lock, [&] { return failed || epoch != myEpoch; });
        return !failed;
      }
      void fail() {
        {
          std::lock_guard<std::mutex> lock(mutex);
          failed = true;
        }
        cv.notify_all();
      }
      std::mutex mutex;
      std::condition_variable cv;
      std::size_t total{};
      std::size_t waiting{};
      std::size_t epoch{};
      bool failed{false};
    };

    SyncBarrier barrier(nWorkers);
    std::atomic<std::size_t> nextAllocFreq{0U};
    std::atomic<std::size_t> nextRay{0U};
    std::vector<std::exception_ptr> failures(nWorkers);

    const auto workerFn = [&](std::size_t w) {
      try {
        for (std::size_t fi = nextAllocFreq.fetch_add(1U, std::memory_order_relaxed);
             fi < freqCount;
             fi = nextAllocFreq.fetch_add(1U, std::memory_order_relaxed)) {
          allocFrequency(fi);
        }
        if (!barrier.arriveAndWait()) return;
        WorkerScratch scratch;
        for (std::size_t rBegin = nextRay.fetch_add(kRayBlockSize, std::memory_order_relaxed);
             rBegin < rayCount;
             rBegin = nextRay.fetch_add(kRayBlockSize, std::memory_order_relaxed)) {
          projectRayBlock(rBegin, std::min(rBegin + kRayBlockSize, rayCount), scratch);
        }
      } catch (...) {
        failures[w] = std::current_exception();
        barrier.fail();
      }
    };

    std::vector<std::jthread> workers;
    workers.reserve(nWorkers - 1U);
    try {
      for (std::size_t w = 1U; w < nWorkers; ++w) {
        workers.emplace_back(workerFn, w);
      }
    } catch (...) {
      barrier.fail();
      workers.clear();
      throw;
    }
    workerFn(0U);
    workers.clear();
    for (const auto& failure : failures) {
      if (failure) std::rethrow_exception(failure);
    }
  }

  for (auto& item : pending) {
    auto events = std::make_shared<const std::vector<CumulativeReflection>>(std::move(item.prefixes));
    auto prepared = std::make_shared<const PreparedFrequencyPhysics>(std::move(item.physics));
    if (item.existingIndex) {
      prefixProducts_[*item.existingIndex] = std::move(events);
      frequencyPhysics_[*item.existingIndex] = std::move(prepared);
    } else {
      preparedFrequencies_.push_back(item.frequency);
      preparedSourceAmplitudes_.push_back(sourceAmplitude);
      prefixProducts_.push_back(std::move(events));
      frequencyPhysics_.push_back(std::move(prepared));
    }
  }
}

void FlatFanCache::prepareSparseFrequencies(const std::vector<double>& frequenciesHz,
    std::size_t stride, std::size_t workerCount) {
  if (stride == 0U)
    throw std::invalid_argument("Sparse projection checkpoint stride must be positive");
  const auto checkpointCountForRay = [stride](std::size_t pointCount) noexcept -> std::size_t {
    // Division precedes addition; even SIZE_MAX stride is valid.
    return 1U + (pointCount - 1U) / stride + ((pointCount - 1U) % stride != 0U ? 1U : 0U);
  };

  std::vector<double> missingFrequencies;
  missingFrequencies.reserve(frequenciesHz.size());
  for (const double frequency : frequenciesHz) {
    if (!std::isfinite(frequency) || frequency <= 0.0)
      throw std::invalid_argument("Sparse projection frequency must be finite and positive");
    if (hasSparseFrequency(frequency, stride)) continue;
    if (std::find(missingFrequencies.begin(), missingFrequencies.end(), frequency) !=
        missingFrequencies.end()) {
      continue;
    }
    requireTailLimit(frequency, sourceAmplitude_);
    missingFrequencies.push_back(frequency);
  }
  if (missingFrequencies.empty()) return;

  const std::size_t freqCount = missingFrequencies.size();
  const std::size_t rayCount = rays().size();
  std::vector<std::size_t> rayCheckpointOffsets(rayCount + 1U);
  std::size_t totalCheckpoints = 0U;
  std::size_t totalProjectedPoints = 0U;
  for (std::size_t r = 0U; r < rayCount; ++r) {
    rayCheckpointOffsets[r] = totalCheckpoints;
    const std::size_t pts = rays()[r].stepCount;
    const std::size_t perRay = checkpointCountForRay(pts);
    if (perRay > std::numeric_limits<std::size_t>::max() - totalCheckpoints)
      throw std::overflow_error("Sparse checkpoint pool count overflows size_t");
    totalCheckpoints += perRay;
    if (pts > std::numeric_limits<std::size_t>::max() - totalProjectedPoints)
      throw std::overflow_error("Sparse projected point counter overflows size_t");
    totalProjectedPoints += pts;
  }
  rayCheckpointOffsets[rayCount] = totalCheckpoints;

  std::vector<std::shared_ptr<SparseFrequencyPhysics>> built(freqCount);
  std::vector<std::size_t> losslessIndices;
  std::vector<std::size_t> lossyIndices;
  losslessIndices.reserve(freqCount);
  lossyIndices.reserve(freqCount);
  for (std::size_t fi = 0U; fi < freqCount; ++fi) {
    auto physics = std::make_shared<SparseFrequencyPhysics>();
    physics->frequency = missingFrequencies[fi];
    physics->stride = stride;
    physics->projectedPointCount = totalProjectedPoints;
    physics->prepared = projector_->prepare(missingFrequencies[fi]);
    physics->rayCheckpointOffsets = rayCheckpointOffsets;
    physics->rayFirstInactivePoints.resize(rayCount);
    if (physics->prepared->lossless) {
      losslessIndices.push_back(fi);
    } else {
      lossyIndices.push_back(fi);
    }
    built[fi] = std::move(physics);
  }

  const bool anyLossless = !losslessIndices.empty();
  const bool anyLossy = !lossyIndices.empty();
  const swift_ray::core::FrequencySspPrepared* const losslessRef =
      anyLossless ? built[losslessIndices.front()]->prepared.get() : nullptr;

  constexpr std::size_t kRayBlockSize = 16U;
  constexpr std::size_t kFreqTileSize = 16U;

  struct WorkerScratch {
    std::vector<std::size_t> sourceSegments;
    std::vector<std::size_t> sampleOffsets;
    std::vector<swift_ray::core::SoundSpeedSample> waterSamples;
  };

  const auto projectRayBlock = [&](std::size_t rBegin, std::size_t rEnd,
                                   WorkerScratch& scratch) {
    const std::size_t blockRays = rEnd - rBegin;
    if (anyLossless) {
      scratch.sourceSegments.resize(blockRays);
      scratch.sampleOffsets.resize(blockRays + 1U);
      scratch.waterSamples.clear();
    }
    for (std::size_t local = 0U; local < blockRays; ++local) {
      const std::size_t r = rBegin + local;
      const auto path = projectionView(r);
      projector_->validateSparseRayGeometry(path, sourceAmplitude_,
                                            anyLossless, anyLossy);
      if (anyLossless) {
        scratch.sampleOffsets[local] = scratch.waterSamples.size();
        std::size_t seg =
            losslessRef->evaluator.evaluate(path.points.front().position, 0U)
                .segmentIndex;
        scratch.sourceSegments[local] = seg;
        for (const auto& event : path.events) {
          const auto sample =
              projector_->reflectionWaterSample(losslessRef->evaluator, event, seg);
          seg = sample.segmentIndex;
          scratch.waterSamples.push_back(sample);
        }
      }
    }
    if (anyLossless) {
      scratch.sampleOffsets[blockRays] = scratch.waterSamples.size();
      for (std::size_t tileBegin = 0U; tileBegin < losslessIndices.size();
           tileBegin += kFreqTileSize) {
        const std::size_t tileEnd =
            std::min(tileBegin + kFreqTileSize, losslessIndices.size());
        for (std::size_t local = 0U; local < blockRays; ++local) {
          const std::size_t r = rBegin + local;
          const auto path = projectionView(r);
          const std::size_t cpBegin = rayCheckpointOffsets[r];
          const std::size_t cpCount = rayCheckpointOffsets[r + 1U] - cpBegin;
          const std::size_t srcSeg = scratch.sourceSegments[local];
          const std::span<const swift_ray::core::SoundSpeedSample> samples(
              scratch.waterSamples.data() + scratch.sampleOffsets[local],
              scratch.sampleOffsets[local + 1U] - scratch.sampleOffsets[local]);
          for (std::size_t t = tileBegin; t < tileEnd; ++t) {
            auto& physics = *built[losslessIndices[t]];
            physics.rayFirstInactivePoints[r] =
                projector_->projectSparseCheckpointsLossless(
                    path, *physics.prepared, sourceAmplitude_, stride, srcSeg,
                    samples,
                    std::span<CompactSparseCheckpoint>(
                        physics.checkpoints.data() + cpBegin, cpCount),
                    /*geometryPrevalidated=*/true);
          }
        }
      }
    }
    if (anyLossy) {
      for (std::size_t tileBegin = 0U; tileBegin < lossyIndices.size();
           tileBegin += kFreqTileSize) {
        const std::size_t tileEnd =
            std::min(tileBegin + kFreqTileSize, lossyIndices.size());
        for (std::size_t local = 0U; local < blockRays; ++local) {
          const std::size_t r = rBegin + local;
          const auto path = projectionView(r);
          const std::size_t cpBegin = rayCheckpointOffsets[r];
          const std::size_t cpCount = rayCheckpointOffsets[r + 1U] - cpBegin;
          for (std::size_t t = tileBegin; t < tileEnd; ++t) {
            auto& physics = *built[lossyIndices[t]];
            physics.rayFirstInactivePoints[r] =
                projector_->projectSparseCheckpoints(
                    path, *physics.prepared, sourceAmplitude_, stride,
                    std::span<CompactSparseCheckpoint>(
                        physics.checkpoints.data() + cpBegin, cpCount),
                    /*geometryPrevalidated=*/true);
          }
        }
      }
    }
  };

  const std::size_t nWorkers = std::min(
      std::max<std::size_t>(workerCount, 1U),
      std::max<std::size_t>(1U, std::max(rayCount, freqCount)));
  if (nWorkers <= 1U) {
    for (auto& physics : built) {
      physics->checkpoints.resize(totalCheckpoints);
    }
    WorkerScratch scratch;
    for (std::size_t rBegin = 0U; rBegin < rayCount; rBegin += kRayBlockSize) {
      projectRayBlock(rBegin, std::min(rBegin + kRayBlockSize, rayCount), scratch);
    }
  } else {
    struct SyncBarrier {
      explicit SyncBarrier(std::size_t count) : total(count) {}
      [[nodiscard]] bool arriveAndWait() {
        std::unique_lock<std::mutex> lock(mutex);
        if (failed) return false;
        const std::size_t myEpoch = epoch;
        if (++waiting == total) {
          waiting = 0U;
          ++epoch;
          lock.unlock();
          cv.notify_all();
          return true;
        }
        cv.wait(lock, [&] { return failed || epoch != myEpoch; });
        return !failed;
      }
      void fail() {
        {
          std::lock_guard<std::mutex> lock(mutex);
          failed = true;
        }
        cv.notify_all();
      }
      std::mutex mutex;
      std::condition_variable cv;
      std::size_t total{};
      std::size_t waiting{};
      std::size_t epoch{};
      bool failed{false};
    };

    SyncBarrier barrier(nWorkers);
    std::atomic<std::size_t> nextAllocFreq{0U};
    std::atomic<std::size_t> nextRay{0U};
    std::vector<std::exception_ptr> failures(nWorkers);

    const auto workerFn = [&](std::size_t w) {
      try {
        for (std::size_t fi = nextAllocFreq.fetch_add(1U, std::memory_order_relaxed);
             fi < freqCount;
             fi = nextAllocFreq.fetch_add(1U, std::memory_order_relaxed)) {
          built[fi]->checkpoints.resize(totalCheckpoints);
        }
        if (!barrier.arriveAndWait()) return;
        WorkerScratch scratch;
        for (std::size_t rBegin = nextRay.fetch_add(kRayBlockSize, std::memory_order_relaxed);
             rBegin < rayCount;
             rBegin = nextRay.fetch_add(kRayBlockSize, std::memory_order_relaxed)) {
          projectRayBlock(rBegin, std::min(rBegin + kRayBlockSize, rayCount), scratch);
        }
      } catch (...) {
        failures[w] = std::current_exception();
        barrier.fail();
      }
    };

    std::vector<std::jthread> workers;
    workers.reserve(nWorkers - 1U);
    try {
      for (std::size_t w = 1U; w < nWorkers; ++w) {
        workers.emplace_back(workerFn, w);
      }
    } catch (...) {
      barrier.fail();
      workers.clear();
      throw;
    }
    workerFn(0U);
    workers.clear();
    for (const auto& failure : failures) {
      if (failure) std::rethrow_exception(failure);
    }
  }

  for (auto& physics : built) {
    const double frequency = physics->frequency;
    const auto existing = std::find_if(sparsePhysics_.begin(), sparsePhysics_.end(),
        [&](const auto& entry) { return entry->frequency == frequency; });
    if (existing == sparsePhysics_.end()) sparsePhysics_.push_back(std::move(physics));
    else *existing = std::move(physics);
  }
}

bool FlatFanCache::hasSparseFrequency(double frequencyHz, std::size_t stride) const noexcept {
  return std::any_of(sparsePhysics_.begin(), sparsePhysics_.end(),
      [&](const auto& entry) { return entry->frequency == frequencyHz && entry->stride == stride; });
}

std::size_t FlatFanCache::sparseCheckpointCount() const noexcept {
  std::size_t count = 0U;
  for (const auto& entry : sparsePhysics_) count += entry->checkpoints.size();
  return count;
}

std::size_t FlatFanCache::sparseProjectedPointCount() const noexcept {
  std::size_t count = 0U;
  for (const auto& entry : sparsePhysics_) count += entry->projectedPointCount;
  return count;
}

std::size_t FlatFanCache::sparseCheckpointBytes() const noexcept {
  std::size_t bytes = sparsePhysics_.capacity() * sizeof(decltype(sparsePhysics_)::value_type);
  for (const auto& entry : sparsePhysics_) {
    bytes += sizeof(SparseFrequencyPhysics);
    bytes += entry->checkpoints.capacity() * sizeof(CompactSparseCheckpoint);
    bytes += entry->rayCheckpointOffsets.capacity() * sizeof(std::size_t);
    bytes += entry->rayFirstInactivePoints.capacity() * sizeof(std::size_t);
  }
  return bytes;
}

std::size_t FlatFanCache::projectSparseWindow(std::size_t rayIndex, double frequencyHz,
    std::size_t leftPoint, std::size_t rightPoint, swift_ray::core::ProjectionPrefix& window) const {
  return projectSparseWindowImpl(rayIndex, frequencyHz, leftPoint, rightPoint,
                                 window, false).value();
}

std::optional<std::size_t> FlatFanCache::projectSparseInfluenceWindow(
    std::size_t rayIndex, double frequencyHz, std::size_t leftPoint,
    std::size_t rightPoint, swift_ray::core::ProjectionPrefix& window) const {
  return projectSparseWindowImpl(rayIndex, frequencyHz, leftPoint, rightPoint, window, true);
}

std::optional<std::size_t> FlatFanCache::projectSparseWindowImpl(
    std::size_t rayIndex, double frequencyHz, std::size_t leftPoint,
    std::size_t rightPoint, swift_ray::core::ProjectionPrefix& window,
    bool influenceOnly) const {
  const auto& ray = rays().at(rayIndex);
  if (leftPoint > rightPoint || rightPoint >= ray.stepCount)
    throw std::out_of_range("Sparse projection window is outside ray geometry");
  const auto entryIt = std::find_if(sparsePhysics_.begin(), sparsePhysics_.end(),
      [&](const auto& physics) { return physics->frequency == frequencyHz; });
  if (entryIt == sparsePhysics_.end())
    throw std::invalid_argument("Sparse projection frequency has not been prepared");
  const SparseFrequencyPhysics& entry = **entryIt;
  const std::size_t count = ray.stepCount;
  const std::size_t rayFirstInactive = entry.rayFirstInactivePoints.at(rayIndex);
  if (influenceOnly && rayFirstInactive < count) {
    if (leftPoint >= rayFirstInactive) return std::nullopt;
    rightPoint = std::min(rightPoint, rayFirstInactive);
  }
  const std::size_t poolBegin = entry.rayCheckpointOffsets.at(rayIndex);
  const std::size_t poolEnd = entry.rayCheckpointOffsets.at(rayIndex + 1U);
  const std::size_t rayCheckpoints = poolEnd - poolBegin;
  const std::size_t stride = entry.stride;
  const auto checkpointPointIndex = [count, rayCheckpoints, stride](std::size_t slot) noexcept -> std::size_t {
    return slot + 1U == rayCheckpoints ? count - 1U : slot * stride;
  };
  std::size_t slot = leftPoint == count - 1U ? rayCheckpoints - 1U : leftPoint / stride;
  const auto path = projectionView(rayIndex);
  const auto prepared = entry.prepared ? entry.prepared : projector_->prepare(frequencyHz);
  // Built in the caller's window object: its point storage is reused from one candidate to the next.
  swift_ray::core::ProjectionPrefix& result = window;
  result.state.points.clear();
  result.pointOffset = checkpointPointIndex(slot);
  result.state.frequency = frequencyHz;
  result.state.influenceGeometryPointCount = influenceOnly && leftPoint == 0U ? count : 0U;
  result.state.points.reserve(rightPoint - result.pointOffset + 1U);
  swift_ray::core::InfluenceScratchScope resultScratch(sizeof(result) +
      result.state.points.capacity() * sizeof(swift_ray::core::RayFrequencyPoint));
  std::size_t replayed = 0U;
  bool firstSlot = true;
  for (; slot < rayCheckpoints; ++slot) {
    const std::size_t cpPoint = checkpointPointIndex(slot);
    if (cpPoint > rightPoint) break;
    const CompactSparseCheckpoint& compact = entry.checkpoints[poolBegin + slot];
    const std::optional<std::size_t> knownFirstInactive =
        (rayFirstInactive < count && rayFirstInactive <= cpPoint)
            ? std::optional<std::size_t>{rayFirstInactive}
            : std::nullopt;
    const std::size_t target = slot + 1U == rayCheckpoints
        ? rightPoint + 1U : std::min(rightPoint + 1U, checkpointPointIndex(slot + 1U));
    replayed += projector_->appendSparseSegment(
        path, *prepared, sourceAmplitude_, cpPoint, compact,
        cpPoint < rayFirstInactive, knownFirstInactive, target, firstSlot, result,
        /*geometryPrevalidated=*/true);
    firstSlot = false;
  }
  return replayed;
}

swift_ray::core::ProjectionPrefix FlatFanCache::reconstructSparseRay(std::size_t rayIndex,
    double frequencyHz, std::size_t pointCount, std::size_t* replayedTransitions) const {
  if (pointCount == 0U)
    throw std::out_of_range("Sparse reconstruction requires at least one point");
  swift_ray::core::ProjectionPrefix result;
  const auto replayed = projectSparseWindow(rayIndex, frequencyHz, 0U, pointCount - 1U, result);
  if (replayedTransitions) *replayedTransitions = replayed;
  return result;
}

std::size_t FlatFanCache::sparseRayFirstInactivePoint(
    std::size_t rayIndex, double frequencyHz) const {
  const auto entryIt = std::find_if(sparsePhysics_.begin(), sparsePhysics_.end(),
      [&](const auto& physics) { return physics->frequency == frequencyHz; });
  if (entryIt == sparsePhysics_.end())
    throw std::invalid_argument("Sparse projection frequency has not been prepared");
  return (*entryIt)->rayFirstInactivePoints.at(rayIndex);
}

void FlatFanCache::clearPreparedFrequencies() noexcept {
  preparedFrequencies_.clear();
  preparedSourceAmplitudes_.clear();
  prefixProducts_.clear();
  frequencyPhysics_.clear();
  sparsePhysics_.clear();
}

CumulativeReflection FlatFanCache::cumulativeReflection(
    std::size_t frequencyIndex, std::size_t eventOffset,
    uint32_t eventCount) const {
  if (frequencyIndex >= prefixProducts_.size()) {
    throw std::out_of_range("Frequency index out of range in FlatFanCache");
  }
  if (eventCount == 0U) {
    return CumulativeReflection{
        .amplitudeMultiplier = preparedSourceAmplitudes_[frequencyIndex], .phaseIncrement = 0.0, .active = true};
  }
  const std::size_t idx = eventOffset + static_cast<std::size_t>(eventCount) - 1U;
  if (idx >= prefixProducts_[frequencyIndex]->size()) {
    throw std::out_of_range("Event index out of range in FlatFanCache");
  }
  return (*prefixProducts_[frequencyIndex])[idx];
}

std::optional<std::size_t> FlatFanCache::findFrequencyIndex(
    double frequencyHz) const noexcept {
  return findFrequencyIndex(frequencyHz, sourceAmplitude_);
}

std::optional<std::size_t> FlatFanCache::findFrequencyIndex(
    double frequencyHz, double sourceAmplitude) const noexcept {
  const std::size_t stateCount =
      std::min(preparedFrequencies_.size(), preparedSourceAmplitudes_.size());
  for (std::size_t i = 0U; i < stateCount; ++i) {
    if (preparedFrequencies_[i] == frequencyHz &&
        preparedSourceAmplitudes_[i] == sourceAmplitude) {
      return i;
    }
  }
  return std::nullopt;
}

bool FlatFanCache::hasFrequencyRay(std::size_t frequencyIndex,
                                   std::size_t rayIndex) const noexcept {
  if (frequencyIndex >= frequencyPhysics_.size() || rayIndex >= geometry_->rays_.size()) {
    return false;
  }
  const PreparedFrequencyPhysics& physics = *frequencyPhysics_[frequencyIndex];
  if (rayIndex >= physics.firstInactivePoints.size()) {
    return false;
  }
  if (!physics.rayPrefixes.empty()) return !physics.rayPrefixes[rayIndex].empty();
  const FlatRayInfo& ray = geometry_->rays_[rayIndex];
  return ray.stepOffset <= physics.pointsPool.size() &&
         ray.stepCount <= physics.pointsPool.size() - ray.stepOffset;
}

FrequencyRayView FlatFanCache::frequencyRay(std::size_t frequencyIndex,
                                            std::size_t rayIndex) const {
  if (!hasFrequencyRay(frequencyIndex, rayIndex)) {
    throw std::out_of_range(
        "Frequency/ray state is not prepared in FlatFanCache");
  }
  const FlatRayInfo& ray = geometry_->rays_[rayIndex];
  const PreparedFrequencyPhysics& physics = *frequencyPhysics_[frequencyIndex];
  return FrequencyRayView{
      .points = physics.rayPrefixes.empty()
          ? std::span<const swift_ray::core::RayFrequencyPoint>{
              physics.pointsPool.data() + ray.stepOffset, ray.stepCount}
          : std::span<const swift_ray::core::RayFrequencyPoint>{physics.rayPrefixes[rayIndex]},
      .firstInactivePoint = physics.firstInactivePoints[rayIndex],
  };
}

const swift_ray::core::RayFrequencyPoint& FlatFanCache::frequencyPoint(
    std::size_t frequencyIndex, std::size_t rayIndex,
    std::size_t pointIndex) const {
  const FrequencyRayView ray = frequencyRay(frequencyIndex, rayIndex);
  if (pointIndex >= ray.points.size()) {
    throw std::out_of_range(
        "Frequency point index is out of range in FlatFanCache");
  }
  return ray.points[pointIndex];
}

std::size_t FlatFanCache::firstInactivePoint(
    std::size_t frequencyIndex, std::size_t rayIndex) const {
  return frequencyRay(frequencyIndex, rayIndex).firstInactivePoint;
}

swift_ray::core::RayGeometryView FlatFanCache::projectionView(std::size_t rayIndex) const {
  using swift_ray::core::RayBasisColumn;
  using swift_ray::core::RayPointColumns;
  const auto& ray = geometry_->rays_.at(rayIndex);
  const GeometryStorage& storage = *geometry_;
  RayPointColumns columns = RayPointColumns::of(storage.stepsPool_.data(), &FlatRayStep::position,
      &FlatRayStep::slowness, &FlatRayStep::soundSpeed, &FlatRayStep::realTravelTime);
  if (storage.fullPQ_) {
    columns.dynamicP = RayBasisColumn::of(storage.pqPool_.data(), &PQBasisPayload::p);
    columns.dynamicQ = RayBasisColumn::of(storage.pqPool_.data(), &PQBasisPayload::q);
  } else {
    columns.dynamicQ = RayBasisColumn::of(storage.q1Pool_.data(), &Q1Payload::q);
  }
  const bool quadratureKept = storage.capabilities.absorptionQuadrature;
  swift_ray::core::RayGeometryView view(ray.launchAngle, columns, ray.stepOffset, ray.stepCount,
      quadratureKept
          ? std::span<const swift_ray::core::StepQuadrature>(geometry_->absorption_.steps).subspan(ray.quadratureOffset, ray.quadratureCount)
          : std::span<const swift_ray::core::StepQuadrature>{},
      std::span<const swift_ray::core::ReflectionEvent>(eventsPool()).subspan(ray.eventOffset, ray.eventCount),
      ray.terminationReason);
  if (!quadratureKept) view.elidedSteps = ray.quadratureCount;
  return view;
}

swift_ray::core::RayFrequencyState FlatFanCache::projectRay(
    std::size_t rayIndex, double frequencyHz, double sourceAmplitude) const {
  requireTailLimit(frequencyHz, sourceAmplitude);
  return projector_->project(projectionView(rayIndex), frequencyHz, sourceAmplitude);
}

std::shared_ptr<const swift_ray::core::FrequencySspPrepared>
FlatFanCache::prepareRayFrequency(double frequencyHz) const {
  requireTailLimit(frequencyHz, sourceAmplitude_);
  return projector_->prepare(frequencyHz);
}

void FlatFanCache::resumeRay(std::size_t rayIndex,
    const swift_ray::core::FrequencySspPrepared& prepared,
    std::size_t targetPointCount, swift_ray::core::ProjectionPrefix& prefix) const {
  requireTailLimit(prepared.evaluator.frequency(), sourceAmplitude_);
  projector_->resume(projectionView(rayIndex), prepared, sourceAmplitude_, targetPointCount, prefix);
}

void FlatFanCache::resumeRay(std::size_t rayIndex, double frequencyHz,
    std::size_t targetPointCount, swift_ray::core::ProjectionPrefix& prefix) const {
  requireTailLimit(frequencyHz, sourceAmplitude_);
  const auto prepared = prepareRayFrequency(frequencyHz);
  resumeRay(rayIndex, *prepared, targetPointCount, prefix);
}

void FlatFanCache::resumeInfluenceRay(std::size_t rayIndex,
    const swift_ray::core::FrequencySspPrepared& prepared,
    std::size_t targetPointCount, swift_ray::core::ProjectionPrefix& prefix) const {
  requireTailLimit(prepared.evaluator.frequency(), sourceAmplitude_);
  projector_->resumeInfluence(projectionView(rayIndex), prepared, sourceAmplitude_,
                              targetPointCount, prefix);
}

swift_ray::core::WindowProjectionResult FlatFanCache::projectInfluenceWindowRay(
    std::size_t rayIndex,
    const swift_ray::core::FrequencySspPrepared& prepared,
    std::size_t windowBegin, std::size_t windowEnd,
    const swift_ray::core::CompactPrefixCheckpoint* startFrom,
    std::size_t anchorTargetPoint, swift_ray::core::ProjectionPrefix& prefix) const {
  requireTailLimit(prepared.evaluator.frequency(), sourceAmplitude_);
  return projector_->projectInfluenceWindow(projectionView(rayIndex), prepared, sourceAmplitude_,
                                            windowBegin, windowEnd, startFrom, anchorTargetPoint,
                                            prefix, /*geometryPrevalidated=*/true);
}

void FlatFanCache::resumeLosslessEventsRay(std::size_t rayIndex,
    const swift_ray::core::FrequencySspPrepared& prepared,
    std::size_t targetPointCount, swift_ray::core::LosslessEventPrefix& prefix) const {
  requireTailLimit(prepared.evaluator.frequency(), sourceAmplitude_);
  projector_->resumeLosslessEvents(projectionView(rayIndex), prepared, sourceAmplitude_,
                                   targetPointCount, prefix, /*geometryPrevalidated=*/true);
}

std::size_t FlatFanCache::findFirstInactiveRayFrom(
    std::size_t rayIndex, const swift_ray::core::FrequencySspPrepared& prepared,
    const swift_ray::core::CompactPrefixCheckpoint& startFrom) const {
  requireTailLimit(prepared.evaluator.frequency(), sourceAmplitude_);
  return projector_->findFirstInactivePointFrom(
      projectionView(rayIndex), prepared, sourceAmplitude_, startFrom,
      /*geometryPrevalidated=*/true);
}

std::size_t FlatFanCache::geometryMemoryFootprintBytes() const noexcept {
  std::size_t bytes = sizeof(GeometryStorage);
  bytes += geometry_->launchFanPlan_.launchAngles.capacity() * sizeof(double);
  bytes += geometry_->stepsPool_.capacity() * sizeof(FlatRayStep);
  bytes += geometry_->absorption_.events.capacity() * sizeof(FlatReflectionEvent);
  bytes += geometry_->rays_.capacity() * sizeof(FlatRayInfo);
  bytes += geometry_->sourceRanges_.capacity() * sizeof(SourceFanRange);
  bytes += geometry_->absorption_.steps.capacity() * sizeof(swift_ray::core::StepQuadrature);
  bytes += geometry_->q1Pool_.capacity() * sizeof(Q1Payload);
  bytes += geometry_->pqPool_.capacity() * sizeof(PQBasisPayload);
  bytes += geometry_->geometricMetadata_.capacity() * sizeof(GeometricPointMetadata);
  bytes += geometry_->signature.words.capacity() * sizeof(std::uint64_t);
  bytes += geometry_->declaredModes.capacity() * sizeof(GatherBeamConfiguration);
  bytes += geometry_->array.elementDepthsMeters.capacity() * sizeof(double);
  return bytes;
}

std::size_t FlatFanCache::memoryFootprintBytes() const noexcept {
  std::size_t bytes = sizeof(*this);
  bytes += geometryMemoryFootprintBytes();
  bytes += sparseCheckpointBytes();
  if (reboundEvents_) bytes += sizeof(*reboundEvents_) + reboundEvents_->capacity() * sizeof(FlatReflectionEvent);
  bytes += prefixProducts_.capacity() * sizeof(decltype(prefixProducts_)::value_type);
  bytes += preparedFrequencies_.capacity() * sizeof(double);
  bytes += preparedSourceAmplitudes_.capacity() * sizeof(double);
  for (const auto& vec : prefixProducts_) {
    bytes += vec->capacity() * sizeof(CumulativeReflection);
  }
  bytes += frequencyPhysics_.capacity() * sizeof(decltype(frequencyPhysics_)::value_type);
  for (const auto& entry : frequencyPhysics_) {
    const auto& physics = *entry;
    bytes += physics.pointsPool.capacity() *
             sizeof(swift_ray::core::RayFrequencyPoint);
    bytes += physics.firstInactivePoints.capacity() * sizeof(std::size_t);
    bytes += physics.rayPrefixes.capacity() * sizeof(decltype(physics.rayPrefixes)::value_type);
    for (const auto& ray : physics.rayPrefixes)
      bytes += ray.capacity() * sizeof(swift_ray::core::RayFrequencyPoint);
  }
  return bytes;
}

}  // namespace swift_ray::trajectory
