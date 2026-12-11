#include "swift_ray/core/field/frequency_projector.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <complex>
#include <cstddef>
#include <limits>
#include <utility>

#include "swift_ray/core/acoustics/boundary_acoustics.hpp"
#include "swift_ray/core/error.hpp"
#include "swift_ray/core/model/sound_speed_evaluator.hpp"
#include "swift_ray/core/ray/ray_geometry_view.hpp"

namespace swift_ray::core {
namespace {

void validateEventOrdering(const RayGeometryView& path) {
  std::size_t previousIndex = 0U;
  bool havePrevious = false;
  for (const ReflectionEvent& event : path.events) {
    if (event.rayPointIndex >= path.points.size() - 1U) {
      throw ValidationError(
          "projection reflection event index is out of range");
    }
    if (havePrevious && event.rayPointIndex <= previousIndex) {
      throw ValidationError(
          "projection reflection events must be strictly ordered");
    }
    previousIndex = event.rayPointIndex;
    havePrevious = true;
  }
}

void validateEventCursorAtPoint(const RayGeometryView& path,
                                std::size_t pointIndex,
                                std::size_t eventIndex) {
  if (eventIndex > 0U &&
      path.events[eventIndex - 1U].rayPointIndex >= pointIndex) {
    throw ValidationError(
        "projection checkpoint skips unapplied reflection event");
  }
  if (eventIndex < path.events.size() &&
      path.events[eventIndex].rayPointIndex < pointIndex) {
    throw ValidationError("projection reflection event precedes checkpoint");
  }
}

void validateProjectionInput(const RayGeometryView& path, double frequency,
                             double sourceAmplitude) {
  if (!std::isfinite(frequency) || frequency <= 0.0) {
    throw ValidationError("projection frequency must be finite and positive");
  }
  if (!std::isfinite(sourceAmplitude) || sourceAmplitude < 0.0) {
    throw ValidationError(
        "projection source amplitude must be finite and non-negative");
  }
  if (path.points.empty()) {
    throw ValidationError("projected ray path must contain at least one point");
  }
  if (path.steps.size() >
      std::numeric_limits<std::size_t>::max() - path.events.size() ||
      path.elidedSteps >
          std::numeric_limits<std::size_t>::max() - path.events.size() - path.steps.size()) {
    throw ValidationError(
        "projected ray path transition count overflows size_t");
  }
  if (path.points.size() - 1U !=
      path.steps.size() + path.elidedSteps + path.events.size()) {
    throw ValidationError(
        "projected ray path requires one step or reflection event per "
        "point pair");
  }

  validateEventOrdering(path);
  if (!std::isfinite(path.points.front().realTravelTime)) {
    throw ValidationError("projected source travel time must be finite");
  }
}

[[nodiscard]] bool amplitudeRemainsActive(double amplitude) {
  if (!std::isfinite(amplitude)) {
    throw ValidationError("projected amplitude must be finite");
  }
  return !(amplitude < kLegacyActiveAmplitudeThreshold);
}

[[nodiscard]] const BoundaryModel& boundaryForEvent(
    const Environment& environment, ReflectionBoundary boundary) {
  switch (boundary) {
    case ReflectionBoundary::SeaSurface:
      return environment.seaSurface();
    case ReflectionBoundary::Seabed:
      return environment.seabed();
  }
  throw ValidationError("projection reflection boundary is invalid");
}

[[nodiscard]] SspReflectionEdge reflectionEdgeAt(
    const Environment& environment, const ReflectionEvent& event,
    double depth, double minimumDepth, double maximumDepth) {
  const bool shallow = depth < minimumDepth &&
                       event.boundary == ReflectionBoundary::SeaSurface;
  const bool deep = depth > maximumDepth &&
                    event.boundary == ReflectionBoundary::Seabed;
  if (!shallow && !deep) return SspReflectionEdge::None;

  // Reflection geometry retains the incident point after minimum-step
  // overshoot. Permit the SSP edge value only when the collision chord
  // itself lies in the profile, including on its first or last node.
  const BoundaryGeometry& boundary =
      boundaryForEvent(environment, event.boundary).geometry();
  const std::size_t segment = event.boundarySegmentIndex;
  const auto chord = boundary.evaluateAtSegment(event.position.range, segment);
  double collisionDepth = chord.point.depth;
  if (segment > 0U && segment < boundary.nodes().size()) {
    // Use the declared chord endpoints for this coverage test. Reconstructing
    // the depth from the normalized tangent can move an exact node outside
    // the profile by one ULP. The geometry integrator still uses its frame.
    const Vec2 start = boundary.nodes()[segment - 1U];
    const Vec2 end = boundary.nodes()[segment];
    const double weight = (event.position.range - start.range) / (end.range - start.range);
    collisionDepth = std::lerp(start.depth, end.depth, weight);
  }
  if (collisionDepth < minimumDepth || collisionDepth > maximumDepth) {
    return SspReflectionEdge::None;
  }
  return shallow ? SspReflectionEdge::Shallow : SspReflectionEdge::Deep;
}

void requireFiniteProjectionPoint(const RayFrequencyPoint& point) {
  if (!std::isfinite(point.complexTravelTime.real()) ||
      !std::isfinite(point.complexTravelTime.imag()) ||
      !std::isfinite(point.amplitude) ||
      !std::isfinite(point.reflectionPhase)) {
    throw ValidationError(
        "projected frequency point must contain only finite values");
  }
}

[[nodiscard]] inline RayFrequencyPoint stepProjectionEdge(
    const Environment& environment, const RayGeometryView& path,
    const FrequencySspPrepared& prepared, const CLinearFrequencySsp* cLinear,
    double frequency, double minimumDepth, double maximumDepth,
    std::size_t stepTotal, std::size_t edgeIndex,
    const RayFrequencyPoint& current, std::size_t& stepIndex,
    std::size_t& eventIndex, std::size_t& segmentIndex,
    std::optional<CLinearFrequencySsp::ComplexSpeed>& carriedEnd) {
  static const StepQuadrature kUnusedQuadrature{};
  RayFrequencyPoint next = current;
  const bool isReflection =
      eventIndex < path.events.size() &&
      path.events[eventIndex].rayPointIndex == edgeIndex;
  if (isReflection) {
    const ReflectionEvent& event = path.events[eventIndex];
    const SoundSpeedSample waterSample = prepared.evaluator.evaluate(
        event.position, segmentIndex, reflectionWaterEdge(environment, event));
    segmentIndex = waterSample.segmentIndex;
    const BoundaryAcousticsResult acoustics = projectedReflectionAcoustics(
        environment, event, waterSample, frequency);
    next.amplitude *= acoustics.amplitudeMultiplier;
    next.reflectionPhase += acoustics.phaseIncrement;
    next.active = current.active && amplitudeRemainsActive(next.amplitude);
    ++eventIndex;
    carriedEnd.reset();
  } else {
    if (stepIndex >= stepTotal) {
      throw ValidationError(
          "projection path transition is missing quadrature data");
    }
    const StepQuadrature& quadrature =
        path.elidedSteps != 0U ? kUnusedQuadrature : path.steps[stepIndex];
    if (!std::isfinite(quadrature.startWeight) ||
        !std::isfinite(quadrature.midpointWeight) ||
        quadrature.startWeight < 0.0 || quadrature.midpointWeight < 0.0) {
      throw ValidationError(
          "projection quadrature weights must be finite and non-negative");
    }
    // Only the incident and departing steps of an actual reflection can
    // borrow the edge attenuation. The departing step can start outside
    // the collision plane because the pre/post-reflection points coincide.
    const auto reflectionEdge = [&](double depth) {
      if (depth >= minimumDepth && depth <= maximumDepth) {
        return SspReflectionEdge::None;
      }
      if (eventIndex < path.events.size() &&
          path.events[eventIndex].rayPointIndex == edgeIndex + 1U) {
        const auto edge = reflectionEdgeAt(environment, path.events[eventIndex],
                                           depth, minimumDepth, maximumDepth);
        if (edge != SspReflectionEdge::None) return edge;
      }
      if (eventIndex != 0U &&
          path.events[eventIndex - 1U].reflectedRayPointIndex == edgeIndex) {
        return reflectionEdgeAt(environment, path.events[eventIndex - 1U],
                                depth, minimumDepth, maximumDepth);
      }
      return SspReflectionEdge::None;
    };
    if (prepared.lossless) {
      next.complexTravelTime = {path.points[edgeIndex + 1U].realTravelTime,
                                0.0};
    } else if (prepared.uniformSoundSpeed.has_value()) {
      // Match Fortran Step.f90 left-associative update:
      //   ray2%tau = (ray0%tau + hw0 / c0) + hw1 / c1.
      const std::complex<double> uniformSpeed =
          prepared.uniformSoundSpeed.value();
      next.complexTravelTime =
          (next.complexTravelTime + quadrature.startWeight / uniformSpeed) +
          quadrature.midpointWeight / uniformSpeed;
    } else if (cLinear != nullptr) {
      const double startDepth = path.points[edgeIndex].position.depth;
      const double endDepth = path.points[edgeIndex + 1U].position.depth;
      const CLinearFrequencySsp::ComplexSpeed start =
          carriedEnd.has_value()
              ? *carriedEnd
              : cLinear->evaluateComplex(startDepth, segmentIndex,
                                         reflectionEdge(startDepth));
      const CLinearFrequencySsp::ComplexSpeed midpoint =
          cLinear->evaluateComplex(quadrature.midpoint.depth,
                                   start.segmentIndex,
                                   reflectionEdge(quadrature.midpoint.depth));
      next.complexTravelTime =
          (next.complexTravelTime +
           quadrature.startWeight /
               std::complex<double>{start.soundSpeed,
                                    start.imaginarySoundSpeed}) +
          quadrature.midpointWeight /
              std::complex<double>{midpoint.soundSpeed,
                                   midpoint.imaginarySoundSpeed};
      const CLinearFrequencySsp::ComplexSpeed end = cLinear->evaluateComplex(
          endDepth, start.segmentIndex, reflectionEdge(endDepth));
      segmentIndex = end.segmentIndex;
      carriedEnd = end;
    } else {
      const Vec2 start = path.points[edgeIndex].position;
      const Vec2 end = path.points[edgeIndex + 1U].position;
      const SoundSpeedSample startSample = prepared.evaluator.evaluate(
          start, segmentIndex, reflectionEdge(start.depth));
      const SoundSpeedSample midpointSample = prepared.evaluator.evaluate(
          quadrature.midpoint, startSample.segmentIndex,
          reflectionEdge(quadrature.midpoint.depth));
      next.complexTravelTime =
          (next.complexTravelTime +
           quadrature.startWeight /
               std::complex<double>{startSample.soundSpeed,
                                    startSample.imaginarySoundSpeed}) +
          quadrature.midpointWeight /
              std::complex<double>{midpointSample.soundSpeed,
                                   midpointSample.imaginarySoundSpeed};
      const SoundSpeedSample endSample = prepared.evaluator.evaluate(
          end, startSample.segmentIndex, reflectionEdge(end.depth));
      segmentIndex = endSample.segmentIndex;
    }
    next.active = current.active && amplitudeRemainsActive(next.amplitude);
    ++stepIndex;
  }
  requireFiniteProjectionPoint(next);
  return next;
}

}  // namespace

SspReflectionEdge reflectionWaterEdge(const Environment& environment,
                                      const ReflectionEvent& event) {
  const auto& geometryProfile = environment.soundSpeedProfile();
  return reflectionEdgeAt(environment, event, event.position.depth,
                          geometryProfile.minimumDepth(),
                          geometryProfile.maximumDepth());
}

BoundaryAcousticsResult projectedReflectionAcoustics(
    const Environment& environment, const ReflectionEvent& event,
    const SoundSpeedSample& waterSample, double frequency) {
  const BoundaryModel& boundary = boundaryForEvent(environment, event.boundary);
  const bool useFrozenLongMaterial =
      boundary.kind() == BoundaryKind::AcousticHalfSpace &&
      event.longMaterialOverride.has_value();
  return boundary.kind() == BoundaryKind::GrainSizeHalfSpace
             ? evaluateGrainSizeHalfSpaceAcoustics(
                   *boundary.grainSizeMaterial(), frequency,
                   waterSample.soundSpeed, waterSample.density,
                   event.tangentSlowness, event.normalSlowness)
         : useFrozenLongMaterial
             ? evaluateAcousticHalfSpaceAcoustics(
                   event.longMaterialOverride->material,
                   event.longMaterialOverride->attenuationEvaluationDepth,
                   environment.volumeAttenuation(), frequency,
                   waterSample.density, event.tangentSlowness,
                   event.normalSlowness)
             : evaluateBoundaryAcoustics(boundary, event.boundarySegmentIndex,
                                         environment.volumeAttenuation(),
                                         frequency, waterSample.density,
                                         event.tangentSlowness,
                                         event.normalSlowness);
}

FrequencySspPrepared::FrequencySspPrepared(const SoundSpeedProfile& profile,
    double frequency, std::shared_ptr<const AbsorptionModelPrepared> model)
    : absorption(std::move(model)),
      evaluator(profile, frequency, absorption ? *absorption :
          throw ValidationError("frequency SSP requires an absorption model")),
      lossless(evaluator.isLossless()),
      uniformSoundSpeed(evaluator.uniformComplexSoundSpeed()) {}

FrequencyProjector::FrequencyProjector(Environment environment)
    : environment_(std::move(environment)) {
  const auto start = std::chrono::steady_clock::now();
  absorption_ = std::make_shared<const AbsorptionModelPrepared>(
      environment_.volumeAttenuation());
  preparationStatistics_.modelPreparationSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  preparationStatistics_.modelBytes = absorption_->memoryFootprintBytes();
  preparationStatistics_.environmentSspNodeCapacityBytes =
      environment_.soundSpeedProfile().points().capacity() * sizeof(SoundSpeedPoint);
}

SoundSpeedSample FrequencyProjector::reflectionWaterSample(
    const FrequencySspEvaluator& profile, const ReflectionEvent& event,
    std::size_t previousSegment) const {
  return profile.evaluate(event.position, previousSegment,
                          reflectionWaterEdge(environment_, event));
}

std::shared_ptr<const FrequencySspPrepared> FrequencyProjector::prepare(
    double frequency) const {
  if (!std::isfinite(frequency) || frequency <= 0.0) {
    throw ValidationError("projection frequency must be finite and positive");
  }
  std::lock_guard lock(preparedMutex_);
  ++preparationStatistics_.requestCount;
  const auto found = std::find_if(preparedLru_.begin(), preparedLru_.end(),
      [&](const auto& state) { return state->evaluator.frequency() == frequency; });
  if (found != preparedLru_.end()) {
    ++preparationStatistics_.hitCount;
    preparedLru_.splice(preparedLru_.begin(), preparedLru_, found);
    return preparedLru_.front();
  }
  ++preparationStatistics_.missCount;
  const auto start = std::chrono::steady_clock::now();
  auto prepared = std::make_shared<const FrequencySspPrepared>(
      environment_.soundSpeedProfile(), frequency, absorption_);
  preparationStatistics_.sspPreparationSeconds +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  const auto bytes = prepared->memoryFootprintBytes();
  // Large profiles still prepare successfully, but do not displace resident
  // entries with an object exceeding the independent SSP payload budget.
  if (bytes <= preparedSspBudgetBytes) {
    // Allocate the directory node before eviction for exception safety.
    preparedLru_.push_front(prepared);
    while (preparedLru_.size() > preparedFrequencyCapacity ||
        preparationStatistics_.retainedSspBytes > preparedSspBudgetBytes - bytes) {
      preparationStatistics_.retainedSspBytes -= preparedLru_.back()->memoryFootprintBytes();
      preparedLru_.pop_back();
      ++preparationStatistics_.replacementCount;
    }
    preparationStatistics_.retainedSspBytes += bytes;
    preparationStatistics_.peakRetainedSspBytes = std::max(
        preparationStatistics_.peakRetainedSspBytes,
        preparationStatistics_.retainedSspBytes);
  }
  return prepared;
}

FrequencyPreparationStatistics FrequencyProjector::preparationStatistics() const {
  std::lock_guard lock(preparedMutex_);
  return preparationStatistics_;
}

RayFrequencyState FrequencyProjector::project(const RayPath& path,
    double frequency, double sourceAmplitude, ProjectionTail tail) const {
  return project(RayGeometryView(path), frequency, sourceAmplitude, tail);
}

RayFrequencyState FrequencyProjector::project(const RayGeometryView& path,
    double frequency, double sourceAmplitude, ProjectionTail tail) const {
  const auto prepared = prepare(frequency);
  ProjectionPrefix prefix;
  prefix.elideInactiveTail = tail == ProjectionTail::ElideInactive;
  resume(path, *prepared, sourceAmplitude, path.points.size(), prefix);
  return std::move(prefix.state);
}

void FrequencyProjector::resume(const RayGeometryView& path,
    const FrequencySspPrepared& prepared, double sourceAmplitude,
    std::size_t targetPointCount, ProjectionPrefix& prefix) const {
  resumeImpl(path, prepared, sourceAmplitude, targetPointCount, prefix, false);
}

void FrequencyProjector::resumeInfluence(const RayGeometryView& path,
    const FrequencySspPrepared& prepared, double sourceAmplitude,
    std::size_t targetPointCount, ProjectionPrefix& prefix,
    bool geometryPrevalidated) const {
  resumeImpl(path, prepared, sourceAmplitude, targetPointCount, prefix, true,
             geometryPrevalidated);
}

void FrequencyProjector::resumeLosslessEvents(const RayGeometryView& path,
    const FrequencySspPrepared& prepared, double sourceAmplitude,
    std::size_t targetPointCount, LosslessEventPrefix& prefix,
    bool geometryPrevalidated) const {
  const double frequency = prepared.evaluator.frequency();
  if (prepared.absorption != absorption_) {
    throw ValidationError("projection SSP belongs to a different environment");
  }
  if (!prepared.lossless) {
    throw ValidationError("lossless event projection requires a lossless SSP");
  }
  if (sourceAmplitude != 1.0) {
    throw ValidationError("lossless event projection requires unit source amplitude");
  }
  if (targetPointCount == 0U || targetPointCount > path.points.size()) {
    throw ValidationError("projection prefix target is outside geometry");
  }
  if (prefix.coveredGeometryPointCount == 0U) {
    if (!geometryPrevalidated) {
      validateProjectionInput(path, frequency, sourceAmplitude);
      if (path.elidedSteps == 0U) {
        for (const StepQuadrature& q : path.steps) {
          if (!std::isfinite(q.startWeight) || !std::isfinite(q.midpointWeight) ||
              q.startWeight < 0.0 || q.midpointWeight < 0.0) {
            throw ValidationError(
                "projection quadrature weights must be finite and non-negative");
          }
        }
      }
    } else if (!std::isfinite(frequency) || frequency <= 0.0) {
      throw ValidationError("projection frequency must be finite and positive");
    } else if (path.points.empty()) {
      throw ValidationError("projected ray path must contain at least one point");
    }
    const SoundSpeedSample sourceSample =
        prepared.evaluator.evaluate(path.points.front().position, 0U);
    prefix.segmentIndex = sourceSample.segmentIndex;
    prefix.frequency = frequency;
    prefix.sourceAmplitude = sourceAmplitude;
    prefix.geometryPointCount = path.points.size();
    prefix.geometryIdentity = path.points;
    prefix.reflectionIdentity = path.events.data();
    prefix.reflectionCount = path.events.size();
    prefix.eventIndex = 0U;
    prefix.firstInactivePoint.reset();
    prefix.absorptionIdentity = absorption_.get();
    prefix.events.clear();
    prefix.coveredGeometryPointCount = path.events.empty()
        ? path.points.size()
        : path.events.front().rayPointIndex + 1U;
  } else if (prefix.geometryIdentity != path.points ||
             prefix.reflectionIdentity != path.events.data() ||
             prefix.reflectionCount != path.events.size() ||
             prefix.geometryPointCount != path.points.size() ||
             prefix.absorptionIdentity != absorption_.get() ||
             prefix.frequency != frequency ||
             prefix.sourceAmplitude != sourceAmplitude ||
             prefix.eventIndex > path.events.size() ||
             prefix.events.size() != prefix.eventIndex) {
    throw ValidationError("lossless event prefix does not match requested state");
  }
  if (prefix.coversInfluence(targetPointCount)) return;
  if (prefix.events.capacity() < prefix.events.size() + 1U) {
    const auto beginIt = path.events.begin() + static_cast<std::ptrdiff_t>(prefix.eventIndex);
    const auto stopIt = std::lower_bound(
        beginIt, path.events.end(), targetPointCount - 1U,
        [](const ReflectionEvent& ev, std::size_t limit) {
          return ev.rayPointIndex < limit;
        });
    const std::size_t pendingEvents = static_cast<std::size_t>(stopIt - beginIt);
    if (pendingEvents > 0U) {
      const std::size_t reserveTarget =
          prefix.events.size() + std::min<std::size_t>(pendingEvents, 24U);
      if (prefix.events.capacity() < reserveTarget) {
        prefix.events.reserve(reserveTarget);
      }
    }
  }
  while (prefix.eventIndex < path.events.size()) {
    const ReflectionEvent& event = path.events[prefix.eventIndex];
    const std::size_t reflectedPointIndex = event.rayPointIndex + 1U;
    if (event.reflectedRayPointIndex != 0U && event.reflectedRayPointIndex != reflectedPointIndex) {
      throw ValidationError("projection reflection event must connect adjacent points");
    }
    if (reflectedPointIndex >= targetPointCount) break;
    const double previousAmplitude =
        prefix.events.empty() ? sourceAmplitude : prefix.events.back().amplitude;
    const double previousPhase =
        prefix.events.empty() ? 0.0 : prefix.events.back().reflectionPhase;
    const double inheritedDelay =
        (!prefix.events.empty() && prefix.events.back().reflectedPointIndex == event.rayPointIndex)
            ? prefix.events.back().reflectedRealTravelTime
            : path.points[event.rayPointIndex].realTravelTime;
    const SoundSpeedSample waterSample =
        reflectionWaterSample(prepared.evaluator, event, prefix.segmentIndex);
    prefix.segmentIndex = waterSample.segmentIndex;
    const BoundaryAcousticsResult acoustics =
        projectedReflectionAcoustics(environment_, event, waterSample, frequency);
    const double nextAmplitude = previousAmplitude * acoustics.amplitudeMultiplier;
    const double nextPhase = previousPhase + acoustics.phaseIncrement;
    if (!std::isfinite(inheritedDelay) || !std::isfinite(nextAmplitude) ||
        nextAmplitude < 0.0 || !std::isfinite(nextPhase)) {
      throw ValidationError("projected reflection event state must be finite and non-negative");
    }
    prefix.events.push_back(ReflectionEventPrefixEntry{
        .amplitude = nextAmplitude,
        .reflectionPhase = nextPhase,
        .reflectedRealTravelTime = inheritedDelay,
        .reflectedPointIndex = reflectedPointIndex,
    });
    ++prefix.eventIndex;
    if (!amplitudeRemainsActive(nextAmplitude)) {
      prefix.firstInactivePoint = reflectedPointIndex;
      prefix.coveredGeometryPointCount = reflectedPointIndex + 1U;
      if (prefix.events.capacity() > prefix.events.size() + 4U) {
        std::vector<ReflectionEventPrefixEntry>(prefix.events).swap(prefix.events);
      }
      return;
    }
  }
  prefix.coveredGeometryPointCount = prefix.eventIndex < path.events.size()
      ? path.events[prefix.eventIndex].rayPointIndex + 1U
      : path.points.size();
  if (prefix.eventIndex == path.events.size() &&
      prefix.events.capacity() > prefix.events.size() + 4U) {
    std::vector<ReflectionEventPrefixEntry>(prefix.events).swap(prefix.events);
  }
}

void FrequencyProjector::resumeImpl(const RayGeometryView& path,
    const FrequencySspPrepared& prepared, double sourceAmplitude,
    std::size_t targetPointCount, ProjectionPrefix& prefix, bool influenceOnly,
    bool geometryPrevalidated) const {
  const double frequency = prepared.evaluator.frequency();
  if (prefix.state.points.empty()) {
    if (!geometryPrevalidated) {
      validateProjectionInput(path, frequency, sourceAmplitude);
    } else {
      if (!std::isfinite(frequency) || frequency <= 0.0) {
        throw ValidationError("projection frequency must be finite and positive");
      }
      if (!std::isfinite(sourceAmplitude) || sourceAmplitude < 0.0) {
        throw ValidationError(
            "projection source amplitude must be finite and non-negative");
      }
      if (path.points.empty()) {
        throw ValidationError("projected ray path must contain at least one point");
      }
    }
  }
  if (prepared.absorption != absorption_) {
    throw ValidationError("projection SSP belongs to a different environment");
  }
  if (targetPointCount == 0U || targetPointCount > path.points.size()) {
    throw ValidationError("projection prefix target is outside geometry");
  }
  const FrequencySspEvaluator& soundSpeedProfile = prepared.evaluator;
  const bool losslessProfile = prepared.lossless;
  // Quadrature steps the owner dropped are never read in a lossless column; a lossy one needs them.
  if (path.elidedSteps != 0U && !losslessProfile) {
    throw ValidationError(
        "projection of a lossy column requires retained absorption quadrature");
  }
  const std::size_t stepTotal = path.steps.size() + path.elidedSteps;
  const double minimumDepth = environment_.soundSpeedProfile().minimumDepth();
  const double maximumDepth = environment_.soundSpeedProfile().maximumDepth();
  auto& result = prefix.state;
  const auto influenceGeometryCount = influenceOnly ? path.points.size() : 0U;
  auto& segmentIndex = prefix.segmentIndex;
  if (result.points.empty()) {
    prefix.pointOffset = 0U;
    const SoundSpeedSample sourceSample =
        soundSpeedProfile.evaluate(path.points.front().position, 0U);
    segmentIndex = sourceSample.segmentIndex;
    prefix.startEventIndex = 0U;
    prefix.startSegmentIndex = segmentIndex;
    result.frequency = frequency;
    result.influenceGeometryPointCount = influenceGeometryCount;
    prefix.sourceAmplitude = sourceAmplitude;
    prefix.geometryIdentity = path.points;
    prefix.quadratureIdentity = path.steps.data();
    prefix.reflectionIdentity = path.events.data();
    prefix.quadratureCount = stepTotal;
    prefix.reflectionCount = path.events.size();
    prefix.stepIndex = 0U;
    prefix.eventIndex = 0U;
    prefix.firstInactivePoint.reset();
    prefix.absorptionIdentity = absorption_.get();
    result.points.push_back(RayFrequencyPoint{
        .complexTravelTime = {path.points.front().realTravelTime, 0.0},
        .amplitude = sourceAmplitude,
        .reflectionPhase = 0.0,
        .active = true});
  } else {
    if (prefix.geometryIdentity != path.points ||
        prefix.quadratureIdentity != path.steps.data() ||
        prefix.reflectionIdentity != path.events.data() ||
        prefix.quadratureCount != stepTotal ||
        prefix.reflectionCount != path.events.size() ||
        prefix.absorptionIdentity != absorption_.get() ||
        result.frequency != frequency ||
        result.influenceGeometryPointCount != influenceGeometryCount ||
        prefix.sourceAmplitude != sourceAmplitude ||
        prefix.pointOffset >= path.points.size() ||
        result.points.size() > path.points.size() - prefix.pointOffset ||
        prefix.stepIndex > stepTotal ||
        prefix.eventIndex > path.events.size() ||
        prefix.stepIndex + prefix.eventIndex != prefix.preparedPointCount() - 1U) {
      throw ValidationError("projection prefix does not match requested state");
    }
    if (!geometryPrevalidated) {
      validateEventOrdering(path);
    }
    validateEventCursorAtPoint(path, prefix.preparedPointCount() - 1U, prefix.eventIndex);
  }
  if (targetPointCount <= prefix.preparedPointCount() ||
      (influenceOnly && prefix.firstInactivePoint.has_value())) return;
  // Ordinary steps leave the amplitude unchanged. Reserve the exact target on
  // a cold prefix when no reflection occurs before targetPointCount; otherwise
  // let growth follow bounded geometric steps (at most +256 points per step)
  // so long prefixes avoid 2x over-allocation while early-inactive rays stay small.
  if (result.points.size() == 1U &&
      ((!influenceOnly && targetPointCount == path.points.size()) ||
       (influenceOnly && amplitudeRemainsActive(sourceAmplitude) &&
        (path.events.empty() || path.events.front().rayPointIndex + 2U >= targetPointCount)))) {
    result.points.reserve(targetPointCount - prefix.pointOffset);
  }
  auto& stepIndex = prefix.stepIndex;
  auto& eventIndex = prefix.eventIndex;
  const CLinearFrequencySsp* const cLinear = soundSpeedProfile.asCLinear();
  if (losslessProfile && !prefix.elideInactiveTail) {
    const std::size_t eventCount = path.events.size();
    const bool checkSteps = path.elidedSteps == 0U;
    const auto validateStep = [&](std::size_t sIdx) {
      if (sIdx >= stepTotal) {
        throw ValidationError(
            "projection path transition is missing quadrature data");
      }
      if (checkSteps) {
        const StepQuadrature& q = path.steps[sIdx];
        if (!std::isfinite(q.startWeight) || !std::isfinite(q.midpointWeight) ||
            q.startWeight < 0.0 || q.midpointWeight < 0.0) {
          throw ValidationError(
              "projection quadrature weights must be finite and non-negative");
        }
      }
    };
    const auto ensureInfluenceCapacity = [&](std::size_t neededTotal) {
      if (!influenceOnly) {
        if (result.points.capacity() < neededTotal) {
          result.points.reserve(neededTotal);
        }
        return;
      }
      if (result.points.capacity() >= neededTotal) return;
      const auto maxExtent = path.points.size() - prefix.pointOffset;
      std::size_t cap = result.points.capacity();
      while (cap < neededTotal) {
        const auto step = cap < 256U ? std::max<std::size_t>(cap, 1U)
                                     : std::max<std::size_t>(256U, cap / 4U);
        cap = std::min(maxExtent, cap + step);
        if (cap == maxExtent) break;
      }
      result.points.reserve(std::max(cap, neededTotal));
    };
    RayFrequencyPoint current = result.points.back();
    std::size_t pointIndex = prefix.preparedPointCount() - 1U;
    while (pointIndex + 1U < targetPointCount) {
      const std::size_t nextEventPt =
          eventIndex < eventCount ? path.events[eventIndex].rayPointIndex
                                  : path.points.size();
      if (nextEventPt < pointIndex) {
        throw ValidationError("projection reflection event precedes current point");
      }
      const std::size_t runEnd = std::min(targetPointCount - 1U, nextEventPt);
      if (runEnd > pointIndex) {
        if (!current.active || !amplitudeRemainsActive(current.amplitude)) {
          validateStep(stepIndex);
          const std::size_t nextPt = pointIndex + 1U;
          const double tau = path.points[nextPt].realTravelTime;
          if (!std::isfinite(tau)) {
            throw ValidationError(
                "projected frequency point must contain only finite values");
          }
          current.complexTravelTime = {tau, 0.0};
          current.active = false;
          ensureInfluenceCapacity(result.points.size() + 1U);
          result.points.push_back(current);
          ++stepIndex;
          pointIndex = nextPt;
          if (!prefix.firstInactivePoint) {
            prefix.firstInactivePoint = pointIndex;
            if (influenceOnly && prefix.preparedPointCount() < path.points.size()) return;
          }
          continue;
        }
        const std::size_t steps = runEnd - pointIndex;
        if (steps > stepTotal - stepIndex) {
          throw ValidationError(
              "projection path transition is missing quadrature data");
        }
        if (checkSteps) {
          for (std::size_t s = 0U; s < steps; ++s) {
            const StepQuadrature& q = path.steps[stepIndex + s];
            if (!std::isfinite(q.startWeight) || !std::isfinite(q.midpointWeight) ||
                q.startWeight < 0.0 || q.midpointWeight < 0.0) {
              throw ValidationError(
                  "projection quadrature weights must be finite and non-negative");
            }
          }
        }
        ensureInfluenceCapacity(result.points.size() + steps);
        const std::size_t tauStride = path.points.scalarStrideBytes();
        const unsigned char* tauPtr = path.points.realTravelTimeBytes(pointIndex + 1U);
        const double amp = current.amplitude;
        const double reflPhase = current.reflectionPhase;
        const bool act = current.active;
        for (std::size_t i = 0U; i < steps; ++i) {
          const double tau = *reinterpret_cast<const double*>(tauPtr);
          tauPtr += tauStride;
          if (!std::isfinite(tau)) [[unlikely]] {
            throw ValidationError(
                "projected frequency point must contain only finite values");
          }
          result.points.emplace_back(std::complex<double>{tau, 0.0}, amp, reflPhase, act);
        }
        current.complexTravelTime = {path.points[runEnd].realTravelTime, 0.0};
        stepIndex += steps;
        pointIndex = runEnd;
      }
      if (pointIndex + 1U < targetPointCount) {
        if (eventIndex >= eventCount ||
            path.events[eventIndex].rayPointIndex != pointIndex) {
          throw ValidationError("projection reflection event does not match point index");
        }
        const ReflectionEvent& event = path.events[eventIndex];
        const SoundSpeedSample waterSample = soundSpeedProfile.evaluate(
            event.position, segmentIndex, reflectionWaterEdge(environment_, event));
        segmentIndex = waterSample.segmentIndex;
        const BoundaryAcousticsResult acoustics = projectedReflectionAcoustics(
            environment_, event, waterSample, frequency);
        current.amplitude *= acoustics.amplitudeMultiplier;
        current.reflectionPhase += acoustics.phaseIncrement;
        current.active = current.active && amplitudeRemainsActive(current.amplitude);
        requireFiniteProjectionPoint(current);
        ++eventIndex;
        ++pointIndex;
        ensureInfluenceCapacity(result.points.size() + 1U);
        result.points.push_back(current);
        if (!current.active && !prefix.firstInactivePoint) {
          prefix.firstInactivePoint = pointIndex;
          if (influenceOnly && prefix.preparedPointCount() < path.points.size()) return;
        }
      }
    }
  } else {
    // End-of-step sample of the previous ordinary step; it is exactly the
    // start sample of the next one (same depth, hinted at the segment it
    // returned), so it is evaluated once.
    std::optional<CLinearFrequencySsp::ComplexSpeed> carriedEnd;
    for (std::size_t edgeIndex = prefix.preparedPointCount() - 1U;
         edgeIndex + 1U < targetPointCount;
         ++edgeIndex) {
      const RayFrequencyPoint& current = result.points.back();

      if (prefix.elideInactiveTail && !current.active) {
        // Everything up to the target is inactive placeholder: advance the cursors by the number of reflection
        // events and quadrature steps in the remaining range, and append all the copies at once.
        const RayFrequencyPoint next = current;
        const std::size_t remaining = targetPointCount - prefix.preparedPointCount();
        const std::size_t lastEdge = targetPointCount - 1U;   // exclusive: edge indices edgeIndex..lastEdge-1
        const auto firstBeyond = std::lower_bound(
            path.events.begin() + static_cast<std::ptrdiff_t>(eventIndex), path.events.end(), lastEdge,
            [](const ReflectionEvent& event, std::size_t index) { return event.rayPointIndex < index; });
        const std::size_t events = static_cast<std::size_t>(firstBeyond - (path.events.begin() +
                                                                            static_cast<std::ptrdiff_t>(eventIndex)));
        if (events > remaining || remaining - events > stepTotal - stepIndex) {
          throw ValidationError(
              "projection path transition is missing quadrature data");
        }
        eventIndex += events;
        stepIndex += remaining - events;
        carriedEnd.reset();
        result.points.insert(result.points.end(), remaining, next);
        break;
      }

      const RayFrequencyPoint next = stepProjectionEdge(
          environment_, path, prepared, cLinear, frequency, minimumDepth,
          maximumDepth, stepTotal, edgeIndex, current, stepIndex, eventIndex,
          segmentIndex, carriedEnd);
      if (influenceOnly && result.points.size() == result.points.capacity()) {
        // Keep bounded geometric growth below the original geometry extent, which
        // the shared Range planner uses as its per-vector capacity bound. Double up
        // to 256 points, then grow by 25% (at least 256 points) so capacity slack
        // stays <= 25% while preserving O(N) total moves on very long rays.
        const auto capacity = result.points.capacity();
        const auto maxExtent = path.points.size() - prefix.pointOffset;
        const auto step = capacity < 256U ? std::max<std::size_t>(capacity, 1U)
                                          : std::max<std::size_t>(256U, capacity / 4U);
        result.points.reserve(std::min(maxExtent, capacity + step));
      }
      result.points.push_back(next);
      if (!next.active && !prefix.firstInactivePoint) {
        prefix.firstInactivePoint = prefix.preparedPointCount() - 1U;
        if (influenceOnly && prefix.preparedPointCount() < path.points.size()) return;
      }
    }
  }

  if (targetPointCount == path.points.size() &&
      (stepIndex != stepTotal || eventIndex != path.events.size())) {
    throw ValidationError(
        "projection did not consume every step and reflection event");
  }
}

WindowProjectionResult FrequencyProjector::projectInfluenceWindow(
    const RayGeometryView& path,
    const FrequencySspPrepared& prepared, double sourceAmplitude,
    std::size_t windowBegin, std::size_t windowEnd,
    const CompactPrefixCheckpoint* startFrom,
    std::size_t anchorTargetPoint, ProjectionPrefix& prefix,
    bool geometryPrevalidated) const {
  const double frequency = prepared.evaluator.frequency();
  if (prepared.absorption != absorption_) {
    throw ValidationError("projection SSP belongs to a different environment");
  }
  if (!geometryPrevalidated) {
    validateProjectionInput(path, frequency, sourceAmplitude);
  } else {
    if (!std::isfinite(frequency) || frequency <= 0.0) {
      throw ValidationError("projection frequency must be finite and positive");
    }
    if (!std::isfinite(sourceAmplitude) || sourceAmplitude < 0.0) {
      throw ValidationError(
          "projection source amplitude must be finite and non-negative");
    }
    if (path.points.empty()) {
      throw ValidationError("projected ray path must contain at least one point");
    }
  }
  if (windowBegin >= windowEnd || windowEnd > path.points.size()) {
    throw ValidationError("projection window is outside geometry");
  }
  if (path.elidedSteps != 0U && !prepared.lossless) {
    throw ValidationError(
        "projection of a lossy column requires retained absorption quadrature");
  }
  const std::size_t stepTotal = path.steps.size() + path.elidedSteps;
  const double minimumDepth = environment_.soundSpeedProfile().minimumDepth();
  const double maximumDepth = environment_.soundSpeedProfile().maximumDepth();
  const CLinearFrequencySsp* const cLinear = prepared.evaluator.asCLinear();

  prefix.elideInactiveTail = false;
  prefix.sourceAmplitude = sourceAmplitude;
  prefix.geometryIdentity = path.points;
  prefix.quadratureIdentity = path.steps.data();
  prefix.reflectionIdentity = path.events.data();
  prefix.quadratureCount = stepTotal;
  prefix.reflectionCount = path.events.size();
  prefix.absorptionIdentity = absorption_.get();
  prefix.firstInactivePoint.reset();
  prefix.state.frequency = frequency;
  prefix.state.influenceGeometryPointCount = path.points.size();
  prefix.state.points.clear();

  std::size_t pointIndex = 0U;
  std::size_t eventIndex = 0U;
  std::size_t stepIndex = 0U;
  std::size_t segmentIndex = 0U;
  RayFrequencyPoint current{};
  if (startFrom != nullptr) {
    if (startFrom->pointIndex > windowBegin ||
        startFrom->eventIndex > path.events.size() ||
        startFrom->pointIndex < startFrom->eventIndex ||
        startFrom->pointIndex - startFrom->eventIndex > stepTotal) {
      throw ValidationError("projection window checkpoint does not match geometry");
    }
    pointIndex = startFrom->pointIndex;
    eventIndex = startFrom->eventIndex;
    stepIndex = pointIndex - eventIndex;
    segmentIndex = startFrom->segmentIndex;
    current = RayFrequencyPoint{
        .complexTravelTime = startFrom->complexTravelTime,
        .amplitude = startFrom->amplitude,
        .reflectionPhase = startFrom->reflectionPhase,
        .active = startFrom->active,
    };
    requireFiniteProjectionPoint(current);
    if (current.amplitude < 0.0) {
      throw ValidationError("projection checkpoint amplitude must be non-negative");
    }
    validateEventCursorAtPoint(path, pointIndex, eventIndex);
  } else {
    const SoundSpeedSample sourceSample =
        prepared.evaluator.evaluate(path.points.front().position, 0U);
    segmentIndex = sourceSample.segmentIndex;
    current = RayFrequencyPoint{
        .complexTravelTime = {path.points.front().realTravelTime, 0.0},
        .amplitude = sourceAmplitude,
        .reflectionPhase = 0.0,
        .active = true,
    };
    requireFiniteProjectionPoint(current);
  }

  const auto makeCheckpoint = [&](std::size_t idx, const RayFrequencyPoint& pt) noexcept {
    return CompactPrefixCheckpoint{
        .complexTravelTime = pt.complexTravelTime,
        .amplitude = pt.amplitude,
        .reflectionPhase = pt.reflectionPhase,
        .pointIndex = static_cast<std::uint32_t>(idx),
        .eventIndex = static_cast<std::uint32_t>(eventIndex),
        .segmentIndex = static_cast<std::uint32_t>(segmentIndex),
        .active = pt.active,
    };
  };

  WindowProjectionResult out{};
  if (anchorTargetPoint == pointIndex && anchorTargetPoint <= windowBegin) {
    out.anchorCheckpoint = makeCheckpoint(pointIndex, current);
  }

  const auto finishInactive = [&](std::size_t inactiveIdx) {
    prefix.firstInactivePoint = inactiveIdx;
    prefix.stepIndex = stepIndex;
    prefix.eventIndex = eventIndex;
    prefix.segmentIndex = segmentIndex;
    prefix.startEventIndex = eventIndex;
    prefix.startSegmentIndex = segmentIndex;
    out.endCheckpoint = makeCheckpoint(inactiveIdx, current);
    if (inactiveIdx == windowBegin) {
      prefix.pointOffset = windowBegin;
      if (prefix.state.points.capacity() > 64U) {
        std::vector<RayFrequencyPoint>().swap(prefix.state.points);
      }
      prefix.state.points.push_back(current);
      out.startCheckpoint = out.endCheckpoint;
    } else {
      prefix.pointOffset = inactiveIdx + 1U;
      if (prefix.state.points.capacity() > 0U) {
        std::vector<RayFrequencyPoint>().swap(prefix.state.points);
      }
      out.startCheckpoint = out.endCheckpoint;
    }
  };

  if (!current.active) {
    finishInactive(pointIndex);
    return out;
  }

  if (prepared.lossless) {
    const std::size_t eventCount = path.events.size();
    const bool checkSteps = !geometryPrevalidated && path.elidedSteps == 0U;
    const auto validateStep = [&](std::size_t sIdx) {
      if (sIdx >= stepTotal) {
        throw ValidationError(
            "projection path transition is missing quadrature data");
      }
      if (checkSteps) {
        const StepQuadrature& q = path.steps[sIdx];
        if (!std::isfinite(q.startWeight) || !std::isfinite(q.midpointWeight) ||
            q.startWeight < 0.0 || q.midpointWeight < 0.0) {
          throw ValidationError(
              "projection quadrature weights must be finite and non-negative");
        }
      }
    };
    const auto validateStepsRun = [&](std::size_t sBegin, std::size_t steps) {
      if (steps > stepTotal - sBegin) {
        throw ValidationError(
            "projection path transition is missing quadrature data");
      }
      if (checkSteps) {
        for (std::size_t s = 0U; s < steps; ++s) {
          const StepQuadrature& q = path.steps[sBegin + s];
          if (!std::isfinite(q.startWeight) || !std::isfinite(q.midpointWeight) ||
              q.startWeight < 0.0 || q.midpointWeight < 0.0) {
            throw ValidationError(
                "projection quadrature weights must be finite and non-negative");
          }
        }
      }
    };
    while (pointIndex < windowBegin) {
      const std::size_t nextEventPt =
          eventIndex < eventCount ? path.events[eventIndex].rayPointIndex
                                  : path.points.size();
      if (nextEventPt < pointIndex) {
        throw ValidationError("projection reflection event precedes current point");
      }
      const std::size_t runEnd = std::min(windowBegin, nextEventPt);
      if (runEnd > pointIndex) {
        if (!amplitudeRemainsActive(current.amplitude)) {
          validateStep(stepIndex);
          const std::size_t nextPt = pointIndex + 1U;
          current.complexTravelTime = {path.points[nextPt].realTravelTime, 0.0};
          current.active = false;
          requireFiniteProjectionPoint(current);
          ++stepIndex;
          ++out.computedTransitions;
          pointIndex = nextPt;
          if (pointIndex == anchorTargetPoint) {
            out.anchorCheckpoint = makeCheckpoint(pointIndex, current);
          }
          finishInactive(pointIndex);
          return out;
        }
        const std::size_t steps = runEnd - pointIndex;
        validateStepsRun(stepIndex, steps);
        if (!geometryPrevalidated) {
          for (std::size_t p = pointIndex + 1U; p <= runEnd; ++p) {
            if (!std::isfinite(path.points[p].realTravelTime)) {
              throw ValidationError(
                  "projected frequency point must contain only finite values");
            }
          }
        }
        if (anchorTargetPoint > pointIndex && anchorTargetPoint <= runEnd) {
          RayFrequencyPoint anchorPt = current;
          anchorPt.complexTravelTime = {
              path.points[anchorTargetPoint].realTravelTime, 0.0};
          requireFiniteProjectionPoint(anchorPt);
          out.anchorCheckpoint = makeCheckpoint(anchorTargetPoint, anchorPt);
        }
        stepIndex += steps;
        out.computedTransitions += steps;
        pointIndex = runEnd;
        current.complexTravelTime = {path.points[runEnd].realTravelTime, 0.0};
        requireFiniteProjectionPoint(current);
      }
      if (pointIndex < windowBegin) {
        if (eventIndex >= eventCount ||
            path.events[eventIndex].rayPointIndex != pointIndex) {
          throw ValidationError("projection reflection event does not match point index");
        }
        const ReflectionEvent& event = path.events[eventIndex];
        const SoundSpeedSample waterSample = prepared.evaluator.evaluate(
            event.position, segmentIndex, reflectionWaterEdge(environment_, event));
        segmentIndex = waterSample.segmentIndex;
        const BoundaryAcousticsResult acoustics = projectedReflectionAcoustics(
            environment_, event, waterSample, frequency);
        current.amplitude *= acoustics.amplitudeMultiplier;
        current.reflectionPhase += acoustics.phaseIncrement;
        current.active = current.active && amplitudeRemainsActive(current.amplitude);
        ++eventIndex;
        ++pointIndex;
        ++out.computedTransitions;
        requireFiniteProjectionPoint(current);
        if (pointIndex == anchorTargetPoint) {
          out.anchorCheckpoint = makeCheckpoint(pointIndex, current);
        }
        if (!current.active) {
          finishInactive(pointIndex);
          return out;
        }
      }
    }

    const std::size_t windowLength = windowEnd - windowBegin;
    if (prefix.state.points.capacity() > std::max<std::size_t>(windowLength * 2U, 64U)) {
      std::vector<RayFrequencyPoint>().swap(prefix.state.points);
    }
    if (prefix.state.points.capacity() < windowLength) {
      prefix.state.points.reserve(windowLength);
    }
    prefix.pointOffset = windowBegin;
    prefix.startEventIndex = eventIndex;
    prefix.startSegmentIndex = segmentIndex;
    out.startCheckpoint = makeCheckpoint(windowBegin, current);
    prefix.state.points.push_back(current);

    while (pointIndex + 1U < windowEnd) {
      const std::size_t nextEventPt =
          eventIndex < eventCount ? path.events[eventIndex].rayPointIndex
                                  : path.points.size();
      if (nextEventPt < pointIndex) {
        throw ValidationError("projection reflection event precedes current point");
      }
      const std::size_t runEnd = std::min(windowEnd - 1U, nextEventPt);
      if (runEnd > pointIndex) {
        if (!amplitudeRemainsActive(current.amplitude)) {
          validateStep(stepIndex);
          const std::size_t nextPt = pointIndex + 1U;
          current.complexTravelTime = {path.points[nextPt].realTravelTime, 0.0};
          current.active = false;
          requireFiniteProjectionPoint(current);
          ++stepIndex;
          ++out.computedTransitions;
          pointIndex = nextPt;
          prefix.state.points.push_back(current);
          prefix.firstInactivePoint = pointIndex;
          break;
        }
        const std::size_t steps = runEnd - pointIndex;
        validateStepsRun(stepIndex, steps);
        const std::size_t tauStride = path.points.scalarStrideBytes();
        const unsigned char* tauPtr = path.points.realTravelTimeBytes(pointIndex + 1U);
        const double amp = current.amplitude;
        const double reflPhase = current.reflectionPhase;
        const bool act = current.active;
        if (geometryPrevalidated) {
          for (std::size_t i = 0U; i < steps; ++i) {
            const double tau = *reinterpret_cast<const double*>(tauPtr);
            tauPtr += tauStride;
            prefix.state.points.emplace_back(std::complex<double>{tau, 0.0}, amp, reflPhase, act);
          }
        } else {
          for (std::size_t i = 0U; i < steps; ++i) {
            const double tau = *reinterpret_cast<const double*>(tauPtr);
            tauPtr += tauStride;
            if (!std::isfinite(tau)) [[unlikely]] {
              throw ValidationError(
                  "projected frequency point must contain only finite values");
            }
            prefix.state.points.emplace_back(std::complex<double>{tau, 0.0}, amp, reflPhase, act);
          }
        }
        current.complexTravelTime = {path.points[runEnd].realTravelTime, 0.0};
        stepIndex += steps;
        out.computedTransitions += steps;
        pointIndex = runEnd;
      }
      if (pointIndex + 1U < windowEnd) {
        if (eventIndex >= eventCount ||
            path.events[eventIndex].rayPointIndex != pointIndex) {
          throw ValidationError("projection reflection event does not match point index");
        }
        const ReflectionEvent& event = path.events[eventIndex];
        const SoundSpeedSample waterSample = prepared.evaluator.evaluate(
            event.position, segmentIndex, reflectionWaterEdge(environment_, event));
        segmentIndex = waterSample.segmentIndex;
        const BoundaryAcousticsResult acoustics = projectedReflectionAcoustics(
            environment_, event, waterSample, frequency);
        current.amplitude *= acoustics.amplitudeMultiplier;
        current.reflectionPhase += acoustics.phaseIncrement;
        current.active = current.active && amplitudeRemainsActive(current.amplitude);
        ++eventIndex;
        ++pointIndex;
        ++out.computedTransitions;
        requireFiniteProjectionPoint(current);
        prefix.state.points.push_back(current);
        if (!current.active) {
          prefix.firstInactivePoint = pointIndex;
          break;
        }
      }
    }
  } else {
    std::optional<CLinearFrequencySsp::ComplexSpeed> carriedEnd;
    while (pointIndex < windowBegin) {
      current = stepProjectionEdge(
          environment_, path, prepared, cLinear, frequency, minimumDepth,
          maximumDepth, stepTotal, pointIndex, current, stepIndex, eventIndex,
          segmentIndex, carriedEnd);
      ++pointIndex;
      ++out.computedTransitions;
      if (pointIndex == anchorTargetPoint) {
        out.anchorCheckpoint = makeCheckpoint(pointIndex, current);
      }
      if (!current.active) {
        finishInactive(pointIndex);
        return out;
      }
    }

    const std::size_t windowLength = windowEnd - windowBegin;
    if (prefix.state.points.capacity() > std::max<std::size_t>(windowLength * 2U, 64U)) {
      std::vector<RayFrequencyPoint>().swap(prefix.state.points);
    }
    if (prefix.state.points.capacity() < windowLength) {
      prefix.state.points.reserve(windowLength);
    }
    prefix.pointOffset = windowBegin;
    prefix.startEventIndex = eventIndex;
    prefix.startSegmentIndex = segmentIndex;
    out.startCheckpoint = makeCheckpoint(windowBegin, current);
    prefix.state.points.push_back(current);

    while (pointIndex + 1U < windowEnd) {
      current = stepProjectionEdge(
          environment_, path, prepared, cLinear, frequency, minimumDepth,
          maximumDepth, stepTotal, pointIndex, current, stepIndex, eventIndex,
          segmentIndex, carriedEnd);
      ++pointIndex;
      ++out.computedTransitions;
      prefix.state.points.push_back(current);
      if (!current.active) {
        prefix.firstInactivePoint = pointIndex;
        break;
      }
    }
  }

  prefix.stepIndex = stepIndex;
  prefix.eventIndex = eventIndex;
  prefix.segmentIndex = segmentIndex;
  out.endCheckpoint = makeCheckpoint(pointIndex, current);

  if (pointIndex + 1U == path.points.size() &&
      (stepIndex != stepTotal || eventIndex != path.events.size())) {
    throw ValidationError(
        "projection did not consume every step and reflection event");
  }
  return out;
}

std::size_t FrequencyProjector::findFirstInactivePointFrom(
    const RayGeometryView& path, const FrequencySspPrepared& prepared,
    double sourceAmplitude, const CompactPrefixCheckpoint& startFrom,
    bool geometryPrevalidated) const {
  const double frequency = prepared.evaluator.frequency();
  if (prepared.absorption != absorption_) {
    throw ValidationError("projection SSP belongs to a different environment");
  }
  if (!geometryPrevalidated) {
    validateProjectionInput(path, frequency, sourceAmplitude);
  } else if (path.points.empty() || !std::isfinite(frequency) || frequency <= 0.0 ||
             !std::isfinite(sourceAmplitude) || sourceAmplitude < 0.0) {
    throw ValidationError("projection input is invalid");
  }
  const std::size_t count = path.points.size();
  const std::size_t stepTotal = path.steps.size() + path.elidedSteps;
  if (startFrom.pointIndex >= count ||
      startFrom.eventIndex > path.events.size() ||
      startFrom.eventIndex > startFrom.pointIndex ||
      startFrom.pointIndex - startFrom.eventIndex > stepTotal) {
    throw ValidationError("projection start checkpoint is invalid");
  }
  RayFrequencyPoint current{
      .complexTravelTime = startFrom.complexTravelTime,
      .amplitude = startFrom.amplitude,
      .reflectionPhase = startFrom.reflectionPhase,
      .active = startFrom.active,
  };
  requireFiniteProjectionPoint(current);
  if (current.amplitude < 0.0) {
    throw ValidationError("projection checkpoint amplitude must be non-negative");
  }
  std::size_t pointIndex = static_cast<std::size_t>(startFrom.pointIndex);
  std::size_t eventIndex = static_cast<std::size_t>(startFrom.eventIndex);
  std::size_t stepIndex = pointIndex - eventIndex;
  std::size_t segmentIndex = static_cast<std::size_t>(startFrom.segmentIndex);
  validateEventCursorAtPoint(path, pointIndex, eventIndex);
  if (!startFrom.active) {
    return pointIndex;
  }
  if (pointIndex + 1U >= count) {
    return count;
  }

  if (prepared.lossless) {
    const std::size_t eventCount = path.events.size();
    const bool checkSteps = !geometryPrevalidated && path.elidedSteps == 0U;
    const auto validateStep = [&](std::size_t sIdx) {
      if (sIdx >= stepTotal) {
        throw ValidationError(
            "projection path transition is missing quadrature data");
      }
      if (checkSteps) {
        const StepQuadrature& q = path.steps[sIdx];
        if (!std::isfinite(q.startWeight) || !std::isfinite(q.midpointWeight) ||
            q.startWeight < 0.0 || q.midpointWeight < 0.0) {
          throw ValidationError(
              "projection quadrature weights must be finite and non-negative");
        }
      }
    };
    while (pointIndex + 1U < count) {
      const std::size_t nextEventPt =
          eventIndex < eventCount ? path.events[eventIndex].rayPointIndex : count;
      if (nextEventPt < pointIndex) {
        throw ValidationError("projection reflection event precedes current point");
      }
      const std::size_t runEnd = std::min(count - 1U, nextEventPt);
      if (runEnd > pointIndex) {
        if (!amplitudeRemainsActive(current.amplitude)) {
          validateStep(stepIndex);
          if (!geometryPrevalidated &&
              !std::isfinite(path.points[pointIndex + 1U].realTravelTime)) {
            throw ValidationError(
                "projected frequency point must contain only finite values");
          }
          return pointIndex + 1U;
        }
        const std::size_t steps = runEnd - pointIndex;
        if (steps > stepTotal - stepIndex) {
          throw ValidationError(
              "projection path transition is missing quadrature data");
        }
        if (checkSteps) {
          for (std::size_t s = 0U; s < steps; ++s) {
            const StepQuadrature& q = path.steps[stepIndex + s];
            if (!std::isfinite(q.startWeight) || !std::isfinite(q.midpointWeight) ||
                q.startWeight < 0.0 || q.midpointWeight < 0.0) {
              throw ValidationError(
                  "projection quadrature weights must be finite and non-negative");
            }
          }
        }
        if (!geometryPrevalidated) {
          for (std::size_t p = pointIndex + 1U; p <= runEnd; ++p) {
            if (!std::isfinite(path.points[p].realTravelTime)) {
              throw ValidationError(
                  "projected frequency point must contain only finite values");
            }
          }
        }
        stepIndex += steps;
        pointIndex = runEnd;
      }
      if (pointIndex + 1U < count) {
        if (eventIndex >= eventCount ||
            path.events[eventIndex].rayPointIndex != pointIndex) {
          throw ValidationError(
              "projection reflection event does not match point index");
        }
        const ReflectionEvent& event = path.events[eventIndex];
        const SoundSpeedSample waterSample = prepared.evaluator.evaluate(
            event.position, segmentIndex, reflectionWaterEdge(environment_, event));
        segmentIndex = waterSample.segmentIndex;
        const BoundaryAcousticsResult acoustics = projectedReflectionAcoustics(
            environment_, event, waterSample, frequency);
        current.amplitude *= acoustics.amplitudeMultiplier;
        current.reflectionPhase += acoustics.phaseIncrement;
        requireFiniteProjectionPoint(current);
        if (current.amplitude < 0.0) {
          throw ValidationError(
              "projected frequency point must contain only finite values");
        }
        ++eventIndex;
        ++pointIndex;
        if (!amplitudeRemainsActive(current.amplitude)) {
          return event.rayPointIndex + 1U;
        }
      }
    }
    if (stepIndex != stepTotal || eventIndex != eventCount) {
      throw ValidationError(
          "projection did not consume every step and reflection event");
    }
    return count;
  }

  if (path.elidedSteps != 0U) {
    throw ValidationError(
        "projection of a lossy column requires retained absorption quadrature");
  }
  const CLinearFrequencySsp* const cLinear = prepared.evaluator.asCLinear();
  const double minimumDepth = environment_.soundSpeedProfile().minimumDepth();
  const double maximumDepth = environment_.soundSpeedProfile().maximumDepth();
  std::optional<CLinearFrequencySsp::ComplexSpeed> carriedEnd;
  while (pointIndex + 1U < count) {
    current = stepProjectionEdge(
        environment_, path, prepared, cLinear, frequency, minimumDepth,
        maximumDepth, stepTotal, pointIndex, current, stepIndex, eventIndex,
        segmentIndex, carriedEnd);
    ++pointIndex;
    if (!current.active) {
      return pointIndex;
    }
  }
  if (stepIndex != stepTotal || eventIndex != path.events.size()) {
    throw ValidationError(
        "projection did not consume every step and reflection event");
  }
  return count;
}

void FrequencyProjector::validateSparseRayGeometry(
    const RayGeometryView& path, double sourceAmplitude,
    bool validateLosslessSteps, bool requireQuadrature) const {
  validateProjectionInput(path, 1.0, sourceAmplitude);
  if (requireQuadrature && path.elidedSteps != 0U) {
    throw ValidationError(
        "projection of a lossy column requires retained absorption quadrature");
  }
  if (!validateLosslessSteps) return;
  if (path.elidedSteps == 0U) {
    for (const StepQuadrature& quadrature : path.steps) {
      if (!std::isfinite(quadrature.startWeight) ||
          !std::isfinite(quadrature.midpointWeight) ||
          quadrature.startWeight < 0.0 || quadrature.midpointWeight < 0.0) {
        throw ValidationError(
            "projection quadrature weights must be finite and non-negative");
      }
    }
  }
  const std::size_t count = path.points.size();
  const std::size_t eventCount = path.events.size();
  std::size_t pos = 0U;
  for (std::size_t e = 0U; e <= eventCount; ++e) {
    const std::size_t runEnd =
        e < eventCount ? path.events[e].rayPointIndex : count - 1U;
    for (std::size_t p = pos + 1U; p <= runEnd; ++p) {
      if (!std::isfinite(path.points[p].realTravelTime)) {
        throw ValidationError(
            "projected frequency point must contain only finite values");
      }
    }
    pos = e < eventCount ? runEnd + 1U : runEnd;
  }
}

std::size_t FrequencyProjector::projectSparseCheckpoints(
    const RayGeometryView& path, const FrequencySspPrepared& prepared,
    double sourceAmplitude, std::size_t stride,
    std::span<SparseCheckpointRecord> checkpoints,
    bool geometryPrevalidated) const {
  const double frequency = prepared.evaluator.frequency();
  if (prepared.absorption != absorption_) {
    throw ValidationError("projection SSP belongs to a different environment");
  }
  if (stride == 0U) {
    throw ValidationError("sparse checkpoint stride must be positive");
  }
  if (!geometryPrevalidated) {
    validateProjectionInput(path, frequency, sourceAmplitude);
  } else {
    if (!std::isfinite(frequency) || frequency <= 0.0) {
      throw ValidationError("projection frequency must be finite and positive");
    }
    if (!std::isfinite(sourceAmplitude) || sourceAmplitude < 0.0) {
      throw ValidationError(
          "projection source amplitude must be finite and non-negative");
    }
    if (path.points.empty()) {
      throw ValidationError("projected ray path must contain at least one point");
    }
  }
  if (path.elidedSteps != 0U && !prepared.lossless) {
    throw ValidationError(
        "projection of a lossy column requires retained absorption quadrature");
  }
  const std::size_t count = path.points.size();
  const std::size_t expectedCheckpoints =
      1U + (count - 1U) / stride + ((count - 1U) % stride != 0U ? 1U : 0U);
  if (checkpoints.size() != expectedCheckpoints) {
    throw ValidationError("sparse checkpoint buffer size does not match ray");
  }
  const std::size_t stepTotal = path.steps.size() + path.elidedSteps;
  const double minimumDepth = environment_.soundSpeedProfile().minimumDepth();
  const double maximumDepth = environment_.soundSpeedProfile().maximumDepth();
  const CLinearFrequencySsp* const cLinear = prepared.evaluator.asCLinear();

  std::size_t stepIndex = 0U;
  std::size_t eventIndex = 0U;
  std::size_t segmentIndex =
      prepared.evaluator.evaluate(path.points.front().position, 0U).segmentIndex;
  RayFrequencyPoint current{
      .complexTravelTime = {path.points.front().realTravelTime, 0.0},
      .amplitude = sourceAmplitude,
      .reflectionPhase = 0.0,
      .active = true,
  };
  requireFiniteProjectionPoint(current);
  std::size_t outIdx = 0U;
  checkpoints[outIdx++] = SparseCheckpointRecord{
      .complexTravelTime = current.complexTravelTime,
      .amplitude = current.amplitude,
      .reflectionPhase = current.reflectionPhase,
      .eventIndex = eventIndex,
      .segmentIndex = segmentIndex,
  };
  std::optional<std::size_t> firstInactive;
  if (count == 1U) {
    return count;
  }
  std::size_t nextCp = std::min(stride, count - 1U);
  std::optional<CLinearFrequencySsp::ComplexSpeed> carriedEnd;
  for (std::size_t edgeIndex = 0U; edgeIndex + 1U < count; ++edgeIndex) {
    current = stepProjectionEdge(
        environment_, path, prepared, cLinear, frequency, minimumDepth,
        maximumDepth, stepTotal, edgeIndex, current, stepIndex, eventIndex,
        segmentIndex, carriedEnd);
    const std::size_t pointIndex = edgeIndex + 1U;
    if (!current.active && !firstInactive) {
      firstInactive = pointIndex;
    }
    if (pointIndex == nextCp) {
      checkpoints[outIdx++] = SparseCheckpointRecord{
          .complexTravelTime = current.complexTravelTime,
          .amplitude = current.amplitude,
          .reflectionPhase = current.reflectionPhase,
          .eventIndex = eventIndex,
          .segmentIndex = segmentIndex,
      };
      nextCp = pointIndex == count - 1U
                   ? count
                   : pointIndex + std::min(stride, count - 1U - pointIndex);
    }
  }
  if (stepIndex != stepTotal || eventIndex != path.events.size()) {
    throw ValidationError(
        "projection did not consume every step and reflection event");
  }
  return firstInactive.value_or(count);
}

std::size_t FrequencyProjector::projectSparseCheckpointsLossless(
    const RayGeometryView& path, const FrequencySspPrepared& prepared,
    double sourceAmplitude, std::size_t stride,
    std::size_t sourceSegmentIndex,
    std::span<const SoundSpeedSample> reflectionWaterSamples,
    std::span<SparseCheckpointRecord> checkpoints,
    bool geometryPrevalidated) const {
  const double frequency = prepared.evaluator.frequency();
  if (prepared.absorption != absorption_) {
    throw ValidationError("projection SSP belongs to a different environment");
  }
  if (!prepared.lossless) {
    throw ValidationError("lossless sparse projection requires a lossless SSP");
  }
  if (stride == 0U) {
    throw ValidationError("sparse checkpoint stride must be positive");
  }
  if (!geometryPrevalidated) {
    validateSparseRayGeometry(path, sourceAmplitude,
                              /*validateLosslessSteps=*/true,
                              /*requireQuadrature=*/false);
    if (!std::isfinite(frequency) || frequency <= 0.0) {
      throw ValidationError("projection frequency must be finite and positive");
    }
  } else {
    if (!std::isfinite(frequency) || frequency <= 0.0) {
      throw ValidationError("projection frequency must be finite and positive");
    }
    if (!std::isfinite(sourceAmplitude) || sourceAmplitude < 0.0) {
      throw ValidationError(
          "projection source amplitude must be finite and non-negative");
    }
    if (path.points.empty()) {
      throw ValidationError("projected ray path must contain at least one point");
    }
  }
  const std::size_t count = path.points.size();
  const std::size_t eventCount = path.events.size();
  if (reflectionWaterSamples.size() != eventCount) {
    throw ValidationError(
        "lossless sparse reflection water sample count does not match events");
  }
  const std::size_t expectedCheckpoints =
      1U + (count - 1U) / stride + ((count - 1U) % stride != 0U ? 1U : 0U);
  if (checkpoints.size() != expectedCheckpoints) {
    throw ValidationError("sparse checkpoint buffer size does not match ray");
  }

  double currentTravelTime = path.points.front().realTravelTime;
  double amplitude = sourceAmplitude;
  double reflectionPhase = 0.0;
  bool active = true;
  std::size_t segmentIndex = sourceSegmentIndex;
  std::optional<std::size_t> firstInactive;

  std::size_t outIdx = 0U;
  checkpoints[outIdx++] = SparseCheckpointRecord{
      .complexTravelTime = {currentTravelTime, 0.0},
      .amplitude = amplitude,
      .reflectionPhase = reflectionPhase,
      .eventIndex = 0U,
      .segmentIndex = segmentIndex,
  };
  if (count == 1U) {
    return count;
  }

  std::size_t nextCp = std::min(stride, count - 1U);
  const auto advanceCp = [stride, count](std::size_t cp) noexcept -> std::size_t {
    return cp == count - 1U ? count : cp + std::min(stride, count - 1U - cp);
  };

  std::size_t pos = 0U;
  for (std::size_t e = 0U; e <= eventCount; ++e) {
    const std::size_t runEnd =
        e < eventCount ? path.events[e].rayPointIndex : count - 1U;
    if (runEnd > pos) {
      if (active && !amplitudeRemainsActive(amplitude)) {
        active = false;
        if (!firstInactive) {
          firstInactive = pos + 1U;
        }
      }
      while (nextCp <= runEnd) {
        checkpoints[outIdx++] = SparseCheckpointRecord{
            .complexTravelTime = {path.points[nextCp].realTravelTime, 0.0},
            .amplitude = amplitude,
            .reflectionPhase = reflectionPhase,
            .eventIndex = e,
            .segmentIndex = segmentIndex,
        };
        nextCp = advanceCp(nextCp);
      }
      pos = runEnd;
      currentTravelTime = path.points[runEnd].realTravelTime;
    }
    if (e < eventCount) {
      const SoundSpeedSample& waterSample = reflectionWaterSamples[e];
      segmentIndex = waterSample.segmentIndex;
      const BoundaryAcousticsResult acoustics = projectedReflectionAcoustics(
          environment_, path.events[e], waterSample, frequency);
      amplitude *= acoustics.amplitudeMultiplier;
      reflectionPhase += acoustics.phaseIncrement;
      active = active && amplitudeRemainsActive(amplitude);
      if (!std::isfinite(currentTravelTime) || !std::isfinite(amplitude) ||
          !std::isfinite(reflectionPhase)) {
        throw ValidationError(
            "projected frequency point must contain only finite values");
      }
      ++pos;
      if (!active && !firstInactive) {
        firstInactive = pos;
      }
      if (pos == nextCp) {
        checkpoints[outIdx++] = SparseCheckpointRecord{
            .complexTravelTime = {currentTravelTime, 0.0},
            .amplitude = amplitude,
            .reflectionPhase = reflectionPhase,
            .eventIndex = e + 1U,
            .segmentIndex = segmentIndex,
        };
        nextCp = advanceCp(nextCp);
      }
    }
  }
  return firstInactive.value_or(count);
}

std::size_t FrequencyProjector::projectRayLossless(
    const RayGeometryView& path, const FrequencySspPrepared& prepared,
    double sourceAmplitude,
    std::span<const SoundSpeedSample> reflectionWaterSamples,
    std::span<RayFrequencyPoint> fullPoints,
    std::vector<RayFrequencyPoint>* influencePoints,
    std::span<RayFrequencyPoint> eventPoints,
    bool geometryPrevalidated) const {
  const double frequency = prepared.evaluator.frequency();
  if (prepared.absorption != absorption_) {
    throw ValidationError("projection SSP belongs to a different environment");
  }
  if (!prepared.lossless) {
    throw ValidationError("lossless ray projection requires a lossless SSP");
  }
  if (!fullPoints.empty() && influencePoints != nullptr) {
    throw ValidationError(
        "lossless ray projection cannot write both fullPoints and influencePoints");
  }
  if (!geometryPrevalidated) {
    validateSparseRayGeometry(path, sourceAmplitude,
                              /*validateLosslessSteps=*/true,
                              /*requireQuadrature=*/false);
    if (!std::isfinite(frequency) || frequency <= 0.0) {
      throw ValidationError("projection frequency must be finite and positive");
    }
  } else {
    if (!std::isfinite(frequency) || frequency <= 0.0) {
      throw ValidationError("projection frequency must be finite and positive");
    }
    if (!std::isfinite(sourceAmplitude) || sourceAmplitude < 0.0) {
      throw ValidationError(
          "projection source amplitude must be finite and non-negative");
    }
    if (path.points.empty()) {
      throw ValidationError("projected ray path must contain at least one point");
    }
  }
  const std::size_t count = path.points.size();
  const std::size_t eventCount = path.events.size();
  if (reflectionWaterSamples.size() != eventCount) {
    throw ValidationError(
        "lossless reflection water sample count does not match events");
  }
  if (!fullPoints.empty() && fullPoints.size() != count) {
    throw ValidationError("lossless output point buffer size does not match ray");
  }
  if (!eventPoints.empty() && eventPoints.size() != eventCount) {
    throw ValidationError("lossless event point buffer size does not match events");
  }

  RayFrequencyPoint current{
      .complexTravelTime = {path.points.front().realTravelTime, 0.0},
      .amplitude = sourceAmplitude,
      .reflectionPhase = 0.0,
      .active = true,
  };
  requireFiniteProjectionPoint(current);
  std::optional<std::size_t> firstInactive;
  const bool writeFull = !fullPoints.empty();
  const bool writeInfluence = influencePoints != nullptr;
  const auto ensureInfluenceCapacity = [&](std::size_t neededTotal) {
    if (influencePoints->capacity() >= neededTotal) return;
    std::size_t cap = influencePoints->capacity();
    while (cap < neededTotal) {
      const auto grow = cap < 256U ? std::max<std::size_t>(cap, 1U)
                                   : std::max<std::size_t>(256U, cap / 4U);
      cap = std::min(count, cap + grow);
      if (cap == count) break;
    }
    influencePoints->reserve(std::max(cap, neededTotal));
  };
  if (writeFull) {
    fullPoints[0U] = current;
  }
  if (writeInfluence) {
    influencePoints->clear();
    if (amplitudeRemainsActive(sourceAmplitude) && eventCount == 0U) {
      influencePoints->reserve(count);
    } else {
      ensureInfluenceCapacity(1U);
    }
    influencePoints->push_back(current);
  }
  if (count == 1U) {
    return count;
  }

  std::size_t pos = 0U;
  for (std::size_t e = 0U; e <= eventCount; ++e) {
    const std::size_t runEnd =
        e < eventCount ? path.events[e].rayPointIndex : count - 1U;
    if (runEnd > pos) {
      const bool nextActive = current.active && amplitudeRemainsActive(current.amplitude);
      if (!nextActive && !firstInactive) {
        firstInactive = pos + 1U;
      }
      const bool hadFirstInactive = firstInactive.has_value();
      current.active = nextActive;
      if (writeFull) {
        const std::size_t steps = runEnd - pos;
        const std::size_t tauStride = path.points.scalarStrideBytes();
        const unsigned char* tauPtr = path.points.realTravelTimeBytes(pos + 1U);
        const double amp = current.amplitude;
        const double reflPhase = current.reflectionPhase;
        const bool act = current.active;
        RayFrequencyPoint* const dst = fullPoints.data() + (pos + 1U);
        for (std::size_t i = 0U; i < steps; ++i) {
          const double tau = *reinterpret_cast<const double*>(tauPtr);
          tauPtr += tauStride;
          dst[i].complexTravelTime = {tau, 0.0};
          dst[i].amplitude = amp;
          dst[i].reflectionPhase = reflPhase;
          dst[i].active = act;
        }
      } else if (writeInfluence) {
        if (!hadFirstInactive) {
          const std::size_t steps = runEnd - pos;
          ensureInfluenceCapacity(influencePoints->size() + steps);
          const std::size_t tauStride = path.points.scalarStrideBytes();
          const unsigned char* tauPtr = path.points.realTravelTimeBytes(pos + 1U);
          const double amp = current.amplitude;
          const double reflPhase = current.reflectionPhase;
          const bool act = current.active;
          for (std::size_t i = 0U; i < steps; ++i) {
            const double tau = *reinterpret_cast<const double*>(tauPtr);
            tauPtr += tauStride;
            influencePoints->emplace_back(std::complex<double>{tau, 0.0}, amp, reflPhase, act);
          }
        } else if (influencePoints->size() <= *firstInactive) {
          current.complexTravelTime = {path.points[*firstInactive].realTravelTime, 0.0};
          ensureInfluenceCapacity(influencePoints->size() + 1U);
          influencePoints->push_back(current);
          if (eventPoints.empty()) {
            return *firstInactive;
          }
        }
      }
      current.complexTravelTime = {path.points[runEnd].realTravelTime, 0.0};
      pos = runEnd;
    }
    if (e < eventCount) {
      const SoundSpeedSample& waterSample = reflectionWaterSamples[e];
      const BoundaryAcousticsResult acoustics = projectedReflectionAcoustics(
          environment_, path.events[e], waterSample, frequency);
      current.amplitude *= acoustics.amplitudeMultiplier;
      current.reflectionPhase += acoustics.phaseIncrement;
      current.active = current.active && amplitudeRemainsActive(current.amplitude);
      requireFiniteProjectionPoint(current);
      ++pos;
      if (!current.active && !firstInactive) {
        firstInactive = pos;
      }
      if (writeFull) {
        fullPoints[pos] = current;
      } else if (writeInfluence && (!firstInactive || pos <= *firstInactive)) {
        ensureInfluenceCapacity(influencePoints->size() + 1U);
        influencePoints->push_back(current);
        if (firstInactive && eventPoints.empty()) {
          return *firstInactive;
        }
      }
      if (!eventPoints.empty()) {
        eventPoints[e] = current;
      }
    }
  }
  return firstInactive.value_or(count);
}

std::size_t FrequencyProjector::appendSparseSegment(
    const RayGeometryView& path, const FrequencySspPrepared& prepared,
    double sourceAmplitude, std::size_t checkpointPoint,
    const SparseCheckpointRecord& saved, bool activeAtCheckpoint,
    std::optional<std::size_t> knownFirstInactive,
    std::size_t targetPointCount, bool initializePrefix,
    ProjectionPrefix& prefix, bool geometryPrevalidated) const {
  const double frequency = prepared.evaluator.frequency();
  if (prepared.absorption != absorption_) {
    throw ValidationError("projection SSP belongs to a different environment");
  }
  if (!geometryPrevalidated) {
    validateProjectionInput(path, frequency, sourceAmplitude);
  } else {
    if (!std::isfinite(frequency) || frequency <= 0.0) {
      throw ValidationError("projection frequency must be finite and positive");
    }
    if (!std::isfinite(sourceAmplitude) || sourceAmplitude < 0.0) {
      throw ValidationError(
          "projection source amplitude must be finite and non-negative");
    }
    if (path.points.empty()) {
      throw ValidationError("projected ray path must contain at least one point");
    }
  }
  if (targetPointCount == 0U || targetPointCount > path.points.size() ||
      checkpointPoint >= targetPointCount) {
    throw ValidationError("projection prefix target is outside geometry");
  }
  if (path.elidedSteps != 0U && !prepared.lossless) {
    throw ValidationError(
        "projection of a lossy column requires retained absorption quadrature");
  }
  const std::size_t stepTotal = path.steps.size() + path.elidedSteps;
  if (saved.eventIndex > path.events.size() ||
      checkpointPoint < saved.eventIndex ||
      checkpointPoint - saved.eventIndex > stepTotal) {
    throw ValidationError("projection checkpoint does not match geometry");
  }
  std::size_t eventIndex = saved.eventIndex;
  std::size_t stepIndex = checkpointPoint - eventIndex;
  std::size_t segmentIndex = saved.segmentIndex;

  RayFrequencyPoint current{
      .complexTravelTime = saved.complexTravelTime,
      .amplitude = saved.amplitude,
      .reflectionPhase = saved.reflectionPhase,
      .active = activeAtCheckpoint,
  };
  requireFiniteProjectionPoint(current);
  if (current.amplitude < 0.0) {
    throw ValidationError("projection checkpoint amplitude must be non-negative");
  }
  validateEventCursorAtPoint(path, checkpointPoint, eventIndex);
  if (initializePrefix) {
    prefix.state.points.clear();
    prefix.pointOffset = checkpointPoint;
    prefix.state.frequency = frequency;
    prefix.elideInactiveTail = false;
    prefix.sourceAmplitude = sourceAmplitude;
    prefix.geometryIdentity = path.points;
    prefix.quadratureIdentity = path.steps.data();
    prefix.reflectionIdentity = path.events.data();
    prefix.quadratureCount = stepTotal;
    prefix.reflectionCount = path.events.size();
    prefix.absorptionIdentity = absorption_.get();
    prefix.startEventIndex = eventIndex;
    prefix.startSegmentIndex = segmentIndex;
    prefix.firstInactivePoint = knownFirstInactive;
  } else {
    if (prefix.state.points.empty() ||
        prefix.geometryIdentity != path.points ||
        prefix.quadratureIdentity != path.steps.data() ||
        prefix.reflectionIdentity != path.events.data() ||
        prefix.quadratureCount != stepTotal ||
        prefix.reflectionCount != path.events.size() ||
        prefix.absorptionIdentity != absorption_.get() ||
        prefix.state.frequency != frequency ||
        prefix.sourceAmplitude != sourceAmplitude ||
        prefix.preparedPointCount() != checkpointPoint) {
      throw ValidationError("projection prefix does not match requested state");
    }
    if (knownFirstInactive.has_value() && !prefix.firstInactivePoint) {
      prefix.firstInactivePoint = knownFirstInactive;
    }
  }
  if (!activeAtCheckpoint &&
      (!prefix.firstInactivePoint || *prefix.firstInactivePoint > checkpointPoint)) {
    prefix.firstInactivePoint = checkpointPoint;
  }

  prefix.state.points.push_back(current);
  if (prepared.lossless) {
    const std::size_t eventCount = path.events.size();
    const bool checkSteps = !geometryPrevalidated && path.elidedSteps == 0U;
    std::size_t pointIndex = checkpointPoint;
    while (pointIndex + 1U < targetPointCount) {
      const std::size_t nextEventPt =
          eventIndex < eventCount ? path.events[eventIndex].rayPointIndex
                                  : path.points.size();
      if (nextEventPt < pointIndex) {
        throw ValidationError("projection reflection event precedes current point");
      }
      const std::size_t runEnd = std::min(targetPointCount - 1U, nextEventPt);
      if (runEnd > pointIndex) {
        const std::size_t steps = runEnd - pointIndex;
        if (steps > stepTotal - stepIndex) {
          throw ValidationError(
              "projection path transition is missing quadrature data");
        }
        if (checkSteps) {
          for (std::size_t s = 0U; s < steps; ++s) {
            const StepQuadrature& q = path.steps[stepIndex + s];
            if (!std::isfinite(q.startWeight) || !std::isfinite(q.midpointWeight) ||
                q.startWeight < 0.0 || q.midpointWeight < 0.0) {
              throw ValidationError(
                  "projection quadrature weights must be finite and non-negative");
            }
          }
        }
        if (!std::isfinite(current.amplitude) || !std::isfinite(current.reflectionPhase)) {
          throw ValidationError(
              "projected frequency point must contain only finite values");
        }
        current.active = current.active && amplitudeRemainsActive(current.amplitude);
        if (!current.active && !prefix.firstInactivePoint) {
          prefix.firstInactivePoint = pointIndex + 1U;
        }
        const std::size_t tauStride = path.points.scalarStrideBytes();
        const unsigned char* tauPtr = path.points.realTravelTimeBytes(pointIndex + 1U);
        const double amp = current.amplitude;
        const double reflPhase = current.reflectionPhase;
        const bool act = current.active;
        if (geometryPrevalidated) {
          for (std::size_t i = 0U; i < steps; ++i) {
            const double tau = *reinterpret_cast<const double*>(tauPtr);
            tauPtr += tauStride;
            prefix.state.points.emplace_back(std::complex<double>{tau, 0.0}, amp, reflPhase, act);
          }
        } else {
          for (std::size_t i = 0U; i < steps; ++i) {
            const double tau = *reinterpret_cast<const double*>(tauPtr);
            tauPtr += tauStride;
            if (!std::isfinite(tau)) [[unlikely]] {
              throw ValidationError(
                  "projected frequency point must contain only finite values");
            }
            prefix.state.points.emplace_back(std::complex<double>{tau, 0.0}, amp, reflPhase, act);
          }
        }
        current.complexTravelTime = {path.points[runEnd].realTravelTime, 0.0};
        stepIndex += steps;
        pointIndex = runEnd;
      }
      if (pointIndex + 1U < targetPointCount) {
        if (eventIndex >= eventCount ||
            path.events[eventIndex].rayPointIndex != pointIndex) {
          throw ValidationError("projection reflection event does not match point index");
        }
        const ReflectionEvent& event = path.events[eventIndex];
        const SoundSpeedSample waterSample = prepared.evaluator.evaluate(
            event.position, segmentIndex, reflectionWaterEdge(environment_, event));
        segmentIndex = waterSample.segmentIndex;
        const BoundaryAcousticsResult acoustics = projectedReflectionAcoustics(
            environment_, event, waterSample, frequency);
        current.amplitude *= acoustics.amplitudeMultiplier;
        current.reflectionPhase += acoustics.phaseIncrement;
        current.active = current.active && amplitudeRemainsActive(current.amplitude);
        requireFiniteProjectionPoint(current);
        ++eventIndex;
        ++pointIndex;
        prefix.state.points.push_back(current);
        if (!current.active && !prefix.firstInactivePoint) {
          prefix.firstInactivePoint = pointIndex;
        }
      }
    }
  } else {
    const double minimumDepth = environment_.soundSpeedProfile().minimumDepth();
    const double maximumDepth = environment_.soundSpeedProfile().maximumDepth();
    const CLinearFrequencySsp* const cLinear = prepared.evaluator.asCLinear();
    std::optional<CLinearFrequencySsp::ComplexSpeed> carriedEnd;
    for (std::size_t edgeIndex = checkpointPoint;
         edgeIndex + 1U < targetPointCount; ++edgeIndex) {
      current = stepProjectionEdge(
          environment_, path, prepared, cLinear, frequency, minimumDepth,
          maximumDepth, stepTotal, edgeIndex, current, stepIndex, eventIndex,
          segmentIndex, carriedEnd);
      prefix.state.points.push_back(current);
      if (!current.active && !prefix.firstInactivePoint) {
        prefix.firstInactivePoint = edgeIndex + 1U;
      }
    }
  }
  prefix.stepIndex = stepIndex;
  prefix.eventIndex = eventIndex;
  prefix.segmentIndex = segmentIndex;
  if (targetPointCount == path.points.size() &&
      (stepIndex != stepTotal || eventIndex != path.events.size())) {
    throw ValidationError(
        "projection did not consume every step and reflection event");
  }
  return targetPointCount - 1U - checkpointPoint;
}

ProjectionCheckpoint FrequencyProjector::checkpoint(const ProjectionPrefix& prefix) const {
  if (prefix.state.points.empty() || prefix.absorptionIdentity != absorption_.get())
    throw ValidationError("cannot checkpoint an empty or foreign projection");
  if (prefix.state.influenceGeometryPointCount != 0U)
    throw ValidationError("cannot checkpoint an influence-only projection");
  ProjectionCheckpoint saved;
  static_cast<ProjectionContinuation&>(saved) = prefix;
  saved.point = prefix.state.points.back();
  saved.frequency = prefix.state.frequency;
  saved.pointIndex = prefix.preparedPointCount() - 1U;
  return saved;
}

void FrequencyProjector::restore(const RayGeometryView& path,
    const FrequencySspPrepared& prepared, double sourceAmplitude,
    const ProjectionCheckpoint& saved, ProjectionPrefix& prefix) const {
  // resume validates the full geometry/physics identity and cursor counts.
  // All checkpoints originate from a validated projection, so restoring does
  // not rescan every reflection in an otherwise local window query.
  ProjectionPrefix restored;
  static_cast<ProjectionContinuation&>(restored) = saved;
  restored.pointOffset = saved.pointIndex;
  restored.startEventIndex = saved.eventIndex;
  restored.startSegmentIndex = saved.segmentIndex;
  restored.state.frequency = saved.frequency;
  restored.state.points.push_back(saved.point);
  if (saved.pointIndex == std::numeric_limits<std::size_t>::max())
    throw ValidationError("projection checkpoint index overflows size_t");
  resume(path, prepared, sourceAmplitude, saved.pointIndex + 1U, restored);
  prefix = std::move(restored);
}

}  // namespace swift_ray::core
