#include "swift_ray/grid/single_frequency_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "whole_ray_projection.hpp"
#include "swift_ray/core/cache/ray_path_cache.hpp"
#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/beam_epsilon.hpp"
#include "swift_ray/core/field/frequency_projector.hpp"
#include "swift_ray/core/field/geometric_gaussian_influence.hpp"
#include "swift_ray/core/field/geometric_hat_influence.hpp"
#include "swift_ray/core/field/pressure_scaling.hpp"
#include "swift_ray/core/field/ray_centered_cerveny_influence.hpp"
#include "swift_ray/core/model/sound_speed_evaluator.hpp"
#include "swift_ray/core/ray/geometry_tracer.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;
namespace {

using Clock = std::chrono::steady_clock;

[[nodiscard]] double elapsedSeconds(Clock::time_point begin,
                                    Clock::time_point end) {
  return std::chrono::duration<double>(end - begin).count();
}

void requireSimulationFrequency(const SimulationCase& simulation,
                                double frequency) {
  const std::vector<double>& frequencies = simulation.frequencies().values();
  if (!std::isfinite(frequency) ||
      !std::binary_search(frequencies.begin(), frequencies.end(), frequency)) {
    throw ValidationError(
        "requested frequency does not belong to the simulation");
  }
}

void accumulateFrequencyTimings(SingleFrequencyTimings& total,
                                const SingleFrequencyTimings& value) {
  total.traceSeconds += value.traceSeconds;
  total.projectSeconds += value.projectSeconds;
  total.preparedSspCount += value.preparedSspCount;
  total.preparedSspSeconds += value.preparedSspSeconds;
  total.influenceSeconds += value.influenceSeconds;
  total.scaleSeconds += value.scaleSeconds;
  accumulateCartesianCervenyStatistics(total.influenceStatistics,
                                       value.influenceStatistics);
}

}  // namespace

struct SingleFrequencySolver::SourceInfluenceAccumulator {
  const SimulationCase& simulation;
  const Source& source;
  const LaunchFanPlan& launchFan;
  double frequency{};
  double epsilonMultiplier{};
  double loopRange{};
  CartesianCervenySettings influenceSettings{};
  SoundSpeedSample sourceSample{};
  double sourceSoundSpeed{};
  std::optional<FrequencyWorkspace> coherentWorkspace;
  std::optional<IntensityWorkspace> intensityWorkspace;
  FrequencyProjector projector;
  std::optional<CartesianCervenyInfluence> cartesianCervenyInfluence;
  std::optional<RayCenteredCervenyInfluence> rayCenteredCervenyInfluence;
  std::optional<GeometricHatInfluence> geometricHatInfluence;
  std::optional<GeometricGaussianInfluence> geometricGaussianInfluence;
  std::shared_ptr<const FrequencySspPrepared> prepared;
  WholeRayProjection projection{ProjectionTail::ElideInactive};
  double setupSeconds{};
  double projectSeconds{};
  double influenceSeconds{};
  std::size_t totalRayPointCount{};
  CartesianCervenyStatistics influenceStatistics{};

  SourceInfluenceAccumulator(const SimulationCase& sim, double freq,
                             std::size_t sourceIndex, double epsMult,
                             double loopRng, CartesianCervenySettings settings,
                             bool prepareSspNow)
      : simulation(sim),
        source(sim.sources()[sourceIndex]),
        launchFan(sim.launchFanPlan()),
        frequency(freq),
        epsilonMultiplier(epsMult),
        loopRange(loopRng),
        influenceSettings(settings),
        projector(sim.environment()) {
    const GeometrySspEvaluator soundSpeedProfile(
        simulation.environment().soundSpeedProfile());
    sourceSample = soundSpeedProfile.evaluate(
        Vec2{.range = 0.0, .depth = source.depth}, 0U);
    sourceSoundSpeed = sourceSample.soundSpeed;
    if (simulation.beamFamily() != BeamFamily::CervenyGaussian &&
        simulation.beamFamily() != BeamFamily::GeometricHat &&
        simulation.beamFamily() != BeamFamily::GeometricGaussian) {
      throw ValidationError(
          "single-frequency TL solver supports only Cerveny, Cartesian or "
          "ray-centered geometric hat, and Cartesian geometric B beams");
    }
    switch (fieldAccumulationKind(simulation.runMode())) {
      case FieldAccumulationKind::ComplexPressure:
        coherentWorkspace.emplace(frequency, simulation.receivers());
        break;
      case FieldAccumulationKind::Intensity:
        intensityWorkspace.emplace(frequency, simulation.receivers());
        break;
      case FieldAccumulationKind::None:
        throw ValidationError(
            "field solver cannot accumulate a non-field run mode");
    }
    if (simulation.beamFamily() == BeamFamily::GeometricHat) {
      geometricHatInfluence.emplace(simulation.receivers(),
                                    simulation.cervenyCoordinateSystem(),
                                    simulation.sourceGeometry());
    } else if (simulation.beamFamily() == BeamFamily::GeometricGaussian) {
      geometricGaussianInfluence.emplace(simulation.receivers(),
                                         simulation.sourceGeometry());
    } else {
      switch (simulation.cervenyCoordinateSystem()) {
        case CervenyCoordinateSystem::Cartesian:
          cartesianCervenyInfluence.emplace(
              simulation.environment(), simulation.receivers(), influenceSettings,
              simulation.beamWidthMode(), simulation.sourceGeometry());
          break;
        case CervenyCoordinateSystem::RayCentered:
          rayCenteredCervenyInfluence.emplace(
              simulation.environment(), simulation.receivers(), influenceSettings,
              simulation.beamWidthMode(), simulation.runMode(),
              simulation.fieldComponent(), simulation.sourceGeometry());
          break;
      }
    }
    const auto prepareBegin = Clock::now();
    if (prepareSspNow) {
      prepared = projector.prepare(frequency);
    }
    setupSeconds = elapsedSeconds(prepareBegin, Clock::now());
    projectSeconds = setupSeconds;
  }

  void accumulateRay(const RayPath& path) {
    totalRayPointCount += path.points.size();
    const Clock::time_point projectBegin = Clock::now();
    const double patternAmplitude =
        simulation.sourceBeamPattern().amplitudeForLaunchAngle(
            path.launchAngle);
    const double baseSourceAmplitude = source.amplitude * patternAmplitude;
    const double projectedSourceAmplitude =
        usesLloydMirror(simulation.runMode())
            ? semiCoherentProjectedSourceAmplitude(
                  baseSourceAmplitude, frequency, sourceSoundSpeed,
                  source.depth, path.launchAngle)
            : baseSourceAmplitude;
    if (!std::isfinite(projectedSourceAmplitude) ||
        projectedSourceAmplitude < 0.0) {
      throw ValidationError(
          "source beam pattern produced an invalid projected amplitude");
    }
    const RayFrequencyState& frequencyState =
        projection.project(projector, *prepared, path, projectedSourceAmplitude);
    const Clock::time_point projectEnd = Clock::now();
    if (geometricGaussianInfluence.has_value() &&
        coherentWorkspace.has_value()) {
      static_cast<void>(geometricGaussianInfluence->accumulatePrevalidated(
          *coherentWorkspace, path, frequencyState, launchFan.launchAngleStep));
    } else if (geometricGaussianInfluence.has_value()) {
      static_cast<void>(geometricGaussianInfluence->accumulateIntensityPrevalidated(
          *intensityWorkspace, path, frequencyState,
          launchFan.launchAngleStep));
    } else if (geometricHatInfluence.has_value() &&
               coherentWorkspace.has_value()) {
      static_cast<void>(geometricHatInfluence->accumulatePrevalidated(
          *coherentWorkspace, path, frequencyState, launchFan.launchAngleStep));
    } else if (geometricHatInfluence.has_value()) {
      static_cast<void>(geometricHatInfluence->accumulateIntensityPrevalidated(
          *intensityWorkspace, path, frequencyState,
          launchFan.launchAngleStep));
    } else if (coherentWorkspace.has_value()) {
      const BeamEpsilon epsilon = pickBeamEpsilon(
          simulation.beamWidthMode(), frequency, sourceSoundSpeed,
          sourceSample.soundSpeedGradient.depth, path.launchAngle,
          launchFan.launchAngleStep, loopRange, epsilonMultiplier);
      if (cartesianCervenyInfluence.has_value()) {
        static_cast<void>(cartesianCervenyInfluence->accumulatePrevalidated(
            *coherentWorkspace, path, frequencyState, epsilon.value,
            influenceSettings.collectStatistics ? &influenceStatistics
                                                : nullptr));
      } else {
        static_cast<void>(rayCenteredCervenyInfluence->accumulatePrevalidated(
            *coherentWorkspace, path, frequencyState, epsilon.value));
      }
    } else {
      const BeamEpsilon epsilon = pickBeamEpsilon(
          simulation.beamWidthMode(), frequency, sourceSoundSpeed,
          sourceSample.soundSpeedGradient.depth, path.launchAngle,
          launchFan.launchAngleStep, loopRange, epsilonMultiplier);
      if (cartesianCervenyInfluence.has_value()) {
        static_cast<void>(
            cartesianCervenyInfluence->accumulateIntensityPrevalidated(
                *intensityWorkspace, path, frequencyState, epsilon.value,
                influenceSettings.collectStatistics ? &influenceStatistics
                                                    : nullptr));
      } else {
        static_cast<void>(
            rayCenteredCervenyInfluence->accumulateIntensityPrevalidated(
                *intensityWorkspace, path, frequencyState, epsilon.value));
      }
    }
    const Clock::time_point influenceEnd = Clock::now();
    projectSeconds += elapsedSeconds(projectBegin, projectEnd);
    influenceSeconds += elapsedSeconds(projectEnd, influenceEnd);
  }

  SingleFrequencyResult finish(std::size_t rayCount, std::size_t rayCacheBytes,
                               std::size_t residentRayCacheBytes,
                               double traceSeconds,
                               WorkspaceDelivery delivery) {
    const Clock::time_point scaleBegin = Clock::now();
    const bool geometricNormalization =
        simulation.beamFamily() != BeamFamily::CervenyGaussian;
    FrequencyWorkspace workspace =
        coherentWorkspace.has_value() ? std::move(*coherentWorkspace)
        : geometricNormalization
            ? scaleGeometricIntensityToPressure(
                  *intensityWorkspace, simulation.receivers(),
                  launchFan.launchAngleStep, sourceSoundSpeed,
                  simulation.sourceGeometry())
            : scaleCartesianIntensityToPressure(
                  *intensityWorkspace, simulation.receivers(),
                  launchFan.launchAngleStep, sourceSoundSpeed,
                  simulation.sourceGeometry());
    if (coherentWorkspace.has_value() && delivery == WorkspaceDelivery::Scaled) {
      if (geometricNormalization) {
        scaleCoherentGeometricPressure(
            workspace, simulation.receivers(), launchFan.launchAngleStep,
            sourceSoundSpeed, simulation.sourceGeometry());
      } else {
        scaleCoherentCartesianPressure(
            workspace, simulation.receivers(), launchFan.launchAngleStep,
            sourceSoundSpeed, simulation.sourceGeometry());
      }
    }
    const Clock::time_point scaleEnd = Clock::now();

    return SingleFrequencyResult{
        .workspace = std::move(workspace),
        .additionalSourceWorkspaces = {},
        .rayCount = rayCount,
        .totalRayPointCount = totalRayPointCount,
        .rayCacheBytes = rayCacheBytes,
        .residentRayCacheBytes = residentRayCacheBytes,
        .timings = SingleFrequencyTimings{
            .traceSeconds = traceSeconds,
            .projectSeconds = projectSeconds,
            .preparedSspCount = prepared ? 1U : 0U,
            .preparedSspSeconds = setupSeconds,
            .influenceSeconds = influenceSeconds,
            .scaleSeconds = delivery == WorkspaceDelivery::Raw
                                ? 0.0
                                : elapsedSeconds(scaleBegin, scaleEnd),
            .influenceStatistics = influenceStatistics},
        .requestedTraceWorkerCount = 1U,
        .effectiveTraceWorkerCount = 1U,
        .traceWorkerSecondsBySource = {}};
  }
};

SingleFrequencyResult SingleFrequencySolver::solve(
    const SimulationCase& simulation, double epsilonMultiplier,
    double loopRange, CartesianCervenySettings influenceSettings,
    RayFanTraceSettings traceSettings) {
  if (simulation.frequencies().size() != 1U) {
    throw ValidationError(
        "single-frequency solve requires exactly one frequency");
  }
  return solveAtFrequency(simulation, simulation.frequencies().values().front(),
                          epsilonMultiplier, loopRange, influenceSettings,
                          traceSettings);
}

std::size_t SingleFrequencyResult::sourceCount() const noexcept {
  return 1U + additionalSourceWorkspaces.size();
}

const FrequencyWorkspace& SingleFrequencyResult::sourceWorkspace(
    std::size_t sourceIndex) const {
  if (sourceIndex == 0U) {
    return workspace;
  }
  if (sourceIndex > additionalSourceWorkspaces.size()) {
    throw ValidationError("source workspace index is out of range");
  }
  return additionalSourceWorkspaces[sourceIndex - 1U];
}

SingleFrequencyResult SingleFrequencySolver::solveFrequencyFromSourceCache(
    const SimulationCase& simulation, double frequency,
    const RayPathCache& rayCache, std::size_t sourceIndex,
    double epsilonMultiplier, double loopRange,
    CartesianCervenySettings influenceSettings, WorkspaceDelivery delivery) {
  requireSimulationFrequency(simulation, frequency);
  if (!isTransmissionLossMode(simulation.runMode())) {
    throw ValidationError(
        "single-frequency field solver requires a transmission-loss run "
        "mode");
  }
  rayCache.validateProjectionInputs(simulation, sourceIndex,
      std::span<const double>(&frequency, 1U), "frequency projection");
  SourceInfluenceAccumulator accumulator(
      simulation, frequency, sourceIndex, epsilonMultiplier, loopRange,
      influenceSettings, /*prepareSspNow=*/!rayCache.empty());
  for (const RayPath& path : rayCache.paths()) {
    accumulator.accumulateRay(path);
  }
  const auto cacheBytes = rayCache.memoryFootprintBytes();
  return accumulator.finish(rayCache.size(), cacheBytes, cacheBytes, 0.0, delivery);
}

SingleFrequencyResult SingleFrequencySolver::solveFrequencyFromCache(
    const SimulationCase& simulation, double frequency,
    const RayPathCache& rayCache, double epsilonMultiplier, double loopRange,
    CartesianCervenySettings influenceSettings) {
  return solveFrequencyFromSourceCache(simulation, frequency, rayCache, 0U,
                                       epsilonMultiplier, loopRange,
                                       influenceSettings);
}

SingleFrequencyResult SingleFrequencySolver::solveAtFrequency(
    const SimulationCase& simulation, double frequency,
    double epsilonMultiplier, double loopRange,
    CartesianCervenySettings influenceSettings,
    RayFanTraceSettings traceSettings) {
  requireSimulationFrequency(simulation, frequency);
  if (!isTransmissionLossMode(simulation.runMode())) {
    throw ValidationError(
        "single-frequency field solver requires a transmission-loss run "
        "mode");
  }
  // Stream each source's fan through a bounded reusable ray buffer without
  // materializing a full RayPathCache; rays are projected and accumulated in
  // strictly ascending launch-angle order so binary32 summation stays bitwise
  // identical to cached reuse.
  const std::size_t sourceCount = simulation.sourceCount();
  std::vector<FrequencyWorkspace> sourceWorkspaces;
  sourceWorkspaces.reserve(sourceCount);
  std::vector<std::vector<double>> traceWorkerSecondsBySource;
  traceWorkerSecondsBySource.reserve(sourceCount);
  SingleFrequencyTimings totalTimings;
  std::size_t rayCount = 0U;
  std::size_t totalRayPointCount = 0U;
  std::size_t peakRayCacheBytes = 0U;
  std::size_t residentRayCacheBytes = 0U;
  std::size_t requestedWorkers = traceSettings.workerCount;
  std::size_t effectiveWorkers = 1U;
  for (std::size_t sourceIndex = 0U; sourceIndex < sourceCount; ++sourceIndex) {
    SourceInfluenceAccumulator accumulator(
        simulation, frequency, sourceIndex, epsilonMultiplier, loopRange,
        influenceSettings, /*prepareSspNow=*/true);
    RayFanStreamResult stream = swift_ray::core::RayFanTracer::streamSourceFan(
        simulation, sourceIndex,
        [&](std::size_t, const RayPath& path) {
          accumulator.accumulateRay(path);
        },
        traceSettings, RayFanTraceProduct::TransmissionLoss, frequency);
    SingleFrequencyResult sourceResult = accumulator.finish(
        stream.rayCount, stream.peakRayBufferBytes, stream.peakRayBufferBytes,
        stream.traceSeconds, WorkspaceDelivery::Scaled);
    if (sourceIndex == 0U) {
      requestedWorkers = stream.requestedWorkerCount;
      effectiveWorkers = stream.effectiveWorkerCount;
    }
    rayCount += sourceResult.rayCount;
    totalRayPointCount += sourceResult.totalRayPointCount;
    peakRayCacheBytes = std::max(peakRayCacheBytes, sourceResult.rayCacheBytes);
    residentRayCacheBytes =
        std::max(residentRayCacheBytes, sourceResult.residentRayCacheBytes);
    accumulateFrequencyTimings(totalTimings, sourceResult.timings);
    sourceWorkspaces.push_back(std::move(sourceResult.workspace));
    traceWorkerSecondsBySource.push_back(std::move(stream.workerSeconds));
  }
  std::vector<FrequencyWorkspace> additionalSourceWorkspaces;
  additionalSourceWorkspaces.reserve(sourceWorkspaces.size() - 1U);
  for (std::size_t index = 1U; index < sourceWorkspaces.size(); ++index) {
    additionalSourceWorkspaces.push_back(std::move(sourceWorkspaces[index]));
  }
  return SingleFrequencyResult{
      .workspace = std::move(sourceWorkspaces.front()),
      .additionalSourceWorkspaces = std::move(additionalSourceWorkspaces),
      .rayCount = rayCount,
      .totalRayPointCount = totalRayPointCount,
      .rayCacheBytes = peakRayCacheBytes,
      .residentRayCacheBytes = residentRayCacheBytes,
      .timings = totalTimings,
      .requestedTraceWorkerCount = requestedWorkers,
      .effectiveTraceWorkerCount = effectiveWorkers,
      .traceWorkerSecondsBySource = std::move(traceWorkerSecondsBySource)};
}

}  // namespace swift_ray::grid
