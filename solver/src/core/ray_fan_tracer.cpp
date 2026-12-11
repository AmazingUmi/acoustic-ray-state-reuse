#include "swift_ray/core/ray_fan_tracer.hpp"
#include "swift_ray/core/field/frequency_activity_limit.hpp"
#include "swift_ray/core/field/frequency_projector.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <vector>
#include <numbers>
#include <string>
#include <thread>
#include <utility>
#include "swift_ray/core/error.hpp"
#include "swift_ray/core/ray/geometry_tracer.hpp"
namespace swift_ray::core {
using namespace swift_ray::core;
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t kTraceBlockRays = 16U;
constexpr std::size_t kSingleWorkerStreamBlockRays = 8U;

std::size_t traceBlockCount(std::size_t launchCount) noexcept {
  return launchCount / kTraceBlockRays + (launchCount % kTraceBlockRays != 0U);
}

std::size_t rayBufferMemoryBytes(const std::vector<RayPath>& paths) noexcept {
  std::size_t bytes = paths.capacity() * sizeof(RayPath);
  for (const RayPath& path : paths) {
    bytes += path.points.capacity() * sizeof(RayState) +
             path.steps.capacity() * sizeof(StepQuadrature) +
             path.events.capacity() * sizeof(ReflectionEvent);
  }
  return bytes;
}

double elapsedSeconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double>(end - begin).count();
}
// Product-specific abnormal-termination texts: all products share the same
// fan tracer, so only this diagnostic selects on the product. TransmissionLoss
// carries the angle and reason; Arrival/Eigenray/RayTrace use index-only texts.
[[nodiscard]] std::string terminationDiagnostic(RayFanTraceProduct product,
                                                std::size_t sourceIndex,
                                                std::size_t launchIndex,
                                                double launchAngle,
                                                RayTerminationReason reason) {
  switch (product) {
    case RayFanTraceProduct::TransmissionLoss:
      return "single-frequency solve encountered a ray that did not "
             "exit the spatial domain normally (source index " +
             std::to_string(sourceIndex) + ", launch index " +
             std::to_string(launchIndex) + ", angle " +
             std::to_string(launchAngle) + ", reason " +
             std::to_string(static_cast<int>(reason)) + ")";
    case RayFanTraceProduct::Arrival:
      return "arrival solve encountered an abnormal ray termination at "
             "source " +
             std::to_string(sourceIndex) + ", launch " +
             std::to_string(launchIndex);
    case RayFanTraceProduct::Eigenray:
      return "eigenray solve encountered an abnormal ray termination at "
             "source " +
             std::to_string(sourceIndex) + ", launch " +
             std::to_string(launchIndex);
    case RayFanTraceProduct::RayTrace:
      return "R trace encountered a ray that did not exit the spatial "
             "domain normally (source index " +
             std::to_string(sourceIndex) + ", launch index " +
             std::to_string(launchIndex) + ")";
  }
  throw ValidationError("unknown trace product for a termination diagnostic");
}


// BELLHOP ends a ray silently once its reflection-loss amplitude drops below
// 0.005. SWIFT traces geometry before any frequency is known, so a lossy
// bottom can carry a path on to a reflection that fails a strict geometry
// guard (BELLHOP never sees it). Such a path is acceptable exactly when every
// requested frequency has already gone inactive on the traced prefix.
[[nodiscard]] bool failureFollowsAmplitudeKill(
    const SimulationCase& simulation, const FrequencyProjector& projector,
    const RayPath& path, const Source& source,
    std::span<const double> frequencies) {
  if (path.terminationReason != RayTerminationReason::NumericalFailure ||
      path.points.size() < 2U) {
    return false;
  }
  if (frequencies.empty()) return false;
  for (const double frequency : frequencies) {
    bool killed = false;
    try {
      // Use the same source amplitude as the influence projection. The raw
      // source multiplier can be below the activity threshold while a beam
      // pattern gain or the frequency-dependent Lloyd factor keeps this ray
      // active. Conversely, either factor can kill a ray with a larger raw
      // multiplier. The first geometry point carries the source sound speed
      // used by the field solvers. BELLHOP bellhop.f90 forms Amp0 from the
      // pattern and Lloyd factor before TraceRay2D applies the 0.005 test.
      const double baseAmplitude = source.amplitude *
          simulation.sourceBeamPattern().amplitudeForLaunchAngle(path.launchAngle);
      const double projectedAmplitude = usesLloydMirror(simulation.runMode())
          ? semiCoherentProjectedSourceAmplitude(baseAmplitude, frequency,
                path.points.front().soundSpeed, source.depth, path.launchAngle)
          : baseAmplitude;
      const RayFrequencyState state =
          projector.project(path, frequency, projectedAmplitude,
                            ProjectionTail::ElideInactive);
      for (const RayFrequencyPoint& point : state.points) {
        if (!point.active) {
          killed = true;
          break;
        }
      }
    } catch (const ValidationError&) {
      return false;
    }
    if (!killed) return false;
  }
  return true;
}

}  // namespace

double semiCoherentLloydMirrorFactor(double frequency, double sourceSoundSpeed,
                                     double sourceDepth,
                                     double launchAngleRadians) {
  return semiCoherentProjectedSourceAmplitude(1.0, frequency, sourceSoundSpeed,
                                              sourceDepth, launchAngleRadians);
}

double semiCoherentProjectedSourceAmplitude(double baseAmplitude,
                                            double frequency,
                                            double sourceSoundSpeed,
                                            double sourceDepth,
                                            double launchAngleRadians) {
  if (!std::isfinite(baseAmplitude) || baseAmplitude < 0.0) {
    throw ValidationError(
        "semi-coherent base source amplitude must be finite and non-negative");
  }
  if (!std::isfinite(frequency) || frequency <= 0.0) {
    throw ValidationError(
        "semi-coherent Lloyd frequency must be positive and finite");
  }
  if (!std::isfinite(sourceSoundSpeed) || sourceSoundSpeed <= 0.0) {
    throw ValidationError(
        "semi-coherent Lloyd source sound speed must be positive and finite");
  }
  if (!std::isfinite(sourceDepth) || !std::isfinite(launchAngleRadians)) {
    throw ValidationError(
        "semi-coherent Lloyd source depth and launch angle must be finite");
  }
  const double angularFrequency = 2.0 * std::numbers::pi * frequency;
  const double argument = (angularFrequency / sourceSoundSpeed) * sourceDepth *
                          std::sin(launchAngleRadians);
  const double amplitude = baseAmplitude *
                           static_cast<double>(std::sqrt(2.0F)) *
                           std::abs(std::sin(argument));
  if (!std::isfinite(amplitude)) {
    throw ValidationError(
        "semi-coherent projected source amplitude is invalid");
  }
  return amplitude;
}

RayFanTraceResult RayFanTracer::traceRayFan(
    const SimulationCase& simulation, RayFanTraceSettings settings) {
  return traceSourceFan(simulation, 0U, settings);
}

std::size_t RayFanTracer::effectiveWorkerCount(
    std::size_t launchCount, std::size_t requestedWorkerCount) noexcept {
  return std::min(requestedWorkerCount, traceBlockCount(launchCount));
}

RayFanTraceResult RayFanTracer::traceSourceFan(
    const SimulationCase& simulation, std::size_t sourceIndex,
    RayFanTraceSettings settings, RayFanTraceProduct product,
    std::optional<double> activityFrequency) {
  if (sourceIndex >= simulation.sourceCount()) {
    throw ValidationError("source index is out of range");
  }
  if (settings.workerCount == 0U) {
    throw ValidationError("trace worker count must be positive");
  }
  const LaunchFanPlan& launchFan = simulation.launchFanPlan();
  const Source& source = simulation.sources()[sourceIndex];
  std::span<const double> frequencies(simulation.frequencies().values());
  if (activityFrequency) {
    if (!std::isfinite(*activityFrequency) ||
        !std::ranges::binary_search(frequencies, *activityFrequency)) {
      throw ValidationError("trace activity frequency must be in the simulation band");
    }
    frequencies = std::span<const double>(&*activityFrequency, 1U);
  }
  const Clock::time_point traceBegin = Clock::now();
  const FrequencyProjector killProjector(simulation.environment());
  const bool usesActivity =
      (product == RayFanTraceProduct::TransmissionLoss || product == RayFanTraceProduct::Arrival) &&
      simulation.runMode() != SimulationRunMode::RayTrace &&
      simulation.runMode() != SimulationRunMode::Eigenray;
  // Transmission-loss and arrival products read each ray only through the first inactive point of every requested
  // frequency, so a ray can stop once all of them are inactive (what BELLHOP does). Eigenray and ray products keep
  // the whole ray. The source amplitude bound covers the beam pattern and the semi-coherent Lloyd mirror factor
  // (at most sqrt(2)); a larger bound only delays the stop.
  std::unique_ptr<FrequencyActivityLimit> activityLimit;
  if (settings.stopInactiveRays && usesActivity && !frequencies.empty()) {
    const bool lloyd = usesLloydMirror(simulation.runMode());
    activityLimit = std::make_unique<FrequencyActivityLimit>(
        simulation.environment(),
        std::vector<double>(frequencies.begin(), frequencies.end()),
        [&simulation, &source, lloyd](double launchAngle) {
          const double base = source.amplitude * simulation.sourceBeamPattern().amplitudeForLaunchAngle(launchAngle);
          return lloyd ? 1.5 * base : base;
        });
  }
  const std::size_t launchCount = launchFan.launchAngles.size();
  if (launchCount == 0U) {
    // The launch planner rejects empty fans.
    throw ValidationError("trace fan must contain at least one launch angle");
  }
  const std::size_t workerCount = effectiveWorkerCount(launchCount, settings.workerCount);
  const std::span<const double> launchAngles(launchFan.launchAngles);

  // Rays are traced a block at a time into one RayPath per launch angle
  // (traceFan alternates a few rays per thread; every ray is bit-identical to
  // a one-ray trace). Abnormal terminations are then reported for the lowest
  // launch index first, as the one-ray-at-a-time loop did.
  const auto collect = [&](std::vector<RayPath>& paths) {
    std::size_t pointCount = 0U;
    for (std::size_t launchIndex = 0U; launchIndex < launchCount;
         ++launchIndex) {
      const RayPath& path = paths[launchIndex];
      if (path.terminationReason != RayTerminationReason::ExitedDomain &&
          !(usesActivity && failureFollowsAmplitudeKill(
                                simulation, killProjector, path, source,
                                frequencies))) {
        throw ValidationError(terminationDiagnostic(
            product, sourceIndex, launchIndex, launchAngles[launchIndex],
            path.terminationReason));
      }
      pointCount += path.points.size();
    }
    RayPathCache cache;
    cache.assignAndFreezeTrusted(std::move(paths));
    cache.rememberTraceInputs(simulation, sourceIndex, frequencies);
    return std::pair{std::move(cache), pointCount};
  };

  if (workerCount == 1U) {
    GeometryTracer tracer(simulation);
    std::vector<RayPath> paths(launchCount);
    tracer.traceFan(source, launchAngles, paths, activityLimit.get());
    auto [cache, pointCount] = collect(paths);
    const double traceSeconds = elapsedSeconds(traceBegin, Clock::now());
    return {.cache = std::move(cache),
            .totalRayPointCount = pointCount,
            .traceSeconds = traceSeconds,
            .requestedWorkerCount = settings.workerCount,
            .effectiveWorkerCount = 1U,
            .workerSeconds = {traceSeconds}};
  }
  // Give every worker an initial block. Claim remaining blocks dynamically
  // because trace lengths can vary greatly across the fan.
  const std::size_t blockCount = traceBlockCount(launchCount);
  std::vector<RayPath> paths(launchCount);
  std::vector<double> workerSeconds(workerCount, 0.0);
  std::atomic<std::size_t> nextBlock{workerCount};
  std::atomic<bool> aborted{false};
  std::mutex failureMutex;
  std::exception_ptr failure;
  {
    std::vector<std::jthread> workers;
    workers.reserve(workerCount);
    for (std::size_t workerIndex = 0U; workerIndex < workerCount;
         ++workerIndex) {
      workers.emplace_back([&, workerIndex] {
        try {
          GeometryTracer tracer(simulation);
          const Clock::time_point workerBegin = Clock::now();
          for (std::size_t block = workerIndex;
               block < blockCount && !aborted.load(std::memory_order_relaxed);
               block = nextBlock.fetch_add(1U, std::memory_order_relaxed)) {
            const std::size_t first = block * kTraceBlockRays;
            const std::size_t count = std::min(kTraceBlockRays, launchCount - first);
            tracer.traceFan(
                source, launchAngles.subspan(first, count),
                std::span<RayPath>(paths).subspan(first, count), activityLimit.get());
          }
          workerSeconds[workerIndex] = elapsedSeconds(workerBegin, Clock::now());
        } catch (...) {
          const std::lock_guard<std::mutex> lock(failureMutex);
          if (!failure) failure = std::current_exception();
          aborted.store(true, std::memory_order_relaxed);
        }
      });
    }
  }  // joins the workers
  if (failure) std::rethrow_exception(failure);
  auto [cache, pointCount] = collect(paths);
  return {.cache = std::move(cache),
          .totalRayPointCount = pointCount,
          .traceSeconds = elapsedSeconds(traceBegin, Clock::now()),
          .requestedWorkerCount = settings.workerCount,
          .effectiveWorkerCount = workerCount,
          .workerSeconds = std::move(workerSeconds)};
}

std::vector<RayFanTraceResult> RayFanTracer::traceAllSourceFans(
    const SimulationCase& simulation, RayFanTraceSettings settings,
    RayFanTraceProduct product, std::optional<double> activityFrequency) {
  std::vector<RayFanTraceResult> sourceTraces;
  sourceTraces.reserve(simulation.sourceCount());
  for (std::size_t sourceIndex = 0U; sourceIndex < simulation.sourceCount();
       ++sourceIndex) {
    sourceTraces.push_back(
        traceSourceFan(simulation, sourceIndex, settings, product, activityFrequency));
  }
  return sourceTraces;
}

RayFanStreamResult RayFanTracer::streamSourceFan(
    const SimulationCase& simulation, std::size_t sourceIndex,
    const RayStreamConsumer& consumer, RayFanTraceSettings settings,
    RayFanTraceProduct product, std::optional<double> activityFrequency) {
  if (!consumer) {
    throw ValidationError("ray fan stream consumer must be callable");
  }
  if (sourceIndex >= simulation.sourceCount()) {
    throw ValidationError("source index is out of range");
  }
  if (settings.workerCount == 0U) {
    throw ValidationError("trace worker count must be positive");
  }
  const LaunchFanPlan& launchFan = simulation.launchFanPlan();
  const Source& source = simulation.sources()[sourceIndex];
  std::span<const double> frequencies(simulation.frequencies().values());
  if (activityFrequency) {
    if (!std::isfinite(*activityFrequency) ||
        !std::ranges::binary_search(frequencies, *activityFrequency)) {
      throw ValidationError("trace activity frequency must be in the simulation band");
    }
    frequencies = std::span<const double>(&*activityFrequency, 1U);
  }
  const FrequencyProjector killProjector(simulation.environment());
  const bool usesActivity =
      (product == RayFanTraceProduct::TransmissionLoss || product == RayFanTraceProduct::Arrival) &&
      simulation.runMode() != SimulationRunMode::RayTrace &&
      simulation.runMode() != SimulationRunMode::Eigenray;
  std::unique_ptr<FrequencyActivityLimit> activityLimit;
  if (settings.stopInactiveRays && usesActivity && !frequencies.empty()) {
    const bool lloyd = usesLloydMirror(simulation.runMode());
    activityLimit = std::make_unique<FrequencyActivityLimit>(
        simulation.environment(),
        std::vector<double>(frequencies.begin(), frequencies.end()),
        [&simulation, &source, lloyd](double launchAngle) {
          const double base = source.amplitude * simulation.sourceBeamPattern().amplitudeForLaunchAngle(launchAngle);
          return lloyd ? 1.5 * base : base;
        });
  }
  const std::size_t launchCount = launchFan.launchAngles.size();
  if (launchCount == 0U) {
    throw ValidationError("trace fan must contain at least one launch angle");
  }
  const std::size_t workerCount = effectiveWorkerCount(launchCount, settings.workerCount);
  const std::span<const double> launchAngles(launchFan.launchAngles);

  const auto validateRay = [&](std::size_t launchIndex, const RayPath& path) {
    if (path.terminationReason != RayTerminationReason::ExitedDomain &&
        !(usesActivity && failureFollowsAmplitudeKill(
                              simulation, killProjector, path, source,
                              frequencies))) {
      throw ValidationError(terminationDiagnostic(
          product, sourceIndex, launchIndex, launchAngles[launchIndex],
          path.terminationReason));
    }
  };

  if (workerCount == 1U) {
    const std::size_t blockCap = std::min(launchCount, kSingleWorkerStreamBlockRays);
    std::vector<RayPath> block(blockCap);
    GeometryTracer tracer(simulation);
    std::size_t totalPointCount = 0U;
    std::size_t peakBufferBytes = 0U;
    double traceSeconds = 0.0;
    for (std::size_t first = 0U; first < launchCount; first += blockCap) {
      const std::size_t count = std::min(blockCap, launchCount - first);
      const Clock::time_point blockTraceBegin = Clock::now();
      tracer.traceFan(source, launchAngles.subspan(first, count),
                      std::span<RayPath>(block).subspan(0U, count),
                      activityLimit.get());
      for (std::size_t i = 0U; i < count; ++i) {
        validateRay(first + i, block[i]);
        totalPointCount += block[i].points.size();
      }
      traceSeconds += elapsedSeconds(blockTraceBegin, Clock::now());
      peakBufferBytes = std::max(peakBufferBytes, rayBufferMemoryBytes(block));
      for (std::size_t i = 0U; i < count; ++i) {
        consumer(first + i, block[i]);
      }
    }
    return RayFanStreamResult{
        .rayCount = launchCount,
        .totalRayPointCount = totalPointCount,
        .peakRayBufferBytes = peakBufferBytes,
        .traceSeconds = traceSeconds,
        .requestedWorkerCount = settings.workerCount,
        .effectiveWorkerCount = 1U,
        .workerSeconds = {traceSeconds}};
  }

  // Multi-worker bounded wave streaming: a persistent worker pool traces waves
  // of at most 2 * workerCount blocks into a single reusable wave buffer, then
  // validates and delivers every ray in strictly ascending launchIndex order.
  const std::size_t blockCount = traceBlockCount(launchCount);
  const std::size_t waveBlocks = std::min(blockCount, workerCount * 2U);
  const std::size_t waveCapacityRays = std::min(launchCount, waveBlocks * kTraceBlockRays);
  std::vector<RayPath> wavePaths(waveCapacityRays);
  std::vector<double> workerSeconds(workerCount, 0.0);

  std::mutex waveMutex;
  std::condition_variable waveCv;
  std::size_t waveEpoch = 0U;
  std::size_t activeWaveFirstBlock = 0U;
  std::size_t activeWaveBlockCount = 0U;
  std::size_t activeWorkersRemaining = 0U;
  std::size_t pendingInitWorkers = workerCount;
  bool stopPool = false;
  std::atomic<std::size_t> nextLocalBlock{0U};
  std::atomic<bool> aborted{false};
  std::mutex failureMutex;
  std::exception_ptr failure;

  struct PoolGuard {
    std::mutex& mutex;
    std::condition_variable& cv;
    bool& stop;
    std::atomic<bool>& abortFlag;
    std::vector<std::jthread> workers;
    ~PoolGuard() {
      abortFlag.store(true, std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
      }
      cv.notify_all();
      workers.clear();
    }
  } pool{waveMutex, waveCv, stopPool, aborted, {}};

  const auto* const ctorHook = detail::geometryTracerCtorHookForTesting();
  pool.workers.reserve(workerCount);
  for (std::size_t workerIndex = 0U; workerIndex < workerCount; ++workerIndex) {
    pool.workers.emplace_back([&, workerIndex, ctorHook] {
      std::optional<GeometryTracer> tracer;
      bool initialized = false;
      try {
        tracer.emplace(simulation);
        initialized = true;
      } catch (...) {
        const std::lock_guard<std::mutex> lock(failureMutex);
        if (!failure) failure = std::current_exception();
        aborted.store(true, std::memory_order_relaxed);
      }
      {
        std::lock_guard<std::mutex> lock(waveMutex);
        if (--pendingInitWorkers == 0U) {
          waveCv.notify_all();
        }
      }
      if (!initialized) return;

      std::size_t seenEpoch = 0U;
      for (;;) {
        std::size_t waveFirstBlock = 0U;
        std::size_t waveBlockCount = 0U;
        {
          std::unique_lock<std::mutex> lock(waveMutex);
          // Shutdown must acquire this mutex after wait atomically releases it.
          if (ctorHook && seenEpoch == 0U && waveEpoch == 0U && !stopPool) [[unlikely]] {
            ctorHook->onFirstWaveWait(workerIndex);
          }
          waveCv.wait(lock, [&] { return stopPool || waveEpoch != seenEpoch; });
          if (stopPool) return;
          seenEpoch = waveEpoch;
          waveFirstBlock = activeWaveFirstBlock;
          waveBlockCount = activeWaveBlockCount;
        }
        try {
          const Clock::time_point workerBegin = Clock::now();
          const std::size_t waveFirstRay = waveFirstBlock * kTraceBlockRays;
          for (std::size_t localBlock = workerIndex;
               localBlock < waveBlockCount && !aborted.load(std::memory_order_relaxed);
               localBlock = nextLocalBlock.fetch_add(1U, std::memory_order_relaxed)) {
            const std::size_t globalBlock = waveFirstBlock + localBlock;
            const std::size_t firstRay = globalBlock * kTraceBlockRays;
            const std::size_t rayCountHere = std::min(kTraceBlockRays, launchCount - firstRay);
            const std::size_t localOffset = firstRay - waveFirstRay;
            tracer->traceFan(
                source, launchAngles.subspan(firstRay, rayCountHere),
                std::span<RayPath>(wavePaths).subspan(localOffset, rayCountHere),
                activityLimit.get());
          }
          workerSeconds[workerIndex] += elapsedSeconds(workerBegin, Clock::now());
        } catch (...) {
          const std::lock_guard<std::mutex> lock(failureMutex);
          if (!failure) failure = std::current_exception();
          aborted.store(true, std::memory_order_relaxed);
        }
        {
          std::lock_guard<std::mutex> lock(waveMutex);
          if (--activeWorkersRemaining == 0U) {
            waveCv.notify_all();
          }
        }
      }
    });
  }

  {
    std::unique_lock<std::mutex> lock(waveMutex);
    waveCv.wait(lock, [&] { return pendingInitWorkers == 0U; });
  }
  if (failure) {
    std::rethrow_exception(failure);
  }

  std::size_t totalPointCount = 0U;
  std::size_t peakBufferBytes = 0U;
  double traceSeconds = 0.0;
  for (std::size_t waveFirstBlock = 0U; waveFirstBlock < blockCount;
       waveFirstBlock += waveBlocks) {
    const std::size_t waveBlockCount = std::min(waveBlocks, blockCount - waveFirstBlock);
    const std::size_t waveFirstRay = waveFirstBlock * kTraceBlockRays;
    const std::size_t waveRayCount =
        std::min(waveBlockCount * kTraceBlockRays, launchCount - waveFirstRay);

    const Clock::time_point waveTraceBegin = Clock::now();
    nextLocalBlock.store(workerCount, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(waveMutex);
      activeWaveFirstBlock = waveFirstBlock;
      activeWaveBlockCount = waveBlockCount;
      activeWorkersRemaining = workerCount;
      ++waveEpoch;
    }
    waveCv.notify_all();
    {
      std::unique_lock<std::mutex> lock(waveMutex);
      waveCv.wait(lock, [&] { return activeWorkersRemaining == 0U; });
    }
    if (failure) {
      std::rethrow_exception(failure);
    }
    for (std::size_t i = 0U; i < waveRayCount; ++i) {
      validateRay(waveFirstRay + i, wavePaths[i]);
      totalPointCount += wavePaths[i].points.size();
    }
    traceSeconds += elapsedSeconds(waveTraceBegin, Clock::now());
    peakBufferBytes = std::max(peakBufferBytes, rayBufferMemoryBytes(wavePaths));
    for (std::size_t i = 0U; i < waveRayCount; ++i) {
      consumer(waveFirstRay + i, wavePaths[i]);
    }
  }

  return RayFanStreamResult{
      .rayCount = launchCount,
      .totalRayPointCount = totalPointCount,
      .peakRayBufferBytes = peakBufferBytes,
      .traceSeconds = traceSeconds,
      .requestedWorkerCount = settings.workerCount,
      .effectiveWorkerCount = workerCount,
      .workerSeconds = std::move(workerSeconds)};
}

}  // namespace swift_ray::core
