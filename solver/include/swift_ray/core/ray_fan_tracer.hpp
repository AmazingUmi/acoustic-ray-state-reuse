#pragma once
#include <cstddef>
#include <functional>
#include <optional>
#include <vector>
#include "swift_ray/core/cache/ray_path_cache.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
namespace swift_ray::core {
using namespace swift_ray::core;

[[nodiscard]] double semiCoherentLloydMirrorFactor(double frequency,
                                                   double sourceSoundSpeed,
                                                   double sourceDepth,
                                                   double launchAngleRadians);

[[nodiscard]] double semiCoherentProjectedSourceAmplitude(
    double baseAmplitude, double frequency, double sourceSoundSpeed,
    double sourceDepth, double launchAngleRadians);

struct RayFanTraceResult {
  RayPathCache cache;
  std::size_t totalRayPointCount{};
  double traceSeconds{};
  std::size_t requestedWorkerCount{1U};
  std::size_t effectiveWorkerCount{1U};
  std::vector<double> workerSeconds;
};

struct RayFanStreamResult {
  std::size_t rayCount{};
  std::size_t totalRayPointCount{};
  std::size_t peakRayBufferBytes{};
  double traceSeconds{};
  std::size_t requestedWorkerCount{1U};
  std::size_t effectiveWorkerCount{1U};
  std::vector<double> workerSeconds;
};

using RayStreamConsumer = std::function<void(std::size_t launchIndex, const RayPath& path)>;

struct RayFanTraceSettings {
  std::size_t workerCount{1U};
  // Transmission-loss and arrival fans stop each ray once every requested frequency is inactive on it (see
  // RayActivityLimit). Off: every ray is traced to the domain boundary.
  bool stopInactiveRays{true};
};

// Selects the product diagnostic and whether an inactive projected prefix
// can stand in for a full path. All products share the geometry integrator.
enum class RayFanTraceProduct {
  TransmissionLoss,
  Arrival,
  Eigenray,
  RayTrace,
};

// Shared ordered fan tracing used by acoustic product pipelines.
class RayFanTracer {
 public:
  // Each effective worker can own at least one launch-angle block.
  [[nodiscard]] static std::size_t effectiveWorkerCount(
      std::size_t launchCount, std::size_t requestedWorkerCount) noexcept;

  // First-source fan trace. Legacy single-source entry point; with NSz > 1 it
  // traces sources().front() (the shallowest source) until the product side
  // migrates to the per-source entries.
  [[nodiscard]] static RayFanTraceResult traceRayFan(
      const SimulationCase& simulation, RayFanTraceSettings settings = {});

  // Traces one source's launch fan into an independent frozen cache. The
  // shared launch-angle set comes from SimulationCase::launchFanPlan() (one
  // fan planned outside the source loop). Trace failures report the source
  // index alongside the ray diagnostic.
  // When tracing for one field frequency, restrict activity to that frequency
  // while using the simulation's broadband launch fan.
  [[nodiscard]] static RayFanTraceResult traceSourceFan(
      const SimulationCase& simulation, std::size_t sourceIndex,
      RayFanTraceSettings settings = {},
      RayFanTraceProduct product = RayFanTraceProduct::TransmissionLoss,
      std::optional<double> activityFrequency = std::nullopt);

  // Traces every source into NSz independent frozen caches, one entry per
  // SimulationCase::sources() entry (depth-ascending). The returned vector is
  // the solver-side owner of the per-source frozen geometry; each cache is
  // individually frozen and individually fingerprinted.
  [[nodiscard]] static std::vector<RayFanTraceResult> traceAllSourceFans(
      const SimulationCase& simulation, RayFanTraceSettings settings = {},
      RayFanTraceProduct product = RayFanTraceProduct::TransmissionLoss,
      std::optional<double> activityFrequency = std::nullopt);

  // Streams one source's launch fan through a bounded reusable ray buffer,
  // invoking `consumer(launchIndex, path)` in strictly ascending launch-angle
  // order without materializing a full RayPathCache. Multi-worker tracing uses
  // bounded ray-block waves and preserves minimum-launchIndex termination errors.
  [[nodiscard]] static RayFanStreamResult streamSourceFan(
      const SimulationCase& simulation, std::size_t sourceIndex,
      const RayStreamConsumer& consumer, RayFanTraceSettings settings = {},
      RayFanTraceProduct product = RayFanTraceProduct::TransmissionLoss,
      std::optional<double> activityFrequency = std::nullopt);

};
}  // namespace swift_ray::core
