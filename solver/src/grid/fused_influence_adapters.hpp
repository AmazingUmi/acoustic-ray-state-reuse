// Internal unified-executor adapters and sink policies for Range Reuse.
// The public solver interface stays in
// swift_ray/grid/reuse_range_parallel_solver.hpp. Adapters are stateless and
// only construct kernels, prepare per-ray inputs, forward to the private fused
// kernel entries, and apply post-scaling.

#pragma once

#include <algorithm>
#include <chrono>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/arrival_accumulator.hpp"
#include "swift_ray/core/field/beam_epsilon.hpp"
#include "swift_ray/core/field/broadband_arrival_workspace.hpp"
#include "swift_ray/core/field/cartesian_cerveny_influence.hpp"
#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/field/fused_intensity_workspace.hpp"
#include "swift_ray/core/field/fused_pressure_workspace.hpp"
#include "swift_ray/core/field/geometric_gaussian_influence.hpp"
#include "swift_ray/core/field/geometric_hat_influence.hpp"
#include "swift_ray/core/field/pressure_scaling.hpp"
#include "swift_ray/core/field/ray_centered_cerveny_influence.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
#include "swift_ray/core/ray/ray_path.hpp"
#include "swift_ray/grid/reuse_range_parallel_solver.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;

template <typename T>
[[nodiscard]] std::size_t vectorCapacityBytes(const std::vector<T>& values) noexcept {
  return values.capacity() * sizeof(T);
}

template <typename Context>
FusedCervenyEpsilonInputs fusedEpsilonInputs(const Context& context) noexcept {
  return {context.widthMode, context.sourceSoundSpeed, context.sourceDepthGradient,
          context.launchAngleStep, context.loopRange, context.epsilonMultiplier};
}

// Cartesian Cerveny adapter: constructs the CC influence kernel, computes the
// per-ray epsilon vector across frequencies, forwards coherent and intensity
// accumulation to the private fused kernel entries, and applies coherent or
// I/S Cartesian post-scaling matching SingleFrequencySolver.
struct CartesianCervenyFusedAdapter {
  using Kernel = CartesianCervenyInfluence;

  // Per-ray epsilon lane (one value per frequency) plus kernel scratch.
  struct PerRayScratch {
    std::vector<std::complex<double>> epsilons;
    CartesianCervenyFusedScratch kernel;
  };

  // Loop-invariant inputs for per-ray epsilon evaluation: widthMode,
  // sourceSoundSpeed (source c0), sourceDepthGradient, launchAngleStep,
  // loopRange, and epsilonMultiplier. Every adapter accepts this same argument
  // list so the unified executor remains family-agnostic; geometric beam
  // adapters ignore the Cerveny-only fields.
  struct PerRayContext {
    BeamWidthMode widthMode{};
    double sourceSoundSpeed{};
    double sourceDepthGradient{};
    double launchAngleStep{};
    double loopRange{};
    double epsilonMultiplier{};

    PerRayContext(BeamWidthMode widthModeValue, double sourceSoundSpeedValue,
                  double sourceDepthGradientValue, double launchAngleStepValue,
                  double loopRangeValue, double epsilonMultiplierValue)
        : widthMode(widthModeValue),
          sourceSoundSpeed(sourceSoundSpeedValue),
          sourceDepthGradient(sourceDepthGradientValue),
          launchAngleStep(launchAngleStepValue),
          loopRange(loopRangeValue),
          epsilonMultiplier(epsilonMultiplierValue) {}
  };

  [[nodiscard]] static Kernel makeKernel(const SimulationCase& simulation,
                                         CartesianCervenySettings settings) {
    Kernel kernel(simulation.environment(), simulation.receivers(), settings,
                  simulation.beamWidthMode(), simulation.sourceGeometry());
    kernel.fusedProfileIdentity_ = &simulation.environment().soundSpeedProfile();
    return kernel;
  }

  static void prepareScratch(PerRayScratch& scratch,
                             std::size_t frequencyCount) {
    scratch.epsilons.assign(frequencyCount, std::complex<double>{});
  }

  static void preparePerRay(const PerRayContext& context,
                            PerRayScratch& scratch, const RayPath& path,
                            std::span<const double> frequencies) {
    for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencies.size();
         ++frequencyIndex) {
      const BeamEpsilon epsilon =
          pickBeamEpsilon(context.widthMode, frequencies[frequencyIndex],
                          context.sourceSoundSpeed, context.sourceDepthGradient,
                          path.launchAngle, context.launchAngleStep,
                          context.loopRange, context.epsilonMultiplier);
      scratch.epsilons[frequencyIndex] = epsilon.value;
    }
  }

  using SharedPreparation = CartesianCervenyFusedPreparation;
  static constexpr bool uniformDepthWorkPerRange = true;
  static bool sharesPreparation(const SimulationCase&) { return true; }

  static constexpr std::size_t sharedBytesPerPoint(std::size_t frequencies, bool) {
    return frequencies * (2U * sizeof(std::complex<double>) + sizeof(std::int8_t)) + 0U;
  }
  static constexpr std::size_t sharedBytesPerFrequency = sizeof(std::size_t) + 3U * sizeof(double);

  static std::size_t sharedScratchEstimate(std::size_t frequencies, std::size_t maximumPoints) {
    return frequencies * sizeof(std::complex<double>) + maximumPoints * sizeof(CartesianCervenyFusedGeometryPoint);
  }

  static void prepareSharedScratch(PerRayScratch& scratch, std::size_t frequencies,
                                   std::size_t maximumPoints) {
    prepareScratch(scratch, frequencies);
    scratch.kernel.geometry.reserve(maximumPoints);
  }

  static std::size_t sharedScratchBytes(const PerRayScratch& scratch) noexcept {
    return vectorCapacityBytes(scratch.kernel.geometry) + vectorCapacityBytes(scratch.epsilons);
  }

  static std::size_t sharedPreparationBytes(const SharedPreparation& prepared) noexcept {
    return prepared.allocatedCapacityBytes();
  }

  static void prepareSharedRay(const Kernel& kernel, const PerRayContext& context,
                               PerRayScratch& scratch, const RayPath& path,
                               std::span<const double> frequencies,
                               std::span<const RayFrequencyState> states, bool,
                               SharedPreparation& result,
                               bool rayInputsPrevalidated = false) {
    preparePerRay(context, scratch, path, frequencies);
    kernel.prepareFusedRay(frequencies, path, states, scratch.epsilons,
                           fusedEpsilonInputs(context), result, scratch.kernel.geometry,
                           rayInputsPrevalidated);
  }

  static void useSharedPreparation(PerRayScratch& scratch, const PerRayContext& context,
                                   const SharedPreparation* prepared) {
    Kernel::attachSharedFusedPreparation(scratch.kernel, fusedEpsilonInputs(context), prepared);
  }

  static void validateProjectedRay(const Kernel& kernel, const PerRayContext& context,
                                   PerRayScratch& scratch, const RayPath& path,
                                   std::span<const double> frequencies,
                                   std::span<const RayFrequencyState> states) {
    preparePerRay(context, scratch, path, frequencies);
    kernel.validateFusedProjectedRay(frequencies, path, states, scratch.epsilons);
  }

  static void setRayPrevalidated(PerRayScratch& scratch, bool prevalidated) noexcept {
    Kernel::setFusedRayPrevalidated(scratch.kernel, prevalidated);
  }

  [[nodiscard]] static bool accumulateFused(
      const Kernel& kernel, PerRayScratch& scratch,
      FusedPressureWorkspace& workspace, std::span<const double> frequencies,
      const RayPath& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics) {
    return kernel.accumulateFusedPrevalidated(
        workspace, frequencies, path, frequencyStates,
        std::span<const std::complex<double>>(scratch.epsilons), rangeBegin,
        rangeEnd, statistics, &scratch.kernel);
  }

  static void scaleFrequency(FrequencyWorkspace& workspace,
                             const ReceiverGrid& receivers,
                             double launchAngleStep, double sourceSoundSpeed,
                             SourceGeometry sourceGeometry) {
    scaleCoherentCartesianPressure(workspace, receivers, launchAngleStep,
                                   sourceSoundSpeed, sourceGeometry);
  }

  [[nodiscard]] static bool accumulateFusedIntensity(
      const Kernel& kernel, PerRayScratch& scratch,
      FusedIntensityWorkspace& workspace, std::span<const double> frequencies,
      const RayPath& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics) {
    return kernel.accumulateFusedIntensityPrevalidated(
        workspace, frequencies, path, frequencyStates,
        std::span<const std::complex<double>>(scratch.epsilons), rangeBegin,
        rangeEnd, statistics, &scratch.kernel);
  }

  [[nodiscard]] static FrequencyWorkspace scaleIntensityFrequency(
      const IntensityWorkspace& workspace, const ReceiverGrid& receivers,
      double launchAngleStep, double sourceSoundSpeed,
      SourceGeometry sourceGeometry) {
    return scaleCartesianIntensityToPressure(workspace, receivers,
                                             launchAngleStep, sourceSoundSpeed,
                                             sourceGeometry);
  }
};

// Ray-Centered Cerveny adapter: constructs the RC influence kernel (passing
// runMode() and fieldComponent() for validation), computes per-ray Cerveny
// epsilons, forwards coherent and intensity accumulation to the private fused
// entries, and applies family-based Cartesian post-scaling matching
// SingleFrequencySolver (scaleCoherentCartesianPressure for coherent,
// scaleCartesianIntensityToPressure for I/S).
struct RayCenteredCervenyFusedAdapter {
  using Kernel = RayCenteredCervenyInfluence;

  // Per-ray epsilon lane (one value per frequency) plus kernel scratch.
  struct PerRayScratch {
    std::vector<std::complex<double>> epsilons;
    RayCenteredCervenyFusedScratch kernel;
  };

  // Same executor-owned loop-invariant input set as the CC adapter; the
  // Cerveny-only fields are exactly the epsilon-loop inputs.
  struct PerRayContext {
    BeamWidthMode widthMode{};
    double sourceSoundSpeed{};
    double sourceDepthGradient{};
    double launchAngleStep{};
    double loopRange{};
    double epsilonMultiplier{};

    PerRayContext(BeamWidthMode widthModeValue, double sourceSoundSpeedValue,
                  double sourceDepthGradientValue, double launchAngleStepValue,
                  double loopRangeValue, double epsilonMultiplierValue)
        : widthMode(widthModeValue),
          sourceSoundSpeed(sourceSoundSpeedValue),
          sourceDepthGradient(sourceDepthGradientValue),
          launchAngleStep(launchAngleStepValue),
          loopRange(loopRangeValue),
          epsilonMultiplier(epsilonMultiplierValue) {}
  };

  [[nodiscard]] static Kernel makeKernel(const SimulationCase& simulation,
                                         CartesianCervenySettings settings) {
    return Kernel(simulation.environment(), simulation.receivers(), settings,
                  simulation.beamWidthMode(), simulation.runMode(),
                  simulation.fieldComponent(), simulation.sourceGeometry());
  }

  // Same reason as the ray-centered hat traversal: every depth row (and
  // image) walks the whole ray, so range-block workers would all repeat the
  // walk; depth-row blocks divide it (RayCenteredCervenyInfluence::setFusedDepthRows).
  [[nodiscard]] static bool splitsByDepth(const SimulationCase& simulation) {
    return !simulation.receivers().isIrregular();
  }

  static void setDepthRows(Kernel& kernel, std::size_t first, std::size_t last) {
    kernel.setFusedDepthRows(first, last);
  }

  static void prepareScratch(PerRayScratch& scratch,
                             std::size_t frequencyCount) {
    scratch.epsilons.assign(frequencyCount, std::complex<double>{});
  }

  static void preparePerRay(const PerRayContext& context,
                            PerRayScratch& scratch, const RayPath& path,
                            std::span<const double> frequencies) {
    for (std::size_t frequencyIndex = 0U; frequencyIndex < frequencies.size();
         ++frequencyIndex) {
      const BeamEpsilon epsilon =
          pickBeamEpsilon(context.widthMode, frequencies[frequencyIndex],
                          context.sourceSoundSpeed, context.sourceDepthGradient,
                          path.launchAngle, context.launchAngleStep,
                          context.loopRange, context.epsilonMultiplier);
      scratch.epsilons[frequencyIndex] = epsilon.value;
    }
  }

  using SharedPreparation = RayCenteredCervenyFusedPreparation;
  static bool sharesPreparation(const SimulationCase&) { return true; }

  static constexpr std::size_t sharedBytesPerPoint(std::size_t frequencies, bool) {
    return frequencies * (2U * sizeof(std::complex<double>) + sizeof(std::int8_t)) +
           sizeof(RayCenteredCervenyAcceptedStep);
  }
  static constexpr std::size_t sharedBytesPerFrequency =
      2U * sizeof(std::size_t) + 3U * sizeof(double);

  static std::size_t sharedScratchEstimate(std::size_t frequencies, std::size_t maximumPoints) {
    static_cast<void>(maximumPoints);
    return frequencies * sizeof(std::complex<double>);
  }

  static void prepareSharedScratch(PerRayScratch& scratch, std::size_t frequencies,
                                   std::size_t maximumPoints) {
    prepareScratch(scratch, frequencies);
    static_cast<void>(maximumPoints);
  }

  static std::size_t sharedScratchBytes(const PerRayScratch& scratch) noexcept {
    return vectorCapacityBytes(scratch.epsilons);
  }

  static std::size_t sharedPreparationBytes(const SharedPreparation& prepared) noexcept {
    return prepared.allocatedCapacityBytes();
  }

  static void prepareSharedRay(const Kernel& kernel, const PerRayContext& context,
                               PerRayScratch& scratch, const RayPath& path,
                               std::span<const double> frequencies,
                               std::span<const RayFrequencyState> states, bool,
                               SharedPreparation& result,
                               bool rayInputsPrevalidated = false) {
    preparePerRay(context, scratch, path, frequencies);
    kernel.prepareFusedRay(frequencies, path, states, scratch.epsilons,
                           fusedEpsilonInputs(context), result,
                           rayInputsPrevalidated);
  }

  static void useSharedPreparation(PerRayScratch& scratch, const PerRayContext& context,
                                   const SharedPreparation* prepared) {
    Kernel::attachSharedFusedPreparation(scratch.kernel, fusedEpsilonInputs(context), prepared);
  }

  static void validateProjectedRay(const Kernel& kernel, const PerRayContext& context,
                                   PerRayScratch& scratch, const RayPath& path,
                                   std::span<const double> frequencies,
                                   std::span<const RayFrequencyState> states) {
    preparePerRay(context, scratch, path, frequencies);
    kernel.validateFusedProjectedRay(frequencies, path, states, scratch.epsilons);
  }

  static void setRayPrevalidated(PerRayScratch& scratch, bool prevalidated) noexcept {
    Kernel::setFusedRayPrevalidated(scratch.kernel, prevalidated);
  }

  [[nodiscard]] static bool accumulateFused(
      const Kernel& kernel, PerRayScratch& scratch,
      FusedPressureWorkspace& workspace, std::span<const double> frequencies,
      const RayPath& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics) {
    return kernel.accumulateFusedPrevalidated(
        workspace, frequencies, path, frequencyStates,
        std::span<const std::complex<double>>(scratch.epsilons), rangeBegin,
        rangeEnd, statistics, &scratch.kernel);
  }

  static void scaleFrequency(FrequencyWorkspace& workspace,
                             const ReceiverGrid& receivers,
                             double launchAngleStep, double sourceSoundSpeed,
                             SourceGeometry sourceGeometry) {
    scaleCoherentCartesianPressure(workspace, receivers, launchAngleStep,
                                   sourceSoundSpeed, sourceGeometry);
  }

  [[nodiscard]] static bool accumulateFusedIntensity(
      const Kernel& kernel, PerRayScratch& scratch,
      FusedIntensityWorkspace& workspace, std::span<const double> frequencies,
      const RayPath& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics) {
    return kernel.accumulateFusedIntensityPrevalidated(
        workspace, frequencies, path, frequencyStates,
        std::span<const std::complex<double>>(scratch.epsilons), rangeBegin,
        rangeEnd, statistics, &scratch.kernel);
  }

  [[nodiscard]] static FrequencyWorkspace scaleIntensityFrequency(
      const IntensityWorkspace& workspace, const ReceiverGrid& receivers,
      double launchAngleStep, double sourceSoundSpeed,
      SourceGeometry sourceGeometry) {
    return scaleCartesianIntensityToPressure(workspace, receivers,
                                             launchAngleStep, sourceSoundSpeed,
                                             sourceGeometry);
  }
};

// Geometric Hat adapter covering both Cartesian and ray-centered coordinate
// systems. makeKernel constructs the Hat kernel and installs the launch-fan
// angle step once as fused-run state (the fused kernel entries take no spacing
// parameter per call, while the public per-frequency entries still do). The
// kernel selects Cartesian vs. ray-centered traversal per ray. Hat has no
// epsilon channel, so prepareScratch/preparePerRay are empty inline hooks.
// Scaling uses scaleCoherentGeometricPressure for coherent runs and
// scaleGeometricIntensityToPressure for I/S runs.
struct GeometricHatFusedAdapter {
  using Kernel = GeometricHatInfluence;

  struct PerRayScratch {
    GeometricHatFusedScratch kernel;
  };

  // Same executor-owned loop-invariant input set as the Cerveny adapters
  // so the unified executor stays family-agnostic; every Cerveny-only
  // field (the epsilon-loop inputs) is ignored here.
  struct PerRayContext {
    BeamWidthMode widthMode{};
    double sourceSoundSpeed{};
    double sourceDepthGradient{};
    double launchAngleStep{};
    double loopRange{};
    double epsilonMultiplier{};

    PerRayContext(BeamWidthMode widthModeValue, double sourceSoundSpeedValue,
                  double sourceDepthGradientValue, double launchAngleStepValue,
                  double loopRangeValue, double epsilonMultiplierValue)
        : widthMode(widthModeValue),
          sourceSoundSpeed(sourceSoundSpeedValue),
          sourceDepthGradient(sourceDepthGradientValue),
          launchAngleStep(launchAngleStepValue),
          loopRange(loopRangeValue),
          epsilonMultiplier(epsilonMultiplierValue) {}
  };

  [[nodiscard]] static Kernel makeKernel(const SimulationCase& simulation,
                                         CartesianCervenySettings settings) {
    static_cast<void>(settings);
    Kernel kernel(simulation.receivers(), simulation.cervenyCoordinateSystem(),
                  simulation.sourceGeometry());
    kernel.setFusedLaunchAngleStep(simulation.launchFanPlan().launchAngleStep);
    return kernel;
  }

  // The ray-centered fused traversal repeats a whole-ray walk for every depth
  // row, so range-block workers all repeat the same walk. Splitting the rows
  // among workers divides it instead (see GeometricHatInfluence::setFusedDepthRows).
  [[nodiscard]] static bool splitsByDepth(const SimulationCase& simulation) {
    return simulation.cervenyCoordinateSystem() ==
               CervenyCoordinateSystem::RayCentered &&
           !simulation.receivers().isIrregular();
  }

  static void setDepthRows(Kernel& kernel, std::size_t first, std::size_t last) {
    kernel.setFusedDepthRows(first, last);
  }

  static void prepareScratch(PerRayScratch& scratch,
                             std::size_t frequencyCount) {
    static_cast<void>(scratch);
    static_cast<void>(frequencyCount);
  }

  static void preparePerRay(const PerRayContext& context,
                            PerRayScratch& scratch, const RayPath& path,
                            std::span<const double> frequencies) {
    static_cast<void>(context);
    static_cast<void>(scratch);
    static_cast<void>(path);
    static_cast<void>(frequencies);
  }

  using SharedPreparation = GeometricHatFusedPreparation;
  static bool sharesPreparation(const SimulationCase& simulation) {
    return splitsByDepth(simulation);
  }

  static constexpr std::size_t sharedBytesPerPoint(std::size_t, bool arrivals) {
    return sizeof(RayCenteredHatStep) +
        (arrivals ? 2U * sizeof(std::int32_t) : 0U);
  }
  static constexpr std::size_t sharedBytesPerFrequency = sizeof(std::size_t) + sizeof(double);

  static std::size_t sharedScratchEstimate(std::size_t, std::size_t) { return 0U; }
  static void prepareSharedScratch(PerRayScratch&, std::size_t, std::size_t) {}
  static std::size_t sharedScratchBytes(const PerRayScratch&) noexcept { return 0U; }

  static std::size_t sharedPreparationBytes(const SharedPreparation& prep) noexcept {
    return prep.allocatedCapacityBytes();
  }

  static void prepareSharedRay(const Kernel& kernel, const PerRayContext&, PerRayScratch&,
                               const RayPath& path, std::span<const double> frequencies,
                               std::span<const RayFrequencyState> states, bool arrivals,
                               SharedPreparation& result,
                               bool rayInputsPrevalidated = false) {
    kernel.prepareFusedRay(frequencies, path, states, arrivals, result,
                           rayInputsPrevalidated);
  }

  static void useSharedPreparation(PerRayScratch& scratch, const PerRayContext&,
                                   const SharedPreparation* prepared) {
    Kernel::attachSharedFusedPreparation(scratch.kernel, prepared);
  }

  static void validateProjectedRay(const Kernel& kernel, const PerRayContext&,
                                   PerRayScratch&, const RayPath& path,
                                   std::span<const double> frequencies,
                                   std::span<const RayFrequencyState> states) {
    kernel.validateFusedProjectedRay(frequencies, path, states);
  }

  static void setRayPrevalidated(PerRayScratch& scratch, bool prevalidated) noexcept {
    Kernel::setFusedRayPrevalidated(scratch.kernel, prevalidated);
  }

  [[nodiscard]] static bool accumulateFused(
      const Kernel& kernel, PerRayScratch& scratch,
      FusedPressureWorkspace& workspace, std::span<const double> frequencies,
      const RayPath& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics) {
    return kernel.accumulateFusedPrevalidated(workspace, frequencies, path,
                                              frequencyStates, rangeBegin,
                                              rangeEnd, statistics, &scratch.kernel);
  }

  static void scaleFrequency(FrequencyWorkspace& workspace,
                             const ReceiverGrid& receivers,
                             double launchAngleStep, double sourceSoundSpeed,
                             SourceGeometry sourceGeometry) {
    scaleCoherentGeometricPressure(workspace, receivers, launchAngleStep,
                                   sourceSoundSpeed, sourceGeometry);
  }

  [[nodiscard]] static bool accumulateFusedIntensity(
      const Kernel& kernel, PerRayScratch& scratch,
      FusedIntensityWorkspace& workspace, std::span<const double> frequencies,
      const RayPath& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics) {
    return kernel.accumulateFusedIntensityPrevalidated(
        workspace, frequencies, path, frequencyStates, rangeBegin, rangeEnd,
        statistics, &scratch.kernel);
  }

  [[nodiscard]] static FrequencyWorkspace scaleIntensityFrequency(
      const IntensityWorkspace& workspace, const ReceiverGrid& receivers,
      double launchAngleStep, double sourceSoundSpeed,
      SourceGeometry sourceGeometry) {
    return scaleGeometricIntensityToPressure(workspace, receivers,
                                             launchAngleStep, sourceSoundSpeed,
                                             sourceGeometry);
  }

  [[nodiscard]] static bool accumulateFusedArrivals(
      const Kernel& kernel, PerRayScratch& scratch,
      BroadbandArrivalWorkspace& workspace, std::span<const double> frequencies,
      const RayPath& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      std::span<ArrivalAccumulationStatistics> statistics) {
    return kernel.accumulateFusedArrivalsPrevalidated(
        workspace, frequencies, path, frequencyStates, rangeBegin, rangeEnd,
        statistics, &scratch.kernel);
  }

  [[nodiscard]] static bool accumulateFusedArrivals(
      const Kernel& kernel, PerRayScratch& scratch,
      BroadbandArrivalWorkspace& workspace, std::span<const double> frequencies,
      const RayPath& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      ArrivalAccumulationStatistics& statistics) {
    return kernel.accumulateFusedArrivalsPrevalidated(
        workspace, frequencies, path, frequencyStates, rangeBegin, rangeEnd,
        statistics, &scratch.kernel);
  }
};

// Geometric Gaussian adapter (Cartesian only). makeKernel constructs the
// Gaussian kernel and installs the launch-fan angle step once as fused-run
// state, while public per-frequency entries keep taking spacing per call.
// Gaussian has no epsilon channel, so prepareScratch/preparePerRay are empty
// inline hooks. Scaling uses scaleCoherentGeometricPressure for coherent runs
// and scaleGeometricIntensityToPressure for I/S runs.
struct GeometricGaussianFusedAdapter {
  using Kernel = GeometricGaussianInfluence;

  struct PerRayScratch {
    GeometricGaussianFusedScratch kernel;
  };

  // Same executor-owned loop-invariant input set as the Cerveny adapters
  // so the unified executor stays family-agnostic; every Cerveny-only
  // field (the epsilon-loop inputs) is ignored here.
  struct PerRayContext {
    BeamWidthMode widthMode{};
    double sourceSoundSpeed{};
    double sourceDepthGradient{};
    double launchAngleStep{};
    double loopRange{};
    double epsilonMultiplier{};

    PerRayContext(BeamWidthMode widthModeValue, double sourceSoundSpeedValue,
                  double sourceDepthGradientValue, double launchAngleStepValue,
                  double loopRangeValue, double epsilonMultiplierValue)
        : widthMode(widthModeValue),
          sourceSoundSpeed(sourceSoundSpeedValue),
          sourceDepthGradient(sourceDepthGradientValue),
          launchAngleStep(launchAngleStepValue),
          loopRange(loopRangeValue),
          epsilonMultiplier(epsilonMultiplierValue) {}
  };

  [[nodiscard]] static Kernel makeKernel(const SimulationCase& simulation,
                                         CartesianCervenySettings settings) {
    static_cast<void>(settings);
    Kernel kernel(simulation.receivers(), simulation.sourceGeometry());
    kernel.setFusedLaunchAngleStep(simulation.launchFanPlan().launchAngleStep);
    return kernel;
  }

  static void prepareScratch(PerRayScratch& scratch,
                             std::size_t frequencyCount) {
    static_cast<void>(scratch);
    static_cast<void>(frequencyCount);
  }

  static void preparePerRay(const PerRayContext& context,
                            PerRayScratch& scratch, const RayPath& path,
                            std::span<const double> frequencies) {
    static_cast<void>(context);
    static_cast<void>(scratch);
    static_cast<void>(path);
    static_cast<void>(frequencies);
  }

  static void validateProjectedRay(const Kernel& kernel, const PerRayContext&,
                                   PerRayScratch&, const RayPath& path,
                                   std::span<const double> frequencies,
                                   std::span<const RayFrequencyState> states) {
    kernel.validateFusedProjectedRay(frequencies, path, states);
  }

  static void setRayPrevalidated(PerRayScratch& scratch, bool prevalidated) noexcept {
    Kernel::setFusedRayPrevalidated(scratch.kernel, prevalidated);
  }

  [[nodiscard]] static bool accumulateFused(
      const Kernel& kernel, PerRayScratch& scratch,
      FusedPressureWorkspace& workspace, std::span<const double> frequencies,
      const RayPath& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics) {
    return kernel.accumulateFusedPrevalidated(workspace, frequencies, path,
                                              frequencyStates, rangeBegin,
                                              rangeEnd, statistics, &scratch.kernel);
  }

  static void scaleFrequency(FrequencyWorkspace& workspace,
                             const ReceiverGrid& receivers,
                             double launchAngleStep, double sourceSoundSpeed,
                             SourceGeometry sourceGeometry) {
    scaleCoherentGeometricPressure(workspace, receivers, launchAngleStep,
                                   sourceSoundSpeed, sourceGeometry);
  }

  [[nodiscard]] static bool accumulateFusedIntensity(
      const Kernel& kernel, PerRayScratch& scratch,
      FusedIntensityWorkspace& workspace, std::span<const double> frequencies,
      const RayPath& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics) {
    return kernel.accumulateFusedIntensityPrevalidated(
        workspace, frequencies, path, frequencyStates, rangeBegin, rangeEnd,
        statistics, &scratch.kernel);
  }

  [[nodiscard]] static FrequencyWorkspace scaleIntensityFrequency(
      const IntensityWorkspace& workspace, const ReceiverGrid& receivers,
      double launchAngleStep, double sourceSoundSpeed,
      SourceGeometry sourceGeometry) {
    return scaleGeometricIntensityToPressure(workspace, receivers,
                                             launchAngleStep, sourceSoundSpeed,
                                             sourceGeometry);
  }

  [[nodiscard]] static bool accumulateFusedArrivals(
      const Kernel& kernel, PerRayScratch& scratch,
      BroadbandArrivalWorkspace& workspace, std::span<const double> frequencies,
      const RayPath& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      std::span<ArrivalAccumulationStatistics> statistics) {
    return kernel.accumulateFusedArrivalsPrevalidated(
        workspace, frequencies, path, frequencyStates, rangeBegin, rangeEnd,
        statistics, &scratch.kernel);
  }

  [[nodiscard]] static bool accumulateFusedArrivals(
      const Kernel& kernel, PerRayScratch& scratch,
      BroadbandArrivalWorkspace& workspace, std::span<const double> frequencies,
      const RayPath& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      ArrivalAccumulationStatistics& statistics) {
    return kernel.accumulateFusedArrivalsPrevalidated(
        workspace, frequencies, path, frequencyStates, rangeBegin, rangeEnd,
        statistics, &scratch.kernel);
  }
};

// Sink policies: compile-time selection of mode-specific types and hooks in
// the unified executor (raw workspace type and construction, adapter
// accumulation call, and result type) so the executor body stays mode-agnostic.
struct CoherentFusedSink {
  using Workspace = FusedPressureWorkspace;
  using Result = FusedAccumulationResult;

  [[nodiscard]] static Workspace makeWorkspace(
      const ReceiverGrid& receivers, std::span<const double> frequencies) {
    return Workspace(receivers, frequencies.size());
  }

  template <typename Adapter>
  [[nodiscard]] static bool accumulate(
      const typename Adapter::Kernel& kernel,
      typename Adapter::PerRayScratch& scratch, Workspace& workspace,
      std::span<const double> frequencies, const RayPath& path,
      std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics,
      std::span<ArrivalAccumulationStatistics> arrivalStatistics) {
    static_cast<void>(arrivalStatistics);
    return Adapter::accumulateFused(kernel, scratch, workspace, frequencies,
                                    path, frequencyStates, rangeBegin, rangeEnd,
                                    statistics);
  }

  [[nodiscard]] static Result makeResult(
      Workspace&& rawWorkspace, const SingleFrequencyTimings& timings,
      std::size_t rayCount, std::size_t totalRayPointCount,
      std::size_t rayCacheBytes, std::size_t requestedRangeWorkers,
      std::size_t effectiveRangeWorkers,
      const ArrivalAccumulationStatistics& arrivalStatistics) {
    static_cast<void>(arrivalStatistics);
    return Result{.rawWorkspace = std::move(rawWorkspace),
                  .timings = timings,
                  .rayCount = rayCount,
                  .totalRayPointCount = totalRayPointCount,
                  .rayCacheBytes = rayCacheBytes,
                  .requestedRangeWorkers = requestedRangeWorkers,
                  .effectiveRangeWorkers = effectiveRangeWorkers};
  }
};

struct IntensityFusedSink {
  using Workspace = FusedIntensityWorkspace;
  using Result = FusedIntensityAccumulationResult;

  [[nodiscard]] static Workspace makeWorkspace(
      const ReceiverGrid& receivers, std::span<const double> frequencies) {
    return Workspace(receivers, frequencies.size());
  }

  template <typename Adapter>
  [[nodiscard]] static bool accumulate(
      const typename Adapter::Kernel& kernel,
      typename Adapter::PerRayScratch& scratch, Workspace& workspace,
      std::span<const double> frequencies, const RayPath& path,
      std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics,
      std::span<ArrivalAccumulationStatistics> arrivalStatistics) {
    static_cast<void>(arrivalStatistics);
    return Adapter::accumulateFusedIntensity(kernel, scratch, workspace,
                                             frequencies, path, frequencyStates,
                                             rangeBegin, rangeEnd, statistics);
  }

  [[nodiscard]] static Result makeResult(
      Workspace&& rawWorkspace, const SingleFrequencyTimings& timings,
      std::size_t rayCount, std::size_t totalRayPointCount,
      std::size_t rayCacheBytes, std::size_t requestedRangeWorkers,
      std::size_t effectiveRangeWorkers,
      const ArrivalAccumulationStatistics& arrivalStatistics) {
    static_cast<void>(arrivalStatistics);
    return Result{.rawIntensityWorkspace = std::move(rawWorkspace),
                  .timings = timings,
                  .rayCount = rayCount,
                  .totalRayPointCount = totalRayPointCount,
                  .rayCacheBytes = rayCacheBytes,
                  .requestedRangeWorkers = requestedRangeWorkers,
                  .effectiveRangeWorkers = effectiveRangeWorkers};
  }
};

struct ArrivalFusedSink {
  using Workspace = BroadbandArrivalWorkspace;
  using Result = FusedArrivalAccumulationResult;

  [[nodiscard]] static Workspace makeWorkspace(
      const ReceiverGrid& receivers, std::span<const double> frequencies) {
    return Workspace(frequencies, receivers);
  }

  template <typename Adapter>
  [[nodiscard]] static bool accumulate(
      const typename Adapter::Kernel& kernel,
      typename Adapter::PerRayScratch& scratch, Workspace& workspace,
      std::span<const double> frequencies, const RayPath& path,
      std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics,
      std::span<ArrivalAccumulationStatistics> arrivalStatistics) {
    static_cast<void>(statistics);
    return Adapter::accumulateFusedArrivals(
        kernel, scratch, workspace, frequencies, path, frequencyStates,
        rangeBegin, rangeEnd, arrivalStatistics);
  }

  [[nodiscard]] static Result makeResult(
      Workspace&& rawWorkspace, const SingleFrequencyTimings& timings,
      std::size_t rayCount, std::size_t totalRayPointCount,
      std::size_t rayCacheBytes, std::size_t requestedRangeWorkers,
      std::size_t effectiveRangeWorkers,
      const ArrivalAccumulationStatistics& arrivalStatistics) {
    return Result{.rawWorkspace = std::move(rawWorkspace),
                  .timings = timings,
                  .arrivalStatistics = arrivalStatistics,
                  .rayCount = rayCount,
                  .totalRayPointCount = totalRayPointCount,
                  .rayCacheBytes = rayCacheBytes,
                  .requestedRangeWorkers = requestedRangeWorkers,
                  .effectiveRangeWorkers = effectiveRangeWorkers,
                  .projection = {}};
  }
};

// Property-driven Phase-2 dynamic tile oversubscription policy (uniform across
// all adapters; zero beam-identity specialization).
constexpr std::size_t kDynamicTilesPerWorker = 4U;
// Minimum estimated receiver-cell x frequency work per dynamic tile to justify
// atomic tile claiming over static 1-slice-per-worker partitioning.
constexpr double kMinCellFreqsPerDynamicTile = 2048.0;
// Range-partitioned traversals (!splitByDepth) re-walk each ray's segment list
// per claimed tile to test range crossings, so per-tile work must also amortize
// the average ray-point traversal length.
constexpr double kMinCellFreqsPerRayRewalkStep = 32.0;
// When an adapter's per-ray preparation does not fit in the bounded dynamic
// block-preparation pool (and explicit Phase-1 shareBeamPreparation is disabled),
// each additional tile repeats O(avgRayPoints * batchFrequencyCount) preparation work.
constexpr double kUncachedPrepRewalkMultiplier = 4.0;
// Single shared read-only Phase-1 block preparation cap used when Phase-2
// dynamic tiling is active and explicit shareBeamPreparation is disabled.
// Kept as one shared block copy across all workers (<= 4 MiB total, also
// bounded by RangeProjectionBuffer::remainingBudget()) so dynamic tiling
// eliminates both Wx duplicate RSS and Wx redundant preparation work.
constexpr std::size_t kDynamicBlockPrepByteLimit = 4ULL * 1024ULL * 1024ULL;

struct ReceiverPartitionCostInputs {
  bool splitByDepth{};
  std::size_t rangeCount{};
  std::size_t depthCount{};
  std::size_t workerCount{};
  std::size_t batchFrequencyCount{};
  std::size_t rayCount{};
  std::size_t totalRayPoints{};
  bool repeatsRayPreparationPerTile{};
};

[[nodiscard]] inline std::size_t planDynamicTileFactor(
    const ReceiverPartitionCostInputs& inputs) noexcept {
  if (inputs.workerCount <= 1U || inputs.batchFrequencyCount == 0U ||
      inputs.rayCount == 0U || inputs.rangeCount == 0U || inputs.depthCount == 0U) {
    return 1U;
  }
  const std::size_t axisCount =
      inputs.splitByDepth ? inputs.depthCount : inputs.rangeCount;
  if (axisCount < 2U * inputs.workerCount) {
    return 1U;
  }
  const double totalCellFreqs =
      static_cast<double>(inputs.rangeCount) *
      static_cast<double>(inputs.depthCount) *
      static_cast<double>(inputs.batchFrequencyCount);
  const double avgRayPoints =
      static_cast<double>(inputs.totalRayPoints) / static_cast<double>(inputs.rayCount);
  double requiredCellFreqsPerTile = kMinCellFreqsPerDynamicTile;
  if (!inputs.splitByDepth) {
    requiredCellFreqsPerTile = std::max(
        requiredCellFreqsPerTile, avgRayPoints * kMinCellFreqsPerRayRewalkStep);
  }
  if (inputs.repeatsRayPreparationPerTile) {
    requiredCellFreqsPerTile = std::max(
        requiredCellFreqsPerTile,
        avgRayPoints * static_cast<double>(inputs.batchFrequencyCount) *
            kUncachedPrepRewalkMultiplier);
  }
  const double affordableTiles =
      std::min(static_cast<double>(axisCount), totalCellFreqs / requiredCellFreqsPerTile);
  if (affordableTiles < static_cast<double>(inputs.workerCount)) {
    return 1U;
  }
  const std::size_t factor =
      static_cast<std::size_t>(affordableTiles / static_cast<double>(inputs.workerCount));
  return std::clamp<std::size_t>(factor, 1U, kDynamicTilesPerWorker);
}

// Lightweight worker-private per-block ray preparation helper for dynamic Phase-2
// tiling. Attaches Phase-1 read-only SharedPreparation directly when available,
// and caches per-ray epsilons for overflow slots so Adapter::preparePerRay runs
// at most ONCE per ray per worker per block without duplicating SharedPreparation.
template <typename Adapter>
class WorkerBlockRayPreparer {
  static constexpr bool kHasSharedPrep = requires { typename Adapter::SharedPreparation; };
  static constexpr bool kHasEpsilonScratch =
      requires(typename Adapter::PerRayScratch& s) { s.epsilons; };

  struct EmptyPrep {};
  template <typename A, bool Has>
  struct SharedPrepHelper {
    using type = EmptyPrep;
  };
  template <typename A>
  struct SharedPrepHelper<A, true> {
    using type = typename A::SharedPreparation;
  };
  using SharedPrepType = typename SharedPrepHelper<Adapter, kHasSharedPrep>::type;

 public:
  WorkerBlockRayPreparer() = default;

  void initialize(std::size_t blockSize, std::size_t frequencyCount) {
    blockSize_ = blockSize;
    frequencyCount_ = frequencyCount;
    perRayPrepared_.assign(blockSize_, 0U);
    if constexpr (kHasEpsilonScratch) {
      blockEpsilons_.assign(blockSize_ * frequencyCount_, std::complex<double>{});
    }
  }

  void beginBlock(std::size_t blockCount) noexcept {
    const std::size_t n = std::min(blockCount, perRayPrepared_.size());
    std::fill_n(perRayPrepared_.begin(), n, std::uint8_t{0U});
  }

  bool prepareRayForTile(std::size_t local,
                         const typename Adapter::PerRayContext& context,
                         typename Adapter::PerRayScratch& scratch,
                         const RayPath& path,
                         std::span<const double> frequencies,
                         const SharedPrepType* phase1Shared) {
    if constexpr (kHasSharedPrep) {
      if (phase1Shared != nullptr) {
        Adapter::useSharedPreparation(scratch, context, phase1Shared);
        return true;
      }
      Adapter::useSharedPreparation(scratch, context, nullptr);
    } else {
      static_cast<void>(phase1Shared);
    }
    if (perRayPrepared_[local] == 0U) {
      Adapter::preparePerRay(context, scratch, path, frequencies);
      if constexpr (kHasEpsilonScratch) {
        saveEpsilons(local, scratch, frequencies.size());
      }
      perRayPrepared_[local] = 1U;
    } else if constexpr (kHasEpsilonScratch) {
      restoreEpsilons(local, scratch, frequencies.size());
    }
    return false;
  }

 private:
  void saveEpsilons(std::size_t local, const typename Adapter::PerRayScratch& scratch,
                    std::size_t count) noexcept {
    if constexpr (kHasEpsilonScratch) {
      std::copy_n(scratch.epsilons.begin(), count,
                  blockEpsilons_.begin() + static_cast<std::ptrdiff_t>(local * frequencyCount_));
    }
  }

  void restoreEpsilons(std::size_t local, typename Adapter::PerRayScratch& scratch,
                       std::size_t count) noexcept {
    if constexpr (kHasEpsilonScratch) {
      std::copy_n(blockEpsilons_.begin() + static_cast<std::ptrdiff_t>(local * frequencyCount_),
                  count, scratch.epsilons.begin());
    }
  }

  std::size_t blockSize_{};
  std::size_t frequencyCount_{};
  std::vector<std::uint8_t> perRayPrepared_;
  std::vector<std::complex<double>> blockEpsilons_;
};

}  // namespace swift_ray::grid
