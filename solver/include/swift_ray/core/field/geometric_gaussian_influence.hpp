#pragma once

#include "swift_ray/core/field/intensity_contribution_weight.hpp"

#include <complex>
#include <cstddef>
#include <functional>
#include <optional>
#include <span>

#include "swift_ray/core/field/arrival_workspace.hpp"
#include "swift_ray/core/field/eigenray_hit.hpp"
#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
#include "swift_ray/core/ray/ray_geometry_view.hpp"

namespace swift_ray::grid {
class SingleFrequencySolver;
struct GeometricGaussianFusedAdapter;
}

namespace swift_ray::core {

class FusedPressureWorkspace;
class FusedIntensityWorkspace;
class BroadbandArrivalWorkspace;
struct CartesianCervenyStatistics;
struct ArrivalAccumulationStatistics;
struct GeometricGaussianFusedScratch;

enum class GeometricGaussianWidthBranch {
  Geometric,
  NearField,
  WavelengthCap,
};

struct GeometricGaussianDiagnosticRequest {
  std::size_t receiverRangeIndex{};
  std::size_t receiverDepthIndex{};
};

struct GeometricGaussianDiagnostic {
  bool evaluated{};
  std::size_t evaluationCount{};
  std::size_t receiverRangeIndex{};
  std::size_t receiverDepthIndex{};
  std::size_t leftPointIndex{};
  std::size_t rightPointIndex{};
  double interpolationWeight{};
  double normalOffset{};
  double qInterpolated{};
  double geometricSigma{};
  double nearFieldSigma{};
  double wavelengthSigma{};
  double sigma1{};
  GeometricGaussianWidthBranch widthBranch{
      GeometricGaussianWidthBranch::Geometric};
  double gaussianWeight{};
  double amplitudeConstant{};
  double causticPhase{};
  std::complex<double> delay{};
  std::complex<double> pressureIncrement{};
  double intensityIncrement{};
};

class GeometricGaussianInfluence {
 public:
  using EigenrayHitSink = std::function<void(const EigenrayHit&)>;

  explicit GeometricGaussianInfluence(
      ReceiverGrid receivers,
      SourceGeometry sourceGeometry = SourceGeometry::Point,
      bool independentPoints = false);

  // Optional query prefix keeps the immutable prepared state intact. When
  // supplied, path.points must be the same prefix and the count must fit the
  // frequency state. Point ordinals and the source/first-inactive rules remain
  // unchanged; validation examines only the consumed prefix.
  [[nodiscard]] std::optional<GeometricGaussianDiagnostic> accumulate(
      FrequencyWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, double launchAngleSpacingRadians,
      std::optional<GeometricGaussianDiagnosticRequest> diagnosticRequest =
          std::nullopt,
      std::optional<std::size_t> queryPointCount = std::nullopt) const;

  [[nodiscard]] std::optional<GeometricGaussianDiagnostic> accumulateIntensity(
      IntensityWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, double launchAngleSpacingRadians,
      std::optional<GeometricGaussianDiagnosticRequest> diagnosticRequest =
          std::nullopt,
      std::optional<std::size_t> queryPointCount = std::nullopt,
      const IntensityContributionWeight* weight = nullptr) const;

  void accumulateArrivals(ArrivalWorkspace& workspace, const RayGeometryView& path,
                          const RayFrequencyState& frequencyState,
                          double launchAngleSpacingRadians) const;

  void collectEigenrayHits(const EigenrayHitSink& sink, const RayGeometryView& path,
                           const RayFrequencyState& frequencyState,
                           double launchAngleSpacingRadians) const;

 private:
  // Unified-executor adapter: its accumulateFused / accumulateFusedIntensity
  // hooks forward to the private fused kernel entries below (Cartesian only,
  // as this family has no ray-centered variant).
  friend struct swift_ray::grid::GeometricGaussianFusedAdapter;
  // The single-frequency solver owns its workspace and updates it only through
  // these kernels, so it skips the per-ray rescan of the workspace contents.
  friend class swift_ray::grid::SingleFrequencySolver;

  [[nodiscard]] std::optional<GeometricGaussianDiagnostic> accumulatePrevalidated(
      FrequencyWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState,
      double launchAngleSpacingRadians) const;

  [[nodiscard]] std::optional<GeometricGaussianDiagnostic>
  accumulateIntensityPrevalidated(
      IntensityWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState,
      double launchAngleSpacingRadians) const;

  [[nodiscard]] std::optional<GeometricGaussianDiagnostic> accumulateField(
      FrequencyWorkspace* pressureWorkspace,
      IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, double launchAngleSpacingRadians,
      std::optional<GeometricGaussianDiagnosticRequest> diagnosticRequest,
      std::optional<std::size_t> queryPointCount = std::nullopt,
      const IntensityContributionWeight* weight = nullptr,
      bool scanWorkspace = true) const;

  // Fused kernel entries (no epsilon channel): one ray, all frequency lanes,
  // receiver cells [rangeBegin, rangeEnd). Coherent and intensity accumulation
  // share one traversal with a per-lane payload branch at the store, matching
  // the single-traversal accumulateField.
  [[nodiscard]] bool accumulateFusedPrevalidated(
      FusedPressureWorkspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics = nullptr,
      GeometricGaussianFusedScratch* scratch = nullptr) const;

  [[nodiscard]] bool accumulateFusedIntensityPrevalidated(
      FusedIntensityWorkspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics = nullptr,
      GeometricGaussianFusedScratch* scratch = nullptr) const;

  [[nodiscard]] bool accumulateFusedArrivalsPrevalidated(
      BroadbandArrivalWorkspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      ArrivalAccumulationStatistics& statistics,
      GeometricGaussianFusedScratch* scratch = nullptr) const;

  [[nodiscard]] bool accumulateFusedArrivalsPrevalidated(
      BroadbandArrivalWorkspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      std::span<ArrivalAccumulationStatistics> statistics,
      GeometricGaussianFusedScratch* scratch = nullptr) const;

  void validateFusedRay(
      std::span<const double> frequencies, const RayGeometryView& path,
      std::span<const RayFrequencyState> frequencyStates) const;

  void validateFusedProjectedRay(
      std::span<const double> frequencies, const RayGeometryView& path,
      std::span<const RayFrequencyState> frequencyStates) const;

  static void setFusedRayPrevalidated(GeometricGaussianFusedScratch& scratch,
                                      bool prevalidated) noexcept;

  template <bool IntensityPayload, bool ArrivalPayload, typename Workspace>
  [[nodiscard]] bool accumulateFusedImpl(
      Workspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      std::span<ArrivalAccumulationStatistics> arrivalStatistics = {},
      GeometricGaussianFusedScratch* scratch = nullptr) const;

  // Fused-run state: the adapter interface does not pass launch-angle spacing
  // per call to the fused kernel entries, so the adapter installs the run's
  // launch-fan angle step once after constructing the kernel. The public
  // per-frequency entries still take the spacing per call and never read this
  // field.
  void setFusedLaunchAngleStep(double launchAngleStep);

  ReceiverGrid receivers_;
  bool independentPoints_{false};
  SourceGeometry sourceGeometry_{SourceGeometry::Point};
  double fusedLaunchAngleStep_{};
};

}  // namespace swift_ray::core
