#pragma once

#include "swift_ray/core/field/fused_beam_scratch.hpp"

#include "swift_ray/core/field/intensity_contribution_weight.hpp"

#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <span>

#include "swift_ray/core/field/arrival_workspace.hpp"
#include "swift_ray/core/field/eigenray_hit.hpp"
#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
#include "swift_ray/core/ray/ray_geometry_view.hpp"

namespace swift_ray::grid {
class SingleFrequencySolver;
struct GeometricHatFusedAdapter;
}

namespace swift_ray::core {

class FusedPressureWorkspace;
class FusedIntensityWorkspace;
class BroadbandArrivalWorkspace;
struct CartesianCervenyStatistics;
struct ArrivalAccumulationStatistics;

struct GeometricHatDiagnosticRequest {
  std::size_t receiverRangeIndex{};
  std::size_t receiverDepthIndex{};
};

struct GeometricHatDiagnostic {
  bool evaluated{};
  std::size_t evaluationCount{};
  std::size_t receiverRangeIndex{};
  std::size_t receiverDepthIndex{};
  std::size_t leftPointIndex{};
  std::size_t rightPointIndex{};
  double interpolationWeight{};
  double normalOffset{};
  double qInterpolated{};
  double hatWeight{};
  double amplitudeConstant{};
  double causticPhase{};
  std::complex<double> delay{};
  std::complex<double> pressureIncrement{};
  double intensityIncrement{};
};

class GeometricHatInfluence {
 public:
  using EigenrayHitSink = std::function<void(const EigenrayHit&)>;

  explicit GeometricHatInfluence(
      ReceiverGrid receivers,
      CervenyCoordinateSystem coordinates = CervenyCoordinateSystem::Cartesian,
      SourceGeometry sourceGeometry = SourceGeometry::Point,
      bool independentPoints = false);

  // Optional query prefix keeps the immutable prepared state intact. When
  // supplied, path.points must be the same prefix and the count must fit the
  // frequency state. Point ordinals and the source/first-inactive rules remain
  // unchanged; validation examines only the consumed prefix.
  [[nodiscard]] std::optional<GeometricHatDiagnostic> accumulate(
      FrequencyWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, double launchAngleSpacingRadians,
      std::optional<GeometricHatDiagnosticRequest> diagnosticRequest =
          std::nullopt,
      std::optional<std::size_t> queryPointCount = std::nullopt) const;

  [[nodiscard]] std::optional<GeometricHatDiagnostic> accumulateIntensity(
      IntensityWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, double launchAngleSpacingRadians,
      std::optional<GeometricHatDiagnosticRequest> diagnosticRequest =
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
  // hooks forward to the private fused kernel entries below (both coordinate
  // systems; the kernel handles Cartesian/ray-centered traversal selection).
  friend struct swift_ray::grid::GeometricHatFusedAdapter;
  // The single-frequency solver owns its workspace and updates it only through
  // these kernels, so it skips the per-ray rescan of the workspace contents.
  friend class swift_ray::grid::SingleFrequencySolver;

  [[nodiscard]] std::optional<GeometricHatDiagnostic> accumulatePrevalidated(
      FrequencyWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState,
      double launchAngleSpacingRadians) const;

  [[nodiscard]] std::optional<GeometricHatDiagnostic>
  accumulateIntensityPrevalidated(
      IntensityWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState,
      double launchAngleSpacingRadians) const;

  [[nodiscard]] std::optional<GeometricHatDiagnostic> accumulateField(
      FrequencyWorkspace* pressureWorkspace,
      IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, double launchAngleSpacingRadians,
      std::optional<GeometricHatDiagnosticRequest> diagnosticRequest,
      std::optional<std::size_t> queryPointCount = std::nullopt,
      const IntensityContributionWeight* weight = nullptr,
      bool scanWorkspace = true) const;

  [[nodiscard]] std::optional<GeometricHatDiagnostic>
  accumulateRayCenteredField(
      FrequencyWorkspace* pressureWorkspace,
      IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, double launchAngleSpacingRadians,
      std::optional<GeometricHatDiagnosticRequest> diagnosticRequest,
      std::optional<std::size_t> queryPointCount = std::nullopt,
      const IntensityContributionWeight* weight = nullptr) const;

  // Fused kernel entries (no epsilon channel): one ray, all frequency lanes,
  // receiver cells [rangeBegin, rangeEnd). Coherent and intensity accumulation
  // share one traversal with a per-lane payload branch at the store, matching
  // the single-traversal accumulateField split (once-per-ray selection between
  // Cartesian and ray-centered traversals).
  [[nodiscard]] bool accumulateFusedPrevalidated(
      FusedPressureWorkspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics = nullptr,
      GeometricHatFusedScratch* scratch = nullptr) const;

  [[nodiscard]] bool accumulateFusedIntensityPrevalidated(
      FusedIntensityWorkspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics = nullptr,
      GeometricHatFusedScratch* scratch = nullptr) const;

  [[nodiscard]] bool accumulateFusedArrivalsPrevalidated(
      BroadbandArrivalWorkspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      ArrivalAccumulationStatistics& statistics,
      GeometricHatFusedScratch* scratch = nullptr) const;

  [[nodiscard]] bool accumulateFusedArrivalsPrevalidated(
      BroadbandArrivalWorkspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      std::span<ArrivalAccumulationStatistics> statistics,
      GeometricHatFusedScratch* scratch = nullptr) const;

  void prepareFusedRay(
      std::span<const double> frequencies, const RayGeometryView& path,
      std::span<const RayFrequencyState> states, bool arrivalPayload,
      GeometricHatFusedPreparation& result,
      bool rayInputsPrevalidated = false) const;

  void validateFusedRay(
      std::span<const double> frequencies, const RayGeometryView& path,
      std::span<const RayFrequencyState> states) const;

  void validateFusedProjectedRay(
      std::span<const double> frequencies, const RayGeometryView& path,
      std::span<const RayFrequencyState> states) const;

  static void attachSharedFusedPreparation(GeometricHatFusedScratch& scratch,
      const GeometricHatFusedPreparation* prepared);

  static void setFusedRayPrevalidated(GeometricHatFusedScratch& scratch,
                                      bool prevalidated) noexcept;

  void populateFusedRay(
      std::span<const double> frequencies, const RayGeometryView& path,
      std::span<const RayFrequencyState> states, bool arrivalPayload,
      GeometricHatFusedPreparation& result) const;

  template <bool IntensityPayload, bool ArrivalPayload, typename Workspace>
  [[nodiscard]] bool accumulateFusedImpl(
      Workspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      std::span<ArrivalAccumulationStatistics> arrivalStatistics,
      GeometricHatFusedScratch* scratch) const;

  template <bool IntensityPayload, bool ArrivalPayload, typename Workspace>
  [[nodiscard]] bool accumulateFusedCartesian(
      Workspace& workspace, const RayGeometryView& path,
      std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      std::span<ArrivalAccumulationStatistics> arrivalStatistics,
      GeometricHatFusedScratch& scratch) const;

  template <bool IntensityPayload, bool ArrivalPayload, typename Workspace>
  [[nodiscard]] bool accumulateFusedRayCentered(
      Workspace& workspace, const RayGeometryView& path,
      std::span<const RayFrequencyState> frequencyStates,
      std::size_t rangeBegin, std::size_t rangeEnd,
      std::span<ArrivalAccumulationStatistics> arrivalStatistics,
      const GeometricHatFusedPreparation& prepared,
      GeometricHatFusedScratch& scratch) const;

  // Fused-run state: the adapter interface does not pass launch-angle spacing
  // per call to the fused kernel entries, so the adapter installs the run's
  // launch-fan angle step once after constructing the kernel. The public
  // per-frequency entries still take the spacing per call and never read this
  // field.
  void setFusedLaunchAngleStep(double launchAngleStep);

  // Restricts the fused ray-centered traversal to receiver depth rows
  // [first, last). That traversal walks the whole ray once per depth row, so a
  // worker that owns a block of rows also owns that share of the walk, which a
  // split over receiver ranges cannot divide. Each cell belongs to exactly one
  // row, so per-cell ray order is unchanged. Other traversals ignore it.
  void setFusedDepthRows(std::size_t first, std::size_t last);

  ReceiverGrid receivers_;
  bool independentPoints_{false};
  CervenyCoordinateSystem coordinates_{CervenyCoordinateSystem::Cartesian};
  SourceGeometry sourceGeometry_{SourceGeometry::Point};
  double receiverRangeDelta_{};
  double fusedLaunchAngleStep_{};
  std::size_t fusedDepthRowBegin_{0U};
  std::size_t fusedDepthRowEnd_{std::numeric_limits<std::size_t>::max()};
};

}  // namespace swift_ray::core
