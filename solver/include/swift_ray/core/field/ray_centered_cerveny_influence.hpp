#pragma once

#include "swift_ray/core/field/fused_beam_scratch.hpp"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <limits>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

#include "swift_ray/core/field/cartesian_cerveny_influence.hpp"
#include "swift_ray/core/field/cerveny_point_scratch.hpp"
#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/model/environment.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
#include "swift_ray/core/ray/ray_geometry_view.hpp"

namespace swift_ray::grid {
struct RayCenteredCervenyFusedAdapter;
}

namespace swift_ray::core {

class FusedIntensityWorkspace;

struct RayCenteredCervenyDiagnosticRequest {
  std::size_t receiverRangeIndex{};
  std::size_t receiverDepthIndex{};
};

struct RayCenteredCervenyDiagnostic {
  bool evaluated{};
  std::size_t evaluationCount{};
  std::size_t receiverRangeIndex{};
  std::size_t receiverDepthIndex{};
  std::size_t leftPointIndex{};
  std::size_t rightPointIndex{};
  CervenyImageKind imageKind{CervenyImageKind::True};
  double interpolationWeight{};
  double normalOffset{};
  double hermiteTaper{};
  int kmahFinal{};
  std::complex<double> qInterpolated{};
  std::complex<double> gammaInterpolated{};
  std::complex<double> pressureContribution{};
  double intensityIncrement{};
};

struct RayCenteredCervenyRayGeometry {
  // Steps 1..i whose normal passes the near-horizontal gate (|normal.depth| >= DBL_EPSILON);
  // acceptedSteps[0] = 0. Frequency-independent and shared across frequencies.
  std::vector<std::uint32_t> acceptedSteps;
  // For each point i > 0: low 31 bits store the previous accepted point index
  // `before`, and bit 31 flags duplicate-range reflection pairs
  // (|r[i] - r[i - 1]| < 1000 * floatingSpacing(r[i])).
  static constexpr std::uint32_t kDuplicateRangeFlag = 0x80000000U;
  static constexpr std::uint32_t kPrevAcceptedMask = 0x7FFFFFFFU;
  std::vector<std::uint32_t> prevAcceptedAndDup;

  [[nodiscard]] std::size_t size() const noexcept { return acceptedSteps.size(); }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return sizeof(*this) +
           acceptedSteps.capacity() * sizeof(std::uint32_t) +
           prevAcceptedAndDup.capacity() * sizeof(std::uint32_t);
  }
};

// Compatibility alias retained for callers migrating to CervenyPointScratch.
using RayCenteredCervenyPointScratch = CervenyPointScratch;

struct RayCenteredCervenyPrepared {
  RayGeometryView::Points geometry;
  std::complex<double> epsilon;
  BeamWidthMode widthMode{BeamWidthMode::MinimumWidth};
  bool kmahOnly{false};
  std::vector<Vec2> normal;
  std::vector<std::complex<double>> q;
  std::vector<std::complex<double>> gamma;
  std::vector<std::int8_t> kmah;
  // Steps 1..i whose normal passes the near-horizontal gate (|normal.depth| >= DBL_EPSILON); acceptedSteps[0] = 0.
  // The legacy image-normal sign flips once per accepted step, so it follows from these counts.
  std::vector<std::uint32_t> acceptedSteps;
};

class RayCenteredCervenyInfluence {
 public:
  RayCenteredCervenyInfluence(
      Environment environment, ReceiverGrid receivers,
      CartesianCervenySettings settings = {},
      BeamWidthMode widthMode = BeamWidthMode::MinimumWidth,
      SimulationRunMode runMode = SimulationRunMode::Coherent,
      FieldComponent fieldComponent = FieldComponent::Pressure,
      SourceGeometry sourceGeometry = SourceGeometry::Point);

  [[nodiscard]] std::optional<RayCenteredCervenyDiagnostic> accumulate(
      FrequencyWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      std::optional<RayCenteredCervenyDiagnosticRequest> diagnosticRequest =
          std::nullopt) const;

  [[nodiscard]] std::optional<RayCenteredCervenyDiagnostic> accumulateIntensity(
      IntensityWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      std::optional<RayCenteredCervenyDiagnosticRequest> diagnosticRequest =
          std::nullopt) const;

  [[nodiscard]] std::optional<RayCenteredCervenyDiagnostic>
  accumulatePrevalidated(FrequencyWorkspace& workspace,
                         const RayGeometryView& path,
                         const RayFrequencyState& frequencyState,
                         std::complex<double> epsilon) const;

  [[nodiscard]] std::optional<RayCenteredCervenyDiagnostic>
  accumulateIntensityPrevalidated(IntensityWorkspace& workspace,
                                  const RayGeometryView& path,
                                  const RayFrequencyState& frequencyState,
                                  std::complex<double> epsilon) const;

  [[nodiscard]] RayCenteredCervenyPrepared prepare(
      const RayGeometryView& path, std::complex<double> epsilon,
      std::size_t pointCount) const;

  // Resume only an exclusively owned preparation; published cache entries stay
  // immutable. The full original view keeps ownership and prefix identity.
  void resumePrepared(const RayGeometryView& path, std::complex<double> epsilon,
                      std::size_t pointCount, RayCenteredCervenyPrepared& prepared) const;

  // Compact 1 B/point KMAH-only preparation for independent-point gather
  // kernels. Candidate steps evaluate p/q/gamma and normal on demand using the
  // frequency-independent RayCenteredCervenyRayGeometry shared across frequencies.
  [[nodiscard]] RayCenteredCervenyPrepared prepareKmah(
      const RayGeometryView& path, std::complex<double> epsilon,
      std::size_t pointCount) const;
  void resumePreparedKmah(const RayGeometryView& path, std::complex<double> epsilon,
                          std::size_t pointCount, RayCenteredCervenyPrepared& prepared) const;
  static void computeRayGeometry(const RayGeometryView& path, std::size_t pointCount,
                                 RayCenteredCervenyRayGeometry& geometry);

  // Validates the ray/frequency-window/prepared tuple once per ray for a group
  // of independent targets sharing this kernel.
  void validatePreparedRay(const RayGeometryView& path,
                           const RayFrequencyState& frequencyState,
                           std::size_t frequencyPointOffset,
                           std::size_t activePrefixPointCount,
                           std::complex<double> epsilon,
                           const RayCenteredCervenyPrepared& prepared,
                           const RayCenteredCervenyRayGeometry* rayGeometry = nullptr) const;

  // Independent-point accumulation with zero per-target kernel/workspace setup.
  // Supports windowed frequencyState (frequencyPointOffset > 0), compact
  // kmahOnly preparations, and exact legacy 3-image acceptedTotal parity via
  // totalActivePointCount.
  void accumulatePreparedPoint(
      std::complex<double>* pressureCell, IntensityWorkspace* intensityWorkspace,
      double targetRange, double targetDepth, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::size_t frequencyPointOffset,
      std::size_t activePrefixPointCount, std::size_t totalActivePointCount,
      std::complex<double> epsilon, double ratio, double epsilonMagnitude,
      double angularFrequency, double radiusMax,
      const RayCenteredCervenyPrepared& prepared,
      const RayCenteredCervenyRayGeometry* rayGeometry,
      std::optional<std::span<const std::size_t>> rightIndices = std::nullopt,
      const IntensityContributionWeight* intensityWeight = nullptr,
      CervenyPointScratch* pointScratch = nullptr) const;

  // Prepared data are immutable during accumulation; callers own the lifetime.
  [[nodiscard]] std::optional<RayCenteredCervenyDiagnostic> accumulatePrepared(
      FrequencyWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      const RayCenteredCervenyPrepared& prepared) const;

  [[nodiscard]] std::optional<RayCenteredCervenyDiagnostic> accumulateIntensityPrepared(
      IntensityWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      const RayCenteredCervenyPrepared& prepared,
      const IntensityContributionWeight* intensityWeight = nullptr) const;

  // Independent-point kernels only (one receiver): the same accumulation, contributions and order as the two entries
  // above, evaluating only the steps `rightIndices` (strictly ascending). Any superset of the steps whose projections
  // can straddle the receiver range for some image gives the full result: the image-normal sign and the previous
  // accepted step the full walk would carry into each listed step are reconstructed from the accepted-step counts.
  [[nodiscard]] std::optional<RayCenteredCervenyDiagnostic> accumulatePreparedSteps(
      FrequencyWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      const RayCenteredCervenyPrepared& prepared, std::span<const std::size_t> rightIndices) const;
  [[nodiscard]] std::optional<RayCenteredCervenyDiagnostic> accumulateIntensityPreparedSteps(
      IntensityWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      const RayCenteredCervenyPrepared& prepared, std::span<const std::size_t> rightIndices,
      const IntensityContributionWeight* intensityWeight = nullptr) const;

 private:
  template <bool IntensityPayload, bool Binary32>
  void accumulatePreparedPointImpl(
      std::complex<double>* pressureCell, IntensityWorkspace* intensityWorkspace,
      double targetRange, double targetDepth, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::size_t frequencyPointOffset,
      std::size_t activePrefixPointCount, std::size_t totalActivePointCount,
      std::complex<double> epsilon, double ratio, double epsilonMagnitude,
      double angularFrequency, double radiusMax,
      const RayCenteredCervenyPrepared& prepared,
      const RayCenteredCervenyRayGeometry* rayGeometry,
      std::optional<std::span<const std::size_t>> rightIndices,
      const IntensityContributionWeight* intensityWeight,
      CervenyPointScratch* pointScratch) const;

  [[nodiscard]] std::optional<RayCenteredCervenyDiagnostic> accumulatePreparedImpl(
      FrequencyWorkspace* pressureWorkspace, IntensityWorkspace* intensityWorkspace,
      const RayGeometryView& path, const RayFrequencyState& frequencyState,
      std::complex<double> epsilon, const RayCenteredCervenyPrepared& prepared,
      const IntensityContributionWeight* intensityWeight,
      std::optional<std::span<const std::size_t>> rightIndices = std::nullopt) const;
  // Unified-executor adapter: its accumulateFused / accumulateFusedIntensity
  // hooks forward to the private fused kernel entries below.
  friend struct swift_ray::grid::RayCenteredCervenyFusedAdapter;

  [[nodiscard]] std::optional<RayCenteredCervenyDiagnostic> accumulateImpl(
      FrequencyWorkspace* pressureWorkspace,
      IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      std::optional<RayCenteredCervenyDiagnosticRequest> diagnosticRequest,
      const RayCenteredCervenyPrepared* prepared = nullptr,
      const IntensityContributionWeight* intensityWeight = nullptr,
      std::optional<std::span<const std::size_t>> rightIndices = std::nullopt,
      bool prevalidated = false) const;

  // Fused kernel entries: one ray, all frequency lanes, receiver cells
  // [rangeBegin, rangeEnd). Coherent and intensity accumulation share one
  // traversal (accumulateFusedImpl below) with a per-lane payload branch at
  // the store, matching the single-traversal accumulateImpl. Entry-kind
  // validation matches the public per-frequency entries (coherent requires
  // Coherent, intensity requires I/S).
  [[nodiscard]] bool accumulateFusedPrevalidated(
      FusedPressureWorkspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::span<const std::complex<double>> epsilons, std::size_t rangeBegin,
      std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics = nullptr,
      RayCenteredCervenyFusedScratch* scratch = nullptr) const;

  [[nodiscard]] bool accumulateFusedIntensityPrevalidated(
      FusedIntensityWorkspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::span<const std::complex<double>> epsilons, std::size_t rangeBegin,
      std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics = nullptr,
      RayCenteredCervenyFusedScratch* scratch = nullptr) const;

  void prepareFusedRay(
      std::span<const double> frequencies, const RayGeometryView& path,
      std::span<const RayFrequencyState> states,
      std::span<const std::complex<double>> epsilons,
      const FusedCervenyEpsilonInputs& epsilonInputs,
      RayCenteredCervenyFusedPreparation& result,
      bool rayInputsPrevalidated = false) const;

  void validateFusedRay(
      std::span<const double> frequencies, const RayGeometryView& path,
      std::span<const RayFrequencyState> states,
      std::span<const std::complex<double>> epsilons) const;

  void validateFusedProjectedRay(
      std::span<const double> frequencies, const RayGeometryView& path,
      std::span<const RayFrequencyState> states,
      std::span<const std::complex<double>> epsilons) const;

  void populateFusedRay(
      std::span<const double> frequencies, const RayGeometryView& path,
      std::span<const RayFrequencyState> states,
      std::span<const std::complex<double>> epsilons,
      RayCenteredCervenyFusedPreparation& result,
      bool skipValidation = false) const;

  static void attachSharedFusedPreparation(RayCenteredCervenyFusedScratch& scratch,
      const FusedCervenyEpsilonInputs& epsilonInputs,
      const RayCenteredCervenyFusedPreparation* prepared);

  static void setFusedRayPrevalidated(RayCenteredCervenyFusedScratch& scratch,
                                      bool prevalidated) noexcept;

  template <bool IntensityPayload, typename Workspace>
  [[nodiscard]] bool accumulateFusedImpl(
      Workspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::span<const std::complex<double>> epsilons, std::size_t rangeBegin,
      std::size_t rangeEnd, CartesianCervenyStatistics* statistics,
      RayCenteredCervenyFusedScratch* scratch) const;

  // Restricts the fused traversal to receiver depth rows [first, last). That
  // traversal walks every image of the whole ray once per depth row, so a
  // worker owning a block of rows owns that share of the walk, which a split
  // over receiver ranges cannot divide. Each cell belongs to exactly one row,
  // so per-cell ray order is unchanged; the image-normal sign each lane
  // carries into the first row is reconstructed exactly (accumulateFusedImpl).
  void setFusedDepthRows(std::size_t first, std::size_t last);

  Environment environment_;
  ReceiverGrid receivers_;
  CartesianCervenySettings settings_;
  BeamWidthMode widthMode_{BeamWidthMode::MinimumWidth};
  SimulationRunMode runMode_{SimulationRunMode::Coherent};
  FieldComponent fieldComponent_{FieldComponent::Pressure};
  SourceGeometry sourceGeometry_{SourceGeometry::Point};
  double receiverRangeDelta_{};
  std::size_t fusedDepthRowBegin_{0U};
  std::size_t fusedDepthRowEnd_{std::numeric_limits<std::size_t>::max()};
};

}  // namespace swift_ray::core
