#pragma once

#include "swift_ray/core/field/fused_beam_scratch.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "swift_ray/core/error.hpp"
#include "swift_ray/core/field/cerveny_point_scratch.hpp"
#include "swift_ray/core/field/finite_checks.hpp"
#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/field/intensity_contribution_weight.hpp"
#include "swift_ray/core/field/fused_pressure_workspace.hpp"
#include "swift_ray/core/model/beam_width.hpp"
#include "swift_ray/core/model/environment.hpp"
#include "swift_ray/core/model/sound_speed_evaluator.hpp"
#include "swift_ray/core/ray/ray_geometry_view.hpp"

namespace swift_ray::grid {
class SingleFrequencySolver;
class ReuseRangeParallelSolver;
struct CartesianCervenyFusedAdapter;
}

namespace swift_ray::core {

class FusedIntensityWorkspace;

enum class CervenyImageKind {
  True,
  Surface,
  Bottom,
};

struct CartesianCervenySettings {
  std::size_t imageCount{3U};
  int beamWindow{5};
  bool collectStatistics{false};
  // Independent target coordinates: explicit crossing predicates, no legacy
  // grid cursor or irregular first-depth compatibility rule.
  bool independentPoints{false};
  // RC pressure only: reflect each image normal once from the true normal,
  // instead of preserving BELLHOP's per-step whole-array sign alternation.
  bool fixedImageNormals{false};
};

struct CartesianCervenyStatistics {
  std::size_t rayAccumulations{};
  std::size_t validatedRayPoints{};
  std::size_t validatedWorkspaceValues{};
  std::size_t activeRayPoints{};
  std::size_t segmentCandidates{};
  std::size_t eligibleSegments{};
  std::size_t receiverRangeEvaluations{};
  std::size_t receiverDepthEvaluations{};
  std::size_t imageEvaluations{};
  std::size_t windowRejections{};
  std::size_t taperRejections{};
  std::size_t nonzeroImageContributions{};
  // Counter split: geometry-side counters count frequency-independent
  // traversal work on shared geometry; frequency-kernel counters count
  // per-frequency work executed on already-prepared geometry. The legacy
  // counters above keep their original meaning; in the frequency-major kernel
  // each counter coincides in count with its legacy counterpart.
  std::size_t geometrySegmentEvaluations{};
  std::size_t geometryRangeEvaluations{};
  std::size_t geometryDepthEvaluations{};
  std::size_t geometryImageGeometryEvaluations{};
  std::size_t frequencyRangeKernelEvaluations{};
  std::size_t frequencyImageKernelEvaluations{};
  double validationSeconds{};
  double precomputeSeconds{};
  double hotLoopSeconds{};
};

void accumulateCartesianCervenyStatistics(
    CartesianCervenyStatistics& total,
    const CartesianCervenyStatistics& value) noexcept;

struct CartesianCervenyDiagnosticRequest {
  std::size_t receiverRangeIndex{};
  std::size_t receiverDepthIndex{};
};

struct CartesianCervenyImageDiagnostic {
  CervenyImageKind kind{CervenyImageKind::True};
  double deltaDepth{};
  double polarity{};
  double windowMetric{};
  bool windowPassed{};
  double hermiteTaper{};
  std::complex<double> exponential{};
  std::complex<double> contribution{};
};

struct CartesianCervenyDiagnostic {
  bool evaluated{};
  std::size_t evaluationCount{};
  std::size_t receiverRangeIndex{};
  std::size_t receiverDepthIndex{};
  std::size_t leftPointIndex{};
  std::size_t rightPointIndex{};
  int kmahLeft{};
  int kmahFinal{};
  double interpolationWeight{};
  Vec2 interpolatedPosition;
  Vec2 interpolatedSlowness;
  double interpolatedSoundSpeed{};
  double rightAmplitude{};
  double rightPhase{};
  std::complex<double> epsilonLeft{};
  std::complex<double> pLeft{};
  std::complex<double> pRight{};
  std::complex<double> qLeft{};
  std::complex<double> qRight{};
  std::complex<double> qInterpolated{};
  std::complex<double> tauInterpolated{};
  std::complex<double> gammaLeft{};
  std::complex<double> gammaRight{};
  std::complex<double> gammaInterpolated{};
  std::complex<double> constantPrincipal{};
  std::complex<double> constantCorrected{};
  std::array<CartesianCervenyImageDiagnostic, 3> images{};
  std::complex<double> rawImageSum{};
  std::complex<double> finalContribution{};
  double intensityIncrement{};
};

[[nodiscard]] [[gnu::always_inline]] inline int updateCervenyKmahUnchecked(
    std::complex<double> qLeft, std::complex<double> qRight, int currentKmah,
    BeamWidthMode widthMode) noexcept {
  if (widthMode == BeamWidthMode::Wkb) {
    const double leftReal = qLeft.real();
    const double rightReal = qRight.real();
    if ((leftReal < 0.0 && rightReal >= 0.0) ||
        (leftReal > 0.0 && rightReal <= 0.0)) {
      return -currentKmah;
    }
    return currentKmah;
  }
  if (qRight.real() < 0.0) {
    const double leftImaginary = qLeft.imag();
    const double rightImaginary = qRight.imag();
    if ((leftImaginary < 0.0 && rightImaginary >= 0.0) ||
        (leftImaginary > 0.0 && rightImaginary <= 0.0)) {
      return -currentKmah;
    }
  }
  return currentKmah;
}

// Both helpers run once per ray segment (and the taper once per receiver image)
// in the Cerveny kernels, so they are defined here to inline.
[[nodiscard]] inline int updateCervenyKmah(
    std::complex<double> qLeft, std::complex<double> qRight, int currentKmah,
    BeamWidthMode widthMode = BeamWidthMode::MinimumWidth) {
  requireFiniteComplex(qLeft, "Cerveny branch-cut left q");
  requireFiniteComplex(qRight, "Cerveny branch-cut right q");
  if (currentKmah != -1 && currentKmah != 1) [[unlikely]] {
    throw ValidationError("Cerveny KMAH must be -1 or +1");
  }
  if (widthMode != BeamWidthMode::Wkb &&
      widthMode != BeamWidthMode::SpaceFilling &&
      widthMode != BeamWidthMode::MinimumWidth) [[unlikely]] {
    throw ValidationError("unknown Cerveny beam-width mode");
  }
  return updateCervenyKmahUnchecked(qLeft, qRight, currentKmah, widthMode);
}

[[nodiscard]] inline double cervenyHermiteTaperUnchecked(
    double offset, double fullValueRadius, double zeroValueRadius) noexcept {
  const double absoluteOffset = std::abs(offset);
  if (absoluteOffset <= fullValueRadius) {
    return 1.0;
  }
  if (absoluteOffset >= zeroValueRadius) {
    return 0.0;
  }
  const double coordinate =
      (absoluteOffset - fullValueRadius) / (zeroValueRadius - fullValueRadius);
  const double complement = 1.0 - coordinate;
  const double complementSquared = complement * complement;
  return (1.0 + 2.0 * coordinate) * complementSquared;
}

[[nodiscard]] inline double cervenyHermiteTaper(double offset, double fullValueRadius,
                                                double zeroValueRadius) {
  requireFinite(offset, "Hermite offset");
  requireFinite(fullValueRadius, "Hermite full-value radius");
  requireFinite(zeroValueRadius, "Hermite zero-value radius");
  if (fullValueRadius < 0.0 || zeroValueRadius <= fullValueRadius) [[unlikely]] {
    throw ValidationError("Hermite radii must satisfy 0 <= full < zero");
  }
  return cervenyHermiteTaperUnchecked(offset, fullValueRadius, zeroValueRadius);
}

struct CartesianCervenyGeometryPoint {
  double tangentRangeSquared{};
  double normalTerm{};
  double alongTerm{};
};

struct CartesianCervenyRayGeometry {
  std::size_t pointOffset{};
  std::vector<CartesianCervenyGeometryPoint> points;

  [[nodiscard]] bool covers(std::size_t begin, std::size_t end) const noexcept {
    return begin >= pointOffset && end <= pointOffset + points.size();
  }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return sizeof(*this) + points.capacity() * sizeof(CartesianCervenyGeometryPoint);
  }
};

struct CartesianCervenyPrepared {
  std::size_t sspSegmentIndex{};
  RayGeometryView::Points geometry;
  std::complex<double> epsilon;
  BeamWidthMode widthMode{BeamWidthMode::MinimumWidth};
  bool kmahOnly{false};
  std::vector<std::complex<double>> q;
  std::vector<std::complex<double>> gamma;
  std::vector<std::int8_t> kmah;

  [[nodiscard]] std::size_t preparedPointCount() const noexcept {
    return kmah.size();
  }
};

class CartesianCervenyInfluence {
 public:
  CartesianCervenyInfluence(
      Environment environment, ReceiverGrid receivers,
      CartesianCervenySettings settings = {},
      BeamWidthMode widthMode = BeamWidthMode::MinimumWidth,
      SourceGeometry sourceGeometry = SourceGeometry::Point);

  [[nodiscard]] std::optional<CartesianCervenyDiagnostic> accumulate(
      FrequencyWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      std::optional<CartesianCervenyDiagnosticRequest> diagnosticRequest =
          std::nullopt,
      CartesianCervenyStatistics* statistics = nullptr) const;

  [[nodiscard]] std::optional<CartesianCervenyDiagnostic> accumulateIntensity(
      IntensityWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      std::optional<CartesianCervenyDiagnosticRequest> diagnosticRequest =
          std::nullopt,
      CartesianCervenyStatistics* statistics = nullptr) const;

  static void computeRayGeometry(
      const GeometrySspEvaluator& soundSpeedProfile,
      const RayGeometryView& path, std::size_t pointBegin, std::size_t pointEnd,
      CartesianCervenyRayGeometry& geometry);

  [[nodiscard]] CartesianCervenyPrepared prepare(
      const RayGeometryView& path, std::complex<double> epsilon,
      std::size_t pointCount,
      const CartesianCervenyRayGeometry* rayGeometry = nullptr) const;

  // Resume only an exclusively owned preparation; published cache entries stay
  // immutable. The full original view keeps ownership and prefix identity.
  void resumePrepared(const RayGeometryView& path, std::complex<double> epsilon,
                      std::size_t pointCount, CartesianCervenyPrepared& prepared,
                      const CartesianCervenyRayGeometry* rayGeometry = nullptr) const;

  // Compact KMAH-only preparation (1 byte/point): omits q and gamma vectors so
  // filtered Batch gather computes gamma on demand only at candidate endpoints.
  [[nodiscard]] CartesianCervenyPrepared prepareKmah(
      const RayGeometryView& path, std::complex<double> epsilon,
      std::size_t pointCount) const;

  void resumePreparedKmah(const RayGeometryView& path, std::complex<double> epsilon,
                          std::size_t pointCount,
                          CartesianCervenyPrepared& prepared) const;

  void validatePreparedRay(const RayGeometryView& path,
                           const RayFrequencyState& frequencyState,
                           std::size_t frequencyPointOffset,
                           std::size_t activePrefixPointCount,
                           std::complex<double> epsilon,
                           const CartesianCervenyPrepared& prepared) const;

  // Independent-point accumulation for Batch gather: reuses one kernel across
  // all targets in a group, accepts windowed frequency states and kmahOnly
  // preparations with cross-frequency shared rayGeometry and optional
  // worker-local pointScratch memoization.
  void accumulatePreparedPoint(
      std::complex<double>* pressureCell, IntensityWorkspace* intensityWorkspace,
      double targetRange, double targetDepth, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::size_t frequencyPointOffset,
      std::size_t activePrefixPointCount, std::complex<double> epsilon,
      double ratio, double epsilonMagnitude, double angularFrequency,
      double radiusMax, const CartesianCervenyPrepared& prepared,
      const CartesianCervenyRayGeometry* rayGeometry,
      std::optional<std::span<const std::size_t>> candidateRightPointIndices,
      const IntensityContributionWeight* intensityWeight,
      CervenyPointScratch* pointScratch = nullptr) const;

  // Prepared data are immutable during accumulation; callers own the lifetime.
  [[nodiscard]] std::optional<CartesianCervenyDiagnostic> accumulatePrepared(
      FrequencyWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      const CartesianCervenyPrepared& prepared,
      std::optional<std::span<const std::size_t>> candidateRightPointIndices =
          std::nullopt) const;

  [[nodiscard]] std::optional<CartesianCervenyDiagnostic> accumulateIntensityPrepared(
      IntensityWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      const CartesianCervenyPrepared& prepared,
      std::optional<std::span<const std::size_t>> candidateRightPointIndices = std::nullopt,
      const IntensityContributionWeight* intensityWeight = nullptr) const;

 private:
  template <bool IntensityPayload, bool Binary32>
  void accumulatePreparedPointImpl(
      std::complex<double>* pressureCell, IntensityWorkspace* intensityWorkspace,
      double targetRange, double targetDepth, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::size_t frequencyPointOffset,
      std::size_t activePrefixPointCount, std::complex<double> epsilon,
      double ratio, double epsilonMagnitude, double angularFrequency,
      double radiusMax, const CartesianCervenyPrepared& prepared,
      const CartesianCervenyRayGeometry* rayGeometry,
      std::optional<std::span<const std::size_t>> candidateRightPointIndices,
      const IntensityContributionWeight* intensityWeight,
      CervenyPointScratch* pointScratch) const;
  [[nodiscard]] std::optional<CartesianCervenyDiagnostic> accumulatePreparedImpl(
      FrequencyWorkspace* pressureWorkspace, IntensityWorkspace* intensityWorkspace,
      const RayGeometryView& path, const RayFrequencyState& frequencyState,
      std::complex<double> epsilon, const CartesianCervenyPrepared& prepared,
      std::optional<std::span<const std::size_t>> candidateRightPointIndices,
      const IntensityContributionWeight* intensityWeight) const;
  friend class swift_ray::grid::SingleFrequencySolver;
  friend class swift_ray::grid::ReuseRangeParallelSolver;
  // Unified-executor adapter: its accumulateFused hook forwards to the private
  // fused kernel entry below.
  friend struct swift_ray::grid::CartesianCervenyFusedAdapter;

  [[nodiscard]] std::optional<CartesianCervenyDiagnostic>
  accumulatePrevalidated(
      FrequencyWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      CartesianCervenyStatistics* statistics = nullptr) const;

  [[nodiscard]] std::optional<CartesianCervenyDiagnostic>
  accumulateIntensityPrevalidated(
      IntensityWorkspace& workspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      CartesianCervenyStatistics* statistics = nullptr) const;

  // Fused kernel: one ray, all frequencies. Reuses the constructor validation
  // of the per-frequency path; per-frequency prevalidated checks run at entry;
  // shared segment/range/image geometry is computed once per ray and consumed
  // by every frequency.
  [[nodiscard]] bool accumulateFusedPrevalidated(
      FusedPressureWorkspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::span<const std::complex<double>> epsilons, std::size_t rangeBegin,
      std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics = nullptr,
      CartesianCervenyFusedScratch* scratch = nullptr) const;

  void prepareFusedRay(
      std::span<const double> frequencies, const RayGeometryView& path,
      std::span<const RayFrequencyState> states, std::span<const std::complex<double>> epsilons,
      const FusedCervenyEpsilonInputs& epsilonInputs,
      CartesianCervenyFusedPreparation& result,
      std::vector<CartesianCervenyFusedGeometryPoint>& geometry,
      bool rayInputsPrevalidated = false) const;

  static void attachSharedFusedPreparation(CartesianCervenyFusedScratch& scratch,
      const FusedCervenyEpsilonInputs& epsilonInputs,
      const CartesianCervenyFusedPreparation* prepared);

  static void setFusedRayPrevalidated(CartesianCervenyFusedScratch& scratch,
                                      bool prevalidated) noexcept;

  void validateFusedRay(std::span<const double> frequencies,
                        const RayGeometryView& path, std::span<const RayFrequencyState> states,
                        std::span<const std::complex<double>> epsilons) const;

  void validateFusedProjectedRay(
      std::span<const double> frequencies, const RayGeometryView& path,
      std::span<const RayFrequencyState> states,
      std::span<const std::complex<double>> epsilons) const;

  void populateFusedRay(std::span<const double> frequencies, const RayGeometryView& path,
                        std::span<const RayFrequencyState> states,
                        std::span<const std::complex<double>> epsilons,
                        CartesianCervenyFusedPreparation& result,
                        std::vector<CartesianCervenyFusedGeometryPoint>& geometry) const;

  template <bool IntensityPayload, bool CollectStatistics, std::size_t ImageCount,
            typename Workspace>
  [[nodiscard]] bool accumulateFusedImpl(
      Workspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::span<const std::complex<double>> epsilons, std::size_t rangeBegin,
      std::size_t rangeEnd, CartesianCervenyStatistics* statistics,
      CartesianCervenyFusedScratch* scratch) const;

  // Fused intensity variant: identical traversal, union active prefix,
  // per-frequency masks, and encounter order as accumulateFusedPrevalidated;
  // the payload store forms the coherent image sum per frequency lane and then
  // adds ABS(contribution)^2 (abs-then-multiply; std::norm is forbidden) into
  // the real lane, matching the per-frequency intensity branch.
  [[nodiscard]] bool accumulateFusedIntensityPrevalidated(
      FusedIntensityWorkspace& workspace, std::span<const double> frequencies,
      const RayGeometryView& path, std::span<const RayFrequencyState> frequencyStates,
      std::span<const std::complex<double>> epsilons, std::size_t rangeBegin,
      std::size_t rangeEnd,
      CartesianCervenyStatistics* statistics = nullptr,
      CartesianCervenyFusedScratch* scratch = nullptr) const;

  template <bool CollectStatistics>
  [[nodiscard]] std::optional<CartesianCervenyDiagnostic>
  accumulateWithImageCount(
      FrequencyWorkspace* pressureWorkspace,
      IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      std::optional<CartesianCervenyDiagnosticRequest> diagnosticRequest,
      CartesianCervenyStatistics* statistics,
      const CartesianCervenyPrepared* prepared = nullptr,
      std::optional<std::span<const std::size_t>> candidateRightPointIndices =
          std::nullopt,
      const IntensityContributionWeight* intensityWeight = nullptr) const;

  template <bool CollectStatistics, std::size_t ImageCount>
  [[nodiscard]] std::optional<CartesianCervenyDiagnostic> accumulateImpl(
      FrequencyWorkspace* pressureWorkspace,
      IntensityWorkspace* intensityWorkspace, const RayGeometryView& path,
      const RayFrequencyState& frequencyState, std::complex<double> epsilon,
      std::optional<CartesianCervenyDiagnosticRequest> diagnosticRequest,
      CartesianCervenyStatistics* statistics,
      const CartesianCervenyPrepared* prepared = nullptr,
      std::optional<std::span<const std::size_t>> candidateRightPointIndices =
          std::nullopt,
      const IntensityContributionWeight* intensityWeight = nullptr) const;

  Environment environment_;
  ReceiverGrid receivers_;
  CartesianCervenySettings settings_;
  BeamWidthMode widthMode_;
  SourceGeometry sourceGeometry_{SourceGeometry::Point};
  // Only the fused range adapter installs this identity, from the immutable
  // simulation profile copied into the kernel's geometry evaluator.
  const SoundSpeedProfile* fusedProfileIdentity_{};
  GeometrySspEvaluator soundSpeedProfile_;
  double receiverRangeDelta_{};
};

}  // namespace swift_ray::core
