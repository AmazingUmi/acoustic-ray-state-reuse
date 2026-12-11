#pragma once

#include <filesystem>
#include <functional>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

#include "swift_ray/core/field/cartesian_cerveny_influence.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
#include "swift_ray/io/run_configuration.hpp"

namespace swift_ray::io {
using namespace swift_ray::core;

struct CartesianCervenyInput {
  double epsilonMultiplier{};
  double loopRange{};
  CartesianCervenySettings influence;
};

struct ParsedEnvironment {
  std::string title;
  SimulationCase simulationCase;
  CartesianCervenyInput beam;
  // Original physical trace condition, retained when the selected influence
  // family has no Cerveny beam-width settings. Absent for hand-built cases.
  std::optional<BoundaryCurvatureMode> traceCurvatureMode;
};

// Applied after reading the original .env record grammar, before support checks
// and launch-fan planning. Frequencies retain the separate parser argument.
struct EnvironmentAcousticOverrides {
  std::optional<SimulationRunMode> runMode;
  std::optional<BeamFamily> beamFamily;
  std::optional<CervenyCoordinateSystem> coordinates;
  std::optional<BeamWidthMode> widthMode;
  std::optional<double> sourceAmplitude;
  std::optional<ConfigurationFrequencyBand> frequencyBand;
  std::optional<WkbSourcePhase> wkbSourcePhase;
  std::optional<RcImageNormals> rcImageNormals;
};
[[nodiscard]] EnvironmentAcousticOverrides environmentAcousticOverrides(
    const ResolvedRunConfiguration& configuration);

// Consumer scope checks can inspect the input grid before fan allocation.
using EnvironmentPreFanValidation =
    std::function<void(const ReceiverGrid&, BeamFamily, CervenyCoordinateSystem)>;

// Product support checks use parsed input facts before launch-angle allocation.
// Referenced facts are valid only for the synchronous validation callback.
struct EnvironmentProductPreFanContext {
  SimulationRunMode runMode;
  std::size_t frequencyCount;
  std::size_t sourceCount;
  BeamFamily beamFamily;
  CervenyCoordinateSystem cervenyCoordinateSystem;
  const ReceiverGrid& receivers;
  FieldComponent fieldComponent;
  SourceGeometry sourceGeometry;
  bool directionalSource;
  BeamWidthMode beamWidthMode;
  const std::vector<double>& frequenciesHz;
  const Environment& environment;
  std::span<const double> sourceDepthsMeters;
};
using EnvironmentProductPreFanValidation =
    std::function<void(const EnvironmentProductPreFanContext&)>;

class EnvironmentParser {
 public:
  [[nodiscard]] static ParsedEnvironment parse(
      std::istream& input, std::string sourceName = "<stream>",
      std::optional<std::vector<double>> frequencyOverrideHz = std::nullopt,
      LaunchAngleCountPolicy countPolicy = LaunchAngleCountPolicy::RespectInput,
      LaunchAngleArithmetic arithmetic = LaunchAngleArithmetic::ReferenceDegreeSubtab,
      std::optional<std::size_t> launchCountOverride = std::nullopt,
      EnvironmentPreFanValidation preFanValidation = {},
      SimulationValidationScope validationScope = SimulationValidationScope::Grid,
      EnvironmentProductPreFanValidation productPreFanValidation = {},
      EnvironmentAcousticOverrides acousticOverrides = {});

  [[nodiscard]] static ParsedEnvironment parseFile(
      const std::filesystem::path& path,
      std::optional<std::vector<double>> frequencyOverrideHz = std::nullopt,
      LaunchAngleCountPolicy countPolicy = LaunchAngleCountPolicy::RespectInput,
      LaunchAngleArithmetic arithmetic = LaunchAngleArithmetic::ReferenceDegreeSubtab,
      std::optional<std::size_t> launchCountOverride = std::nullopt,
      EnvironmentPreFanValidation preFanValidation = {},
      SimulationValidationScope validationScope = SimulationValidationScope::Grid,
      EnvironmentProductPreFanValidation productPreFanValidation = {},
      EnvironmentAcousticOverrides acousticOverrides = {});

  // Inspect input facts without planning or allocating a launch fan. Consumers
  // can resolve source-dependent windows before the final parse and grid check.
  static void preflightFile(
      const std::filesystem::path& path,
      std::optional<std::vector<double>> frequencyOverrideHz = std::nullopt,
      LaunchAngleCountPolicy countPolicy = LaunchAngleCountPolicy::RespectInput,
      LaunchAngleArithmetic arithmetic = LaunchAngleArithmetic::ReferenceDegreeSubtab,
      std::optional<std::size_t> launchCountOverride = std::nullopt,
      EnvironmentPreFanValidation preFanValidation = {},
      SimulationValidationScope validationScope = SimulationValidationScope::Grid,
      EnvironmentProductPreFanValidation productPreFanValidation = {},
      EnvironmentAcousticOverrides acousticOverrides = {});
};

}  // namespace swift_ray::io
