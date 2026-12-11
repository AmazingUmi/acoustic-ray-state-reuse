#pragma once

#include <complex>
#include <cstddef>
#include <iosfwd>
#include <variant>
#include <vector>

#include "swift_ray/io/environment_parser.hpp"
#include "swift_ray/grid/single_frequency_solver.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;
using namespace swift_ray::core;

enum class ForwardTlQuantity {
  ComplexPressure,
  VerticalDerivative,
  HorizontalDerivative,
  LegacySelectorPressure,
  Intensity,
  VerticalDerivativeIntensity,
  HorizontalDerivativeIntensity,
  LegacySelectorIntensity,
};

struct ForwardTlPressureValues {
  std::vector<std::complex<double>> values;
};

struct ForwardTlDerivativeValues {
  std::vector<std::complex<double>> values;
};

struct ForwardTlIntensityValues {
  // Squared magnitude of the solver's normalized I/S amplitude, with no
  // acoustic impedance conversion. This is not physical W/m^2.
  std::vector<double> values;
};

// One real source and one frequency. Values follow range-major, then
// depth-major order for both rectilinear and paired irregular receivers.
struct ForwardTlBlock {
  std::size_t sourceIndex{};
  double sourceDepthMeters{};
  double sourceAmplitude{};
  std::size_t frequencyIndex{};
  double frequencyHz{};
  ForwardTlQuantity quantity{ForwardTlQuantity::ComplexPressure};
  std::variant<ForwardTlPressureValues, ForwardTlDerivativeValues,
               ForwardTlIntensityValues> field{};
  std::size_t rayCount{};
  std::size_t rayPointCount{};
};

// Blocks are source-major then frequency-major in the original SimulationCase
// order. One frozen ray fan is traced for each source and reused across its
// frequencies. No reciprocal source/receiver remapping is performed.
struct ForwardTlResult {
  swift_ray::core::ReceiverGrid receivers;
  swift_ray::core::SimulationRunMode runMode;
  swift_ray::core::FieldComponent selector;
  swift_ray::core::BeamFamily beamFamily;
  swift_ray::core::CervenyCoordinateSystem coordinates;
  swift_ray::core::SourceGeometry sourceGeometry;
  std::size_t sourceTraceCount{};
  std::vector<ForwardTlBlock> blocks{};
};

class ForwardTlPipeline {
 public:
  [[nodiscard]] static ForwardTlResult run(
      const swift_ray::io::ParsedEnvironment& parsed,
      swift_ray::core::RayFanTraceSettings traceSettings = {});

  [[nodiscard]] static ForwardTlResult run(
      const swift_ray::core::SimulationCase& simulation,
      double epsilonMultiplier, double loopRangeMeters,
      swift_ray::core::CartesianCervenySettings influenceSettings = {},
      swift_ray::core::RayFanTraceSettings traceSettings = {});

  // Bounded adapter: one source/frequency workspace, no full result required.
  [[nodiscard]] static ForwardTlBlock materializeBlock(
      const swift_ray::core::SimulationCase& simulation, std::size_t sourceIndex,
      std::size_t frequencyIndex, const swift_ray::core::FrequencyWorkspace& workspace);
};

}  // namespace swift_ray::grid
