#include "swift_ray/grid/forward_tl_pipeline.hpp"

#include "forward_product_values.hpp"

#include <cmath>
#include <complex>
#include <cstddef>
#include <iomanip>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "swift_ray/core/field/beam_epsilon.hpp"
#include "swift_ray/core/model/sound_speed_evaluator.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;
using namespace swift_ray::core;
namespace {

using swift_ray::core::BeamFamily;
using swift_ray::core::CervenyCoordinateSystem;
using swift_ray::core::FieldComponent;
using swift_ray::core::SimulationRunMode;

void validateBeforeTrace(const swift_ray::core::SimulationCase& simulation,
                         double epsilonMultiplier, double loopRangeMeters,
                         const swift_ray::core::CartesianCervenySettings& settings,
                         swift_ray::core::RayFanTraceSettings traceSettings) {
  if (!swift_ray::core::isTransmissionLossMode(simulation.runMode()))
    throw std::invalid_argument("forward TL requires C/I/S run mode; R/E/ARR are excluded");
  if (!std::isfinite(epsilonMultiplier) || epsilonMultiplier <= 0.0 ||
      !std::isfinite(loopRangeMeters) || traceSettings.workerCount == 0U)
    throw std::invalid_argument("forward TL beam and trace settings must be finite and valid");
  if (settings.independentPoints)
    throw std::invalid_argument("forward TL requires the complete receiver grid");
  if (simulation.beamFamily() == BeamFamily::CervenyGaussian) {
    if (settings.imageCount < 1U || settings.imageCount > 3U ||
        settings.beamWindow <= 0 ||
        (simulation.beamWidthMode() == swift_ray::core::BeamWidthMode::MinimumWidth &&
         loopRangeMeters <= 0.0) ||
        (settings.fixedImageNormals &&
         (simulation.cervenyCoordinateSystem() != CervenyCoordinateSystem::RayCentered ||
          simulation.fieldComponent() != FieldComponent::Pressure)))
      throw std::invalid_argument("invalid forward TL Cerveny settings");
  }
  // The source fan, frequencies, and SSP are frozen by SimulationCase. Check
  // every source/frequency/launch-angle combination before tracing any ray:
  // source amplitude and directional gain can each be finite but overflow
  // when multiplied; S Lloyd gain and Cerveny epsilon can likewise fail.
  const swift_ray::core::GeometrySspEvaluator ssp(
      simulation.environment().soundSpeedProfile());
  for (const auto& source : simulation.sources()) {
    const auto sample = ssp.evaluate(
        swift_ray::core::Vec2{.range = 0.0, .depth = source.depth}, 0U);
    for (const double frequency : simulation.frequencies().values()) {
      for (const double angle : simulation.launchFanPlan().launchAngles) {
        const double directionalGain =
            simulation.sourceBeamPattern().amplitudeForLaunchAngle(angle);
        const double baseAmplitude = source.amplitude * directionalGain;
        if (!std::isfinite(baseAmplitude) || baseAmplitude < 0.0)
          throw std::invalid_argument("forward TL source pattern amplitude overflows");
        const double projectedAmplitude =
            swift_ray::core::usesLloydMirror(simulation.runMode())
                ? swift_ray::core::semiCoherentProjectedSourceAmplitude(
                      baseAmplitude, frequency, sample.soundSpeed,
                      source.depth, angle)
                : baseAmplitude;
        if (!std::isfinite(projectedAmplitude) || projectedAmplitude < 0.0)
          throw std::invalid_argument("forward TL projected source amplitude is invalid");
        if (simulation.beamFamily() == BeamFamily::CervenyGaussian)
          static_cast<void>(swift_ray::core::pickBeamEpsilon(
              simulation.beamWidthMode(), frequency, sample.soundSpeed,
              sample.soundSpeedGradient.depth, angle,
              simulation.launchFanPlan().launchAngleStep,
              loopRangeMeters, epsilonMultiplier));
      }
    }
  }
}

}  // namespace

ForwardTlQuantity detail::forwardTlQuantity(const swift_ray::core::SimulationCase& simulation) {
  const bool coherent = simulation.runMode() == SimulationRunMode::Coherent;
  const auto component = simulation.fieldComponent();
  if (component == FieldComponent::Pressure)
    return coherent ? ForwardTlQuantity::ComplexPressure
                    : ForwardTlQuantity::Intensity;
  if (simulation.cervenyCoordinateSystem() == CervenyCoordinateSystem::Cartesian)
    return coherent ? ForwardTlQuantity::LegacySelectorPressure
                    : ForwardTlQuantity::LegacySelectorIntensity;
  if (component == FieldComponent::Vertical)
    return coherent ? ForwardTlQuantity::VerticalDerivative
                    : ForwardTlQuantity::VerticalDerivativeIntensity;
  return coherent ? ForwardTlQuantity::HorizontalDerivative
                  : ForwardTlQuantity::HorizontalDerivativeIntensity;
}

bool detail::isForwardTlIntensity(ForwardTlQuantity quantity) {
  return quantity == ForwardTlQuantity::Intensity ||
         quantity == ForwardTlQuantity::VerticalDerivativeIntensity ||
         quantity == ForwardTlQuantity::HorizontalDerivativeIntensity ||
         quantity == ForwardTlQuantity::LegacySelectorIntensity;
}

double detail::forwardTlIntensity(std::complex<double> amplitude) {
  if (!std::isfinite(amplitude.real()) || amplitude.imag() != 0.0)
    throw std::domain_error("forward TL intensity adapter received a complex or nonfinite amplitude");
  // Recover scalar intensity from the already normalized legacy sqrt(power)
  // representation, including its intermediate binary32 rounding.
  const double intensity = std::norm(amplitude);
  if (!std::isfinite(intensity))
    throw std::domain_error("forward TL normalized intensity is nonfinite");
  return intensity;
}

ForwardTlBlock ForwardTlPipeline::materializeBlock(const swift_ray::core::SimulationCase& simulation,
                                std::size_t sourceIndex,
                                std::size_t frequencyIndex,
                                const swift_ray::core::FrequencyWorkspace& workspace) {
  const auto& source = simulation.sources().at(sourceIndex);
  const double frequencyHz = simulation.frequencies().values().at(frequencyIndex);
  const ForwardTlQuantity quantity = detail::forwardTlQuantity(simulation);
  ForwardTlBlock block{
      .sourceIndex = sourceIndex,
      .sourceDepthMeters = source.depth,
      .sourceAmplitude = source.amplitude,
      .frequencyIndex = frequencyIndex,
      .frequencyHz = frequencyHz,
      .quantity = quantity,
  };
  const auto& grid = simulation.receivers();
  const std::size_t count = grid.rangeCount() * grid.receiversPerRange();
  if (detail::isForwardTlIntensity(quantity)) {
    ForwardTlIntensityValues values;
    values.values.reserve(count);
    for (std::size_t rangeIndex = 0U; rangeIndex < grid.rangeCount(); ++rangeIndex) {
      for (std::size_t depthIndex = 0U; depthIndex < grid.receiversPerRange(); ++depthIndex) {
        values.values.push_back(detail::forwardTlIntensity(
            workspace.at(depthIndex, rangeIndex)));
      }
    }
    block.field = std::move(values);
  } else {
    std::vector<std::complex<double>> values;
    values.reserve(count);
    for (std::size_t rangeIndex = 0U; rangeIndex < grid.rangeCount(); ++rangeIndex)
      for (std::size_t depthIndex = 0U; depthIndex < grid.receiversPerRange(); ++depthIndex)
        values.push_back(workspace.at(depthIndex, rangeIndex));
    if (quantity == ForwardTlQuantity::VerticalDerivative ||
        quantity == ForwardTlQuantity::HorizontalDerivative)
      block.field = ForwardTlDerivativeValues{std::move(values)};
    else
      block.field = ForwardTlPressureValues{std::move(values)};
  }
  return block;
}

ForwardTlResult ForwardTlPipeline::run(
    const swift_ray::io::ParsedEnvironment& parsed,
    swift_ray::core::RayFanTraceSettings traceSettings) {
  return run(parsed.simulationCase, parsed.beam.epsilonMultiplier,
             parsed.beam.loopRange, parsed.beam.influence, traceSettings);
}

ForwardTlResult ForwardTlPipeline::run(
    const swift_ray::core::SimulationCase& simulation,
    double epsilonMultiplier, double loopRangeMeters,
    swift_ray::core::CartesianCervenySettings influenceSettings,
    swift_ray::core::RayFanTraceSettings traceSettings) {
  validateBeforeTrace(simulation, epsilonMultiplier, loopRangeMeters,
                      influenceSettings, traceSettings);
  ForwardTlResult result{
      .receivers = simulation.receivers(),
      .runMode = simulation.runMode(),
      .selector = simulation.fieldComponent(),
      .beamFamily = simulation.beamFamily(),
      .coordinates = simulation.cervenyCoordinateSystem(),
      .sourceGeometry = simulation.sourceGeometry(),
  };
  result.blocks.reserve(simulation.sourceCount() * simulation.frequencies().size());
  for (std::size_t sourceIndex = 0U; sourceIndex < simulation.sourceCount(); ++sourceIndex) {
    const auto traced = swift_ray::core::RayFanTracer::traceSourceFan(
        simulation, sourceIndex, traceSettings,
        swift_ray::core::RayFanTraceProduct::TransmissionLoss);
    ++result.sourceTraceCount;
    for (std::size_t frequencyIndex = 0U;
         frequencyIndex < simulation.frequencies().size(); ++frequencyIndex) {
      const double frequencyHz = simulation.frequencies().values()[frequencyIndex];
      const auto solved = swift_ray::grid::SingleFrequencySolver::solveFrequencyFromSourceCache(
          simulation, frequencyHz, traced.cache, sourceIndex,
          epsilonMultiplier, loopRangeMeters, influenceSettings);
      auto block = materializeBlock(simulation, sourceIndex,frequencyIndex,solved.workspace);
      block.rayCount = solved.rayCount;
      block.rayPointCount = solved.totalRayPointCount;
      result.blocks.push_back(std::move(block));
    }
  }
  return result;
}

}  // namespace swift_ray::grid
