#include "swift_ray/grid/command_line.hpp"

#include <variant>

#include "swift_ray/core/error.hpp"

namespace swift_ray::grid {

CommandLineOptions makeCommandLineOptions(
    const swift_ray::io::ResolvedRunConfiguration& configuration) {
  using namespace swift_ray::io;
  CommandLineOptions options;
  options.showHelp = configuration.query == ConfigurationQuery::Help ||
                     configuration.query == ConfigurationQuery::HelpAll;
  options.showAdvancedHelp = configuration.query == ConfigurationQuery::HelpAll;
  options.showVersion = configuration.query == ConfigurationQuery::Version;
  if (configuration.query != ConfigurationQuery::Run) return options;

  const auto& computation = configuration.computation;
  const auto& products = configuration.products;
  const auto environment = configuration.inputs.env.string();
  options.fileRoot = environment.substr(0U, environment.size() - 4U);
  options.outputFormats.clear();
  for (const auto format : products.outputFormats) {
    if (format == ProductOutputFormat::Hdf5) options.outputFormats.push_back(OutputFormat::Hdf5);
    else if (format == ProductOutputFormat::Origin) options.outputFormats.push_back(OutputFormat::Origin);
    else throw core::ValidationError("Grid output formats are hdf5 and origin");
  }
  options.outputPath = products.output->string();
  options.canonicalWkbSourcePhase = configuration.acoustic.wkbSourcePhase == WkbSourcePhase::Canonical;
  options.frequencyOverrideHz = configuration.acoustic.frequenciesHz;
  if (const auto* count = std::get_if<std::size_t>(&computation.beamCount))
    options.beamCount = *count;
  options.launchAngleArithmetic = LaunchAngleArithmetic::ReferenceDegreeSubtab;
  options.launchAngleCountPolicy = std::holds_alternative<AutomaticBeamCount>(computation.beamCount)
                                      ? LaunchAngleCountPolicy::Automatic
                                      : LaunchAngleCountPolicy::RespectInput;
  options.executionMode = computation.executionMode == ComputationExecutionMode::Reuse
                              ? ExecutionMode::Reuse : ExecutionMode::NonReuse;
  options.executionModeSpecified = computation.executionMode.has_value();
  switch (computation.reuseParallelism.value_or(ComputationReuseParallelism::Serial)) {
    case ComputationReuseParallelism::Serial: options.reuseParallelism = ReuseParallelism::Serial; break;
    case ComputationReuseParallelism::Frequency: options.reuseParallelism = ReuseParallelism::Frequency; break;
    case ComputationReuseParallelism::Range: options.reuseParallelism = ReuseParallelism::Range; break;
  }
  options.reuseParallelismSpecified = computation.reuseParallelism.has_value();
  options.binary32Accumulation = computation.accumulation.value_or(ComputationAccumulation::Binary32) == ComputationAccumulation::Binary32;
  options.verifyCache = computation.verifyCache;
  options.profileInfluence = computation.profileInfluence;
  options.profileFrequencyTasks = computation.profileFrequencyTasks;
  options.workerCount = computation.workers.value_or(1U);
  options.traceWorkerCount = computation.traceWorkers.value_or(options.workerCount);
  if (options.traceWorkerCount == 0U) options.traceWorkerCount = options.workerCount;
  options.traceWorkerCountSpecified = computation.traceWorkers.has_value();
  options.reuseWorkerCount = computation.reuseWorkers.value_or(options.workerCount);
  options.reuseWorkerCountSpecified = computation.reuseWorkers.has_value();
  options.outputQueueCapacity = computation.outputQueueCapacity.value_or(2U);
  options.outputQueueCapacitySpecified = computation.outputQueueCapacity.has_value();
  options.rangeProjectionBudgetBytes = computation.rangeProjectionBudgetBytes.value_or(4294967296ULL);
  options.rangeProjectionBudgetBytesSpecified = computation.rangeProjectionBudgetBytes.has_value();
  for (const auto& source : configuration.sources)
    options.configurationInputs.push_back(source.path);
  options.configurationMetadata = configuration.provenance;
  options.configurationMetadata["requested_workers"] = std::to_string(options.workerCount);
  options.configurationMetadata["wkb_source_phase"] = options.canonicalWkbSourcePhase ? "canonical" : "legacy";
  options.configurationMetadata["rc_image_normals"] = configuration.acoustic.rcImageNormals == RcImageNormals::Fixed ? "fixed" : "legacy";

  return options;
}

CommandLineOptions parseCommandLine(std::span<const std::string_view> arguments) {
  return makeCommandLineOptions(swift_ray::io::resolveRunConfiguration(
      arguments, swift_ray::io::RunConfigurationProgram::Grid));
}

}  // namespace swift_ray::grid
