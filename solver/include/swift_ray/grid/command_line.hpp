#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "swift_ray/core/model/launch_fan_planner.hpp"
#include "swift_ray/io/run_configuration.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;

// Two-layer execution model: the execution layer selects nonreuse vs reuse;
// the reuse layer selects how reuse work is scheduled (serial, split across
// frequency tasks, or split across receiver-range blocks).
enum class ExecutionMode {
  NonReuse,
  Reuse,
};

enum class ReuseParallelism {
  Serial,
  Frequency,
  Range,
};

enum class OutputFormat {
  Origin,
  Hdf5,
};

struct CommandLineOptions {
  bool showHelp{};
  bool showAdvancedHelp{};
  bool showVersion{};
  std::string fileRoot;
  std::vector<OutputFormat> outputFormats{OutputFormat::Hdf5};
  std::optional<std::string> outputPath;
  bool canonicalWkbSourcePhase{};
  LaunchAngleArithmetic launchAngleArithmetic{
      LaunchAngleArithmetic::ReferenceDegreeSubtab};
  LaunchAngleCountPolicy launchAngleCountPolicy{LaunchAngleCountPolicy::RespectInput};
  std::optional<std::vector<double>> frequencyOverrideHz;
  std::optional<std::size_t> beamCount;
  ExecutionMode executionMode{ExecutionMode::NonReuse};
  bool executionModeSpecified{};
  ReuseParallelism reuseParallelism{ReuseParallelism::Serial};
  bool reuseParallelismSpecified{};
  bool binary32Accumulation{true};
  bool verifyCache{};
  bool profileInfluence{};
  bool profileFrequencyTasks{};
  std::size_t workerCount{1U};
  std::size_t traceWorkerCount{1U};
  bool traceWorkerCountSpecified{};
  std::size_t reuseWorkerCount{1U};
  bool reuseWorkerCountSpecified{};
  std::size_t outputQueueCapacity{2U};
  bool outputQueueCapacitySpecified{};
  std::size_t rangeProjectionBudgetBytes{4294967296ULL};
  bool rangeProjectionBudgetBytesSpecified{};
  std::vector<std::filesystem::path> configurationInputs;
  std::map<std::string, std::string> configurationMetadata;
};

[[nodiscard]] CommandLineOptions parseCommandLine(
    std::span<const std::string_view> arguments);
[[nodiscard]] CommandLineOptions makeCommandLineOptions(
    const swift_ray::io::ResolvedRunConfiguration& configuration);

}  // namespace swift_ray::grid
