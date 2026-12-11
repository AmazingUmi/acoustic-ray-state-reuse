#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace swift_ray::io {

enum class RunConfigurationProgram { Grid, Batch, Timeseries };
enum class ConfigurationQuery { Run, Help, HelpAll, Version };
enum class AcousticBeamMode { Hat, Gaussian, HatRC, CCM, CCF, CCW, RCM, RCF, RCW };
enum class WkbSourcePhase { Legacy, Canonical };
enum class RcImageNormals { Legacy, Fixed };
enum class SourceType { Tone, Csv, Wav };
enum class ProductOutputFormat { Hdf5, Origin, Csv, Wav };
enum class ComputationExecutionMode { Nonreuse, Reuse };
enum class ComputationReuseParallelism { Serial, Frequency, Range };
enum class ComputationGatherMode { Filtered, FullScan };
enum class ComputationProjectionMode { Prefix, Sparse };
enum class ComputationAccumulation { Binary32, Binary64 };

struct AutomaticBeamCount {
  bool operator==(const AutomaticBeamCount&) const = default;
};
// Omitted (env N), explicit auto, or a positive explicit count.
using BeamCount = std::variant<std::monostate, AutomaticBeamCount, std::size_t>;

struct ConfigurationTargetPoint {
  double range{};
  double depth{};
  double time{};
};
struct ConfigurationFrequencyBand {
  double minimumHz{};
  double maximumHz{};
};

struct RunInputs {
  std::filesystem::path env;
  std::optional<std::vector<double>> arrayDepths;
  std::optional<std::filesystem::path> arrayFile;
  std::optional<ConfigurationTargetPoint> targetPoint;
  std::optional<std::filesystem::path> targetTrajectory;
};
struct RunAcoustic {
  std::optional<std::vector<double>> frequenciesHz;
  std::optional<AcousticBeamMode> beamMode;
  std::optional<char> mode;
  std::optional<ConfigurationFrequencyBand> frequencyBand;
  std::optional<WkbSourcePhase> wkbSourcePhase;
  std::optional<RcImageNormals> rcImageNormals;
};
struct RunSource {
  std::optional<SourceType> type;
  std::optional<std::filesystem::path> file;
  std::optional<double> frequencyHz;
  std::optional<double> amplitude;
  std::optional<double> sampleRateHz;
  std::optional<double> startTimeS;
  std::optional<double> durationS;
  std::optional<double> pulseWidthS;
  std::optional<double> targetFmaxHz;
  std::optional<double> sliceDurationS;
  std::optional<std::size_t> sliceMaxTones;
  std::optional<double> sliceMinMagnitudeFrac;
  std::optional<double> sliceWindowAlpha;
};
struct RunProducts {
  std::optional<std::filesystem::path> output;
  std::vector<ProductOutputFormat> outputFormats{ProductOutputFormat::Hdf5};
  std::optional<std::filesystem::path> batchOutput;
};
struct RunComputation {
  std::optional<std::size_t> workers;
  std::optional<std::size_t> traceWorkers;
  std::optional<std::size_t> gatherWorkers;
  std::optional<std::size_t> reuseWorkers;
  BeamCount beamCount{};
  std::optional<ComputationExecutionMode> executionMode;
  std::optional<ComputationReuseParallelism> reuseParallelism;
  std::optional<ComputationAccumulation> accumulation;
  bool verifyCache{};
  bool profileInfluence{};
  bool profileFrequencyTasks{};
  bool profileCacheLocks{};
  std::optional<std::size_t> outputQueueCapacity;
  std::optional<std::size_t> rangeProjectionBudgetBytes;
  std::optional<ComputationGatherMode> gatherMode;
  std::optional<ComputationProjectionMode> projectionMode;
  std::optional<std::size_t> projectionCheckpointStride;
  std::optional<std::size_t> prefixCacheBytes;
  std::optional<std::size_t> targetBatchSize;
  std::optional<double> snapshotMaxStepS;
  std::optional<double> responseWindowS;
  std::optional<double> responseFmaxHz;
};

struct ConfigurationSource {
  std::filesystem::path path;
  std::string text;
  std::string sha256;
};

// Owns all values. Absent optionals retain application/data-reader defaults.
struct ResolvedRunConfiguration {
  RunConfigurationProgram program{RunConfigurationProgram::Grid};
  ConfigurationQuery query{ConfigurationQuery::Run};
  RunInputs inputs;
  RunAcoustic acoustic;
  RunSource source;
  RunProducts products;
  RunComputation computation;
  std::vector<std::string> rawArguments;  // Actual CLI; excludes argv[0].
  std::vector<ConfigurationSource> sources;
  std::vector<std::filesystem::path> protectedInputs;
  std::map<std::string, std::string> provenance;
};

struct ConfigurationOption {
  std::string_view name;
  std::string_view valueSyntax;  // Empty for a flag/query.
  std::string_view description;
};
struct ConfigurationKey {
  std::string_view section;
  std::string_view name;
  std::string_view valueSyntax;
  std::string_view description;
};

// Program-filtered copies of the registries used by strict parsing.
[[nodiscard]] std::vector<ConfigurationOption> runConfigurationOptions(RunConfigurationProgram program);
[[nodiscard]] std::vector<ConfigurationKey> runConfigurationKeys(RunConfigurationProgram program);
[[nodiscard]] std::string runConfigurationHelp(RunConfigurationProgram program, bool all = false);
[[nodiscard]] std::string runConfigurationVersion(RunConfigurationProgram program);
[[nodiscard]] std::string_view acousticBeamModeName(AcousticBeamMode mode);

[[nodiscard]] ResolvedRunConfiguration resolveRunConfiguration(
    std::span<const std::string_view> arguments,
    RunConfigurationProgram program = RunConfigurationProgram::Grid);
[[nodiscard]] ResolvedRunConfiguration resolveRunConfiguration(
    int argc, char* const argv[],
    RunConfigurationProgram program = RunConfigurationProgram::Grid);

}  // namespace swift_ray::io
