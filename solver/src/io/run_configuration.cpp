#include "swift_ray/io/run_configuration.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <system_error>

#include "swift_ray/core/error.hpp"
#include "swift_ray/io/file_digest.hpp"
#include "swift_ray/io/product_output_path.hpp"

namespace swift_ray::io {
namespace {
using core::ValidationError;
using namespace std::literals;
using Path = std::filesystem::path;
constexpr unsigned grid = 1U, batch = 2U, timeseries = 4U, every = grid | batch | timeseries;
constexpr unsigned moving = batch | timeseries;

enum class Field {
  Config, Help, HelpAll, Version, Workers, TraceWorkers, GatherWorkers, ReuseWorkers,
  BeamCount, ExecutionMode, ReuseParallelism, Accumulation, VerifyCache,
  ProfileInfluence, ProfileFrequencyTasks, ProfileCacheLocks, OutputQueueCapacity, RangeProjectionBudgetGiB,
  GatherMode, ProjectionMode, ProjectionCheckpointStride, PrefixCacheBytes, TargetBatchSize,
  SnapshotMaxStepS, ResponseWindowS, ResponseFmaxHz,
  Env, ArrayDepths, ArrayFile, TargetPoint, TargetTrajectory, FrequenciesHz, BeamMode,
  AcousticMode, FrequencyBand, WkbSourcePhase, RcImageNormals,
  SourceType, SourceFile, SourceFrequencyHz, SourceAmplitudeSignal, SampleRateHz,
  StartTimeS, DurationS, PulseWidthS, TargetFmaxHz, SliceDurationS, SliceMaxTones,
  SliceMinMagnitudeFrac, SliceWindowAlpha, Output, OutputFormat, BatchOutput
};
struct OptionRegistration { ConfigurationOption option; unsigned programs; Field field; };
struct KeyRegistration { ConfigurationKey key; unsigned programs; Field field; };

constexpr OptionRegistration options[]{
    {{"--config", "FILE", "Required scene INI; exactly once."}, every, Field::Config},
    {{"--help", "", "Standalone help."}, every, Field::Help},
    {{"--help-all", "", "Standalone help including scene keys."}, every, Field::HelpAll},
    {{"--version", "", "Standalone version query."}, every, Field::Version},
    {{"--workers", "N", "Positive worker baseline; default 1."}, every, Field::Workers},
    {{"--trace-workers", "N", "Nonnegative; 0 or omission inherits workers."}, every, Field::TraceWorkers},
    {{"--gather-workers", "N", "Nonnegative; 0 inherits workers."}, moving, Field::GatherWorkers},
    {{"--reuse-workers", "N", "Positive override for frequency/range reuse; omission inherits workers."}, grid, Field::ReuseWorkers},
    {{"--beam-count", "N|auto", "Positive override or auto; omitted uses env N (0 means auto); R rejects auto or unoverridden N=0."}, every, Field::BeamCount},
    {{"--execution-mode", "nonreuse|reuse", "Default nonreuse."}, grid, Field::ExecutionMode},
    {{"--reuse-parallelism", "serial|frequency|range", "Reuse stage: serial, parallel frequencies, or receiver range blocks; default serial."}, grid, Field::ReuseParallelism},
    {{"--accumulation", "binary32|binary64", "TL field accumulation precision: binary32 reproduces official BELLHOP (COMPLEX U, SNGL scaling); binary64 keeps a double accumulator; default binary32 for grid, binary64 for batch (batch binary32 also rounds the I/S square root and scale like the official program)."}, grid | batch, Field::Accumulation},
    {{"--verify-cache", "", "Cache verification for R/ARR/E or reuse TL; default off."}, grid, Field::VerifyCache},
    {{"--profile-influence", "", "Cartesian Cerveny TL influence profiling; default off."}, grid, Field::ProfileInfluence},
    {{"--profile-frequency-tasks", "", "Profile TL frequency reuse tasks."}, grid, Field::ProfileFrequencyTasks},
    {{"--output-queue-capacity", "1|2", "C/I/S/ARR frequency reuse only; default 2."}, grid, Field::OutputQueueCapacity},
    {{"--range-projection-budget-gib", "N", "Shared projection buffer budget in GiB (positive, fractions allowed); range reuse C/I/S/ARR; default 4."}, grid, Field::RangeProjectionBudgetGiB},
    {{"--gather-mode", "filtered|full-scan", "Geometry filtering or all segments; default filtered; unavailable for native hat-rc ARR."}, moving, Field::GatherMode},
    {{"--projection-mode", "prefix|sparse", "Continuous prefix or sparse checkpoints; default prefix."}, moving, Field::ProjectionMode},
    {{"--projection-checkpoint-stride", "N", "Sparse only; positive retained-point stride; default 64."}, moving, Field::ProjectionCheckpointStride},
    {{"--prefix-cache-bytes", "N", "Prefix hot cache only; nonnegative; default 8388608; 0 disables residency; excludes preprepared full-scan hat physics."}, moving, Field::PrefixCacheBytes},
    {{"--profile-cache-locks", "", "Batch only; collect hot-cache lock wait/hold, flight wait, insert and eviction timings; requires --projection-mode prefix; default off."}, batch, Field::ProfileCacheLocks},
    {{"--target-batch-size", "N", "Batch only; positive. Split the target trajectory into consecutive batches of N points answered by one process from the retained geometry and per-frequency state; one HDF5 result per batch plus a per-batch timing sidecar; C or A, hdf5 output only; default one batch."}, batch, Field::TargetBatchSize},
    {{"--snapshot-max-step-s", "SECONDS", "Positive; tone/CSV maximum snapshot gap preserving original nodes, WAV snapshot cadence; defaults original points / slice duration."}, timeseries, Field::SnapshotMaxStepS},
    {{"--response-window-s", "SECONDS", "C requires a positive signed response window; FFT length rounds up to a power of two; ceil(window * fs) <= 1048576."}, timeseries, Field::ResponseWindowS},
    {{"--response-fmax-hz", "HZ", "C only; positive, <= output Nyquist and includes a positive FFT bin; default Nyquist."}, timeseries, Field::ResponseFmaxHz},
};
constexpr KeyRegistration keys[]{
    {{"inputs", "env", "FILE.env", "Required environment file; paths are relative to this INI."}, every, Field::Env},
    {{"inputs", "array-depths", "Z,...", "Finite depths; exclusive with array-file; batch requires one."}, moving, Field::ArrayDepths},
    {{"inputs", "array-file", "FILE", "Array data; exclusive with array-depths."}, moving, Field::ArrayFile},
    {{"inputs", "target-point", "R,Z[,T]", "Nonnegative range, finite depth and time; exactly one of target-point/target-trajectory."}, moving, Field::TargetPoint},
    {{"inputs", "target-trajectory", "FILE", "Target CSV; exactly one of target-point/target-trajectory."}, moving, Field::TargetTrajectory},
    {{"acoustic", "frequencies-hz", "HZ,...", "Positive finite queries; grid strictly increasing; ARR unique; default env."}, grid | batch, Field::FrequenciesHz},
    {{"acoustic", "beam-mode", "MODE", "One of hat,gaussian,hat-rc,cc-m,cc-f,cc-w,rc-m,rc-f,rc-w; default env."}, every, Field::BeamMode},
    {{"acoustic", "mode", "C|I|S|A|R|E", "Grid C/I/S/A/R/E; batch C/I/S/A; default env."}, every, Field::AcousticMode},
    {{"acoustic", "frequency-band-hz", "MIN,MAX", "Finite 0 < min <= max; checks actual queries, does not certify accuracy."}, every, Field::FrequencyBand},
    {{"acoustic", "cerveny-wkb-source-phase", "legacy|canonical", "WKB Cerveny pressure only; canonical requires C; default legacy."}, every, Field::WkbSourcePhase},
    {{"acoustic", "cerveny-ray-centered-image-normals", "legacy|fixed", "Ray-centered Cerveny pressure only; default legacy."}, every, Field::RcImageNormals},
    {{"source", "type", "tone|csv|wav", "Timeseries requires an explicit source type."}, timeseries, Field::SourceType},
    {{"source", "file", "FILE", "Required for csv/wav; tone rejects it; no extension inference."}, timeseries, Field::SourceFile},
    {{"source", "frequency-hz", "HZ", "Tone only; positive and below source Nyquist; default 1000."}, timeseries, Field::SourceFrequencyHz},
    {{"source", "amplitude", "VALUE", "Finite multiplier >= 0; default 1; grid/batch A requires 1, R/E reject."}, every, Field::SourceAmplitudeSignal},
    {{"source", "sample-rate-hz", "HZ", "Positive; tone/CSV default 48000 or CSV metadata; WAV default 2.4 * target-fmax."}, timeseries, Field::SampleRateHz},
    {{"source", "start-time-s", "SECONDS", "Finite; explicit setting overrides source metadata defaults."}, timeseries, Field::StartTimeS},
    {{"source", "duration-s", "SECONDS", "Positive; default source metadata/trajectory/WAV duration."}, timeseries, Field::DurationS},
    {{"source", "pulse-width-s", "SECONDS", "Tone/CSV only; explicit positive width; absent means CW or CSV metadata."}, timeseries, Field::PulseWidthS},
    {{"source", "target-fmax-hz", "HZ", "WAV only; positive and below input/output Nyquist; default 1000."}, timeseries, Field::TargetFmaxHz},
    {{"source", "slice-duration-s", "SECONDS", "WAV only; positive; default .25."}, timeseries, Field::SliceDurationS},
    {{"source", "slice-max-tones", "N", "WAV only; positive integer; default 128."}, timeseries, Field::SliceMaxTones},
    {{"source", "slice-min-magnitude-frac", "VALUE", "WAV only; finite [0,1]; default .01."}, timeseries, Field::SliceMinMagnitudeFrac},
    {{"source", "slice-window-alpha", "VALUE", "WAV only; finite [0,1]; default .1."}, timeseries, Field::SliceWindowAlpha},
    {{"products", "output", "PREFIX", "Required output prefix; known container extensions are rejected."}, every, Field::Output},
    {{"products", "output-format", "FORMAT,...", "Distinct formats; default hdf5; grid hdf5/origin; batch hdf5/csv/origin (origin ARR only)."}, every, Field::OutputFormat},
    {{"products.batch", "output", "PREFIX", "Optional timeseries acoustic result prefix; current C/A product; HDF5 only."}, timeseries, Field::BatchOutput},
};

unsigned programMask(RunConfigurationProgram program) {
  switch (program) {
    case RunConfigurationProgram::Grid: return grid;
    case RunConfigurationProgram::Batch: return batch;
    case RunConfigurationProgram::Timeseries: return timeseries;
  }
  throw ValidationError("Invalid run configuration program");
}
std::string_view programName(RunConfigurationProgram program) {
  switch (program) {
    case RunConfigurationProgram::Grid: return "grid";
    case RunConfigurationProgram::Batch: return "batch";
    case RunConfigurationProgram::Timeseries: return "timeseries";
  }
  throw ValidationError("Invalid run configuration program");
}
std::string trim(std::string_view value) {
  const auto begin = value.find_first_not_of(" \t\r\n");
  if (begin == std::string_view::npos) return {};
  return std::string(value.substr(begin, value.find_last_not_of(" \t\r\n") - begin + 1));
}
[[noreturn]] void invalid(const std::string& where, std::string_view name, std::string_view reason) {
  throw ValidationError(where + ": " + std::string(name) + " " + std::string(reason));
}
std::size_t integer(std::string_view value, const std::string& where, std::string_view name,
                    bool positive) {
  if (value.empty() || std::any_of(value.begin(), value.end(), [](char ch) { return ch < '0' || ch > '9'; }))
    invalid(where, name, "requires an unsigned decimal integer");
  std::size_t result{};
  const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
  if (parsed.ec == std::errc::result_out_of_range) invalid(where, name, "integer exceeds size_t range");
  if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
    invalid(where, name, "requires an unsigned decimal integer");
  if (positive && result == 0) invalid(where, name, "must be positive");
  return result;
}
double number(std::string_view value, const std::string& where, std::string_view name) {
  double result{};
  const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result, std::chars_format::general);
  if (value.empty() || parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || !std::isfinite(result))
    invalid(where, name, "requires a finite number with no trailing characters");
  return result;
}
double positiveNumber(std::string_view value, const std::string& where, std::string_view name) {
  const auto result = number(value, where, name);
  if (!(result > 0)) invalid(where, name, "must be positive");
  return result;
}
// Scale a finite positive GiB value once. Round down to whole bytes and
// reject before casting at the exclusive size_t bound (also on 32-bit hosts).
std::size_t gibibytes(std::string_view value, const std::string& where, std::string_view name) {
  const long double bytes = static_cast<long double>(positiveNumber(value, where, name)) * 1073741824.0L;
  if (bytes < 1.0L) invalid(where, name, "must represent at least one byte");
  if (!std::isfinite(bytes) || bytes >= std::ldexp(1.0L, std::numeric_limits<std::size_t>::digits))
    invalid(where, name, "GiB value exceeds the size_t byte range");
  return static_cast<std::size_t>(bytes);
}
double nonnegativeNumber(std::string_view value, const std::string& where, std::string_view name) {
  const auto result = number(value, where, name);
  if (result < 0) invalid(where, name, "must be nonnegative");
  return result;
}
double fraction(std::string_view value, const std::string& where, std::string_view name) {
  const auto result = number(value, where, name);
  if (result < 0 || result > 1) invalid(where, name, "must be in [0,1]");
  return result;
}
std::vector<std::string> list(std::string_view value, const std::string& where, std::string_view name) {
  std::vector<std::string> result;
  std::size_t begin = 0;
  for (;;) {
    const auto comma = value.find(',', begin);
    auto item = trim(value.substr(begin, comma == std::string_view::npos ? value.size() - begin : comma - begin));
    if (item.empty()) invalid(where, name, "contains an empty list item");
    result.push_back(std::move(item));
    if (comma == std::string_view::npos) return result;
    begin = comma + 1;
  }
}
std::vector<double> numberList(std::string_view value, const std::string& where, std::string_view name,
                               bool positive) {
  std::vector<double> result;
  for (const auto& item : list(value, where, name))
    result.push_back(positive ? positiveNumber(item, where, name) : number(item, where, name));
  return result;
}
template <typename T, std::size_t N>
T enumeration(std::string_view value, const std::array<std::pair<std::string_view, T>, N>& choices,
              const std::string& where, std::string_view name) {
  for (const auto& [label, result] : choices) if (value == label) return result;
  invalid(where, name, "has an unsupported value " + std::string(value));
}
Path absolutePath(const Path& path, const Path& base = std::filesystem::current_path()) {
  return std::filesystem::absolute(path.is_absolute() ? path : base / path).lexically_normal();
}
Path identityPath(const Path& path) {
  std::error_code error;
  auto canonical = std::filesystem::weakly_canonical(path, error);
  return error ? absolutePath(path) : canonical;
}
constexpr std::array beamChoices{
    std::pair{"hat"sv, AcousticBeamMode::Hat}, std::pair{"gaussian"sv, AcousticBeamMode::Gaussian},
    std::pair{"hat-rc"sv, AcousticBeamMode::HatRC}, std::pair{"cc-m"sv, AcousticBeamMode::CCM},
    std::pair{"cc-f"sv, AcousticBeamMode::CCF}, std::pair{"cc-w"sv, AcousticBeamMode::CCW},
    std::pair{"rc-m"sv, AcousticBeamMode::RCM}, std::pair{"rc-f"sv, AcousticBeamMode::RCF},
    std::pair{"rc-w"sv, AcousticBeamMode::RCW}};

void setField(Field field, std::string_view value, const std::string& where, std::string_view name,
              const Path& base, RunConfigurationProgram program, ResolvedRunConfiguration& result) {
  using namespace std::literals;
  auto& c = result.computation;
  auto& a = result.acoustic;
  auto& s = result.source;
  auto& p = result.products;
  auto& in = result.inputs;
  switch (field) {
    case Field::Workers: c.workers = integer(value, where, name, true); break;
    case Field::TraceWorkers: c.traceWorkers = integer(value, where, name, false); break;
    case Field::GatherWorkers: c.gatherWorkers = integer(value, where, name, false); break;
    case Field::ReuseWorkers: c.reuseWorkers = integer(value, where, name, true); break;
    case Field::BeamCount:
      if (value == "auto") c.beamCount = AutomaticBeamCount{};
      else c.beamCount = integer(value, where, name, true);
      break;
    case Field::ExecutionMode: c.executionMode = enumeration(value, std::array{std::pair{"nonreuse"sv, ComputationExecutionMode::Nonreuse}, std::pair{"reuse"sv, ComputationExecutionMode::Reuse}}, where, name); break;
    case Field::ReuseParallelism: c.reuseParallelism = enumeration(value, std::array{std::pair{"serial"sv, ComputationReuseParallelism::Serial}, std::pair{"frequency"sv, ComputationReuseParallelism::Frequency}, std::pair{"range"sv, ComputationReuseParallelism::Range}}, where, name); break;
    case Field::Accumulation: c.accumulation = enumeration(value, std::array{std::pair{"binary32"sv, ComputationAccumulation::Binary32}, std::pair{"binary64"sv, ComputationAccumulation::Binary64}}, where, name); break;
    case Field::VerifyCache: c.verifyCache = true; break;
    case Field::ProfileInfluence: c.profileInfluence = true; break;
    case Field::ProfileFrequencyTasks: c.profileFrequencyTasks = true; break;
    case Field::ProfileCacheLocks: c.profileCacheLocks = true; break;
    case Field::OutputQueueCapacity:
      c.outputQueueCapacity = integer(value, where, name, true);
      if (*c.outputQueueCapacity > 2) invalid(where, name, "must be 1 or 2");
      break;
    case Field::RangeProjectionBudgetGiB: c.rangeProjectionBudgetBytes = gibibytes(value, where, name); break;
    case Field::GatherMode: c.gatherMode = enumeration(value, std::array{std::pair{"filtered"sv, ComputationGatherMode::Filtered}, std::pair{"full-scan"sv, ComputationGatherMode::FullScan}}, where, name); break;
    case Field::ProjectionMode: c.projectionMode = enumeration(value, std::array{std::pair{"prefix"sv, ComputationProjectionMode::Prefix}, std::pair{"sparse"sv, ComputationProjectionMode::Sparse}}, where, name); break;
    case Field::ProjectionCheckpointStride: c.projectionCheckpointStride = integer(value, where, name, true); break;
    case Field::PrefixCacheBytes: c.prefixCacheBytes = integer(value, where, name, false); break;
    case Field::TargetBatchSize: c.targetBatchSize = integer(value, where, name, true); break;
    case Field::SnapshotMaxStepS: c.snapshotMaxStepS = positiveNumber(value, where, name); break;
    case Field::ResponseWindowS: c.responseWindowS = positiveNumber(value, where, name); break;
    case Field::ResponseFmaxHz: c.responseFmaxHz = positiveNumber(value, where, name); break;
    case Field::Env:
      in.env = absolutePath(Path(value), base);
      if (in.env.extension() != ".env") invalid(where, name, "requires a .env file path");
      result.protectedInputs.push_back(in.env);
      break;
    case Field::ArrayDepths: in.arrayDepths = numberList(value, where, name, false); break;
    case Field::ArrayFile: in.arrayFile = absolutePath(Path(value), base); result.protectedInputs.push_back(*in.arrayFile); break;
    case Field::TargetPoint: {
      const auto parts = list(value, where, name);
      if (parts.size() != 2 && parts.size() != 3) invalid(where, name, "requires range,depth[,time]");
      in.targetPoint = ConfigurationTargetPoint{nonnegativeNumber(parts[0], where, name), number(parts[1], where, name), parts.size() == 3 ? number(parts[2], where, name) : 0.0};
      break;
    }
    case Field::TargetTrajectory: in.targetTrajectory = absolutePath(Path(value), base); result.protectedInputs.push_back(*in.targetTrajectory); break;
    case Field::FrequenciesHz: a.frequenciesHz = numberList(value, where, name, true); break;
    case Field::BeamMode: a.beamMode = enumeration(value, beamChoices, where, name); break;
    case Field::AcousticMode:
      if (value.size() != 1 || std::string_view("CISARE").find(value) == std::string_view::npos || value == " " ||
          (program == RunConfigurationProgram::Batch && std::string_view("CISA").find(value) == std::string_view::npos) ||
          (program == RunConfigurationProgram::Timeseries && value != "C" && value != "A"))
        invalid(where, name, "has an unsupported value " + std::string(value));
      a.mode = value.front(); break;
    case Field::FrequencyBand: {
      const auto parts = list(value, where, name);
      if (parts.size() != 2) invalid(where, name, "requires min,max");
      a.frequencyBand = ConfigurationFrequencyBand{positiveNumber(parts[0], where, name), positiveNumber(parts[1], where, name)};
      if (a.frequencyBand->minimumHz > a.frequencyBand->maximumHz) invalid(where, name, "requires min <= max");
      break;
    }
    case Field::WkbSourcePhase: a.wkbSourcePhase = enumeration(value, std::array{std::pair{"legacy"sv, WkbSourcePhase::Legacy}, std::pair{"canonical"sv, WkbSourcePhase::Canonical}}, where, name); break;
    case Field::RcImageNormals: a.rcImageNormals = enumeration(value, std::array{std::pair{"legacy"sv, RcImageNormals::Legacy}, std::pair{"fixed"sv, RcImageNormals::Fixed}}, where, name); break;
    case Field::SourceType: s.type = enumeration(value, std::array{std::pair{"tone"sv, SourceType::Tone}, std::pair{"csv"sv, SourceType::Csv}, std::pair{"wav"sv, SourceType::Wav}}, where, name); break;
    case Field::SourceFile: s.file = absolutePath(Path(value), base); result.protectedInputs.push_back(*s.file); break;
    case Field::SourceFrequencyHz: s.frequencyHz = positiveNumber(value, where, name); break;
    case Field::SourceAmplitudeSignal: s.amplitude = nonnegativeNumber(value, where, name); break;
    case Field::SampleRateHz: s.sampleRateHz = positiveNumber(value, where, name); break;
    case Field::StartTimeS: s.startTimeS = number(value, where, name); break;
    case Field::DurationS: s.durationS = positiveNumber(value, where, name); break;
    case Field::PulseWidthS: s.pulseWidthS = positiveNumber(value, where, name); break;
    case Field::TargetFmaxHz: s.targetFmaxHz = positiveNumber(value, where, name); break;
    case Field::SliceDurationS: s.sliceDurationS = positiveNumber(value, where, name); break;
    case Field::SliceMaxTones: s.sliceMaxTones = integer(value, where, name, true); break;
    case Field::SliceMinMagnitudeFrac: s.sliceMinMagnitudeFrac = fraction(value, where, name); break;
    case Field::SliceWindowAlpha: s.sliceWindowAlpha = fraction(value, where, name); break;
    case Field::Output: p.output = absolutePath(Path(value), base); break;
    case Field::OutputFormat:
      p.outputFormats.clear();
      for (const auto& label : list(value, where, name)) {
        const auto format = enumeration(label, std::array{std::pair{"hdf5"sv, ProductOutputFormat::Hdf5}, std::pair{"origin"sv, ProductOutputFormat::Origin}, std::pair{"csv"sv, ProductOutputFormat::Csv}, std::pair{"wav"sv, ProductOutputFormat::Wav}}, where, name);
        if ((program == RunConfigurationProgram::Grid && format != ProductOutputFormat::Hdf5 && format != ProductOutputFormat::Origin) ||
            (program == RunConfigurationProgram::Batch && format == ProductOutputFormat::Wav) ||
            (program == RunConfigurationProgram::Timeseries && format != ProductOutputFormat::Hdf5 && format != ProductOutputFormat::Wav))
          invalid(where, name, "has an unsupported value for " + std::string(programName(program)));
        if (std::find(p.outputFormats.begin(), p.outputFormats.end(), format) != p.outputFormats.end())
          invalid(where, name, "contains a duplicate format");
        p.outputFormats.push_back(format);
      }
      break;
    case Field::BatchOutput: p.batchOutput = absolutePath(Path(value), base); break;
    case Field::Config: case Field::Help: case Field::HelpAll: case Field::Version:
      throw ValidationError("Internal configuration registry error");
  }
}

std::string fieldValue(Field field, std::string_view original, const ResolvedRunConfiguration& result) {
  std::ostringstream out;
  out << std::setprecision(std::numeric_limits<double>::max_digits10);
  const auto& in = result.inputs;
  const auto& a = result.acoustic;
  const auto& s = result.source;
  const auto& p = result.products;
  const auto& c = result.computation;
  const auto doubles = [&](const std::vector<double>& values) {
    for (std::size_t i = 0; i < values.size(); ++i) { if (i) out << ','; out << values[i]; }
  };
  switch (field) {
    case Field::Workers: out << *c.workers; break;
    case Field::TraceWorkers: out << *c.traceWorkers; break;
    case Field::GatherWorkers: out << *c.gatherWorkers; break;
    case Field::ReuseWorkers: out << *c.reuseWorkers; break;
    case Field::BeamCount:
      if (std::holds_alternative<AutomaticBeamCount>(c.beamCount)) return "auto";
      out << std::get<std::size_t>(c.beamCount);
      break;
    case Field::OutputQueueCapacity: out << *c.outputQueueCapacity; break;
    case Field::RangeProjectionBudgetGiB: out << static_cast<double>(*c.rangeProjectionBudgetBytes) / 1073741824.0; break;
    case Field::ProjectionCheckpointStride: out << *c.projectionCheckpointStride; break;
    case Field::PrefixCacheBytes: out << *c.prefixCacheBytes; break;
    case Field::TargetBatchSize: out << *c.targetBatchSize; break;
    case Field::SnapshotMaxStepS: out << *c.snapshotMaxStepS; break;
    case Field::ResponseWindowS: out << *c.responseWindowS; break;
    case Field::ResponseFmaxHz: out << *c.responseFmaxHz; break;
    case Field::Env: return in.env.string();
    case Field::ArrayDepths: doubles(*in.arrayDepths); break;
    case Field::ArrayFile: return in.arrayFile->string();
    case Field::TargetPoint: out << in.targetPoint->range << ',' << in.targetPoint->depth << ',' << in.targetPoint->time; break;
    case Field::TargetTrajectory: return in.targetTrajectory->string();
    case Field::FrequenciesHz: doubles(*a.frequenciesHz); break;
    case Field::BeamMode: return std::string(acousticBeamModeName(*a.beamMode));
    case Field::FrequencyBand: out << a.frequencyBand->minimumHz << ',' << a.frequencyBand->maximumHz; break;
    case Field::SourceFile: return s.file->string();
    case Field::SourceFrequencyHz: out << *s.frequencyHz; break;
    case Field::SourceAmplitudeSignal: out << *s.amplitude; break;
    case Field::SampleRateHz: out << *s.sampleRateHz; break;
    case Field::StartTimeS: out << *s.startTimeS; break;
    case Field::DurationS: out << *s.durationS; break;
    case Field::PulseWidthS: out << *s.pulseWidthS; break;
    case Field::TargetFmaxHz: out << *s.targetFmaxHz; break;
    case Field::SliceDurationS: out << *s.sliceDurationS; break;
    case Field::SliceMaxTones: out << *s.sliceMaxTones; break;
    case Field::SliceMinMagnitudeFrac: out << *s.sliceMinMagnitudeFrac; break;
    case Field::SliceWindowAlpha: out << *s.sliceWindowAlpha; break;
    case Field::Output: return p.output->string();
    case Field::BatchOutput: return p.batchOutput->string();
    case Field::VerifyCache: case Field::ProfileInfluence: case Field::ProfileFrequencyTasks: case Field::ProfileCacheLocks: return "true";
    default: return std::string(original);  // Case-sensitive enums already have one formal spelling.
  }
  return out.str();
}
void recordField(ResolvedRunConfiguration& result, Field field, std::string_view value,
                 const std::string& where, const std::string& name) {
  result.provenance["parameter_source." + name] = where;
  result.provenance["parameter_value." + name] = fieldValue(field, value, result);
}

void readConfig(const Path& path, RunConfigurationProgram program, ResolvedRunConfiguration& result) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw ValidationError("Cannot open configuration: " + path.string());
  std::string text(std::istreambuf_iterator<char>(input), {});
  if (input.bad()) throw ValidationError("Cannot read configuration: " + path.string());
  if (text.find('\0') != std::string::npos) throw ValidationError("Configuration contains a NUL byte: " + path.string());
  const auto digest = sha256Bytes(text);
  result.sources.push_back({path, text, digest});
  result.protectedInputs.push_back(path);
  result.provenance["configuration_0_path"] = path.string();
  result.provenance["configuration_0_text"] = text;
  result.provenance["configuration_0_sha256"] = digest;
  std::set<std::string> seenSections, seenKeys;
  std::string section, line;
  std::istringstream lines(text);
  std::size_t lineNumber = 0;
  while (std::getline(lines, line)) {
    ++lineNumber;
    line = trim(line);
    if (line.empty() || line.front() == '#' || line.front() == ';') continue;
    const auto where = path.string() + ":" + std::to_string(lineNumber);
    if (line.front() == '[') {
      if (line.back() != ']') throw ValidationError(where + ": expected a section header");
      section = line.substr(1, line.size() - 2);
      if (section != "inputs" && section != "acoustic" && section != "source" && section != "products" && section != "products.batch")
        throw ValidationError(where + ": unsupported section [" + section + "]");
      if (section == "products.batch" && program != RunConfigurationProgram::Timeseries)
        throw ValidationError(where + ": section [products.batch] is not supported by " + std::string(programName(program)));
      if (!seenSections.insert(section).second) throw ValidationError(where + ": duplicate section [" + section + "]");
      continue;
    }
    const auto equal = line.find('=');
    if (equal == std::string::npos) throw ValidationError(where + ": expected key=value");
    const auto key = trim(std::string_view(line).substr(0, equal));
    const auto value = trim(std::string_view(line).substr(equal + 1));
    const auto name = section + "." + key;
    const auto registered = std::find_if(std::begin(keys), std::end(keys), [&](const auto& entry) { return entry.key.section == section && entry.key.name == key; });
    if (registered == std::end(keys)) throw ValidationError(where + ": unsupported key " + name);
    if (!(registered->programs & programMask(program)))
      throw ValidationError(where + ": " + name + " is not supported by " + std::string(programName(program)));
    if (!seenKeys.insert(name).second) throw ValidationError(where + ": duplicate key " + name);
    if (value.empty()) throw ValidationError(where + ": empty value for " + name);
    setField(registered->field, value, where, name, path.parent_path(), program, result);
    recordField(result, registered->field, value, where, name);
  }
  if (seenSections.contains("products.batch") && !result.products.batchOutput)
    throw ValidationError("configuration: products.batch.output is required when [products.batch] is present");
}

void validateRelationships(const ResolvedRunConfiguration& result, RunConfigurationProgram program) {
  const auto& in = result.inputs;
  const auto& a = result.acoustic;
  const auto& s = result.source;
  const auto& p = result.products;
  const auto& c = result.computation;
  if (in.env.empty()) throw ValidationError("configuration: inputs.env is required");
  if (program == RunConfigurationProgram::Grid) {
    if (a.frequenciesHz && !std::is_sorted(a.frequenciesHz->begin(), a.frequenciesHz->end(), std::less<double>{}))
      throw ValidationError("configuration: acoustic.frequencies-hz must be strictly increasing");
    if (a.frequenciesHz && std::adjacent_find(a.frequenciesHz->begin(), a.frequenciesHz->end()) != a.frequenciesHz->end())
      throw ValidationError("configuration: acoustic.frequencies-hz must be strictly increasing");
    const auto execution = c.executionMode.value_or(ComputationExecutionMode::Nonreuse);
    const auto reuse = c.reuseParallelism.value_or(ComputationReuseParallelism::Serial);
    if (c.reuseParallelism && execution != ComputationExecutionMode::Reuse)
      throw ValidationError("command line: --reuse-parallelism requires --execution-mode reuse");
    if (c.reuseWorkers && execution != ComputationExecutionMode::Reuse)
      throw ValidationError("command line: --reuse-workers requires --execution-mode reuse");
    if (c.reuseWorkers && reuse == ComputationReuseParallelism::Serial)
      throw ValidationError("command line: --reuse-workers is not accepted with --reuse-parallelism serial");
    if (c.rangeProjectionBudgetBytes &&
        !(execution == ComputationExecutionMode::Reuse && reuse == ComputationReuseParallelism::Range))
      throw ValidationError("command line: --range-projection-budget-gib requires --execution-mode reuse --reuse-parallelism range");
    if (c.rangeProjectionBudgetBytes && a.mode && *a.mode != 'C' && *a.mode != 'I' && *a.mode != 'S' && *a.mode != 'A')
      throw ValidationError("command line: --range-projection-budget-gib is only supported for C/I/S/ARR");
    if ((c.outputQueueCapacity || c.profileFrequencyTasks) &&
        !(execution == ComputationExecutionMode::Reuse && reuse == ComputationReuseParallelism::Frequency))
      throw ValidationError("command line: --output-queue-capacity and --profile-frequency-tasks require --execution-mode reuse --reuse-parallelism frequency");
  } else {
    const auto projection = c.projectionMode.value_or(ComputationProjectionMode::Prefix);
    if (c.projectionCheckpointStride && projection != ComputationProjectionMode::Sparse)
      throw ValidationError("command line: --projection-checkpoint-stride requires --projection-mode sparse");
    if (c.prefixCacheBytes && projection != ComputationProjectionMode::Prefix)
      throw ValidationError("command line: --prefix-cache-bytes requires --projection-mode prefix");
    if (c.profileCacheLocks && projection != ComputationProjectionMode::Prefix)
      throw ValidationError("command line: --profile-cache-locks requires --projection-mode prefix");
    if (in.arrayDepths && in.arrayFile) throw ValidationError("configuration: inputs.array-depths conflicts with inputs.array-file");
    if (program == RunConfigurationProgram::Batch && !in.arrayDepths && !in.arrayFile)
      throw ValidationError("configuration: exactly one of inputs.array-depths or inputs.array-file is required");
    if (in.targetPoint.has_value() == in.targetTrajectory.has_value())
      throw ValidationError("configuration: exactly one of inputs.target-point or inputs.target-trajectory is required");
    if (c.targetBatchSize && !in.targetTrajectory)
      throw ValidationError("command line: --target-batch-size requires inputs.target-trajectory");
    if (c.targetBatchSize && std::any_of(p.outputFormats.begin(), p.outputFormats.end(),
                                         [](const auto format) { return format != ProductOutputFormat::Hdf5; }))
      throw ValidationError("command line: --target-batch-size supports products.output-format hdf5 only");

  }
  if (a.frequencyBand && a.frequenciesHz)
    for (const auto hz : *a.frequenciesHz)
      if (hz < a.frequencyBand->minimumHz || hz > a.frequencyBand->maximumHz)
        throw ValidationError("configuration: acoustic.frequencies-hz is outside acoustic.frequency-band-hz");
  if (program != RunConfigurationProgram::Timeseries && a.mode == 'A' && s.amplitude && *s.amplitude != 1)
    throw ValidationError("configuration: source.amplitude must be 1 for acoustic.mode A");
  if (a.mode && (*a.mode == 'R' || *a.mode == 'E') && s.amplitude)
    throw ValidationError("configuration: source.amplitude is not supported by acoustic.mode R/E");
  if (program == RunConfigurationProgram::Batch && a.mode == 'A' && a.frequenciesHz) {
    std::set<double> unique(a.frequenciesHz->begin(), a.frequenciesHz->end());
    if (unique.size() != a.frequenciesHz->size())
      throw ValidationError("configuration: acoustic.mode A rejects duplicate acoustic.frequencies-hz values");
  }
  if (program == RunConfigurationProgram::Timeseries) {
    if (!s.type) throw ValidationError("configuration: source.type is required");
    if (!p.output) throw ValidationError("configuration: products.output is required");
    if (*s.type == SourceType::Tone && s.file)
      throw ValidationError("configuration: source.file is not supported by source.type tone");
    if (*s.type != SourceType::Tone && !s.file)
      throw ValidationError("configuration: source.file is required for source.type csv/wav");
    if (*s.type != SourceType::Tone && s.frequencyHz)
      throw ValidationError("configuration: source.frequency-hz requires source.type tone");
    if (*s.type == SourceType::Wav && s.pulseWidthS)
      throw ValidationError("configuration: source.pulse-width-s is not supported by source.type wav");
    if (*s.type != SourceType::Wav && (s.targetFmaxHz || s.sliceDurationS || s.sliceMaxTones || s.sliceMinMagnitudeFrac || s.sliceWindowAlpha))
      throw ValidationError("configuration: source.target-fmax-hz and source.slice-* fields require source.type wav");
    if (a.mode == 'A' && (c.responseWindowS || c.responseFmaxHz))
      throw ValidationError("configuration: response controls require acoustic.mode C");
    if (a.mode == 'C' && !c.responseWindowS)
      throw ValidationError("command line: --response-window-s is required for acoustic.mode C");
    std::optional<double> sampleRate = s.sampleRateHz;
    if (!sampleRate && *s.type == SourceType::Tone) sampleRate = 48000.0;
    if (!sampleRate && *s.type == SourceType::Wav) {
      const auto rate = 2.4 * s.targetFmaxHz.value_or(1000.0);
      if (!std::isfinite(rate)) throw ValidationError("configuration: WAV default source.sample-rate-hz is not finite");
      sampleRate = rate;
    }
    if (sampleRate) {
      const auto nyquist = *sampleRate / 2.0;
      if (*s.type == SourceType::Tone && !(s.frequencyHz.value_or(1000.0) < nyquist))
        throw ValidationError("configuration: source.frequency-hz must be below source Nyquist");
      if (*s.type == SourceType::Wav && !(s.targetFmaxHz.value_or(1000.0) < nyquist))
        throw ValidationError("configuration: source.target-fmax-hz must be below output Nyquist");
      if (c.responseFmaxHz && *c.responseFmaxHz > nyquist)
        throw ValidationError("command line: --response-fmax-hz must be <= output Nyquist");
    }
    if (*s.type == SourceType::Tone && c.responseFmaxHz && s.frequencyHz.value_or(1000.0) > *c.responseFmaxHz)
      throw ValidationError("command line: --response-fmax-hz must cover source.frequency-hz");
  }
  if (!p.output) throw ValidationError("configuration: products.output is required");
  for (const auto* output : {&p.output, &p.batchOutput}) {
    if (!*output) continue;
    for (const auto& input : result.protectedInputs) {
      std::error_code error;
      const bool equivalent = std::filesystem::equivalent(**output, input, error);
      if ((!error && equivalent) || identityPath(**output) == identityPath(input))
        throw ValidationError("configuration: output path would overwrite input " + input.string());
    }
    validateOutputStem(**output);
  }
}
}  // namespace

std::string_view acousticBeamModeName(AcousticBeamMode mode) {
  for (const auto& [name, candidate] : beamChoices) if (mode == candidate) return name;
  throw core::ValidationError("Invalid acoustic beam mode");
}
std::vector<ConfigurationOption> runConfigurationOptions(RunConfigurationProgram program) {
  std::vector<ConfigurationOption> result;
  for (const auto& entry : options) if (entry.programs & programMask(program)) result.push_back(entry.option);
  return result;
}
std::vector<ConfigurationKey> runConfigurationKeys(RunConfigurationProgram program) {
  std::vector<ConfigurationKey> result;
  for (const auto& entry : keys) if (entry.programs & programMask(program)) result.push_back(entry.key);
  return result;
}
std::string runConfigurationHelp(RunConfigurationProgram program, bool all) {
  std::ostringstream out;
  out << "Usage: swift_ray_" << programName(program) << " --config SCENE.ini [computation options]\n\n"
      << "Scene inputs, acoustic settings, source and products belong in the INI.\n"
      << "Paths are relative to the INI. CLI computation values are never read from INI.\n\n";
  for (const auto& option : runConfigurationOptions(program)) {
    out << "  " << option.name;
    if (!option.valueSyntax.empty()) out << ' ' << option.valueSyntax;
    out << "\n      " << option.description << '\n';
  }
  if (all) {
    out << "\nScene keys (case-sensitive; empty or duplicate definitions are rejected):\n";
    for (const auto& key : runConfigurationKeys(program))
      out << "  [" << key.section << "] " << key.name << " = " << key.valueSyntax << "\n      " << key.description << '\n';
  }
  return out.str();
}

std::string runConfigurationVersion(RunConfigurationProgram program) {
  return "swift_ray_" + std::string(programName(program)) + " " + SWIFT_RAY_VERSION;
}

ResolvedRunConfiguration resolveRunConfiguration(std::span<const std::string_view> arguments,
                                                RunConfigurationProgram program) {
  ResolvedRunConfiguration result;
  result.program = program;
  const auto mask = programMask(program);
  std::ostringstream raw;
  for (const auto argument : arguments) { result.rawArguments.emplace_back(argument); raw << std::quoted(std::string(argument)) << '\n'; }
  result.provenance["raw_arguments"] = raw.str();
  result.provenance["configuration_defaults"] = "absent values retain application and data-reader defaults";
  std::optional<Path> config;
  std::set<std::string_view> seen;
  for (std::size_t i = 0; i < arguments.size(); ++i) {
    const auto name = arguments[i];
    const auto registered = std::find_if(std::begin(options), std::end(options), [&](const auto& entry) { return entry.option.name == name; });
    if (registered == std::end(options)) {
      if (name.empty() || !name.starts_with('-')) throw ValidationError("command line: positional arguments are not supported");
      throw ValidationError("command line: unsupported option " + std::string(name));
    }
    if (!(registered->programs & mask))
      throw ValidationError("command line: " + std::string(name) + " is not supported by " + std::string(programName(program)));
    if (!seen.insert(name).second) throw ValidationError("command line: duplicate option " + std::string(name));
    if (registered->field == Field::Help || registered->field == Field::HelpAll || registered->field == Field::Version) {
      if (arguments.size() != 1) throw ValidationError("command line: " + std::string(name) + " must be used alone");
      result.query = registered->field == Field::Help ? ConfigurationQuery::Help : registered->field == Field::HelpAll ? ConfigurationQuery::HelpAll : ConfigurationQuery::Version;
      return result;
    }
    std::string_view value;
    if (!registered->option.valueSyntax.empty()) {
      if (i + 1 == arguments.size() || arguments[i + 1].empty() || arguments[i + 1].starts_with("--"))
        throw ValidationError("command line: " + std::string(name) + " requires a nonempty value");
      value = arguments[++i];
    }
    if (registered->field == Field::Config) {
      config = absolutePath(Path(value));
      result.provenance["parameter_source.config"] = "command line";
      result.provenance["parameter_value.config"] = config->string();
    } else {
      setField(registered->field, value, "command line", name, std::filesystem::current_path(), program, result);
      recordField(result, registered->field, value, "command line", "computation." + std::string(name.substr(2)));
    }
  }
  if (!config) throw ValidationError("command line: --config is required");
  readConfig(*config, program, result);
  validateRelationships(result, program);
  std::sort(result.protectedInputs.begin(), result.protectedInputs.end());
  result.protectedInputs.erase(std::unique(result.protectedInputs.begin(), result.protectedInputs.end()), result.protectedInputs.end());
  std::ostringstream configured;
  for (const auto& [name, value] : result.provenance)
    if (name.starts_with("parameter_value.") && name != "parameter_value.config")
      configured << name.substr(std::string_view("parameter_value.").size()) << " = " << std::quoted(value) << '\n';
  result.provenance["configured_settings"] = configured.str();
  return result;
}
ResolvedRunConfiguration resolveRunConfiguration(int argc, char* const argv[], RunConfigurationProgram program) {
  std::vector<std::string_view> arguments;
  for (int i = 1; i < argc; ++i) arguments.emplace_back(argv[i]);
  return resolveRunConfiguration(arguments, program);
}
}  // namespace swift_ray::io
