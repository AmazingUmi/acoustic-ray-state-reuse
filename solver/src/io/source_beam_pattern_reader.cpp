#include "swift_ray/io/source_beam_pattern_reader.hpp"

#include <fstream>
#include <limits>
#include <utility>
#include <vector>

#include "bellhop_records.hpp"
#include "swift_ray/core/error.hpp"

namespace swift_ray::io {
using namespace swift_ray::core;

SourceBeamPattern readSourceBeamPattern(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input.is_open()) {
    throw SwiftRayError("unable to open source beam pattern file: " +
                       path.string());
  }
  bellhop::RecordReader reader(input, path.string());
  const auto& source = reader.sourceName();
  const auto countRecord = reader.require("source beam pattern sample count");
  bellhop::requireTokenCount(countRecord, 1U, source,
                             "source beam pattern sample count");
  const auto count = bellhop::parseCount(
      countRecord, 0U, source, "source beam pattern sample count", false,
      static_cast<std::size_t>(std::numeric_limits<int>::max()));
  if (count < 2U) {
    bellhop::fail(source, countRecord.lineNumber,
                  "source beam pattern requires at least two samples");
  }

  // Grow with the records actually present so a truncated file cannot force
  // an allocation proportional to its declared count.
  std::vector<SourceBeamPatternSample> samples;
  for (std::size_t index = 0U; index < count; ++index) {
    const auto record = reader.require("source beam pattern sample");
    bellhop::requireTokenCount(record, 2U, source, "source beam pattern sample");
    samples.push_back({
        .angleDegrees = bellhop::parseDouble(record, 0U, source,
                                            "source beam pattern angle"),
        .powerDecibels = bellhop::parseDouble(record, 1U, source,
                                             "source beam pattern power")});
  }
  if (const auto extra = reader.next()) {
    bellhop::fail(source, extra->lineNumber,
                  "source beam pattern has records after the declared samples");
  }
  return SourceBeamPattern::directional(std::move(samples));
}

}  // namespace swift_ray::io
