#include "swift_ray/trajectory/trajectory_reader.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace swift_ray::trajectory {
namespace {

std::string_view trim(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
    s.remove_prefix(1);
  }
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
    s.remove_suffix(1);
  }
  return s;
}

// Tabs delimit TSV fields and must survive trimming a complete record.
std::string_view trimRecord(std::string_view s) {
  const auto padding = [](char c) { return c == ' ' || c == '\r' || c == '\n'; };
  while (!s.empty() && padding(s.front())) s.remove_prefix(1);
  while (!s.empty() && padding(s.back())) s.remove_suffix(1);
  return s;
}

std::vector<std::string_view> splitDelimited(std::string_view s,
                                             std::string_view delims = ", \t") {
  std::vector<std::string_view> tokens;
  // CSV/semicolon/TSV fields preserve empties; spaces around fields and
  // whitespace-only legacy lists remain supported. In CSV, tabs are padding.
  const std::string_view fieldDelimiters =
      s.find_first_of(",;") != std::string_view::npos ? ",;" : "\t";
  if (s.find_first_of(fieldDelimiters) != std::string_view::npos) {
    std::size_t start = 0;
    while (true) {
      const auto end = s.find_first_of(fieldDelimiters, start);
      tokens.push_back(trim(s.substr(start, end == std::string_view::npos
                                              ? end : end - start)));
      if (end == std::string_view::npos) break;
      start = end + 1;
    }
  } else {
    std::size_t start = 0;
    while (start < s.size()) {
      while (start < s.size() && delims.find(s[start]) != std::string_view::npos)
        ++start;
      if (start == s.size()) break;
      std::size_t end = start;
      while (end < s.size() && delims.find(s[end]) == std::string_view::npos)
        ++end;
      tokens.push_back(s.substr(start, end - start));
      start = end;
    }
  }
  return tokens;
}

bool tryParseDouble(std::string_view s, double& value) {
  s = trim(s);
  if (s.empty()) return false;
  std::string str(s);
  char* endPtr = nullptr;
  value = std::strtod(str.c_str(), &endPtr);
  if (endPtr != str.c_str() + str.size()) {
    return false;
  }
  return std::isfinite(value);
}

double requireDouble(std::string_view s, std::string_view fieldName) {
  double v{};
  if (!tryParseDouble(s, v)) {
    throw std::runtime_error("Invalid number for field " +
                             std::string(fieldName) + ": '" +
                             std::string(s) + "'");
  }
  return v;
}

std::string normalizeHeaderName(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (std::isalnum(static_cast<unsigned char>(c))) {
      out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
  }
  return out;
}

struct ParsedColumnMapping {
  std::optional<std::size_t> timeCol;
  std::optional<std::size_t> rangeCol;
  std::optional<std::size_t> depthCol;
  std::optional<std::size_t> xCol;
  std::optional<std::size_t> yCol;

  [[nodiscard]] bool isValid() const noexcept {
    const bool hasRange = rangeCol.has_value() ||
                          (xCol.has_value() && yCol.has_value());
    return depthCol.has_value() && hasRange;
  }
};

ParsedColumnMapping matchHeaderColumns(
    const std::vector<std::string_view>& headerTokens) {
  ParsedColumnMapping mapping;
  for (std::size_t col = 0U; col < headerTokens.size(); ++col) {
    const std::string norm = normalizeHeaderName(headerTokens[col]);
    std::optional<std::size_t>* mappedColumn = nullptr;
    if (norm == "time" || norm == "times" || norm == "timesec" ||
        norm == "timeseconds" || norm == "t" || norm == "timestamp") {
      mappedColumn = &mapping.timeCol;
    } else if (norm == "range" || norm == "rangem" ||
               norm == "rangemeters" || norm == "r" || norm == "rm" ||
               norm == "distance" || norm == "dist" || norm == "distm") {
      mappedColumn = &mapping.rangeCol;
    } else if (norm == "depth" || norm == "depthm" ||
               norm == "depthmeters" || norm == "z" || norm == "zm" ||
               norm == "zmeters") {
      mappedColumn = &mapping.depthCol;
    } else if (norm == "x" || norm == "xm" || norm == "xmeters") {
      mappedColumn = &mapping.xCol;
    } else if (norm == "y" || norm == "ym" || norm == "ymeters") {
      mappedColumn = &mapping.yCol;
    } else {
      throw std::runtime_error("Unknown trajectory header: " + std::string(headerTokens[col]));
    }
    if (mappedColumn->has_value())
      throw std::runtime_error("Duplicate trajectory header: " + std::string(headerTokens[col]));
    *mappedColumn = col;
  }
  if (mapping.rangeCol && (mapping.xCol || mapping.yCol))
    throw std::runtime_error("Trajectory must use range or x/y columns, not both");
  return mapping;
}

}  // namespace

TargetPoint parseTargetPoint(std::string_view text) {
  text = trimRecord(text);
  auto tokens = splitDelimited(text, ", \t;");
  if (tokens.size() < 2U || tokens.size() > 3U) {
    throw std::runtime_error(
        "Invalid target point format. Expected '<range>,<depth>' or "
        "'<range>,<depth>,<time>', got: '" +
        std::string(text) + "'");
  }

  const double r = requireDouble(tokens[0], "target range");
  const double z = requireDouble(tokens[1], "target depth");
  const double t = (tokens.size() == 3U)
                       ? requireDouble(tokens[2], "target time")
                       : 0.0;

  if (!std::isfinite(r) || r < 0.0) {
    throw std::runtime_error("Target range must be non-negative, got: " +
                             std::to_string(r));
  }
  if (!std::isfinite(z)) {
    throw std::runtime_error("Target depth must be finite, got: " +
                             std::to_string(z));
  }
  return TargetPoint{.rangeMeters = r, .depthMeters = z, .timeSeconds = t};
}

TargetTrajectory parseTrajectoryCsv(std::istream& is) {
  TargetTrajectory trajectory;
  std::string line;
  std::size_t lineNumber = 0U;
  std::size_t validStepIndex = 0U;

  bool headerDetected = false;
  ParsedColumnMapping columnMapping;
  bool headerMappingActive = false;
  std::size_t headerColumnCount = 0U;

  while (std::getline(is, line)) {
    ++lineNumber;
    std::string_view sv = trimRecord(line);
    if (trim(sv).empty()) continue;
    if (sv.starts_with('#') || sv.starts_with("//") || sv.starts_with('!')) {
      continue;
    }

    auto tokens = splitDelimited(sv, ", \t;");
    if (tokens.empty()) continue;

    // Check if this line is a header row
    if (!headerDetected && trajectory.empty()) {
      double testVal{};
      if (!tryParseDouble(tokens[0], testVal)) {
        // Line starts with non-numeric token: treat as header
        headerDetected = true;
        columnMapping = matchHeaderColumns(tokens);
        if (!columnMapping.isValid())
          throw std::runtime_error("Trajectory header requires depth and range or x/y columns");
        headerMappingActive = true;
        headerColumnCount = tokens.size();
        continue;
      }
    }

    double r = 0.0;
    double z = 0.0;
    double t = 0.0;

    if (headerMappingActive) {
      if (tokens.size() != headerColumnCount)
        throw std::runtime_error("Trajectory row does not match its header column count at line " +
                                 std::to_string(lineNumber));
      if (columnMapping.rangeCol.has_value()) {
        const std::size_t col = *columnMapping.rangeCol;
        if (col >= tokens.size()) {
          throw std::runtime_error("Line " + std::to_string(lineNumber) +
                                   " missing range column");
        }
        r = requireDouble(tokens[col], "range");
      } else if (columnMapping.xCol.has_value() &&
                 columnMapping.yCol.has_value()) {
        const std::size_t colX = *columnMapping.xCol;
        const std::size_t colY = *columnMapping.yCol;
        if (colX >= tokens.size() || colY >= tokens.size()) {
          throw std::runtime_error("Line " + std::to_string(lineNumber) +
                                   " missing x/y columns");
        }
        const double x = requireDouble(tokens[colX], "x");
        const double y = requireDouble(tokens[colY], "y");
        r = std::hypot(x, y);
      }

      const std::size_t colZ = *columnMapping.depthCol;
      if (colZ >= tokens.size()) {
        throw std::runtime_error("Line " + std::to_string(lineNumber) +
                                 " missing depth column");
      }
      z = requireDouble(tokens[colZ], "depth");

      if (columnMapping.timeCol.has_value()) {
        const std::size_t colT = *columnMapping.timeCol;
        if (colT >= tokens.size()) {
          throw std::runtime_error("Line " + std::to_string(lineNumber) +
                                   " missing time column");
        }
        t = requireDouble(tokens[colT], "time");
      } else {
        t = static_cast<double>(validStepIndex);
      }
    } else {
      if (tokens.size() < 2U || tokens.size() > 3U) {
        throw std::runtime_error("Trajectory CSV line " + std::to_string(lineNumber) +
                                 " requires exactly range_m,depth_m[,time_s]");
      }
      r = requireDouble(tokens[0], "range");
      z = requireDouble(tokens[1], "depth");
      t = tokens.size() == 3U ? requireDouble(tokens[2], "time")
                              : static_cast<double>(validStepIndex);
    }

    if (!std::isfinite(r) || r < 0.0) {
      throw std::runtime_error("Non-finite or negative target range at line " +
                               std::to_string(lineNumber) + ": " +
                               std::to_string(r));
    }
    if (!std::isfinite(z)) {
      throw std::runtime_error("Non-finite target depth at line " +
                               std::to_string(lineNumber) + ": " +
                               std::to_string(z));
    }

    // Monotonic time validation for multi-point trajectories
    if (!trajectory.empty()) {
      const double prevTime = trajectory.back().timeSeconds;
      if (t <= prevTime) {
        throw std::runtime_error(
            "Trajectory time must be strictly increasing at line " +
            std::to_string(lineNumber) + ": " + std::to_string(t) +
            " <= previous " + std::to_string(prevTime));
      }
    }

    trajectory.push_back(
        TargetPoint{.rangeMeters = r, .depthMeters = z, .timeSeconds = t});
    ++validStepIndex;
  }

  if (trajectory.empty()) {
    throw std::runtime_error(
        "Trajectory input contains no valid data rows.");
  }

  return trajectory;
}

TargetTrajectory readTrajectoryFile(const std::filesystem::path& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open trajectory file: " +
                             path.string());
  }
  return parseTrajectoryCsv(ifs);
}

std::pair<double, double> trajectoryTimeSpan(const TargetTrajectory& traj) {
  if (traj.empty()) {
    throw std::runtime_error("Cannot query time span of an empty trajectory.");
  }
  return {traj.front().timeSeconds, traj.back().timeSeconds};
}

TargetTrajectory resampleTrajectory(const TargetTrajectory& traj,
                                    double maxTimeStepSeconds) {
  if (!std::isfinite(maxTimeStepSeconds))
    throw std::invalid_argument("Trajectory resampling interval must be finite");
  if (traj.size() <= 1U || maxTimeStepSeconds <= 0.0) {
    return traj;
  }

  TargetTrajectory resampled;
  resampled.reserve(traj.size());
  resampled.push_back(traj.front());

  for (std::size_t i = 1U; i < traj.size(); ++i) {
    const auto& prev = traj[i - 1U];
    const auto& curr = traj[i];
    const double dt = curr.timeSeconds - prev.timeSeconds;
    if (!std::isfinite(dt) || dt <= 0.0)
      throw std::invalid_argument("Trajectory resampling requires finite increasing times");
    if (dt > maxTimeStepSeconds && maxTimeStepSeconds > 0.0) {
      const double requestedSteps = std::ceil(dt / maxTimeStepSeconds);
      if (!std::isfinite(requestedSteps) || requestedSteps >=
          std::ldexp(1.0, std::numeric_limits<std::size_t>::digits))
        throw std::invalid_argument("Trajectory resampling count is not representable");
      const auto subSteps = static_cast<std::size_t>(requestedSteps);
      if (subSteps > resampled.max_size() - resampled.size())
        throw std::invalid_argument("Trajectory resampling exceeds container capacity");
      const double stepDt = dt / static_cast<double>(subSteps);
      const double stepDr =
          (curr.rangeMeters - prev.rangeMeters) / static_cast<double>(subSteps);
      const double stepDz =
          (curr.depthMeters - prev.depthMeters) / static_cast<double>(subSteps);
      for (std::size_t s = 1U; s < subSteps; ++s) {
        const double frac = static_cast<double>(s);
        const double time = prev.timeSeconds + stepDt * frac;
        if (time <= resampled.back().timeSeconds || time >= curr.timeSeconds)
          throw std::invalid_argument("Trajectory resampling interval is below time-axis precision");
        resampled.push_back(TargetPoint{
            .rangeMeters = prev.rangeMeters + stepDr * frac,
            .depthMeters = prev.depthMeters + stepDz * frac,
            .timeSeconds = time,
        });
      }
    }
    resampled.push_back(curr);
  }

  return resampled;
}

TargetPoint interpolateTrajectoryAt(
    const TargetTrajectory& traj,
    double timeSeconds) {
  if (traj.empty()) {
    throw std::runtime_error("Cannot interpolate in an empty trajectory.");
  }
  if (!std::isfinite(timeSeconds)) {
    throw std::invalid_argument("interpolateTrajectoryAt requires finite time.");
  }
  if (traj.size() == 1U) {
    TargetPoint pt = traj.front();
    pt.timeSeconds = timeSeconds;
    return pt;
  }

  const double tMin = traj.front().timeSeconds;
  const double tMax = traj.back().timeSeconds;
  if (timeSeconds <= tMin) {
    TargetPoint pt = traj.front();
    pt.timeSeconds = timeSeconds;
    return pt;
  }
  if (timeSeconds >= tMax) {
    TargetPoint pt = traj.back();
    pt.timeSeconds = timeSeconds;
    return pt;
  }

  auto it = std::upper_bound(
      traj.begin(), traj.end(), timeSeconds,
      [](double val, const TargetPoint& pt) {
        return val < pt.timeSeconds;
      });
  const auto prevIt = std::prev(it);
  const double dt = it->timeSeconds - prevIt->timeSeconds;
  if (dt <= 0.0) return *prevIt;
  const double frac = (timeSeconds - prevIt->timeSeconds) / dt;
  return TargetPoint{
      .rangeMeters = prevIt->rangeMeters +
                     frac * (it->rangeMeters - prevIt->rangeMeters),
      .depthMeters = prevIt->depthMeters +
                     frac * (it->depthMeters - prevIt->depthMeters),
      .timeSeconds = timeSeconds,
  };
}

TargetTrajectory sliceTrajectory(
    const TargetTrajectory& traj,
    double startTimeSeconds,
    double endTimeSeconds) {
  if (traj.empty()) {
    throw std::runtime_error("Cannot slice an empty trajectory.");
  }
  if (!std::isfinite(startTimeSeconds) || !std::isfinite(endTimeSeconds) ||
      startTimeSeconds > endTimeSeconds) {
    throw std::invalid_argument(
        "sliceTrajectory requires valid finite [start, end] with start <= end.");
  }

  if (traj.size() == 1U) {
    return traj;
  }

  const double tMin = traj.front().timeSeconds;
  const double tMax = traj.back().timeSeconds;

  // Clamp requested window to trajectory bounds
  const double t0 = std::clamp(startTimeSeconds, tMin, tMax);
  const double t1 = std::clamp(endTimeSeconds, tMin, tMax);

  TargetTrajectory sliced;
  sliced.push_back(interpolateTrajectoryAt(traj, t0));

  for (const auto& pt : traj) {
    if (pt.timeSeconds > t0 && pt.timeSeconds < t1) {
      if (std::abs(pt.timeSeconds - sliced.back().timeSeconds) > 1.0e-9) {
        sliced.push_back(pt);
      }
    }
  }

  if (t1 > t0) {
    auto endPt = interpolateTrajectoryAt(traj, t1);
    if (std::abs(endPt.timeSeconds - sliced.back().timeSeconds) > 1.0e-9) {
      sliced.push_back(endPt);
    }
  }

  return sliced;
}

std::vector<double> parseDoubleList(std::string_view text) {
  text = trimRecord(text);
  auto tokens = splitDelimited(text, ", \t;");
  std::vector<double> values;
  values.reserve(tokens.size());
  for (auto tok : tokens) {
    values.push_back(requireDouble(tok, "double list item"));
  }
  return values;
}

ReceiverArrayConfig parseArrayConfig(std::string_view depthsText) {
  auto depths = parseDoubleList(depthsText);
  if (depths.empty()) {
    throw std::runtime_error("Array depths list cannot be empty.");
  }
  if (depths.size() == 1U) {
    return ReceiverArrayConfig::single(depths.front());
  }
  return ReceiverArrayConfig::vla(std::move(depths));
}

ReceiverArrayConfig readArrayConfigFile(const std::filesystem::path& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open array config file: " +
                             path.string());
  }
  std::string content((std::istreambuf_iterator<char>(ifs)),
                      std::istreambuf_iterator<char>());
  return parseArrayConfig(content);
}

}  // namespace swift_ray::trajectory
