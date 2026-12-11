#include "swift_ray/grid/ray_writer.hpp"

#include "whole_ray_projection.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>

#include "swift_ray/core/error.hpp"
#include "swift_ray/grid/ray_prefix_writer.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;
namespace {

void requireFinite(double value, const char* label) {
  if (!std::isfinite(value)) {
    throw ValidationError(std::string(label) + " must be finite");
  }
}

std::int32_t checkedOriginInt32(std::size_t value, const char* label) {
  if (value >
      static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw ValidationError(std::string(label) + " exceeds the RAY int32 limit");
  }
  return static_cast<std::int32_t>(value);
}

}  // namespace

RayWriter::RayWriter(std::filesystem::path outputPath, std::string title,
                     const SimulationCase& simulation, double frequency,
                     std::vector<double> launchAngles)
    : outputPath_(std::move(outputPath)),
      temporaryPath_(outputPath_.string() + ".tmp"),
      simulation_(simulation),
      frequency_(frequency),
      launchAngles_(std::move(launchAngles)),
      projector_(simulation.environment()) {
  if (simulation_.runMode() != SimulationRunMode::RayTrace) {
    throw ValidationError("ray writer requires ray-trace run mode");
  }
  requireFinite(frequency_, "R product frequency");
  if (frequency_ <= 0.0) {
    throw ValidationError("R product frequency must be positive");
  }
  if (simulation_.frequencies().size() != 1U) {
    throw ValidationError(
        "multi-frequency R products have no defined "
        "output schema");
  }
  if (frequency_ != simulation_.frequencies().values().front()) {
    throw ValidationError(
        "R product frequency does not match the "
        "single simulation frequency");
  }
  output_.open(temporaryPath_, std::ios::out | std::ios::trunc);
  if (!output_.is_open()) {
    throw SwiftRayError("unable to open temporary ray output: " +
                       temporaryPath_.string());
  }
  if (launchAngles_.empty()) {
    launchAngles_ = simulation_.launchFanPlan().launchAngles;
  }
  if (launchAngles_.empty()) {
    throw ValidationError("R writer requires at least one launch angle");
  }
  static_cast<void>(
      checkedOriginInt32(launchAngles_.size(), "RAY launch-angle count"));
  static_cast<void>(
      checkedOriginInt32(simulation_.sourceCount(), "RAY source count"));
  title.insert(0U, "BELLHOP- ");
  if (title.size() > 70U) {
    title.resize(70U);
  }
  // BELLHOP ReadEnvironmentBell ray-file header: NSx NSy NSz on one line
  // (always `1 1 NSz` in 2-D RayReuse runs).
  output_ << std::setprecision(std::numeric_limits<double>::max_digits10)
          << '\'' << title << "'\n"
          << frequency_ << '\n'
          << "1 1 " << simulation_.sourceCount() << '\n'
          << launchAngles_.size() << " 1\n"
          << simulation_.environment().seaSurface().depth() << '\n'
          << simulation_.environment().seabed().depth() << '\n'
          << "'rz'\n";
  if (!output_) {
    throw SwiftRayError("failed while writing temporary RAY header");
  }
}

RayWriter::~RayWriter() {
  if (!finalized_) {
    output_.close();
    std::error_code ignored;
    std::filesystem::remove(temporaryPath_, ignored);
  }
}

void RayWriter::appendSource(std::size_t sourceIndex,
                             const RayPathCache& cache) {
  if (finalized_ || sourceIndex != nextSourceIndex_ ||
      sourceIndex >= simulation_.sourceCount()) {
    throw ValidationError("ray writer source order is invalid");
  }
  if (!cache.frozen() || cache.size() != launchAngles_.size()) {
    throw ValidationError(
        "ray writer requires one complete frozen launch fan per source");
  }
  const double topDepth = simulation_.environment().seaSurface().depth();
  const double bottomDepth = simulation_.environment().seabed().depth();
  const Source& source = simulation_.sources()[sourceIndex];
  const auto prepared = cache.empty() ? nullptr : projector_.prepare(frequency_);
  WholeRayProjection projection(ProjectionTail::Full);
  std::vector<std::size_t> prefixScratch;
  std::size_t launchIndex = 0U;
  for (const RayPath& path : cache.paths()) {
    if (path.launchAngle != launchAngles_[launchIndex]) {
      throw ValidationError(
          "ray writer cache launch angles are out of "
          "canonical order");
    }
    const double sourceAmplitude =
        source.amplitude *
        simulation_.sourceBeamPattern().amplitudeForLaunchAngle(
            path.launchAngle);
    const RayFrequencyState& frequencyState =
        projection.project(projector_, *prepared, path, sourceAmplitude);
    const std::size_t prefixPointCount =
        ray_output_detail::terminalPrefixPointCount(path, frequencyState);
    const auto encoded = ray_output_detail::prepareRayPrefix(
        path, prefixPointCount, topDepth, bottomDepth, prefixScratch);
    static_cast<void>(
        checkedOriginInt32(encoded.pointCount, "RAY point count"));
    static_cast<void>(
        checkedOriginInt32(encoded.topBounceCount, "RAY top bounce count"));
    static_cast<void>(checkedOriginInt32(encoded.bottomBounceCount,
                                         "RAY bottom bounce count"));
    output_ << path.launchAngle * (180.0 / std::numbers::pi) << '\n'
            << encoded.pointCount << ' ' << encoded.topBounceCount
            << ' ' << encoded.bottomBounceCount << '\n';
    for (std::size_t i = 0U; i < encoded.pointCount; ++i) {
      const auto& position = path.points[encoded.pointIndex(i)].position;
      output_ << position.range << ' ' << position.depth << '\n';
    }
    ++launchIndex;
  }
  if (!output_) {
    throw SwiftRayError("failed while writing temporary ray output");
  }
  ++nextSourceIndex_;
}

void RayWriter::append(const RayPathCache& cache) { appendSource(0U, cache); }

void RayWriter::finalize() {
  if (finalized_ || nextSourceIndex_ != simulation_.sourceCount()) {
    throw ValidationError("ray writer cannot finalize an incomplete run");
  }
  output_.close();
  if (!output_) {
    throw SwiftRayError("failed to finalize temporary ray output");
  }
  std::error_code error;
  std::filesystem::rename(temporaryPath_, outputPath_, error);
  if (error) {
    throw SwiftRayError("unable to publish ray output: " + error.message());
  }
  finalized_ = true;
}

}  // namespace swift_ray::grid
