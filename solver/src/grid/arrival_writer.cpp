#include "swift_ray/grid/arrival_writer.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <system_error>
#include <vector>

#include "swift_ray/core/error.hpp"
#include "swift_ray/grid/ascii_number.hpp"
#include "swift_ray/core/field/real_arrival.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;
namespace {
void checkArrivalsMode(const SimulationCase& simulation) {
  if (simulation.runMode() != SimulationRunMode::Arrivals)
    throw ValidationError("ARR writer requires arrivals mode");
}

void checkFrequency(const SimulationCase& simulation, double frequency) {
  if (frequency <= 0.0 ||
      std::find(simulation.frequencies().values().begin(),
                simulation.frequencies().values().end(),
                frequency) == simulation.frequencies().values().end()) {
    throw ValidationError("ARR workspace metadata does not match simulation");
  }
}
float checkedFloat32(double value, std::string_view quantity) {
  if (!std::isfinite(value) ||
      std::abs(value) > static_cast<double>(std::numeric_limits<float>::max()))
    throw ValidationError("ARR " + std::string(quantity) + " exceeds float32 range");
  return static_cast<float>(value);
}
float sourceScale(SourceGeometry geometry, double range) {
  if (!std::isfinite(range) || range < 0.0)
    throw ValidationError("ARR receiver range must be finite and non-negative");
  if (geometry == SourceGeometry::Line) {
    return static_cast<float>(4.0 * std::sqrt(std::numbers::pi));
  }
  return range == 0.0 ? 1.0e5F : checkedFloat32(1.0 / std::sqrt(range), "range normalization");
}
template <typename WorkspaceView>
void writeAsciiSourceBlock(std::ofstream& output,
                           const SimulationCase& simulation,
                           const WorkspaceView& workspace) {
  std::size_t maximum = 0U;
  for (std::size_t cell = 0U; cell < workspace.receiverCellCount(); ++cell)
    maximum = std::max(maximum, workspace.cellAt(cell).size());
  output << std::setprecision(std::numeric_limits<float>::max_digits10)
         << maximum << '\n';
  const float radiansToDegrees = static_cast<float>(180.0 / std::numbers::pi);
  std::string buffer;
  buffer.reserve(1U << 17U);
  const auto flush = [&] {
    output.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    buffer.clear();
  };
  for (std::size_t d = 0U; d < workspace.depthCount(); ++d)
    for (std::size_t r = 0U; r < workspace.rangeCount(); ++r) {
      const auto arrivals = workspace.arrivalsAt(d, r);
      const float scale = sourceScale(simulation.sourceGeometry(),
                                      simulation.receivers().ranges()[r]);
      appendInteger(buffer, arrivals.size());
      buffer.push_back('\n');
      for (const Arrival& a : arrivals) {
        const auto real = realArrivalParameters(
            static_cast<double>(scale) * a.amplitude, a.phaseRadians,
            a.delaySeconds, workspace.frequency());
        appendGeneral9(buffer, checkedFloat32(real.amplitude, "normalized amplitude"));
        buffer.push_back(' ');
        appendGeneral9(buffer, checkedFloat32(static_cast<double>(radiansToDegrees) * real.phaseRadians, "phase degrees"));
        buffer.push_back(' ');
        appendGeneral9(buffer, real.delaySeconds);
        buffer.append(" 0 ");
        appendGeneral9(buffer, a.sourceDeclinationDegrees);
        buffer.push_back(' ');
        appendGeneral9(buffer, a.receiverDeclinationDegrees);
        buffer.push_back(' ');
        appendInteger(buffer, a.topBounceCount);
        buffer.push_back(' ');
        appendInteger(buffer, a.bottomBounceCount);
        buffer.push_back('\n');
      }
      if (buffer.size() >= (1U << 16U)) flush();
    }
  flush();
}
void writeAsciiHeader(std::ofstream& output, std::string_view title,
                      const SimulationCase& simulation, double frequency) {
  static_cast<void>(title);
  // BELLHOP ArrMod/ReadEnvironmentBell header: '2D', frequency, then one line
  // per axis holding the count followed by the values (NSz Sz(1:NSz) here).
  output << "'2D'\n"
         << std::setprecision(std::numeric_limits<double>::max_digits10)
         << frequency << '\n'
         << simulation.sourceCount();
  for (const Source& source : simulation.sources())
    output << ' ' << source.depth;
  output << '\n' << simulation.receivers().depthCount();
  for (double d : simulation.receivers().depths()) output << ' ' << d;
  output << '\n' << simulation.receivers().rangeCount();
  for (double r : simulation.receivers().ranges()) output << ' ' << r;
  output << '\n';
}
}  // namespace

ArrivalWriter::ArrivalWriter(std::filesystem::path outputPath,
                             std::string title,
                             const SimulationCase& simulation, double frequency,
                             ArrivalWriterTestHooks testHooks)
    : outputPath_(std::move(outputPath)),
      temporaryPath_(outputPath_.string() + ".tmp"),
      simulation_(simulation),
      frequency_(frequency) {
  checkArrivalsMode(simulation_);
  checkFrequency(simulation_, frequency_);
  output_.open(temporaryPath_, std::ios::out | std::ios::trunc);
  if (!output_) {
    throw SwiftRayError("unable to open temporary ARR output: " +
                       temporaryPath_.string());
  }
  try {
    if (testHooks.afterTemporaryOpen) testHooks.afterTemporaryOpen();
    writeAsciiHeader(output_, title, simulation_, frequency_);
    if (!output_) {
      throw SwiftRayError("failed while writing temporary ARR header");
    }
  } catch (...) {
    static_cast<void>(discardTemporary());
    throw;
  }
}

ArrivalWriter::~ArrivalWriter() {
  if (!published_) static_cast<void>(discardTemporary());
}

template <typename WorkspaceView>
void appendArrivalSource(std::ofstream& output,
                         const SimulationCase& simulation, double frequency,
                         std::size_t sourceIndex,
                         std::size_t& nextSourceIndex,
                         const WorkspaceView& workspace) {
  if (sourceIndex != nextSourceIndex ||
      sourceIndex >= simulation.sourceCount()) {
    throw ValidationError("ARR writer source order is invalid");
  }
  if (workspace.frequency() != frequency ||
      workspace.depthCount() != simulation.receivers().receiversPerRange() ||
      workspace.rangeCount() != simulation.receivers().rangeCount()) {
    throw ValidationError("ARR workspace metadata does not match simulation");
  }
  writeAsciiSourceBlock(output, simulation, workspace);
  if (!output) throw SwiftRayError("failed while writing temporary ARR output");
  ++nextSourceIndex;
}

void ArrivalWriter::appendSource(std::size_t sourceIndex,
                                 const ArrivalWorkspace& workspace) {
  if (completed_) throw ValidationError("ARR writer is already complete");
  appendArrivalSource(output_, simulation_, frequency_, sourceIndex,
                      nextSourceIndex_, workspace);
}

void ArrivalWriter::appendSource(
    std::size_t sourceIndex,
    BroadbandArrivalWorkspace::FrequencyView frequencyView) {
  if (completed_) throw ValidationError("ARR writer is already complete");
  appendArrivalSource(output_, simulation_, frequency_, sourceIndex,
                      nextSourceIndex_, frequencyView);
}

void ArrivalWriter::complete() {
  if (completed_ || nextSourceIndex_ != simulation_.sourceCount()) {
    throw ValidationError("ARR writer source sequence is incomplete");
  }
  output_.flush();
  if (!output_) throw SwiftRayError("failed while writing temporary ARR output");
  output_.close();
  completed_ = true;
}

void ArrivalWriter::publish() {
  if (!completed_ || published_) {
    throw ValidationError("ARR writer publication state is invalid");
  }
  std::error_code error;
  std::filesystem::rename(temporaryPath_, outputPath_, error);
  if (error) {
    throw SwiftRayError("unable to publish ARR output: " + error.message());
  }
  published_ = true;
}

std::error_code ArrivalWriter::discardTemporary() noexcept {
  output_.close();
  std::error_code error;
  std::filesystem::remove(temporaryPath_, error);
  return error;
}

void ArrivalWriter::finalize() {
  complete();
  publish();
}

void ArrivalWriter::write(const std::filesystem::path& path,
                          std::string_view title,
                          const SimulationCase& simulation,
                          const ArrivalWorkspace& workspace) {
  write(path, title, simulation,
        std::span<const ArrivalWorkspace>(&workspace, 1U));
}
void ArrivalWriter::write(const std::filesystem::path& path,
                          std::string_view title,
                          const SimulationCase& simulation,
                          std::span<const ArrivalWorkspace> sourceWorkspaces) {
  if (sourceWorkspaces.empty()) {
    throw ValidationError(
        "ARR source workspace count must match the simulation sources");
  }
  if (sourceWorkspaces.size() != simulation.sourceCount()) {
    throw ValidationError(
        "ARR source workspace count must match the simulation sources");
  }
  ArrivalWriter writer(path, std::string(title), simulation,
                       sourceWorkspaces.front().frequency());
  for (std::size_t sourceIndex = 0U; sourceIndex < sourceWorkspaces.size();
       ++sourceIndex) {
    writer.appendSource(sourceIndex, sourceWorkspaces[sourceIndex]);
  }
  writer.finalize();
}

BroadbandArrivalWriterSet::BroadbandArrivalWriterSet(
    std::span<const std::filesystem::path> outputPaths, std::string title,
    const SimulationCase& simulation, ArrivalWriterTestHooks testHooks)
    : testHooks_(std::move(testHooks)) {
  if (outputPaths.size() != simulation.frequencies().size()) {
    throw ValidationError(
        "broadband ARR output count must match the simulation frequencies");
  }
  writers_.reserve(outputPaths.size());
  for (std::size_t frequencyIndex = 0U; frequencyIndex < outputPaths.size();
       ++frequencyIndex) {
    writers_.push_back(std::make_unique<ArrivalWriter>(
        outputPaths[frequencyIndex], title, simulation,
        simulation.frequencies().values()[frequencyIndex]));
  }
}

void BroadbandArrivalWriterSet::appendSource(
    std::size_t sourceIndex, const BroadbandArrivalWorkspace& workspace) {
  if (workspace.frequencyCount() != writers_.size()) {
    throw ValidationError(
        "broadband ARR workspace frequency count does not match writers");
  }
  appendSourceBatch(sourceIndex, 0U, workspace);
}

void BroadbandArrivalWriterSet::appendSourceBatch(
    std::size_t sourceIndex, std::size_t firstFrequencyIndex,
    const BroadbandArrivalWorkspace& workspace) {
  if (finalized_) throw ValidationError("broadband ARR writer is finalized");
  if (firstFrequencyIndex > writers_.size() ||
      workspace.frequencyCount() > writers_.size() - firstFrequencyIndex) {
    throw ValidationError("broadband ARR batch is outside writer frequency range");
  }
  for (std::size_t lane = 0U; lane < workspace.frequencyCount(); ++lane) {
    writers_[firstFrequencyIndex + lane]->appendSource(
        sourceIndex, workspace.frequencyView(lane));
  }
}

void BroadbandArrivalWriterSet::finalize() {
  if (finalized_) throw ValidationError("broadband ARR writer is finalized");
  std::vector<std::filesystem::path> backups(writers_.size());
  std::vector<bool> backupStaged(writers_.size(), false);
  std::size_t publishedCount = 0U;
  try {
    // Complete every frequency while all outputs are still private. This is
    // intentionally inside the rollback boundary: an incomplete source
    // sequence or an I/O failure must remove every temporary immediately,
    // even if the writer set remains alive after finalize() throws.
    for (const auto& writer : writers_) writer->complete();

    // Preserve any pre-existing complete set so rollback never destroys it.
    for (std::size_t index = 0U; index < writers_.size(); ++index) {
      const auto& finalPath = writers_[index]->outputPath_;
      std::error_code existsError;
      const bool exists = std::filesystem::exists(finalPath, existsError);
      if (existsError) {
        throw SwiftRayError("unable to inspect ARR output: " +
                           existsError.message());
      }
      if (!exists) continue;
      std::error_code typeError;
      const bool regular =
          std::filesystem::is_regular_file(finalPath, typeError);
      if (typeError || !regular) {
        throw SwiftRayError("ARR output target is not a regular file: " +
                           finalPath.string());
      }
      backups[index] = finalPath.string() + ".broadband-backup";
      if (std::filesystem::exists(backups[index])) {
        throw SwiftRayError("ARR publication backup already exists: " +
                           backups[index].string());
      }
      std::filesystem::rename(finalPath, backups[index]);
      backupStaged[index] = true;
    }
    for (std::size_t index = 0U; index < writers_.size(); ++index) {
      if (testHooks_.beforeFrequencyPublish) {
        testHooks_.beforeFrequencyPublish(index);
      }
      writers_[index]->publish();
      ++publishedCount;
    }
    for (std::size_t index = 0U; index < backups.size(); ++index) {
      if (backupStaged[index]) {
        std::error_code ignored;
        std::filesystem::remove(backups[index], ignored);
      }
    }
    finalized_ = true;
  } catch (...) {
    const std::exception_ptr publicationFailure = std::current_exception();
    std::string rollbackErrors;
    const auto recordRollbackError = [&](std::string message,
                                         const std::error_code& error) {
      if (!error) return;
      if (!rollbackErrors.empty()) rollbackErrors += "; ";
      rollbackErrors += std::move(message) + ": " + error.message();
    };
    for (std::size_t index = 0U; index < publishedCount; ++index) {
      std::error_code error;
      std::filesystem::remove(writers_[index]->outputPath_, error);
      recordRollbackError("unable to remove published ARR output", error);
    }
    for (std::size_t index = 0U; index < backups.size(); ++index) {
      if (backupStaged[index]) {
        std::error_code error;
        std::filesystem::rename(backups[index], writers_[index]->outputPath_,
                                error);
        recordRollbackError("unable to restore ARR output backup", error);
      }
    }
    for (const auto& writer : writers_) {
      recordRollbackError("unable to remove temporary ARR output",
                          writer->discardTemporary());
    }
    if (!rollbackErrors.empty()) {
      throw SwiftRayError("ARR publication rollback incomplete: " +
                         rollbackErrors);
    }
    std::rethrow_exception(publicationFailure);
  }
}
}  // namespace swift_ray::grid
