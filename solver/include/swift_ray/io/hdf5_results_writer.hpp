#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "swift_ray/core/field/broadband_arrival_workspace.hpp"
#include "swift_ray/core/field/eigenray_hit.hpp"
#include "swift_ray/core/ray/ray_path.hpp"

namespace swift_ray::core {
class ArrivalWorkspace;
class FrequencyWorkspace;
class RayPathCache;
class RayPathSequence;
}
namespace swift_ray::signal { struct TimeSeriesResult; }
namespace swift_ray::grid {
struct ForwardTlResult;
struct ForwardTlBlock;
struct ForwardArrivalResult;
struct ForwardArrivalBlock;
}
namespace swift_ray::trajectory {
struct TrajectoryFieldResult;
struct TrajectoryWaypointResponse;
enum class TlMode;
struct TrajectoryArrivalsResult;
struct ReceiverArrayConfig;
struct TargetPoint;
struct TargetWaypointArrivals;
}

namespace swift_ray::io {

struct ResultInputFile {
  std::string path;
  std::string sha256;
  std::vector<uint8_t> snapshot;
};

struct ResultRunContext {
  std::string runId;
  std::map<std::string, std::string> metadata;
  std::map<std::string, std::string> inputs;
  std::map<std::string, ResultInputFile> inputFiles;
  std::map<std::string, std::set<std::string>> inputRoles;
  std::map<std::string, std::vector<double>> numerics;
  std::map<std::string, std::string> emission;
  std::map<std::string, std::vector<double>> emissionValues;
};

void addResultInput(ResultRunContext&, const std::filesystem::path&,
                    const std::string& role);

struct Hdf5ResultsWriterTestHooks {
  std::function<void()> afterProductCreated;
  std::function<void()> duringBlockWrite;
};

class Hdf5ResultsWriter {
 public:
  explicit Hdf5ResultsWriter(const std::filesystem::path&,
                             const ResultRunContext& = {},
                             Hdf5ResultsWriterTestHooks = {});
  ~Hdf5ResultsWriter();
  Hdf5ResultsWriter(const Hdf5ResultsWriter&) = delete;
  Hdf5ResultsWriter& operator=(const Hdf5ResultsWriter&) = delete;

  std::size_t beginGridTl(const grid::ForwardTlResult&,
                          const std::vector<double>& sourceDepths,
                          const std::vector<double>& sourceAmplitudes,
                          const std::vector<double>& frequencies);
  void writeGridTlBlock(std::size_t, const grid::ForwardTlBlock&);
  void writeGridTlWorkspace(std::size_t product, const core::SimulationCase& simulation,
                            std::size_t sourceIndex, std::size_t frequencyIndex,
                            const core::FrequencyWorkspace& workspace);
  std::size_t beginGridArr(const grid::ForwardArrivalResult&,
                           const std::vector<double>& sourceDepths,
                           const std::vector<double>& sourceAmplitudes,
                           const std::vector<double>& frequencies);
  void writeGridArrivalBlock(std::size_t, const grid::ForwardArrivalBlock&);
  void writeGridArrivalWorkspace(
      std::size_t product, const core::SimulationCase& simulation,
      std::size_t sourceIndex, std::size_t frequencyIndex,
      const core::ArrivalWorkspace& workspace);
  void writeGridArrivalWorkspace(
      std::size_t product, const core::SimulationCase& simulation,
      std::size_t sourceIndex, std::size_t frequencyIndex,
      core::BroadbandArrivalWorkspace::FrequencyView workspace);
  // Retained column capacity. Per-ray metadata and HDF5 internal
  // allocations are outside this counter.
  [[nodiscard]] std::size_t gridWriteBufferCapacityBytes() const noexcept;
  void writeTrajectoryField(const trajectory::TrajectoryFieldResult&,
                            const trajectory::ReceiverArrayConfig&);
  // Append consecutive waypoints in exactly the declared axis order. Blocks
  // borrow their responses only for the duration of appendTrajectoryField.
  void beginTrajectoryField(trajectory::TlMode,
                            const std::vector<trajectory::TargetPoint>& waypoints,
                            const trajectory::ReceiverArrayConfig&,
                            const std::vector<double>& frequencies);
  void appendTrajectoryField(std::span<const trajectory::TrajectoryWaypointResponse>);
  void endTrajectoryField();
  void writeTrajectoryArrivals(const trajectory::TrajectoryArrivalsResult&,
                               const trajectory::ReceiverArrayConfig&,
                               const std::vector<double>& frequencies);
  // The same product written in blocks of waypoints (in order), so the arrivals of a block can be released once
  // written; writeTrajectoryArrivals is begin, one append of the whole result, end.
  void beginTrajectoryArrivals(const std::string& beamConfiguration,
                               const std::vector<trajectory::TargetPoint>& waypoints,
                               const trajectory::ReceiverArrayConfig&, const std::vector<double>& frequencies);
  void appendTrajectoryArrivals(std::span<const trajectory::TargetWaypointArrivals> block);
  void endTrajectoryArrivals();
  void writeBatchField(const trajectory::TrajectoryFieldResult& result,
                       const trajectory::ReceiverArrayConfig& array) {
    writeTrajectoryField(result, array);
  }
  void writeBatchArrivals(const trajectory::TrajectoryArrivalsResult& result,
                          const trajectory::ReceiverArrayConfig& array,
                          const std::vector<double>& frequencies) {
    writeTrajectoryArrivals(result, array, frequencies);
  }
  void writeTimeSeriesElement(const swift_ray::signal::TimeSeriesResult&,
                              std::size_t elementIndex);
  void writeRays(
      std::span<const swift_ray::core::RayPath>, std::size_t sourceIndex,
      std::size_t frequencyIndex, std::size_t fanIndex,
      const std::vector<std::pair<std::size_t, swift_ray::core::EigenrayHit>>& hits = {},
      bool eigenray = false);
  // Register a source's frozen geometry for one solve and write frequency zero.
  void beginFrozenEigenrays(
      const core::RayPathCache&, std::size_t sourceIndex,
      const std::vector<std::pair<std::size_t, core::EigenrayHit>>& hits);
  void beginFrozenEigenrays(
      core::RayPathSequence, std::size_t sourceIndex,
      const std::vector<std::pair<std::size_t, core::EigenrayHit>>& hits);
  // Append consecutive frequencies of the registered source, with their own
  // hit tables and product paths to the previously written geometry.
  void writeEigenrayFrequency(
      std::size_t sourceIndex, std::size_t frequencyIndex,
      const std::vector<std::pair<std::size_t, core::EigenrayHit>>& hits);
  void setProductAttribute(std::size_t productIndex, const std::string& name,
                           const std::string& value);
  void setDiagnostic(const std::string& name, double value);
  void finalize();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace swift_ray::io
