#pragma once

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <memory>
#include <numbers>
#include <span>
#include <sstream>
#include "swift_ray/grid/eigenray_solver.hpp"
#include "swift_ray/core/ray_fan_tracer.hpp"
#include "swift_ray/grid/command_line.hpp"
#include "swift_ray/io/output_publication.hpp"
#include "swift_ray/io/file_digest.hpp"
#include "swift_ray/grid/shd_writer.hpp"
#include "swift_ray/grid/arrival_writer.hpp"
#include "swift_ray/grid/ray_writer.hpp"
#include "swift_ray/grid/eigenray_writer.hpp"
#include "swift_ray/io/hdf5_results_writer.hpp"
#include "../io/async_hdf5_thread.hpp"
#include "swift_ray/io/environment_parser.hpp"
#include "swift_ray/grid/forward_arrival_pipeline.hpp"
#include "swift_ray/grid/forward_tl_pipeline.hpp"

namespace swift_ray::grid {

using swift_ray::io::AsyncHdf5Thread;

// Container-independent frequency/source blocks. All formats share the caller's
// solver dispatch; only this sink converts the scientific representation.
class GridResultWriter {
 public:
  GridResultWriter(const swift_ray::io::ParsedEnvironment& parsed,
      const swift_ray::grid::CommandLineOptions& options,
      swift_ray::io::OutputPublication& publication,
      std::span<const std::string_view> arguments)
      : parsed_(parsed), publication_(publication), reuse_(options.executionMode == swift_ray::grid::ExecutionMode::Reuse), canonicalPhase_(options.canonicalWkbSourcePhase) {
    const auto& sim = parsed.simulationCase;
    const auto selected = [&](OutputFormat format) {
      return std::find(options.outputFormats.begin(), options.outputFormats.end(), format) != options.outputFormats.end();
    };
    origin_ = selected(OutputFormat::Origin);
    originStage_ = selected(OutputFormat::Hdf5) ? 2U : 1U;
    if (selected(OutputFormat::Hdf5)) {
      swift_ray::io::ResultRunContext context;
      context.runId = std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
      std::ostringstream command;
      for (auto arg : arguments) command << std::quoted(std::string(arg)) << ' ';
      context.metadata = {{"command", command.str()}, {"title", parsed.title},
          {"program_version", SWIFT_RAY_VERSION},
          {"compiler", __VERSION__},
          {"input_hash_algorithm", "sha256"},
          {"selector", sim.fieldComponent() == swift_ray::core::FieldComponent::Pressure ? "P" : sim.fieldComponent() == swift_ray::core::FieldComponent::Vertical ? "V" : "H"},
          {"effective_trace_workers", std::to_string(swift_ray::core::RayFanTracer::effectiveWorkerCount(
              sim.launchFanPlan().launchAngleCount, options.traceWorkerCount))},
          {"computation_mapping", "direct"},
          {"execution_mode", options.executionMode == swift_ray::grid::ExecutionMode::Reuse ? "reuse" : "nonreuse"},
          {"reuse_mode", options.reuseParallelism == swift_ray::grid::ReuseParallelism::Serial ? "serial" : options.reuseParallelism == swift_ray::grid::ReuseParallelism::Frequency ? "frequency" : "range"},
          {"launch_angle_arithmetic", sim.launchFan().angleArithmetic == swift_ray::core::LaunchAngleArithmetic::ReferenceDegreeSubtab ? "reference" : "fma"},
          {"launch_angle_count_policy", sim.launchFan().countPolicy == swift_ray::core::LaunchAngleCountPolicy::Automatic ? "auto" : "input"},
          {"fan_mapping", "all source/frequency blocks use the recorded launch_angles_rad; nonreuse retraces the same fan"},
          {"requested_trace_workers", std::to_string(options.traceWorkerCount)},
          {"requested_reuse_workers", std::to_string(options.reuseWorkerCount)},
          {"run_mode", sim.runMode() == swift_ray::core::SimulationRunMode::RayTrace ? "R" : sim.runMode() == swift_ray::core::SimulationRunMode::Eigenray ? "E" : "grid"},
          {"beam_family", sim.beamFamily() == swift_ray::core::BeamFamily::CervenyGaussian ? (sim.cervenyCoordinateSystem() == swift_ray::core::CervenyCoordinateSystem::RayCentered ? "R" : "C") : sim.beamFamily() == swift_ray::core::BeamFamily::GeometricHat ? (sim.cervenyCoordinateSystem() == swift_ray::core::CervenyCoordinateSystem::RayCentered ? "g" : "G") : sim.beamFamily() == swift_ray::core::BeamFamily::GeometricGaussian ? "B" : "S"},
          {"coordinates", sim.cervenyCoordinateSystem() == swift_ray::core::CervenyCoordinateSystem::RayCentered ? "ray_centered" : "cartesian"},
          {"curvature", sim.traceCurvatureMode() == swift_ray::core::BoundaryCurvatureMode::Standard ? "standard" : sim.traceCurvatureMode() == swift_ray::core::BoundaryCurvatureMode::Double ? "double" : "zero"},
          {"source_geometry", sim.sourceGeometry() == swift_ray::core::SourceGeometry::Point ? "point" : "line"}};
      context.metadata.insert(options.configurationMetadata.begin(), options.configurationMetadata.end());
      context.numerics = {{"launch_angles_rad", sim.launchFanPlan().launchAngles},
          {"requested_N", {static_cast<double>(sim.launchFan().explicitLaunchAngleCount.value_or(0))}},
          {"actual_N", {static_cast<double>(sim.launchFanPlan().launchAngleCount)}},
          {"effective_h_m", {sim.integrator().stepLength}},
          {"design_frequency_hz", {sim.launchFanPlan().designFrequency}},
          {"frequencies_hz", sim.frequencies().values()},
          {"epsilon_multiplier", {parsed.beam.epsilonMultiplier}},
          {"loop_range_m", {parsed.beam.loopRange}},
          {"output_queue_capacity", {static_cast<double>(options.outputQueueCapacity)}}};
      if (sim.launchFan().inputDegreeBounds)
        context.numerics["input_degree_bounds"] = {sim.launchFan().inputDegreeBounds->minimum,sim.launchFan().inputDegreeBounds->maximum};
      const std::filesystem::path environment(options.fileRoot + ".env");
      swift_ray::io::addResultInput(context, environment, "environment");
      for (const auto& path : swift_ray::io::environmentInputs(environment))
        if (std::filesystem::canonical(path) != std::filesystem::canonical(environment))
          swift_ray::io::addResultInput(context, path, "environment_dependency");
      for (const auto& path : options.configurationInputs)
        swift_ray::io::addResultInput(context, path, "configuration");
      const std::size_t asyncComputeWorkers = [&]() -> std::size_t {
        if (swift_ray::core::isTransmissionLossMode(sim.runMode())) {
          if (options.executionMode == swift_ray::grid::ExecutionMode::NonReuse) {
            return options.traceWorkerCount;
          }
          return options.reuseParallelism == swift_ray::grid::ReuseParallelism::Serial
                     ? 1U
                     : options.reuseWorkerCount;
        }
        if (sim.runMode() == swift_ray::core::SimulationRunMode::Arrivals &&
            options.executionMode == swift_ray::grid::ExecutionMode::Reuse &&
            options.reuseParallelism == swift_ray::grid::ReuseParallelism::Range) {
          return options.reuseWorkerCount;
        }
        return 1U;
      }();
      const std::size_t deliverableWriteBatches =
          (swift_ray::core::isTransmissionLossMode(sim.runMode()) ||
           sim.runMode() == swift_ray::core::SimulationRunMode::Arrivals)
              ? sim.frequencies().size()
              : 1U;
      const bool useAsyncHdf5 = swift_ray::io::shouldUseAsyncHdf5(
          true, asyncComputeWorkers, deliverableWriteBatches);
      auto initHdf5 = [&] {
        hdf5_ = std::make_unique<swift_ray::io::Hdf5ResultsWriter>(publication.stage(1), context);
        std::vector<double> depths, amplitudes;
        for (const auto& source : sim.sources()) { depths.push_back(source.depth); amplitudes.push_back(source.amplitude); }
        if (swift_ray::core::isTransmissionLossMode(sim.runMode())) {
          swift_ray::grid::ForwardTlResult header{.receivers=sim.receivers(),.runMode=sim.runMode(),
            .selector=sim.fieldComponent(),.beamFamily=sim.beamFamily(),
            .coordinates=sim.cervenyCoordinateSystem(),.sourceGeometry=sim.sourceGeometry()};
          product_ = hdf5_->beginGridTl(header, depths, amplitudes, sim.frequencies().values());
        } else if (sim.runMode() == swift_ray::core::SimulationRunMode::Arrivals) {
          swift_ray::grid::ForwardArrivalResult header{.receivers=sim.receivers(),.runMode=sim.runMode(),
            .beamFamily=sim.beamFamily(),.coordinates=sim.cervenyCoordinateSystem(),.sourceGeometry=sim.sourceGeometry()};
          product_ = hdf5_->beginGridArr(header, depths, amplitudes, sim.frequencies().values());
        }
      };
      if (useAsyncHdf5) {
        asyncHdf5_ = std::make_unique<AsyncHdf5Thread>();
        try {
          asyncHdf5_->runSync(initHdf5);
        } catch (...) {
          asyncHdf5_->shutdownWithCleanup([this] { hdf5_.reset(); });
          throw;
        }
      } else {
        initHdf5();
      }
    }
    if (origin_ && swift_ray::core::isTransmissionLossMode(sim.runMode())) {
      shd_ = std::make_unique<swift_ray::grid::ShdFrequencyWriter>(publication.stage(originStage_), parsed.title, sim);
    }
  }
  ~GridResultWriter() {
    if (asyncHdf5_) {
      asyncHdf5_->shutdownWithCleanup([this] { hdf5_.reset(); });
    }
  }
  GridResultWriter(const GridResultWriter&) = delete;
  GridResultWriter& operator=(const GridResultWriter&) = delete;
  void writeFrequency(std::size_t fi, const swift_ray::core::FrequencyWorkspace& first,
      std::span<const swift_ray::core::FrequencyWorkspace> rest) {
    // Rotation is applied once to a bounded copy shared by every container.
    // Legacy output consumes the original workspaces without arithmetic changes.
    if (canonicalPhase_) {
      std::vector<swift_ray::core::FrequencyWorkspace> adjusted;
      adjusted.reserve(rest.size() + 1U);
      adjusted.push_back(first);
      adjusted.insert(adjusted.end(), rest.begin(), rest.end());
      const std::complex<double> phase{std::numbers::sqrt2 / 2.0, -std::numbers::sqrt2 / 2.0};
      for (auto& workspace : adjusted)
        for (auto& value : workspace.pressure()) value *= phase;
      writeFrequencyValues(fi, adjusted.front(), std::span<const swift_ray::core::FrequencyWorkspace>(adjusted).subspan(1));
    } else writeFrequencyValues(fi, first, rest);
  }
  void writeFrequency(std::size_t fi, std::span<const swift_ray::core::FrequencyWorkspace> workspaces) {
    if (workspaces.empty()) throw std::invalid_argument("empty TL frequency block");
    writeFrequency(fi, workspaces.front(), workspaces.subspan(1));
  }
  void writeFrequencyAsync(std::size_t fi, std::vector<swift_ray::core::FrequencyWorkspace>&& workspaces) {
    if (workspaces.empty()) throw std::invalid_argument("empty TL frequency block");
    if (canonicalPhase_) {
      const std::complex<double> phase{std::numbers::sqrt2 / 2.0, -std::numbers::sqrt2 / 2.0};
      for (auto& workspace : workspaces)
        for (auto& value : workspace.pressure()) value *= phase;
    }
    if (shd_) {
      shd_->writeFrequency(fi, workspaces.front(),
                           std::span<const swift_ray::core::FrequencyWorkspace>(workspaces).subspan(1U));
    }
    if (!hdf5_) return;
    if (!asyncHdf5_) {
      for (std::size_t si = 0U; si < workspaces.size(); ++si) {
        hdf5_->writeGridTlWorkspace(product_, parsed_.simulationCase, si, fi, workspaces[si]);
      }
      return;
    }
    auto owned = std::make_shared<std::vector<swift_ray::core::FrequencyWorkspace>>(std::move(workspaces));
    asyncHdf5_->submitWrite([this, fi, owned = std::move(owned)]() mutable {
      for (std::size_t si = 0U; si < owned->size(); ++si) {
        hdf5_->writeGridTlWorkspace(product_, parsed_.simulationCase, si, fi, (*owned)[si]);
      }
      owned.reset();
    });
  }
  void writeArrivals(std::size_t fi, const std::vector<swift_ray::core::ArrivalWorkspace>& workspaces) {
    if (origin_) swift_ray::grid::ArrivalWriter::write(publication_.stage(originStage_+fi),parsed_.title,parsed_.simulationCase,workspaces);
    if (hdf5_) {
      auto writeSync = [&] {
        for (std::size_t si = 0U; si < workspaces.size(); ++si)
          hdf5_->writeGridArrivalWorkspace(product_, parsed_.simulationCase, si, fi, workspaces[si]);
      };
      if (asyncHdf5_) asyncHdf5_->runSync(writeSync);
      else writeSync();
    }
  }
  void writeFusedArrivalsAsync(std::size_t si, std::size_t firstFrequencyIndex,
      swift_ray::core::BroadbandArrivalWorkspace&& workspace) {
    if (!hdf5_) return;
    if (!asyncHdf5_) {
      for (std::size_t lane = 0U; lane < workspace.frequencyCount(); ++lane) {
        hdf5_->writeGridArrivalWorkspace(product_, parsed_.simulationCase, si,
                                         firstFrequencyIndex + lane, workspace.frequencyView(lane));
      }
      return;
    }
    auto owned = std::make_shared<swift_ray::core::BroadbandArrivalWorkspace>(std::move(workspace));
    asyncHdf5_->submitWrite([this, si, firstFrequencyIndex, owned = std::move(owned)]() mutable {
      for (std::size_t lane = 0U; lane < owned->frequencyCount(); ++lane) {
        hdf5_->writeGridArrivalWorkspace(product_, parsed_.simulationCase, si,
                                         firstFrequencyIndex + lane, owned->frequencyView(lane));
      }
      owned.reset();
    });
  }
  void flushAsync() {
    if (asyncHdf5_) asyncHdf5_->flush();
  }
  [[nodiscard]] bool isAsyncHdf5() const noexcept { return static_cast<bool>(asyncHdf5_); }
  [[nodiscard]] bool isOrigin() const { return origin_; }
  [[nodiscard]] std::size_t originStage(std::size_t frequency = 0U) const { return originStage_ + frequency; }
  void writeRays(std::size_t si, std::size_t fi, const swift_ray::core::RayPathCache& cache,
      const swift_ray::grid::EigenraySourceHits& hits = {}) {
    if (!hdf5_) return;
    const bool eigenray = parsed_.simulationCase.runMode() == swift_ray::core::SimulationRunMode::Eigenray;
    const std::size_t fan = reuse_ || eigenray ? si : fi * parsed_.simulationCase.sourceCount() + si;
    if (asyncHdf5_) asyncHdf5_->runSync([&] { hdf5_->writeRays(cache.paths(), si, fi, fan, hits, eigenray); });
    else hdf5_->writeRays(cache.paths(), si, fi, fan, hits, eigenray);
  }
  void beginFrozenEigenrays(std::size_t source, swift_ray::core::RayPathSequence paths,
                           const swift_ray::grid::EigenraySourceHits& hits) {
    if (!hdf5_) return;
    if (asyncHdf5_) asyncHdf5_->runSync([&] { hdf5_->beginFrozenEigenrays(paths, source, hits); });
    else hdf5_->beginFrozenEigenrays(paths, source, hits);
  }
  void writeEigenrayFrequency(std::size_t source, std::size_t frequency,
                             const swift_ray::grid::EigenraySourceHits& hits) {
    if (!hdf5_) return;
    if (asyncHdf5_) asyncHdf5_->runSync([&] { hdf5_->writeEigenrayFrequency(source, frequency, hits); });
    else hdf5_->writeEigenrayFrequency(source, frequency, hits);
  }
  [[nodiscard]] std::size_t hdf5BufferCapacityBytes() const {
    if (!hdf5_) return 0U;
    if (!asyncHdf5_) return hdf5_->gridWriteBufferCapacityBytes();
    std::size_t bytes = 0U;
    asyncHdf5_->runSync([&] { bytes = hdf5_->gridWriteBufferCapacityBytes(); });
    return bytes;
  }
  [[nodiscard]] bool isHdf5() const { return static_cast<bool>(hdf5_); }
  void diagnostic(const std::string& name, double value) {
    if (!hdf5_) return;
    if (asyncHdf5_) asyncHdf5_->runSync([&] { hdf5_->setDiagnostic(name, value); });
    else hdf5_->setDiagnostic(name, value);
  }
  void finalize() {
    if (shd_) shd_->finalize();
    if (hdf5_) {
      if (asyncHdf5_) asyncHdf5_->runSync([&] { hdf5_->finalize(); });
      else hdf5_->finalize();
    }
  }
 private:
  void writeFrequencyValues(std::size_t fi, const swift_ray::core::FrequencyWorkspace& first,
      std::span<const swift_ray::core::FrequencyWorkspace> rest) {
    if (shd_) shd_->writeFrequency(fi, first, rest);
    if (hdf5_) {
      auto writeSync = [&] {
        hdf5_->writeGridTlWorkspace(product_, parsed_.simulationCase, 0U, fi, first);
        for (std::size_t si = 0U; si < rest.size(); ++si)
          hdf5_->writeGridTlWorkspace(product_, parsed_.simulationCase, si + 1U, fi, rest[si]);
      };
      if (asyncHdf5_) asyncHdf5_->runSync(writeSync);
      else writeSync();
    }
  }
  const swift_ray::io::ParsedEnvironment& parsed_;
  swift_ray::io::OutputPublication& publication_;
  std::unique_ptr<swift_ray::io::Hdf5ResultsWriter> hdf5_;
  std::unique_ptr<AsyncHdf5Thread> asyncHdf5_;
  std::unique_ptr<swift_ray::grid::ShdFrequencyWriter> shd_;
  std::size_t product_{};
  bool reuse_{};
  bool canonicalPhase_{};
  bool origin_{};
  std::size_t originStage_{};
};

}  // namespace swift_ray::grid
