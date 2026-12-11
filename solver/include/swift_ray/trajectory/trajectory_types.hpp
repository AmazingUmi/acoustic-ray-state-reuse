#pragma once

#include <cstdint>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <numbers>
#include <ostream>
#include <stdexcept>
#include <string>
#include <sstream>
#include "swift_ray/io/output_publication.hpp"
#include <vector>
#include <unordered_map>
#include <utility>

namespace swift_ray::trajectory {

// Pipeline execution mode
enum class ExecutionMode {
  TransmissionLoss,  // TL mode: complex pressure, TL, phase
  Arrivals           // ARR mode: multipath arrivals (delay, amplitude, angles, bounces)
};

enum class TlMode { Coherent, Incoherent, SemiCoherent };
enum class FieldRepresentation { CoherentPressure, NormalizedIntensity };

inline const char* tlModeCode(TlMode mode) {
  switch (mode) {
    case TlMode::Coherent: return "C";
    case TlMode::Incoherent: return "I";
    case TlMode::SemiCoherent: return "S";
  }
  throw std::invalid_argument("invalid TL mode");
}

inline constexpr const char* arrivalModelName() noexcept {
  return "native_geometric_v1";
}

// Array topology enum
enum class ArrayTopology {
  SingleHydrophone,  // Single receiver hydrophone (1 source depth)
  VerticalLineArray  // Vertical line array (M source depths)
};

// Receiver array configuration
struct ReceiverArrayConfig {
  ArrayTopology topology{ArrayTopology::SingleHydrophone};
  std::vector<double> elementDepthsMeters;

  [[nodiscard]] std::size_t elementCount() const noexcept {
    return elementDepthsMeters.size();
  }

  static ReceiverArrayConfig single(double depthMeters) {
    return ReceiverArrayConfig{
        .topology = ArrayTopology::SingleHydrophone,
        .elementDepthsMeters = {depthMeters},
    };
  }

  static ReceiverArrayConfig vla(std::vector<double> depthsMeters) {
    const ArrayTopology top = depthsMeters.size() <= 1U
                                  ? ArrayTopology::SingleHydrophone
                                  : ArrayTopology::VerticalLineArray;
    return ReceiverArrayConfig{
        .topology = top,
        .elementDepthsMeters = std::move(depthsMeters),
    };
  }
};

// Target point definition (supports static (r,z) or time-dependent (r,z,t))
struct TargetPoint {
  double rangeMeters{};
  double depthMeters{};
  double timeSeconds{0.0};

  static TargetPoint fromSpatial(double r, double z) noexcept {
    return TargetPoint{.rangeMeters = r, .depthMeters = z, .timeSeconds = 0.0};
  }

  static TargetPoint fromSpatialTime(double r, double z, double t) noexcept {
    return TargetPoint{.rangeMeters = r, .depthMeters = z, .timeSeconds = t};
  }
};

using TargetTrajectory = std::vector<TargetPoint>;

// Single frequency array snapshot (M channel responses)
struct ArrayChannelSnapshot {
  double frequencyHz{};
  std::vector<std::complex<double>> channelTransferFunctions;  // H_m(f)
  std::vector<double> transmissionLossDb;                      // TL_m(f)
  std::vector<double> phaseRad;                                // Phase_m(f)
  FieldRepresentation representation{FieldRepresentation::CoherentPressure};
  std::vector<double> normalizedIntensity;  // I/S only; no transfer or phase
  TlMode tlMode{TlMode::Coherent};
};

// Broadband array response at a single target waypoint/moment
struct TrajectoryWaypointResponse {
  TargetPoint targetPoint;
  std::vector<double> frequenciesHz;
  std::vector<ArrayChannelSnapshot> snapshots;  // One snapshot per frequency
};

// Flattened row-oriented acoustic snapshot record for CSV output
struct AcousticSnapshotRecord {
  std::size_t stepIndex{};
  double timeSeconds{};
  double targetRangeMeters{};
  double targetDepthMeters{};
  std::size_t elementIndex{};
  double elementDepthMeters{};
  double frequencyHz{};
  double pressureReal{};
  double pressureImag{};
  double tlDb{};
  double phaseRad{};
};

inline double computeTransmissionLossDb(std::complex<double> p) noexcept {
  const double mag = std::abs(p);
  if (mag <= 0.0 || !std::isfinite(mag)) {
    return std::numeric_limits<double>::infinity();
  }
  return -20.0 * std::log10(mag);
}

inline double computePhaseRad(std::complex<double> p) noexcept {
  return std::arg(p);
}

inline double computeIntensityTransmissionLossDb(double intensity) {
  if (!std::isfinite(intensity) || intensity < 0.0)
    throw std::invalid_argument("normalized intensity must be finite and non-negative");
  return intensity == 0.0 ? std::numeric_limits<double>::infinity()
                          : -10.0 * std::log10(intensity);
}

// Field results across the full target trajectory
struct TrajectoryFieldResult {
  std::vector<TrajectoryWaypointResponse> responses;
  TlMode tlMode{TlMode::Coherent};

  [[nodiscard]] std::vector<AcousticSnapshotRecord> toRecords(
      const ReceiverArrayConfig& arrayConfig) const {
    if (tlMode != TlMode::Coherent)
      throw std::invalid_argument("intensity results have no pressure/phase records");
    std::vector<AcousticSnapshotRecord> records;
    for (std::size_t step = 0U; step < responses.size(); ++step) {
      const auto& resp = responses[step];
      for (const auto& snap : resp.snapshots) {
        validateCoherentSnapshot(snap);
        for (std::size_t elem = 0U; elem < arrayConfig.elementCount(); ++elem) {
          const double elemDepth = elem < arrayConfig.elementDepthsMeters.size()
                                       ? arrayConfig.elementDepthsMeters[elem]
                                       : 0.0;
          const std::complex<double> press =
              elem < snap.channelTransferFunctions.size()
                  ? snap.channelTransferFunctions[elem]
                  : std::complex<double>{};
          const double tl = elem < snap.transmissionLossDb.size()
                                ? snap.transmissionLossDb[elem]
                                : computeTransmissionLossDb(press);
          const double ph = elem < snap.phaseRad.size()
                                ? snap.phaseRad[elem]
                                : computePhaseRad(press);

          records.push_back(AcousticSnapshotRecord{
              .stepIndex = step,
              .timeSeconds = resp.targetPoint.timeSeconds,
              .targetRangeMeters = resp.targetPoint.rangeMeters,
              .targetDepthMeters = resp.targetPoint.depthMeters,
              .elementIndex = elem,
              .elementDepthMeters = elemDepth,
              .frequencyHz = snap.frequencyHz,
              .pressureReal = press.real(),
              .pressureImag = press.imag(),
              .tlDb = tl,
              .phaseRad = ph,
          });
        }
      }
    }
    return records;
  }

  void writeCsv(std::ostream& os, const ReceiverArrayConfig& arrayConfig) const {
    if (tlMode != TlMode::Coherent) {
      os << "step_index,time_s,target_range_m,target_depth_m,element_index,"
            "element_depth_m,frequency_hz,normalized_intensity,tl_db,tl_mode\n";
      os << std::setprecision(17);
      for (std::size_t step = 0; step < responses.size(); ++step) {
        const auto& response = responses[step];
        for (const auto& snapshot : response.snapshots) {
          if (snapshot.representation != FieldRepresentation::NormalizedIntensity ||
              snapshot.tlMode != tlMode ||
              snapshot.normalizedIntensity.size() != arrayConfig.elementCount() ||
              !snapshot.channelTransferFunctions.empty() || !snapshot.phaseRad.empty())
            throw std::invalid_argument("invalid intensity snapshot representation");
          for (std::size_t element = 0; element < arrayConfig.elementCount(); ++element) {
            const double intensity = snapshot.normalizedIntensity[element];
            os << step << ',' << response.targetPoint.timeSeconds << ','
               << response.targetPoint.rangeMeters << ',' << response.targetPoint.depthMeters
               << ',' << element << ',' << arrayConfig.elementDepthsMeters[element]
               << ',' << snapshot.frequencyHz << ',' << intensity << ','
               << computeIntensityTransmissionLossDb(intensity) << ',' << tlModeCode(tlMode) << '\n';
          }
        }
      }
      if (!os) throw std::runtime_error("intensity CSV output write failed");
      return;
    }
    for (const auto& response : responses)
      for (const auto& snapshot : response.snapshots)
        validateCoherentSnapshot(snapshot);
    os << "step_index,time_s,target_range_m,target_depth_m,element_index,"
          "element_depth_m,frequency_hz,pressure_real,pressure_imag,tl_db,"
          "phase_rad\n";
    os << std::setprecision(10);
    for (std::size_t step = 0U; step < responses.size(); ++step) {
      const auto& response = responses[step];
      for (const auto& snapshot : response.snapshots) {
        for (std::size_t element = 0U; element < arrayConfig.elementCount(); ++element) {
          const auto pressure = element < snapshot.channelTransferFunctions.size()
                                    ? snapshot.channelTransferFunctions[element]
                                    : std::complex<double>{};
          const auto tl = element < snapshot.transmissionLossDb.size()
                              ? snapshot.transmissionLossDb[element]
                              : computeTransmissionLossDb(pressure);
          const auto phase = element < snapshot.phaseRad.size()
                                 ? snapshot.phaseRad[element] : computePhaseRad(pressure);
          os << step << ',' << response.targetPoint.timeSeconds << ','
             << response.targetPoint.rangeMeters << ',' << response.targetPoint.depthMeters
             << ',' << element << ',' << arrayConfig.elementDepthsMeters[element]
             << ',' << snapshot.frequencyHz << ',' << pressure.real() << ','
             << pressure.imag() << ',' << tl << ',' << phase << '\n';
        }
      }
    }
  }

  void writeCsvFile(const std::filesystem::path& path,
                    const ReceiverArrayConfig& arrayConfig) const {
    swift_ray::io::publishTextFile(path, [&](std::ostream& os) {
      writeCsv(os, arrayConfig);
    });
  }

 private:
  static void validateCoherentSnapshot(const ArrayChannelSnapshot& snapshot) {
    if (snapshot.representation != FieldRepresentation::CoherentPressure ||
        snapshot.tlMode != TlMode::Coherent || !snapshot.normalizedIntensity.empty())
      throw std::invalid_argument("mixed field representations");
    for (const auto pressure : snapshot.channelTransferFunctions) {
      if (!std::isfinite(pressure.real()) || !std::isfinite(pressure.imag()))
        throw std::invalid_argument("nonfinite batch pressure");
    }
  }
};

// Single native geometric multipath arrival (real amplitude, phase and delay).
struct TrajectoryArrival {
  double amplitude{};
  double phaseDegrees{};
  double delaySeconds{};
  double sourceAngleDegrees{};
  double receiverAngleDegrees{};
  uint32_t topBounceCount{};
  uint32_t bottomBounceCount{};
};
static_assert(sizeof(TrajectoryArrival) == 48U, "TrajectoryArrival stores five doubles and two bounce counts");

// Flattened row record for Arrivals CSV output
struct TrajectoryArrivalRecord {
  std::size_t stepIndex{};
  double timeSeconds{};
  double targetRangeMeters{};
  double targetDepthMeters{};
  std::size_t elementIndex{};
  double elementDepthMeters{};
  double frequencyHz{};
  std::size_t arrivalIndex{};
  double amplitude{};
  double phaseDegrees{};
  double delaySeconds{};
  double sourceAngleDegrees{};
  double receiverAngleDegrees{};
  uint32_t topBounceCount{};
  uint32_t bottomBounceCount{};
};

// Channel arrivals for a single frequency and array element at one target point
struct TargetChannelArrivals {
  double frequencyHz{};
  std::size_t elementIndex{};
  double elementDepthMeters{};
  std::vector<TrajectoryArrival> arrivals;
};

// Multipath arrivals for all elements and frequencies at one target waypoint
struct TargetWaypointArrivals {
  TargetPoint targetPoint;
  std::vector<TargetChannelArrivals> channelArrivals;
};

class NativeBellhopArrExport;

// Arrival results across the entire target trajectory
struct TrajectoryArrivalsResult {
  std::vector<TargetWaypointArrivals> waypointArrivals;
  std::string beamConfiguration;
  // Non-owning streamed execution returns publication identities without cells.
  std::vector<std::filesystem::path> publishedOutputPaths;

  void validate() const {
    for (const auto& waypoint : waypointArrivals)
      for (const auto& channel : waypoint.channelArrivals) {
        if (!std::isfinite(channel.frequencyHz) || channel.frequencyHz <= 0.0)
          throw std::invalid_argument("ARR frequency must be finite and positive");
        for (const auto& record : channel.arrivals) {
          for (double value : {record.amplitude, record.phaseDegrees,
                               record.delaySeconds, record.sourceAngleDegrees,
                               record.receiverAngleDegrees})
            if (!std::isfinite(value))
              throw std::invalid_argument("nonfinite REAL ARR parameter");
          if (record.amplitude < 0.0 || record.delaySeconds < 0.0)
            throw std::invalid_argument("REAL ARR amplitude and delay must be nonnegative");
        }
      }
  }

  [[nodiscard]] std::vector<TrajectoryArrivalRecord> toRecords() const {
    validate();
    std::vector<TrajectoryArrivalRecord> records;
    for (std::size_t step = 0U; step < waypointArrivals.size(); ++step) {
      const auto& wp = waypointArrivals[step];
      for (const auto& ch : wp.channelArrivals) {
        for (std::size_t arrIdx = 0U; arrIdx < ch.arrivals.size(); ++arrIdx) {
          const auto& a = ch.arrivals[arrIdx];
          records.push_back(TrajectoryArrivalRecord{
              .stepIndex = step,
              .timeSeconds = wp.targetPoint.timeSeconds,
              .targetRangeMeters = wp.targetPoint.rangeMeters,
              .targetDepthMeters = wp.targetPoint.depthMeters,
              .elementIndex = ch.elementIndex,
              .elementDepthMeters = ch.elementDepthMeters,
              .frequencyHz = ch.frequencyHz,
              .arrivalIndex = arrIdx,
              .amplitude = a.amplitude,
              .phaseDegrees = a.phaseDegrees,
              .delaySeconds = a.delaySeconds,
              .sourceAngleDegrees = a.sourceAngleDegrees,
              .receiverAngleDegrees = a.receiverAngleDegrees,
              .topBounceCount = a.topBounceCount,
              .bottomBounceCount = a.bottomBounceCount,
          });
        }
      }
    }
    return records;
  }

  void writeCsv(std::ostream& os, std::size_t waypointOffset = 0U,
                bool includeHeader = true) const {
    validate();
    if (!waypointArrivals.empty() && waypointOffset >
        std::numeric_limits<std::size_t>::max() - (waypointArrivals.size() - 1U))
      throw std::invalid_argument("ARR CSV waypoint index overflow");

    if (includeHeader) os << "step_index,time_s,target_range_m,target_depth_m,element_index,"
          "element_depth_m,frequency_hz,arrival_index,amplitude,phase_deg,"
          "delay_sec,source_angle_deg,receiver_angle_deg,"
          "top_bounces,bottom_bounces,arrival_count,arrival_model,beam_configuration\n";
    os << std::setprecision(17);
    for (std::size_t w = 0; w < waypointArrivals.size(); ++w) {
      const auto& wp = waypointArrivals[w];
      for (const auto& ch : wp.channelArrivals) {
        const auto prefix = [&] {
          os << waypointOffset + w << ',' << wp.targetPoint.timeSeconds << ',' << wp.targetPoint.rangeMeters
             << ',' << wp.targetPoint.depthMeters << ',' << ch.elementIndex << ','
             << ch.elementDepthMeters << ',' << ch.frequencyHz << ',';
        };
        if (ch.arrivals.empty()) {
          prefix(); os << ",,,,,,,,0," << arrivalModelName()
                       << "," << beamConfiguration << '\n';
        }
        for (std::size_t i = 0; i < ch.arrivals.size(); ++i) {
          const auto& a = ch.arrivals[i]; prefix();
          os << i << ',' << a.amplitude << ',' << a.phaseDegrees << ',' << a.delaySeconds
             << ',' << a.sourceAngleDegrees << ','
             << a.receiverAngleDegrees << ',' << a.topBounceCount << ','
             << a.bottomBounceCount << ',' << ch.arrivals.size() << ',';
          os << arrivalModelName() << ',' << beamConfiguration << '\n';
        }
      }
    }
    if (!os) throw std::runtime_error("ARR CSV output write failed");
  }

  void writeCsvFile(const std::filesystem::path& path) const {
    swift_ray::io::publishTextFile(path, [&](std::ostream& os) { writeCsv(os); });
  }

  // Configuration order and waypoint identity are preserved. A standard ARR
  // contains exactly one frequency and one static receiver; dynamic products
  // need an explicit frequency x waypoint bundle with a JSON index.
  [[nodiscard]] std::vector<double> exportFrequencies() const {
    return buildNativeIndex().frequencies;
  }

  [[nodiscard]] std::vector<double> exportElementDepths(double frequency) const {
    std::vector<double> depths;
    for (const auto& ch : waypointArrivals.at(0).channelArrivals)
      if (ch.frequencyHz == frequency) depths.push_back(ch.elementDepthMeters);
    for (std::size_t element = 0; element < depths.size(); ++element) {
      const auto& ch = exportChannel(waypointArrivals.front(), frequency, element);
      if (!std::isfinite(ch.elementDepthMeters)) throw std::invalid_argument("invalid ARR element depth");
      depths[element] = ch.elementDepthMeters;
    }
    return depths;
  }

  [[nodiscard]] static const TargetChannelArrivals& exportChannel(
      const TargetWaypointArrivals& wp, double frequency, std::size_t element) {
    const TargetChannelArrivals* found = nullptr;
    for (const auto& ch : wp.channelArrivals)
      if (ch.frequencyHz == frequency && ch.elementIndex == element) {
        if (found) throw std::invalid_argument("duplicate ARR frequency/element cell");
        found = &ch;
      }
    if (!found) throw std::invalid_argument("missing ARR frequency/element cell");
    return *found;
  }

  void writeStaticBellhopArr(std::ostream& os, std::size_t waypoint,
                            double frequency) const {
    const auto index = buildNativeIndex();
    validate();
    const auto found = index.frequencyIndices.find(frequency);
    if (found == index.frequencyIndices.end()) throw std::invalid_argument("missing ARR frequency");
    writeIndexedBellhopArr(os, index, waypoint, found->second);
  }

  void writeBellhopArr(std::ostream& os, const std::string& title = "SWIFT_Ray Arrivals") const {
    static_cast<void>(title);
    const auto frequencies = exportFrequencies();
    if (waypointArrivals.size() != 1 || frequencies.size() != 1)
      throw std::invalid_argument("multi-frequency/waypoint ARR requires writeBellhopArrFile bundle export");
    writeStaticBellhopArr(os, 0, frequencies.front());
  }

  [[nodiscard]] std::vector<std::filesystem::path> bellhopArrOutputPaths(
      const std::filesystem::path& path) const {
    return nativeOutputPaths(path, exportFrequencies(), waypointArrivals.size());
  }

  void writeBellhopArrIndex(std::ostream& os, const std::filesystem::path& path) const {
    const auto frequencies = exportFrequencies();
    writeNativeIndex(os, frequencies, nativeOutputPaths(path, frequencies, waypointArrivals.size()));
  }

  void writeBellhopArrFile(const std::filesystem::path& path,
                           const std::string& title = "SWIFT_Ray Arrivals",
                           const std::vector<std::filesystem::path>& inputs = {},
                           const std::vector<std::filesystem::path>& stagePaths = {}) const {
    static_cast<void>(title);
    const auto index = buildNativeIndex();
    validate();
    const auto& frequencies = index.frequencies;
    const auto outputs = nativeOutputPaths(path, frequencies, waypointArrivals.size());
    std::unique_ptr<swift_ray::io::OutputPublication> publication;
    auto stages = stagePaths;
    if (stages.empty()) {
      publication = std::make_unique<swift_ray::io::OutputPublication>(outputs, inputs);
      for (std::size_t i = 0; i < outputs.size(); ++i) stages.push_back(publication->stage(i));
    }
    if (stages.size() != outputs.size()) throw std::invalid_argument("ARR stage path count mismatch");
    std::size_t file = 0;
    for (std::size_t f = 0; f < frequencies.size(); ++f)
      for (std::size_t w = 0; w < waypointArrivals.size(); ++w) {
        swift_ray::io::writeTextFile(stages[file++], [&](std::ostream& os) {
          writeIndexedBellhopArr(os, index, w, f);
        });
      }
    if (outputs.size() > 1)
      swift_ray::io::writeTextFile(stages[file], [&](std::ostream& os) { writeNativeIndex(os, frequencies, outputs); });
    if (publication) publication->publish();
  }
 private:
  friend class NativeBellhopArrExport;
  [[nodiscard]] static std::vector<std::filesystem::path> nativeOutputPaths(
      const std::filesystem::path& path, const std::vector<double>& frequencies,
      std::size_t waypointCount) {
    if (frequencies.size() == 1 && waypointCount == 1) return {path};
    std::vector<std::filesystem::path> outputs;
    const auto width = std::max<std::size_t>(4, std::to_string(
        std::max(frequencies.size(), waypointCount)).size());
    for (std::size_t f = 0; f < frequencies.size(); ++f)
      for (std::size_t w = 0; w < waypointCount; ++w) {
        std::ostringstream name;
        name << path.stem().string() << "_frequency_" << std::setfill('0')
             << std::setw(static_cast<int>(width)) << f + 1 << "_waypoint_"
             << std::setw(static_cast<int>(width)) << w + 1 << ".arr";
        outputs.push_back(path.parent_path() / name.str());
      }
    outputs.push_back(path.parent_path() / (path.stem().string() + "_index.json"));
    return outputs;
  }

  void writeNativeIndex(std::ostream& os, const std::vector<double>& frequencies,
                        const std::vector<std::filesystem::path>& outputs) const {
    const auto quote = [](const std::string& value) {
      std::ostringstream escaped;
      escaped << '"';
      for (unsigned char c : value) {
        if (c == '"' || c == '\\') escaped << '\\' << c;
        else if (c < 32) escaped << "\\u" << std::hex << std::setfill('0') << std::setw(4) << static_cast<unsigned>(c) << std::dec;
        else escaped << c;
      }
      escaped << '"'; return escaped.str();
    };
    os << "{\n  \"format\": \"swift_ray.arr_bundle\",\n  \"schema_version\": \"1.0.0\",\n"
          "  \"computation_mapping\": \"reciprocal: array elements are calculation sources\",\n"
          "  \"angle_convention\": \"calculation source/receiver declination degrees\",\n"
          "  \"index_base\": 0,\n  \"files\": [\n";
    std::size_t entry = 0;
    for (std::size_t f = 0; f < frequencies.size(); ++f)
      for (std::size_t w = 0; w < waypointArrivals.size(); ++w) {
        const auto& target = waypointArrivals[w].targetPoint;
        if (entry) os << ",\n";
        os << std::setprecision(std::numeric_limits<double>::max_digits10)
           << "    {\"frequency_index\":" << f << ",\"frequency_hz\":" << frequencies[f]
           << ",\"waypoint_index\":" << w << ",\"time_s\":" << target.timeSeconds
           << ",\"range_m\":" << target.rangeMeters << ",\"depth_m\":" << target.depthMeters
           << ",\"file\":" << quote(outputs[entry++].filename().string()) << '}';
      }
    os << "\n  ]\n}\n";
    if (!os) throw std::runtime_error("ARR bundle index output write failed");
  }

  struct NativeIndex {
    std::vector<double> frequencies, depths, headerDepths;
    std::unordered_map<double, std::size_t> frequencyIndices;
    std::vector<std::size_t> channels;
    std::size_t cellsPerWaypoint{};
  };

  // Metadata only: path planning also uses this without any arrival payload.
  [[nodiscard]] NativeIndex buildNativeIndex() const {
    if (waypointArrivals.empty() || waypointArrivals.front().channelArrivals.empty())
      throw std::invalid_argument("ARR export needs waypoint/channel metadata");
    NativeIndex index;
    const auto& first = waypointArrivals.front().channelArrivals;
    for (const auto& channel : first) {
      if (!std::isfinite(channel.frequencyHz) || channel.frequencyHz <= 0.0)
        throw std::invalid_argument("invalid ARR frequency");
      if (index.frequencyIndices.emplace(channel.frequencyHz, index.frequencies.size()).second)
        index.frequencies.push_back(channel.frequencyHz);
    }
    const auto elements = static_cast<std::size_t>(std::count_if(first.begin(), first.end(),
        [&](const auto& channel) { return channel.frequencyHz == index.frequencies.front(); }));
    if (elements > std::numeric_limits<std::size_t>::max() / index.frequencies.size())
      throw std::invalid_argument("ARR bundle cell count overflow");
    index.cellsPerWaypoint = elements * index.frequencies.size();
    index.headerDepths.resize(index.cellsPerWaypoint);
    if (waypointArrivals.size() > std::numeric_limits<std::size_t>::max() / index.cellsPerWaypoint)
      throw std::invalid_argument("ARR bundle cell count overflow");
    constexpr auto missing = std::numeric_limits<std::size_t>::max();
    index.channels.assign(waypointArrivals.size() * index.cellsPerWaypoint, missing);
    index.depths.assign(elements, std::numeric_limits<double>::quiet_NaN());
    // Establish the element axis by element index, independent of channel order.
    for (const auto& channel : first) if (channel.frequencyHz == index.frequencies.front()) {
      if (channel.elementIndex >= elements)
        throw std::invalid_argument("missing ARR frequency/element cell");
      if (!std::isfinite(channel.elementDepthMeters))
        throw std::invalid_argument("invalid ARR element depth");
      if (std::isfinite(index.depths[channel.elementIndex]))
        throw std::invalid_argument("duplicate ARR frequency/element cell");
      index.depths[channel.elementIndex] = channel.elementDepthMeters;
    }
    for (std::size_t w = 0; w < waypointArrivals.size(); ++w) {
      const auto& waypoint = waypointArrivals[w];
      const auto& target = waypoint.targetPoint;
      if (!std::isfinite(target.timeSeconds) || !std::isfinite(target.rangeMeters) ||
          target.rangeMeters < 0.0 || !std::isfinite(target.depthMeters))
        throw std::invalid_argument("invalid ARR waypoint");
      if (waypoint.channelArrivals.size() != index.cellsPerWaypoint)
        throw std::invalid_argument("ARR bundle is missing frequency/element cells");
      for (std::size_t c = 0; c < waypoint.channelArrivals.size(); ++c) {
        const auto& channel = waypoint.channelArrivals[c];
        const auto frequency = index.frequencyIndices.find(channel.frequencyHz);
        if (frequency == index.frequencyIndices.end() || channel.elementIndex >= elements)
          throw std::invalid_argument("missing ARR frequency/element cell");
        auto& slot = index.channels[w * index.cellsPerWaypoint + frequency->second * elements + channel.elementIndex];
        if (slot != missing) throw std::invalid_argument("duplicate ARR frequency/element cell");
        if (channel.elementDepthMeters != index.depths[channel.elementIndex])
          throw std::invalid_argument("ARR element depths change between waypoints");
        slot = c;
        // Metadata compatibility is numerical, but each frequency's native
        // header preserves its first-waypoint depth bits (including -0/+0).
        if (w == 0U)
          index.headerDepths[frequency->second * elements + channel.elementIndex] = channel.elementDepthMeters;
      }
    }
    return index;
  }

  void writeIndexedBellhopArr(std::ostream& os, const NativeIndex& index,
                             std::size_t waypoint, std::size_t frequency) const {
    const auto& wp = waypointArrivals.at(waypoint);
    os << "'2D'\n" << std::setprecision(std::numeric_limits<double>::max_digits10)
       << index.frequencies.at(frequency) << '\n' << index.depths.size();
    for (std::size_t element = 0; element < index.depths.size(); ++element)
      os << ' ' << index.headerDepths[frequency * index.depths.size() + element];
    os << "\n1 " << wp.targetPoint.depthMeters
       << "\n1 " << wp.targetPoint.rangeMeters << '\n';
    for (std::size_t element = 0; element < index.depths.size(); ++element) {
      const auto& channel = wp.channelArrivals[index.channels.at(
          waypoint * index.cellsPerWaypoint + frequency * index.depths.size() + element)];
      os << channel.arrivals.size() << '\n' << channel.arrivals.size() << '\n';
      for (const auto& a : channel.arrivals)
        os << a.amplitude << ' ' << a.phaseDegrees << ' ' << a.delaySeconds << ' '
           << 0.0 << ' ' << a.sourceAngleDegrees << ' '
           << a.receiverAngleDegrees << ' ' << a.topBounceCount << ' '
           << a.bottomBounceCount << '\n';
    }
    if (!os) throw std::runtime_error("ARR output write failed");
  }

};

// A block export owns its validated result instead of borrowing its lifetime.
// The caller must relinquish all mutable aliases into the transferred vectors
// for this owner's lifetime: vector moves preserve existing element references.
// There is no public skip-validation flag. Validation precedes the move, so
// malformed input leaves the caller's result intact.
class NativeBellhopArrExport {
 public:
  explicit NativeBellhopArrExport(TrajectoryArrivalsResult&& result)
      : index_(prepare(result)),
        result_(std::make_unique<const TrajectoryArrivalsResult>(std::move(result))) {}
  NativeBellhopArrExport(const NativeBellhopArrExport&) = delete;
  NativeBellhopArrExport& operator=(const NativeBellhopArrExport&) = delete;
  NativeBellhopArrExport(NativeBellhopArrExport&&) noexcept = default;
  NativeBellhopArrExport& operator=(NativeBellhopArrExport&&) noexcept = default;

  [[nodiscard]] const TrajectoryArrivalsResult& result() const {
    if (!result_) throw std::logic_error("moved-from ARR export");
    return *result_;
  }
  void writeStaticBellhopArr(std::ostream& os, std::size_t waypoint, double frequency) const {
    const auto& owned = result();
    const auto found = index_.frequencyIndices.find(frequency);
    if (found == index_.frequencyIndices.end()) throw std::invalid_argument("missing ARR frequency");
    owned.writeIndexedBellhopArr(os, index_, waypoint, found->second);
  }

 private:
  static TrajectoryArrivalsResult::NativeIndex prepare(const TrajectoryArrivalsResult& result) {
    result.validate();
    return result.buildNativeIndex();
  }
  TrajectoryArrivalsResult::NativeIndex index_;
  std::unique_ptr<const TrajectoryArrivalsResult> result_;
};

}  // namespace swift_ray::trajectory
