#include "swift_ray/io/hdf5_results_writer.hpp"
#include "swift_ray/trajectory/trajectory_types.hpp"
#include "../io/hdf5_results_writer_detail.hpp"

#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <limits>
#include <stdexcept>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

namespace swift_ray::io {
using namespace swift_ray::trajectory;
using namespace detail;

namespace {
void writeUtf8StringAttr(hid_t obj, hid_t utf8Type, hid_t scalarSpace,
                         const char* name, const char* value) {
  Handle a(H5Acreate2(obj, name, utf8Type, scalarSpace, H5P_DEFAULT, H5P_DEFAULT),
           H5Aclose);
  ok(H5Awrite(a, utf8Type, &value));
}

template <class T>
hid_t createBlockDatasetOpen(hid_t file, const std::string& path,
                             const std::vector<hsize_t>& dims, const std::string& axes,
                             const std::string& units = "1", const std::string& quantity = "",
                             const std::string& normalization = "none") {
  static_cast<void>(size(dims));
  group(file, path.substr(0, path.rfind('/')));
  Handle space(H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr), H5Sclose);
  Handle dataset(H5Dcreate2(file, path.c_str(), disk<T>(), space, H5P_DEFAULT,
                           H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
  attr(dataset, "axis_names", axes);
  attr(dataset, "units", units);
  attr(dataset, "quantity", quantity);
  attr(dataset, "normalization", normalization);
  const hid_t owned = dataset.id;
  dataset.id = -1;
  return owned;
}

template <class T>
void writeBlockDatasetHandle(hid_t dataset, const T* values, std::size_t valueCount,
                             const std::vector<hsize_t>& start,
                             const std::vector<hsize_t>& count,
                             hid_t memorySpace = -1) {
  if (start.size() != count.size() || size(count) != valueCount)
    throw std::runtime_error("batch block shape mismatch");
  if (valueCount == 0U) return;
  Handle fileSpace(H5Dget_space(dataset), H5Sclose);
  ok(H5Sselect_hyperslab(fileSpace, H5S_SELECT_SET, start.data(), nullptr, count.data(), nullptr));
  if (memorySpace >= 0) {
    ok(H5Dwrite(dataset, mem<T>(), memorySpace, fileSpace, H5P_DEFAULT, values));
    return;
  }
  Handle memory(H5Screate_simple(static_cast<int>(count.size()), count.data(), nullptr), H5Sclose);
  ok(H5Dwrite(dataset, mem<T>(), memory, fileSpace, H5P_DEFAULT, values));
}

void trajectoryAxes(hid_t f, const std::string& p, const std::vector<TargetPoint>& w,
               const ReceiverArrayConfig& a, const std::vector<double>& freq) {
  indices(f, p, "waypoint_index", w.size());
  indices(f, p, "element_index", a.elementCount());
  axis(f, p, "element_depth_m", a.elementDepthsMeters, "m");
  axis(f, p, "frequency_hz", freq, "Hz");
  std::vector<double> t, r, z;
  t.reserve(w.size());
  r.reserve(w.size());
  z.reserve(w.size());
  for (auto x : w) {
    t.push_back(x.timeSeconds);
    r.push_back(x.rangeMeters);
    z.push_back(x.depthMeters);
  }
  axis(f, p, "time_s", t, "s");
  axis(f, p, "target_range_m", r, "m");
  axis(f, p, "target_depth_m", z, "m");
}
}  // namespace
void Hdf5ResultsWriter::writeTrajectoryField(const TrajectoryFieldResult& result,
                                             const ReceiverArrayConfig& array) {
  if (result.responses.empty()) throw std::runtime_error("empty batch field");
  std::vector<TargetPoint> waypoints;
  waypoints.reserve(result.responses.size());
  for (const auto& response : result.responses) waypoints.push_back(response.targetPoint);
  std::vector<double> frequencies;
  frequencies.reserve(result.responses.front().snapshots.size());
  for (const auto& snapshot : result.responses.front().snapshots)
    frequencies.push_back(snapshot.frequencyHz);
  beginTrajectoryField(result.tlMode, waypoints, array, frequencies);
  const std::size_t cells = size({frequencies.size(), array.elementCount()});
  const auto blockSize = std::clamp<std::size_t>(32768U / std::max<std::size_t>(1U, cells), 1U, 256U);
  for (std::size_t first = 0; first < result.responses.size(); first += blockSize)
    appendTrajectoryField(std::span(result.responses).subspan(
        first, std::min(blockSize, result.responses.size() - first)));
  endTrajectoryField();
}

void Hdf5ResultsWriter::beginTrajectoryField(TlMode mode,
    const std::vector<TargetPoint>& waypoints, const ReceiverArrayConfig& array,
    const std::vector<double>& frequencies) {
  if (waypoints.empty() || frequencies.empty() || !array.elementCount())
    throw std::runtime_error("empty batch field");
  if (impl_->fieldStream) throw std::logic_error("trajectory field product already open");
  const std::string modeCode = tlModeCode(mode);
  const std::vector<hsize_t> dims{waypoints.size(), frequencies.size(), array.elementCount()};
  static_cast<void>(size(dims));
  auto& s = impl_->fieldStream.emplace();
  try {
    s.mode = mode;
    s.waypoints = waypoints.size();
    s.elements = array.elementCount();
    s.frequencies = frequencies;
    s.product = impl_->product("trajectory_tl");
    if (impl_->testHooks.afterProductCreated) [[unlikely]]
      impl_->testHooks.afterProductCreated();
    const auto& p = s.product;
    const bool intensity = mode != TlMode::Coherent;
    ga(impl_->file, p, "run_mode", modeCode);
    ga(impl_->file, p, "field_representation", intensity ? "normalized_intensity" : "coherent_pressure");
    if (mode == TlMode::SemiCoherent)
      ga(impl_->file, p, "source_correction", "target-source Lloyd factor using reciprocal center-ray receive angle; discrete forward/reverse equality not assumed");
    trajectoryAxes(impl_->file, p, waypoints, array, frequencies);
    const auto create = [&](const char* name, const char* units, const char* quantity,
                            const char* normalization = "none") -> hid_t {
      return createBlockDatasetOpen<double>(impl_->file, p + "/field/" + name, dims,
                                            "waypoint,frequency,element", units, quantity, normalization);
    };
    if (intensity) {
      s.intensityDataset = create("normalized_intensity", "solver-normalized", "normalized_intensity",
                                  "nonnegative grouped intensity times squared reciprocal pressure normalization; reference=1");
    } else {
      s.realDataset = create("transfer_real", "solver-normalized", "channel_transfer",
                             "native reciprocal source/range normalization");
      s.imagDataset = create("transfer_imag", "solver-normalized", "channel_transfer",
                             "native reciprocal source/range normalization");
      s.phaseDataset = create("phase_rad", "rad", "phase");
    }
    s.tlDataset = create("tl_db", "dB", "transmission_loss",
                         intensity ? "TL=-10*log10(normalized_intensity); reference=1; zero gives +Inf"
                                   : "TL=-20*log10(abs(transfer)); reference=1");
    s.validDataset = createBlockDatasetOpen<uint8_t>(impl_->file, p + "/field/valid", dims,
                                                     "waypoint,frequency,element");
  } catch (...) {
    s.closeHandles();
    impl_->fieldStream.reset();
    impl_->productFailed = true;
    throw;
  }
}

void Hdf5ResultsWriter::appendTrajectoryField(std::span<const TrajectoryWaypointResponse> block) {
  if (!impl_->fieldStream) throw std::logic_error("no trajectory field product open");
  auto& s = *impl_->fieldStream;
  if (s.writeFailed)
    throw std::runtime_error("trajectory field stream failed on a previous write");
  if (block.size() > s.waypoints - s.done)
    throw std::runtime_error("batch field exceeds declared waypoints");
  if (block.empty()) return;
  const auto& f = s.frequencies;
  const bool intensity = s.mode != TlMode::Coherent;
  auto& re = s.real;
  auto& im = s.imaginary;
  auto& tl = s.transmissionLoss;
  auto& ph = s.phase;
  auto& intensities = s.intensity;
  re.clear(); im.clear(); tl.clear(); ph.clear(); intensities.clear();
  const auto cells = size({block.size(), f.size(), s.elements});
  tl.reserve(cells);
  if (intensity) intensities.reserve(cells);
  else { re.reserve(cells); im.reserve(cells); ph.reserve(cells); }
  for (const auto& wp : block) {
    if (wp.snapshots.size() != f.size())
      throw std::runtime_error("batch frequency count mismatch");
    for (std::size_t j = 0; j < f.size(); ++j) {
      const auto& snapshot = wp.snapshots[j];
      if (snapshot.frequencyHz != f[j] || snapshot.tlMode != s.mode)
        throw std::runtime_error("batch field frequency/mode mismatch");
      if (intensity) {
        if (snapshot.representation != FieldRepresentation::NormalizedIntensity ||
            snapshot.normalizedIntensity.size() != s.elements ||
            !snapshot.channelTransferFunctions.empty() || !snapshot.phaseRad.empty())
          throw std::runtime_error("batch intensity representation mismatch");
        for (double value : snapshot.normalizedIntensity) {
          intensities.push_back(value);
          tl.push_back(computeIntensityTransmissionLossDb(value));
        }
      } else {
        if (snapshot.representation != FieldRepresentation::CoherentPressure ||
            snapshot.channelTransferFunctions.size() != s.elements ||
            !snapshot.normalizedIntensity.empty())
          throw std::runtime_error("batch pressure representation mismatch");
        for (std::size_t e = 0; e < s.elements; ++e) {
          const auto value = snapshot.channelTransferFunctions[e];
          if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
            throw std::runtime_error("nonfinite batch pressure");
          re.push_back(value.real());
          im.push_back(value.imag());
          tl.push_back(snapshot.transmissionLossDb.size() == s.elements
                           ? snapshot.transmissionLossDb[e] : computeTransmissionLossDb(value));
          ph.push_back(snapshot.phaseRad.size() == s.elements ? snapshot.phaseRad[e] : std::arg(value));
        }
      }
    }
  }
  try {
    const std::vector<hsize_t> start{s.done, 0, 0};
    const std::vector<hsize_t> shape{block.size(), f.size(), s.elements};
    Handle memory(H5Screate_simple(static_cast<int>(shape.size()), shape.data(), nullptr), H5Sclose);
    if (intensity) {
      writeBlockDatasetHandle(s.intensityDataset, intensities.data(), intensities.size(), start, shape, memory);
    } else {
      writeBlockDatasetHandle(s.realDataset, re.data(), re.size(), start, shape, memory);
      writeBlockDatasetHandle(s.imagDataset, im.data(), im.size(), start, shape, memory);
      writeBlockDatasetHandle(s.phaseDataset, ph.data(), ph.size(), start, shape, memory);
    }
    writeBlockDatasetHandle(s.tlDataset, tl.data(), tl.size(), start, shape, memory);
    if (impl_->testHooks.duringBlockWrite) [[unlikely]]
      impl_->testHooks.duringBlockWrite();
    if (s.valid.size() < tl.size()) s.valid.resize(tl.size(), uint8_t{1});
    writeBlockDatasetHandle(s.validDataset, s.valid.data(), tl.size(), start, shape, memory);
  } catch (...) {
    s.writeFailed = true;
    impl_->productFailed = true;
    throw;
  }
  s.done += block.size();
}

void Hdf5ResultsWriter::endTrajectoryField() {
  if (!impl_->fieldStream) throw std::logic_error("no trajectory field product open");
  if (impl_->fieldStream->writeFailed)
    throw std::runtime_error("trajectory field stream failed on a previous write");
  if (impl_->fieldStream->done != impl_->fieldStream->waypoints)
    throw std::runtime_error("batch field missing waypoints");
  impl_->fieldStream->closeHandles();
  impl_->fieldStream.reset();
}

namespace {
// One extendible arrival column (chunked; grown by every appended block).
constexpr hsize_t kArrivalChunk = 65536;
// L3-resident stripe aligned to 2x kArrivalChunk (131072 * 56 B = ~7.0 MiB across all 8 columns).
constexpr std::size_t kArrivalWriteStripe = 131072U;

template <class T>
hid_t createArrivalColumnOpen(hid_t file, const std::string& path,
                              hid_t space, hid_t properties,
                              hid_t utf8Type, hid_t scalarSpace,
                              const char* units, const char* quantity,
                              const char* normalization) {
  group(file, path.substr(0, path.rfind('/')));
  Handle dataset(H5Dcreate2(file, path.c_str(), disk<T>(), space, H5P_DEFAULT,
                            properties, H5P_DEFAULT), H5Dclose);
  writeUtf8StringAttr(dataset, utf8Type, scalarSpace, "axis_names", "arrival");
  writeUtf8StringAttr(dataset, utf8Type, scalarSpace, "units", units);
  writeUtf8StringAttr(dataset, utf8Type, scalarSpace, "quantity", quantity);
  writeUtf8StringAttr(dataset, utf8Type, scalarSpace, "normalization", normalization);
  const hid_t owned = dataset.id;
  dataset.id = -1;
  return owned;
}

template <class T>
void writeArrivalStripeHandle(hid_t dataset, const T* values, hsize_t at,
                              hsize_t count, hid_t memorySpace) {
  Handle fileSpace(H5Dget_space(dataset), H5Sclose);
  ok(H5Sselect_hyperslab(fileSpace, H5S_SELECT_SET, &at, nullptr, &count, nullptr));
  ok(H5Dwrite(dataset, mem<T>(), memorySpace, fileSpace, H5P_DEFAULT, values));
}

std::unordered_map<double, std::size_t> buildFrequencyIndexMap(
    const std::vector<double>& frequencies) {
  std::unordered_map<double, std::size_t> frequencyIndices;
  frequencyIndices.reserve(frequencies.size());
  for (std::size_t frequency = 0U; frequency < frequencies.size(); ++frequency) {
    if (!std::isfinite(frequencies[frequency]) ||
        !frequencyIndices.emplace(frequencies[frequency], frequency).second) {
      throw std::runtime_error("invalid/duplicate batch arrival frequency");
    }
  }
  return frequencyIndices;
}

[[gnu::cold, gnu::noinline]] void validateArrivalRecordSlow(const TrajectoryArrival& v) {
  for (double value : {v.amplitude, v.phaseDegrees, v.delaySeconds,
                       v.sourceAngleDegrees, v.receiverAngleDegrees}) {
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite arrival record");
  }
}

[[gnu::always_inline]] inline void checkArrivalRecord(const TrajectoryArrival& v) {
  const double sum = v.amplitude + v.phaseDegrees + v.delaySeconds +
                     v.sourceAngleDegrees + v.receiverAngleDegrees;
  if (!std::isfinite(sum)) [[unlikely]] validateArrivalRecordSlow(v);
  if (v.amplitude < 0.0 || v.delaySeconds < 0.0) [[unlikely]]
    throw std::runtime_error("negative ARR amplitude or delay");
}

// Validate cell structure, populate `scratch.cells`/`counts`/`offsets`, and
// validate arrival records when `validateRecords` is true (or for multi-stripe
// blocks so errors throw before mutating any HDF5 dataset).
std::size_t prepareArrivalCells(
    std::span<const TargetWaypointArrivals> block,
    const std::vector<double>& frequencies,
    const std::unordered_map<double, std::size_t>& frequencyIndices,
    const std::vector<double>& elementDepths,
    hsize_t baseRecords,
    TrajectoryArrivalScratch& scratch,
    bool alwaysValidateRecords) {
  const std::size_t freqCount = frequencies.size();
  const std::size_t elements = elementDepths.size();
  if (elements && freqCount > std::numeric_limits<std::size_t>::max() / elements)
    throw std::runtime_error("batch arrival cell count overflow");
  const std::size_t perWaypoint = freqCount * elements;
  if (perWaypoint && block.size() > scratch.cells.max_size() / perWaypoint)
    throw std::runtime_error("batch arrival cell count overflow");
  const std::size_t totalCells = block.size() * perWaypoint;
  scratch.cells.assign(totalCells, nullptr);
  for (std::size_t wpIdx = 0U; wpIdx < block.size(); ++wpIdx) {
    const auto& wp = block[wpIdx];
    if (wp.channelArrivals.size() != perWaypoint)
      throw std::runtime_error("batch arrivals missing/duplicate cells");
    const std::size_t begin = wpIdx * perWaypoint;
    std::size_t hintFreq = 0U;
    for (const auto& ch : wp.channelArrivals) {
      std::size_t freqIdx = freqCount;
      if (hintFreq < freqCount && ch.frequencyHz == frequencies[hintFreq]) {
        freqIdx = hintFreq;
      } else if (hintFreq + 1U < freqCount && ch.frequencyHz == frequencies[hintFreq + 1U]) {
        ++hintFreq;
        freqIdx = hintFreq;
      } else {
        const auto it = frequencyIndices.find(ch.frequencyHz);
        if (it != frequencyIndices.end()) {
          freqIdx = it->second;
          hintFreq = freqIdx;
        }
      }
      if (freqIdx >= freqCount || ch.elementIndex >= elements ||
          ch.elementDepthMeters != elementDepths[ch.elementIndex])
        throw std::runtime_error("missing/mismatched batch arrival cell");
      auto& slot = scratch.cells[begin + freqIdx * elements + ch.elementIndex];
      if (slot) throw std::runtime_error("duplicate batch arrival cell");
      slot = &ch;
    }
  }
  scratch.counts.resize(totalCells);
  scratch.offsets.resize(totalCells + 1U);
  scratch.offsets[0U] = baseRecords;
  uint64_t* const countsOut = scratch.counts.data();
  uint64_t* const offsetsOut = scratch.offsets.data();
  uint64_t runningOffset = baseRecords;
  std::size_t records = 0U;
  for (std::size_t i = 0U; i < totalCells; ++i) {
    const std::size_t count = scratch.cells[i]->arrivals.size();
    if (runningOffset >= H5S_UNLIMITED ||
        count >= H5S_UNLIMITED - runningOffset ||
        count > std::numeric_limits<std::size_t>::max() - records)
      throw std::runtime_error("batch arrival record count overflow");
    countsOut[i] = count;
    runningOffset += count;
    offsetsOut[i + 1U] = runningOffset;
    records += count;
  }
  if (alwaysValidateRecords || records > kArrivalWriteStripe) {
    for (const TargetChannelArrivals* ch : scratch.cells) {
      for (const auto& v : ch->arrivals) checkArrivalRecord(v);
    }
  }
  return records;
}

void flushPreparedArrivalBlock(
    auto& s,
    bool& productFailed,
    const Hdf5ResultsWriterTestHooks& testHooks,
    TrajectoryArrivalScratch& scratch,
    std::size_t blockWaypoints,
    std::size_t records,
    bool alreadyValidated) {
  const std::size_t totalCells = scratch.cells.size();
  const hsize_t baseRecords = s.records;
  const std::size_t stripeCapacity = std::min(records, kArrivalWriteStripe);
  if (stripeCapacity > 0U) {
    scratch.amp.resize(stripeCapacity);
    scratch.phaseRad.resize(stripeCapacity);
    scratch.delayReal.resize(stripeCapacity);
    scratch.sourceAngle.resize(stripeCapacity);
    scratch.receiverAngle.resize(stripeCapacity);
    scratch.top.resize(stripeCapacity);
    scratch.bottom.resize(stripeCapacity);
    scratch.phaseDeg.resize(stripeCapacity);
  }

  // Single-stripe path validates + packs into scratch BEFORE touching any HDF5
  // dataset so invalid records cannot partially mutate the file.
  if (records > 0U && records <= kArrivalWriteStripe) {
    double* const ampOut = scratch.amp.data();
    double* const phaseRadOut = scratch.phaseRad.data();
    double* const delayOut = scratch.delayReal.data();
    double* const srcAngOut = scratch.sourceAngle.data();
    double* const rcvAngOut = scratch.receiverAngle.data();
    uint32_t* const topOut = scratch.top.data();
    uint32_t* const botOut = scratch.bottom.data();
    double* const phaseDegOut = scratch.phaseDeg.data();
    std::size_t out = 0U;
    for (const TargetChannelArrivals* ch : scratch.cells) {
      for (const auto& v : ch->arrivals) {
        if (!alreadyValidated) checkArrivalRecord(v);
        ampOut[out] = v.amplitude;
        phaseRadOut[out] = v.phaseDegrees * std::numbers::pi / 180;
        delayOut[out] = v.delaySeconds;
        srcAngOut[out] = v.sourceAngleDegrees;
        rcvAngOut[out] = v.receiverAngleDegrees;
        topOut[out] = v.topBounceCount;
        botOut[out] = v.bottomBounceCount;
        phaseDegOut[out] = v.phaseDegrees;
        ++out;
      }
    }
  }

  try {
    const auto cellAt = s.done * s.frequencies.size() * s.elementDepths.size();
    writeBlockDatasetHandle(s.offsetsDataset, scratch.offsets.data(), scratch.offsets.size(),
                            {cellAt}, {scratch.offsets.size()});
    if (testHooks.duringBlockWrite) [[unlikely]]
      testHooks.duringBlockWrite();
    if (totalCells > 0U) {
      const std::vector<hsize_t> start{s.done, 0, 0};
      const std::vector<hsize_t> shape{blockWaypoints, s.frequencies.size(), s.elementDepths.size()};
      Handle cellMemory(H5Screate_simple(static_cast<int>(shape.size()), shape.data(), nullptr), H5Sclose);
      writeBlockDatasetHandle(s.countDataset, scratch.counts.data(), totalCells, start, shape, cellMemory);
      if (scratch.valid.size() < totalCells) scratch.valid.resize(totalCells, uint8_t{1});
      writeBlockDatasetHandle(s.validDataset, scratch.valid.data(), totalCells, start, shape, cellMemory);
    }

    if (records > 0U) {
      const hsize_t total = baseRecords + records;
      for (const hid_t ds : s.columnDatasets) ok(H5Dset_extent(ds, &total));

      auto flushStripe = [&](hsize_t at, std::size_t count, hid_t memSpace) {
        writeArrivalStripeHandle(s.columnDatasets[0U], scratch.amp.data(), at, count, memSpace);
        writeArrivalStripeHandle(s.columnDatasets[1U], scratch.phaseRad.data(), at, count, memSpace);
        writeArrivalStripeHandle(s.columnDatasets[2U], scratch.delayReal.data(), at, count, memSpace);
        writeArrivalStripeHandle(s.columnDatasets[3U], scratch.sourceAngle.data(), at, count, memSpace);
        writeArrivalStripeHandle(s.columnDatasets[4U], scratch.receiverAngle.data(), at, count, memSpace);
        writeArrivalStripeHandle(s.columnDatasets[5U], scratch.top.data(), at, count, memSpace);
        writeArrivalStripeHandle(s.columnDatasets[6U], scratch.bottom.data(), at, count, memSpace);
        writeArrivalStripeHandle(s.columnDatasets[7U], scratch.phaseDeg.data(), at, count, memSpace);
      };

      if (records <= kArrivalWriteStripe) {
        const hsize_t recCount = records;
        Handle recMemory(H5Screate_simple(1, &recCount, nullptr), H5Sclose);
        flushStripe(baseRecords, records, recMemory);
      } else {
        const hsize_t fullStripe = kArrivalWriteStripe;
        Handle fullMemory(H5Screate_simple(1, &fullStripe, nullptr), H5Sclose);
        double* const ampOut = scratch.amp.data();
        double* const phaseRadOut = scratch.phaseRad.data();
        double* const delayOut = scratch.delayReal.data();
        double* const srcAngOut = scratch.sourceAngle.data();
        double* const rcvAngOut = scratch.receiverAngle.data();
        uint32_t* const topOut = scratch.top.data();
        uint32_t* const botOut = scratch.bottom.data();
        double* const phaseDegOut = scratch.phaseDeg.data();
        hsize_t written = 0U;
        std::size_t out = 0U;
        for (const TargetChannelArrivals* ch : scratch.cells) {
          const auto& arrivals = ch->arrivals;
          std::size_t idx = 0U;
          const std::size_t n = arrivals.size();
          while (idx < n) {
            const std::size_t take = std::min(n - idx, kArrivalWriteStripe - out);
            for (std::size_t k = 0U; k < take; ++k) {
              const auto& v = arrivals[idx + k];
              ampOut[out + k] = v.amplitude;
              phaseRadOut[out + k] = v.phaseDegrees * std::numbers::pi / 180;
              delayOut[out + k] = v.delaySeconds;
              srcAngOut[out + k] = v.sourceAngleDegrees;
              rcvAngOut[out + k] = v.receiverAngleDegrees;
              topOut[out + k] = v.topBounceCount;
              botOut[out + k] = v.bottomBounceCount;
              phaseDegOut[out + k] = v.phaseDegrees;
            }
            idx += take;
            out += take;
            if (out == kArrivalWriteStripe) {
              flushStripe(baseRecords + written, kArrivalWriteStripe, fullMemory);
              written += kArrivalWriteStripe;
              out = 0U;
            }
          }
        }
        if (out > 0U) {
          const hsize_t remCount = out;
          Handle remMemory(H5Screate_simple(1, &remCount, nullptr), H5Sclose);
          flushStripe(baseRecords + written, out, remMemory);
        }
      }
    }
  } catch (...) {
    s.writeFailed = true;
    productFailed = true;
    throw;
  }
  s.records += records;
  s.done += blockWaypoints;
}
}  // namespace

void Hdf5ResultsWriter::writeTrajectoryArrivals(const TrajectoryArrivalsResult& r,
                                           const ReceiverArrayConfig& a,
                                           const std::vector<double>& f) {
  if (r.waypointArrivals.empty() || f.empty() || !a.elementCount())
    throw std::runtime_error("empty batch arrivals");
  if (impl_->arrivalStream) throw std::logic_error("trajectory arrival product already open");
  // A whole result is validated once before its product is created; then written directly.
  const auto frequencyIndices = buildFrequencyIndexMap(f);
  auto& scratch = impl_->trajectoryArrivalScratch;
  const std::size_t records = prepareArrivalCells(
      r.waypointArrivals, f, frequencyIndices, a.elementDepthsMeters, 0U, scratch, true);
  std::vector<TargetPoint> w;
  w.reserve(r.waypointArrivals.size());
  for (const auto& wp : r.waypointArrivals) w.push_back(wp.targetPoint);
  beginTrajectoryArrivals(r.beamConfiguration, w, a, f);
  flushPreparedArrivalBlock(*impl_->arrivalStream, impl_->productFailed, impl_->testHooks,
                            scratch, r.waypointArrivals.size(), records, true);
  endTrajectoryArrivals();
}

void Hdf5ResultsWriter::beginTrajectoryArrivals(const std::string& beamConfiguration,
                                                const std::vector<TargetPoint>& waypoints,
                                                const ReceiverArrayConfig& a, const std::vector<double>& f) {
  // The trajectory ARR product written block by block (appendTrajectoryArrivals, waypoints in order), so a caller
  // can release each block of arrivals once it is written. The arrival columns are extendible;
  // counts and offsets are written with each block. The datasets and attributes
  // are those of a single write of the whole result.
  if (waypoints.empty() || f.empty() || !a.elementCount())
    throw std::runtime_error("empty batch arrivals");
  if (impl_->arrivalStream) throw std::logic_error("trajectory arrival product already open");
  const std::vector<hsize_t> dimensions{waypoints.size(), f.size(), a.elementCount()};
  const auto cellCount = size(dimensions);
  if (cellCount == std::numeric_limits<std::size_t>::max())
    throw std::runtime_error("batch arrival offset count overflow");
  auto frequencyIndices = buildFrequencyIndexMap(f);
  auto& s = impl_->arrivalStream.emplace();
  try {
    s.waypoints = waypoints.size();
    s.frequencies = f;
    s.elementDepths = a.elementDepthsMeters;
    s.frequencyIndices = std::move(frequencyIndices);
    s.product = impl_->product("trajectory_arr");
    if (impl_->testHooks.afterProductCreated) [[unlikely]]
      impl_->testHooks.afterProductCreated();
    const auto& p = s.product;
    ga(impl_->file, p, "arrival_model", arrivalModelName());
    ga(impl_->file, p, "beam_configuration", beamConfiguration);
    trajectoryAxes(impl_->file, p, waypoints, a, f);
    const std::string base = p + "/arrivals/";
    s.offsetsDataset = createBlockDatasetOpen<uint64_t>(impl_->file, base + "offsets",
                                                        {cellCount + 1U}, "cell_boundary");
    s.countDataset = createBlockDatasetOpen<uint64_t>(impl_->file, base + "count",
                                                      dimensions, "waypoint,frequency,element");
    s.validDataset = createBlockDatasetOpen<uint8_t>(impl_->file, base + "valid",
                                                     dimensions, "waypoint,frequency,element");
    hsize_t dim = 0;
    hsize_t maximum = H5S_UNLIMITED;
    Handle colSpace(H5Screate_simple(1, &dim, &maximum), H5Sclose);
    Handle colProp(H5Pcreate(H5P_DATASET_CREATE), H5Pclose);
    hsize_t chunk = kArrivalChunk;
    ok(H5Pset_chunk(colProp, 1, &chunk));
    Handle utf8Type(H5Tcopy(H5T_C_S1), H5Tclose);
    ok(H5Tset_size(utf8Type, H5T_VARIABLE));
    ok(H5Tset_cset(utf8Type, H5T_CSET_UTF8));
    Handle scalarSpace(H5Screate(H5S_SCALAR), H5Sclose);
    const auto real = [&](const char* name, const char* units, const char* quantity) -> hid_t {
      return createArrivalColumnOpen<double>(impl_->file, base + name, colSpace, colProp,
                                             utf8Type, scalarSpace, units, quantity, "solver-normalized");
    };
    s.columnDatasets[0U] = real("amplitude", "solver-normalized", "amplitude");
    ga(impl_->file, base, "raw_amplitude_available", "false");
    s.columnDatasets[1U] = real("phase_rad", "rad", "phase");
    s.columnDatasets[2U] = real("delay_real_s", "s", "delay");
    s.columnDatasets[3U] = real("source_angle_deg", "degree", "angle");
    s.columnDatasets[4U] = real("receiver_angle_deg", "degree", "angle");
    s.columnDatasets[5U] = createArrivalColumnOpen<uint32_t>(
        impl_->file, base + "top_bounces", colSpace, colProp, utf8Type, scalarSpace, "1", "", "none");
    s.columnDatasets[6U] = createArrivalColumnOpen<uint32_t>(
        impl_->file, base + "bottom_bounces", colSpace, colProp, utf8Type, scalarSpace, "1", "", "none");
    s.columnDatasets[7U] = createArrivalColumnOpen<double>(
        impl_->file, base + "native/phase_deg", colSpace, colProp, utf8Type, scalarSpace, "degree", "", "none");
  } catch (...) {
    s.closeHandles();
    impl_->arrivalStream.reset();
    impl_->productFailed = true;
    throw;
  }
}

void Hdf5ResultsWriter::appendTrajectoryArrivals(std::span<const TargetWaypointArrivals> block) {
  if (!impl_->arrivalStream) throw std::logic_error("no trajectory arrival product open");
  auto& s = *impl_->arrivalStream;
  if (s.writeFailed)
    throw std::runtime_error("trajectory arrival stream failed on a previous write");
  if (block.size() > s.waypoints - s.done)
    throw std::runtime_error("batch arrivals exceed the declared waypoints");
  auto& scratch = impl_->trajectoryArrivalScratch;
  const std::size_t records = prepareArrivalCells(
      block, s.frequencies, s.frequencyIndices, s.elementDepths, s.records, scratch, false);
  const bool alreadyValidated = records > kArrivalWriteStripe;
  flushPreparedArrivalBlock(s, impl_->productFailed, impl_->testHooks,
                            scratch, block.size(), records, alreadyValidated);
}

void Hdf5ResultsWriter::endTrajectoryArrivals() {
  if (!impl_->arrivalStream) throw std::logic_error("no trajectory arrival product open");
  auto& s = *impl_->arrivalStream;
  if (s.writeFailed)
    throw std::runtime_error("trajectory arrival stream failed on a previous write");
  if (s.done != s.waypoints) throw std::runtime_error("batch arrivals missing waypoints");
  const std::string p = s.product;
  const std::string base = p + "/arrivals/";
  const hsize_t totalRecords = s.records;
  // Close all open dataset handles (especially native/phase_deg) BEFORE unlinking on empty arrivals.
  s.closeHandles();
  try {
    if (totalRecords == 0U) ok(H5Ldelete(impl_->file, (base + "native/phase_deg").c_str(), H5P_DEFAULT));
    else ga(impl_->file, base, "phase_conversion", "phase_rad=phase_deg*pi/180");
    ga(impl_->file, base, "parameterization", "real_amplitude_phase_delay_v1");
    ga(impl_->file, base, "amplitude_semantics", "real amplitude includes imaginary-delay attenuation at the declared frequency");
    ga(impl_->file, base, "delay_semantics", "finite nonnegative real delay in seconds");
    ga(impl_->file, base, "time_domain_compatible", "true");
    ga(impl_->file, base, "time_domain_model", "carrier_exact_linear_envelope_v1");
    ga(impl_->file, p + "/arrivals", "model", arrivalModelName());
    ga(impl_->file, p + "/arrivals", "arrival_order",
       "Gather result order; cell-local index");
  } catch (...) {
    s.writeFailed = true;
    impl_->productFailed = true;
    throw;
  }
  impl_->arrivalStream.reset();
}
}  // namespace swift_ray::io
