#include "swift_ray/io/hdf5_results_writer.hpp"
#include "../io/hdf5_results_writer_detail.hpp"
#include "forward_product_values.hpp"
#include "swift_ray/core/cache/ray_path_cache.hpp"
#include "swift_ray/core/field/real_arrival.hpp"
#include "swift_ray/grid/forward_arrival_pipeline.hpp"
#include "swift_ray/grid/forward_tl_pipeline.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <variant>
#include <unistd.h>

namespace swift_ray::io {
using namespace detail;
namespace {
std::string quantity(grid::ForwardTlQuantity q) {
  switch (q) {
    case grid::ForwardTlQuantity::ComplexPressure:
      return "complex_pressure";
    case grid::ForwardTlQuantity::VerticalDerivative:
      return "vertical_derivative";
    case grid::ForwardTlQuantity::HorizontalDerivative:
      return "horizontal_derivative";
    case grid::ForwardTlQuantity::LegacySelectorPressure:
      return "legacy_selector_pressure";
    case grid::ForwardTlQuantity::Intensity:
      return "normalized_intensity";
    case grid::ForwardTlQuantity::VerticalDerivativeIntensity:
      return "vertical_derivative_normalized_intensity";
    case grid::ForwardTlQuantity::HorizontalDerivativeIntensity:
      return "horizontal_derivative_normalized_intensity";
    case grid::ForwardTlQuantity::LegacySelectorIntensity:
      return "legacy_selector_normalized_intensity";
  }
  throw std::runtime_error("unknown quantity");
}
std::size_t blockIndex(const auto& g, std::size_t source,
                       std::size_t frequency, bool arrival) {
  if (g.arrival != arrival || g.writeFailed || g.done >= g.blocks || source >= g.dims[0] ||
      frequency >= g.dims[1] || g.seen.at(source * g.dims[1] + frequency))
    throw std::runtime_error(arrival ? "ARR block mismatch/order"
                                     : "TL blocks must be complete in source/frequency order");
  return source * g.dims[1] + frequency;
}

void beginTlBlock(auto& impl, auto& g, std::size_t source,
                  std::size_t frequency, const std::string& q) {
  impl.activeBlock = blockIndex(g, source, frequency, false);
  if (!g.q.empty() && g.q != q) throw std::runtime_error("mixed TL quantities");
  g.q = q;
}

void finishTlBlock(const auto& impl, auto& g) {
  g.seen[impl.activeBlock] = 1;
  ++g.done;
}

void clearArrivalColumns(ArrCols& c) {
  for (auto* column : {&c.amp, &c.raw, &c.phase, &c.dr, &c.sa, &c.ra}) column->clear();
  c.top.clear();
  c.bottom.clear();
  c.count.clear();
}

void appendArrival(ArrCols& c, const grid::ForwardArrival& a) {
  if (a.topBounceCount < 0 || a.bottomBounceCount < 0) [[unlikely]]
    throw std::runtime_error("negative bounce count");
  if (!std::isfinite(a.amplitude) || !std::isfinite(a.rawAmplitude) ||
      !std::isfinite(a.phaseRadians) || !std::isfinite(a.delaySeconds) ||
      !std::isfinite(a.sourceAngleDegrees) || !std::isfinite(a.receiverAngleDegrees)) [[unlikely]]
    throw std::runtime_error("nonfinite arrival record");
  if (a.amplitude < 0 || a.delaySeconds < 0) [[unlikely]]
    throw std::runtime_error("negative ARR amplitude or delay");
  c.amp.push_back(a.amplitude);
  c.raw.push_back(a.rawAmplitude);
  c.phase.push_back(a.phaseRadians);
  c.dr.push_back(a.delaySeconds);
  c.sa.push_back(a.sourceAngleDegrees);
  c.ra.push_back(a.receiverAngleDegrees);
  c.top.push_back(static_cast<uint32_t>(a.topBounceCount));
  c.bottom.push_back(static_cast<uint32_t>(a.bottomBounceCount));
}

void finishArrivalCell(ArrCols& c, std::size_t count) {
  c.count.push_back(count);
}

void forEachArrivalColumn(auto& c, const auto& visit) {
  visit("amplitude", "solver-normalized", "amplitude", c.amp);
  visit("raw_amplitude", "solver-normalized", "raw_amplitude", c.raw);
  visit("phase_rad", "rad", "phase_rad", c.phase);
  visit("delay_real_s", "s", "delay_real_s", c.dr);
  visit("source_angle_deg", "degree", "source_angle_deg", c.sa);
  visit("receiver_angle_deg", "degree", "receiver_angle_deg", c.ra);
  visit("top_bounces", "1", "bounce count", c.top);
  visit("bottom_bounces", "1", "bounce count", c.bottom);
}

void writeUtf8StringAttr(hid_t obj, hid_t utf8Type, hid_t scalarSpace,
                         const char* name, const char* value) {
  Handle a(H5Acreate2(obj, name, utf8Type, scalarSpace, H5P_DEFAULT, H5P_DEFAULT),
           H5Aclose);
  ok(H5Awrite(a, utf8Type, &value));
}

void createArrivalDatasets(hid_t file, auto& g) {
  try {
    const auto base = g.path + "/arrivals/";
    const auto cells = size(g.dims);
    if (cells == std::numeric_limits<std::size_t>::max())
      throw std::runtime_error("Grid ARR offset count overflow");
    g.countDataset = createGridMetadataDatasetOpen(file, base + "count", g.dims, g.axes, uint64_t{0});
    g.offsetsDataset = createGridMetadataDatasetOpen(
        file, base + "offsets", {cells + 1U}, "cell_boundary", uint64_t{0});
    createGridMetadataDataset(file, base + "valid", g.dims, g.axes, uint8_t{1});
    g.diagnosticsGroup = H5Gopen2(file, (g.path + "/diagnostics").c_str(), H5P_DEFAULT);
    if (g.diagnosticsGroup < 0)
      throw std::runtime_error("HDF5 diagnostics group open failed");
    const hsize_t extent = 0U, maximum = H5S_UNLIMITED, chunk = 8192U;
    Handle space(H5Screate_simple(1, &extent, &maximum), H5Sclose);
    Handle properties(H5Pcreate(H5P_DATASET_CREATE), H5Pclose);
    ok(H5Pset_chunk(properties, 1, &chunk));
    Handle utf8Type(H5Tcopy(H5T_C_S1), H5Tclose);
    ok(H5Tset_size(utf8Type, H5T_VARIABLE));
    ok(H5Tset_cset(utf8Type, H5T_CSET_UTF8));
    Handle scalarSpace(H5Screate(H5S_SCALAR), H5Sclose);
    const ArrCols columns;
    std::size_t colIdx = 0U;
    forEachArrivalColumn(columns, [&]<typename T>(const char* name, const char* units,
                                                 const char* quantity, const std::vector<T>&) {
      Handle dataset(H5Dcreate2(file, (base + name).c_str(), disk<T>(), space, H5P_DEFAULT,
                               properties, H5P_DEFAULT), H5Dclose);
      writeUtf8StringAttr(dataset, utf8Type, scalarSpace, "axis_names", "arrival");
      writeUtf8StringAttr(dataset, utf8Type, scalarSpace, "units", units);
      writeUtf8StringAttr(dataset, utf8Type, scalarSpace, "quantity", quantity);
      writeUtf8StringAttr(dataset, utf8Type, scalarSpace, "normalization",
                          "native solver source/range normalization");
      g.arrivalColumnDatasets[colIdx++] = dataset.id;
      dataset.id = -1;
    });
  } catch (...) {
    g.closeHandles();
    throw;
  }
}

template <typename T>
void writeArrivalSlice(hid_t dataset, const std::vector<T>& values, std::size_t rank,
                       const hsize_t* start, const hsize_t* shape) {
  if (values.empty()) return;
  Handle space(H5Dget_space(dataset), H5Sclose);
  ok(H5Sselect_hyperslab(space, H5S_SELECT_SET, start, nullptr, shape, nullptr));
  Handle memory(H5Screate_simple(static_cast<int>(rank), shape, nullptr), H5Sclose);
  ok(H5Dwrite(dataset, mem<T>(), memory, space, H5P_DEFAULT, values.data()));
}

void appendArrivalBlock(auto& g, ArrCols& c, const std::vector<hsize_t>& shape) {
  const auto at = g.arrivalRecords;
  const hsize_t records = c.amp.size();
  if (records >= H5S_UNLIMITED - at)
    throw std::runtime_error("Grid ARR record count overflow");
  const hsize_t end = at + records;
  std::vector<hsize_t> countStart(shape.size(), 0U);
  countStart[0] = g.done / g.dims[1];
  countStart[1] = g.done % g.dims[1];
  writeArrivalSlice(g.countDataset, c.count, shape.size(), countStart.data(), shape.data());

  auto offset = at;
  for (auto& count : c.count) {
    if (count > end - offset) throw std::runtime_error("Grid ARR block record count mismatch");
    offset += count;
    count = offset;
  }
  if (offset != end) throw std::runtime_error("Grid ARR block record count mismatch");
  const hsize_t cells = c.count.size();
  const hsize_t offsetStart = g.done * cells + 1U;  // The first offset uses its zero fill.
  writeArrivalSlice(g.offsetsDataset, c.count, 1U, &offsetStart, &cells);

  if (records != 0U) {
    Handle memory(H5Screate_simple(1, &records, nullptr), H5Sclose);
    std::size_t colIdx = 0U;
    forEachArrivalColumn(c, [&]<typename T>(const char*, const char*, const char*,
                                            const std::vector<T>& values) {
      const hid_t dataset = g.arrivalColumnDatasets[colIdx++];
      ok(H5Dset_extent(dataset, &end));
      Handle space(H5Dget_space(dataset), H5Sclose);
      ok(H5Sselect_hyperslab(space, H5S_SELECT_SET, &at, nullptr, &records, nullptr));
      ok(H5Dwrite(dataset, mem<T>(), memory, space, H5P_DEFAULT, values.data()));
    });
  }
  g.arrivalRecords = end;
  ++g.done;
}

template <typename T>
void spoolWrite(std::FILE* file, const T* values, std::size_t count) {
  if (count && std::fwrite(values, sizeof(T), count, file) != count)
    throw std::runtime_error("Cannot write Grid ARR temporary block");
}

template <typename T>
void spoolRead(std::FILE* file, T* values, std::size_t count) {
  if (count && std::fread(values, sizeof(T), count, file) != count)
    throw std::runtime_error("Cannot read Grid ARR temporary block");
}

std::FILE* openArrivalSpool(const std::filesystem::path& directory) {
  // Use the output filesystem for spill capacity. Unlink the private file
  // immediately so that closing the descriptor also releases it on errors.
  auto path = (directory / ".swift-arr-XXXXXX").string();
  const int descriptor = ::mkstemp(path.data());
  if (descriptor < 0)
    throw std::runtime_error("Cannot create Grid ARR temporary file in " + directory.string());
  if (::unlink(path.c_str()) != 0) {
    ::close(descriptor);
    throw std::runtime_error("Cannot unlink Grid ARR temporary file " + path);
  }
  if (auto* file = ::fdopen(descriptor, "w+b")) return file;
  ::close(descriptor);
  throw std::runtime_error("Cannot open Grid ARR temporary stream");
}

void spoolArrivalBlock(auto& g, const std::filesystem::path& directory,
                       std::size_t block, const ArrCols& c) {
  if (!g.arrivalSpool) g.arrivalSpool.reset(openArrivalSpool(directory));
  auto* file = g.arrivalSpool.get();
  if (::fseeko(file, 0, SEEK_END) != 0)
    throw std::runtime_error("Cannot seek Grid ARR temporary file");
  const auto at = ::ftello(file);
  if (at < 0) throw std::runtime_error("Cannot get Grid ARR temporary block position");
  const auto records = c.amp.size();
  spoolWrite(file, &records, 1U);
  spoolWrite(file, c.count.data(), c.count.size());
  forEachArrivalColumn(c, [&](const char*, const char*, const char*, const auto& values) {
    spoolWrite(file, values.data(), values.size());
  });
  g.pendingArrivals.emplace(block, at);
}

void readSpooledArrivalBlock(std::FILE* file, off_t at, ArrCols& c, std::size_t cells) {
  if (::fseeko(file, at, SEEK_SET) != 0)
    throw std::runtime_error("Cannot seek Grid ARR temporary block");
  std::size_t records{};
  spoolRead(file, &records, 1U);
  c.count.resize(cells);
  spoolRead(file, c.count.data(), cells);
  forEachArrivalColumn(c, [&](const char*, const char*, const char*, auto& values) {
    values.resize(records);
    spoolRead(file, values.data(), records);
  });
}

void finishArrivalBlock(
    auto& impl, auto& g, std::size_t block, std::size_t capacity,
    const core::ArrivalAccumulationStatistics& accumulation) {
  auto& c = impl.gridArrivalColumns;
  auto shape = g.dims;
  shape[0] = shape[1] = 1;
  const auto cells = size(shape);
  if (c.count.size() != cells) throw std::runtime_error("ARR block mismatch/order");

  try {
    // A block's final record offset is known once all preceding counts are
    // known. Keep the ordered prefix in the result and spool only gaps.
    if (block == g.done) appendArrivalBlock(g, c, shape);
    else spoolArrivalBlock(g, impl.directory, block, c);
    while (!g.pendingArrivals.empty() && g.pendingArrivals.begin()->first == g.done) {
      const auto pending = g.pendingArrivals.begin();
      readSpooledArrivalBlock(g.arrivalSpool.get(), pending->second, c, cells);
      appendArrivalBlock(g, c, shape);
      g.pendingArrivals.erase(pending);
    }
    if (g.pendingArrivals.empty()) g.arrivalSpool.reset();

    const std::string blockName = "block_" + std::to_string(block);
    Handle blockGroup(H5Gcreate2(g.diagnosticsGroup, blockName.c_str(),
                                 H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose);
    Handle utf8Type(H5Tcopy(H5T_C_S1), H5Tclose);
    ok(H5Tset_size(utf8Type, H5T_VARIABLE));
    ok(H5Tset_cset(utf8Type, H5T_CSET_UTF8));
    Handle scalarSpace(H5Screate(H5S_SCALAR), H5Sclose);
    const std::string capStr = std::to_string(capacity);
    const std::string repStr = std::to_string(accumulation.weakestReplacementCount);
    const std::string disStr = std::to_string(accumulation.capacityDiscardCount);
    const std::string satStr = std::to_string(accumulation.saturatedCellCount);
    writeUtf8StringAttr(blockGroup, utf8Type, scalarSpace, "scope", "source-frequency block");
    writeUtf8StringAttr(blockGroup, utf8Type, scalarSpace, "capacity", capStr.c_str());
    writeUtf8StringAttr(blockGroup, utf8Type, scalarSpace, "replacement", repStr.c_str());
    writeUtf8StringAttr(blockGroup, utf8Type, scalarSpace, "discard", disStr.c_str());
    writeUtf8StringAttr(blockGroup, utf8Type, scalarSpace, "saturation", satStr.c_str());
  } catch (...) {
    g.writeFailed = true;
    impl.productFailed = true;
    throw;
  }
  g.seen[block] = 1;
}

template <typename Workspace>
void writeArrivalWorkspace(auto& impl, std::size_t id,
                           const core::SimulationCase& simulation, std::size_t source,
                           std::size_t frequency, const Workspace& workspace) {
  auto& g = impl.grids.at(id);
  const auto block = blockIndex(g, source, frequency, true);
  const auto& receivers = simulation.receivers();
  const double frequencyHz = simulation.frequencies().values().at(frequency);
  if (workspace.rangeCount() != receivers.rangeCount() ||
      workspace.depthCount() != receivers.receiversPerRange() ||
      workspace.frequency() != frequencyHz)
    throw std::runtime_error("ARR workspace does not match the grid or frequency");
  if (!std::isfinite(frequencyHz) || frequencyHz <= 0.0)
    throw std::invalid_argument(
        "REAL ARR requires finite parameters, positive frequency, and nonnegative amplitude and delay");
  const std::size_t rangeCount = receivers.rangeCount();
  const std::size_t depthCount = receivers.receiversPerRange();
  const std::size_t cellCount = rangeCount * depthCount;
  std::size_t totalArrivals = 0U;
  for (std::size_t r = 0U; r < rangeCount; ++r) {
    for (std::size_t d = 0U; d < depthCount; ++d) {
      totalArrivals += workspace.arrivalsAt(d, r).size();
    }
  }
  auto& c = impl.gridArrivalColumns;
  c.count.resize(cellCount);
  c.amp.resize(totalArrivals);
  c.raw.resize(totalArrivals);
  c.phase.resize(totalArrivals);
  c.dr.resize(totalArrivals);
  c.sa.resize(totalArrivals);
  c.ra.resize(totalArrivals);
  c.top.resize(totalArrivals);
  c.bottom.resize(totalArrivals);

  double* const ampOut = c.amp.data();
  double* const rawOut = c.raw.data();
  double* const phaseOut = c.phase.data();
  double* const drOut = c.dr.data();
  double* const saOut = c.sa.data();
  double* const raOut = c.ra.data();
  uint32_t* const topOut = c.top.data();
  uint32_t* const bottomOut = c.bottom.data();
  uint64_t* const countOut = c.count.data();

  const auto sourceGeometry = simulation.sourceGeometry();
  const auto& ranges = receivers.ranges();
  std::size_t outIndex = 0U;
  std::size_t cellIndex = 0U;
  for (std::size_t r = 0U; r < rangeCount; ++r) {
    const double scale = grid::detail::arrivalOutputScale(sourceGeometry, ranges[r]);
    for (std::size_t d = 0U; d < depthCount; ++d) {
      const auto arrivals = workspace.arrivalsAt(d, r);
      countOut[cellIndex++] = arrivals.size();
      for (const auto& arrival : arrivals) {
        const double rawAmp = static_cast<double>(arrival.amplitude);
        const double scaledAmp = scale * rawAmp;
        const double phase = static_cast<double>(arrival.phaseRadians);
        const double delayReal = static_cast<double>(arrival.delaySeconds.real());
        const double delayImag = static_cast<double>(arrival.delaySeconds.imag());
        if (!std::isfinite(scaledAmp) || scaledAmp < 0.0 || !std::isfinite(phase) ||
            !std::isfinite(delayReal) || !std::isfinite(delayImag) ||
            core::hasNegativeArrivalDelay(delayReal)) [[unlikely]] {
          throw std::invalid_argument(
              "REAL ARR requires finite parameters, positive frequency, and nonnegative amplitude and delay");
        }
        double amp = scaledAmp;
        if (scaledAmp != 0.0 && delayImag != 0.0) [[unlikely]] {
          amp = core::detail::realArrivalFromLogAmplitude(
                    std::log(static_cast<long double>(scaledAmp)), phase,
                    std::complex<double>(delayReal, delayImag), frequencyHz)
                    .amplitude;
        }
        if (arrival.topBounceCount < 0 || arrival.bottomBounceCount < 0) [[unlikely]] {
          throw std::runtime_error("negative bounce count");
        }
        const double srcAngle = static_cast<double>(arrival.sourceDeclinationDegrees);
        const double rcvAngle = static_cast<double>(arrival.receiverDeclinationDegrees);
        if (!std::isfinite(rawAmp) || !std::isfinite(srcAngle) ||
            !std::isfinite(rcvAngle)) [[unlikely]] {
          throw std::runtime_error("nonfinite arrival record");
        }
        ampOut[outIndex] = amp;
        rawOut[outIndex] = rawAmp;
        phaseOut[outIndex] = phase;
        drOut[outIndex] = delayReal;
        saOut[outIndex] = srcAngle;
        raOut[outIndex] = rcvAngle;
        topOut[outIndex] = static_cast<uint32_t>(arrival.topBounceCount);
        bottomOut[outIndex] = static_cast<uint32_t>(arrival.bottomBounceCount);
        ++outIndex;
      }
    }
  }
  finishArrivalBlock(impl, g, block, workspace.capacity().arrivalsPerCell,
                     grid::detail::arrivalOutputStatistics(workspace));
}

}  // namespace

std::size_t Hdf5ResultsWriter::beginGridTl(const grid::ForwardTlResult& r,
                                           const std::vector<double>& s,
                                           const std::vector<double>& a,
                                           const std::vector<double>& f) {
  static_cast<void>(runMode(r.runMode));
  static_cast<void>(beamName(r.beamFamily));
  auto id = impl_->grid(r.receivers, s, a, f, false);
  try {
    if (impl_->testHooks.afterProductCreated) [[unlikely]]
      impl_->testHooks.afterProductCreated();
    auto& p = impl_->grids.at(id).path;
    semantics(impl_->file, p, r.runMode, r.beamFamily, r.coordinates,
              r.sourceGeometry);
    ga(impl_->file, p, "selector",
       r.selector == swift_ray::core::FieldComponent::Pressure   ? "P"
       : r.selector == swift_ray::core::FieldComponent::Vertical ? "V"
                                                           : "H");
    return id;
  } catch (...) {
    impl_->productFailed = true;
    auto it = impl_->grids.find(id);
    if (it != impl_->grids.end()) {
      it->second.closeHandles();
      impl_->grids.erase(it);
    }
    throw;
  }
}
std::size_t Hdf5ResultsWriter::beginGridArr(const grid::ForwardArrivalResult& r,
                                            const std::vector<double>& s,
                                            const std::vector<double>& a,
                                            const std::vector<double>& f) {
  static_cast<void>(runMode(r.runMode));
  static_cast<void>(beamName(r.beamFamily));
  auto id = impl_->grid(r.receivers, s, a, f, true);
  try {
    if (impl_->testHooks.afterProductCreated) [[unlikely]]
      impl_->testHooks.afterProductCreated();
    auto& grid = impl_->grids.at(id);
    semantics(impl_->file, grid.path, r.runMode, r.beamFamily,
              r.coordinates, r.sourceGeometry);
    const auto arrivals = grid.path + "/arrivals";
    ga(impl_->file, arrivals, "parameterization", "real_amplitude_phase_delay_v1");
    ga(impl_->file, arrivals, "amplitude_semantics", "real amplitude includes imaginary-delay attenuation at the declared frequency");
    ga(impl_->file, arrivals, "delay_semantics", "finite nonnegative real delay in seconds");
    ga(impl_->file, arrivals, "time_domain_compatible", "true");
    ga(impl_->file, arrivals, "time_domain_model", "carrier_exact_linear_envelope_v1");
    ga(impl_->file, arrivals, "arrival_order", "native AddArr encounter order");
    ga(impl_->file, arrivals, "raw_amplitude_native_type", "float32 widened to float64");
    createArrivalDatasets(impl_->file, grid);
    return id;
  } catch (...) {
    impl_->productFailed = true;
    auto it = impl_->grids.find(id);
    if (it != impl_->grids.end()) {
      it->second.closeHandles();
      impl_->grids.erase(it);
    }
    throw;
  }
}
void Hdf5ResultsWriter::writeGridTlBlock(std::size_t id,
                                         const grid::ForwardTlBlock& b) {
  auto& g = impl_->grids.at(id);
  const auto q = quantity(b.quantity);
  auto count = g.dims;
  count[0] = count[1] = 1;
  const std::size_t expectedValues = size(count);
  const std::size_t providedValues = std::visit(
      [](const auto& v) { return v.values.size(); }, b.field);
  if (providedValues != expectedValues)
    throw std::runtime_error("TL block size mismatch");
  beginTlBlock(*impl_, g, b.sourceIndex, b.frequencyIndex, q);
  try {
    std::visit(
        [&](const auto& v) {
          using T = std::decay_t<decltype(v)>;
          if constexpr (std::is_same_v<T, grid::ForwardTlIntensityValues>) {
            impl_->slab(g, "intensity", v.values, q);
            if (impl_->testHooks.duringBlockWrite) [[unlikely]]
              impl_->testHooks.duringBlockWrite();
          } else {
            auto& column = impl_->gridFieldColumn;
            column.resize(v.values.size());
            std::transform(v.values.begin(), v.values.end(), column.begin(),
                           [](auto x) { return x.real(); });
            impl_->slab(g, "value_real", column, q);
            if (impl_->testHooks.duringBlockWrite) [[unlikely]]
              impl_->testHooks.duringBlockWrite();
            std::transform(v.values.begin(), v.values.end(), column.begin(),
                           [](auto x) { return x.imag(); });
            impl_->slab(g, "value_imag", column, q);
          }
        },
        b.field);
  } catch (...) {
    g.writeFailed = true;
    impl_->productFailed = true;
    throw;
  }
  finishTlBlock(*impl_, g);
}

void Hdf5ResultsWriter::writeGridTlWorkspace(
    std::size_t id, const core::SimulationCase& simulation, std::size_t source,
    std::size_t frequency, const core::FrequencyWorkspace& workspace) {
  auto& g = impl_->grids.at(id);
  const auto& receivers = simulation.receivers();
  if (workspace.rangeCount() != receivers.rangeCount() ||
      workspace.depthCount() != receivers.receiversPerRange() ||
      workspace.frequency() != simulation.frequencies().values().at(frequency))
    throw std::runtime_error("TL workspace does not match the grid or frequency");
  const auto semantics = grid::detail::forwardTlQuantity(simulation);
  const auto q = quantity(semantics);
  beginTlBlock(*impl_, g, source, frequency, q);
  auto& column = impl_->gridFieldColumn;
  column.resize(workspace.pressure().size());
  const auto writeColumn = [&](const char* name, const auto& convert) {
    auto out = column.begin();
    for (std::size_t r = 0U; r < workspace.rangeCount(); ++r)
      for (std::size_t d = 0U; d < workspace.depthCount(); ++d)
        *out++ = convert(workspace.at(d, r));
    impl_->slab(g, name, column, q);
  };
  try {
    if (grid::detail::isForwardTlIntensity(semantics)) {
      writeColumn("intensity", grid::detail::forwardTlIntensity);
      if (impl_->testHooks.duringBlockWrite) [[unlikely]]
        impl_->testHooks.duringBlockWrite();
    } else {
      writeColumn("value_real", [](auto x) { return x.real(); });
      if (impl_->testHooks.duringBlockWrite) [[unlikely]]
        impl_->testHooks.duringBlockWrite();
      writeColumn("value_imag", [](auto x) { return x.imag(); });
    }
  } catch (...) {
    g.writeFailed = true;
    impl_->productFailed = true;
    throw;
  }
  finishTlBlock(*impl_, g);
}

void Hdf5ResultsWriter::writeGridArrivalBlock(std::size_t id,
                                              const grid::ForwardArrivalBlock& b) {
  auto& g = impl_->grids.at(id);
  const auto block = blockIndex(g, b.sourceIndex, b.frequencyIndex, true);
  auto& c = impl_->gridArrivalColumns;
  clearArrivalColumns(c);
  std::size_t totalArrivals = 0U;
  for (const auto& cell : b.cells) totalArrivals += cell.size();
  c.count.reserve(b.cells.size());
  c.amp.reserve(totalArrivals);
  c.raw.reserve(totalArrivals);
  c.phase.reserve(totalArrivals);
  c.dr.reserve(totalArrivals);
  c.sa.reserve(totalArrivals);
  c.ra.reserve(totalArrivals);
  c.top.reserve(totalArrivals);
  c.bottom.reserve(totalArrivals);
  for (const auto& cell : b.cells) {
    for (const auto& a : cell) appendArrival(c, a);
    finishArrivalCell(c, cell.size());
  }
  finishArrivalBlock(*impl_, g, block, b.capacity.arrivalsPerCell, b.accumulation);
}

void Hdf5ResultsWriter::writeGridArrivalWorkspace(
    std::size_t id, const core::SimulationCase& simulation, std::size_t source,
    std::size_t frequency, const core::ArrivalWorkspace& workspace) {
  writeArrivalWorkspace(*impl_, id, simulation, source, frequency, workspace);
}

void Hdf5ResultsWriter::writeGridArrivalWorkspace(
    std::size_t id, const core::SimulationCase& simulation, std::size_t source,
    std::size_t frequency, core::BroadbandArrivalWorkspace::FrequencyView workspace) {
  writeArrivalWorkspace(*impl_, id, simulation, source, frequency, workspace);
}

std::size_t Hdf5ResultsWriter::gridWriteBufferCapacityBytes() const noexcept {
  const auto& c = impl_->gridArrivalColumns;
  return (impl_->gridFieldColumn.capacity() + c.amp.capacity() + c.raw.capacity() +
          c.phase.capacity() + c.dr.capacity() + c.sa.capacity() + c.ra.capacity()) *
             sizeof(double) +
         (c.top.capacity() + c.bottom.capacity()) * sizeof(uint32_t) +
         c.count.capacity() * sizeof(uint64_t) +
         4U * impl_->rayPointColumnCapacity * sizeof(double);
}

namespace {

constexpr std::size_t kRayPointsPerWrite = 16U * 1024U;
constexpr std::array kRayPointColumnNames{
    "r_m", "z_m", "travel_time_s", "sound_speed_m_s"};

void writeRayPointColumns(auto& impl, const std::string& groupPath,
                          core::RayPathSequence rays,
                          uint64_t pointCount) {
  if (pointCount > std::numeric_limits<hsize_t>::max())
    throw std::runtime_error("R/E point count exceeds HDF5 extent");
  const hsize_t extent = pointCount;
  Handle fileSpace(H5Screate_simple(1, &extent, nullptr), H5Sclose);
  const auto createDataset = [&](const char* name) {
    return Handle(H5Dcreate2(impl.file, (groupPath + name).c_str(),
                             disk<double>(), fileSpace, H5P_DEFAULT,
                             H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
  };
  std::array<Handle, kRayPointColumnNames.size()> datasets{
      createDataset(kRayPointColumnNames[0]), createDataset(kRayPointColumnNames[1]),
      createDataset(kRayPointColumnNames[2]), createDataset(kRayPointColumnNames[3])};
  const std::array units{"m", "m", "s", "m/s"};
  for (std::size_t column = 0U; column < datasets.size(); ++column) {
    attr(datasets[column], "axis_names", "point");
    attr(datasets[column], "units", units[column]);
    attr(datasets[column], "quantity", "");
    attr(datasets[column], "normalization", "none");
  }
  if (extent == 0U) return;

  const hsize_t blockExtent = std::min<hsize_t>(extent, kRayPointsPerWrite);
  const auto blockPoints = static_cast<std::size_t>(blockExtent);
  if (impl.rayPointColumnCapacity < blockPoints) {
    impl.rayPointColumns.reset();
    impl.rayPointColumnCapacity = 0U;
    impl.rayPointColumns =
        std::make_unique_for_overwrite<double[]>(blockPoints * datasets.size());
    impl.rayPointColumnCapacity = blockPoints;
  }
  const auto stride = impl.rayPointColumnCapacity;
  const auto columnData = [&](std::size_t column) {
    return impl.rayPointColumns.get() + column * stride;
  };

  Handle memorySpace(H5Screate_simple(1, &blockExtent, nullptr), H5Sclose);
  const hsize_t memoryStart = 0U;
  hsize_t outputStart = 0U;
  std::size_t used = 0U;
  const auto flush = [&] {
    const hsize_t count = used;
    ok(H5Sselect_hyperslab(fileSpace, H5S_SELECT_SET, &outputStart, nullptr,
                           &count, nullptr));
    ok(H5Sselect_hyperslab(memorySpace, H5S_SELECT_SET, &memoryStart, nullptr,
                           &count, nullptr));
    for (std::size_t column = 0U; column < datasets.size(); ++column) {
      ok(H5Dwrite(datasets[column], mem<double>(), memorySpace, fileSpace,
                  H5P_DEFAULT, columnData(column)));
    }
    outputStart += count;
    used = 0U;
  };

  auto* range = columnData(0U);
  auto* depth = columnData(1U);
  auto* time = columnData(2U);
  auto* speed = columnData(3U);
  for (std::size_t rayIndex = 0U; rayIndex < rays.size(); ++rayIndex) {
    const auto& ray = rays.at(rayIndex);
    for (const auto& point : ray.points) {
      range[used] = point.position.range;
      depth[used] = point.position.depth;
      time[used] = point.realTravelTime;
      speed[used] = point.soundSpeed;
      if (++used == blockPoints) flush();
    }
  }
  if (used != 0U) flush();
}

RayColumns collectRayColumns(core::RayPathSequence rays) {
  RayColumns columns;
  columns.pointOffsets.reserve(rays.size() + 1U);
  columns.angle.reserve(rays.size());
  columns.top.reserve(rays.size());
  columns.bottom.reserve(rays.size());
  columns.termination.reserve(rays.size());
  for (std::size_t rayIndex = 0U; rayIndex < rays.size(); ++rayIndex) {
    const auto& ray = rays.at(rayIndex);
    columns.angle.push_back(ray.launchAngle);
    uint32_t t = 0, b = 0;
    for (const auto& ev : ray.events) {
      if (ev.boundary == swift_ray::core::ReflectionBoundary::SeaSurface)
        ++t;
      else
        ++b;
    }
    columns.top.push_back(t);
    columns.bottom.push_back(b);
    columns.termination.push_back(static_cast<uint32_t>(ray.terminationReason));
    if (ray.points.size() >
        std::numeric_limits<uint64_t>::max() - columns.pointOffsets.back())
      throw std::runtime_error("R/E point offsets overflow uint64");
    columns.pointOffsets.push_back(columns.pointOffsets.back() + ray.points.size());
  }
  return columns;
}

using EigenrayHits = std::vector<std::pair<std::size_t, core::EigenrayHit>>;

std::string writeRayProduct(
    auto& impl, const RayColumns& columns, core::RayPathSequence rays,
    std::size_t si, std::size_t fi, std::size_t fan, const EigenrayHits& hits,
    bool eigenray, const std::string* sharedGeometry = nullptr) {
  const auto count = columns.angle.size();
  const auto& offsets = columns.pointOffsets;
  if (eigenray) {
    for (const auto& [idx, hit] : hits) {
      if (idx >= count || !hit.prefixPointCount ||
          hit.prefixPointCount > offsets[idx + 1U] - offsets[idx])
        throw std::runtime_error("invalid eigenray prefix reference");
    }
  }

  const auto p = impl.product(eigenray ? "eigenrays" : "rays");
  const auto rr = p + "/rays/";
  try {
    const auto linkColumn = [&](const char* name) {
      ok(H5Lcreate_hard(impl.file, (*sharedGeometry + name).c_str(), impl.file,
                        (rr + name).c_str(), H5P_DEFAULT, H5P_DEFAULT));
    };
    if (sharedGeometry) {
      group(impl.file, p + "/rays");
      linkColumn("point_offsets");
    } else {
      data(impl.file, rr + "point_offsets", offsets, {offsets.size()}, "ray_boundary");
    }
    std::vector<uint64_t> sources(count, si), freq(count, fi), fans(count, fan), ids(count);
    std::iota(ids.begin(), ids.end(), uint64_t{0});
    for (auto item : {std::pair{"source_index", &sources},
                      {"frequency_index", &freq},
                      {"fan_index", &fans},
                      {"ray_index", &ids}})
      data(impl.file, rr + item.first, *item.second, {count}, "ray");
    data(impl.file, rr + "launch_angle_rad", columns.angle, {count}, "ray", "rad");
    data(impl.file, rr + "top_bounces", columns.top, {count}, "ray");
    data(impl.file, rr + "bottom_bounces", columns.bottom, {count}, "ray");
    data(impl.file, rr + "termination_reason", columns.termination, {count}, "ray");
    ga(impl.file, p + "/rays", "termination_reason_enum",
       "0=ExitedDomain,1=NumericalFailure,2=PointLimit");
    if (sharedGeometry) {
      for (const auto* name : kRayPointColumnNames) linkColumn(name);
    } else {
      writeRayPointColumns(impl, rr, rays, offsets.back());
    }
    if (eigenray) {
      std::vector<uint64_t> ri, rc, dc, pc;
      ri.reserve(hits.size());
      rc.reserve(hits.size());
      dc.reserve(hits.size());
      pc.reserve(hits.size());
      for (const auto& [idx, h] : hits) {
        ri.push_back(idx);
        rc.push_back(h.receiverRangeIndex);
        dc.push_back(h.receiverDepthIndex);
        pc.push_back(h.prefixPointCount);
      }
      auto e = p + "/eigenrays/";
      data(impl.file, e + "ray_index", ri, {ri.size()}, "hit");
      data(impl.file, e + "receiver_range_index", rc, {rc.size()}, "hit");
      data(impl.file, e + "receiver_depth_index", dc, {dc.size()}, "hit");
      data(impl.file, e + "prefix_point_count", pc, {pc.size()}, "hit");
      ga(impl.file, p + "/eigenrays", "prefix_semantics",
         "exclusive point count into referenced ray");
    }
  } catch (...) {
    impl.productFailed = true;
    throw;
  }
  return rr;
}

}  // namespace

void Hdf5ResultsWriter::writeRays(
    std::span<const core::RayPath> rays, std::size_t si, std::size_t fi,
    std::size_t fan, const EigenrayHits& hits, bool eigenray) {
  const core::RayPathSequence paths(rays);
  writeRayProduct(*impl_, collectRayColumns(paths), paths, si, fi, fan, hits, eigenray);
}

void Hdf5ResultsWriter::beginFrozenEigenrays(
    const core::RayPathCache& cache, std::size_t source, const EigenrayHits& hits) {
  beginFrozenEigenrays(core::RayPathSequence(cache.paths()), source, hits);
}

void Hdf5ResultsWriter::beginFrozenEigenrays(
    core::RayPathSequence rays, std::size_t source, const EigenrayHits& hits) {
  if (impl_->eigenraySources.contains(source))
    throw std::runtime_error("eigenray source geometry already registered");
  auto columns = collectRayColumns(rays);
  auto path = writeRayProduct(*impl_, columns, rays, source, 0U, source, hits, true);
  impl_->eigenraySources.emplace(source,
      Impl::EigenraySource{std::move(path), std::move(columns)});
}

void Hdf5ResultsWriter::writeEigenrayFrequency(
    std::size_t source, std::size_t frequency, const EigenrayHits& hits) {
  const auto registered = impl_->eigenraySources.find(source);
  if (registered == impl_->eigenraySources.end() ||
      registered->second.nextFrequency != frequency)
    throw std::runtime_error("eigenray source geometry or frequency order mismatch");
  auto& state = registered->second;
  writeRayProduct(*impl_, state.rays, core::RayPathSequence({}), source,
                  frequency, source, hits, true, &state.geometryPath);
  ++state.nextFrequency;
}
}  // namespace swift_ray::io
