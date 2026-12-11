#pragma once
#include "swift_ray/io/hdf5_results_writer.hpp"
#include "swift_ray/io/file_digest.hpp"
#include "swift_ray/core/model/simulation_case.hpp"
#include "swift_ray/core/field/arrival.hpp"
#include <hdf5.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <sys/types.h>
#include <unordered_map>
namespace swift_ray::trajectory {
struct TargetChannelArrivals;
}  // namespace swift_ray::trajectory
namespace swift_ray::io {
namespace detail {

inline void ok(herr_t v) {
  if (v < 0) throw std::runtime_error("HDF5 operation failed");
}
struct Handle {
  hid_t id{-1};
  herr_t (*close)(hid_t){};
  Handle(hid_t v, herr_t (*c)(hid_t)) : id(v), close(c) {
    if (v < 0) throw std::runtime_error("HDF5 creation failed");
  }
  ~Handle() {
    if (id >= 0) close(id);
  }
  operator hid_t() const { return id; }
  Handle(const Handle&) = delete;
};
inline htri_t exists(hid_t f, const std::string& p) {
  htri_t value;
  H5E_BEGIN_TRY { value = H5Lexists(f, p.c_str(), H5P_DEFAULT); }
  H5E_END_TRY;
  return value;
}
inline void group(hid_t f, const std::string& p) {
  if (exists(f, p) > 0) return;
  Handle lc(H5Pcreate(H5P_LINK_CREATE), H5Pclose);
  ok(H5Pset_create_intermediate_group(lc, 1));
  Handle g(H5Gcreate2(f, p.c_str(), lc, H5P_DEFAULT, H5P_DEFAULT), H5Gclose);
}
inline void attr(hid_t obj, const std::string& name, const std::string& value) {
  if (H5Aexists(obj, name.c_str()) > 0) ok(H5Adelete(obj, name.c_str()));
  Handle ty(H5Tcopy(H5T_C_S1), H5Tclose);
  ok(H5Tset_size(ty, H5T_VARIABLE));
  ok(H5Tset_cset(ty, H5T_CSET_UTF8));
  Handle sp(H5Screate(H5S_SCALAR), H5Sclose);
  Handle a(H5Acreate2(obj, name.c_str(), ty, sp, H5P_DEFAULT, H5P_DEFAULT),
           H5Aclose);
  const char* text = value.c_str();
  ok(H5Awrite(a, ty, &text));
}
inline void ga(hid_t f, const std::string& p, const std::string& n,
        const std::string& v) {
  group(f, p);
  Handle g(H5Gopen2(f, p.c_str(), H5P_DEFAULT), H5Gclose);
  attr(g, n, v);
}
template <class T>
hid_t mem();
template <>
inline hid_t mem<double>() {
  return H5T_NATIVE_DOUBLE;
}
template <>
inline hid_t mem<uint64_t>() {
  return H5T_NATIVE_UINT64;
}
template <>
inline hid_t mem<uint32_t>() {
  return H5T_NATIVE_UINT32;
}
template <>
inline hid_t mem<uint8_t>() {
  return H5T_NATIVE_UINT8;
}
template <class T>
hid_t disk();
template <>
inline hid_t disk<double>() {
  return H5T_IEEE_F64LE;
}
template <>
inline hid_t disk<uint64_t>() {
  return H5T_STD_U64LE;
}
template <>
inline hid_t disk<uint32_t>() {
  return H5T_STD_U32LE;
}
template <>
inline hid_t disk<uint8_t>() {
  return H5T_STD_U8LE;
}
inline std::size_t size(const std::vector<hsize_t>& dims) {
  std::size_t n = 1;
  for (auto d : dims) {
    if (d && n > SIZE_MAX / d) throw std::runtime_error("HDF5 shape overflow");
    n *= d;
  }
  return n;
}
template <class T>
inline void data(hid_t f, const std::string& p, const std::vector<T>& v,
          const std::vector<hsize_t>& dims, const std::string& axes,
          const std::string& units = "1", const std::string& q = "",
          const std::string& norm = "none") {
  if (size(dims) != v.size()) {
    throw std::runtime_error("HDF5 dataset shape mismatch: " + p);
  }
  group(f, p.substr(0, p.rfind('/')));
  Handle sp(
      H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr),
      H5Sclose);
  Handle ds(H5Dcreate2(f, p.c_str(), disk<T>(), sp, H5P_DEFAULT, H5P_DEFAULT,
                       H5P_DEFAULT),
            H5Dclose);
  if (!v.empty())
    ok(H5Dwrite(ds, mem<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()));
  attr(ds, "axis_names", axes);
  attr(ds, "units", units);
  attr(ds, "quantity", q);
  attr(ds, "normalization", norm);
}
template <typename T>
inline hid_t createGridMetadataDatasetOpen(hid_t file, const std::string& path,
                                           const std::vector<hsize_t>& dimensions,
                                           const std::string& axes, T fill) {
  group(file, path.substr(0, path.rfind('/')));
  Handle space(H5Screate_simple(static_cast<int>(dimensions.size()),
                                dimensions.data(), nullptr), H5Sclose);
  Handle properties(H5Pcreate(H5P_DATASET_CREATE), H5Pclose);
  ok(H5Pset_fill_value(properties, mem<T>(), &fill));
  Handle dataset(H5Dcreate2(file, path.c_str(), disk<T>(), space, H5P_DEFAULT,
                           properties, H5P_DEFAULT), H5Dclose);
  attr(dataset, "axis_names", axes);
  attr(dataset, "units", "1");
  attr(dataset, "quantity", "");
  attr(dataset, "normalization", "none");
  const hid_t owned = dataset.id;
  dataset.id = -1;
  return owned;
}
template <typename T>
inline void createGridMetadataDataset(hid_t file, const std::string& path,
                                     const std::vector<hsize_t>& dimensions,
                                     const std::string& axes, T fill) {
  Handle dataset(createGridMetadataDatasetOpen(file, path, dimensions, axes, fill),
                 H5Dclose);
}
inline void axis(hid_t f, const std::string& p, const std::string& n,
          const std::vector<double>& v, const std::string& units) {
  data(f, p + "/axes/" + n, v, {v.size()}, n, units);
}
inline void indices(hid_t f, const std::string& p, const std::string& n,
             std::size_t count) {
  std::vector<uint64_t> v(count);
  std::iota(v.begin(), v.end(), 0);
  data(f, p + "/axes/" + n, v, {count}, n);
}
inline std::string runMode(swift_ray::core::SimulationRunMode m) {
  switch (m) {
    case swift_ray::core::SimulationRunMode::Coherent:
      return "C";
    case swift_ray::core::SimulationRunMode::Incoherent:
      return "I";
    case swift_ray::core::SimulationRunMode::SemiCoherent:
      return "S";
    case swift_ray::core::SimulationRunMode::Arrivals:
      return "A";
    case swift_ray::core::SimulationRunMode::RayTrace:
      return "R";
    case swift_ray::core::SimulationRunMode::Eigenray:
      return "E";
  }
  throw std::runtime_error("unknown run mode");
}
inline std::string beamName(swift_ray::core::BeamFamily b) {
  switch (b) {
    case swift_ray::core::BeamFamily::GeometricHat:
      return "G";
    case swift_ray::core::BeamFamily::GeometricGaussian:
      return "B";
    case swift_ray::core::BeamFamily::CervenyGaussian:
      return "C";
  }
  throw std::runtime_error("unknown beam");
}
inline void semantics(hid_t f, const std::string& p, swift_ray::core::SimulationRunMode m,
               swift_ray::core::BeamFamily b,
               swift_ray::core::CervenyCoordinateSystem coordinates,
               swift_ray::core::SourceGeometry source) {
  ga(f, p, "run_mode", runMode(m));
  ga(f, p, "beam_family",
     b == swift_ray::core::BeamFamily::GeometricHat &&
             coordinates == swift_ray::core::CervenyCoordinateSystem::RayCentered
         ? "g"
         : beamName(b));
  ga(f, p, "coordinates",
     coordinates == swift_ray::core::CervenyCoordinateSystem::Cartesian
         ? "cartesian"
         : "ray_centered");
  ga(f, p, "source_geometry",
     source == swift_ray::core::SourceGeometry::Point ? "point" : "line");
}
inline std::string unitsForKey(const std::string& key) {
  if (key.ends_with("_hz") || key.find("frequency_hz") != std::string::npos)
    return "Hz";
  if (key.ends_with("_rad")) return "rad";
  if (key.ends_with("_s")) return "s";
  if (key.ends_with("_m") || key == "actual_h_m" || key == "effective_h_m")
    return "m";
  return "1";
}
struct TrajectoryArrivalScratch {
  std::vector<const swift_ray::trajectory::TargetChannelArrivals*> cells;
  std::vector<uint64_t> counts;
  std::vector<uint64_t> offsets;
  std::vector<uint8_t> valid;
  std::vector<double> amp, phaseRad, delayReal, sourceAngle, receiverAngle, phaseDeg;
  std::vector<uint32_t> top, bottom;
};

struct ArrCols {
  std::vector<double> amp, raw, phase, dr, sa, ra;
  std::vector<uint32_t> top, bottom;
  std::vector<uint64_t> count;
};

struct RayColumns {
  std::vector<uint64_t> pointOffsets{0U};
  std::vector<double> angle;
  std::vector<uint32_t> top, bottom, termination;
};

inline hid_t createResultFile(const std::filesystem::path& output,
                       const ResultRunContext& context) {
  // Reject malformed provenance before creating a stage or allocating handles.
  std::set<std::string> referenced;
  for (const auto& [role, identities] : context.inputRoles) {
    if (role != "environment" && role != "array" && role != "trajectory" &&
        role != "configuration" && role != "environment_dependency")
      throw std::invalid_argument("Unknown input role: " + role);
    if (identities.empty()) throw std::invalid_argument("Empty input role");
    for (const auto& identity : identities) {
      if (!context.inputFiles.contains(identity))
        throw std::invalid_argument("Missing input role identity");
      referenced.insert(identity);
    }
  }
  if (referenced.size() != context.inputFiles.size())
    throw std::invalid_argument("Input file has no role");
  for (const auto& [identity, input] : context.inputFiles) {
    const auto path = std::filesystem::u8path(input.path);
    const auto normalized = path.lexically_normal().generic_u8string();
    if (!path.is_absolute() || std::string(normalized.begin(), normalized.end()) != input.path ||
        identity != "f_" + swift_ray::io::sha256Bytes(input.path))
      throw std::invalid_argument("Input identity/path mismatch");
    const std::string bytes(input.snapshot.begin(), input.snapshot.end());
    if (input.sha256 != swift_ray::io::sha256Bytes(bytes))
      throw std::invalid_argument("Input snapshot/hash mismatch");
  }
  return H5Fcreate(output.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT);
}
}  // namespace detail
using namespace detail;
struct Hdf5ResultsWriter::Impl {
  ResultRunContext context;
  Hdf5ResultsWriterTestHooks testHooks;
  std::filesystem::path directory;
  hid_t file;
  std::size_t next{};
  bool productFailed{false};
  struct Grid {
    std::string path, axes;
    std::vector<hsize_t> dims;
    std::size_t blocks{};
    std::size_t done{};  // ARR uses the number of blocks in the written prefix.
    bool arrival{};
    std::string q;
    std::vector<uint8_t> seen;
    hsize_t arrivalRecords{};
    bool writeFailed{};
    std::unique_ptr<std::FILE, decltype(&std::fclose)> arrivalSpool{nullptr, std::fclose};
    std::map<std::size_t, off_t> pendingArrivals;
    hid_t countDataset{-1};
    hid_t offsetsDataset{-1};
    std::array<hid_t, 8U> arrivalColumnDatasets{-1, -1, -1, -1, -1, -1, -1, -1};
    hid_t diagnosticsGroup{-1};
    hid_t intensityDataset{-1};
    hid_t valueRealDataset{-1};
    hid_t valueImagDataset{-1};
    void closeHandles() noexcept {
      for (hid_t& dataset : arrivalColumnDatasets) {
        if (dataset >= 0) {
          H5Dclose(dataset);
          dataset = -1;
        }
      }
      auto closeDs = [](hid_t& ds) noexcept {
        if (ds >= 0) {
          H5Dclose(ds);
          ds = -1;
        }
      };
      closeDs(offsetsDataset);
      closeDs(countDataset);
      closeDs(intensityDataset);
      closeDs(valueRealDataset);
      closeDs(valueImagDataset);
      if (diagnosticsGroup >= 0) {
        H5Gclose(diagnosticsGroup);
        diagnosticsGroup = -1;
      }
    }
  };
  std::map<std::size_t, Grid> grids;
  std::size_t activeBlock{};
  // One source/frequency export at a time. Keep capacity across blocks.
  ArrCols gridArrivalColumns;
  std::vector<double> gridFieldColumn;
  // R/E geometry is transposed here in bounded blocks. Capacity is points
  // per column; all four columns share one allocation.
  std::unique_ptr<double[]> rayPointColumns;
  std::size_t rayPointColumnCapacity{};
  struct EigenraySource {
    std::string geometryPath;
    RayColumns rays;
    std::size_t nextFrequency{1U};
  };
  std::map<std::size_t, EigenraySource> eigenraySources;
  TrajectoryArrivalScratch trajectoryArrivalScratch;
  struct TrajectoryFieldStream {
    std::string product;
    trajectory::TlMode mode{};
    std::size_t waypoints{}, elements{}, done{};
    bool writeFailed{};
    std::vector<double> frequencies;
    std::vector<double> real, imaginary, transmissionLoss, phase, intensity;
    std::vector<uint8_t> valid;
    hid_t intensityDataset{-1};
    hid_t realDataset{-1};
    hid_t imagDataset{-1};
    hid_t phaseDataset{-1};
    hid_t tlDataset{-1};
    hid_t validDataset{-1};
    void closeHandles() noexcept {
      auto closeDs = [](hid_t& ds) noexcept {
        if (ds >= 0) {
          H5Dclose(ds);
          ds = -1;
        }
      };
      closeDs(intensityDataset);
      closeDs(realDataset);
      closeDs(imagDataset);
      closeDs(phaseDataset);
      closeDs(tlDataset);
      closeDs(validDataset);
    }
  };
  std::optional<TrajectoryFieldStream> fieldStream;
  // The open trajectory ARR product of beginTrajectoryArrivals.
  struct TrajectoryArrivalStream {
    std::string product;
    std::size_t waypoints{}, done{};
    bool writeFailed{};
    std::vector<double> frequencies, elementDepths;
    std::unordered_map<double, std::size_t> frequencyIndices;
    hsize_t records{};
    hid_t offsetsDataset{-1};
    hid_t countDataset{-1};
    hid_t validDataset{-1};
    std::array<hid_t, 8U> columnDatasets{-1, -1, -1, -1, -1, -1, -1, -1};
    void closeHandles() noexcept {
      for (hid_t& ds : columnDatasets) {
        if (ds >= 0) {
          H5Dclose(ds);
          ds = -1;
        }
      }
      auto closeDs = [](hid_t& ds) noexcept {
        if (ds >= 0) {
          H5Dclose(ds);
          ds = -1;
        }
      };
      closeDs(offsetsDataset);
      closeDs(countDataset);
      closeDs(validDataset);
    }
  };
  std::optional<TrajectoryArrivalStream> arrivalStream;
  Impl(const std::filesystem::path& p, const ResultRunContext& c,
       Hdf5ResultsWriterTestHooks hooks = {});
  ~Impl() {
    if (fieldStream) fieldStream->closeHandles();
    if (arrivalStream) arrivalStream->closeHandles();
    for (auto& [id, grid] : grids) {
      static_cast<void>(id);
      grid.closeHandles();
    }
    if (file >= 0) H5Fclose(file);
  }
  std::string product(const std::string& kind) {
    std::ostringstream s;
    s << "products/p" << std::setw(6) << std::setfill('0') << next++;
    auto p = s.str();
    try {
      ga(file, p, "product_kind", kind);
      ga(file, p, "computation_mapping",
         kind.starts_with("trajectory") || kind == "timeseries" ? "reciprocal"
                                                                : "direct");
      for (const auto& [k, v] : context.numerics)
        data(file, p + "/numerics/" + k, v, {v.size()}, "entry", unitsForKey(k));
      for (const auto& [k, v] : context.metadata) ga(file, p, k, v);
      group(file, p + "/diagnostics");
      return p;
    } catch (...) {
      productFailed = true;
      throw;
    }
  }
  std::size_t grid(const swift_ray::core::ReceiverGrid& r,
                   const std::vector<double>& sd, const std::vector<double>& sa,
                   const std::vector<double>& fr, bool arrival) {
    if (sd.empty() || sd.size() != sa.size() || fr.empty())
      throw std::runtime_error("invalid grid axes");
    const std::size_t blocks = size({sd.size(), fr.size()});
    std::vector<hsize_t> dims;
    dims.reserve(4U);
    dims.push_back(sd.size());
    dims.push_back(fr.size());
    dims.push_back(r.rangeCount());
    if (!r.isIrregular()) dims.push_back(r.depthCount());
    const std::size_t cells = size(dims);
    if (arrival && cells == std::numeric_limits<std::size_t>::max())
      throw std::runtime_error("Grid ARR offset count overflow");
    auto id = next;
    Grid g;
    g.path = product(arrival ? "grid_arr" : "grid_tl");
    try {
      g.arrival = arrival;
      g.blocks = blocks;
      g.seen.resize(g.blocks);
      g.dims = std::move(dims);
      g.axes = r.isIrregular() ? "source,frequency,receiver"
                               : "source,frequency,range,depth";
      indices(file, g.path, "source_index", sd.size());
      axis(file, g.path, "source_depth_m", sd, "m");
      axis(file, g.path, "source_amplitude", sa, "solver-normalized");
      axis(file, g.path, "frequency_hz", fr, "Hz");
      axis(file, g.path, r.isIrregular() ? "receiver_range_m" : "range_m",
           r.ranges(), "m");
      axis(file, g.path, r.isIrregular() ? "receiver_depth_m" : "depth_m",
           r.depths(), "m");
      if (r.isIrregular())
        indices(file, g.path, "receiver_index", r.rangeCount());
      grids.emplace(id, std::move(g));
      return id;
    } catch (...) {
      productFailed = true;
      throw;
    }
  }
  void slab(Grid& g, const std::string& name, const std::vector<double>& values,
            const std::string& q) {
    auto count = g.dims;
    count[0] = count[1] = 1;
    if (values.size() != size(count))
      throw std::runtime_error("TL block size mismatch");
    hid_t* cachedHandle = nullptr;
    if (name == "intensity") cachedHandle = &g.intensityDataset;
    else if (name == "value_real") cachedHandle = &g.valueRealDataset;
    else if (name == "value_imag") cachedHandle = &g.valueImagDataset;
    auto p = g.path + "/field/" + name;
    hid_t datasetId = cachedHandle != nullptr ? *cachedHandle : -1;
    struct ScopedDataset {
      hid_t id{-1};
      ~ScopedDataset() {
        if (id >= 0) H5Dclose(id);
      }
    } ownedFallback;
    if (datasetId < 0) {
      group(file, g.path + "/field");
      if (H5Lexists(file, p.c_str(), H5P_DEFAULT) <= 0) {
        Handle sp(H5Screate_simple(static_cast<int>(g.dims.size()), g.dims.data(),
                                   nullptr),
                  H5Sclose);
        Handle prop(H5Pcreate(H5P_DATASET_CREATE), H5Pclose);
        auto chunk = g.dims;
        chunk[0] = chunk[1] = 1;
        for (std::size_t i = 2; i < chunk.size(); ++i)
          chunk[i] = std::min<hsize_t>(chunk[i], 128);
        ok(H5Pset_chunk(prop, static_cast<int>(chunk.size()), chunk.data()));
        Handle ds(H5Dcreate2(file, p.c_str(), H5T_IEEE_F64LE, sp, H5P_DEFAULT,
                             prop, H5P_DEFAULT),
                  H5Dclose);
        attr(ds, "axis_names", g.axes);
        attr(ds, "units", "solver-normalized");
        attr(ds, "quantity", q);
        attr(ds, "normalization", "native solver source/range normalization");
        if (cachedHandle != nullptr) {
          *cachedHandle = ds.id;
          ds.id = -1;
          datasetId = *cachedHandle;
        } else {
          ownedFallback.id = ds.id;
          ds.id = -1;
          datasetId = ownedFallback.id;
        }
      } else {
        Handle ds(H5Dopen2(file, p.c_str(), H5P_DEFAULT), H5Dclose);
        if (cachedHandle != nullptr) {
          *cachedHandle = ds.id;
          ds.id = -1;
          datasetId = *cachedHandle;
        } else {
          ownedFallback.id = ds.id;
          ds.id = -1;
          datasetId = ownedFallback.id;
        }
      }
    }
    std::vector<hsize_t> start(g.dims.size());
    start[0] = activeBlock / g.dims[1];
    start[1] = activeBlock % g.dims[1];
    Handle sp(H5Dget_space(datasetId), H5Sclose);
    ok(H5Sselect_hyperslab(sp, H5S_SELECT_SET, start.data(), nullptr,
                           count.data(), nullptr));
    Handle ms(
        H5Screate_simple(static_cast<int>(count.size()), count.data(), nullptr),
        H5Sclose);
    ok(H5Dwrite(datasetId, H5T_NATIVE_DOUBLE, ms, sp, H5P_DEFAULT, values.data()));
  }
};

}  // namespace swift_ray::io
