#include "swift_ray/io/hdf5_results_writer.hpp"
#ifndef SWIFT_BUILD_VERSION
#define SWIFT_BUILD_VERSION "unavailable"
#endif
#ifndef SWIFT_BUILD_COMMIT
#define SWIFT_BUILD_COMMIT "unavailable"
#endif
#ifndef SWIFT_BUILD_DIRTY
#define SWIFT_BUILD_DIRTY "unavailable"
#endif
#ifndef SWIFT_BUILD_FLAGS
#define SWIFT_BUILD_FLAGS "unavailable"
#endif
#include "hdf5_results_writer_detail.hpp"

namespace swift_ray::io {
using namespace detail;
Hdf5ResultsWriter::Impl::Impl(const std::filesystem::path& p, const ResultRunContext& c,
                              Hdf5ResultsWriterTestHooks hooks)
      : context(c), testHooks(std::move(hooks)),
        directory(std::filesystem::absolute(p).parent_path()),
        file(createResultFile(p, c)) {
    if (file < 0)
      throw std::runtime_error("Cannot create HDF5 stage: " + p.string());
    try {
      attr(file, "format", "swift_ray.results");
      attr(file, "schema_version", c.inputFiles.empty() ? "1.0.0" : "1.1.0");
      attr(file, "write_state", "incomplete");
      ga(file, "meta", "run_id", c.runId);
      ga(file, "meta", "generated_unix_time_ms",
         std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count()));
      ga(file, "meta", "program_version", SWIFT_BUILD_VERSION);
      ga(file, "meta", "program_commit", SWIFT_BUILD_COMMIT);
      ga(file, "meta", "program_dirty", SWIFT_BUILD_DIRTY);
      ga(file, "meta", "build_flags", SWIFT_BUILD_FLAGS);
      unsigned a, b, d;
      ok(H5get_libversion(&a, &b, &d));
      ga(file, "meta", "hdf5_version",
         std::to_string(a) + "." + std::to_string(b) + "." + std::to_string(d));
      ga(file, "meta", "compiler", __VERSION__);
      for (const auto& [k, v] : c.metadata) ga(file, "meta", k, v);
      for (const auto& [k, v] : c.inputs) {
        if (k.ends_with("_snapshot") || k.ends_with("_text")) {
          const auto path = "inputs/snapshots/" + k;
          std::vector<uint8_t> bytes(v.begin(), v.end());
          data(file, path, bytes, {bytes.size()}, "byte", "1", "input_text");
          Handle ds(H5Dopen2(file, path.c_str(), H5P_DEFAULT), H5Dclose);
          attr(ds, "encoding", "UTF-8");
          ga(file, "inputs", k + "_dataset", path);
        } else
          ga(file, "inputs", k, v);
      }
      group(file, "inputs");
      if (!c.inputFiles.empty()) {
        ga(file, "inputs", "schema", "swift.inputs.v2");
        group(file, "inputs/files");
        group(file, "inputs/roles");
        for (const auto& [identity, input] : c.inputFiles) {
          const auto path = "inputs/files/" + identity;
          ga(file, path, "path", input.path);
          ga(file, path, "sha256", input.sha256);
          Handle g(H5Gopen2(file, path.c_str(), H5P_DEFAULT), H5Gclose);
          Handle sp(H5Screate(H5S_SCALAR), H5Sclose);
          Handle sizeAttribute(H5Acreate2(g, "size_bytes", H5T_STD_U64LE, sp,
                             H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
          const uint64_t size = input.snapshot.size();
          ok(H5Awrite(sizeAttribute, H5T_NATIVE_UINT64, &size));
          data(file, path + "/snapshot", input.snapshot, {size}, "byte", "1",
               "exact input bytes");
        }
        for (const auto& [role, identities] : c.inputRoles) {
          for (const auto& identity : identities)
            group(file, "inputs/roles/" + role + "/" + identity);
        }
      }
    } catch (...) {
      // Impl's destructor does not run when construction throws.
      H5Fclose(file);
      throw;
    }
  }

void addResultInput(ResultRunContext& context, const std::filesystem::path& input,
                    const std::string& role) {
  const auto utf8 = std::filesystem::canonical(input).generic_u8string();
  const std::string path(utf8.begin(), utf8.end());
  const auto identity = "f_" + swift_ray::io::sha256Bytes(path);
  if (!context.inputFiles.contains(identity)) {
    std::ifstream stream(input, std::ios::binary);
    if (!stream) throw std::runtime_error("Cannot snapshot input: " + path);
    const std::string bytes(std::istreambuf_iterator<char>(stream), {});
    if (stream.bad()) throw std::runtime_error("Input snapshot read failed: " + path);
    context.inputFiles.emplace(identity, ResultInputFile{
        path, swift_ray::io::sha256Bytes(bytes), {bytes.begin(), bytes.end()}});
  }
  context.inputRoles[role].insert(identity);
}

Hdf5ResultsWriter::Hdf5ResultsWriter(const std::filesystem::path& p,
                                     const ResultRunContext& c,
                                     Hdf5ResultsWriterTestHooks hooks)
    : impl_(std::make_unique<Impl>(p, c, std::move(hooks))) {}
Hdf5ResultsWriter::~Hdf5ResultsWriter() = default;
void Hdf5ResultsWriter::setProductAttribute(std::size_t i,
                                            const std::string& name,
                                            const std::string& value) {
  if (i >= impl_->next) throw std::runtime_error("unknown product");
  std::ostringstream p;
  p << "products/p" << std::setw(6) << std::setfill('0') << i;
  ga(impl_->file, p.str(), name, value);
}
void Hdf5ResultsWriter::setDiagnostic(const std::string& name, double value) {
  if (impl_->productFailed)
    throw std::runtime_error("cannot write diagnostics after HDF5 product failure");
  for (std::size_t i = 0; i < impl_->next; ++i) {
    std::ostringstream p;
    p << "products/p" << std::setw(6) << std::setfill('0') << i;
    data(impl_->file, p.str() + "/diagnostics/" + name,
         std::vector<double>{value}, {1}, "statistic", "1", name);
  }
}
void Hdf5ResultsWriter::finalize() {
  if (impl_->file < 0) throw std::runtime_error("HDF5 already closed");
  if (impl_->productFailed)
    throw std::runtime_error("incomplete HDF5 product after creation or write failure");
  if (impl_->arrivalStream) throw std::runtime_error("incomplete HDF5 trajectory arrivals");
  if (impl_->fieldStream) throw std::runtime_error("incomplete HDF5 trajectory field");
  for (const auto& [id, grid] : impl_->grids) {
    static_cast<void>(id);
    if (grid.writeFailed || grid.done != grid.blocks)
      throw std::runtime_error("incomplete HDF5 grid blocks");
  }
  impl_->gridArrivalColumns = ArrCols{};
  impl_->trajectoryArrivalScratch = TrajectoryArrivalScratch{};
  impl_->gridFieldColumn = std::vector<double>{};
  impl_->rayPointColumns.reset();
  impl_->rayPointColumnCapacity = 0U;
  for (auto& [id, g] : impl_->grids) {
    static_cast<void>(id);
    if (!g.arrival)
      createGridMetadataDataset(impl_->file, g.path + "/field/valid", g.dims, g.axes, uint8_t{1});
    g.closeHandles();
  }
  attr(impl_->file, "write_state", "complete");
  ok(H5Fflush(impl_->file, H5F_SCOPE_GLOBAL));
  auto file = impl_->file;
  impl_->file = -1;
  ok(H5Fclose(file));
}
}  // namespace swift_ray::io
