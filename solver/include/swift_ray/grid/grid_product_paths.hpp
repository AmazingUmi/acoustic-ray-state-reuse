#pragma once

#include <algorithm>
#include <iomanip>
#include <sstream>

#include "swift_ray/core/error.hpp"
#include "swift_ray/io/product_output_path.hpp"
#include "swift_ray/grid/command_line.hpp"
#include "swift_ray/core/model/simulation_case.hpp"

namespace swift_ray::grid {
using namespace swift_ray::core;

// Includes PRT at index zero. Both publication and diagnostics use these same
// final paths; staging paths must never appear in product provenance.
inline std::vector<std::filesystem::path> gridProductPaths(
    const CommandLineOptions& options, SimulationRunMode mode,
    std::span<const double> frequencies) {
  if (!options.outputPath) throw ValidationError("products.output is required");
  const std::string root = *options.outputPath;
  swift_ray::io::validateOutputStem(root);
  std::vector<std::filesystem::path> paths{root + ".prt"};
  const auto selected = [&](OutputFormat format) {
    return std::find(options.outputFormats.begin(), options.outputFormats.end(), format) != options.outputFormats.end();
  };
  if (selected(OutputFormat::Hdf5))
    paths.push_back(swift_ray::io::outputContainerPath(root, swift_ray::io::ProductOutputFormat::Hdf5));
  if (!selected(OutputFormat::Origin)) return paths;
  const bool tl = isTransmissionLossMode(mode);
  const bool arr = mode == SimulationRunMode::Arrivals;
  const std::string extension = tl ? ".shd" : arr ? ".arr" : ".ray";
  if (tl || frequencies.size() == 1U) {
    paths.push_back(swift_ray::io::outputContainerPath(root, swift_ray::io::ProductOutputFormat::Origin, extension));
    return paths;
  }
  for (std::size_t index = 0; index < frequencies.size(); ++index) {
    std::ostringstream token;
    token << std::setprecision(12) << std::defaultfloat << frequencies[index];
    auto text = token.str();
    for (auto& character : text) {
      if (character == '.' || character == '+') character = 'p';
      else if (character == '-') character = 'm';
    }
    std::ostringstream suffix;
    suffix << "_f" << std::setw(3) << std::setfill('0') << index << '_'
           << text << "Hz" << extension;
    paths.emplace_back(root + suffix.str());
  }
  return paths;
}

}  // namespace swift_ray::grid
