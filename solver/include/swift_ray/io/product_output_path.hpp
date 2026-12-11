#pragma once

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <string>
#include <string_view>

#include "swift_ray/core/error.hpp"
#include "swift_ray/io/run_configuration.hpp"

namespace swift_ray::io {

// Scene outputs name a prefix. Container names are derived explicitly from
// their format; accepting a container suffix would make a prefix ambiguous.
inline void validateOutputStem(const std::filesystem::path& stem) {
  if (stem.empty() || stem.filename().empty())
    throw core::ValidationError("output requires a nonempty file prefix");
  auto suffix = stem.extension().string();
  std::transform(suffix.begin(), suffix.end(), suffix.begin(),
                 [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
  for (const std::string_view container : {".h5", ".hdf5", ".wav", ".csv", ".arr", ".shd", ".ray"})
    if (suffix == container)
      throw core::ValidationError("output requires a prefix without a container suffix: " + stem.string());
}

inline std::filesystem::path outputContainerPath(
    const std::filesystem::path& stem, ProductOutputFormat format,
    std::string_view originSuffix = {}) {
  validateOutputStem(stem);
  switch (format) {
    case ProductOutputFormat::Hdf5: return stem.string() + ".h5";
    case ProductOutputFormat::Csv: return stem.string() + ".csv";
    case ProductOutputFormat::Wav: return stem.string() + ".wav";
    case ProductOutputFormat::Origin:
      if (originSuffix == ".shd" || originSuffix == ".arr" || originSuffix == ".ray")
        return stem.string() + std::string(originSuffix);
      throw core::ValidationError("origin output requires an explicit product suffix");
    default: throw core::ValidationError("unsupported output format");
  }
}

}  // namespace swift_ray::io
