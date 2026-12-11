#pragma once

#include <filesystem>
#include "swift_ray/core/model/simulation_case.hpp"

namespace swift_ray::io {
// File parsing belongs to IO; returned data is a shared acoustic model.
[[nodiscard]] swift_ray::core::SourceBeamPattern readSourceBeamPattern(
    const std::filesystem::path& path);
}
