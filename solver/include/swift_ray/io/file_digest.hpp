#pragma once
#include <filesystem>
#include <string>
#include <string_view>
namespace swift_ray::io {
std::string sha256Bytes(std::string_view);
std::string sha256File(const std::filesystem::path&);
}
