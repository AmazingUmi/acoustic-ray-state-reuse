#pragma once

#include <stdexcept>
#include <string>

namespace swift_ray::core {

class SwiftRayError : public std::runtime_error {
 public:
  explicit SwiftRayError(const std::string& message)
      : std::runtime_error(message) {}
};

class ValidationError final : public SwiftRayError {
 public:
  explicit ValidationError(const std::string& message)
      : SwiftRayError(message) {}
};

}  // namespace swift_ray::core
