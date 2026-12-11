#include "swift_ray/core/field/finite_checks.hpp"

#include <string>

#include "swift_ray/core/error.hpp"

namespace swift_ray::core {

void throwNotFinite(std::string_view name) {
  throw ValidationError(std::string(name) + " must be finite");
}

}  // namespace swift_ray::core
