#pragma once

#include <charconv>
#include <cmath>
#include <cstdio>
#include <string>

namespace swift_ray::grid {

// Appends `value` the way `ostream << setprecision(9) << value` prints it
// (printf "%.9g" in the C locale), without the stream and libc formatting cost
// that dominated large ARR files. std::to_chars with a precision is specified
// to match printf; non-finite values keep the printf path.
inline void appendGeneral9(std::string& buffer, double value) {
  char text[40];
  if (std::isfinite(value)) {
    const auto result = std::to_chars(text, text + sizeof(text), value,
                                      std::chars_format::general, 9);
    buffer.append(text, result.ptr);
  } else {
    const int length = std::snprintf(text, sizeof(text), "%.9g", value);
    buffer.append(text, static_cast<std::size_t>(length));
  }
}

inline void appendInteger(std::string& buffer, long long value) {
  char text[24];
  const auto result = std::to_chars(text, text + sizeof(text), value);
  buffer.append(text, result.ptr);
}


}  // namespace swift_ray::grid
