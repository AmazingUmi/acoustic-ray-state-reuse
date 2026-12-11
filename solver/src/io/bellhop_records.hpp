#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <istream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "swift_ray/core/error.hpp"

namespace swift_ray::io::bellhop {

inline constexpr std::size_t kMaximumVectorValues = 2'000'000U;

struct Record {
  std::size_t lineNumber{};
  std::vector<std::string> tokens;
};

[[noreturn]] inline void fail(const std::string& sourceName,
                              std::size_t lineNumber,
                              const std::string& message) {
  std::ostringstream detail;
  detail << sourceName;
  if (lineNumber != 0U) {
    detail << ':' << lineNumber;
  }
  detail << ": " << message;
  throw core::ValidationError(detail.str());
}

[[nodiscard]] inline Record tokenizeRecord(const std::string& line,
                                            std::size_t lineNumber,
                                            const std::string& sourceName) {
  Record record{.lineNumber = lineNumber, .tokens = {}};
  std::string token;
  char quote = '\0';

  const auto flushToken = [&] {
    if (!token.empty()) {
      record.tokens.push_back(token);
      token.clear();
    }
  };

  for (std::size_t index = 0U; index < line.size(); ++index) {
    const char character = line[index];
    if (quote != '\0') {
      if (character == quote) {
        if (index + 1U < line.size() && line[index + 1U] == quote) {
          token.push_back(quote);
          ++index;
        } else {
          quote = '\0';
          flushToken();
        }
      } else {
        token.push_back(character);
      }
      continue;
    }

    if (character == '!') {
      break;
    }
    if (character == '\'' || character == '"') {
      if (!token.empty()) {
        fail(sourceName, lineNumber,
             "a quoted token must begin after a separator");
      }
      quote = character;
      continue;
    }
    if (character == '/') {
      flushToken();
      break;
    }
    if (std::isspace(static_cast<unsigned char>(character)) != 0 ||
        character == ',') {
      flushToken();
      continue;
    }
    token.push_back(character);
  }

  if (quote != '\0') {
    fail(sourceName, lineNumber, "unterminated quoted token");
  }
  flushToken();
  return record;
}

class RecordReader {
 public:
  RecordReader(std::istream& input, std::string sourceName)
      : input_(input), sourceName_(std::move(sourceName)) {}

  [[nodiscard]] std::optional<Record> next() {
    std::string line;
    while (std::getline(input_, line)) {
      ++lineNumber_;
      Record record = tokenizeRecord(line, lineNumber_, sourceName_);
      if (!record.tokens.empty()) {
        return record;
      }
    }
    if (input_.bad()) {
      fail(sourceName_, lineNumber_, "I/O failure while reading input");
    }
    return std::nullopt;
  }

  [[nodiscard]] Record require(std::string_view fieldName) {
    if (auto record = next()) {
      return std::move(*record);
    }
    fail(sourceName_, lineNumber_,
         "unexpected end of file while reading " + std::string(fieldName));
  }

  // BELLHOP stops reading after the last record it needs; anything after it
  // (extra option lines, notes, unused records) is ignored, not diagnosed.
  void requireEnd() {
    std::string line;
    while (std::getline(input_, line)) {
      ++lineNumber_;
    }
    if (input_.bad()) {
      fail(sourceName_, lineNumber_, "I/O failure while reading environment input");
    }
  }

  [[nodiscard]] const std::string& sourceName() const noexcept {
    return sourceName_;
  }

 private:
  std::istream& input_;
  std::string sourceName_;
  std::size_t lineNumber_{};
};

inline void requireTokenCount(const Record& record, std::size_t expected,
                              const std::string& sourceName,
                              std::string_view fieldName) {
  if (record.tokens.size() != expected) {
    fail(sourceName, record.lineNumber,
         std::string(fieldName) + " requires " + std::to_string(expected) +
             " value(s), found " + std::to_string(record.tokens.size()));
  }
}

[[nodiscard]] inline double parseDouble(const Record& record, std::size_t index,
                                        const std::string& sourceName,
                                        std::string_view fieldName) {
  if (index >= record.tokens.size()) {
    fail(sourceName, record.lineNumber, "missing " + std::string(fieldName));
  }
  std::string normalized = record.tokens[index];
  std::replace(normalized.begin(), normalized.end(), 'D', 'E');
  std::replace(normalized.begin(), normalized.end(), 'd', 'e');
  const auto invalidNumber = [&] {
    fail(sourceName, record.lineNumber,
         std::string(fieldName) + " must be a finite floating-point value");
  };
  std::size_t consumed = 0U;
  double value = 0.0;
  try {
    value = std::stod(normalized, &consumed);
  } catch (const std::invalid_argument&) {
    invalidNumber();
  } catch (const std::out_of_range&) {
    invalidNumber();
  }
  if (consumed != normalized.size() || !std::isfinite(value)) {
    invalidNumber();
  }
  return value;
}

[[nodiscard]] inline std::size_t parseCount(
    const Record& record, std::size_t index, const std::string& sourceName,
    std::string_view fieldName, bool allowZero = false,
    std::size_t maximum = kMaximumVectorValues) {
  if (index >= record.tokens.size()) {
    fail(sourceName, record.lineNumber, "missing " + std::string(fieldName));
  }
  const auto invalidCount = [&] {
    fail(sourceName, record.lineNumber,
         std::string(fieldName) + (allowZero ? " must be a non-negative integer"
                                            : " must be a positive integer"));
  };
  std::size_t consumed = 0U;
  long long signedValue = 0;
  try {
    signedValue = std::stoll(record.tokens[index], &consumed);
  } catch (const std::out_of_range&) {
    fail(sourceName, record.lineNumber,
         std::string(fieldName) + " exceeds the supported limit");
  } catch (const std::invalid_argument&) {
    invalidCount();
  }
  if (consumed != record.tokens[index].size() || signedValue < 0 ||
      (!allowZero && signedValue == 0)) {
    invalidCount();
  }
  const auto value = static_cast<unsigned long long>(signedValue);
  if (value > maximum) {
    fail(sourceName, record.lineNumber,
         std::string(fieldName) + " exceeds the supported limit");
  }
  return static_cast<std::size_t>(value);
}

}  // namespace swift_ray::io::bellhop
