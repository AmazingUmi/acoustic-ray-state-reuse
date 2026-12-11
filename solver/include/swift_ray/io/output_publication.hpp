#pragma once

#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#endif

namespace swift_ray::io {

inline std::filesystem::path normalizedPath(const std::filesystem::path& path) {
  return std::filesystem::weakly_canonical(std::filesystem::absolute(path));
}

inline bool sameFile(const std::filesystem::path& a,
                     const std::filesystem::path& b) {
  if (normalizedPath(a) == normalizedPath(b)) return true;
  std::error_code error;
  return std::filesystem::equivalent(a, b, error) && !error;
}

inline std::vector<std::filesystem::path> environmentInputs(
    const std::filesystem::path& environment) {
  std::vector<std::filesystem::path> paths{environment};
  for (const auto* extension : {".ssp", ".ati", ".bty", ".trc", ".brc", ".sbp"}) {
    auto sidecar = environment;
    sidecar.replace_extension(extension);
    if (std::filesystem::exists(sidecar)) paths.push_back(sidecar);
  }
  return paths;
}

namespace publication_detail {

struct FileIdentity {
  std::uintmax_t device{}, inode{};
  bool operator==(const FileIdentity&) const = default;
};
struct FileIdentityHash {
  std::size_t operator()(const FileIdentity& id) const noexcept {
    const auto first = std::hash<std::uintmax_t>{}(id.device);
    const auto second = std::hash<std::uintmax_t>{}(id.inode);
    return first ^ (second + 0x9e3779b9U + (first << 6U) + (first >> 2U));
  }
};
struct ResolvedPath {
  std::filesystem::path original, canonical;
  FileIdentity identity;
  bool hasIdentity{false}, needsEquivalent{false};

  explicit ResolvedPath(const std::filesystem::path& path)
      : original(path), canonical(normalizedPath(path)) {
#if defined(__unix__) || defined(__APPLE__)
    struct stat status {};
    if (::stat(path.c_str(), &status) == 0) {
      identity = {static_cast<std::uintmax_t>(status.st_dev),
                  static_cast<std::uintmax_t>(status.st_ino)};
      hasIdentity = true;
    } else {
      // Missing paths have no inode to alias. For other errors retain the
      // filesystem library's equivalent() semantics instead of guessing.
      needsEquivalent = errno != ENOENT && errno != ENOTDIR;
    }
#else
    needsEquivalent = true;
#endif
  }
};

// This index lives for just one validation pass. Never reuse identities across
// writing or publication: callers or other processes may replace destinations.
class AliasIndex {
 public:
  explicit AliasIndex(std::size_t size) {
    paths_.reserve(size);
    identities_.reserve(size);
    originals_.reserve(size);
  }
  bool contains(const ResolvedPath& path) const {
    if (paths_.contains(path.canonical) ||
        (path.hasIdentity && identities_.contains(path.identity))) return true;
    const auto& candidates = path.needsEquivalent ? originals_ : fallbacks_;
    for (const auto& previous : candidates) {
      std::error_code error;
      if (std::filesystem::equivalent(path.original, previous, error) && !error)
        return true;
    }
    return false;
  }
  void insert(const ResolvedPath& path) {
    paths_.insert(path.canonical);
    if (path.hasIdentity) identities_.insert(path.identity);
    originals_.push_back(path.original);
    if (path.needsEquivalent) fallbacks_.push_back(path.original);
  }

 private:
  std::unordered_set<std::filesystem::path> paths_;
  std::unordered_set<FileIdentity, FileIdentityHash> identities_;
  std::vector<std::filesystem::path> originals_, fallbacks_;
};

}  // namespace publication_detail

inline void validateOutputPaths(
    const std::vector<std::filesystem::path>& outputs,
    const std::vector<std::filesystem::path>& inputs = {}) {
  publication_detail::AliasIndex protectedPaths(inputs.size()), targets(outputs.size());
  for (const auto& input : inputs)
    if (!input.empty()) protectedPaths.insert(publication_detail::ResolvedPath(input));
  for (const auto& output : outputs) {
    if (output.empty() || output.filename().empty())
      throw std::invalid_argument("output path must name a file");
    const publication_detail::ResolvedPath resolved(output);
    if (protectedPaths.contains(resolved))
      throw std::invalid_argument("output would overwrite input: " + output.string());
    if (targets.contains(resolved))
      throw std::invalid_argument("output paths conflict: " + output.string());
    const auto status = std::filesystem::symlink_status(output);
    if (std::filesystem::exists(status) && !std::filesystem::is_regular_file(status))
      throw std::invalid_argument("output target must be a regular file: " + output.string());
    targets.insert(resolved);
  }
}

// A reported write/publication failure preserves the previous file set. The
// manifest should be the final entry. This is rollback protection, not a
// filesystem transaction that survives a process/machine crash mid-rename.
class OutputPublication {
 public:
  explicit OutputPublication(std::vector<std::filesystem::path> outputs,
      const std::vector<std::filesystem::path>& inputs = {})
      : outputs_(std::move(outputs)), inputs_(inputs) {
    validateOutputPaths(outputs_, inputs_);
    static std::atomic<unsigned long long> serial{};
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    // Resolve each distinct spelling once, then share stages for aliases of the
    // same parent. A stage always stays on its destination's filesystem.
    std::unordered_map<std::filesystem::path, std::filesystem::path> parents, roots;
    try {
      for (std::size_t i = 0; i < outputs_.size(); ++i) {
        const auto& output = outputs_[i];
        auto parent = output.parent_path();
        if (parent.empty()) parent = ".";
        auto [parentEntry, newParent] = parents.try_emplace(parent);
        if (newParent) parentEntry->second = normalizedPath(parent);
        const auto& canonicalParent = parentEntry->second;
        auto [rootEntry, newRoot] = roots.try_emplace(canonicalParent);
        if (newRoot) {
          std::filesystem::path directory;
          bool created = false;
          for (unsigned int attempt = 0; attempt < 32 && !created; ++attempt) {
            directory = canonicalParent / (".swift-stage-" + std::to_string(nonce) + "-" +
                                          std::to_string(serial.fetch_add(1)));
            created = std::filesystem::create_directory(directory);
          }
          if (!created) throw std::runtime_error("unable to create private output stage");
          directories_.push_back(directory);
          std::filesystem::permissions(directory, std::filesystem::perms::owner_all);
          std::filesystem::create_directory(directory / "staged");
          std::filesystem::create_directory(directory / "previous");
          rootEntry->second = directory;
        }
        // Basenames are used by ARR/signal index writers. Backups use separate
        // numeric slots so arbitrary names (including previous/staged) are safe.
        stages_.push_back(rootEntry->second / "staged" / output.filename());
        backupPaths_.push_back(rootEntry->second / "previous" / std::to_string(i));
      }
    } catch (...) { cleanup(); throw; }
  }
  OutputPublication(const OutputPublication&) = delete;
  OutputPublication& operator=(const OutputPublication&) = delete;
  ~OutputPublication() { if (!preserveBackups_) cleanup(); }

  [[nodiscard]] const std::filesystem::path& stage(std::size_t index) const {
    return stages_.at(index);
  }
  [[nodiscard]] const std::vector<std::filesystem::path>& outputs() const { return outputs_; }

  void publish(const std::function<void(std::size_t)>& beforeRename = {}) {
    if (published_) throw std::logic_error("output set is already published");
    validateOutputPaths(outputs_, inputs_);
    for (const auto& path : stages_)
      if (!std::filesystem::is_regular_file(path))
        throw std::runtime_error("output stage is missing: " + path.string());
    std::vector<bool> backups(outputs_.size(), false);
    std::size_t renamed = 0;
    try {
      for (std::size_t i = 0; i < outputs_.size(); ++i) {
        if (std::filesystem::exists(outputs_[i])) {
          std::filesystem::rename(outputs_[i], backupPaths_[i]);
          backups[i] = true;
        }
      }
      for (std::size_t i = 0; i < outputs_.size(); ++i) {
        if (beforeRename) beforeRename(i);
        std::filesystem::rename(stages_[i], outputs_[i]);
        ++renamed;
      }
      published_ = true;
      cleanup();
    } catch (...) {
      const auto failure = std::current_exception();
      std::string rollbackErrors;
      for (std::size_t i = 0; i < outputs_.size(); ++i) {
        std::error_code error;
        if (i < renamed) std::filesystem::remove(outputs_[i], error);
        if (error) rollbackErrors += error.message() + "; ";
        if (backups[i]) {
          error.clear();
          std::filesystem::rename(backupPaths_[i], outputs_[i], error);
          if (error) rollbackErrors += error.message() + "; ";
        }
      }
      if (!rollbackErrors.empty()) {
        preserveBackups_ = true;
        throw std::runtime_error("output rollback incomplete; recovery files retained: " + rollbackErrors);
      }
      std::rethrow_exception(failure);
    }
  }

 private:
  void cleanup() noexcept {
    for (const auto& directory : directories_) {
      std::error_code ignored;
      std::filesystem::remove_all(directory, ignored);
    }
  }
  std::vector<std::filesystem::path> outputs_, inputs_, directories_, stages_, backupPaths_;
  bool published_{false}, preserveBackups_{false};
};

inline void writeTextFile(const std::filesystem::path& path,
                          const std::function<void(std::ostream&)>& writer) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) throw std::runtime_error("unable to open output: " + path.string());
  writer(output);
  output.flush();
  if (!output) throw std::runtime_error("failed writing output: " + path.string());
  output.close();
  if (output.fail()) throw std::runtime_error("failed closing output: " + path.string());
}

inline void publishTextFile(const std::filesystem::path& path,
    const std::function<void(std::ostream&)>& writer,
    const std::vector<std::filesystem::path>& inputs = {}) {
  OutputPublication publication({path}, inputs);
  writeTextFile(publication.stage(0), writer);
  publication.publish();
}

}  // namespace swift_ray::io
