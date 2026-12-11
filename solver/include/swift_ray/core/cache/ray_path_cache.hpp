#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "swift_ray/core/ray/ray_path.hpp"

namespace swift_ray::core {

class RayFanTracer;
class SimulationCase;

// Borrows real geometry and optionally addresses it in a different logical
// order, including repeated paths. This keeps product row indices independent
// of the storage layout.
class RayPathSequence {
 public:
  explicit RayPathSequence(std::span<const RayPath> paths,
      std::span<const std::size_t> indices = {})
      : paths_(paths), indices_(indices) {}

  [[nodiscard]] std::size_t size() const noexcept {
    return indices_.empty() ? paths_.size() : indices_.size();
  }
  [[nodiscard]] const RayPath& at(std::size_t index) const;
  [[nodiscard]] std::uint64_t contentFingerprint() const;

 private:
  std::span<const RayPath> paths_;
  std::span<const std::size_t> indices_;
};

class RayPathCache {
 public:
  void reserve(std::size_t rayCount);
  void append(RayPath path);
  void freeze();
  // Like freeze(), but an empty cache is allowed: the refined eigenray search
  // can find no eigenray for a source, and its consumers still need a frozen
  // (possibly empty) cache per source.
  void freezeAllowingEmpty();

  [[nodiscard]] bool frozen() const noexcept;
  [[nodiscard]] bool empty() const noexcept;
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] const RayPath& at(std::size_t index) const;
  [[nodiscard]] std::span<const RayPath> paths() const;
  [[nodiscard]] std::size_t memoryFootprintBytes() const noexcept;
  [[nodiscard]] std::uint64_t contentFingerprint() const;
  void validateProjectionInputs(const SimulationCase& simulation,
      std::size_t sourceIndex, std::span<const double> frequencies,
      std::string_view consumer) const;

 private:
  friend class RayFanTracer;
  struct TraceContext;
  // Internal freeze for paths freshly produced and step-validated by
  // GeometryTracer inside RayFanTracer: checks path structure and reflection
  // events without rescanning every ray state and quadrature step.
  void assignAndFreezeTrusted(std::vector<RayPath> paths);
  void rememberTraceInputs(const SimulationCase& simulation,
                           std::size_t sourceIndex,
                           std::span<const double> activityFrequencies);

  std::vector<RayPath> paths_;
  std::shared_ptr<const TraceContext> traceContext_;
  bool frozen_{false};
};

}  // namespace swift_ray::core
