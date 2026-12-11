#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

#include "swift_ray/core/field/frequency_workspace.hpp"
#include "swift_ray/core/field/influence_work.hpp"
#include "swift_ray/core/ray/ray_geometry_view.hpp"

namespace swift_ray::core {

// Per-point input checks of an influence kernel depend only on the ray state and geometry, not on the receiver.
// A caller that applies one ray to many receivers (the Batch group sweep) opens a ValidationMemoScope around that
// loop: the first kernel call checks the inputs in full and records what it checked, later calls with the very same
// state and geometry objects skip the point loops. Everything that depends on the receiver or the workspace is
// still checked on every call. Outside a scope (Grid, library users, tests) nothing is recorded or skipped.
// The scope clears the record on entry and exit, and the caller keeps the state and geometry immutable inside it.
// A record covers the first `count` points of its storage; a longer request is checked again and replaces it.
enum class ValidationCheck : std::size_t {
  HatFrequencyPoints,
  HatRayInputs,
  GaussianFrequencyPoints,
  GaussianRayInputs,
  RayCenteredInputs,
  Count,
};

struct ValidationMemoEntry {
  bool valid{false};
  const void* state{};
  std::size_t stateSize{};
  RayGeometryView::Points points{};
  std::size_t count{};
};

// Where the active prefix of one state ends. The scan for the first inactive point depends only on the state, so
// every kernel call on that state inside a scope can reuse it: `firstInactive` is the index of the first inactive
// point among the first `scanned` points, or npos when all of them are active.
struct ActiveCountMemo {
  static constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();
  bool valid{false};
  const void* state{};
  std::size_t stateSize{};
  std::size_t scanned{};
  std::size_t firstInactive{npos};
};

struct ValidationMemo {
  bool enabled{false};
  ActiveCountMemo activeCount{};
  std::array<ValidationMemoEntry, static_cast<std::size_t>(ValidationCheck::Count)> entries{};
};

inline thread_local ValidationMemo validationMemo{};

[[nodiscard]] inline bool validationMemoHit(ValidationCheck check, const RayFrequencyState& state,
                                            const RayGeometryView& path, std::size_t count) noexcept {
  if (!validationMemo.enabled) return false;
  const ValidationMemoEntry& entry = validationMemo.entries[static_cast<std::size_t>(check)];
  // Every check is per point, or about a contiguous active prefix, so having verified the first N points of this
  // storage also covers any shorter request.
  return entry.valid && entry.state == static_cast<const void*>(state.points.data()) &&
         entry.stateSize == state.points.size() && count <= entry.count && entry.points.sameStorage(path.points);
}

inline void validationMemoRecord(ValidationCheck check, const RayFrequencyState& state,
                                 const RayGeometryView& path, std::size_t count) {
  if (!validationMemo.enabled) return;
  validationMemo.entries[static_cast<std::size_t>(check)] =
      ValidationMemoEntry{true, state.points.data(), state.points.size(), path.points, count};
}

// A regular state must cover every requested point. An internally projected
// prefix may omit an inactive suffix, while its original geometry extent
// still bounds the request. A partial, all-active prefix covers only its own
// points. Callers continue to validate geometry and reflection indices.
[[nodiscard]] inline bool frequencyStateCovers(
    const RayFrequencyState& state, std::size_t count) noexcept {
  if (state.influenceGeometryPointCount == 0U) return count <= state.points.size();
  return !state.points.empty() && count <= state.influenceGeometryPointCount &&
         (count <= state.points.size() || !state.points.back().active);
}

[[nodiscard]] inline bool frequencyStateMatches(
    const RayFrequencyState& state, std::size_t geometryCount,
    bool allowGeometryPrefix = false) noexcept {
  if (state.influenceGeometryPointCount == 0U) return state.points.size() == geometryCount;
  return (allowGeometryPrefix || geometryCount == state.influenceGeometryPointCount) &&
      geometryCount >= state.points.size() && frequencyStateCovers(state, geometryCount);
}

// Number of points an influence kernel uses for `state`, looking at no more than the first `count`: the index of the
// first inactive point plus one (that point still contributes), or `count` when every point is active.
// Identical to a plain scan from the front; inside a ValidationMemoScope the scan is done once per state.
[[nodiscard]] inline std::size_t activeCountOf(const RayFrequencyState& state, std::size_t count) {
  if (state.influenceGeometryPointCount != 0U) return std::min(count, state.points.size());
  ValidationMemo& memo = validationMemo;
  ActiveCountMemo* entry = nullptr;
  std::size_t begin = 0U;
  if (memo.enabled) {
    entry = &memo.activeCount;
    const bool same = entry->valid && entry->state == static_cast<const void*>(state.points.data()) &&
                      entry->stateSize == state.points.size();
    if (same) {
      if (entry->firstInactive != ActiveCountMemo::npos) {
        const std::size_t used = entry->firstInactive + 1U;
        return used <= count ? used : count;
      }
      if (count <= entry->scanned) return count;
      begin = entry->scanned;
    } else {
      *entry = ActiveCountMemo{true, state.points.data(), state.points.size(), 0U, ActiveCountMemo::npos};
    }
  }
  for (std::size_t i = begin; i < count; ++i) {
    recordInfluencePointVisit();
    if (!state.points[i].active) {
      if (entry) {
        entry->scanned = i + 1U;
        entry->firstInactive = i;
      }
      return i + 1U;
    }
  }
  if (entry) entry->scanned = count;
  return count;
}

// The scan of the Cerveny kernels: the index of the first inactive point plus one, or `whenAllActive` when no point of
// the state is inactive. Same value as the plain scan; inside a ValidationMemoScope it is done once per state.
[[nodiscard]] inline std::size_t activePrefixOrDefault(const RayFrequencyState& state, std::size_t whenAllActive) {
  const std::size_t count = activeCountOf(state, state.points.size());
  return count > 0U && !state.points[count - 1U].active ? count : whenAllActive;
}

class ValidationMemoScope {
 public:
  ValidationMemoScope() noexcept {
    validationMemo = ValidationMemo{};
    validationMemo.enabled = true;
  }
  ~ValidationMemoScope() { validationMemo = ValidationMemo{}; }
  ValidationMemoScope(const ValidationMemoScope&) = delete;
  ValidationMemoScope& operator=(const ValidationMemoScope&) = delete;
};

}  // namespace swift_ray::core
