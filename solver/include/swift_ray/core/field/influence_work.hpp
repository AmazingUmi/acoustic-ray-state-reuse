#pragma once

#include <atomic>
#include <cstddef>

namespace swift_ray::core {

// Optional per-thread attribution for contribution kernels. Counts loop-body
// visits (including validation and active-prefix scans), not unique points or
// floating-point operations. Fused/arrival paths are counted when scoped too.
struct InfluenceWork {
  std::size_t pointVisits{};
  std::size_t segmentVisits{};
  std::size_t receiverVisits{};
};
// Shared by every worker of one engine. Payload capacity only: excludes allocator
// metadata, stacks, and output retained by the caller (reported separately by RSS).
struct InfluenceScratchTracker {
  std::atomic<std::size_t> liveBytes{};
  std::atomic<std::size_t> peakBytes{};
  void add(std::size_t bytes) noexcept {
    const auto live = liveBytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    auto peak = peakBytes.load(std::memory_order_relaxed);
    while (peak < live && !peakBytes.compare_exchange_weak(
        peak, live, std::memory_order_relaxed)) {}
  }
};
// Number of live InfluenceWorkScope objects in the process. The per-visit
// recorders test this plain global first so uninstrumented runs never touch the
// thread_local slot below (emulated TLS costs a function call per access on
// some platforms). A nonzero count only means "consult the thread-local".
inline std::atomic<unsigned> influenceWorkScopeCount{0};
inline thread_local InfluenceWork* activeInfluenceWork = nullptr;
inline thread_local InfluenceScratchTracker* activeInfluenceScratch = nullptr;

class InfluenceWorkScope {
 public:
  explicit InfluenceWorkScope(InfluenceWork* work,
      InfluenceScratchTracker* scratch = nullptr) noexcept
      : previous_(activeInfluenceWork), previousScratch_(activeInfluenceScratch),
        counted_(work != nullptr) {
    if (counted_) influenceWorkScopeCount.fetch_add(1U, std::memory_order_relaxed);
    activeInfluenceWork = work;
    activeInfluenceScratch = scratch;
  }
  ~InfluenceWorkScope() {
    activeInfluenceWork = previous_;
    activeInfluenceScratch = previousScratch_;
    if (counted_) influenceWorkScopeCount.fetch_sub(1U, std::memory_order_relaxed);
  }
  InfluenceWorkScope(const InfluenceWorkScope&) = delete;
  InfluenceWorkScope& operator=(const InfluenceWorkScope&) = delete;
 private:
  InfluenceWork* previous_;
  InfluenceScratchTracker* previousScratch_;
  bool counted_;
};
class InfluenceScratchScope {
 public:
  explicit InfluenceScratchScope(std::size_t bytes) noexcept
      : tracker_(activeInfluenceScratch), bytes_(bytes) {
    if (tracker_) tracker_->add(bytes_);
  }
  ~InfluenceScratchScope() {
    if (tracker_) tracker_->liveBytes.fetch_sub(bytes_, std::memory_order_relaxed);
  }
  void setBytes(std::size_t bytes) noexcept {
    if (tracker_) {
      if (bytes > bytes_) tracker_->add(bytes - bytes_);
      else tracker_->liveBytes.fetch_sub(bytes_ - bytes, std::memory_order_relaxed);
    }
    bytes_ = bytes;
  }
  InfluenceScratchScope(const InfluenceScratchScope&) = delete;
  InfluenceScratchScope& operator=(const InfluenceScratchScope&) = delete;
 private:
  InfluenceScratchTracker* tracker_;
  std::size_t bytes_;
};
// Active per-thread work record or nullptr; cheap when no scope is collecting.
[[nodiscard]] inline InfluenceWork* currentInfluenceWork() noexcept {
  return influenceWorkScopeCount.load(std::memory_order_relaxed) != 0U ? activeInfluenceWork : nullptr;
}
inline void recordInfluencePointVisit() noexcept {
  if (influenceWorkScopeCount.load(std::memory_order_relaxed) != 0U && activeInfluenceWork) {
    ++activeInfluenceWork->pointVisits;
  }
}
inline void recordInfluenceSegmentVisit() noexcept {
  if (influenceWorkScopeCount.load(std::memory_order_relaxed) != 0U && activeInfluenceWork) {
    ++activeInfluenceWork->segmentVisits;
  }
}
inline void recordInfluenceReceiverVisit() noexcept {
  if (influenceWorkScopeCount.load(std::memory_order_relaxed) != 0U && activeInfluenceWork) {
    ++activeInfluenceWork->receiverVisits;
  }
}

}  // namespace swift_ray::core
