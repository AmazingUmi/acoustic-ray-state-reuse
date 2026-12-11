#pragma once

#include <algorithm>
#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace swift_ray::core {

// Worker-local ephemeral per-(ray, frequency) memoization buffer for kmahOnly
// independent-point accumulation across multiple targets and beam images.
// Keeps the persistent hot physics cache at 1 B/point while avoiding redundant
// complex p/q divisions and SSP evaluations on repeated segment hits.
struct CervenyPointScratch {
  // Direct mapping caps each worker at 40 KiB even when a target is near the
  // end of a long ray. The key separates colliding point indices and rays.
  static constexpr std::size_t kMaxSlots = 1024U;
  struct Slot {
    std::complex<double> q{};
    std::complex<double> gamma{};
    std::uint64_t key{};
  };

  void beginRay(std::size_t pointCount) {
    const auto needed = std::min(pointCount, kMaxSlots);
    if (slots_.size() < needed) {
      slots_.resize(std::bit_ceil(needed));
    }
    pointCount_ = pointCount;
    if (++generation_ == 0U) {
      for (auto& slot : slots_) slot.key = 0U;
      generation_ = 1U;
    }
  }

  [[nodiscard]] bool covers(std::size_t point) const noexcept {
    return point < pointCount_;
  }

  [[nodiscard]] Slot& slot(std::size_t point) noexcept {
    return slots_[point & (kMaxSlots - 1U)];
  }

  [[nodiscard]] std::uint64_t key(std::size_t point) const noexcept {
    // Ray geometry indices are limited to 31 bits.
    return (static_cast<std::uint64_t>(generation_) << 32U) | point;
  }

  [[nodiscard]] std::size_t bytes() const noexcept {
    return sizeof(*this) + slots_.capacity() * sizeof(Slot);
  }

 private:
  std::vector<Slot> slots_;
  std::size_t pointCount_{};
  std::uint32_t generation_{};
};

}  // namespace swift_ray::core
