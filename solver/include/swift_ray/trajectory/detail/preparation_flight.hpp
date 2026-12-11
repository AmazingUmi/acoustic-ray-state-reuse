#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace swift_ray::trajectory::detail {

inline void flightSpinPause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

// Only active preparations live here; completed payloads belong to the caller's
// budgeted cache. Same-key followers share either its immutable result or error.
// Sharded stack-owned flight slots keep the uncontended path allocation-free;
// when a follower joins, a lazy SharedState detaches completion lifetime so the
// producer never blocks waiting for followers to wake up (breaking lockstep
// futex convoys on short preparations).
template<class Key, class Value, class Hash>
class PreparationFlights {
 public:
  template<class Prepare>
  Value run(const Key& key, Prepare&& prepare, bool& joined,
            double* waitSeconds = nullptr) {
    using Clock = std::chrono::steady_clock;
    struct ElapsedGuard {
      double* target;
      Clock::time_point begin;
      explicit ElapsedGuard(double* out)
          : target(out), begin(out ? Clock::now() : Clock::time_point{}) {}
      ~ElapsedGuard() {
        if (target) *target += std::chrono::duration<double>(Clock::now() - begin).count();
      }
    };
    Shard& shard = shards_[Hash{}(key) & (kShardCount - 1U)];
    Slot localSlot{.key = key};
    std::shared_ptr<SharedState> joinedState;
    {
      ElapsedGuard enterGuard(waitSeconds);
      std::unique_lock lock(shard.mutex);
      for (Slot* candidate : shard.pending) {
        if (candidate->key == key) {
          if (!candidate->shared) {
            candidate->shared = std::make_shared<SharedState>();
          }
          joinedState = candidate->shared;
          joined = true;
          ++shard.joinedCount;
          break;
        }
      }
      if (!joinedState) {
        shard.pending.push_back(&localSlot);
        joined = false;
      }
    }
    if (joined) {
      {
        ElapsedGuard joinGuard(waitSeconds);
        // Short user-space spin catches microsecond-scale preparations (such as
        // LosslessEventPrefix) without paying a futex sleep/wake round-trip.
        bool ready = joinedState->done.load(std::memory_order_acquire);
        for (std::size_t spin = 0U; !ready && spin < 128U; ++spin) {
          flightSpinPause();
          ready = joinedState->done.load(std::memory_order_acquire);
        }
        if (!ready) {
          std::unique_lock lock(shard.mutex);
          if (!joinedState->done.load(std::memory_order_acquire)) {
            ++joinedState->sleepingWaiters;
            shard.cv.wait(lock, [&] {
              return joinedState->done.load(std::memory_order_acquire);
            });
            --joinedState->sleepingWaiters;
          }
        }
      }
      if (joinedState->error) std::rethrow_exception(joinedState->error);
      return joinedState->value;
    }

    Value result{};
    std::exception_ptr err{};
    try {
      result = std::forward<Prepare>(prepare)();
    } catch (...) {
      err = std::current_exception();
    }
    {
      ElapsedGuard finishGuard(waitSeconds);
      bool needNotify = false;
      {
        std::unique_lock lock(shard.mutex);
        for (std::size_t i = 0U; i < shard.pending.size(); ++i) {
          if (shard.pending[i] == &localSlot) {
            shard.pending[i] = shard.pending.back();
            shard.pending.pop_back();
            break;
          }
        }
        if (localSlot.shared) {
          if (err) {
            localSlot.shared->error = err;
          } else {
            try {
              localSlot.shared->value = result;
            } catch (...) {
              localSlot.shared->error = std::current_exception();
            }
          }
          localSlot.shared->done.store(true, std::memory_order_release);
          needNotify = localSlot.shared->sleepingWaiters > 0U;
        }
      }
      if (needNotify) {
        shard.cv.notify_all();
      }
    }
    if (err) std::rethrow_exception(err);
    return result;
  }

  [[nodiscard]] std::size_t joinedCount() const {
    std::size_t total = 0U;
    for (const Shard& shard : shards_) {
      std::scoped_lock lock(shard.mutex);
      total += shard.joinedCount;
    }
    return total;
  }

  [[nodiscard]] std::size_t directoryBytes() const {
    std::size_t total = 0U;
    for (const Shard& shard : shards_) {
      std::scoped_lock lock(shard.mutex);
      total += shard.pending.capacity() * sizeof(Slot*);
    }
    return total;
  }

 private:
  static constexpr std::size_t kShardCount = 64U;
  static_assert((kShardCount & (kShardCount - 1U)) == 0U);

  struct SharedState {
    Value value{};
    std::exception_ptr error{};
    std::atomic<bool> done{false};
    std::size_t sleepingWaiters{0U};
  };

  struct Slot {
    Key key;
    std::shared_ptr<SharedState> shared;
  };

  struct alignas(64) Shard {
    mutable std::mutex mutex;
    std::condition_variable cv;
    std::size_t joinedCount{};
    std::vector<Slot*> pending;
  };

  std::array<Shard, kShardCount> shards_;
};

}  // namespace swift_ray::trajectory::detail
