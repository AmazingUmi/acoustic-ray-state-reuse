#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace swift_ray::grid::detail {

enum class FrequencyDeliveryOrder { Completion, Frequency };

struct FrequencyExecutionStatistics {
  std::size_t peakQueuedResults{};
};

// Each worker owns at most one result, the completed queue owns at most
// queueCapacity, and the caller owns at most one during consume(). Results
// are released after each callback. No storage grows with frequencyCount.
// TL permits completion order; ARR retains its ascending-frequency contract.
template <class Produce, class Consume>
FrequencyExecutionStatistics executeFrequencies(
    std::size_t frequencyCount, std::size_t workerCount,
    std::size_t queueCapacity, FrequencyDeliveryOrder order,
    Produce&& produce, Consume&& consume) {
  if (workerCount == 0U || queueCapacity == 0U)
    throw std::invalid_argument("frequency workers and queue capacity must be positive");
  using Result = std::invoke_result_t<Produce&, std::size_t>;
  struct Entry {
    std::size_t index;
    Result result;
  };
  struct State {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Entry> completed;
    std::size_t nextIndex{};
    std::size_t nextToConsume{};
    std::size_t workersRemaining{};
    std::size_t peakQueued{};
    bool stopping{};
    std::exception_ptr failure;
  } state;
  const auto fail = [&](std::exception_ptr error) {
    {
      const std::lock_guard lock(state.mutex);
      if (!state.failure) state.failure = std::move(error);
      state.stopping = true;
    }
    state.changed.notify_all();
  };
  const auto expectedEntry = [&] {
    return std::find_if(state.completed.begin(), state.completed.end(),
        [&](const Entry& entry) { return entry.index == state.nextToConsume; });
  };
  const std::size_t activeWorkers = std::min(workerCount, frequencyCount);
  state.workersRemaining = activeWorkers;
  // State and callbacks outlive the threads, including spawn/consumer failure.
  std::vector<std::jthread> workers;
  workers.reserve(activeWorkers);
  try {
    for (std::size_t worker = 0; worker < activeWorkers; ++worker) {
      workers.emplace_back([&] {
        try {
          for (;;) {
            std::size_t index;
            {
              const std::lock_guard lock(state.mutex);
              if (state.stopping || state.nextIndex == frequencyCount) break;
              index = state.nextIndex++;
            }
            Result result = std::invoke(produce, index);
            {
              std::unique_lock lock(state.mutex);
              state.changed.wait(lock, [&] {
                if (state.stopping) return true;
                if (state.completed.size() >= queueCapacity) return false;
                // Reserve a slot for the next ordered result. Without this,
                // later frequencies can fill the queue and deadlock its
                // producer while the consumer waits for that frequency.
                return order == FrequencyDeliveryOrder::Completion ||
                       index == state.nextToConsume ||
                       state.completed.size() + 1U < queueCapacity ||
                       expectedEntry() != state.completed.end();
              });
              if (state.stopping) break;
              state.completed.push_back({index, std::move(result)});
              state.peakQueued = std::max(state.peakQueued, state.completed.size());
            }
            state.changed.notify_all();
          }
        } catch (...) {
          fail(std::current_exception());
        }
        {
          const std::lock_guard lock(state.mutex);
          --state.workersRemaining;
        }
        state.changed.notify_all();
      });
    }
    for (std::size_t consumed = 0; consumed < frequencyCount; ++consumed) {
      std::optional<Entry> entry;
      {
        std::unique_lock lock(state.mutex);
        const auto ready = [&] {
          return order == FrequencyDeliveryOrder::Completion
              ? !state.completed.empty() : expectedEntry() != state.completed.end();
        };
        state.changed.wait(lock, [&] {
          return state.failure || ready() || state.workersRemaining == 0U;
        });
        if (state.failure) break;
        if (!ready()) throw std::logic_error("frequency workers stopped before delivery completed");
        const auto item = order == FrequencyDeliveryOrder::Completion
            ? state.completed.begin() : expectedEntry();
        entry.emplace(std::move(*item));
        state.completed.erase(item);
        ++state.nextToConsume;
      }
      state.changed.notify_all();
      std::invoke(consume, entry->index, std::move(entry->result));
    }
  } catch (...) {
    fail(std::current_exception());
  }
  {
    const std::lock_guard lock(state.mutex);
    state.stopping = true;
  }
  state.changed.notify_all();
  workers.clear();
  if (state.failure) std::rethrow_exception(state.failure);
  return {state.peakQueued};
}

}  // namespace swift_ray::grid::detail
