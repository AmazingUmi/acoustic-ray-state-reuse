#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace swift_ray::io {

// Structural I/O concurrency criteria for dedicated AsyncHdf5Thread:
// activate whenever HDF5 output is enabled, compute uses multiple workers,
// and execution produces multiple independently deliverable write batches so
// disk serialization can overlap with compute.
[[nodiscard]] inline bool shouldUseAsyncHdf5(
    bool hasHdf5Output, std::size_t computeWorkerCount,
    std::size_t estimatedWriteBatches) noexcept {
  return hasHdf5Output && computeWorkerCount > 1U && estimatedWriteBatches > 1U;
}

// Dedicated single-thread serial executor for HDF5 I/O. Every H5* call on an
// async Grid or Batch file (create, dataset writes, attributes, diagnostics,
// finalize, close) executes strictly on this one thread so non-thread-safe
// libhdf5 builds never observe concurrent entry, while bounded double-buffering
// overlaps compute with disk serialization at strictly <= 2 live blocks.
//
// Precondition: single producer (one caller thread drives submitWrite,
// runSync, flush, and shutdownWithCleanup in sequence). Calling submitWrite,
// runSync, or flush after shutdownWithCleanup fails fast with std::logic_error.
class AsyncHdf5Thread {
 public:
  AsyncHdf5Thread() : worker_([this] { run(); }) {}
  ~AsyncHdf5Thread() { shutdownWithCleanup({}); }
  AsyncHdf5Thread(const AsyncHdf5Thread&) = delete;
  AsyncHdf5Thread& operator=(const AsyncHdf5Thread&) = delete;

  void submitWrite(std::function<void()> task) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return stop_ || error_ != nullptr || (!inFlight_ && queue_.empty()); });
    if (stop_) {
      throw std::logic_error("AsyncHdf5Thread cannot submitWrite after shutdown");
    }
    if (error_ != nullptr) {
      std::exception_ptr err = error_;
      lock.unlock();
      std::rethrow_exception(err);
    }
    queue_.push_back(std::move(task));
    lock.unlock();
    cv_.notify_one();
  }

  void runSync(std::function<void()> task) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return stop_ || error_ != nullptr || (!inFlight_ && queue_.empty()); });
    if (stop_) {
      throw std::logic_error("AsyncHdf5Thread cannot runSync after shutdown");
    }
    if (error_ != nullptr) {
      std::exception_ptr err = error_;
      lock.unlock();
      std::rethrow_exception(err);
    }
    bool done = false;
    std::exception_ptr syncError;
    queue_.push_back([&] {
      try {
        task();
      } catch (...) {
        syncError = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> doneLock(mutex_);
        done = true;
      }
    });
    cv_.notify_one();
    cv_.wait(lock, [&] { return (done || stop_) && !inFlight_; });
    if (syncError != nullptr) {
      lock.unlock();
      std::rethrow_exception(syncError);
    }
    if (!done) {
      throw std::logic_error("AsyncHdf5Thread shut down before runSync completed");
    }
  }

  void flush() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return stop_ || error_ != nullptr || (!inFlight_ && queue_.empty()); });
    if (stop_) {
      throw std::logic_error("AsyncHdf5Thread cannot flush after shutdown");
    }
    if (error_ != nullptr) {
      std::exception_ptr err = error_;
      lock.unlock();
      std::rethrow_exception(err);
    }
  }

  void shutdownWithCleanup(std::function<void()> cleanup) {
    if (!worker_.joinable()) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      cleanup_ = std::move(cleanup);
    }
    cv_.notify_all();
    worker_.join();
  }

 private:
  void run() {
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
        if (stop_) {
          queue_.clear();
          auto cleanup = std::move(cleanup_);
          lock.unlock();
          if (cleanup) {
            try {
              cleanup();
            } catch (...) {
            }
          }
          return;
        }
        task = std::move(queue_.front());
        queue_.pop_front();
        inFlight_ = true;
      }
      try {
        task();
      } catch (...) {
        task = {};
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_ == nullptr) error_ = std::current_exception();
        queue_.clear();
        inFlight_ = false;
        cv_.notify_all();
        continue;
      }
      task = {};
      {
        std::lock_guard<std::mutex> lock(mutex_);
        inFlight_ = false;
      }
      cv_.notify_all();
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> queue_;
  std::function<void()> cleanup_;
  bool inFlight_{false};
  bool stop_{false};
  std::exception_ptr error_{};
  std::thread worker_;
};

}  // namespace swift_ray::io
