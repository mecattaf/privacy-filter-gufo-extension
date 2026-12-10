// SPDX-License-Identifier: Apache-2.0
// A small fixed thread pool for the CPU backend. Work is split into index
// ranges; every output element is computed by exactly one task, so results do
// not depend on the thread count.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace privacy_filter {

class ThreadPool {
public:
  explicit ThreadPool(std::size_t threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  std::size_t size() const { return workers_.size() + 1; }
  // Calls body(begin, end) on disjoint chunks covering [0, count). Blocks
  // until all chunks finish; rethrows the first exception a chunk threw.
  void For(std::size_t count, std::size_t grain,
           const std::function<void(std::size_t, std::size_t)>& body);

private:
  void Work();
  void RunChunks();

  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::condition_variable done_;
  const std::function<void(std::size_t, std::size_t)>* body_ = nullptr;
  std::size_t count_ = 0;
  std::size_t grain_ = 1;
  std::size_t next_ = 0;
  std::size_t active_ = 0;
  std::size_t generation_ = 0;
  bool stop_ = false;
  std::exception_ptr error_;
};

}  // namespace privacy_filter
