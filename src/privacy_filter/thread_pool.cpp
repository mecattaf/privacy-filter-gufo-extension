// SPDX-License-Identifier: Apache-2.0
#include "thread_pool.hpp"

#include <algorithm>

namespace privacy_filter {

ThreadPool::ThreadPool(std::size_t threads) {
  const std::size_t extra = threads > 1 ? threads - 1 : 0;
  workers_.reserve(extra);
  for (std::size_t i = 0; i < extra; ++i)
    workers_.emplace_back([this] { Work(); });
}

ThreadPool::~ThreadPool() {
  {
    const std::lock_guard lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  for (auto& worker : workers_)
    worker.join();
}

void ThreadPool::RunChunks() {
  for (;;) {
    std::size_t begin = 0;
    std::size_t end = 0;
    {
      const std::lock_guard lock(mutex_);
      if (next_ >= count_ || error_)
        return;
      begin = next_;
      end = std::min(count_, begin + grain_);
      next_ = end;
    }
    try {
      (*body_)(begin, end);
    } catch (...) {
      const std::lock_guard lock(mutex_);
      if (!error_)
        error_ = std::current_exception();
    }
  }
}

void ThreadPool::Work() {
  std::size_t seen = 0;
  for (;;) {
    {
      std::unique_lock lock(mutex_);
      wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
      if (stop_)
        return;
      seen = generation_;
      ++active_;
    }
    RunChunks();
    {
      const std::lock_guard lock(mutex_);
      --active_;
    }
    done_.notify_all();
  }
}

void ThreadPool::For(
    std::size_t count, std::size_t grain,
    const std::function<void(std::size_t, std::size_t)>& body) {
  if (count == 0)
    return;
  grain = std::max<std::size_t>(grain, 1);
  if (workers_.empty() || count <= grain) {
    body(0, count);
    return;
  }
  {
    const std::lock_guard lock(mutex_);
    body_ = &body;
    count_ = count;
    grain_ = grain;
    next_ = 0;
    error_ = nullptr;
    ++generation_;
  }
  wake_.notify_all();
  RunChunks();
  std::exception_ptr error;
  {
    std::unique_lock lock(mutex_);
    // When this thread leaves RunChunks every chunk has been claimed (or an
    // error stopped the loop); claimed chunks run inside workers counted by
    // active_. A worker that wakes later finds count_ == 0 and does nothing.
    done_.wait(lock, [&] { return active_ == 0; });
    body_ = nullptr;
    count_ = 0;
    next_ = 0;
    error = error_;
    error_ = nullptr;
  }
  if (error)
    std::rethrow_exception(error);
}

}  // namespace privacy_filter
