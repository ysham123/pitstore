#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <mutex>

namespace pitstore::detail {

// A "big reader" lock. Each reader thread is assigned one of kSlots mutexes
// the first time it reads, and locks only that one, so readers on different
// threads touch different cache lines and do not contend. The writer locks
// every slot (always in the same order) to replace shared state. This trades
// a slower, rare write for cheap, frequent reads.
class ReaderSlots {
 public:
  static constexpr std::size_t kSlots = 32;

  std::mutex& mine() noexcept { return slots_[thread_index() % kSlots].mu; }

  void lock_all() {
    for (Slot& s : slots_) s.mu.lock();
  }

  void unlock_all() noexcept {
    for (auto it = slots_.rbegin(); it != slots_.rend(); ++it) it->mu.unlock();
  }

 private:
  static std::size_t thread_index() noexcept {
    static std::atomic<std::size_t> next{0};
    thread_local const std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
    return index;
  }

  struct alignas(64) Slot {
    std::mutex mu;
  };
  std::array<Slot, kSlots> slots_;
};

}  // namespace pitstore::detail
