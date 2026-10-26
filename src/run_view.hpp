#pragma once

// Search structures over one sorted run of records: a contiguous range of a
// segment's columns (one series) or a materialized slice of a memtable.
//
// Within a run, records are sorted by (valid_time, knowledge_time). The core
// point-in-time lookup as_of(T, K) is then:
//
//   p = first index with valid_time > T
//   answer = the largest index i < p with knowledge_time[i] <= K
//
// Proof sketch: every index in (i, p) has knowledge_time > K, so no valid time
// after valid_time[i] is visible; valid_time[i] itself is visible through i;
// and within that valid time group knowledge times ascend, so i is the newest
// visible revision. The second step is a "rightmost element <= K" query,
// answered by MinTreeView in O(fanout * log_fanout(n)) regardless of how many
// recent revisions are invisible at K.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "pitstore/types.hpp"

namespace pitstore {

inline constexpr std::size_t kMinTreeFanout = 16;
inline constexpr std::size_t kFenceStride = 64;

// Implicit tree of block minima over an array of knowledge times. Level 0 is
// the array itself; level l+1 holds the minimum of each group of kMinTreeFanout
// consecutive level-l entries. The upper levels are stored concatenated.
class MinTreeView {
 public:
  static constexpr std::size_t kMaxLevels = 18;  // 16^17 > 2^64

  MinTreeView() = default;
  // `upper` must have exactly upper_size(base.size()) entries.
  MinTreeView(std::span<const Timestamp> base, std::span<const Timestamp> upper);

  // Largest i in [lo, hi) with base[i] <= k, if any.
  std::optional<std::size_t> rightmost_leq(std::size_t lo, std::size_t hi, Timestamp k) const;

  static std::size_t upper_size(std::size_t n) noexcept;
  static std::vector<Timestamp> build_upper(std::span<const Timestamp> base);

 private:
  std::size_t descend(std::size_t level, std::size_t node, Timestamp k) const;

  std::array<const Timestamp*, kMaxLevels> level_{};
  std::array<std::size_t, kMaxLevels> size_{};
  std::size_t levels_ = 0;
};

// fence[j] = vt[j * kFenceStride]: a sparse copy of the valid_time column that
// fits in cache and narrows each binary search to one 64-entry block.
std::vector<Timestamp> build_fence(std::span<const Timestamp> vt);

struct RunView {
  const Timestamp* vt = nullptr;
  const Timestamp* kt = nullptr;
  const double* value = nullptr;
  std::size_t begin = 0;  // run is [begin, end) in the arrays' index space
  std::size_t end = 0;
  const MinTreeView* tree = nullptr;  // null: linear backward scan
  const Timestamp* fence = nullptr;   // null: plain binary search
  std::size_t fence_size = 0;

  bool empty() const noexcept { return begin >= end; }

  // First index in [begin, end) whose valid time satisfies pred, else end.
  // pred must be monotone (false...false true...true) over the run.
  template <class Pred>
  std::size_t partition(Pred pred) const {
    const auto plain = [&](std::size_t lo, std::size_t hi) {
      const Timestamp* it =
          std::partition_point(vt + lo, vt + hi, [&](Timestamp x) { return !pred(x); });
      return static_cast<std::size_t>(it - vt);
    };
    if (begin >= end) return begin;
    if (fence == nullptr) return plain(begin, end);
    const std::size_t j0 = (begin + kFenceStride - 1) / kFenceStride;
    const std::size_t j1 = (end - 1) / kFenceStride;
    if (j0 > j1) return plain(begin, end);
    const Timestamp* fj = std::partition_point(fence + j0, fence + j1 + 1,
                                               [&](Timestamp x) { return !pred(x); });
    const auto jj = static_cast<std::size_t>(fj - fence);
    if (jj == j0) return plain(begin, j0 * kFenceStride);
    if (jj > j1) return plain(j1 * kFenceStride + 1, end);
    return plain((jj - 1) * kFenceStride + 1, jj * kFenceStride);
  }

  std::size_t lower_bound(Timestamp t) const {
    return partition([t](Timestamp x) { return x >= t; });
  }
  std::size_t upper_bound(Timestamp t) const {
    return partition([t](Timestamp x) { return x > t; });
  }

  // upper_bound(t) given that every index in [begin, hint) has valid time
  // <= t. Exponential search from the hint; used for sorted query batches.
  std::size_t upper_bound_from(std::size_t hint, Timestamp t) const {
    std::size_t lo = hint;
    if (lo >= end || vt[lo] > t) return lo;
    std::size_t step = 1;
    while (true) {
      const std::size_t probe = lo + step;
      if (probe >= end) {
        return static_cast<std::size_t>(std::upper_bound(vt + lo + 1, vt + end, t) - vt);
      }
      if (vt[probe] > t) {
        return static_cast<std::size_t>(std::upper_bound(vt + lo + 1, vt + probe, t) - vt);
      }
      lo = probe;
      step *= 2;
    }
  }

  // Largest i in [begin, p) with kt[i] <= k.
  std::optional<std::size_t> rightmost_visible(std::size_t p, Timestamp k) const {
    if (tree != nullptr) return tree->rightmost_leq(begin, p, k);
    for (std::size_t i = p; i > begin; --i) {
      if (kt[i - 1] <= k) return i - 1;
    }
    return std::nullopt;
  }

  std::optional<std::size_t> find_as_of(Timestamp t, Timestamp k) const {
    return rightmost_visible(upper_bound(t), k);
  }
};

}  // namespace pitstore
