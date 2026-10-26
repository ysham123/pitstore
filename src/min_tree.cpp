#include <algorithm>

#include "pitstore/error.hpp"
#include "run_view.hpp"

namespace pitstore {

MinTreeView::MinTreeView(std::span<const Timestamp> base, std::span<const Timestamp> upper) {
  if (upper.size() != upper_size(base.size())) {
    throw Error(ErrorCode::kInvalidArgument, "min tree size does not match its base array");
  }
  level_[0] = base.data();
  size_[0] = base.size();
  levels_ = base.empty() ? 0 : 1;
  std::size_t offset = 0;
  std::size_t m = base.size();
  while (m > 1) {
    m = (m + kMinTreeFanout - 1) / kMinTreeFanout;
    level_[levels_] = upper.data() + offset;
    size_[levels_] = m;
    offset += m;
    ++levels_;
  }
}

std::size_t MinTreeView::upper_size(std::size_t n) noexcept {
  std::size_t total = 0;
  while (n > 1) {
    n = (n + kMinTreeFanout - 1) / kMinTreeFanout;
    total += n;
  }
  return total;
}

std::vector<Timestamp> MinTreeView::build_upper(std::span<const Timestamp> base) {
  std::vector<Timestamp> out;
  out.reserve(upper_size(base.size()));
  std::size_t prev_size = base.size();
  const Timestamp* prev = base.data();
  while (prev_size > 1) {
    const std::size_t m = (prev_size + kMinTreeFanout - 1) / kMinTreeFanout;
    const std::size_t begin = out.size();
    for (std::size_t j = 0; j < m; ++j) {
      const std::size_t lo = j * kMinTreeFanout;
      const std::size_t hi = std::min(lo + kMinTreeFanout, prev_size);
      Timestamp mn = prev[lo];
      for (std::size_t i = lo + 1; i < hi; ++i) mn = std::min(mn, prev[i]);
      out.push_back(mn);
    }
    // `out` never reallocates (capacity reserved above), so this stays valid.
    prev = out.data() + begin;
    prev_size = m;
  }
  return out;
}

std::optional<std::size_t> MinTreeView::rightmost_leq(std::size_t lo, std::size_t hi,
                                                      Timestamp k) const {
  if (lo >= hi || levels_ == 0) return std::nullopt;
  // Walk leftwards from hi. `pos` is the exclusive right edge of the part not
  // yet examined and is always a multiple of `width` = fanout^level. Climb a
  // level whenever the parent node ending at pos lies entirely inside
  // [lo, pos); drop a level when the current node would reach below lo.
  std::size_t pos = hi;
  std::size_t level = 0;
  std::size_t width = 1;
  while (pos > lo) {
    const std::size_t up = width * kMinTreeFanout;
    if (level + 1 < levels_ && pos % up == 0 && pos - lo >= up) {
      ++level;
      width = up;
      continue;
    }
    if (pos - lo >= width) {
      const std::size_t node = pos / width - 1;
      if (level_[level][node] <= k) return descend(level, node, k);
      pos -= width;
    } else {
      --level;
      width /= kMinTreeFanout;
    }
  }
  return std::nullopt;
}

std::size_t MinTreeView::descend(std::size_t level, std::size_t node, Timestamp k) const {
  while (level > 0) {
    --level;
    const std::size_t first = node * kMinTreeFanout;
    const std::size_t last = std::min(first + kMinTreeFanout, size_[level]);
    std::size_t c = last;
    bool found = false;
    while (c > first) {
      --c;
      if (level_[level][c] <= k) {
        found = true;
        break;
      }
    }
    if (!found) throw Error(ErrorCode::kCorruption, "min tree is inconsistent with its base array");
    node = c;
  }
  return node;
}

std::vector<Timestamp> build_fence(std::span<const Timestamp> vt) {
  std::vector<Timestamp> fence;
  fence.reserve((vt.size() + kFenceStride - 1) / kFenceStride);
  for (std::size_t i = 0; i < vt.size(); i += kFenceStride) fence.push_back(vt[i]);
  return fence;
}

}  // namespace pitstore
