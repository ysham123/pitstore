#include "memtable.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <type_traits>

namespace pitstore {

std::byte* Arena::allocate(std::size_t bytes) {
  bytes = (bytes + 7) & ~std::size_t{7};
  if (bytes > remaining_) {
    if (bytes > next_block_ / 4) {
      // Large request: give it a dedicated block and keep the current one.
      auto block = std::make_unique_for_overwrite<std::byte[]>(bytes);
      std::byte* p = block.get();
      blocks_.push_back(std::move(block));
      usage_.fetch_add(bytes, std::memory_order_relaxed);
      return p;
    }
    auto block = std::make_unique_for_overwrite<std::byte[]>(next_block_);
    ptr_ = block.get();
    remaining_ = next_block_;
    usage_.fetch_add(next_block_, std::memory_order_relaxed);
    blocks_.push_back(std::move(block));
    if (next_block_ < (std::size_t{4} << 20)) next_block_ *= 2;
  }
  std::byte* p = ptr_;
  ptr_ += bytes;
  remaining_ -= bytes;
  return p;
}

MemTable::MemTable() {
  head_ = new_node(Key{0, kMinTime, kMinTime, 0}, 0.0, kMaxHeight);
}

bool MemTable::less(const Key& a, const Key& b) noexcept {
  if (a.series != b.series) return a.series < b.series;
  if (a.vt != b.vt) return a.vt < b.vt;
  if (a.kt != b.kt) return a.kt < b.kt;
  return a.seq < b.seq;
}

MemTable::Node* MemTable::new_node(const Key& key, double value, int height) {
  static_assert(std::is_trivially_destructible_v<Node>);
  static_assert(std::is_trivially_destructible_v<std::atomic<Node*>>);
  static_assert(sizeof(Node) % alignof(std::atomic<Node*>) == 0);
  std::byte* mem = arena_.allocate(sizeof(Node) + sizeof(std::atomic<Node*>) * height);
  auto* tower = reinterpret_cast<std::atomic<Node*>*>(mem + sizeof(Node));
  for (int i = 0; i < height; ++i) std::construct_at(tower + i, nullptr);
  return std::construct_at(reinterpret_cast<Node*>(mem), Node{key, value, tower});
}

int MemTable::random_height() noexcept {
  // Branching factor 4, as in LevelDB.
  int h = 1;
  while (h < kMaxHeight) {
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 7;
    rng_ ^= rng_ << 17;
    if ((rng_ & 3u) != 0) break;
    ++h;
  }
  return h;
}

MemTable::Node* MemTable::find_greater_or_equal(const Key& key, Node** prev) const {
  Node* x = head_;
  int level = max_height_.load(std::memory_order_relaxed) - 1;
  while (true) {
    Node* next = x->next(level);
    if (next != nullptr && less(next->key, key)) {
      x = next;
    } else {
      if (prev != nullptr) prev[level] = x;
      if (level == 0) return next;
      --level;
    }
  }
}

MemTable::Node* MemTable::find_less_than(const Key& key) const {
  Node* x = head_;
  int level = max_height_.load(std::memory_order_relaxed) - 1;
  while (true) {
    Node* next = x->next(level);
    if (next == nullptr || !less(next->key, key)) {
      if (level == 0) return x;
      --level;
    } else {
      x = next;
    }
  }
}

void MemTable::find_from_finger(const Key& key, Node** prev) const {
  // Precondition: every finger_ entry is head_ or a node whose key is less
  // than `key`, so each one is a valid place to resume the search at its level.
  Node* x = head_;
  for (int level = max_height_.load(std::memory_order_relaxed) - 1; level >= 0; --level) {
    Node* f = finger_[level];
    if (f != head_ && (x == head_ || less(x->key, f->key))) x = f;
    while (true) {
      Node* next = x->next(level);
      if (next == nullptr || !less(next->key, key)) break;
      x = next;
    }
    prev[level] = x;
  }
}

void MemTable::insert_key(const Key& key, double value, bool use_finger) {
  Node* prev[kMaxHeight];
  for (Node*& p : prev) p = head_;
  if (use_finger) {
    find_from_finger(key, prev);
  } else {
    find_greater_or_equal(key, prev);
  }
  const int height = random_height();
  const int current = max_height_.load(std::memory_order_relaxed);
  if (height > current) {
    // A reader that sees the new height before the node is linked finds null
    // links at the new levels and simply moves down.
    max_height_.store(height, std::memory_order_relaxed);
  }
  Node* n = new_node(key, value, height);
  for (int i = 0; i < height; ++i) {
    n->set_next_relaxed(i, prev[i]->next_relaxed(i));
    prev[i]->set_next(i, n);
  }
  count_.fetch_add(1, std::memory_order_relaxed);
  // The next (larger) key's predecessors are this node below its height and
  // this node's predecessors above it.
  for (int i = 0; i < kMaxHeight; ++i) finger_[i] = i < height ? n : prev[i];
}

void MemTable::insert(const Record& r, std::uint64_t seq) {
  insert_key(Key{r.series_id, r.valid_time, r.knowledge_time, seq}, r.value, false);
}

void MemTable::insert_batch(std::span<const Record> batch, std::uint64_t first_seq) {
  sort_buffer_.resize(batch.size());
  for (std::size_t i = 0; i < batch.size(); ++i) {
    sort_buffer_[i] = Key{batch[i].series_id, batch[i].valid_time, batch[i].knowledge_time, first_seq + i};
  }
  if (!std::is_sorted(sort_buffer_.begin(), sort_buffer_.end(), less)) {
    std::sort(sort_buffer_.begin(), sort_buffer_.end(), less);
  }
  for (std::size_t i = 0; i < sort_buffer_.size(); ++i) {
    const Key& key = sort_buffer_[i];
    insert_key(key, batch[key.seq - first_seq].value, i > 0);
  }
}

std::optional<Point> MemTable::as_of(SeriesId series, Timestamp t, Timestamp k,
                                     std::uint64_t snapshot) const {
  // Walk backwards from the last key <= (series, t, +inf, +inf). Keys are
  // ordered by (valid_time, knowledge_time, seq), so the first visible entry
  // with knowledge_time <= k is the answer.
  const Key target{series, t, kMaxTime, std::numeric_limits<std::uint64_t>::max()};
  Node* x = find_less_than(target);
  while (x != head_ && x->key.series == series) {
    if (x->key.kt <= k && x->key.seq <= snapshot) return Point{x->key.vt, x->key.kt, x->value};
    x = find_less_than(x->key);
  }
  return std::nullopt;
}

void MemTable::collect(SeriesId series, Timestamp lo, Timestamp hi, std::uint64_t snapshot,
                       SeriesRun& out) const {
  Node* x = find_greater_or_equal(Key{series, lo, kMinTime, 0}, nullptr);
  while (x != nullptr && x->key.series == series && x->key.vt <= hi) {
    if (x->key.seq <= snapshot) {
      if (!out.empty() && out.vt.back() == x->key.vt && out.kt.back() == x->key.kt) {
        out.value.back() = x->value;  // same fact, higher sequence: newer write wins
      } else {
        out.vt.push_back(x->key.vt);
        out.kt.push_back(x->key.kt);
        out.value.push_back(x->value);
      }
    }
    x = x->next(0);
  }
}

Columns MemTable::materialize() const {
  Columns out;
  out.reserve(entry_count());
  for (Node* x = head_->next(0); x != nullptr; x = x->next(0)) {
    const std::size_t n = out.size();
    if (n > 0 && out.series[n - 1] == x->key.series && out.vt[n - 1] == x->key.vt &&
        out.kt[n - 1] == x->key.kt) {
      out.value[n - 1] = x->value;
    } else {
      out.push_back(x->key.series, x->key.vt, x->key.kt, x->value);
    }
  }
  return out;
}

}  // namespace pitstore
