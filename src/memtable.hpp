#pragma once

// In-memory write buffer: a skiplist with one writer and lock-free readers.
//
// Entries are keyed by (series, valid_time, knowledge_time, sequence). Every
// appended record gets a unique sequence number, so keys never collide and an
// insert never modifies an existing node. A reader passes the snapshot
// sequence it is allowed to see and ignores newer entries; duplicate
// (series, valid_time, knowledge_time) keys resolve to the visible entry with
// the highest sequence number.
//
// Publication: a node is fully initialized before it is linked, and links are
// stored with release semantics and loaded with acquire semantics. A reader
// therefore either does not reach a new node or sees all of its fields. The
// store publishes a batch by advancing its committed sequence (release) after
// inserting every record of the batch, which makes batches atomic for readers.
//
// Memory comes from an arena owned by the memtable and is released only when
// the memtable itself is destroyed (after it has been flushed and every
// snapshot referencing it is gone).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "columns.hpp"
#include "pitstore/types.hpp"

namespace pitstore {

// Bump allocator. Only the writer allocates; blocks grow geometrically.
class Arena {
 public:
  Arena() = default;
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  std::byte* allocate(std::size_t bytes);  // 8-byte aligned
  std::size_t memory_usage() const noexcept { return usage_.load(std::memory_order_relaxed); }

 private:
  std::vector<std::unique_ptr<std::byte[]>> blocks_;
  std::byte* ptr_ = nullptr;
  std::size_t remaining_ = 0;
  std::size_t next_block_ = 64 * 1024;
  std::atomic<std::size_t> usage_{0};
};

// One series' visible memtable entries, deduplicated and sorted by
// (valid_time, knowledge_time).
struct SeriesRun {
  std::vector<Timestamp> vt;
  std::vector<Timestamp> kt;
  std::vector<double> value;
  std::size_t size() const noexcept { return vt.size(); }
  bool empty() const noexcept { return vt.empty(); }
};

class MemTable {
 public:
  MemTable();
  MemTable(const MemTable&) = delete;
  MemTable& operator=(const MemTable&) = delete;

  // Writer only. `seq` must be unique within this memtable.
  void insert(const Record& r, std::uint64_t seq);

  // Writer only. Inserts batch[i] with sequence first_seq + i. The batch is
  // sorted first and inserted in key order, each search starting from the
  // previous insertion point (a "finger") instead of the head of the list, so
  // a batch that touches nearby keys costs far fewer cache misses.
  void insert_batch(std::span<const Record> batch, std::uint64_t first_seq);

  // Point-in-time lookup over entries with sequence <= snapshot.
  std::optional<Point> as_of(SeriesId series, Timestamp t, Timestamp k, std::uint64_t snapshot) const;

  // Appends the visible entries of `series` with valid_time in [lo, hi].
  void collect(SeriesId series, Timestamp lo, Timestamp hi, std::uint64_t snapshot,
               SeriesRun& out) const;

  // All entries, newest version of each key, sorted for writing a segment.
  Columns materialize() const;

  std::size_t entry_count() const noexcept { return count_.load(std::memory_order_relaxed); }
  bool empty() const noexcept { return entry_count() == 0; }
  std::size_t memory_usage() const noexcept { return arena_.memory_usage(); }

 private:
  struct Key {
    SeriesId series;
    Timestamp vt;
    Timestamp kt;
    std::uint64_t seq;
  };
  struct Node {
    Key key;
    double value;
    std::atomic<Node*>* tower;  // `height` links, allocated right after the node

    Node* next(int level) const noexcept { return tower[level].load(std::memory_order_acquire); }
    void set_next(int level, Node* n) noexcept { tower[level].store(n, std::memory_order_release); }
    Node* next_relaxed(int level) const noexcept {
      return tower[level].load(std::memory_order_relaxed);
    }
    void set_next_relaxed(int level, Node* n) noexcept {
      tower[level].store(n, std::memory_order_relaxed);
    }
  };

  static constexpr int kMaxHeight = 12;

  static bool less(const Key& a, const Key& b) noexcept;
  Node* new_node(const Key& key, double value, int height);
  int random_height() noexcept;
  Node* find_greater_or_equal(const Key& key, Node** prev) const;
  Node* find_less_than(const Key& key) const;
  void find_from_finger(const Key& key, Node** prev) const;
  void insert_key(const Key& key, double value, bool use_finger);

  Arena arena_;
  Node* head_ = nullptr;
  std::atomic<int> max_height_{1};
  std::atomic<std::size_t> count_{0};
  std::uint64_t rng_ = 0x9E3779B97F4A7C15ull;
  // Writer-only state for insert_batch.
  Node* finger_[kMaxHeight] = {};
  std::vector<Key> sort_buffer_;
};

}  // namespace pitstore
