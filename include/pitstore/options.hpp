#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>

namespace pitstore {

// When the write-ahead log calls fdatasync.
enum class SyncMode {
  // Never during appends. The log is synced when it is rotated by a flush and
  // when the store is closed. Acknowledged appends survive a process crash but
  // any amount of them can be lost on an OS crash or power failure.
  kNever,
  // After every append batch, before append() returns. Acknowledged appends
  // survive power failure, assuming the device honours flush requests.
  kEveryBatch,
  // Whenever at least WalOptions::sync_bytes have been written since the last
  // sync. Up to that many bytes of acknowledged appends can be lost on power
  // failure; none are lost on a process crash.
  kBatched,
};

struct WalOptions {
  // With the log disabled, appends live only in memory until flush(); a crash
  // loses everything since the last flush. Useful for bulk loads.
  bool enabled = true;
  SyncMode sync = SyncMode::kBatched;
  std::uint64_t sync_bytes = 4u << 20;  // used by SyncMode::kBatched
};

// Read-path switches. Both are on by default; they exist so the benchmarks can
// measure what each index structure contributes.
struct QueryTuning {
  // Binary search a small array of every 64th valid time before touching the
  // valid_time column.
  bool use_fence_index = true;
  // Find the newest visible revision with the knowledge-time min tree instead
  // of scanning backwards record by record.
  bool use_min_tree = true;
};

struct Options {
  bool create_if_missing = true;
  bool error_if_exists = false;

  // The memtable is flushed to a new segment once it holds this many entries.
  std::size_t memtable_max_records = std::size_t{1} << 20;

  WalOptions wal;

  // If false, pitstore never calls fsync or fdatasync on any file. Writes still
  // reach the kernel before append() returns, so data survives a process crash,
  // but not an OS crash or power loss. Intended for tests that simulate
  // process crashes thousands of times; leave it on for real data.
  bool fsync = true;

  // Verify the checksums of every column of every segment when opening the
  // store. Header, directory and index checksums are always verified.
  bool verify_checksums_on_open = true;

  // Automatic compaction after each flush: while the second newest segment
  // has fewer than growth_factor times the rows of the newest, merge the two.
  // Segment sizes then grow geometrically and the segment count stays
  // logarithmic in the data size. 0 disables automatic compaction.
  unsigned compaction_growth_factor = 4;

  QueryTuning tuning;

  // Called at named points inside flush and compaction (for example
  // "flush:after_segment_write"). Tests use it to capture the on-disk state a
  // crash at that point would leave behind. Must not call back into the store.
  std::function<void(std::string_view)> test_hook;
};

}  // namespace pitstore
