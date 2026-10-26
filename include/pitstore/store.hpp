#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "pitstore/error.hpp"
#include "pitstore/options.hpp"
#include "pitstore/types.hpp"

namespace pitstore {

namespace detail {
struct Version;
}

// Largest batch accepted by Store::append (one WAL record).
inline constexpr std::size_t kMaxBatchRecords = std::size_t{1} << 22;

// A consistent, immutable read view of the store.
//
// A snapshot contains every batch committed before it was taken and nothing
// committed afterwards, no matter how many appends, flushes or compactions
// happen while it is alive. Snapshots are cheap to take (one shared_ptr copy
// under a mutex), may be copied, and may be used from any number of threads at
// once. Holding one keeps the memtables and segment files it references alive.
//
// Query semantics, with visible(K) = records whose knowledge_time <= K:
//
//   as_of(s, T, K)    The record of series s with the greatest valid_time <= T
//                     among visible(K); for that valid_time, the revision with
//                     the greatest knowledge_time <= K. This is "what did we
//                     know at time K about s as of valid time T".
//   latest(s, T)      as_of(s, T, kMaxTime): the fully revised view that ignores
//                     when values became known. Using it in a backtest leaks
//                     future information; it exists for comparison.
//   range(s, T0, T1, K)
//                     For every valid_time in [T0, T1] that has a record in
//                     visible(K), the newest revision known at K. Sorted by
//                     valid_time.
//   history(s, T0, T1, K)
//                     Every revision with valid_time in [T0, T1] and
//                     knowledge_time <= K, sorted by (valid_time, knowledge_time).
//   as_of_batch(s, T[], K[])
//                     Entry i is as_of(s, T[i], K[i]).
//   asof_join(s, q[], lag)
//                     Entry i is as_of(s, q[i], q[i] - lag) (the subtraction
//                     saturates). For a backtest that decides at time q[i], it
//                     returns the latest observation with valid_time <= q[i]
//                     whose value had been published at least `lag` before
//                     q[i]. lag = 0 means "anything known by the decision time".
//                     Sorted query times take a faster path (galloping search),
//                     but any order is accepted.
class Snapshot {
 public:
  Snapshot() = default;

  std::optional<Point> as_of(SeriesId series, Timestamp valid_time, Timestamp knowledge_time) const;
  std::optional<Point> latest(SeriesId series, Timestamp valid_time) const;
  RangeResult range(SeriesId series, Timestamp valid_from, Timestamp valid_to,
                    Timestamp knowledge_time) const;
  RangeResult history(SeriesId series, Timestamp valid_from, Timestamp valid_to,
                      Timestamp knowledge_time = kMaxTime) const;
  JoinResult as_of_batch(SeriesId series, std::span<const Timestamp> valid_times,
                         std::span<const Timestamp> knowledge_times) const;
  JoinResult asof_join(SeriesId series, std::span<const Timestamp> query_times,
                       Timestamp knowledge_lag) const;

  // Sequence number of the newest record visible in this snapshot.
  std::uint64_t sequence() const noexcept { return seq_; }

 private:
  friend class Store;
  Snapshot(std::shared_ptr<const detail::Version> version, std::uint64_t seq, QueryTuning tuning);

  const detail::Version& version() const;

  std::shared_ptr<const detail::Version> version_;
  std::uint64_t seq_ = 0;
  QueryTuning tuning_;
};

struct SegmentInfo {
  std::uint64_t number = 0;
  std::uint64_t rows = 0;
  std::uint64_t file_bytes = 0;
};

struct Stats {
  std::uint64_t last_sequence = 0;
  std::size_t memtable_entries = 0;
  std::size_t memtable_bytes = 0;
  std::vector<SegmentInfo> segments;  // oldest first
  std::uint64_t rows_appended = 0;
  std::uint64_t wal_bytes_written = 0;
  std::uint64_t wal_syncs = 0;
  std::uint64_t flushes = 0;
  std::uint64_t compactions = 0;
  std::uint64_t flush_bytes_written = 0;       // segment bytes written by flushes
  std::uint64_t compaction_bytes_written = 0;  // segment bytes written by compactions
  double flush_seconds = 0;
  double compaction_seconds = 0;
};

// What Store::open found and did while recovering.
struct RecoveryReport {
  std::uint64_t segments_opened = 0;
  std::uint64_t wal_files_replayed = 0;
  std::uint64_t batches_replayed = 0;
  std::uint64_t records_replayed = 0;
  // True when replay stopped at a torn or corrupt WAL record instead of at the
  // clean end of the last log file.
  bool wal_tail_discarded = false;
  std::string stop_reason;  // empty when replay ended cleanly
  std::string stop_file;
  std::uint64_t discarded_bytes = 0;     // bytes after the last valid record
  std::uint64_t quarantined_wal_files = 0;  // later logs renamed to *.corrupt
  std::uint64_t debris_files_removed = 0;   // orphan segments, temp files, old logs
  double seconds = 0;
};

// A bitemporal time-series store in one directory.
//
// Concurrency model: any number of threads may read (snapshot(), the query
// methods, stats()) while one thread writes. Writer methods (append, flush,
// compact, sync, close) are serialized by an internal mutex, so calling them
// from several threads is safe but not parallel. Reads never block on writes;
// they take a mutex only to copy the current version pointer. Flush and
// compaction run synchronously on the calling writer thread.
//
// Durability: append() writes the batch to the write-ahead log (length
// prefixed, CRC32C protected) before it is acknowledged; fsync behaviour is set
// by Options::wal.sync. Open replays the log, stopping cleanly at the first
// torn or corrupt record.
class Store {
 public:
  static Store open(const std::filesystem::path& directory, Options options = {});

  Store(Store&&) noexcept;
  Store& operator=(Store&&) noexcept;
  Store(const Store&) = delete;
  Store& operator=(const Store&) = delete;
  ~Store();  // calls close(); errors are swallowed, call close() to see them

  // Appends a batch atomically: readers see all of it or none of it.
  void append(std::span<const Record> batch);
  void append(const Record& record) { append(std::span<const Record>(&record, 1)); }

  // Forces the write-ahead log to stable storage (no-op if fsync is off).
  void sync();
  // Writes the memtable to a new immutable segment (no-op if empty).
  void flush();
  // Merges every on-disk segment into one. Does not include the memtable; call
  // flush() first to compact everything. All revisions are preserved.
  void compact();
  // Syncs the log and releases the directory lock. Further calls throw
  // kClosed. Snapshots taken earlier remain valid.
  void close();

  Snapshot snapshot() const;

  // Convenience wrappers; each takes a fresh snapshot.
  std::optional<Point> as_of(SeriesId series, Timestamp valid_time, Timestamp knowledge_time) const;
  std::optional<Point> latest(SeriesId series, Timestamp valid_time) const;
  RangeResult range(SeriesId series, Timestamp valid_from, Timestamp valid_to,
                    Timestamp knowledge_time) const;
  RangeResult history(SeriesId series, Timestamp valid_from, Timestamp valid_to,
                      Timestamp knowledge_time = kMaxTime) const;
  JoinResult as_of_batch(SeriesId series, std::span<const Timestamp> valid_times,
                         std::span<const Timestamp> knowledge_times) const;
  JoinResult asof_join(SeriesId series, std::span<const Timestamp> query_times,
                       Timestamp knowledge_lag) const;

  Stats stats() const;
  RecoveryReport recovery_report() const;
  const std::filesystem::path& directory() const;

  // Path and size of the write-ahead log currently being appended to. Used by
  // crash tests; the path is empty when the log is disabled.
  std::filesystem::path current_wal_path() const;
  std::uint64_t current_wal_size() const;

 private:
  struct Impl;
  explicit Store(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace pitstore
