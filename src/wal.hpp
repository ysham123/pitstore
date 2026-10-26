#pragma once

// Write-ahead log.
//
// File layout (all integers little endian):
//
//   file header, 16 bytes
//     [0, 8)    magic "PITWAL01"
//     [8, 12)   u32 format version (1)
//     [12, 16)  u32 masked CRC32C of bytes [0, 12)
//
//   then zero or more records, one per append batch
//     [0, 4)    u32 payload length L
//     [4, 8)    u32 masked CRC32C over the 4 length bytes followed by the payload
//     [8, 8+L)  payload
//                 u64 first sequence number of the batch
//                 u32 record count n (n >= 1)
//                 u32 reserved, must be 0
//                 n x 28 bytes: u32 series_id, i64 valid_time,
//                               i64 knowledge_time, f64 value
//
// A record is written with a single write() call before the batch is
// acknowledged. Replay accepts records in order and stops at the first one
// that is incomplete, fails its checksum, has an impossible length or payload,
// or does not continue the sequence numbering. Everything before that point is
// returned; nothing after it is.

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "file_util.hpp"
#include "pitstore/options.hpp"
#include "pitstore/types.hpp"

namespace pitstore {

inline constexpr std::size_t kWalFileHeaderSize = 16;
inline constexpr std::size_t kWalRecordHeaderSize = 8;
inline constexpr std::size_t kWalBatchHeaderSize = 16;
inline constexpr std::size_t kWalEntryBytes = 28;
inline constexpr std::uint32_t kWalFormatVersion = 1;
// Upper bound on a payload, enforced on write and on replay so a corrupt
// length field cannot trigger a huge allocation or read.
inline constexpr std::uint64_t kWalMaxPayload =
    kWalBatchHeaderSize + kWalEntryBytes * (std::uint64_t{1} << 22);

std::array<std::byte, kWalFileHeaderSize> encode_wal_file_header();

// Appends one encoded WAL record for the batch to `out`.
void encode_wal_record(std::uint64_t first_seq, std::span<const Record> batch,
                       std::vector<std::byte>& out);

class WalWriter {
 public:
  // Creates a new log file (fails if it exists), writes the header and, if
  // durable, syncs the file and its directory.
  static WalWriter create(const std::filesystem::path& path, SyncMode mode,
                          std::uint64_t sync_bytes, bool durable);

  WalWriter(WalWriter&&) noexcept = default;
  WalWriter& operator=(WalWriter&&) noexcept = default;

  void append(std::uint64_t first_seq, std::span<const Record> batch);
  void sync();
  // Syncs (if durable) and closes the file.
  void close();

  const std::filesystem::path& path() const noexcept { return path_; }
  std::uint64_t size() const noexcept { return size_; }
  std::uint64_t bytes_appended() const noexcept { return appended_; }
  std::uint64_t syncs() const noexcept { return syncs_; }

 private:
  WalWriter(std::filesystem::path path, detail::FileHandle file, SyncMode mode,
            std::uint64_t sync_bytes, bool durable, std::uint64_t size);

  std::filesystem::path path_;
  detail::FileHandle file_;
  SyncMode mode_;
  std::uint64_t sync_bytes_;
  bool durable_;
  std::uint64_t size_ = 0;
  std::uint64_t appended_ = 0;
  std::uint64_t unsynced_ = 0;
  std::uint64_t syncs_ = 0;
  std::vector<std::byte> buffer_;
};

enum class WalStop {
  kCleanEnd,          // reached the end of the file on a record boundary
  kTornHeader,        // file shorter than its header
  kBadFileHeader,     // wrong magic, version or header checksum
  kTruncatedRecord,   // the last record is incomplete
  kBadLength,         // length field is impossible
  kChecksumMismatch,  // stored CRC does not match the bytes
  kBadPayload,        // checksum matched but the payload is malformed
  kSequenceGap,       // first sequence number does not continue the log
};

const char* to_string(WalStop stop) noexcept;

struct WalReplayResult {
  std::uint64_t batches = 0;
  std::uint64_t records = 0;
  std::uint64_t valid_bytes = 0;  // length of the accepted prefix, header included
  std::uint64_t file_bytes = 0;
  std::uint64_t next_seq = 0;     // sequence number expected after the last accepted batch
  WalStop stop = WalStop::kCleanEnd;

  bool clean() const noexcept { return stop == WalStop::kCleanEnd; }
};

using WalBatchFn = std::function<void(std::uint64_t first_seq, std::span<const Record> batch)>;

// Replays a log file, calling fn for each valid batch in order. Each batch
// must start at the sequence number following the previous batch; if
// expected_first_seq is set, the first batch must start there too. Never
// throws on bad file contents; throws only when the file cannot be read.
WalReplayResult replay_wal(const std::filesystem::path& path,
                           std::optional<std::uint64_t> expected_first_seq, const WalBatchFn& fn);

}  // namespace pitstore
