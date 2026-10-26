#pragma once

// Immutable on-disk segment.
//
// Records are sorted by (series_id, valid_time, knowledge_time) with unique
// keys and stored column by column so a query touches only the columns it
// needs. The file is memory mapped read-only; queries read the mapping
// directly with no deserialization.
//
// File layout (little endian). Every section starts on a 64-byte boundary;
// padding bytes are zero.
//
//   header, 256 bytes
//     [0, 8)      magic "PITSEG01"
//     [8, 12)     u32 format version (1)
//     [12, 16)    u32 header size (256)
//     [16, 24)    u64 row count n
//     [24, 32)    u64 series count
//     [32, 36)    u32 fence stride (64)
//     [36, 40)    u32 min tree fanout (16)
//     [40, 48)    u64 file size
//     [48, 216)   7 section descriptors of 24 bytes:
//                   u64 offset, u64 length, u32 CRC32C of the section, u32 0
//     [216, 252)  reserved, zero
//     [252, 256)  u32 CRC32C of bytes [0, 252)
//   sections, in this order
//     series_id       u32[n]
//     valid_time      i64[n]
//     knowledge_time  i64[n]
//     value           f64[n]
//     directory       one 40-byte entry per series, sorted by series_id:
//                       u32 series_id, u32 0, u64 begin row, u64 end row,
//                       i64 min valid_time, i64 max valid_time
//     fence           i64[ceil(n / 64)], every 64th valid_time
//     min tree        upper levels of the knowledge_time min tree, fanout 16
//
// The series_id column is redundant with the directory; it is kept so a full
// scan or an external tool can read the four columns without the index.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>

#include "columns.hpp"
#include "file_util.hpp"
#include "pitstore/options.hpp"
#include "pitstore/types.hpp"
#include "run_view.hpp"

namespace pitstore {

struct SegmentDirEntry {
  SeriesId series_id;
  std::uint32_t reserved;
  std::uint64_t begin;
  std::uint64_t end;
  Timestamp min_vt;
  Timestamp max_vt;
};
static_assert(sizeof(SegmentDirEntry) == 40);

inline constexpr std::size_t kSegmentHeaderSize = 256;
inline constexpr std::uint32_t kSegmentFormatVersion = 1;

class Segment {
 public:
  struct PrivateTag {};

  // Writes `cols` (sorted, unique keys, non-empty) to `path` atomically:
  // temporary file, fsync, rename, directory fsync. Returns the file size.
  static std::uint64_t write(const std::filesystem::path& path, const Columns& cols, bool durable);

  // Maps and validates a segment file. Throws ErrorCode::kCorruption when the
  // header, directory or index fail validation, and also when column
  // checksums fail if verify_columns is set.
  static std::shared_ptr<const Segment> open(const std::filesystem::path& path,
                                             std::uint64_t number, bool verify_columns);

  Segment(PrivateTag, detail::MappedFile map, std::uint64_t number);

  std::uint64_t number() const noexcept { return number_; }
  std::uint64_t row_count() const noexcept { return rows_; }
  std::uint64_t file_size() const noexcept { return map_.size(); }

  std::span<const SeriesId> series_column() const noexcept { return series_; }
  std::span<const Timestamp> valid_time_column() const noexcept { return vt_; }
  std::span<const Timestamp> knowledge_time_column() const noexcept { return kt_; }
  std::span<const double> value_column() const noexcept { return value_; }
  std::span<const SegmentDirEntry> directory() const noexcept { return dir_; }

  const SegmentDirEntry* find_series(SeriesId series) const noexcept;
  RunView run(const SegmentDirEntry& entry, const QueryTuning& tuning) const noexcept;
  std::optional<Point> as_of(SeriesId series, Timestamp t, Timestamp k,
                             const QueryTuning& tuning) const;

  // Full structural check (sort order, key uniqueness, directory agreement
  // with the series column). O(n); used by tests.
  void validate() const;

 private:
  void parse_and_verify(const std::filesystem::path& path, bool verify_columns);

  detail::MappedFile map_;
  std::uint64_t number_ = 0;
  std::uint64_t rows_ = 0;
  std::span<const SeriesId> series_;
  std::span<const Timestamp> vt_;
  std::span<const Timestamp> kt_;
  std::span<const double> value_;
  std::span<const SegmentDirEntry> dir_;
  std::span<const Timestamp> fence_;
  std::span<const Timestamp> tree_upper_;
  MinTreeView tree_;
};

}  // namespace pitstore
