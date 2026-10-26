#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace pitstore {

static_assert(std::endian::native == std::endian::little,
              "pitstore's on-disk formats assume a little-endian host");

using SeriesId = std::uint32_t;

// Timestamps are signed 64-bit integers. pitstore never interprets them; the
// convention used throughout the project is nanoseconds since the Unix epoch.
using Timestamp = std::int64_t;

inline constexpr Timestamp kMinTime = std::numeric_limits<Timestamp>::min();
inline constexpr Timestamp kMaxTime = std::numeric_limits<Timestamp>::max();

// One bitemporal fact.
//   valid_time      when the observation applies (for example the end of the
//                   quarter an earnings figure describes)
//   knowledge_time  when this value became known (first release or a revision)
//
// A fact is identified by (series_id, valid_time, knowledge_time). Records with
// different knowledge times are revisions and are all kept forever. Appending a
// record whose identifying triple already exists replaces the earlier value
// (last write wins); that is a correction of the same fact, not a revision.
struct Record {
  SeriesId series_id = 0;
  Timestamp valid_time = 0;
  Timestamp knowledge_time = 0;
  double value = 0.0;
};

// A record returned by a point query. The series is implied by the query.
struct Point {
  Timestamp valid_time = 0;
  Timestamp knowledge_time = 0;
  double value = 0.0;
};

// Column-oriented result of range() and history().
struct RangeResult {
  std::vector<Timestamp> valid_time;
  std::vector<Timestamp> knowledge_time;
  std::vector<double> value;

  std::size_t size() const noexcept { return valid_time.size(); }
};

// Column-oriented result of asof_join() and as_of_batch(). Entry i answers
// query i. When nothing is visible for a query, found[i] is 0, value[i] is NaN
// and both timestamps are kMinTime.
struct JoinResult {
  std::vector<double> value;
  std::vector<Timestamp> valid_time;
  std::vector<Timestamp> knowledge_time;
  std::vector<std::uint8_t> found;

  std::size_t size() const noexcept { return found.size(); }
};

// a - b, clamped to [kMinTime, kMaxTime] instead of overflowing.
constexpr Timestamp saturating_sub(Timestamp a, Timestamp b) noexcept {
  Timestamp out = 0;
  if (__builtin_sub_overflow(a, b, &out)) return b > 0 ? kMinTime : kMaxTime;
  return out;
}

// a + b, clamped to [kMinTime, kMaxTime] instead of overflowing.
constexpr Timestamp saturating_add(Timestamp a, Timestamp b) noexcept {
  Timestamp out = 0;
  if (__builtin_add_overflow(a, b, &out)) return b > 0 ? kMaxTime : kMinTime;
  return out;
}

}  // namespace pitstore
