#include <algorithm>
#include <cstring>
#include <fstream>
#include <random>
#include <set>

#include "file_util.hpp"
#include "harness.hpp"
#include "segment.hpp"
#include "test_util.hpp"

namespace {

using namespace pitstore;
namespace fs = std::filesystem;

Columns random_columns(std::mt19937_64& rng, std::size_t n, int series) {
  std::set<std::tuple<SeriesId, Timestamp, Timestamp>> keys;
  while (keys.size() < n) {
    const auto s = static_cast<SeriesId>(rng() % static_cast<std::uint64_t>(series));
    const auto vt = static_cast<Timestamp>(rng() % 500);
    const auto kt = vt + static_cast<Timestamp>(rng() % 50);
    keys.emplace(s * 3 + 1, vt, kt);  // sparse series ids
  }
  Columns c;
  for (const auto& [s, vt, kt] : keys) c.push_back(s, vt, kt, static_cast<double>(rng() % 100000) / 7.0);
  return c;
}

std::optional<Point> brute_as_of(const Columns& c, SeriesId s, Timestamp t, Timestamp k) {
  std::optional<Point> best;
  for (std::size_t i = 0; i < c.size(); ++i) {
    if (c.series[i] != s || c.vt[i] > t || c.kt[i] > k) continue;
    if (!best || std::pair(c.vt[i], c.kt[i]) > std::pair(best->valid_time, best->knowledge_time)) {
      best = Point{c.vt[i], c.kt[i], c.value[i]};
    }
  }
  return best;
}

void write_bytes(const fs::path& path, const std::vector<std::byte>& bytes) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

}  // namespace

TEST_CASE(segment_round_trip) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed());
  for (const std::size_t n : {1u, 2u, 63u, 64u, 65u, 1000u, 20000u}) {
    const Columns c = random_columns(rng, n, 7);
    const fs::path p = dir.path() / ("seg" + std::to_string(n));
    const std::uint64_t size = Segment::write(p, c, true);
    CHECK_EQ(size, fs::file_size(p));
    const auto seg = Segment::open(p, 42, true);
    CHECK_EQ(seg->number(), 42u);
    CHECK_EQ(seg->row_count(), n);
    CHECK(std::equal(c.series.begin(), c.series.end(), seg->series_column().begin()));
    CHECK(std::equal(c.vt.begin(), c.vt.end(), seg->valid_time_column().begin()));
    CHECK(std::equal(c.kt.begin(), c.kt.end(), seg->knowledge_time_column().begin()));
    CHECK(std::equal(c.value.begin(), c.value.end(), seg->value_column().begin(),
                     [](double a, double b) { return pt::same_bits(a, b); }));
    seg->validate();
    std::set<SeriesId> distinct(c.series.begin(), c.series.end());
    CHECK_EQ(seg->directory().size(), distinct.size());
    for (const SeriesId s : distinct) {
      const SegmentDirEntry* e = seg->find_series(s);
      CHECK(e != nullptr);
      CHECK_EQ(e->series_id, s);
      CHECK_EQ(seg->valid_time_column()[e->begin], e->min_vt);
      CHECK_EQ(seg->valid_time_column()[e->end - 1], e->max_vt);
    }
    CHECK(seg->find_series(0) == nullptr);  // ids are 3s+1, never 0
    CHECK(!fs::exists(dir.path() / ("seg" + std::to_string(n) + ".tmp")));
  }
}

TEST_CASE(segment_rejects_bad_input) {
  pt::TempDir dir;
  Columns empty;
  CHECK_THROWS_CODE(Segment::write(dir.path() / "a", empty, false), ErrorCode::kInvalidArgument);
  Columns unsorted;
  unsorted.push_back(1, 10, 10, 1.0);
  unsorted.push_back(1, 5, 5, 1.0);
  CHECK_THROWS_CODE(Segment::write(dir.path() / "b", unsorted, false), ErrorCode::kInvalidArgument);
  Columns dup;
  dup.push_back(1, 10, 10, 1.0);
  dup.push_back(1, 10, 10, 2.0);
  CHECK_THROWS_CODE(Segment::write(dir.path() / "c", dup, false), ErrorCode::kInvalidArgument);
}

TEST_CASE(segment_queries_match_brute_force) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed() + 1);
  const Columns c = random_columns(rng, 5000, 5);
  const fs::path p = dir.path() / "seg";
  Segment::write(p, c, false);
  const auto seg = Segment::open(p, 1, true);
  const QueryTuning tunings[] = {{true, true}, {false, true}, {true, false}, {false, false}};
  for (int q = 0; q < 20000; ++q) {
    const auto s = static_cast<SeriesId>((rng() % 6) * 3 + 1);
    const auto t = static_cast<Timestamp>(rng() % 560) - 30;
    const auto k = static_cast<Timestamp>(rng() % 600) - 30;
    const auto expected = brute_as_of(c, s, t, k);
    for (const QueryTuning& tune : tunings) CHECK(pt::same_point(seg->as_of(s, t, k, tune), expected));
  }
}

// Any flipped byte inside the header or a section must be reported as
// corruption when checksums are verified, never crash.
TEST_CASE(segment_detects_corruption) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed() + 2);
  const Columns c = random_columns(rng, 700, 4);
  const fs::path p = dir.path() / "seg";
  Segment::write(p, c, false);
  const std::vector<std::byte> good = detail::read_file(p);
  // Offsets that belong to the header or to a section (padding is unchecked).
  std::vector<std::size_t> offsets;
  for (std::size_t i = 0; i < kSegmentHeaderSize; ++i) offsets.push_back(i);
  // Section bounds are read back from the descriptor table in the header.
  for (std::size_t s = 0; s < 7; ++s) {
    std::uint64_t off = 0;
    std::uint64_t len = 0;
    std::memcpy(&off, good.data() + 48 + s * 24, 8);
    std::memcpy(&len, good.data() + 48 + s * 24 + 8, 8);
    for (int i = 0; i < 40 && len > 0; ++i) offsets.push_back(static_cast<std::size_t>(off + rng() % len));
    if (len > 0) {
      offsets.push_back(static_cast<std::size_t>(off));
      offsets.push_back(static_cast<std::size_t>(off + len - 1));
    }
  }
  const fs::path bad = dir.path() / "bad";
  for (const std::size_t off : offsets) {
    std::vector<std::byte> copy = good;
    copy[off] ^= std::byte{0x01};
    write_bytes(bad, copy);
    CHECK_THROWS_CODE(Segment::open(bad, 1, true), ErrorCode::kCorruption);
  }
}

TEST_CASE(segment_truncated_file_is_corruption) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed() + 3);
  const Columns c = random_columns(rng, 300, 3);
  const fs::path p = dir.path() / "seg";
  Segment::write(p, c, false);
  const std::vector<std::byte> good = detail::read_file(p);
  const fs::path bad = dir.path() / "bad";
  for (std::size_t len = 1; len < good.size(); len += 1 + good.size() / 97) {
    write_bytes(bad, std::vector<std::byte>(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(len)));
    CHECK_THROWS_CODE(Segment::open(bad, 1, false), ErrorCode::kCorruption);
  }
  write_bytes(bad, {});
  CHECK_THROWS_CODE(Segment::open(bad, 1, false), ErrorCode::kCorruption);
}
