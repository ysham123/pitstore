#include <fcntl.h>

#include <cstring>
#include <fstream>
#include <random>

#include "file_util.hpp"
#include "harness.hpp"
#include "test_util.hpp"
#include "wal.hpp"

namespace {

using namespace pitstore;
namespace fs = std::filesystem;

struct Batch {
  std::uint64_t first_seq;
  std::vector<Record> records;
};

std::vector<Batch> random_batches(std::mt19937_64& rng, int count, std::uint64_t first_seq = 1) {
  std::vector<Batch> out;
  std::uint64_t seq = first_seq;
  for (int b = 0; b < count; ++b) {
    Batch batch{seq, {}};
    const int n = 1 + static_cast<int>(rng() % 7);
    for (int i = 0; i < n; ++i) {
      batch.records.push_back(Record{static_cast<SeriesId>(rng() % 5), static_cast<Timestamp>(rng()),
                                     static_cast<Timestamp>(rng()), std::bit_cast<double>(rng())});
    }
    seq += batch.records.size();
    out.push_back(std::move(batch));
  }
  return out;
}

// Writes batches to a new log and returns the end offset of each record.
std::vector<std::uint64_t> write_log(const fs::path& path, const std::vector<Batch>& batches) {
  WalWriter w = WalWriter::create(path, SyncMode::kNever, 0, false);
  std::vector<std::uint64_t> ends;
  for (const Batch& b : batches) {
    w.append(b.first_seq, b.records);
    ends.push_back(w.size());
  }
  w.close();
  return ends;
}

std::vector<Batch> replay_all(const fs::path& path, WalReplayResult* result,
                              std::optional<std::uint64_t> expected = std::uint64_t{1}) {
  std::vector<Batch> got;
  *result = replay_wal(path, expected, [&](std::uint64_t first, std::span<const Record> recs) {
    got.push_back(Batch{first, std::vector<Record>(recs.begin(), recs.end())});
  });
  return got;
}

bool same_batches(const std::vector<Batch>& a, const std::vector<Batch>& b, std::size_t n) {
  if (a.size() != n || b.size() < n) return false;
  for (std::size_t i = 0; i < n; ++i) {
    if (a[i].first_seq != b[i].first_seq || a[i].records.size() != b[i].records.size()) return false;
    for (std::size_t j = 0; j < a[i].records.size(); ++j) {
      const Record& x = a[i].records[j];
      const Record& y = b[i].records[j];
      if (x.series_id != y.series_id || x.valid_time != y.valid_time || x.knowledge_time != y.knowledge_time ||
          !pt::same_bits(x.value, y.value)) {
        return false;
      }
    }
  }
  return true;
}

void write_bytes(const fs::path& path, const std::vector<std::byte>& bytes) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

}  // namespace

TEST_CASE(wal_round_trip) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed());
  const auto batches = random_batches(rng, 200);
  const fs::path log = dir.path() / "test.log";
  write_log(log, batches);
  WalReplayResult res;
  const auto got = replay_all(log, &res);
  CHECK(res.clean());
  CHECK_EQ(res.batches, batches.size());
  CHECK_EQ(res.valid_bytes, res.file_bytes);
  CHECK(same_batches(got, batches, batches.size()));
  CHECK_EQ(res.next_seq, batches.back().first_seq + batches.back().records.size());
}

TEST_CASE(wal_empty_log_is_clean) {
  pt::TempDir dir;
  const fs::path log = dir.path() / "empty.log";
  write_log(log, {});
  WalReplayResult res;
  const auto got = replay_all(log, &res);
  CHECK(res.clean());
  CHECK(got.empty());
  CHECK_EQ(res.valid_bytes, kWalFileHeaderSize);
}

// Truncating the log at any byte offset must yield exactly the records that
// end at or before the cut, and never crash.
TEST_CASE(wal_truncation_at_every_offset) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed() + 2);
  const auto batches = random_batches(rng, 6);
  const fs::path log = dir.path() / "full.log";
  const auto ends = write_log(log, batches);
  const std::vector<std::byte> bytes = detail::read_file(log);
  CHECK_EQ(bytes.size(), ends.back());
  const fs::path cut = dir.path() / "cut.log";
  for (std::size_t len = 0; len <= bytes.size(); ++len) {
    write_bytes(cut, std::vector<std::byte>(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(len)));
    WalReplayResult res;
    const auto got = replay_all(cut, &res);
    std::size_t complete = 0;
    while (complete < ends.size() && ends[complete] <= len) ++complete;
    CHECK(same_batches(got, batches, complete));
    const bool on_boundary = len == kWalFileHeaderSize || (complete > 0 && ends[complete - 1] == len);
    CHECK_EQ(res.clean(), on_boundary);
    if (len < kWalFileHeaderSize) {
      CHECK(res.stop == WalStop::kTornHeader);
    } else {
      CHECK_EQ(res.valid_bytes, complete == 0 ? kWalFileHeaderSize : ends[complete - 1]);
    }
  }
}

// Flipping any single bit of a record must stop replay right before it.
TEST_CASE(wal_detects_every_bit_flip_in_a_record) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed() + 3);
  const auto batches = random_batches(rng, 3);
  const fs::path log = dir.path() / "full.log";
  const auto ends = write_log(log, batches);
  const std::vector<std::byte> bytes = detail::read_file(log);
  const fs::path bad = dir.path() / "bad.log";
  const std::uint64_t start = ends[0];
  const std::uint64_t end = ends[1];
  for (std::uint64_t off = start; off < end; ++off) {
    for (int bit = 0; bit < 8; ++bit) {
      std::vector<std::byte> copy = bytes;
      copy[off] ^= std::byte{static_cast<unsigned char>(1u << bit)};
      write_bytes(bad, copy);
      WalReplayResult res;
      const auto got = replay_all(bad, &res);
      CHECK(!res.clean());
      CHECK(same_batches(got, batches, 1));
      CHECK_EQ(res.valid_bytes, start);
    }
  }
}

TEST_CASE(wal_garbage_and_zero_tails) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed() + 4);
  const auto batches = random_batches(rng, 10);
  const fs::path log = dir.path() / "full.log";
  const auto ends = write_log(log, batches);
  const std::vector<std::byte> bytes = detail::read_file(log);
  const fs::path bad = dir.path() / "bad.log";
  for (int trial = 0; trial < 200; ++trial) {
    std::vector<std::byte> copy = bytes;
    const std::size_t extra = 1 + rng() % 300;
    const bool zeros = trial % 2 == 0;
    for (std::size_t i = 0; i < extra; ++i) copy.push_back(zeros ? std::byte{0} : std::byte{static_cast<unsigned char>(rng())});
    write_bytes(bad, copy);
    WalReplayResult res;
    const auto got = replay_all(bad, &res);
    CHECK(!res.clean());
    CHECK(same_batches(got, batches, batches.size()));
    CHECK_EQ(res.valid_bytes, ends.back());
  }
}

TEST_CASE(wal_bad_file_header) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed() + 5);
  const fs::path log = dir.path() / "full.log";
  write_log(log, random_batches(rng, 2));
  std::vector<std::byte> bytes = detail::read_file(log);
  for (std::size_t off = 0; off < kWalFileHeaderSize; ++off) {
    std::vector<std::byte> copy = bytes;
    copy[off] ^= std::byte{0x40};
    write_bytes(log, copy);
    WalReplayResult res;
    const auto got = replay_all(log, &res);
    CHECK(res.stop == WalStop::kBadFileHeader);
    CHECK(got.empty());
    CHECK_EQ(res.valid_bytes, 0u);
  }
}

TEST_CASE(wal_sequence_gap_stops_replay) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed() + 6);
  auto batches = random_batches(rng, 3);
  batches[2].first_seq += 5;  // a gap before the third batch
  const fs::path log = dir.path() / "gap.log";
  const auto ends = write_log(log, batches);
  WalReplayResult res;
  const auto got = replay_all(log, &res);
  CHECK(res.stop == WalStop::kSequenceGap);
  CHECK(same_batches(got, batches, 2));
  CHECK_EQ(res.valid_bytes, ends[1]);
  // Without an expected first sequence, continuity inside the file is still enforced.
  const auto unpinned = replay_all(log, &res, std::nullopt);
  CHECK(res.stop == WalStop::kSequenceGap);
  CHECK_EQ(unpinned.size(), 2u);
  // A log that does not start where the caller expects yields nothing.
  const auto wrong_start = replay_all(log, &res, std::uint64_t{2});
  CHECK(res.stop == WalStop::kSequenceGap);
  CHECK(wrong_start.empty());
  CHECK_EQ(res.valid_bytes, kWalFileHeaderSize);
}

TEST_CASE(wal_rejects_impossible_lengths) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed() + 7);
  const fs::path log = dir.path() / "len.log";
  const auto ends = write_log(log, random_batches(rng, 2));
  const std::vector<std::byte> bytes = detail::read_file(log);
  for (const std::uint32_t len : {0u, 1u, 15u, 16u, 17u, 43u, 0x7fffffffu, 0xffffffffu}) {
    std::vector<std::byte> copy = bytes;
    std::memcpy(copy.data() + ends[0], &len, 4);
    write_bytes(log, copy);
    WalReplayResult res;
    const auto got = replay_all(log, &res);
    CHECK(!res.clean());
    CHECK_EQ(got.size(), 1u);
    CHECK_EQ(res.valid_bytes, ends[0]);
  }
}
