#include <algorithm>
#include <random>

#include "harness.hpp"
#include "memtable.hpp"
#include "test_util.hpp"

namespace {

using namespace pitstore;

struct Entry {
  Record r;
  std::uint64_t seq;
};

std::optional<Point> brute(const std::vector<Entry>& es, SeriesId s, Timestamp t, Timestamp k, std::uint64_t snap) {
  const Entry* best = nullptr;
  for (const Entry& e : es) {
    if (e.r.series_id != s || e.r.valid_time > t || e.r.knowledge_time > k || e.seq > snap) continue;
    if (best == nullptr || std::tuple(e.r.valid_time, e.r.knowledge_time, e.seq) >
                               std::tuple(best->r.valid_time, best->r.knowledge_time, best->seq)) {
      best = &e;
    }
  }
  if (best == nullptr) return std::nullopt;
  return Point{best->r.valid_time, best->r.knowledge_time, best->r.value};
}

}  // namespace

TEST_CASE(memtable_as_of_matches_brute_force_at_every_snapshot) {
  std::mt19937_64 rng(pt::base_seed());
  MemTable mem;
  std::vector<Entry> entries;
  // Insert in shuffled sequence order to prove visibility depends on the
  // sequence number, not on insertion order.
  std::vector<std::uint64_t> seqs(3000);
  for (std::size_t i = 0; i < seqs.size(); ++i) seqs[i] = i + 1;
  std::shuffle(seqs.begin(), seqs.end(), rng);
  for (const std::uint64_t seq : seqs) {
    Record r{static_cast<SeriesId>(rng() % 4), static_cast<Timestamp>(rng() % 100), 0, static_cast<double>(seq)};
    r.knowledge_time = r.valid_time + static_cast<Timestamp>(rng() % 20) - 5;
    mem.insert(r, seq);
    entries.push_back({r, seq});
  }
  CHECK_EQ(mem.entry_count(), entries.size());
  for (int q = 0; q < 20000; ++q) {
    const auto s = static_cast<SeriesId>(rng() % 5);
    const auto t = static_cast<Timestamp>(rng() % 120) - 10;
    const auto k = static_cast<Timestamp>(rng() % 140) - 20;
    const std::uint64_t snap = rng() % 3200;
    CHECK(pt::same_point(mem.as_of(s, t, k, snap), brute(entries, s, t, k, snap)));
  }
}

TEST_CASE(memtable_collect_and_materialize_deduplicate) {
  MemTable mem;
  mem.insert(Record{1, 10, 20, 1.0}, 1);
  mem.insert(Record{1, 10, 20, 2.0}, 2);  // same fact rewritten
  mem.insert(Record{1, 10, 25, 3.0}, 3);
  mem.insert(Record{1, 11, 21, 4.0}, 4);
  mem.insert(Record{2, 10, 20, 5.0}, 5);
  mem.insert(Record{1, 10, 20, 6.0}, 6);  // rewritten again, newest

  SeriesRun run;
  mem.collect(1, kMinTime, kMaxTime, 5, run);
  CHECK_EQ(run.size(), 3u);
  CHECK_EQ(run.value[0], 2.0);  // seq 6 is not visible at snapshot 5
  CHECK_EQ(run.value[1], 3.0);
  CHECK_EQ(run.value[2], 4.0);

  SeriesRun all;
  mem.collect(1, kMinTime, kMaxTime, 100, all);
  CHECK_EQ(all.value[0], 6.0);

  SeriesRun window;
  mem.collect(1, 11, 11, 100, window);
  CHECK_EQ(window.size(), 1u);
  CHECK_EQ(window.vt[0], 11);

  const Columns c = mem.materialize();
  CHECK_EQ(c.size(), 4u);
  CHECK_EQ(c.value[0], 6.0);
  CHECK_EQ(c.series[3], 2u);
  for (std::size_t i = 1; i < c.size(); ++i) CHECK(c.key(i - 1) < c.key(i));
}

TEST_CASE(memtable_extreme_keys) {
  MemTable mem;
  mem.insert(Record{0, kMinTime, kMinTime, 1.0}, 1);
  mem.insert(Record{0, kMaxTime, kMaxTime, 2.0}, 2);
  mem.insert(Record{0xFFFFFFFFu, kMaxTime, kMaxTime, 3.0}, 3);
  CHECK(pt::same_point(mem.as_of(0, kMinTime, kMinTime, 10), Point{kMinTime, kMinTime, 1.0}));
  CHECK(pt::same_point(mem.as_of(0, kMaxTime, kMaxTime - 1, 10), Point{kMinTime, kMinTime, 1.0}));
  CHECK(pt::same_point(mem.as_of(0, kMaxTime, kMaxTime, 10), Point{kMaxTime, kMaxTime, 2.0}));
  CHECK(pt::same_point(mem.as_of(0xFFFFFFFFu, kMaxTime, kMaxTime, 10), Point{kMaxTime, kMaxTime, 3.0}));
  CHECK(!mem.as_of(1, kMaxTime, kMaxTime, 10).has_value());
}

// Sorted batch insertion with a search finger must produce exactly the same
// visible state as one-by-one insertion, including duplicates inside a batch.
TEST_CASE(memtable_insert_batch_matches_single_inserts) {
  std::mt19937_64 rng(pt::base_seed() + 1);
  MemTable batched;
  MemTable single;
  std::vector<Entry> entries;
  std::uint64_t seq = 1;
  for (int b = 0; b < 300; ++b) {
    std::vector<Record> batch(1 + rng() % 40);
    for (auto& r : batch) {
      r.series_id = static_cast<SeriesId>(rng() % 6);
      r.valid_time = static_cast<Timestamp>(rng() % 200);
      r.knowledge_time = r.valid_time + static_cast<Timestamp>(rng() % 10);
      r.value = static_cast<double>(rng() % 1000);
    }
    if (b % 5 == 0 && batch.size() > 1) batch[1] = Record{batch[0].series_id, batch[0].valid_time,
                                                         batch[0].knowledge_time, -1.0};  // duplicate key
    if (b % 7 == 0) std::sort(batch.begin(), batch.end(), [](const Record& x, const Record& y) {
      return std::tie(x.series_id, x.valid_time, x.knowledge_time) < std::tie(y.series_id, y.valid_time, y.knowledge_time);
    });
    batched.insert_batch(batch, seq);
    for (std::size_t i = 0; i < batch.size(); ++i) {
      single.insert(batch[i], seq + i);
      entries.push_back({batch[i], seq + i});
    }
    seq += batch.size();
  }
  CHECK_EQ(batched.entry_count(), entries.size());
  const Columns a = batched.materialize();
  const Columns c = single.materialize();
  CHECK(a.series == c.series && a.vt == c.vt && a.kt == c.kt && a.value == c.value);
  for (int q = 0; q < 20000; ++q) {
    const auto s = static_cast<SeriesId>(rng() % 7);
    const auto t = static_cast<Timestamp>(rng() % 220) - 10;
    const auto k = static_cast<Timestamp>(rng() % 230) - 10;
    const std::uint64_t snap = rng() % (seq + 5);
    CHECK(pt::same_point(batched.as_of(s, t, k, snap), brute(entries, s, t, k, snap)));
  }
}
