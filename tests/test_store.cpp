// Durability, recovery, compaction and lifecycle tests of the full store.

#include <fstream>
#include <random>
#include <string>

#include "file_util.hpp"
#include "harness.hpp"
#include "manifest.hpp"
#include "pitstore/store.hpp"
#include "segment.hpp"
#include "test_util.hpp"

namespace {

using namespace pitstore;
namespace fs = std::filesystem;

constexpr SeriesId kSeries = 4;

std::vector<Record> random_batch(std::mt19937_64& rng, std::size_t n) {
  std::vector<Record> b;
  for (std::size_t i = 0; i < n; ++i) {
    const auto vt = static_cast<Timestamp>(rng() % 200);
    b.push_back(Record{static_cast<SeriesId>(rng() % kSeries), vt, vt + static_cast<Timestamp>(rng() % 30),
                       static_cast<double>(rng() % 1000000) / 3.0});
  }
  return b;
}

// Every revision of every series must match the reference model.
bool matches(const Store& store, const pt::Reference& ref) {
  const Snapshot snap = store.snapshot();
  for (SeriesId s = 0; s <= kSeries; ++s) {
    if (!pt::same_range(snap.history(s, kMinTime, kMaxTime), ref.history(s, kMinTime, kMaxTime, kMaxTime))) {
      return false;
    }
  }
  return true;
}

std::size_t count_files(const fs::path& dir, const std::string& suffix) {
  std::size_t n = 0;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.path().filename().string().ends_with(suffix)) ++n;
  }
  return n;
}

void flip_byte(const fs::path& p, std::uint64_t offset) {
  std::vector<std::byte> bytes = detail::read_file(p);
  bytes.at(offset) ^= std::byte{0x5a};
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

}  // namespace

TEST_CASE(store_reopen_preserves_data) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed());
  pt::Reference ref;
  Options o;  // real fsync on this one
  o.memtable_max_records = 300;
  {
    Store store = Store::open(dir.path(), o);
    for (int i = 0; i < 100; ++i) {
      const auto b = random_batch(rng, 1 + rng() % 10);
      store.append(b);
      ref.append(b);
    }
    CHECK(matches(store, ref));
    CHECK(store.stats().flushes > 0);
    store.close();
  }
  Store store = Store::open(dir.path(), o);
  CHECK(matches(store, ref));
  const RecoveryReport r = store.recovery_report();
  CHECK(!r.wal_tail_discarded);
  CHECK(r.segments_opened > 0);
  CHECK_EQ(store.stats().last_sequence, ref.record_count());
}

TEST_CASE(store_compaction_preserves_every_revision) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed() + 1);
  pt::Reference ref;
  Options o = pt::test_options();
  o.compaction_growth_factor = 0;
  Store store = Store::open(dir.path(), o);
  for (int seg = 0; seg < 12; ++seg) {
    for (int i = 0; i < 10; ++i) {
      auto b = random_batch(rng, 20);
      // Re-append some keys seen before, with new values, across segments.
      if (i % 3 == 0) b.push_back(Record{1, 7, 9, static_cast<double>(seg * 100 + i)});
      store.append(b);
      ref.append(b);
    }
    store.flush();
  }
  CHECK_EQ(store.stats().segments.size(), 12u);
  CHECK(matches(store, ref));
  store.compact();
  const Stats st = store.stats();
  CHECK_EQ(st.segments.size(), 1u);
  CHECK(matches(store, ref));
  // Distinct keys in the reference equal the rows of the merged segment.
  std::size_t distinct = 0;
  for (SeriesId s = 0; s <= kSeries; ++s) distinct += ref.history(s, kMinTime, kMaxTime, kMaxTime).size();
  CHECK_EQ(st.segments[0].rows, distinct);
  CHECK_EQ(count_files(dir.path(), ".pst"), 1u);
  const auto seg = Segment::open(dir.path() / segment_file_name(st.segments[0].number), 0, true);
  seg->validate();
  store.close();
  Store reopened = Store::open(dir.path(), o);
  CHECK(matches(reopened, ref));
}

// Truncate the log at every byte offset inside its last record: recovery must
// produce exactly the batches committed before that record, and the store
// must keep working (new appends survive another reopen).
TEST_CASE(store_torn_wal_at_every_offset_of_last_record) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed() + 2);
  pt::Reference ref;
  const Options o = pt::test_options();
  const fs::path src = dir.path() / "src";
  std::uint64_t last_start = 0;
  std::uint64_t last_end = 0;
  fs::path wal_name;
  std::vector<Record> last;
  {
    Store store = Store::open(src, o);
    for (int i = 0; i < 6; ++i) {
      const auto b = random_batch(rng, 3);
      store.append(b);
      ref.append(b);
    }
    last = random_batch(rng, 4);
    last_start = store.current_wal_size();
    store.append(last);
    last_end = store.current_wal_size();
    wal_name = store.current_wal_path().filename();
    store.close();
  }
  pt::Reference without_last = ref;
  ref.append(last);
  CHECK_EQ(last_end - last_start, 8u + 16u + 4u * 28u);
  for (std::uint64_t cut = last_start; cut <= last_end; ++cut) {
    const fs::path copy = dir.path() / "copy";
    pt::copy_dir(src, copy);
    detail::truncate_file(copy / wal_name, cut, false);
    {
      Store store = Store::open(copy, o);
      const bool complete = cut == last_end;
      CHECK(matches(store, complete ? ref : without_last));
      const RecoveryReport r = store.recovery_report();
      CHECK_EQ(r.wal_tail_discarded, !complete && cut != last_start);
      CHECK_EQ(r.discarded_bytes, complete || cut == last_start ? 0u : cut - last_start);
      store.append(Record{kSeries, 1000, 1000, 1.0});
    }
    Store again = Store::open(copy, o);
    pt::Reference expect = cut == last_end ? ref : without_last;
    expect.append(std::vector<Record>{Record{kSeries, 1000, 1000, 1.0}});
    CHECK(matches(again, expect));
  }
}

TEST_CASE(store_corrupt_record_in_middle_quarantines_later_logs) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed() + 3);
  const Options o = pt::test_options();
  pt::Reference first_only;
  fs::path first_wal;
  std::uint64_t first_record_end = 0;
  {
    Store store = Store::open(dir.path(), o);
    const auto b1 = random_batch(rng, 5);
    store.append(b1);
    first_only.append(b1);
    first_record_end = store.current_wal_size();
    store.append(random_batch(rng, 5));
    store.append(random_batch(rng, 5));
    first_wal = store.current_wal_path();
  }
  {
    Store store = Store::open(dir.path(), o);  // a second log file is started
    store.append(random_batch(rng, 5));
  }
  flip_byte(first_wal, first_record_end + 20);  // inside the second record of the first log
  Store store = Store::open(dir.path(), o);
  CHECK(matches(store, first_only));
  const RecoveryReport r = store.recovery_report();
  CHECK(r.wal_tail_discarded);
  CHECK_EQ(r.stop_reason, std::string("checksum mismatch"));
  CHECK_EQ(r.quarantined_wal_files, 1u);
  CHECK_EQ(count_files(dir.path(), ".corrupt"), 1u);
}

TEST_CASE(store_crash_at_every_flush_and_compaction_point) {
  const char* points[] = {"flush:after_wal_rotate", "flush:after_segment_write", "flush:after_manifest",
                          "compact:after_segment_write", "compact:after_manifest"};
  for (const char* point : points) {
    pt::TempDir dir;
    std::mt19937_64 rng(pt::base_seed() + 4);
    pt::Reference ref;
    pt::Reference at_crash;
    const fs::path live = dir.path() / "live";
    const fs::path crashed = dir.path() / "crashed";
    bool captured = false;
    Options o = pt::test_options();
    o.memtable_max_records = 1u << 30;
    o.compaction_growth_factor = 0;
    o.test_hook = [&](std::string_view p) {
      if (!captured && p == point) {
        pt::copy_dir(live, crashed);
        captured = true;
        at_crash = ref;
      }
    };
    {
      Store store = Store::open(live, o);
      for (int round = 0; round < 4; ++round) {
        for (int i = 0; i < 5; ++i) {
          const auto b = random_batch(rng, 8);
          store.append(b);
          ref.append(b);
        }
        store.flush();
      }
      store.compact();
    }
    CHECK(captured);
    Options plain = pt::test_options();
    Store store = Store::open(crashed, plain);
    CHECK(matches(store, at_crash));
    // No temporary or unreferenced files survive recovery.
    CHECK_EQ(count_files(crashed, ".tmp"), 0u);
    const auto m = read_manifest(crashed);
    CHECK(m.has_value());
    CHECK_EQ(count_files(crashed, ".pst"), m->segments.size());
  }
}

TEST_CASE(store_lock_prevents_second_open) {
  pt::TempDir dir;
  Store a = Store::open(dir.path(), pt::test_options());
  CHECK_THROWS_CODE(Store::open(dir.path(), pt::test_options()), ErrorCode::kLocked);
  a.close();
  Store b = Store::open(dir.path(), pt::test_options());
  CHECK_THROWS_CODE(a.append(Record{1, 1, 1, 1.0}), ErrorCode::kClosed);
  b.append(Record{1, 1, 1, 1.0});
}

TEST_CASE(store_wal_disabled_keeps_only_flushed_data) {
  pt::TempDir dir;
  Options o = pt::test_options();
  o.wal.enabled = false;
  {
    Store store = Store::open(dir.path(), o);
    store.append(Record{1, 1, 1, 1.0});
    store.flush();
    store.append(Record{1, 2, 2, 2.0});
    CHECK(pt::same_point(store.as_of(1, 2, 2), Point{2, 2, 2.0}));
    CHECK(store.current_wal_path().empty());
  }
  Store store = Store::open(dir.path(), o);
  CHECK(pt::same_point(store.as_of(1, 2, 2), Point{1, 1, 1.0}));
  CHECK_EQ(count_files(dir.path(), ".log"), 0u);
}

TEST_CASE(store_logs_written_with_wal_on_are_replayed_with_wal_off) {
  pt::TempDir dir;
  {
    Store store = Store::open(dir.path(), pt::test_options());
    store.append(Record{1, 1, 1, 1.0});
  }
  Options off = pt::test_options();
  off.wal.enabled = false;
  {
    Store store = Store::open(dir.path(), off);
    CHECK(pt::same_point(store.as_of(1, 1, 1), Point{1, 1, 1.0}));
    store.append(Record{1, 2, 2, 2.0});
    store.flush();  // both records reach a segment; the old log becomes obsolete
  }
  CHECK_EQ(count_files(dir.path(), ".log"), 0u);
  Store store = Store::open(dir.path(), pt::test_options());
  CHECK(pt::same_point(store.as_of(1, 2, 2), Point{2, 2, 2.0}));
  CHECK(pt::same_point(store.as_of(1, 1, 1), Point{1, 1, 1.0}));
}

TEST_CASE(store_detects_missing_and_corrupt_files) {
  std::mt19937_64 rng(pt::base_seed() + 5);
  const auto populate = [&](const fs::path& p) {
    Store store = Store::open(p, pt::test_options());
    store.append(random_batch(rng, 50));
    store.flush();
    store.append(random_batch(rng, 50));
    return store.stats().segments.front().number;
  };
  {
    pt::TempDir dir;
    const auto seg = populate(dir.path());
    fs::remove(dir.path() / segment_file_name(seg));
    CHECK_THROWS_CODE(Store::open(dir.path(), pt::test_options()), ErrorCode::kCorruption);
  }
  {
    pt::TempDir dir;
    const auto seg = populate(dir.path());
    flip_byte(dir.path() / segment_file_name(seg), kSegmentHeaderSize + 3);  // inside series_id column
    CHECK_THROWS_CODE(Store::open(dir.path(), pt::test_options()), ErrorCode::kCorruption);
    Options lax = pt::test_options();
    lax.verify_checksums_on_open = false;  // column checksums skipped: opens, data is wrong
    Store store = Store::open(dir.path(), lax);
  }
  {
    pt::TempDir dir;
    populate(dir.path());
    flip_byte(dir.path() / kManifestName, 17);
    CHECK_THROWS_CODE(Store::open(dir.path(), pt::test_options()), ErrorCode::kCorruption);
  }
  {
    pt::TempDir dir;
    populate(dir.path());
    fs::remove(dir.path() / kManifestName);
    CHECK_THROWS_CODE(Store::open(dir.path(), pt::test_options()), ErrorCode::kCorruption);
  }
}

TEST_CASE(store_open_options_and_lifecycle) {
  pt::TempDir dir;
  Options o = pt::test_options();
  o.create_if_missing = false;
  CHECK_THROWS_CODE(Store::open(dir.path() / "absent", o), ErrorCode::kInvalidArgument);
  { Store s = Store::open(dir.path() / "db", pt::test_options()); }
  Options excl = pt::test_options();
  excl.error_if_exists = true;
  CHECK_THROWS_CODE(Store::open(dir.path() / "db", excl), ErrorCode::kInvalidArgument);

  Store store = Store::open(dir.path() / "db", pt::test_options());
  store.append(std::vector<Record>{});  // empty batch is a no-op
  CHECK_EQ(store.stats().last_sequence, 0u);
  store.append(Record{1, 1, 1, 1.0});
  const Snapshot snap = store.snapshot();
  store.close();
  store.close();  // idempotent
  CHECK(pt::same_point(snap.as_of(1, 1, 1), Point{1, 1, 1.0}));  // snapshots outlive close
  CHECK_THROWS_CODE(store.append(Record{1, 2, 2, 2.0}), ErrorCode::kClosed);
  CHECK_THROWS_CODE(store.flush(), ErrorCode::kClosed);
  CHECK_THROWS_CODE(store.snapshot(), ErrorCode::kClosed);
  Snapshot empty;
  CHECK_THROWS_CODE(empty.as_of(1, 1, 1), ErrorCode::kInvalidArgument);
}

TEST_CASE(store_auto_compaction_bounds_segment_count) {
  pt::TempDir dir;
  std::mt19937_64 rng(pt::base_seed() + 6);
  Options o = pt::test_options();
  o.memtable_max_records = 100;
  o.compaction_growth_factor = 4;
  Store store = Store::open(dir.path(), o);
  pt::Reference ref;
  std::size_t max_segments = 0;
  for (int i = 0; i < 2000; ++i) {
    // Unique keys so row counts add up exactly.
    std::vector<Record> b;
    for (int j = 0; j < 10; ++j) {
      const Timestamp t = i * 10 + j;
      b.push_back(Record{static_cast<SeriesId>(j % kSeries), t, t, static_cast<double>(t)});
    }
    store.append(b);
    ref.append(b);
    max_segments = std::max(max_segments, store.stats().segments.size());
  }
  const Stats st = store.stats();
  std::uint64_t rows = st.memtable_entries;
  for (const auto& s : st.segments) rows += s.rows;
  CHECK_EQ(rows, 20000u);
  CHECK(st.flushes >= 199);
  CHECK(st.compactions > 0);
  CHECK(max_segments <= 12);  // 200 flushes; sizes grow geometrically
  for (std::size_t i = 1; i < st.segments.size(); ++i) {
    CHECK(st.segments[i - 1].rows >= 4 * st.segments[i].rows);
  }
  CHECK(matches(store, ref));
}
