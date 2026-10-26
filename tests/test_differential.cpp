// Randomized differential test: a long random sequence of operations is
// applied both to pitstore and to the brute-force Reference model, and every
// query result is compared bit for bit.
//
// Operations: appends (with out-of-order revisions, exact duplicate keys,
// extreme timestamps and special float values), flushes, full compactions,
// clean reopens, simulated process crashes (the store directory is copied
// while the store is open, exactly what a kill -9 leaves behind), crashes at
// named points inside flush and compaction, and torn final writes (the
// crashed copy's log is cut inside, corrupted inside, or extended with
// garbage after its last record).

#include <algorithm>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>

#include "file_util.hpp"
#include "harness.hpp"
#include "pitstore/store.hpp"
#include "test_util.hpp"

namespace {

using namespace pitstore;
namespace fs = std::filesystem;

constexpr int kSeeds = 30;
constexpr int kOpsPerSeed = 4000;
constexpr SeriesId kNumSeries = 6;

struct Counters {
  std::uint64_t ops = 0, appends = 0, records = 0, flushes = 0, compactions = 0, reopens = 0, crashes = 0,
                torn = 0, hook_crashes = 0, option_changes = 0, queries = 0;
};

class Driver {
 public:
  Driver(std::uint64_t seed, const fs::path& root, Counters& counters)
      : rng_(seed), root_(root), c_(counters) {
    options_ = random_options();
    dir_ = next_dir();
    store_.emplace(Store::open(dir_, options_));
  }

  void run(int ops) {
    for (int i = 0; i < ops; ++i) {
      step();
      ++c_.ops;
      for (int q = 0; q < 3; ++q) query();
    }
    full_check();
  }

 private:
  // ---- random inputs ---------------------------------------------------
  std::uint64_t uniform(std::uint64_t n) { return rng_() % n; }
  bool chance(int percent) { return static_cast<int>(uniform(100)) < percent; }

  Timestamp extreme() {
    static constexpr Timestamp v[] = {kMinTime, kMinTime + 1, -1, 0, kMaxTime - 1, kMaxTime};
    return v[uniform(6)];
  }

  Timestamp valid_time() {
    if (chance(1)) return extreme();
    return static_cast<Timestamp>(uniform(300));
  }

  Timestamp knowledge_time(Timestamp vt) {
    if (chance(1)) return extreme();
    return saturating_add(vt, static_cast<Timestamp>(uniform(70)) - 10);
  }

  double value() {
    if (chance(1)) {
      static const double v[] = {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                                 -std::numeric_limits<double>::infinity(), -0.0, 0.0,
                                 std::numeric_limits<double>::denorm_min()};
      return v[uniform(6)];
    }
    return static_cast<double>(static_cast<std::int64_t>(uniform(2000000)) - 1000000) / 64.0;
  }

  Timestamp query_time() {
    if (chance(3)) return extreme();
    return static_cast<Timestamp>(uniform(400)) - 30;
  }

  SeriesId series() { return static_cast<SeriesId>(uniform(kNumSeries + 1)); }  // one id never written

  Options random_options() {
    Options o = pt::test_options();
    static constexpr std::size_t mem[] = {8, 32, 128, 1024};
    o.memtable_max_records = mem[uniform(4)];
    static constexpr unsigned growth[] = {0, 2, 4};
    o.compaction_growth_factor = growth[uniform(3)];
    static constexpr SyncMode sync[] = {SyncMode::kNever, SyncMode::kEveryBatch, SyncMode::kBatched};
    o.wal.sync = sync[uniform(3)];
    o.wal.sync_bytes = 1 + uniform(4096);
    o.tuning.use_fence_index = chance(70);
    o.tuning.use_min_tree = chance(70);
    o.verify_checksums_on_open = chance(80);
    o.test_hook = [this](std::string_view point) { on_hook(point); };
    return o;
  }

  fs::path next_dir() { return root_ / ("db" + std::to_string(dir_counter_++)); }

  // ---- operations ------------------------------------------------------
  void step() {
    const auto r = uniform(1000);
    if (r < 600) {
      append();
    } else if (r < 680) {
      store_->flush();
      last_append_in_log_ = false;  // the log holding the last batch was rotated away
      ++c_.flushes;
    } else if (r < 705) {
      store_->compact();
      ++c_.compactions;
    } else if (r < 725) {
      reopen(false);
    } else if (r < 745) {
      crash();
    } else if (r < 765) {
      torn_crash();
    } else if (r < 775) {
      reopen(true);
    }
    // otherwise: a query-only step
    if (hook_capture_) adopt_hook_crash();
  }

  void append() {
    std::vector<Record> batch;
    const std::size_t n = chance(2) ? 0 : 1 + uniform(12);
    for (std::size_t i = 0; i < n; ++i) {
      Record r;
      if (!recent_.empty() && chance(10)) {
        r = recent_[uniform(recent_.size())];  // same fact rewritten with a new value
      } else {
        r.series_id = static_cast<SeriesId>(uniform(kNumSeries));
        r.valid_time = valid_time();
        r.knowledge_time = knowledge_time(r.valid_time);
      }
      r.value = value();
      batch.push_back(r);
      if (recent_.size() < 64) {
        recent_.push_back(r);
      } else {
        recent_[uniform(64)] = r;
      }
    }
    last_wal_ = store_->current_wal_path();
    last_wal_before_ = store_->current_wal_size();
    store_->append(batch);
    ref_.append(batch);
    last_batch_size_ = batch.size();
    last_wal_after_ = store_->current_wal_size();
    // The batch is the last record of the current log only if no flush rotated it.
    last_append_in_log_ = !batch.empty() && store_->current_wal_path() == last_wal_ &&
                          last_wal_after_ > last_wal_before_;
    ++c_.appends;
    c_.records += batch.size();
  }

  void reopen(bool change_options) {
    store_->close();
    store_.reset();
    if (change_options) {
      options_ = random_options();
      ++c_.option_changes;
    }
    store_.emplace(Store::open(dir_, options_));
    last_append_in_log_ = false;
    ++c_.reopens;
  }

  void crash() {
    const fs::path copy = next_dir();
    pt::copy_dir(dir_, copy);
    switch_to(copy);
    ++c_.crashes;
  }

  // Crash during the final append: the copy's log ends with a damaged
  // version of the last record.
  void torn_crash() {
    if (!last_append_in_log_) {
      crash();
      return;
    }
    const fs::path copy = next_dir();
    pt::copy_dir(dir_, copy);
    const fs::path wal = copy / last_wal_.filename();
    const std::uint64_t len = last_wal_after_ - last_wal_before_;
    switch (uniform(3)) {
      case 0: {  // cut inside the last record
        detail::truncate_file(wal, last_wal_before_ + uniform(len), false);
        ref_.drop_last_batch();
        break;
      }
      case 1: {  // a bit flipped inside the last record
        std::vector<std::byte> bytes = detail::read_file(wal);
        bytes.at(last_wal_before_ + uniform(len)) ^= std::byte{static_cast<unsigned char>(1u << uniform(8))};
        write_file(wal, bytes);
        ref_.drop_last_batch();
        break;
      }
      default: {  // garbage after a complete last record
        std::vector<std::byte> bytes = detail::read_file(wal);
        const std::size_t extra = 1 + uniform(64);
        for (std::size_t i = 0; i < extra; ++i) bytes.push_back(std::byte{static_cast<unsigned char>(rng_())});
        write_file(wal, bytes);
        break;
      }
    }
    switch_to(copy);
    ++c_.torn;
  }

  void on_hook(std::string_view) {
    // Capture the on-disk state at an internal point of a flush or
    // compaction, at most once per operation.
    if (hook_capture_ || !chance(5)) return;
    hook_dir_ = next_dir();
    pt::copy_dir(dir_, hook_dir_);
    hook_capture_ = true;
  }

  void adopt_hook_crash() {
    hook_capture_ = false;
    // Every acknowledged batch is durable at every hook point, so the
    // reference model is unchanged.
    switch_to(hook_dir_);
    ++c_.hook_crashes;
  }

  void switch_to(const fs::path& copy) {
    store_.reset();  // the abandoned store's files are no longer used
    std::error_code ec;
    fs::remove_all(dir_, ec);
    dir_ = copy;
    store_.emplace(Store::open(dir_, options_));
    last_append_in_log_ = false;
  }

  static void write_file(const fs::path& p, const std::vector<std::byte>& bytes) {
    detail::write_file_atomic(p, bytes, false);
  }

  // ---- queries -----------------------------------------------------------
  void query() {
    ++c_.queries;
    const SeriesId s = series();
    switch (uniform(6)) {
      case 0:
      case 1: {
        const Timestamp t = query_time();
        const Timestamp k = chance(50) ? saturating_add(t, static_cast<Timestamp>(uniform(80)) - 10) : query_time();
        expect_point(store_->as_of(s, t, k), ref_.as_of(s, t, k), "as_of", s, t, k);
        break;
      }
      case 2: {
        const Timestamp t = query_time();
        expect_point(store_->latest(s, t), ref_.as_of(s, t, kMaxTime), "latest", s, t, kMaxTime);
        break;
      }
      case 3: {
        Timestamp t0 = query_time();
        Timestamp t1 = query_time();
        if (chance(80) && t0 > t1) std::swap(t0, t1);
        const Timestamp k = query_time();
        if (chance(50)) {
          CHECK(pt::same_range(store_->range(s, t0, t1, k), ref_.range(s, t0, t1, k)));
        } else {
          CHECK(pt::same_range(store_->history(s, t0, t1, k), ref_.history(s, t0, t1, k)));
        }
        break;
      }
      case 4: {
        std::vector<Timestamp> q(uniform(10));
        for (auto& x : q) x = query_time();
        if (chance(60)) std::sort(q.begin(), q.end());
        const Timestamp lag = chance(10) ? extreme() : static_cast<Timestamp>(uniform(40)) - 10;
        const JoinResult j = store_->asof_join(s, q, lag);
        CHECK_EQ(j.size(), q.size());
        for (std::size_t i = 0; i < q.size(); ++i) {
          expect_join(j, i, ref_.as_of(s, q[i], saturating_sub(q[i], lag)));
        }
        break;
      }
      default: {
        std::vector<Timestamp> ts(uniform(10));
        std::vector<Timestamp> ks(ts.size());
        for (std::size_t i = 0; i < ts.size(); ++i) {
          ts[i] = query_time();
          ks[i] = query_time();
        }
        const JoinResult j = store_->as_of_batch(s, ts, ks);
        for (std::size_t i = 0; i < ts.size(); ++i) expect_join(j, i, ref_.as_of(s, ts[i], ks[i]));
        break;
      }
    }
  }

  void expect_point(const std::optional<Point>& got, const std::optional<Point>& want, const char* what,
                    SeriesId s, Timestamp t, Timestamp k) {
    if (!pt::same_point(got, want)) {
      std::ostringstream os;
      os << what << "(" << s << ", " << t << ", " << k << ") = " << pt::show(got) << ", reference "
         << pt::show(want);
      pt::fail(__FILE__, __LINE__, os.str());
    }
    CHECK(true);
  }

  static void expect_join(const JoinResult& j, std::size_t i, const std::optional<Point>& want) {
    const std::optional<Point> got =
        j.found[i] ? std::optional<Point>(Point{j.valid_time[i], j.knowledge_time[i], j.value[i]}) : std::nullopt;
    CHECK(pt::same_point(got, want));
  }

  void full_check() {
    for (SeriesId s = 0; s <= kNumSeries; ++s) {
      CHECK(pt::same_range(store_->history(s, kMinTime, kMaxTime), ref_.history(s, kMinTime, kMaxTime, kMaxTime)));
    }
  }

  std::mt19937_64 rng_;
  fs::path root_;
  Counters& c_;
  Options options_;
  fs::path dir_;
  int dir_counter_ = 0;
  std::optional<Store> store_;
  pt::Reference ref_;
  std::vector<Record> recent_;

  fs::path last_wal_;
  std::uint64_t last_wal_before_ = 0;
  std::uint64_t last_wal_after_ = 0;
  std::size_t last_batch_size_ = 0;
  bool last_append_in_log_ = false;

  bool hook_capture_ = false;
  fs::path hook_dir_;
};

}  // namespace

TEST_CASE(differential_random_operations_match_reference) {
  Counters c;
  for (int seed = 0; seed < kSeeds; ++seed) {
    pt::TempDir dir;
    Driver d(pt::base_seed() * 1000 + static_cast<std::uint64_t>(seed), dir.path(), c);
    d.run(kOpsPerSeed);
  }
  std::cout << "  differential: seeds=" << kSeeds << " operations=" << c.ops << " appends=" << c.appends
            << " records=" << c.records << " flushes=" << c.flushes << " compactions=" << c.compactions
            << " reopens=" << c.reopens << " option_changes=" << c.option_changes << " crashes=" << c.crashes
            << " torn_tail_crashes=" << c.torn << " crashes_inside_flush_or_compaction=" << c.hook_crashes
            << " query_calls=" << c.queries << "\n";
  CHECK_EQ(c.ops, static_cast<std::uint64_t>(kSeeds) * kOpsPerSeed);
}
