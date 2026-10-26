// Reader threads query continuously while one writer appends, flushes and
// compacts. Each batch b writes, for every series s:
//   (s, vt=b,   kt=2b,   value=b)        first release of valid time b
//   (s, vt=b-1, kt=2b,   value=b-1+0.5)  revision of valid time b-1 (b > 1)
// so a snapshot that contains batches 1..m has an exactly predictable content.
// Readers verify that every snapshot is a gap-free prefix, identical across
// series (batches are atomic), never older than the previous one they saw,
// and that point, range and join queries agree with the formula.

#include <atomic>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>

#include "harness.hpp"
#include "pitstore/store.hpp"
#include "test_util.hpp"

namespace {

using namespace pitstore;

constexpr SeriesId kSeries = 4;
constexpr int kBatches = 1500;
constexpr int kReaders = 3;

struct ErrorSink {
  std::mutex mu;
  std::string first;
  std::atomic<int> count{0};
  void report(const std::string& msg) {
    if (count.fetch_add(1) == 0) {
      std::lock_guard<std::mutex> g(mu);
      first = msg;
    }
  }
};

// Number of batches contained in a snapshot, or -1 if its content is not a
// valid prefix.
long verify_snapshot(const Snapshot& snap, ErrorSink& errors) {
  long m = -1;
  for (SeriesId s = 0; s < kSeries; ++s) {
    const RangeResult r = snap.range(s, 1, kMaxTime, kMaxTime);
    const auto n = static_cast<long>(r.size());
    for (long i = 0; i < n; ++i) {
      const long vt = i + 1;
      const bool revised = vt < n;
      const double want_value = revised ? static_cast<double>(vt) + 0.5 : static_cast<double>(vt);
      const Timestamp want_kt = revised ? 2 * vt + 2 : 2 * vt;
      if (r.valid_time[static_cast<std::size_t>(i)] != vt || r.knowledge_time[static_cast<std::size_t>(i)] != want_kt ||
          r.value[static_cast<std::size_t>(i)] != want_value) {
        errors.report("series " + std::to_string(s) + " is not a gap-free prefix at vt " + std::to_string(vt));
        return -1;
      }
    }
    if (m == -1) {
      m = n;
    } else if (m != n) {
      errors.report("batch atomicity violated: series disagree on the number of batches");
      return -1;
    }
  }
  return m;
}

}  // namespace

TEST_CASE(concurrency_readers_during_writes_flushes_and_compactions) {
  pt::TempDir dir;
  Options o = pt::test_options();
  o.memtable_max_records = 64;  // a flush every 8 batches
  o.compaction_growth_factor = 2;
  Store store = Store::open(dir.path(), o);

  std::atomic<bool> done{false};
  ErrorSink errors;
  std::atomic<std::uint64_t> snapshots{0};
  std::atomic<std::uint64_t> point_queries{0};

  std::thread writer([&] {
    try {
      for (int b = 1; b <= kBatches; ++b) {
        std::vector<Record> batch;
        for (SeriesId s = 0; s < kSeries; ++s) {
          batch.push_back(Record{s, b, 2 * b, static_cast<double>(b)});
          if (b > 1) batch.push_back(Record{s, b - 1, 2 * b, (b - 1) + 0.5});
        }
        store.append(batch);
        if (b % 97 == 0) store.compact();
        if (b % 31 == 0) store.flush();
      }
    } catch (const std::exception& e) {
      errors.report(std::string("writer: ") + e.what());
    }
    done.store(true);
  });

  std::vector<std::thread> readers;
  for (int t = 0; t < kReaders; ++t) {
    readers.emplace_back([&, t] {
      std::mt19937_64 rng(static_cast<std::uint64_t>(t) + 99);
      long last_m = 0;
      try {
        bool final_round = false;
        while (!final_round) {
          final_round = done.load();
          const Snapshot snap = store.snapshot();
          const long m = verify_snapshot(snap, errors);
          if (m < 0) return;
          if (m < last_m) {
            errors.report("snapshots went backwards");
            return;
          }
          last_m = m;
          snapshots.fetch_add(1);
          if (m < 2) continue;
          // Point queries against the same snapshot.
          for (int i = 0; i < 20; ++i) {
            const Timestamp x = 2 + static_cast<Timestamp>(rng() % static_cast<std::uint64_t>(m - 1));
            const auto first = snap.as_of(0, x, 2 * x + 1);   // revision of x not yet known
            const auto prior = snap.as_of(1, x, 2 * x - 1);   // x not yet known at all
            if (!pt::same_point(first, Point{x, 2 * x, static_cast<double>(x)}) ||
                !pt::same_point(prior, Point{x - 1, 2 * x - 2, static_cast<double>(x - 1)})) {
              errors.report("point query mismatch at x=" + std::to_string(x));
              return;
            }
            point_queries.fetch_add(2);
          }
          // A join over every valid time: as_of(q, q) sees vt = floor(q / 2)'s first release.
          std::vector<Timestamp> q;
          for (Timestamp v = 2; v <= m; ++v) q.push_back(v);
          const JoinResult j = snap.asof_join(2, q, 0);
          for (std::size_t i = 0; i < q.size(); ++i) {
            const Timestamp want = q[i] / 2;
            if (!j.found[i] || j.valid_time[i] != want || j.value[i] != static_cast<double>(want)) {
              errors.report("join mismatch at q=" + std::to_string(q[i]));
              return;
            }
          }
          // The store-level wrappers take their own snapshot; results may
          // only be newer.
          const auto newest = store.as_of(3, kMaxTime, kMaxTime);
          if (!newest || newest->valid_time < m) {
            errors.report("store.as_of returned data older than an earlier snapshot");
            return;
          }
        }
      } catch (const std::exception& e) {
        errors.report(std::string("reader: ") + e.what());
      }
    });
  }

  writer.join();
  for (auto& r : readers) r.join();
  if (errors.count.load() != 0) pt::fail(__FILE__, __LINE__, errors.first);
  CHECK(snapshots.load() > 0);
  const Snapshot final_snap = store.snapshot();
  CHECK_EQ(verify_snapshot(final_snap, errors), static_cast<long>(kBatches));
  const Stats st = store.stats();
  CHECK(st.flushes > 100);
  CHECK(st.compactions > 10);
  std::cout << "  concurrency: readers=" << kReaders << " batches=" << kBatches << " snapshots_verified="
            << snapshots.load() << " point_queries=" << point_queries.load() << " flushes=" << st.flushes
            << " compactions=" << st.compactions << "\n";
}
