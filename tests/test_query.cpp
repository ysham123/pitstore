// Query edge cases, each checked with the data in every physical layout
// (memtable only, one segment, one segment per batch, compacted, mixed) and
// again after a reopen.

#include <algorithm>
#include <cmath>
#include <random>

#include "harness.hpp"
#include "pitstore/store.hpp"
#include "test_util.hpp"

namespace {

using namespace pitstore;

enum class Layout { kMemtable, kOneSegment, kSegmentPerBatch, kCompacted, kMixed };

template <class F>
void for_each_layout(const std::vector<std::vector<Record>>& batches, F&& check) {
  for (const Layout layout : {Layout::kMemtable, Layout::kOneSegment, Layout::kSegmentPerBatch,
                              Layout::kCompacted, Layout::kMixed}) {
    pt::TempDir dir;
    Options o = pt::test_options();
    o.compaction_growth_factor = 0;
    {
      Store store = Store::open(dir.path(), o);
      for (std::size_t i = 0; i < batches.size(); ++i) {
        store.append(batches[i]);
        if (layout == Layout::kSegmentPerBatch || layout == Layout::kCompacted ||
            (layout == Layout::kMixed && i % 2 == 0)) {
          store.flush();
        }
      }
      if (layout == Layout::kOneSegment) store.flush();
      if (layout == Layout::kCompacted) store.compact();
      check(store);
    }
    Store reopened = Store::open(dir.path(), o);
    check(reopened);
  }
}

std::optional<Point> P(Timestamp vt, Timestamp kt, double v) { return Point{vt, kt, v}; }

}  // namespace

TEST_CASE(query_empty_store) {
  pt::TempDir dir;
  Store store = Store::open(dir.path(), pt::test_options());
  CHECK(!store.as_of(1, 100, 100).has_value());
  CHECK(!store.latest(1, kMaxTime).has_value());
  CHECK_EQ(store.range(1, kMinTime, kMaxTime, kMaxTime).size(), 0u);
  CHECK_EQ(store.history(1, kMinTime, kMaxTime).size(), 0u);
  const std::vector<Timestamp> q = {1, 2, 3};
  const JoinResult j = store.asof_join(1, q, 0);
  CHECK_EQ(j.size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) {
    CHECK_EQ(j.found[i], 0);
    CHECK(std::isnan(j.value[i]));
    CHECK_EQ(j.valid_time[i], kMinTime);
  }
  const JoinResult empty = store.asof_join(1, std::vector<Timestamp>{}, 0);
  CHECK_EQ(empty.size(), 0u);
  store.flush();  // flushing an empty memtable is a no-op
  CHECK_EQ(store.stats().segments.size(), 0u);
}

TEST_CASE(query_unknown_series_and_valid_time_before_data) {
  for_each_layout({{{7, 100, 150, 1.0}, {7, 200, 250, 2.0}}}, [](const Store& s) {
    CHECK(!s.as_of(8, kMaxTime, kMaxTime).has_value());
    CHECK(!s.as_of(6, kMaxTime, kMaxTime).has_value());
    CHECK(!s.as_of(7, 99, kMaxTime).has_value());
    CHECK(pt::same_point(s.as_of(7, 100, kMaxTime), P(100, 150, 1.0)));
    CHECK(pt::same_point(s.as_of(7, 199, kMaxTime), P(100, 150, 1.0)));
    CHECK(pt::same_point(s.as_of(7, kMaxTime, kMaxTime), P(200, 250, 2.0)));
  });
}

TEST_CASE(query_all_revisions_after_knowledge_time) {
  // vt=10 is first published at kt=100 and revised at kt=200; vt=5 was known at kt=6.
  for_each_layout({{{1, 10, 100, 1.0}}, {{1, 10, 200, 2.0}, {1, 5, 6, 0.5}}}, [](const Store& s) {
    CHECK(!s.as_of(1, 10, 5).has_value());                         // nothing known yet
    CHECK(pt::same_point(s.as_of(1, 10, 99), P(5, 6, 0.5)));        // vt=10 not yet published
    CHECK(pt::same_point(s.as_of(1, 10, 100), P(10, 100, 1.0)));    // first release, inclusive K
    CHECK(pt::same_point(s.as_of(1, 10, 199), P(10, 100, 1.0)));
    CHECK(pt::same_point(s.as_of(1, 10, 200), P(10, 200, 2.0)));    // revision
    CHECK(pt::same_point(s.as_of(1, 9, kMaxTime), P(5, 6, 0.5)));   // inclusive and exclusive T
    CHECK(pt::same_point(s.latest(1, 10), P(10, 200, 2.0)));
  });
}

TEST_CASE(query_revisions_arriving_out_of_order) {
  // The later revision is appended before the earlier one.
  for_each_layout({{{1, 10, 300, 3.0}}, {{1, 10, 100, 1.0}}, {{1, 10, 200, 2.0}}}, [](const Store& s) {
    CHECK(pt::same_point(s.as_of(1, 10, 150), P(10, 100, 1.0)));
    CHECK(pt::same_point(s.as_of(1, 10, 250), P(10, 200, 2.0)));
    CHECK(pt::same_point(s.as_of(1, 10, 300), P(10, 300, 3.0)));
    const RangeResult h = s.history(1, kMinTime, kMaxTime);
    CHECK_EQ(h.size(), 3u);
    CHECK_EQ(h.knowledge_time[0], 100);
    CHECK_EQ(h.knowledge_time[1], 200);
    CHECK_EQ(h.knowledge_time[2], 300);
  });
}

TEST_CASE(query_exact_duplicate_last_write_wins) {
  // Same (series, vt, kt): within a batch, across batches, and (depending on
  // the layout) across segments and the memtable.
  for_each_layout({{{1, 10, 100, 1.0}, {1, 10, 100, 2.0}}, {{1, 10, 100, 3.0}}, {{1, 20, 20, 9.0}},
                   {{1, 10, 100, 4.0}}},
                  [](const Store& s) {
                    CHECK(pt::same_point(s.as_of(1, 10, 100), P(10, 100, 4.0)));
                    const RangeResult h = s.history(1, 10, 10);
                    CHECK_EQ(h.size(), 1u);
                    CHECK_EQ(h.value[0], 4.0);
                  });
}

TEST_CASE(query_ties_on_valid_time) {
  // Several revisions of one valid time plus neighbours; K selects among them.
  std::vector<std::vector<Record>> batches;
  for (int r = 0; r < 10; ++r) batches.push_back({{3, 50, 100 + 10 * r, static_cast<double>(r)}});
  batches.push_back({{3, 49, 60, -1.0}, {3, 51, 500, -2.0}});
  for_each_layout(batches, [](const Store& s) {
    CHECK(pt::same_point(s.as_of(3, 50, 99), P(49, 60, -1.0)));
    for (int r = 0; r < 10; ++r) {
      CHECK(pt::same_point(s.as_of(3, 50, 100 + 10 * r), P(50, 100 + 10 * r, r)));
      CHECK(pt::same_point(s.as_of(3, 50, 105 + 10 * r), P(50, 100 + 10 * r, r)));
    }
    CHECK(pt::same_point(s.as_of(3, 51, 499), P(50, 190, 9.0)));
    CHECK(pt::same_point(s.as_of(3, 51, 500), P(51, 500, -2.0)));
  });
}

TEST_CASE(query_extreme_timestamps_and_lag_saturation) {
  for_each_layout({{{0, kMinTime, kMinTime, 1.0}, {0, kMaxTime, kMaxTime, 2.0}, {0, 0, kMaxTime, 3.0}}},
                  [](const Store& s) {
                    CHECK(pt::same_point(s.as_of(0, kMinTime, kMinTime), P(kMinTime, kMinTime, 1.0)));
                    CHECK(pt::same_point(s.as_of(0, kMaxTime, kMaxTime - 1), P(kMinTime, kMinTime, 1.0)));
                    CHECK(pt::same_point(s.as_of(0, kMaxTime, kMaxTime), P(kMaxTime, kMaxTime, 2.0)));
                    CHECK(pt::same_point(s.as_of(0, 0, kMaxTime), P(0, kMaxTime, 3.0)));
                    // q - lag saturates instead of wrapping around.
                    const std::vector<Timestamp> q = {kMinTime, kMinTime + 1, 0, kMaxTime};
                    const JoinResult a = s.asof_join(0, q, 10);
                    CHECK_EQ(a.found[0], 1);  // K saturates at kMinTime, which is visible
                    CHECK_EQ(a.valid_time[0], kMinTime);
                    CHECK_EQ(a.valid_time[3], kMinTime);  // K = kMaxTime - 10 hides the others
                    const JoinResult b = s.asof_join(0, q, kMinTime);  // K saturates at kMaxTime
                    CHECK_EQ(b.valid_time[2], 0);
                    CHECK_EQ(b.knowledge_time[2], kMaxTime);
                    CHECK_EQ(b.valid_time[3], kMaxTime);
                    const JoinResult c = s.asof_join(0, q, kMaxTime);  // K saturates at kMinTime
                    for (std::size_t i = 0; i < q.size(); ++i) CHECK_EQ(c.valid_time[i], kMinTime);
                  });
}

TEST_CASE(query_range_semantics) {
  for_each_layout({{{2, 1, 10, 1.0}, {2, 2, 20, 2.0}, {2, 3, 30, 3.0}},
                   {{2, 2, 25, 2.5}, {2, 4, 40, 4.0}},
                   {{2, 1, 50, 1.5}}},
                  [](const Store& s) {
                    CHECK_EQ(s.range(2, 5, 1, kMaxTime).size(), 0u);  // T0 > T1
                    const RangeResult all = s.range(2, kMinTime, kMaxTime, kMaxTime);
                    CHECK_EQ(all.size(), 4u);
                    CHECK(all.value == std::vector<double>({1.5, 2.5, 3.0, 4.0}));
                    const RangeResult at22 = s.range(2, 1, 3, 22);
                    CHECK(at22.valid_time == std::vector<Timestamp>({1, 2}));
                    CHECK(at22.value == std::vector<double>({1.0, 2.0}));
                    const RangeResult mid = s.range(2, 2, 3, 30);
                    CHECK(mid.knowledge_time == std::vector<Timestamp>({25, 30}));
                    const RangeResult hist = s.history(2, 1, 2, 30);
                    CHECK(hist.knowledge_time == std::vector<Timestamp>({10, 20, 25}));
                  });
}

TEST_CASE(query_asof_join_matches_point_queries) {
  std::vector<std::vector<Record>> batches;
  for (int b = 0; b < 8; ++b) {
    std::vector<Record> batch;
    for (int i = 0; i < 20; ++i) {
      const Timestamp vt = (b * 20 + i) * 10;
      batch.push_back({5, vt, vt + 15, static_cast<double>(vt)});
      if (i % 3 == 0) batch.push_back({5, vt, vt + 100, vt + 0.5});
    }
    batches.push_back(batch);
  }
  for_each_layout(batches, [](const Store& s) {
    std::vector<Timestamp> sorted;
    for (Timestamp q = -50; q < 1800; q += 7) sorted.push_back(q);
    std::vector<Timestamp> shuffled = sorted;
    std::mt19937_64 rng(3);
    std::shuffle(shuffled.begin(), shuffled.end(), rng);
    shuffled.push_back(shuffled.front());  // duplicates are fine
    for (const Timestamp lag : {Timestamp{0}, Timestamp{20}, Timestamp{-30}, Timestamp{1000}}) {
      for (const auto* qs : {&sorted, &shuffled}) {
        const JoinResult j = s.asof_join(5, *qs, lag);
        CHECK_EQ(j.size(), qs->size());
        for (std::size_t i = 0; i < qs->size(); ++i) {
          const auto expect = s.as_of(5, (*qs)[i], saturating_sub((*qs)[i], lag));
          const std::optional<Point> got =
              j.found[i] ? std::optional<Point>(Point{j.valid_time[i], j.knowledge_time[i], j.value[i]}) : std::nullopt;
          CHECK(pt::same_point(got, expect));
        }
      }
    }
    // lag = 0 at q = vt + 15 sees the first release; at q = vt + 100 the revision.
    const std::vector<Timestamp> q = {15, 100, 114, 115};
    const JoinResult j = s.asof_join(5, q, 0);
    CHECK_EQ(j.value[0], 0.0);
    CHECK_EQ(j.valid_time[1], 80);
    CHECK_EQ(j.value[3], 100.0);
  });
}

TEST_CASE(query_snapshot_is_repeatable) {
  pt::TempDir dir;
  Options o = pt::test_options();
  o.memtable_max_records = 8;
  Store store = Store::open(dir.path(), o);
  for (int i = 0; i < 20; ++i) store.append(Record{1, i, i, static_cast<double>(i)});
  const Snapshot snap = store.snapshot();
  const RangeResult before = snap.range(1, kMinTime, kMaxTime, kMaxTime);
  for (int i = 0; i < 50; ++i) store.append(Record{1, i, i + 100, -1.0});
  store.flush();
  store.compact();
  CHECK(pt::same_range(snap.range(1, kMinTime, kMaxTime, kMaxTime), before));
  CHECK(pt::same_point(snap.as_of(1, 5, kMaxTime), Point{5, 5, 5.0}));
  CHECK(pt::same_point(store.as_of(1, 5, kMaxTime), Point{5, 105, -1.0}));
  CHECK(snap.sequence() < store.snapshot().sequence());
}
