// Read path. Every query consults the sources of one Version, newest first
// (memtable, immutable memtable, segments from newest to oldest), and merges
// their answers. Each source holds at most one record per
// (series, valid_time, knowledge_time); when two sources hold the same key the
// newer source wins, which implements last-write-wins for exact duplicates.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "pitstore/store.hpp"
#include "run_view.hpp"
#include "version.hpp"

namespace pitstore {
namespace {

constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();

bool key_greater(Timestamp vt, Timestamp kt, const Point& p) noexcept {
  return vt > p.valid_time || (vt == p.valid_time && kt > p.knowledge_time);
}

// For each valid time in [lo, hi) of a run, the newest revision with
// knowledge_time <= k (knowledge times ascend within a valid time).
void newest_per_valid_time(const Timestamp* vt, const Timestamp* kt, const double* val,
                           std::size_t lo, std::size_t hi, Timestamp k, std::vector<Point>& out) {
  std::size_t i = lo;
  while (i < hi) {
    const Timestamp v = vt[i];
    std::size_t best = kNone;
    for (; i < hi && vt[i] == v; ++i) {
      if (kt[i] <= k) best = i;
    }
    if (best != kNone) out.push_back(Point{vt[best], kt[best], val[best]});
  }
}

void all_visible(const Timestamp* vt, const Timestamp* kt, const double* val, std::size_t lo,
                 std::size_t hi, Timestamp k, std::vector<Point>& out) {
  for (std::size_t i = lo; i < hi; ++i) {
    if (kt[i] <= k) out.push_back(Point{vt[i], kt[i], val[i]});
  }
}

// Both inputs sorted by valid time with one entry per valid time. On equal
// valid times keep the entry with the larger knowledge time; on a full tie,
// the newer source.
std::vector<Point> merge_by_valid_time(const std::vector<Point>& newer, const std::vector<Point>& older) {
  std::vector<Point> out;
  out.reserve(newer.size() + older.size());
  std::size_t i = 0, j = 0;
  while (i < newer.size() && j < older.size()) {
    if (newer[i].valid_time < older[j].valid_time) {
      out.push_back(newer[i++]);
    } else if (older[j].valid_time < newer[i].valid_time) {
      out.push_back(older[j++]);
    } else {
      out.push_back(older[j].knowledge_time > newer[i].knowledge_time ? older[j] : newer[i]);
      ++i;
      ++j;
    }
  }
  out.insert(out.end(), newer.begin() + static_cast<std::ptrdiff_t>(i), newer.end());
  out.insert(out.end(), older.begin() + static_cast<std::ptrdiff_t>(j), older.end());
  return out;
}

// Both inputs sorted by (valid_time, knowledge_time) with unique keys. On an
// exact key tie keep the newer source.
std::vector<Point> merge_by_key(const std::vector<Point>& newer, const std::vector<Point>& older) {
  std::vector<Point> out;
  out.reserve(newer.size() + older.size());
  const auto lt = [](const Point& a, const Point& b) {
    return a.valid_time < b.valid_time || (a.valid_time == b.valid_time && a.knowledge_time < b.knowledge_time);
  };
  std::size_t i = 0, j = 0;
  while (i < newer.size() && j < older.size()) {
    if (lt(newer[i], older[j])) {
      out.push_back(newer[i++]);
    } else if (lt(older[j], newer[i])) {
      out.push_back(older[j++]);
    } else {
      out.push_back(newer[i]);
      ++i;
      ++j;
    }
  }
  out.insert(out.end(), newer.begin() + static_cast<std::ptrdiff_t>(i), newer.end());
  out.insert(out.end(), older.begin() + static_cast<std::ptrdiff_t>(j), older.end());
  return out;
}

RangeResult to_range_result(const std::vector<Point>& pts) {
  RangeResult out;
  out.valid_time.reserve(pts.size());
  out.knowledge_time.reserve(pts.size());
  out.value.reserve(pts.size());
  for (const Point& p : pts) {
    out.valid_time.push_back(p.valid_time);
    out.knowledge_time.push_back(p.knowledge_time);
    out.value.push_back(p.value);
  }
  return out;
}

enum class Gather { kNewestPerValidTime, kAllRevisions };

std::vector<Point> gather(const detail::Version& v, std::uint64_t seq, const QueryTuning& tuning,
                          SeriesId s, Timestamp t0, Timestamp t1, Timestamp k, Gather mode) {
  std::vector<Point> acc;
  std::vector<Point> part;
  const auto take = [&](const Timestamp* vt, const Timestamp* kt, const double* val, std::size_t lo,
                        std::size_t hi) {
    part.clear();
    if (mode == Gather::kNewestPerValidTime) {
      newest_per_valid_time(vt, kt, val, lo, hi, k, part);
    } else {
      all_visible(vt, kt, val, lo, hi, k, part);
    }
    if (part.empty()) return;
    if (acc.empty()) {
      acc.swap(part);
    } else {
      acc = mode == Gather::kNewestPerValidTime ? merge_by_valid_time(acc, part) : merge_by_key(acc, part);
    }
  };
  for (const MemTable* m : {static_cast<const MemTable*>(v.mem.get()), v.imm.get()}) {
    if (m == nullptr) continue;
    SeriesRun run;
    m->collect(s, t0, t1, seq, run);
    take(run.vt.data(), run.kt.data(), run.value.data(), 0, run.size());
  }
  for (auto it = v.segments.rbegin(); it != v.segments.rend(); ++it) {
    const Segment& seg = **it;
    const SegmentDirEntry* e = seg.find_series(s);
    if (e == nullptr || e->max_vt < t0 || e->min_vt > t1) continue;
    const RunView r = seg.run(*e, tuning);
    take(r.vt, r.kt, r.value, r.lower_bound(t0), r.upper_bound(t1));
  }
  return acc;
}

// A memtable slice materialized for a batch query, with its own min tree.
struct MemRun {
  SeriesRun run;
  std::vector<Timestamp> tree_upper;
  MinTreeView tree;
};

}  // namespace

Snapshot::Snapshot(std::shared_ptr<const detail::Version> version, std::uint64_t seq, QueryTuning tuning)
    : version_(std::move(version)), seq_(seq), tuning_(tuning) {}

const detail::Version& Snapshot::version() const {
  if (!version_) throw Error(ErrorCode::kInvalidArgument, "query on a default-constructed snapshot");
  return *version_;
}

std::optional<Point> detail::point_as_of(const Version& v, std::uint64_t seq, const QueryTuning& tuning,
                                         SeriesId s, Timestamp t, Timestamp k) {
  std::optional<Point> best;
  const auto consider = [&best](const std::optional<Point>& p) {
    if (p && (!best || key_greater(p->valid_time, p->knowledge_time, *best))) best = p;
  };
  consider(v.mem->as_of(s, t, k, seq));
  if (v.imm) consider(v.imm->as_of(s, t, k, seq));
  for (auto it = v.segments.rbegin(); it != v.segments.rend(); ++it) {
    consider((*it)->as_of(s, t, k, tuning));
  }
  return best;
}

std::optional<Point> Snapshot::as_of(SeriesId s, Timestamp t, Timestamp k) const {
  return detail::point_as_of(version(), seq_, tuning_, s, t, k);
}

std::optional<Point> Snapshot::latest(SeriesId s, Timestamp t) const { return as_of(s, t, kMaxTime); }

RangeResult Snapshot::range(SeriesId s, Timestamp t0, Timestamp t1, Timestamp k) const {
  const detail::Version& v = version();
  if (t0 > t1) return {};
  return to_range_result(gather(v, seq_, tuning_, s, t0, t1, k, Gather::kNewestPerValidTime));
}

RangeResult Snapshot::history(SeriesId s, Timestamp t0, Timestamp t1, Timestamp k) const {
  const detail::Version& v = version();
  if (t0 > t1) return {};
  return to_range_result(gather(v, seq_, tuning_, s, t0, t1, k, Gather::kAllRevisions));
}

JoinResult Snapshot::as_of_batch(SeriesId s, std::span<const Timestamp> ts,
                                 std::span<const Timestamp> ks) const {
  const detail::Version& v = version();
  if (ts.size() != ks.size()) {
    throw Error(ErrorCode::kInvalidArgument, "valid_times and knowledge_times differ in length");
  }
  const std::size_t n = ts.size();
  JoinResult out;
  out.value.assign(n, std::numeric_limits<double>::quiet_NaN());
  out.valid_time.assign(n, kMinTime);
  out.knowledge_time.assign(n, kMinTime);
  out.found.assign(n, 0);
  if (n == 0) return out;
  const Timestamp tmax = *std::max_element(ts.begin(), ts.end());

  // Sources newest first. Memtable slices are copied once per call so the
  // per-query loop runs the same code for every source.
  std::array<MemRun, 2> mem_runs;
  std::vector<RunView> runs;
  runs.reserve(2 + v.segments.size());
  const std::array<const MemTable*, 2> mems = {v.mem.get(), v.imm.get()};
  for (std::size_t m = 0; m < 2; ++m) {
    if (mems[m] == nullptr) continue;
    MemRun& mr = mem_runs[m];
    mems[m]->collect(s, kMinTime, tmax, seq_, mr.run);
    if (mr.run.empty()) continue;
    mr.tree_upper = MinTreeView::build_upper(mr.run.kt);
    mr.tree = MinTreeView(mr.run.kt, mr.tree_upper);
    RunView r;
    r.vt = mr.run.vt.data();
    r.kt = mr.run.kt.data();
    r.value = mr.run.value.data();
    r.begin = 0;
    r.end = mr.run.size();
    r.tree = tuning_.use_min_tree ? &mr.tree : nullptr;
    runs.push_back(r);
  }
  for (auto it = v.segments.rbegin(); it != v.segments.rend(); ++it) {
    const SegmentDirEntry* e = (*it)->find_series(s);
    if (e != nullptr && e->min_vt <= tmax) runs.push_back((*it)->run(*e, tuning_));
  }
  if (runs.empty()) return out;

  const bool sorted = std::is_sorted(ts.begin(), ts.end());
  std::vector<std::size_t> cursor(runs.size());
  for (std::size_t r = 0; r < runs.size(); ++r) cursor[r] = runs[r].begin;

  for (std::size_t i = 0; i < n; ++i) {
    const Timestamp t = ts[i];
    const Timestamp k = ks[i];
    bool have = false;
    Point best;
    for (std::size_t r = 0; r < runs.size(); ++r) {
      const RunView& run = runs[r];
      std::size_t p;
      if (sorted) {
        p = run.upper_bound_from(cursor[r], t);
        cursor[r] = p;
      } else {
        p = run.upper_bound(t);
      }
      const auto idx = run.rightmost_visible(p, k);
      if (!idx) continue;
      if (!have || key_greater(run.vt[*idx], run.kt[*idx], best)) {
        best = Point{run.vt[*idx], run.kt[*idx], run.value[*idx]};
        have = true;
      }
    }
    if (have) {
      out.value[i] = best.value;
      out.valid_time[i] = best.valid_time;
      out.knowledge_time[i] = best.knowledge_time;
      out.found[i] = 1;
    }
  }
  return out;
}

JoinResult Snapshot::asof_join(SeriesId s, std::span<const Timestamp> query_times,
                               Timestamp knowledge_lag) const {
  std::vector<Timestamp> ks(query_times.size());
  for (std::size_t i = 0; i < ks.size(); ++i) ks[i] = saturating_sub(query_times[i], knowledge_lag);
  return as_of_batch(s, query_times, ks);
}

}  // namespace pitstore
