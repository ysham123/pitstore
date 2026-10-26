#pragma once

// Shared helpers: a brute-force reference model of the query semantics,
// bitwise result comparison, and file helpers for crash simulation.

#include <bit>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "pitstore/store.hpp"

namespace pt {

using pitstore::JoinResult;
using pitstore::Point;
using pitstore::RangeResult;
using pitstore::Record;
using pitstore::SeriesId;
using pitstore::Timestamp;

inline bool same_bits(double a, double b) { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); }

inline bool same_point(const std::optional<Point>& a, const std::optional<Point>& b) {
  if (a.has_value() != b.has_value()) return false;
  if (!a) return true;
  return a->valid_time == b->valid_time && a->knowledge_time == b->knowledge_time &&
         same_bits(a->value, b->value);
}

inline std::string show(const std::optional<Point>& p) {
  if (!p) return "none";
  std::ostringstream os;
  os << "(vt=" << p->valid_time << ", kt=" << p->knowledge_time << ", v=" << p->value << ")";
  return os.str();
}

inline bool same_range(const RangeResult& a, const RangeResult& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a.valid_time[i] != b.valid_time[i] || a.knowledge_time[i] != b.knowledge_time[i] ||
        !same_bits(a.value[i], b.value[i])) {
      return false;
    }
  }
  return true;
}

// The query semantics written as plainly as possible: every query scans every
// record of the series. Ties on (valid_time, knowledge_time) go to the record
// appended last.
class Reference {
 public:
  void append(std::span<const Record> batch) {
    if (batch.empty()) return;
    batches_.emplace_back(seq_ + 1, batch.size());
    for (const Record& r : batch) data_[r.series_id].push_back(Entry{r.valid_time, r.knowledge_time, r.value, ++seq_});
  }

  void drop_last_batch() {
    const std::uint64_t first = batches_.back().first;
    batches_.pop_back();
    for (auto& [s, entries] : data_) {
      std::erase_if(entries, [first](const Entry& e) { return e.seq >= first; });
    }
    seq_ = first - 1;
  }

  std::optional<Point> as_of(SeriesId s, Timestamp t, Timestamp k) const {
    const Entry* best = nullptr;
    for (const Entry& e : series(s)) {
      if (e.vt > t || e.kt > k) continue;
      if (best == nullptr || std::tuple(e.vt, e.kt, e.seq) > std::tuple(best->vt, best->kt, best->seq)) best = &e;
    }
    if (best == nullptr) return std::nullopt;
    return Point{best->vt, best->kt, best->v};
  }

  RangeResult range(SeriesId s, Timestamp t0, Timestamp t1, Timestamp k) const {
    std::map<Timestamp, const Entry*> best;
    for (const Entry& e : series(s)) {
      if (e.vt < t0 || e.vt > t1 || e.kt > k) continue;
      const Entry*& b = best[e.vt];
      if (b == nullptr || std::tuple(e.kt, e.seq) > std::tuple(b->kt, b->seq)) b = &e;
    }
    RangeResult out;
    for (const auto& [vt, e] : best) push(out, *e);
    return out;
  }

  RangeResult history(SeriesId s, Timestamp t0, Timestamp t1, Timestamp k) const {
    std::map<std::pair<Timestamp, Timestamp>, const Entry*> best;
    for (const Entry& e : series(s)) {
      if (e.vt < t0 || e.vt > t1 || e.kt > k) continue;
      const Entry*& b = best[{e.vt, e.kt}];
      if (b == nullptr || e.seq > b->seq) b = &e;
    }
    RangeResult out;
    for (const auto& [key, e] : best) push(out, *e);
    return out;
  }

  std::size_t record_count() const {
    std::size_t n = 0;
    for (const auto& [s, e] : data_) n += e.size();
    return n;
  }

 private:
  struct Entry {
    Timestamp vt;
    Timestamp kt;
    double v;
    std::uint64_t seq;
  };

  const std::vector<Entry>& series(SeriesId s) const {
    static const std::vector<Entry> empty;
    const auto it = data_.find(s);
    return it == data_.end() ? empty : it->second;
  }

  static void push(RangeResult& out, const Entry& e) {
    out.valid_time.push_back(e.vt);
    out.knowledge_time.push_back(e.kt);
    out.value.push_back(e.v);
  }

  std::map<SeriesId, std::vector<Entry>> data_;
  std::vector<std::pair<std::uint64_t, std::size_t>> batches_;
  std::uint64_t seq_ = 0;
};

// Copies a store directory as a crash would leave it: every byte written so
// far, because all writes go straight to the kernel.
inline void copy_dir(const std::filesystem::path& from, const std::filesystem::path& to) {
  std::filesystem::remove_all(to);
  std::filesystem::copy(from, to, std::filesystem::copy_options::recursive);
}

inline pitstore::Options test_options() {
  pitstore::Options o;
  o.fsync = false;  // crash tests copy files; durability against power loss is not under test
  return o;
}

}  // namespace pt
