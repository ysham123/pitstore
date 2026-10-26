#pragma once

#include <cstddef>
#include <tuple>
#include <vector>

#include "pitstore/types.hpp"

namespace pitstore {

// Struct-of-arrays buffer of records, the in-memory form of a segment.
struct Columns {
  std::vector<SeriesId> series;
  std::vector<Timestamp> vt;
  std::vector<Timestamp> kt;
  std::vector<double> value;

  std::size_t size() const noexcept { return vt.size(); }
  bool empty() const noexcept { return vt.empty(); }

  void reserve(std::size_t n) {
    series.reserve(n);
    vt.reserve(n);
    kt.reserve(n);
    value.reserve(n);
  }

  void push_back(SeriesId s, Timestamp v, Timestamp k, double x) {
    series.push_back(s);
    vt.push_back(v);
    kt.push_back(k);
    value.push_back(x);
  }

  Record at(std::size_t i) const { return Record{series[i], vt[i], kt[i], value[i]}; }

  auto key(std::size_t i) const { return std::tuple(series[i], vt[i], kt[i]); }
};

}  // namespace pitstore
