#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "memtable.hpp"
#include "pitstore/options.hpp"
#include "pitstore/types.hpp"
#include "segment.hpp"

namespace pitstore::detail {

// The set of sources a reader consults. Replaced (never mutated) by the
// writer with every reader slot locked; readers use it under their slot or
// keep it alive through a Snapshot's shared_ptr.
//
//   mem       receives appends; readers filter it by snapshot sequence
//   imm       the previous memtable while it is being written to a segment
//   segments  immutable files, oldest first; newer sources win exact-key ties
struct Version {
  std::shared_ptr<MemTable> mem;
  std::shared_ptr<const MemTable> imm;
  std::vector<std::shared_ptr<const Segment>> segments;
};

// as_of over every source of a version, newest source first.
std::optional<Point> point_as_of(const Version& v, std::uint64_t seq, const QueryTuning& tuning, SeriesId s,
                                 Timestamp t, Timestamp k);

}  // namespace pitstore::detail
