#include "segment.hpp"

#include <fcntl.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <tuple>

#include "pitstore/crc32c.hpp"
#include "pitstore/error.hpp"

namespace pitstore {
namespace {

constexpr char kSegmentMagic[8] = {'P', 'I', 'T', 'S', 'E', 'G', '0', '1'};

enum Section : std::size_t {
  kSecSeries,
  kSecValidTime,
  kSecKnowledgeTime,
  kSecValue,
  kSecDirectory,
  kSecFence,
  kSecTree,
  kSectionCount,
};

constexpr const char* kSectionNames[kSectionCount] = {
    "series_id", "valid_time", "knowledge_time", "value", "directory", "fence", "min tree"};

constexpr std::size_t kSectionTableOffset = 48;
constexpr std::size_t kSectionDescSize = 24;
constexpr std::size_t kHeaderCrcOffset = 252;
static_assert(kSectionTableOffset + kSectionCount * kSectionDescSize <= kHeaderCrcOffset);

struct SectionDesc {
  std::uint64_t offset = 0;
  std::uint64_t length = 0;
  std::uint32_t crc = 0;
};

template <class T>
void put_at(std::byte* base, std::size_t off, T v) noexcept {
  std::memcpy(base + off, &v, sizeof v);
}

template <class T>
T get_at(const std::byte* base, std::size_t off) noexcept {
  T v;
  std::memcpy(&v, base + off, sizeof v);
  return v;
}

constexpr std::uint64_t align64(std::uint64_t x) noexcept { return (x + 63) & ~std::uint64_t{63}; }

std::uint32_t masked_crc(const void* data, std::size_t n) noexcept {
  return crc32c::mask(crc32c::value(data, n));
}

template <class T>
std::span<const T> section_span(const std::byte* base, const SectionDesc& d) noexcept {
  // Sections are 64-byte aligned within a page-aligned mapping.
  return {reinterpret_cast<const T*>(base + d.offset), static_cast<std::size_t>(d.length / sizeof(T))};
}

}  // namespace

std::uint64_t Segment::write(const std::filesystem::path& path, const Columns& c, bool durable) {
  const std::size_t n = c.size();
  if (n == 0) throw Error(ErrorCode::kInvalidArgument, "cannot write an empty segment");
  if (c.series.size() != n || c.kt.size() != n || c.value.size() != n) {
    throw Error(ErrorCode::kInvalidArgument, "segment columns have different lengths");
  }
  for (std::size_t i = 1; i < n; ++i) {
    if (!(c.key(i - 1) < c.key(i))) {
      throw Error(ErrorCode::kInvalidArgument,
                  "segment input must be sorted by (series, valid_time, knowledge_time) with "
                  "unique keys");
    }
  }

  std::vector<SegmentDirEntry> dir;
  for (std::size_t b = 0, i = 1; i <= n; ++i) {
    if (i == n || c.series[i] != c.series[b]) {
      dir.push_back(SegmentDirEntry{c.series[b], 0, b, i, c.vt[b], c.vt[i - 1]});
      b = i;
    }
  }
  const std::vector<Timestamp> fence = build_fence(c.vt);
  const std::vector<Timestamp> tree = MinTreeView::build_upper(c.kt);

  struct Source {
    const void* data;
    std::size_t bytes;
  };
  const std::array<Source, kSectionCount> src = {{
      {c.series.data(), n * sizeof(SeriesId)},
      {c.vt.data(), n * sizeof(Timestamp)},
      {c.kt.data(), n * sizeof(Timestamp)},
      {c.value.data(), n * sizeof(double)},
      {dir.data(), dir.size() * sizeof(SegmentDirEntry)},
      {fence.data(), fence.size() * sizeof(Timestamp)},
      {tree.data(), tree.size() * sizeof(Timestamp)},
  }};

  std::array<SectionDesc, kSectionCount> desc{};
  std::uint64_t off = kSegmentHeaderSize;
  for (std::size_t s = 0; s < kSectionCount; ++s) {
    off = align64(off);
    desc[s] = SectionDesc{off, src[s].bytes, masked_crc(src[s].data, src[s].bytes)};
    off += src[s].bytes;
  }
  const std::uint64_t file_size = off;

  std::array<std::byte, kSegmentHeaderSize> h{};
  std::memcpy(h.data(), kSegmentMagic, sizeof kSegmentMagic);
  put_at<std::uint32_t>(h.data(), 8, kSegmentFormatVersion);
  put_at<std::uint32_t>(h.data(), 12, static_cast<std::uint32_t>(kSegmentHeaderSize));
  put_at<std::uint64_t>(h.data(), 16, n);
  put_at<std::uint64_t>(h.data(), 24, dir.size());
  put_at<std::uint32_t>(h.data(), 32, static_cast<std::uint32_t>(kFenceStride));
  put_at<std::uint32_t>(h.data(), 36, static_cast<std::uint32_t>(kMinTreeFanout));
  put_at<std::uint64_t>(h.data(), 40, file_size);
  for (std::size_t s = 0; s < kSectionCount; ++s) {
    const std::size_t base = kSectionTableOffset + s * kSectionDescSize;
    put_at<std::uint64_t>(h.data(), base, desc[s].offset);
    put_at<std::uint64_t>(h.data(), base + 8, desc[s].length);
    put_at<std::uint32_t>(h.data(), base + 16, desc[s].crc);
  }
  put_at<std::uint32_t>(h.data(), kHeaderCrcOffset, masked_crc(h.data(), kHeaderCrcOffset));

  std::filesystem::path tmp = path;
  tmp += ".tmp";
  {
    detail::FileHandle f = detail::FileHandle::open(tmp, O_WRONLY | O_CREAT | O_TRUNC);
    f.write_all(h.data(), h.size());
    std::uint64_t written = h.size();
    static constexpr std::array<std::byte, 64> kZeros{};
    for (std::size_t s = 0; s < kSectionCount; ++s) {
      f.write_all(kZeros.data(), desc[s].offset - written);
      f.write_all(src[s].data, src[s].bytes);
      written = desc[s].offset + src[s].bytes;
    }
    if (durable) f.sync_all();
    f.close();
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) detail::throw_io("rename " + tmp.string(), errno);
  if (durable) detail::fsync_directory(path.parent_path());
  return file_size;
}

Segment::Segment(PrivateTag, detail::MappedFile map, std::uint64_t number)
    : map_(std::move(map)), number_(number) {}

std::shared_ptr<const Segment> Segment::open(const std::filesystem::path& path, std::uint64_t number,
                                             bool verify_columns) {
  auto seg = std::make_shared<Segment>(PrivateTag{}, detail::MappedFile::open_readonly(path), number);
  seg->parse_and_verify(path, verify_columns);
  return seg;
}

void Segment::parse_and_verify(const std::filesystem::path& path, bool verify_columns) {
  const auto corrupt = [&](const std::string& why) {
    return Error(ErrorCode::kCorruption, path.string() + ": " + why);
  };
  const std::byte* const base = map_.data();
  const std::uint64_t size = map_.size();
  if (size < kSegmentHeaderSize) throw corrupt("file is shorter than the segment header");
  if (std::memcmp(base, kSegmentMagic, sizeof kSegmentMagic) != 0) throw corrupt("bad magic");
  if (get_at<std::uint32_t>(base, kHeaderCrcOffset) != masked_crc(base, kHeaderCrcOffset)) {
    throw corrupt("header checksum mismatch");
  }
  if (get_at<std::uint32_t>(base, 8) != kSegmentFormatVersion) throw corrupt("unsupported version");
  if (get_at<std::uint32_t>(base, 12) != kSegmentHeaderSize) throw corrupt("bad header size");
  if (get_at<std::uint32_t>(base, 32) != kFenceStride) throw corrupt("unsupported fence stride");
  if (get_at<std::uint32_t>(base, 36) != kMinTreeFanout) throw corrupt("unsupported tree fanout");
  if (get_at<std::uint64_t>(base, 40) != size) throw corrupt("file size does not match header");

  const auto rows = get_at<std::uint64_t>(base, 16);
  const auto series_count = get_at<std::uint64_t>(base, 24);
  if (rows == 0 || rows > size / 28) throw corrupt("bad row count");
  if (series_count == 0 || series_count > rows) throw corrupt("bad series count");
  rows_ = rows;

  const std::array<std::uint64_t, kSectionCount> expected_len = {
      rows * sizeof(SeriesId),
      rows * sizeof(Timestamp),
      rows * sizeof(Timestamp),
      rows * sizeof(double),
      series_count * sizeof(SegmentDirEntry),
      ((rows + kFenceStride - 1) / kFenceStride) * sizeof(Timestamp),
      MinTreeView::upper_size(rows) * sizeof(Timestamp),
  };
  std::array<SectionDesc, kSectionCount> desc{};
  for (std::size_t s = 0; s < kSectionCount; ++s) {
    const std::size_t at = kSectionTableOffset + s * kSectionDescSize;
    desc[s].offset = get_at<std::uint64_t>(base, at);
    desc[s].length = get_at<std::uint64_t>(base, at + 8);
    desc[s].crc = get_at<std::uint32_t>(base, at + 16);
    const std::string name = kSectionNames[s];
    if (get_at<std::uint32_t>(base, at + 20) != 0) throw corrupt(name + " descriptor reserved bits set");
    if (desc[s].offset % 64 != 0 || desc[s].offset < kSegmentHeaderSize || desc[s].offset > size ||
        desc[s].length > size - desc[s].offset) {
      throw corrupt(name + " section is out of bounds");
    }
    if (desc[s].length != expected_len[s]) throw corrupt(name + " section has the wrong length");
    const bool always = s >= kSecDirectory;
    if ((always || verify_columns) &&
        masked_crc(base + desc[s].offset, desc[s].length) != desc[s].crc) {
      throw corrupt(name + " section checksum mismatch");
    }
  }

  series_ = section_span<SeriesId>(base, desc[kSecSeries]);
  vt_ = section_span<Timestamp>(base, desc[kSecValidTime]);
  kt_ = section_span<Timestamp>(base, desc[kSecKnowledgeTime]);
  value_ = section_span<double>(base, desc[kSecValue]);
  dir_ = section_span<SegmentDirEntry>(base, desc[kSecDirectory]);
  fence_ = section_span<Timestamp>(base, desc[kSecFence]);
  tree_upper_ = section_span<Timestamp>(base, desc[kSecTree]);

  // Structural checks on the directory: queries index the columns through it,
  // so it must never point outside them even if column checksums are skipped.
  if (dir_.front().begin != 0 || dir_.back().end != rows) throw corrupt("directory does not cover the rows");
  for (std::size_t i = 0; i < dir_.size(); ++i) {
    const SegmentDirEntry& e = dir_[i];
    if (e.reserved != 0 || e.begin >= e.end || e.min_vt > e.max_vt) throw corrupt("bad directory entry");
    if (i > 0 && (e.begin != dir_[i - 1].end || e.series_id <= dir_[i - 1].series_id)) {
      throw corrupt("directory entries are not contiguous and sorted");
    }
    if (verify_columns) {
      if (vt_[e.begin] != e.min_vt || vt_[e.end - 1] != e.max_vt) {
        throw corrupt("directory valid time bounds disagree with the column");
      }
    }
  }
  tree_ = MinTreeView(kt_, tree_upper_);
}

const SegmentDirEntry* Segment::find_series(SeriesId series) const noexcept {
  const auto it = std::lower_bound(dir_.begin(), dir_.end(), series,
                                   [](const SegmentDirEntry& e, SeriesId s) { return e.series_id < s; });
  if (it == dir_.end() || it->series_id != series) return nullptr;
  return &*it;
}

RunView Segment::run(const SegmentDirEntry& e, const QueryTuning& tuning) const noexcept {
  RunView r;
  r.vt = vt_.data();
  r.kt = kt_.data();
  r.value = value_.data();
  r.begin = static_cast<std::size_t>(e.begin);
  r.end = static_cast<std::size_t>(e.end);
  r.tree = tuning.use_min_tree ? &tree_ : nullptr;
  if (tuning.use_fence_index) {
    r.fence = fence_.data();
    r.fence_size = fence_.size();
  }
  return r;
}

std::optional<Point> Segment::as_of(SeriesId series, Timestamp t, Timestamp k,
                                    const QueryTuning& tuning) const {
  const SegmentDirEntry* e = find_series(series);
  if (e == nullptr || t < e->min_vt) return std::nullopt;
  const RunView r = run(*e, tuning);
  const std::size_t p = t >= e->max_vt ? r.end : r.upper_bound(t);
  const auto i = r.rightmost_visible(p, k);
  if (!i) return std::nullopt;
  return Point{vt_[*i], kt_[*i], value_[*i]};
}

void Segment::validate() const {
  const auto fail = [&](const std::string& why) {
    return Error(ErrorCode::kCorruption, "segment " + std::to_string(number_) + ": " + why);
  };
  for (std::size_t i = 1; i < rows_; ++i) {
    const auto a = std::tuple(series_[i - 1], vt_[i - 1], kt_[i - 1]);
    const auto b = std::tuple(series_[i], vt_[i], kt_[i]);
    if (!(a < b)) throw fail("rows not strictly sorted at " + std::to_string(i));
  }
  for (const SegmentDirEntry& e : dir_) {
    for (std::uint64_t i = e.begin; i < e.end; ++i) {
      if (series_[i] != e.series_id) throw fail("series column disagrees with directory");
    }
    if (vt_[e.begin] != e.min_vt || vt_[e.end - 1] != e.max_vt) throw fail("bad valid time bounds");
  }
  const std::vector<Timestamp> fence = build_fence(vt_);
  if (!std::equal(fence.begin(), fence.end(), fence_.begin(), fence_.end())) throw fail("fence mismatch");
  const std::vector<Timestamp> tree = MinTreeView::build_upper(kt_);
  if (!std::equal(tree.begin(), tree.end(), tree_upper_.begin(), tree_upper_.end())) {
    throw fail("min tree mismatch");
  }
}

}  // namespace pitstore
