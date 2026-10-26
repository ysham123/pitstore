#include "wal.hpp"

#include <fcntl.h>

#include <cstring>

#include "pitstore/crc32c.hpp"
#include "pitstore/error.hpp"

namespace pitstore {
namespace {

constexpr char kWalMagic[8] = {'P', 'I', 'T', 'W', 'A', 'L', '0', '1'};

template <class T>
void put(std::byte*& p, T v) noexcept {
  std::memcpy(p, &v, sizeof v);
  p += sizeof v;
}

template <class T>
T get(const std::byte* p) noexcept {
  T v;
  std::memcpy(&v, p, sizeof v);
  return v;
}

std::uint32_t record_crc(const std::byte* length_field, const std::byte* payload,
                         std::size_t payload_len) noexcept {
  return crc32c::extend(crc32c::value(length_field, 4), payload, payload_len);
}

}  // namespace

const char* to_string(WalStop stop) noexcept {
  switch (stop) {
    case WalStop::kCleanEnd: return "clean end";
    case WalStop::kTornHeader: return "torn file header";
    case WalStop::kBadFileHeader: return "bad file header";
    case WalStop::kTruncatedRecord: return "truncated record";
    case WalStop::kBadLength: return "bad record length";
    case WalStop::kChecksumMismatch: return "checksum mismatch";
    case WalStop::kBadPayload: return "malformed payload";
    case WalStop::kSequenceGap: return "sequence gap";
  }
  return "unknown";
}

std::array<std::byte, kWalFileHeaderSize> encode_wal_file_header() {
  std::array<std::byte, kWalFileHeaderSize> h{};
  std::byte* p = h.data();
  std::memcpy(p, kWalMagic, sizeof kWalMagic);
  p += sizeof kWalMagic;
  put<std::uint32_t>(p, kWalFormatVersion);
  put<std::uint32_t>(p, crc32c::mask(crc32c::value(h.data(), 12)));
  return h;
}

void encode_wal_record(std::uint64_t first_seq, std::span<const Record> batch,
                       std::vector<std::byte>& out) {
  const std::uint64_t payload = kWalBatchHeaderSize + kWalEntryBytes * batch.size();
  if (batch.empty() || payload > kWalMaxPayload) {
    throw Error(ErrorCode::kInvalidArgument, "WAL batch size out of range");
  }
  const std::size_t start = out.size();
  out.resize(start + kWalRecordHeaderSize + payload);
  std::byte* const rec = out.data() + start;
  std::byte* p = rec + kWalRecordHeaderSize;
  put<std::uint64_t>(p, first_seq);
  put<std::uint32_t>(p, static_cast<std::uint32_t>(batch.size()));
  put<std::uint32_t>(p, 0);
  for (const Record& r : batch) {
    put<std::uint32_t>(p, r.series_id);
    put<std::int64_t>(p, r.valid_time);
    put<std::int64_t>(p, r.knowledge_time);
    put<double>(p, r.value);
  }
  std::byte* h = rec;
  put<std::uint32_t>(h, static_cast<std::uint32_t>(payload));
  const std::uint32_t crc = record_crc(rec, rec + kWalRecordHeaderSize, payload);
  put<std::uint32_t>(h, crc32c::mask(crc));
}

WalWriter::WalWriter(std::filesystem::path path, detail::FileHandle file, SyncMode mode,
                     std::uint64_t sync_bytes, bool durable, std::uint64_t size)
    : path_(std::move(path)),
      file_(std::move(file)),
      mode_(mode),
      sync_bytes_(sync_bytes),
      durable_(durable),
      size_(size) {}

WalWriter WalWriter::create(const std::filesystem::path& path, SyncMode mode,
                            std::uint64_t sync_bytes, bool durable) {
  detail::FileHandle f =
      detail::FileHandle::open(path, O_WRONLY | O_CREAT | O_EXCL | O_APPEND);
  const auto header = encode_wal_file_header();
  f.write_all(header.data(), header.size());
  if (durable) {
    f.sync_all();
    detail::fsync_directory(path.parent_path());
  }
  return WalWriter(path, std::move(f), mode, sync_bytes, durable, header.size());
}

void WalWriter::append(std::uint64_t first_seq, std::span<const Record> batch) {
  buffer_.clear();
  encode_wal_record(first_seq, batch, buffer_);
  file_.write_all(buffer_.data(), buffer_.size());
  size_ += buffer_.size();
  appended_ += buffer_.size();
  unsynced_ += buffer_.size();
  if (mode_ == SyncMode::kEveryBatch ||
      (mode_ == SyncMode::kBatched && unsynced_ >= sync_bytes_)) {
    sync();
  }
}

void WalWriter::sync() {
  if (unsynced_ == 0) return;
  if (durable_) {
    file_.sync_data();
    ++syncs_;
  }
  unsynced_ = 0;
}

void WalWriter::close() {
  if (!file_.valid()) return;
  sync();
  file_.close();
}

WalReplayResult replay_wal(const std::filesystem::path& path,
                           std::optional<std::uint64_t> expected_first_seq, const WalBatchFn& fn) {
  WalReplayResult res;
  const detail::MappedFile map = detail::MappedFile::open_readonly(path);
  const std::byte* const base = map.data();
  const std::uint64_t size = map.size();
  res.file_bytes = size;
  res.next_seq = expected_first_seq.value_or(0);

  if (size < kWalFileHeaderSize) {
    res.stop = WalStop::kTornHeader;
    return res;
  }
  const auto expected_header = encode_wal_file_header();
  if (std::memcmp(base, expected_header.data(), kWalFileHeaderSize) != 0) {
    res.stop = WalStop::kBadFileHeader;
    return res;
  }

  std::optional<std::uint64_t> next = expected_first_seq;
  std::vector<Record> batch;
  std::uint64_t pos = kWalFileHeaderSize;
  res.valid_bytes = pos;

  while (true) {
    if (pos == size) {
      res.stop = WalStop::kCleanEnd;
      break;
    }
    if (size - pos < kWalRecordHeaderSize) {
      res.stop = WalStop::kTruncatedRecord;
      break;
    }
    const std::byte* const rec = base + pos;
    const auto len = get<std::uint32_t>(rec);
    const auto stored_crc = get<std::uint32_t>(rec + 4);
    if (len < kWalBatchHeaderSize + kWalEntryBytes || len > kWalMaxPayload ||
        (len - kWalBatchHeaderSize) % kWalEntryBytes != 0) {
      res.stop = WalStop::kBadLength;
      break;
    }
    if (size - pos - kWalRecordHeaderSize < len) {
      res.stop = WalStop::kTruncatedRecord;
      break;
    }
    const std::byte* const payload = rec + kWalRecordHeaderSize;
    if (crc32c::mask(record_crc(rec, payload, len)) != stored_crc) {
      res.stop = WalStop::kChecksumMismatch;
      break;
    }
    const auto first_seq = get<std::uint64_t>(payload);
    const auto count = get<std::uint32_t>(payload + 8);
    const auto reserved = get<std::uint32_t>(payload + 12);
    if (reserved != 0 || count == 0 ||
        kWalBatchHeaderSize + std::uint64_t{count} * kWalEntryBytes != len) {
      res.stop = WalStop::kBadPayload;
      break;
    }
    if (next.has_value() && first_seq != *next) {
      res.stop = WalStop::kSequenceGap;
      break;
    }
    batch.resize(count);
    const std::byte* p = payload + kWalBatchHeaderSize;
    for (std::uint32_t i = 0; i < count; ++i, p += kWalEntryBytes) {
      batch[i].series_id = get<std::uint32_t>(p);
      batch[i].valid_time = get<std::int64_t>(p + 4);
      batch[i].knowledge_time = get<std::int64_t>(p + 12);
      batch[i].value = get<double>(p + 20);
    }
    fn(first_seq, std::span<const Record>(batch));
    next = first_seq + count;
    res.next_seq = *next;
    ++res.batches;
    res.records += count;
    pos += kWalRecordHeaderSize + len;
    res.valid_bytes = pos;
  }
  return res;
}

}  // namespace pitstore
