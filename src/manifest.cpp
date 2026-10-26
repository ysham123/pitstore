#include "manifest.hpp"

#include <charconv>
#include <cstdio>
#include <cstring>
#include <string_view>

#include "file_util.hpp"
#include "pitstore/crc32c.hpp"
#include "pitstore/error.hpp"

namespace pitstore {
namespace {

constexpr char kManifestMagic[8] = {'P', 'I', 'T', 'M', 'A', 'N', '0', '1'};
constexpr std::uint32_t kManifestVersion = 1;
constexpr std::size_t kFixedSize = 40;

std::string numbered_name(const char* prefix, std::uint64_t number, const char* suffix) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%s%020llu%s", prefix, static_cast<unsigned long long>(number), suffix);
  return buf;
}

std::optional<std::uint64_t> parse_numbered(const std::string& name, std::string_view prefix,
                                            std::string_view suffix) {
  if (name.size() != prefix.size() + 20 + suffix.size()) return std::nullopt;
  if (name.compare(0, prefix.size(), prefix) != 0) return std::nullopt;
  if (name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) return std::nullopt;
  std::uint64_t v = 0;
  const char* first = name.data() + prefix.size();
  const char* last = first + 20;
  const auto [ptr, ec] = std::from_chars(first, last, v);
  if (ec != std::errc() || ptr != last) return std::nullopt;
  return v;
}

template <class T>
void put(std::vector<std::byte>& out, T v) {
  const std::size_t at = out.size();
  out.resize(at + sizeof v);
  std::memcpy(out.data() + at, &v, sizeof v);
}

template <class T>
T get(const std::vector<std::byte>& in, std::size_t at) {
  T v;
  std::memcpy(&v, in.data() + at, sizeof v);
  return v;
}

}  // namespace

std::string segment_file_name(std::uint64_t number) { return numbered_name("seg-", number, ".pst"); }
std::string wal_file_name(std::uint64_t number) { return numbered_name("wal-", number, ".log"); }

std::optional<std::uint64_t> parse_segment_file_name(const std::string& name) {
  return parse_numbered(name, "seg-", ".pst");
}
std::optional<std::uint64_t> parse_wal_file_name(const std::string& name) {
  return parse_numbered(name, "wal-", ".log");
}

std::vector<std::byte> encode_manifest(const Manifest& m) {
  std::vector<std::byte> out;
  out.resize(sizeof kManifestMagic);
  std::memcpy(out.data(), kManifestMagic, sizeof kManifestMagic);
  put<std::uint32_t>(out, kManifestVersion);
  put<std::uint32_t>(out, static_cast<std::uint32_t>(m.segments.size()));
  put<std::uint64_t>(out, m.next_file_number);
  put<std::uint64_t>(out, m.log_number);
  put<std::uint64_t>(out, m.last_sequence);
  for (std::uint64_t s : m.segments) put<std::uint64_t>(out, s);
  put<std::uint32_t>(out, crc32c::mask(crc32c::value(out.data(), out.size())));
  return out;
}

Manifest decode_manifest(const std::vector<std::byte>& in) {
  const auto corrupt = [](const char* why) { return Error(ErrorCode::kCorruption, std::string("MANIFEST: ") + why); };
  if (in.size() < kFixedSize + 4) throw corrupt("file too short");
  if (std::memcmp(in.data(), kManifestMagic, sizeof kManifestMagic) != 0) throw corrupt("bad magic");
  const auto stored = get<std::uint32_t>(in, in.size() - 4);
  if (crc32c::mask(crc32c::value(in.data(), in.size() - 4)) != stored) throw corrupt("checksum mismatch");
  if (get<std::uint32_t>(in, 8) != kManifestVersion) throw corrupt("unsupported version");
  const auto count = get<std::uint32_t>(in, 12);
  if (in.size() != kFixedSize + std::size_t{count} * 8 + 4) throw corrupt("length does not match segment count");
  Manifest m;
  m.next_file_number = get<std::uint64_t>(in, 16);
  m.log_number = get<std::uint64_t>(in, 24);
  m.last_sequence = get<std::uint64_t>(in, 32);
  m.segments.reserve(count);
  for (std::uint32_t i = 0; i < count; ++i) m.segments.push_back(get<std::uint64_t>(in, kFixedSize + 8 * i));
  for (std::uint64_t s : m.segments) {
    if (s >= m.next_file_number) throw corrupt("segment number beyond next file number");
  }
  return m;
}

std::optional<Manifest> read_manifest(const std::filesystem::path& dir) {
  const std::filesystem::path p = dir / kManifestName;
  std::error_code ec;
  if (!std::filesystem::exists(p, ec)) {
    if (ec) detail::throw_io("stat " + p.string(), ec.value());
    return std::nullopt;
  }
  return decode_manifest(detail::read_file(p));
}

void write_manifest(const std::filesystem::path& dir, const Manifest& m, bool durable) {
  const std::vector<std::byte> bytes = encode_manifest(m);
  detail::write_file_atomic(dir / kManifestName, bytes, durable);
}

}  // namespace pitstore
