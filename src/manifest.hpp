#pragma once

// MANIFEST: the single source of truth for which files make up the store.
// Rewritten atomically (temporary file + rename) after every flush and
// compaction.
//
//   [0, 8)    magic "PITMAN01"
//   [8, 12)   u32 format version (1)
//   [12, 16)  u32 segment count m
//   [16, 24)  u64 next file number
//   [24, 32)  u64 log number: write-ahead logs numbered below this are obsolete
//   [32, 40)  u64 last sequence number contained in the segments
//   [40, 40+8m)  u64 segment file numbers, oldest first
//   then      u32 masked CRC32C of everything before it

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace pitstore {

struct Manifest {
  std::uint64_t next_file_number = 1;
  std::uint64_t log_number = 0;
  std::uint64_t last_sequence = 0;
  std::vector<std::uint64_t> segments;  // oldest first
};

inline constexpr const char* kManifestName = "MANIFEST";
inline constexpr const char* kLockName = "LOCK";

std::string segment_file_name(std::uint64_t number);
std::string wal_file_name(std::uint64_t number);
// Parses "seg-%020llu.pst" / "wal-%020llu.log"; nullopt for any other name.
std::optional<std::uint64_t> parse_segment_file_name(const std::string& name);
std::optional<std::uint64_t> parse_wal_file_name(const std::string& name);

std::vector<std::byte> encode_manifest(const Manifest& m);
// Throws ErrorCode::kCorruption on any validation failure.
Manifest decode_manifest(const std::vector<std::byte>& bytes);

// nullopt if the file does not exist.
std::optional<Manifest> read_manifest(const std::filesystem::path& dir);
void write_manifest(const std::filesystem::path& dir, const Manifest& m, bool durable);

}  // namespace pitstore
