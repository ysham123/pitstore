#pragma once

#include <cstddef>
#include <cstdint>

// CRC32C (Castagnoli polynomial 0x1EDC6F41, reflected form 0x82F63B78), the
// checksum used by iSCSI (RFC 3720), ext4 metadata and many storage engines.
// Two implementations are provided and tested against each other: a portable
// slicing-by-8 table version and one that uses the SSE4.2 crc32 instruction,
// chosen at runtime.
namespace pitstore::crc32c {

// Returns the CRC32C of the concatenation of the bytes that produced `crc` and
// data[0, n). extend(0, data, n) is the CRC of data alone.
std::uint32_t extend(std::uint32_t crc, const void* data, std::size_t n) noexcept;

inline std::uint32_t value(const void* data, std::size_t n) noexcept { return extend(0, data, n); }

// Table-driven implementation, always available.
std::uint32_t extend_portable(std::uint32_t crc, const void* data, std::size_t n) noexcept;

// Hardware implementation; falls back to the portable one when the CPU lacks
// SSE4.2 or the build target is not x86-64.
std::uint32_t extend_hardware(std::uint32_t crc, const void* data, std::size_t n) noexcept;

bool hardware_available() noexcept;

// Stored checksums are masked so that computing the CRC of a buffer that
// itself contains CRCs does not produce degenerate results (the scheme used by
// LevelDB's log format).
constexpr std::uint32_t kMaskDelta = 0xa282ead8u;

constexpr std::uint32_t mask(std::uint32_t crc) noexcept {
  return ((crc >> 15) | (crc << 17)) + kMaskDelta;
}

constexpr std::uint32_t unmask(std::uint32_t masked) noexcept {
  const std::uint32_t rot = masked - kMaskDelta;
  return (rot >> 17) | (rot << 15);
}

}  // namespace pitstore::crc32c
