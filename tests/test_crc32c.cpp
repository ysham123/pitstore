#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "harness.hpp"
#include "pitstore/crc32c.hpp"

namespace {

using namespace pitstore;

struct Vector {
  std::string name;
  std::vector<unsigned char> data;
  std::uint32_t crc;
};

std::vector<Vector> known_vectors() {
  std::vector<Vector> v;
  v.push_back({"empty", {}, 0x00000000u});
  {
    const char* s = "123456789";  // standard CRC check string
    v.push_back({"check string", std::vector<unsigned char>(s, s + 9), 0xE3069283u});
  }
  // RFC 3720 (iSCSI) appendix B.4 test vectors.
  v.push_back({"32 zero bytes", std::vector<unsigned char>(32, 0x00), 0x8A9136AAu});
  v.push_back({"32 0xFF bytes", std::vector<unsigned char>(32, 0xFF), 0x62A8AB43u});
  {
    std::vector<unsigned char> d(32);
    for (int i = 0; i < 32; ++i) d[i] = static_cast<unsigned char>(i);
    v.push_back({"32 ascending bytes", d, 0x46DD794Eu});
  }
  {
    std::vector<unsigned char> d(32);
    for (int i = 0; i < 32; ++i) d[i] = static_cast<unsigned char>(31 - i);
    v.push_back({"32 descending bytes", d, 0x113FDB5Cu});
  }
  v.push_back({"iSCSI read command PDU",
               {0x01, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00,
                0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x18, 0x28, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
               0xD9963A56u});
  return v;
}

}  // namespace

TEST_CASE(crc32c_known_vectors) {
  for (const Vector& v : known_vectors()) {
    CHECK_EQ(crc32c::extend_portable(0, v.data.data(), v.data.size()), v.crc);
    CHECK_EQ(crc32c::extend_hardware(0, v.data.data(), v.data.size()), v.crc);
    CHECK_EQ(crc32c::value(v.data.data(), v.data.size()), v.crc);
  }
}

TEST_CASE(crc32c_extend_is_concatenation) {
  const std::string a = "hello ";
  const std::string b = "world";
  const std::string ab = a + b;
  CHECK_EQ(crc32c::extend(crc32c::value(a.data(), a.size()), b.data(), b.size()),
           crc32c::value(ab.data(), ab.size()));
  std::mt19937_64 rng(pt::base_seed());
  std::vector<unsigned char> buf(4096);
  for (auto& c : buf) c = static_cast<unsigned char>(rng());
  const std::uint32_t whole = crc32c::value(buf.data(), buf.size());
  for (std::size_t split = 0; split <= buf.size(); split += 37) {
    const std::uint32_t head = crc32c::value(buf.data(), split);
    CHECK_EQ(crc32c::extend(head, buf.data() + split, buf.size() - split), whole);
    CHECK_EQ(crc32c::extend_portable(crc32c::extend_portable(0, buf.data(), split), buf.data() + split,
                                     buf.size() - split),
             whole);
  }
}

TEST_CASE(crc32c_hardware_matches_portable) {
  std::mt19937_64 rng(pt::base_seed() + 1);
  std::vector<unsigned char> buf(10000);
  for (auto& c : buf) c = static_cast<unsigned char>(rng());
  for (int i = 0; i < 2000; ++i) {
    const std::size_t off = rng() % 64;  // exercise unaligned starts
    const std::size_t len = rng() % (buf.size() - off);
    const std::uint32_t seed = static_cast<std::uint32_t>(rng());
    CHECK_EQ(crc32c::extend_hardware(seed, buf.data() + off, len),
             crc32c::extend_portable(seed, buf.data() + off, len));
  }
}

TEST_CASE(crc32c_detects_every_single_bit_flip) {
  std::vector<unsigned char> buf(64);
  for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<unsigned char>(i * 7 + 3);
  const std::uint32_t good = crc32c::value(buf.data(), buf.size());
  for (std::size_t byte = 0; byte < buf.size(); ++byte) {
    for (int bit = 0; bit < 8; ++bit) {
      buf[byte] ^= static_cast<unsigned char>(1u << bit);
      CHECK(crc32c::value(buf.data(), buf.size()) != good);
      buf[byte] ^= static_cast<unsigned char>(1u << bit);
    }
  }
}

TEST_CASE(crc32c_mask_round_trip) {
  std::mt19937 rng(7);
  for (int i = 0; i < 1000; ++i) {
    const std::uint32_t c = rng();
    CHECK_EQ(crc32c::unmask(crc32c::mask(c)), c);
    CHECK(crc32c::mask(c) != c);
  }
}
