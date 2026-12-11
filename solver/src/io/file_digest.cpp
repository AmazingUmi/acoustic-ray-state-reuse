#include "swift_ray/io/file_digest.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
namespace swift_ray::io {
namespace {
std::string sha256Stream(std::istream& in) {
  constexpr std::array<uint32_t, 64> k{
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
      0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
      0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
      0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
      0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
      0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
      0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
      0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
      0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  std::array<uint32_t, 8> h{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  auto compress = [&](const std::array<unsigned char, 64>& block) {
    std::array<uint32_t, 64> w{};
    for (std::size_t i = 0; i < 16; ++i)
      w[i] = (uint32_t(block[i * 4]) << 24) |
             (uint32_t(block[i * 4 + 1]) << 16) |
             (uint32_t(block[i * 4 + 2]) << 8) | block[i * 4 + 3];
    for (std::size_t i = 16; i < 64; ++i) {
      auto a = w[i - 15], b = w[i - 2];
      w[i] = w[i - 16] + (std::rotr(a, 7) ^ std::rotr(a, 18) ^ (a >> 3)) +
             w[i - 7] + (std::rotr(b, 17) ^ std::rotr(b, 19) ^ (b >> 10));
    }
    auto v = h;
    for (std::size_t i = 0; i < 64; ++i) {
      auto t1 =
          v[7] +
          (std::rotr(v[4], 6) ^ std::rotr(v[4], 11) ^ std::rotr(v[4], 25)) +
          ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
      auto t2 =
          (std::rotr(v[0], 2) ^ std::rotr(v[0], 13) ^ std::rotr(v[0], 22)) +
          ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
      for (std::size_t j = 7; j > 0; --j) v[j] = v[j - 1];
      v[4] += t1;
      v[0] = t1 + t2;
    }
    for (std::size_t i = 0; i < 8; ++i) h[i] += v[i];
  };
  uint64_t total = 0;
  std::array<unsigned char, 64> b{};
  std::size_t used = 0;
  char ch;
  while (in.get(ch)) {
    b[used++] = static_cast<unsigned char>(ch);
    ++total;
    if (used == 64) {
      compress(b);
      used = 0;
    }
  }
  if (!in.eof()) throw std::runtime_error("Input hash read failed");
  b[used++] = 0x80;
  if (used > 56) {
    while (used < 64) b[used++] = 0;
    compress(b);
    used = 0;
  }
  while (used < 56) b[used++] = 0;
  const uint64_t bits = total * 8;
  for (std::size_t i = 0; i < 8; ++i)
    b[56 + i] = static_cast<unsigned char>(bits >> (56 - i * 8));
  compress(b);
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (auto v : h) out << std::setw(8) << v;
  return out.str();
}
}  // namespace
std::string sha256Bytes(std::string_view bytes) {
  std::istringstream input{std::string(bytes)};
  return sha256Stream(input);
}
std::string sha256File(const std::filesystem::path& p) {
  std::ifstream input(p, std::ios::binary);
  if (!input) throw std::runtime_error("Cannot hash input: " + p.string());
  return sha256Stream(input);
}
}  // namespace swift_ray::io
