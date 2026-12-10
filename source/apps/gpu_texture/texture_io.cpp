// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).

#include "texture_io.hpp"

#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace gputex {

namespace {
void put32(std::vector<uint8_t> &b, uint32_t v) {
  for (int k = 0; k < 4; ++k) b.push_back(static_cast<uint8_t>(v >> (8 * k)));
}
void save(const std::string &path, const std::vector<uint8_t> &b) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f.write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
}
}  // namespace

void write_ktx(const std::string &path, const TextureResult &tex, TexFormat f) {
  static const uint8_t id[12] = {0xAB, 'K', 'T', 'X', ' ', '1', '1', 0xBB, '\r', '\n', 0x1A, '\n'};
  std::vector<uint8_t> b(id, id + 12);
  put32(b, 0x04030201);                               // endianness
  put32(b, 0);                                        // glType (compressed)
  put32(b, 1);                                        // glTypeSize
  put32(b, 0);                                        // glFormat (compressed)
  // glInternalFormat: COMPRESSED_RGB_S3TC_DXT1, COMPRESSED_RGB8_ETC2,
  // COMPRESSED_RGBA_S3TC_DXT5, COMPRESSED_RGBA8_ETC2_EAC; glBaseInternalFormat RGB / RGBA.
  put32(b, f == TexFormat::BC1 ? 0x83F0u : f == TexFormat::ETC2 ? 0x9274u : f == TexFormat::BC3 ? 0x83F3u : 0x9278u);
  put32(b, format_has_alpha(f) ? 0x1908u : 0x1907u);
  put32(b, tex.width);
  put32(b, tex.height);
  put32(b, 0);  // depth
  put32(b, 0);  // array elements
  put32(b, 1);  // faces
  put32(b, static_cast<uint32_t>(tex.mips.size()));
  put32(b, 0);  // key/value bytes
  for (const MipLevel &m : tex.mips) {
    put32(b, static_cast<uint32_t>(m.blocks.size()));
    b.insert(b.end(), m.blocks.begin(), m.blocks.end());  // 8- or 16-byte blocks keep 4-byte alignment
  }
  save(path, b);
}

void write_dds(const std::string &path, const TextureResult &tex, TexFormat f) {
  if (f != TexFormat::BC1 && f != TexFormat::BC3) throw std::runtime_error("DDS output is for BC1 and BC3 only");
  std::vector<uint8_t> b = {'D', 'D', 'S', ' '};
  const uint32_t top     = static_cast<uint32_t>(tex.mips.empty() ? 0 : tex.mips[0].blocks.size());
  put32(b, 124);  // header size
  put32(b, 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000 | (tex.mips.size() > 1 ? 0x20000u : 0u));
  put32(b, tex.height);
  put32(b, tex.width);
  put32(b, top);  // linear size
  put32(b, 0);    // depth
  put32(b, static_cast<uint32_t>(tex.mips.size()));
  for (int k = 0; k < 11; ++k) put32(b, 0);  // reserved
  put32(b, 32);                              // pixel format size
  put32(b, 0x4);                             // DDPF_FOURCC
  b.insert(b.end(), {'D', 'X', 'T', static_cast<uint8_t>(f == TexFormat::BC3 ? '5' : '1')});
  for (int k = 0; k < 5; ++k) put32(b, 0);
  put32(b, 0x1000 | (tex.mips.size() > 1 ? 0x400008u : 0u));  // caps
  for (int k = 0; k < 4; ++k) put32(b, 0);
  for (const MipLevel &m : tex.mips) b.insert(b.end(), m.blocks.begin(), m.blocks.end());
  save(path, b);
}

void write_ppm(const std::string &path, const std::vector<uint8_t> &rgb, uint32_t w, uint32_t h) {
  std::vector<uint8_t> b;
  const std::string hdr = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
  b.insert(b.end(), hdr.begin(), hdr.end());
  b.insert(b.end(), rgb.begin(), rgb.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(w) * h * 3));
  save(path, b);
}

bool read_ppm(const std::string &path, std::vector<uint8_t> &rgb, uint32_t &w, uint32_t &h) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::string magic;
  f >> magic;
  if (magic != "P6") return false;
  auto next_int = [&]() {
    int v = 0;
    while (f >> std::ws && f.peek() == '#') {
      std::string line;
      std::getline(f, line);
    }
    f >> v;
    return v;
  };
  w              = static_cast<uint32_t>(next_int());
  h              = static_cast<uint32_t>(next_int());
  const int maxv = next_int();
  if (maxv != 255) return false;
  f.get();
  rgb.resize(static_cast<size_t>(w) * h * 3);
  f.read(reinterpret_cast<char *>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
  return static_cast<bool>(f);
}

std::vector<uint8_t> read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

}  // namespace gputex
