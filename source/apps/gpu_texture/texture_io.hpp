// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// File output for the GPU texture pipeline: KTX (version 1) containers, PPM images.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "texture_pipeline.hpp"

namespace gputex {

// Writes a KTX 1.1 file: GL_COMPRESSED_RGB_S3TC_DXT1_EXT (BC1) or GL_COMPRESSED_RGB8_ETC2.
void write_ktx(const std::string &path, const TextureResult &tex, TexFormat f);
// Writes a DDS file (BC1 only).
void write_dds(const std::string &path, const TextureResult &tex, TexFormat f);
void write_ppm(const std::string &path, const std::vector<uint8_t> &rgb, uint32_t w, uint32_t h);
// Reads an 8-bit binary PPM (P6).
bool read_ppm(const std::string &path, std::vector<uint8_t> &rgb, uint32_t &w, uint32_t &h);
std::vector<uint8_t> read_file(const std::string &path);

}  // namespace gputex
