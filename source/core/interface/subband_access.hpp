// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
//    modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
//    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
//    FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
//    DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
//    SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
//    CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

// Subband (wavelet-domain) access to a codestream (EXPERIMENTAL).
//
// openhtj2k_decoder::invoke_subbands() decodes the code-blocks of every tile into
// dequantized subband planes and hands them over tile by tile, before any inverse DWT,
// inverse colour transform or DC offset.  A caller that runs its own synthesis (for
// example a GPU pipeline that turns the coefficients straight into block-compressed
// textures) can thus skip the decoder's pixel reconstruction entirely, and with the
// code-block filter skip the block decoding of subbands it does not need.
//
// Coefficient units (the decoder's own internal representation):
//  - reversible (5/3, transformation 1): integer values stored as float, in sample units.
//  - irreversible (9/7, transformation 0): the 9/7 gain K and 1/K are already applied, and
//    the values are scaled by 2^(FRACBITS - bitdepth) with FRACBITS = 13, i.e. a sample
//    value s of a component of depth B corresponds to s * 2^(13 - B).
// Synthesis of either kind needs no further scaling: run the lifting steps of ISO/IEC
// 15444-1 Annex F (horizontal pass first, then vertical), without the K/1/K step.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace open_htj2k {

// Subband orientations, as in ISO/IEC 15444-1.
static constexpr uint8_t SUBBAND_LL = 0;
static constexpr uint8_t SUBBAND_HL = 1;
static constexpr uint8_t SUBBAND_LH = 2;
static constexpr uint8_t SUBBAND_HH = 3;

// A code-block, before it is decoded.  Coordinates are those of its subband (absolute,
// [x0, x1) x [y0, y1)).  length is its number of coded bytes and num_passes its coding
// passes: a cheap estimate of the energy it carries.
struct subband_codeblock_info {
  uint16_t tile;
  uint16_t component;
  uint8_t resolution;   // 0 = the lowest (holds the LL band)
  uint8_t orientation;  // SUBBAND_*
  uint32_t x0, y0, x1, y1;
  uint8_t num_passes;
  uint32_t length;
};

// One decoded subband of a tile-component.  data holds (y1 - y0) rows of stride floats;
// sample (x, y) of the subband (absolute coordinates) is data[(y - y0) * stride + x - x0].
// Code-blocks that were not decoded (filtered out, or with no coded data) are zero.
struct subband_plane {
  uint8_t resolution;
  uint8_t orientation;
  uint32_t x0, y0, x1, y1;
  uint32_t stride;
  const float *data;
  // With subband_options::int16_planes, a plane may hold 16-bit integers instead (then
  // data == nullptr): sample = float(idata[i]) * iscale, the library's float sample bit
  // for bit.  Same layout and stride as data.
  const int16_t *idata;
  float iscale;
  // Rows [y0, y_done) are final.  y_done == y1 except while a tile is handed over in
  // strips (subband_options::strip_rows).
  uint32_t y_done;
};

// The subbands of one tile-component.
struct subband_tile_component {
  uint16_t component;
  uint8_t num_levels;      // decomposition levels decoded (NL - reduce_NL)
  uint8_t transformation;  // 0 = 9/7 irreversible, 1 = 5/3 reversible
  uint8_t bitdepth;
  bool is_signed;
  // The whole component (all tiles) at the finest resolution decoded, num_levels:
  // [image_x0, image_x1) x [image_y0, image_y1) (absolute coordinates).
  uint32_t image_x0, image_y0, image_x1, image_y1;
  // The tile-component's region at each resolution r = 0..num_levels:
  // [res_x0[r], res_x1[r]) x [res_y0[r], res_y1[r]) (absolute coordinates).
  std::vector<uint32_t> res_x0, res_y0, res_x1, res_y1;
  // planes[0] is the LL band of resolution 0; planes[1 + 3 * (r - 1) + (o - 1)] is the
  // subband of orientation o (SUBBAND_HL, LH, HH) of resolution r.
  std::vector<subband_plane> planes;
  const subband_plane &band(uint8_t r, uint8_t orientation) const {
    return r == 0 ? planes[0] : planes[static_cast<size_t>(1 + 3 * (r - 1) + (orientation - 1))];
  }
};

// An HT code-block handed over undecoded (subband_options::defer_ht): what a decoder of
// its own (for example a GPU kernel) needs to produce exactly the samples the library
// would write into the block's region of its subband plane.  The segment checks of the
// library's HT decoder have passed.  Blocks that fail them, Part 1 code-blocks, blocks of
// a component with a region of interest, and blocks with only placeholder passes (all
// zero) are not deferred: the library decodes them as usual.
struct subband_ht_block {
  uint16_t component;
  uint8_t resolution;
  uint8_t orientation;     // SUBBAND_*
  uint32_t x0, y0;         // top-left sample, subband coordinates (absolute)
  uint16_t width, height;  // samples
  uint8_t num_ht_passes;   // 1 cleanup only, 2 also SigProp, 3 (or more) also MagRef
  uint8_t pLSB;    // 30 - S_blk: binary point of the cleanup pass (the refinement passes use pLSB - 1)
  uint8_t causal;  // 1: vertically causal SigProp context (code-block style CAUSAL)
  uint8_t transformation;  // 1: reversible, value = sign * (magnitude >> (31 - M_b)); otherwise lossy
  uint8_t M_b;             // magnitude bit-planes of the subband
  float scale;             // lossy: value = sign * float(magnitude) * scale (the library's own float)
  uint32_t offset;         // the block's first byte in subband_tile::ht_data
  uint32_t Lcup, Scup;     // cleanup segment length and its MEL + VLC suffix length (Pcup = Lcup - Scup)
  uint32_t Lref;           // refinement segment length, at offset + Lcup (0: none)
};

// Options of openhtj2k_decoder::invoke_subbands().
struct subband_options {
  // Hand the HT code-blocks over undecoded (subband_tile::ht_blocks): their samples in the
  // planes are zero, for the caller to decode.
  bool defer_ht = false;
  // With defer_ht: report the blocks and decode them as well, so that the planes hold the
  // library's result to check another decoder against.
  bool also_decode = false;
  // Allocate only the planes that the library decodes a code-block into.  The others
  // (every plane, when every block is deferred) have data == nullptr: their samples are
  // all zero, or come from the deferred blocks.  Saves allocating and zeroing them.
  bool skip_unused_planes = false;
  // Keep the planes that allow it as 16-bit integers (subband_plane::idata), half the
  // memory of floats: those without an ROI shift whose quantization indices fit, with the
  // reconstruction mid-point of the irreversible transform (M_b <= 15 for the 5/3
  // transform, <= 14 for the 9/7).  A plane with a sample that does not fit after all is
  // decoded again, into floats.  Planes without a code-block to decode have neither
  // data nor idata, as with skip_unused_planes.
  bool int16_planes = false;
  // Strips: with strip_rows > 0 the sink is called several times for each tile, with the
  // same subband_tile, as its planes fill: first (step 0) with the planes strip_plane()
  // leaves out complete, then once per strip of strip_rows rows of the finest resolution
  // decoded, top to bottom, until every plane is complete (subband_tile::last).  A
  // caller can start on the part of the tile that is final (subband_plane::y_done) while
  // the library decodes the rest.  The planes and their pointers do not move between the
  // calls, except that a 16-bit plane can turn into a float one (idata == nullptr, data
  // set): the rows handed over before hold the same values.  ht_blocks and ht_data hold
  // the deferred blocks of the current step only.  strip_plane(component, resolution):
  // whether that resolution's planes go in strips (null: all of them).  A plane with
  // deferred HT blocks (defer_ht) goes whole, in step 0.  Steps with nothing to decode are
  // left out.  The code-blocks are decoded in step order without a pause between steps:
  // the thread pool goes on with the next step while the sink runs.
  uint32_t strip_rows = 0;
  // With strip_tail > 0, the last strip_rows rows of a tile go in smaller strips, halving
  // toward the bottom down to strip_tail rows (e.g. 512 and 64: ..., 512, 256, 128, 64, 64),
  // so that less work is left for the caller after the library's last step.
  uint32_t strip_tail = 0;
  std::function<bool(uint16_t, uint8_t)> strip_plane;
  // How far the caller reads below the rows it produces, in subband rows (a synthesis
  // filter's reach): a code-block goes into the strip that first needs it, so that the
  // rows of strip k can be finished right after it.  0: the strip of its own rows.
  uint32_t strip_halo = 0;
};

// The tables of the HT cleanup pass decoder: the CxtVLC tables of the initial and the
// other line-pairs (1024 entries each, indexed by 7 VLC bits + context << 7) and the UVLC
// tables (320 and 256 entries), in the library's own encoding.
struct subband_ht_tables {
  const uint16_t *cxt_vlc0;
  const uint16_t *cxt_vlc1;
  const uint16_t *uvlc0;
  const uint16_t *uvlc1;
};

// The subbands of one tile.  Valid only during the callback.
struct subband_tile {
  uint16_t tile;
  uint8_t mct;  // multiple component transform of the tile (0 none, 1 ICT/RCT)
  std::vector<subband_tile_component> components;
  // subband_options::defer_ht: the deferred HT code-blocks and their coded bytes (each
  // block's Lcup + Lref bytes; 8 zero bytes follow the last block).
  std::vector<subband_ht_block> ht_blocks;
  std::vector<uint8_t> ht_data;
  // subband_options::strip_rows: the step of this call (0 = the planes outside the
  // strips, k = strip k - 1), and whether it is the tile's last.  Otherwise 0 and true.
  uint32_t step = 0;
  bool last     = true;
};

}  // namespace open_htj2k
