// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// 4x4 block codecs for the GPU texture pipeline: BC1 (DXT1, RGB) and ETC2 RGB8
// (individual, differential and planar modes; the T and H modes are not produced), and the
// alpha blocks of BC3 (DXT5) and ETC2 RGBA8 (EAC).  A BC3 block is a BC3 alpha block
// followed by a BC1 colour block (always decoded in 4-colour mode: the BC1 encoders never
// use the 3-colour mode's black); an ETC2 RGBA8 block is an EAC alpha block followed by an
// ETC2 RGB8 block.
//
// Two encoders per format:
//  - guided: takes its decisions from wavelet hints (subband energies of the block) and
//    from luma alone wherever the colour transform allows it.  This is the encoder the
//    fused synthesis+encode kernel runs.
//  - reference: a conventional full-pixel encoder (PCA + least squares for BC1; flip,
//    mode, table and planar search for ETC2), the baseline the guided one is measured
//    against.
#pragma once
#include <cstdint>

namespace gputex {

// A 4x4 block: pixel (x, y) at index 4 * y + x.  RGB on the 0..255 scale (not clamped),
// and the luma of each pixel (ICT weights).
struct BlockPixels {
  float r[16], g[16], b[16], y[16];
  float a[16];  // alpha (0..255), for the alpha formats
};

// Wavelet hints of one block, from its subband coefficients (8-bit sample units).
struct BlockHints {
  bool valid = false;
  // Mean absolute luma detail coefficient per orientation, over the block's footprint at
  // the two finest levels.
  float e_hl = 0.0f, e_lh = 0.0f, e_hh = 0.0f;
  // Largest step between the block's LL sample (two levels down) and its neighbours.
  float ll_step = 0.0f;
  // Mean absolute chroma detail (finest decoded chroma level).
  float e_chroma = 0.0f;
  bool flat      = false;  // detail and LL step below the flat threshold
};

// Defaults: the settings that measured closest to the reference encoders (see
// docs/gpu_texture.md).  The luma-only shortcuts cost 0.3-0.7 dB and are switches.
struct EncodeOptions {
  int refine_iters    = 2;      // BC1 guided: least-squares endpoint refinements
  bool luma_indices   = false;  // BC1 guided: pick indices from luma (else nearest RGB)
  bool luma_fit       = false;  // ETC2 guided: fit tables and modifiers on luma (else RGB)
  bool both_flips     = true;   // ETC2 guided: try both flips instead of the hinted one
  float planar_energy = 20.0f;  // ETC2 guided: try planar mode below this detail energy
  bool eac_fast        = false;  // EAC alpha (ETC2 RGBA8): one multiplier and base per table
};

void bc1_encode_guided(const BlockPixels &px, const BlockHints &h, const EncodeOptions &o, uint8_t out[8]);
void bc1_encode_reference(const BlockPixels &px, uint8_t out[8]);
void etc2_encode_guided(const BlockPixels &px, const BlockHints &h, const EncodeOptions &o, uint8_t out[8]);
void etc2_encode_reference(const BlockPixels &px, uint8_t out[8]);

// Decoders, to 8-bit RGB (48 bytes, pixel (x, y) at 3 * (4 * y + x)).
void bc1_decode(const uint8_t in[8], uint8_t rgb[48]);
// Returns false for the T and H modes, which this decoder does not implement.
bool etc2_decode(const uint8_t in[8], uint8_t rgb[48]);

// Alpha blocks (8 bytes) from 8-bit alpha, pixel (x, y) at 4 * y + x.  One encoder each,
// on integers only (the GPU kernels run the same arithmetic): BC3 tries the 8-value mode
// on endpoints within 1 of the block's range plus one least-squares round, and the 6-value
// mode (with exact 0 and 255) where the block has 0 or 255; EAC tries every table with the
// two multipliers and three base values around those that span the block's range.  (Wider
// searches gained 0.2-0.3 dB of alpha for 2-3.5 times the time.)  EAC fast: per table only
// the multiplier that spans the range (rounded) and the base that centres it, about 2.5
// times faster for 0.4-1 dB of alpha.  The lowest sum of squared errors wins (the first on
// ties).
void bc3_alpha_encode(const uint8_t a[16], uint8_t out[8]);
void bc3_alpha_decode(const uint8_t in[8], uint8_t a[16]);
void eac_alpha_encode(const uint8_t a[16], uint8_t out[8], bool fast = false);
void eac_alpha_decode(const uint8_t in[8], uint8_t a[16]);
// A pixel's alpha on 8 bits: clamped to 0..255, rounded half up.
uint8_t alpha8(float a);

// Sum of squared errors of a decoded block against the pixels (clamped to 0..255).
double block_sse(const BlockPixels &px, const uint8_t rgb[48]);

}  // namespace gputex
