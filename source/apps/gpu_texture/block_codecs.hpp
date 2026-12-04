// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// 4x4 block codecs for the GPU texture pipeline: BC1 (DXT1, RGB) and ETC2 RGB8
// (individual, differential and planar modes; the T and H modes are not produced).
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
};

void bc1_encode_guided(const BlockPixels &px, const BlockHints &h, const EncodeOptions &o, uint8_t out[8]);
void bc1_encode_reference(const BlockPixels &px, uint8_t out[8]);
void etc2_encode_guided(const BlockPixels &px, const BlockHints &h, const EncodeOptions &o, uint8_t out[8]);
void etc2_encode_reference(const BlockPixels &px, uint8_t out[8]);

// Decoders, to 8-bit RGB (48 bytes, pixel (x, y) at 3 * (4 * y + x)).
void bc1_decode(const uint8_t in[8], uint8_t rgb[48]);
// Returns false for the T and H modes, which this decoder does not implement.
bool etc2_decode(const uint8_t in[8], uint8_t rgb[48]);

// Sum of squared errors of a decoded block against the pixels (clamped to 0..255).
double block_sse(const BlockPixels &px, const uint8_t rgb[48]);

}  // namespace gputex
