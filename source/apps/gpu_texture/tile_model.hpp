// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// Views of the decoder's subband planes and the colour stage (inverse MCT, DC offset).
#pragma once
#include <cmath>
#include <cstdint>

#include "subband_access.hpp"
#include "wavelet_synth.hpp"

namespace gputex {

inline PlaneRef to_ref(const open_htj2k::subband_plane &p) {
  return PlaneRef{static_cast<int32_t>(p.x0), static_cast<int32_t>(p.y0),       static_cast<int32_t>(p.x1),
                  static_cast<int32_t>(p.y1), static_cast<ptrdiff_t>(p.stride), p.data};
}

// One tile-component's subbands with convenience accessors.
struct TileComp {
  const open_htj2k::subband_tile_component *tc = nullptr;
  uint8_t nl() const { return tc->num_levels; }
  uint8_t transformation() const { return tc->transformation; }
  int32_t u0(uint8_t r) const { return static_cast<int32_t>(tc->res_x0[r]); }
  int32_t u1(uint8_t r) const { return static_cast<int32_t>(tc->res_x1[r]); }
  int32_t v0(uint8_t r) const { return static_cast<int32_t>(tc->res_y0[r]); }
  int32_t v1(uint8_t r) const { return static_cast<int32_t>(tc->res_y1[r]); }
  PlaneRef band(uint8_t r, uint8_t o) const { return to_ref(tc->band(r, o)); }
  PlaneRef ll0() const { return to_ref(tc->planes[0]); }
  // One synthesis level: window of resolution r from an LL source of resolution r - 1.
  Plane synth(uint8_t r, const PlaneRef &LL, int32_t wx0, int32_t wx1, int32_t wy0, int32_t wy1) const {
    return synth_window(LL, band(r, open_htj2k::SUBBAND_HL), band(r, open_htj2k::SUBBAND_LH),
                        band(r, open_htj2k::SUBBAND_HH), u0(r), u1(r), v0(r), v1(r), wx0, wx1, wy0, wy1,
                        transformation());
  }
  // The whole resolution r (0 = the LL band itself).
  Plane synth_full(uint8_t r) const {
    Plane cur;
    {
      const PlaneRef l = ll0();
      cur              = Plane(l.x0, l.y0, l.x1, l.y1);
      for (int32_t y = l.y0; y < l.y1; ++y)
        for (int32_t x = l.x0; x < l.x1; ++x) cur.at(x, y) = l.at(x, y);
    }
    for (uint8_t k = 1; k <= r; ++k) cur = synth(k, cur.ref(), u0(k), u1(k), v0(k), v1(k));
    return cur;
  }
  // Gain of the synthesized LL band of resolution r relative to sample units.  The decoder
  // folds the 9/7 scaling K into dequantization for the finest resolution decoded, so an
  // intermediate LL band of 9/7 is K too large per axis for every synthesis level above
  // it that filters that axis (an axis of a single sample is passed through unfiltered).
  // 5/3 has unit DC gain.  Multiply LL values by this to use them as images.
  float ll_gain(uint8_t r) const {
    if (tc->transformation == 1) return 1.0f;
    constexpr double K = 1.230174104914001;
    double g           = 1.0;
    for (uint8_t k = static_cast<uint8_t>(r + 1); k <= tc->num_levels; ++k) {
      if (u1(k) - u0(k) >= 2) g /= K;
      if (v1(k) - v0(k) >= 2) g /= K;
    }
    return static_cast<float>(g);
  }
  // Multiplier from the decoder's coefficient units to sample units.
  float to_sample() const {
    return tc->transformation == 1 ? 1.0f : std::ldexp(1.0f, static_cast<int>(tc->bitdepth) - 13);
  }
  float dc() const { return tc->is_signed ? 0.0f : std::ldexp(1.0f, static_cast<int>(tc->bitdepth) - 1); }
  // Multiplier from sample units to the 0..255 range of an 8-bit texture.
  float to_unorm8() const { return 255.0f / (std::ldexp(1.0f, static_cast<int>(tc->bitdepth)) - 1.0f); }
};

// Inverse multiple component transform on DC-free sample values (in place: a = Y/R,
// b = Cb/G, c = Cr/B on input; R, G, B on output).
constexpr float kCrR = 1.402f;
constexpr float kCbB = 1.772f;
constexpr float kCrG = static_cast<float>(2.0 * 0.299 * (1.0 - 0.299) / 0.587);
constexpr float kCbG = static_cast<float>(2.0 * 0.114 * (1.0 - 0.114) / 0.587);

inline void inverse_ict(float &a, float &b, float &c) {
  const float Y = a, Cb = b, Cr = c;
  a = Y + kCrR * Cr;
  b = Y - kCrG * Cr - kCbG * Cb;
  c = Y + kCbB * Cb;
}
inline void inverse_rct(float &a, float &b, float &c) {
  const float Y = a, Cb = b, Cr = c;
  const float G = Y - std::floor((Cb + Cr) * 0.25f);
  a             = Cr + G;
  b             = G;
  c             = Cb + G;
}
// Forward ICT luma of RGB (any units).
inline float luma(float r, float g, float b) { return 0.299f * r + 0.587f * g + 0.114f * b; }

}  // namespace gputex
