// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// Reference (CPU) wavelet synthesis for the GPU texture pipeline.
//
// Everything here works on windows of a tile-component at one resolution level, in
// absolute coordinates, so that it maps one-to-one onto a compute kernel that owns a
// region of the output: a window is synthesized from the coefficients it needs plus a
// halo (4 samples for 9/7, 2 for 5/3), with whole-sample symmetric extension (PSE,
// ISO/IEC 15444-1 Annex F) at the tile-component's edges.  The result inside the window
// is identical to synthesizing the whole tile-component.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gputex {

// A read-only view of a 2-D float array in absolute coordinates [x0, x1) x [y0, y1).
struct PlaneRef {
  int32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
  ptrdiff_t stride = 0;
  const float *d   = nullptr;
  PlaneRef()       = default;
  PlaneRef(int32_t x0_, int32_t y0_, int32_t x1_, int32_t y1_, ptrdiff_t stride_, const float *d_)
      : x0(x0_), y0(y0_), x1(x1_), y1(y1_), stride(stride_), d(d_) {}
  float at(int32_t x, int32_t y) const { return d[(y - y0) * stride + (x - x0)]; }
  int32_t width() const { return x1 - x0; }
  int32_t height() const { return y1 - y0; }
};

// An owned 2-D float array in absolute coordinates.
struct Plane {
  int32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
  std::vector<float> d;
  Plane() = default;
  Plane(int32_t ax0, int32_t ay0, int32_t ax1, int32_t ay1)
      : x0(ax0),
        y0(ay0),
        x1(ax1),
        y1(ay1),
        d(static_cast<size_t>(ax1 - ax0) * static_cast<size_t>(ay1 - ay0), 0.0f) {}
  int32_t width() const { return x1 - x0; }
  int32_t height() const { return y1 - y0; }
  float &at(int32_t x, int32_t y) { return d[static_cast<size_t>((y - y0) * width() + (x - x0))]; }
  float at(int32_t x, int32_t y) const { return d[static_cast<size_t>((y - y0) * width() + (x - x0))]; }
  PlaneRef ref() const { return PlaneRef{x0, y0, x1, y1, width(), d.data()}; }
};

// Whole-sample symmetric extension: maps any index i onto [i0, i1).
inline int32_t pse(int32_t i, int32_t i0, int32_t i1) {
  const int32_t n = i1 - i0;
  if (n <= 1) return i0;
  const int32_t period = 2 * (n - 1);
  int32_t k            = (i - i0) % period;
  if (k < 0) k += period;
  return (k < n) ? i0 + k : i0 + period - k;
}

// Halo of one synthesis level, in samples of the level being synthesized.
inline int32_t synth_margin(uint8_t transformation) { return transformation == 0 ? 4 : 2; }

// The range [l0, l1) of low-pass (LL) samples of the level below that the synthesis of
// output samples [w0, w1) of a resolution whose extent is [u0, u1) reads (one axis).
void ll_range_for(int32_t u0, int32_t u1, int32_t w0, int32_t w1, uint8_t transformation, int32_t &l0,
                  int32_t &l1);
// The same for the high-pass samples.
void h_range_for(int32_t u0, int32_t u1, int32_t w0, int32_t w1, uint8_t transformation, int32_t &h0,
                 int32_t &h1);

// Synthesizes window [wx0, wx1) x [wy0, wy1) of the resolution whose extent is
// [u0, u1) x [v0, v1), from LL (the level below; it must cover ll_range_for of the
// window) and the full HL, LH and HH subbands of the resolution.  transformation:
// 0 = 9/7 irreversible (K already applied by dequantization), 1 = 5/3 reversible.
Plane synth_window(const PlaneRef &LL, const PlaneRef &HL, const PlaneRef &LH, const PlaneRef &HH,
                   int32_t u0, int32_t u1, int32_t v0, int32_t v1, int32_t wx0, int32_t wx1, int32_t wy0,
                   int32_t wy1, uint8_t transformation);

}  // namespace gputex
