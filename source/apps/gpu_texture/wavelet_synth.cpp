// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).

#include "wavelet_synth.hpp"

#include <algorithm>
#include <climits>

namespace gputex {

namespace {

// 9/7 lifting coefficients (ISO/IEC 15444-1 Table F.4), in the decoder's sign convention.
constexpr float kAlpha = -1.586134342059924f;
constexpr float kBeta  = -0.052980118572961f;
constexpr float kGamma = 0.882911075530934f;
constexpr float kDelta = 0.443506852043971f;

inline int32_t parity(int32_t i) { return i & 1; }  // two's complement: correct for i < 0

// One-dimensional synthesis in place over n samples spaced by step; the first sample has
// absolute index i_first.  Samples within the halo of either end come out wrong; the
// caller only keeps the interior.
void lift1d(float *X, int32_t n, ptrdiff_t step, int32_t i_first, uint8_t transformation) {
  auto x = [&](int32_t p) -> float & { return X[p * step]; };
  // Role of position p: low-pass (even absolute index) or high-pass (odd).
  const int32_t even0 = parity(i_first) == 0 ? 0 : 1;  // first even-index position
  const int32_t odd0  = 1 - even0;
  if (transformation == 0) {
    for (int32_t p = even0; p < n - 1; p += 2)
      if (p >= 1) x(p) = x(p) - kDelta * (x(p - 1) + x(p + 1));
    for (int32_t p = odd0; p < n - 1; p += 2)
      if (p >= 1) x(p) = x(p) - kGamma * (x(p - 1) + x(p + 1));
    for (int32_t p = even0; p < n - 1; p += 2)
      if (p >= 1) x(p) = x(p) - kBeta * (x(p - 1) + x(p + 1));
    for (int32_t p = odd0; p < n - 1; p += 2)
      if (p >= 1) x(p) = x(p) - kAlpha * (x(p - 1) + x(p + 1));
  } else {
    for (int32_t p = even0; p < n - 1; p += 2)
      if (p >= 1) x(p) -= std::floor((x(p - 1) + x(p + 1) + 2.0f) * 0.25f);
    for (int32_t p = odd0; p < n - 1; p += 2)
      if (p >= 1) x(p) += std::floor((x(p - 1) + x(p + 1)) * 0.5f);
  }
}

void range_for(int32_t u0, int32_t u1, int32_t w0, int32_t w1, uint8_t transformation, int32_t want_parity,
               int32_t &r0, int32_t &r1) {
  const int32_t m = (u1 - u0 > 1) ? synth_margin(transformation) : 0;
  int32_t lo = INT32_MAX, hi = INT32_MIN;
  for (int32_t i = w0 - m; i < w1 + m; ++i) {
    const int32_t j = pse(i, u0, u1);
    if (parity(j) != want_parity) continue;
    const int32_t l = j >> 1;  // j >= 0
    lo              = std::min(lo, l);
    hi              = std::max(hi, l);
  }
  if (lo > hi) {
    r0 = r1 = 0;
  } else {
    r0 = lo;
    r1 = hi + 1;
  }
}

}  // namespace

void ll_range_for(int32_t u0, int32_t u1, int32_t w0, int32_t w1, uint8_t transformation, int32_t &l0,
                  int32_t &l1) {
  range_for(u0, u1, w0, w1, transformation, 0, l0, l1);
}

void h_range_for(int32_t u0, int32_t u1, int32_t w0, int32_t w1, uint8_t transformation, int32_t &h0,
                 int32_t &h1) {
  range_for(u0, u1, w0, w1, transformation, 1, h0, h1);
}

Plane synth_window(const PlaneRef &LL, const PlaneRef &HL, const PlaneRef &LH, const PlaneRef &HH,
                   int32_t u0, int32_t u1, int32_t v0, int32_t v1, int32_t wx0, int32_t wx1, int32_t wy0,
                   int32_t wy1, uint8_t transformation) {
  // An empty window (a tile-component can have no samples at a resolution).
  if (wx0 >= wx1 || wy0 >= wy1) return Plane(wx0, wy0, std::max(wx0, wx1), std::max(wy0, wy1));
  // An axis of a single sample is not filtered (Annex F, 1D_SR with i0 = i1 - 1).
  const bool x_single = (u1 - u0) == 1;
  const bool y_single = (v1 - v0) == 1;
  const int32_t mx    = x_single ? 0 : synth_margin(transformation);
  const int32_t my    = y_single ? 0 : synth_margin(transformation);
  const int32_t W     = (wx1 - wx0) + 2 * mx;
  const int32_t H     = (wy1 - wy0) + 2 * my;
  std::vector<float> X(static_cast<size_t>(W) * static_cast<size_t>(H));

  // Interleave (2D_INTERLEAVE) the extended window.
  for (int32_t k = 0; k < H; ++k) {
    const int32_t yy = pse(wy0 - my + k, v0, v1);
    const int32_t py = parity(yy);
    float *row       = X.data() + static_cast<size_t>(k) * static_cast<size_t>(W);
    for (int32_t q = 0; q < W; ++q) {
      const int32_t xx  = pse(wx0 - mx + q, u0, u1);
      const int32_t px  = parity(xx);
      const PlaneRef &b = py ? (px ? HH : LH) : (px ? HL : LL);
      row[q]            = b.at(xx >> 1, yy >> 1);
    }
  }
  // HOR_SR, then VER_SR.
  if (!x_single) {
    for (int32_t k = 0; k < H; ++k)
      lift1d(X.data() + static_cast<size_t>(k) * static_cast<size_t>(W), W, 1, wx0 - mx, transformation);
  } else if (parity(u0) && transformation == 1) {
    // A lone high-pass sample: halved for 5/3; for 9/7 the K scaling of dequantization
    // already accounts for it (as in the library's decoder).
    for (float &v : X) v *= 0.5f;
  }
  if (!y_single) {
    for (int32_t q = 0; q < W; ++q) lift1d(X.data() + q, H, W, wy0 - my, transformation);
  } else if (parity(v0) && transformation == 1) {
    for (float &v : X) v = std::floor(v * 0.5f);
  }

  Plane out(wx0, wy0, wx1, wy1);
  for (int32_t y = wy0; y < wy1; ++y) {
    const float *src = X.data() + static_cast<size_t>(y - wy0 + my) * static_cast<size_t>(W) + mx;
    std::copy(src, src + (wx1 - wx0), &out.at(wx0, y));
  }
  return out;
}

}  // namespace gputex
