// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).

#include "block_codecs.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace gputex {

namespace {

inline float clamp255(float v) { return v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v); }
inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline int quant(float v, int maxq) {  // 0..255 -> 0..maxq
  return clampi(static_cast<int>(std::lround(clamp255(v) * static_cast<float>(maxq) / 255.0f)), 0, maxq);
}
inline float lumaf(float r, float g, float b) { return 0.299f * r + 0.587f * g + 0.114f * b; }

struct Rgb {
  float r, g, b;
};

/********************************************************************************
 * BC1
 *******************************************************************************/
inline uint16_t pack565(int r5, int g6, int b5) {
  return static_cast<uint16_t>((r5 << 11) | (g6 << 5) | b5);
}
inline uint16_t q565(const Rgb &c) { return pack565(quant(c.r, 31), quant(c.g, 63), quant(c.b, 31)); }
inline void unpack565(uint16_t c, int rgb[3]) {
  const int r5 = (c >> 11) & 31, g6 = (c >> 5) & 63, b5 = c & 31;
  rgb[0] = (r5 << 3) | (r5 >> 2);
  rgb[1] = (g6 << 2) | (g6 >> 4);
  rgb[2] = (b5 << 3) | (b5 >> 2);
}

// The four (or three plus black) colours of a BC1 block.
void bc1_palette(uint16_t c0, uint16_t c1, int pal[4][3]) {
  unpack565(c0, pal[0]);
  unpack565(c1, pal[1]);
  for (int k = 0; k < 3; ++k) {
    if (c0 > c1) {
      pal[2][k] = (2 * pal[0][k] + pal[1][k]) / 3;
      pal[3][k] = (pal[0][k] + 2 * pal[1][k]) / 3;
    } else {
      pal[2][k] = (pal[0][k] + pal[1][k]) / 2;
      pal[3][k] = 0;
    }
  }
}

void bc1_pack(uint16_t c0, uint16_t c1, const uint8_t idx[16], uint8_t out[8]) {
  uint32_t bits = 0;
  for (int i = 0; i < 16; ++i) bits |= static_cast<uint32_t>(idx[i] & 3) << (2 * i);
  out[0] = static_cast<uint8_t>(c0 & 0xFF);
  out[1] = static_cast<uint8_t>(c0 >> 8);
  out[2] = static_cast<uint8_t>(c1 & 0xFF);
  out[3] = static_cast<uint8_t>(c1 >> 8);
  for (int k = 0; k < 4; ++k) out[4 + k] = static_cast<uint8_t>(bits >> (8 * k));
}

// Indices by nearest palette colour (full RGB).
void bc1_indices_rgb(const BlockPixels &px, const int pal[4][3], int ncol, uint8_t idx[16]) {
  for (int i = 0; i < 16; ++i) {
    float best = std::numeric_limits<float>::max();
    for (int k = 0; k < ncol; ++k) {
      const float dr = clamp255(px.r[i]) - static_cast<float>(pal[k][0]);
      const float dg = clamp255(px.g[i]) - static_cast<float>(pal[k][1]);
      const float db = clamp255(px.b[i]) - static_cast<float>(pal[k][2]);
      const float e  = dr * dr + dg * dg + db * db;
      if (e < best) {
        best   = e;
        idx[i] = static_cast<uint8_t>(k);
      }
    }
  }
}

// Indices from luma alone: the palette is a line in RGB, and with the colour transform a
// pixel's position along it is (to first order) its luma between the endpoints' lumas.
// Returns false when the endpoints have (nearly) the same luma.
bool bc1_indices_luma(const BlockPixels &px, const int pal[4][3], uint8_t idx[16]) {
  const float y0 =
      lumaf(static_cast<float>(pal[0][0]), static_cast<float>(pal[0][1]), static_cast<float>(pal[0][2]));
  const float y1 =
      lumaf(static_cast<float>(pal[1][0]), static_cast<float>(pal[1][1]), static_cast<float>(pal[1][2]));
  if (std::fabs(y0 - y1) < 1.0f) return false;
  const float inv = 1.0f / (y0 - y1);
  for (int i = 0; i < 16; ++i) {
    const float t = (px.y[i] - y1) * inv;  // 0 at colour 1, 1 at colour 0
    idx[i]        = t < 1.0f / 6 ? 1 : (t < 0.5f ? 3 : (t < 5.0f / 6 ? 2 : 0));
  }
  return true;
}

// Least-squares endpoints for fixed indices (4-colour mode).  Returns false if singular.
bool bc1_ls_endpoints(const BlockPixels &px, const uint8_t idx[16], Rgb &e0, Rgb &e1) {
  static const float w0[4] = {1.0f, 0.0f, 2.0f / 3, 1.0f / 3};  // weight of colour 0
  float aa = 0, ab = 0, bb = 0;
  Rgb ax{0, 0, 0}, bx{0, 0, 0};
  for (int i = 0; i < 16; ++i) {
    const float a = w0[idx[i]], b = 1.0f - a;
    aa += a * a;
    ab += a * b;
    bb += b * b;
    ax.r += a * px.r[i];
    ax.g += a * px.g[i];
    ax.b += a * px.b[i];
    bx.r += b * px.r[i];
    bx.g += b * px.g[i];
    bx.b += b * px.b[i];
  }
  const float det = aa * bb - ab * ab;
  if (std::fabs(det) < 1e-6f) return false;
  const float f = 1.0f / det;
  e0            = {(ax.r * bb - bx.r * ab) * f, (ax.g * bb - bx.g * ab) * f, (ax.b * bb - bx.b * ab) * f};
  e1            = {(bx.r * aa - ax.r * ab) * f, (bx.g * aa - ax.g * ab) * f, (bx.b * aa - ax.b * ab) * f};
  return true;
}

double bc1_try(const BlockPixels &px, const Rgb &a, const Rgb &b, bool luma_indices, uint8_t out[8]) {
  uint16_t c0 = q565(a), c1 = q565(b);
  uint8_t idx[16];
  int pal[4][3];
  if (c0 == c1) {
    // One colour: 3-colour mode with every index 0.
    std::memset(idx, 0, sizeof(idx));
  } else {
    if (c0 < c1) std::swap(c0, c1);
    bc1_palette(c0, c1, pal);
    if (!luma_indices || !bc1_indices_luma(px, pal, idx)) bc1_indices_rgb(px, pal, 4, idx);
  }
  bc1_pack(c0, c1, idx, out);
  uint8_t rgb[48];
  bc1_decode(out, rgb);
  return block_sse(px, rgb);
}

// Refines endpoints by least squares from the indices of an encoded block.
double bc1_refine(const BlockPixels &px, bool luma_indices, uint8_t inout[8], double sse) {
  const uint16_t c0 = static_cast<uint16_t>(inout[0] | (inout[1] << 8));
  const uint16_t c1 = static_cast<uint16_t>(inout[2] | (inout[3] << 8));
  if (c0 <= c1) return sse;
  uint8_t idx[16];
  for (int i = 0; i < 16; ++i) idx[i] = static_cast<uint8_t>((inout[4 + i / 4] >> (2 * (i % 4))) & 3);
  Rgb e0, e1;
  if (!bc1_ls_endpoints(px, idx, e0, e1)) return sse;
  uint8_t cand[8];
  const double s = bc1_try(px, e0, e1, luma_indices, cand);
  if (s < sse) {
    std::memcpy(inout, cand, 8);
    return s;
  }
  return sse;
}

void block_mean(const BlockPixels &px, Rgb &m, float &my) {
  m  = {0, 0, 0};
  my = 0;
  for (int i = 0; i < 16; ++i) {
    m.r += px.r[i];
    m.g += px.g[i];
    m.b += px.b[i];
    my += px.y[i];
  }
  m.r /= 16;
  m.g /= 16;
  m.b /= 16;
  my /= 16;
}

/********************************************************************************
 * ETC1 / ETC2
 *******************************************************************************/
const int kEtcTable[8][2] = {{2, 8}, {5, 17}, {9, 29}, {13, 42}, {18, 60}, {24, 80}, {33, 106}, {47, 183}};
inline int etc_mod(int table, int idx) {
  const int m = kEtcTable[table][idx & 1];
  return (idx & 2) ? -m : m;
}
inline int expand4(int c) { return (c << 4) | c; }
inline int expand5(int c) { return (c << 3) | (c >> 2); }
inline int expand6(int c) { return (c << 2) | (c >> 4); }
inline int expand7(int c) { return (c << 1) | (c >> 6); }
inline int sext3(int v) { return (v & 4) ? v - 8 : v; }

void put_be64(uint64_t w, uint8_t out[8]) {
  for (int k = 0; k < 8; ++k) out[k] = static_cast<uint8_t>(w >> (56 - 8 * k));
}
uint64_t get_be64(const uint8_t in[8]) {
  uint64_t w = 0;
  for (int k = 0; k < 8; ++k) w = (w << 8) | in[k];
  return w;
}

// Pixels (row-major indices) of sub-block s for a flip bit.
void subblock_pixels(int flip, int s, int list[8]) {
  int n = 0;
  for (int y = 0; y < 4; ++y)
    for (int x = 0; x < 4; ++x) {
      const int sb = flip ? (y >= 2) : (x >= 2);
      if (sb == s) list[n++] = 4 * y + x;
    }
}

struct SubFit {
  int table;
  uint8_t idx[8];
};

// Best table and per-pixel modifiers of a sub-block for a base colour.  With by_luma the
// fit uses luma alone: an ETC modifier adds the same value to R, G and B, which changes
// the ICT luma by exactly that value and leaves Cb and Cr unchanged.
SubFit etc_fit_subblock(const BlockPixels &px, const int list[8], const int base[3], bool by_luma) {
  SubFit best{};
  double best_err = std::numeric_limits<double>::max();
  const float ybase =
      lumaf(static_cast<float>(base[0]), static_cast<float>(base[1]), static_cast<float>(base[2]));
  for (int t = 0; t < 8; ++t) {
    double err = 0;
    SubFit f{};
    f.table = t;
    for (int n = 0; n < 8; ++n) {
      const int i = list[n];
      float be    = std::numeric_limits<float>::max();
      for (int k = 0; k < 4; ++k) {
        const int m = etc_mod(t, k);
        float e;
        if (by_luma) {
          const float d = px.y[i] - (ybase + static_cast<float>(m));
          e             = d * d;
        } else {
          const float dr = static_cast<float>(clampi(base[0] + m, 0, 255)) - clamp255(px.r[i]);
          const float dg = static_cast<float>(clampi(base[1] + m, 0, 255)) - clamp255(px.g[i]);
          const float db = static_cast<float>(clampi(base[2] + m, 0, 255)) - clamp255(px.b[i]);
          e              = dr * dr + dg * dg + db * db;
        }
        if (e < be) {
          be       = e;
          f.idx[n] = static_cast<uint8_t>(k);
        }
      }
      err += be;
      if (err >= best_err) break;
    }
    if (err < best_err) {
      best_err = err;
      best     = f;
    }
  }
  return best;
}

void sub_mean(const BlockPixels &px, const int list[8], float m[3]) {
  m[0] = m[1] = m[2] = 0;
  for (int n = 0; n < 8; ++n) {
    m[0] += px.r[list[n]];
    m[1] += px.g[list[n]];
    m[2] += px.b[list[n]];
  }
  for (int k = 0; k < 3; ++k) m[k] /= 8;
}

double etc_decode_sse(const BlockPixels &px, const uint8_t blk[8]) {
  uint8_t rgb[48];
  if (!etc2_decode(blk, rgb)) return std::numeric_limits<double>::max();
  return block_sse(px, rgb);
}

// ETC1-style block (differential or individual mode) for a flip bit.  try_both: also try
// the individual mode when the differential one is valid, and keep the better.
double etc_encode_etc1(const BlockPixels &px, int flip, bool by_luma, bool try_both, uint8_t out[8]) {
  int lists[2][8];
  float mean[2][3];
  for (int s = 0; s < 2; ++s) {
    subblock_pixels(flip, s, lists[s]);
    sub_mean(px, lists[s], mean[s]);
  }
  double best = std::numeric_limits<double>::max();
  // Differential mode: 5-bit base colour and a 3-bit signed delta.
  int b5[2][3];
  bool diff_ok = true;
  for (int s = 0; s < 2; ++s)
    for (int k = 0; k < 3; ++k) b5[s][k] = quant(mean[s][k], 31);
  for (int k = 0; k < 3; ++k) {
    const int d = b5[1][k] - b5[0][k];
    if (d < -4 || d > 3) diff_ok = false;
  }
  auto finish = [&](uint64_t w, const int base[2][3]) {
    SubFit f[2];
    for (int s = 0; s < 2; ++s) f[s] = etc_fit_subblock(px, lists[s], base[s], by_luma);
    w |= static_cast<uint64_t>(f[0].table) << 37;
    w |= static_cast<uint64_t>(f[1].table) << 34;
    w |= static_cast<uint64_t>(flip) << 32;
    for (int s = 0; s < 2; ++s)
      for (int n = 0; n < 8; ++n) {
        const int i  = lists[s][n];
        const int pi = 4 * (i % 4) + (i / 4);  // ETC pixel order: column-major
        w |= static_cast<uint64_t>(f[s].idx[n] >> 1) << (16 + pi);
        w |= static_cast<uint64_t>(f[s].idx[n] & 1) << pi;
      }
    uint8_t cand[8];
    put_be64(w, cand);
    const double e = etc_decode_sse(px, cand);
    if (e < best) {
      best = e;
      std::memcpy(out, cand, 8);
    }
  };
  if (diff_ok) {
    uint64_t w = 1ull << 33;
    int base[2][3];
    for (int k = 0; k < 3; ++k) {
      const int d = b5[1][k] - b5[0][k];
      w |= static_cast<uint64_t>(b5[0][k]) << (59 - 8 * k);
      w |= static_cast<uint64_t>(d & 7) << (56 - 8 * k);
      base[0][k] = expand5(b5[0][k]);
      base[1][k] = expand5(b5[1][k]);
    }
    finish(w, base);
  }
  if (!diff_ok || try_both) {
    uint64_t w = 0;
    int base[2][3];
    for (int k = 0; k < 3; ++k) {
      const int c0 = quant(mean[0][k], 15), c1 = quant(mean[1][k], 15);
      w |= static_cast<uint64_t>(c0) << (60 - 8 * k);
      w |= static_cast<uint64_t>(c1) << (56 - 8 * k);
      base[0][k] = expand4(c0);
      base[1][k] = expand4(c1);
    }
    finish(w, base);
  }
  return best;
}

// ETC2 planar mode: a least-squares plane through the block, c(x, y) = O + x (H - O) / 4 +
// y (V - O) / 4, with O, H, V in RGB 676.
double etc_encode_planar(const BlockPixels &px, uint8_t out[8]) {
  // Normal equations of the basis (1 - x/4 - y/4, x/4, y/4); the same for every channel.
  double M[3][3] = {}, rhs[3][3] = {};
  for (int y = 0; y < 4; ++y)
    for (int x = 0; x < 4; ++x) {
      const double a[3] = {1.0 - x / 4.0 - y / 4.0, x / 4.0, y / 4.0};
      const int i       = 4 * y + x;
      const double c[3] = {px.r[i], px.g[i], px.b[i]};
      for (int p = 0; p < 3; ++p) {
        for (int q = 0; q < 3; ++q) M[p][q] += a[p] * a[q];
        for (int ch = 0; ch < 3; ++ch) rhs[ch][p] += a[p] * c[ch];
      }
    }
  // Invert M (3x3, well conditioned).
  const double det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                     - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                     + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
  double inv[3][3];
  inv[0][0] = (M[1][1] * M[2][2] - M[1][2] * M[2][1]) / det;
  inv[0][1] = (M[0][2] * M[2][1] - M[0][1] * M[2][2]) / det;
  inv[0][2] = (M[0][1] * M[1][2] - M[0][2] * M[1][1]) / det;
  inv[1][0] = (M[1][2] * M[2][0] - M[1][0] * M[2][2]) / det;
  inv[1][1] = (M[0][0] * M[2][2] - M[0][2] * M[2][0]) / det;
  inv[1][2] = (M[0][2] * M[1][0] - M[0][0] * M[1][2]) / det;
  inv[2][0] = (M[1][0] * M[2][1] - M[1][1] * M[2][0]) / det;
  inv[2][1] = (M[0][1] * M[2][0] - M[0][0] * M[2][1]) / det;
  inv[2][2] = (M[0][0] * M[1][1] - M[0][1] * M[1][0]) / det;
  int q[3][3];  // [O,H,V][channel]
  const int maxq[3] = {63, 127, 63};
  for (int ch = 0; ch < 3; ++ch)
    for (int p = 0; p < 3; ++p) {
      const double v = inv[p][0] * rhs[ch][0] + inv[p][1] * rhs[ch][1] + inv[p][2] * rhs[ch][2];
      q[p][ch]       = quant(static_cast<float>(v), maxq[ch]);
    }
  const uint64_t RO = static_cast<uint64_t>(q[0][0]), GO = static_cast<uint64_t>(q[0][1]),
                 BO = static_cast<uint64_t>(q[0][2]);
  const uint64_t RH = static_cast<uint64_t>(q[1][0]), GH = static_cast<uint64_t>(q[1][1]),
                 BH = static_cast<uint64_t>(q[1][2]);
  const uint64_t RV = static_cast<uint64_t>(q[2][0]), GV = static_cast<uint64_t>(q[2][1]),
                 BV = static_cast<uint64_t>(q[2][2]);
  uint64_t w        = 0;
  w |= RO << 57;
  w |= ((GO >> 6) & 1) << 56;
  w |= (GO & 63) << 49;
  w |= ((BO >> 5) & 1) << 48;
  w |= ((BO >> 3) & 3) << 43;
  w |= (BO & 7) << 39;
  w |= ((RH >> 1) & 31) << 34;
  w |= (RH & 1) << 32;
  w |= 1ull << 33;  // the differential bit
  w |= GH << 25;
  w |= BH << 19;
  w |= RV << 13;
  w |= GV << 6;
  w |= BV;
  // Fill the free bits so that R and G do not overflow and B does: that selects planar.
  w |= ((w >> 58) & 1) << 63;  // R: 5-bit base gets the delta's sign bit
  w |= ((w >> 50) & 1) << 55;  // G: likewise
  const int s1 = static_cast<int>((w >> 43) & 3), s2 = static_cast<int>((w >> 40) & 3);
  if (s1 + s2 <= 3)
    w |= 1ull << 42;  // B small, delta negative: B + dB < 0
  else
    w |= (7ull << 45);  // B in 28..31, delta >= 0: B + dB > 31
  put_be64(w, out);
  return etc_decode_sse(px, out);
}

}  // namespace

/********************************************************************************
 * Public
 *******************************************************************************/
double block_sse(const BlockPixels &px, const uint8_t rgb[48]) {
  double e = 0;
  for (int i = 0; i < 16; ++i) {
    const double dr = static_cast<double>(rgb[3 * i]) - clamp255(px.r[i]);
    const double dg = static_cast<double>(rgb[3 * i + 1]) - clamp255(px.g[i]);
    const double db = static_cast<double>(rgb[3 * i + 2]) - clamp255(px.b[i]);
    e += dr * dr + dg * dg + db * db;
  }
  return e;
}

void bc1_decode(const uint8_t in[8], uint8_t rgb[48]) {
  const uint16_t c0 = static_cast<uint16_t>(in[0] | (in[1] << 8));
  const uint16_t c1 = static_cast<uint16_t>(in[2] | (in[3] << 8));
  int pal[4][3];
  bc1_palette(c0, c1, pal);
  for (int i = 0; i < 16; ++i) {
    const int k = (in[4 + i / 4] >> (2 * (i % 4))) & 3;
    for (int ch = 0; ch < 3; ++ch) rgb[3 * i + ch] = static_cast<uint8_t>(pal[k][ch]);
  }
}

bool etc2_decode(const uint8_t in[8], uint8_t rgb[48]) {
  const uint64_t w = get_be64(in);
  const int diff   = static_cast<int>((w >> 33) & 1);
  const int flip   = static_cast<int>((w >> 32) & 1);
  int base[2][3];
  if (!diff) {
    for (int k = 0; k < 3; ++k) {
      base[0][k] = expand4(static_cast<int>((w >> (60 - 8 * k)) & 15));
      base[1][k] = expand4(static_cast<int>((w >> (56 - 8 * k)) & 15));
    }
  } else {
    int c[3], d[3];
    for (int k = 0; k < 3; ++k) {
      c[k] = static_cast<int>((w >> (59 - 8 * k)) & 31);
      d[k] = sext3(static_cast<int>((w >> (56 - 8 * k)) & 7));
    }
    if (c[0] + d[0] < 0 || c[0] + d[0] > 31) return false;  // T mode
    if (c[1] + d[1] < 0 || c[1] + d[1] > 31) return false;  // H mode
    if (c[2] + d[2] < 0 || c[2] + d[2] > 31) {
      // Planar mode.
      const int RO   = static_cast<int>((w >> 57) & 63);
      const int GO   = static_cast<int>((((w >> 56) & 1) << 6) | ((w >> 49) & 63));
      const int BO   = static_cast<int>((((w >> 48) & 1) << 5) | (((w >> 43) & 3) << 3) | ((w >> 39) & 7));
      const int RH   = static_cast<int>((((w >> 34) & 31) << 1) | ((w >> 32) & 1));
      const int GH   = static_cast<int>((w >> 25) & 127);
      const int BH   = static_cast<int>((w >> 19) & 63);
      const int RV   = static_cast<int>((w >> 13) & 63);
      const int GV   = static_cast<int>((w >> 6) & 127);
      const int BV   = static_cast<int>(w & 63);
      const int O[3] = {expand6(RO), expand7(GO), expand6(BO)};
      const int H[3] = {expand6(RH), expand7(GH), expand6(BH)};
      const int V[3] = {expand6(RV), expand7(GV), expand6(BV)};
      for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
          for (int ch = 0; ch < 3; ++ch) {
            const int v               = x * (H[ch] - O[ch]) + y * (V[ch] - O[ch]) + 4 * O[ch] + 2;
            rgb[3 * (4 * y + x) + ch] = static_cast<uint8_t>(clampi(v >> 2, 0, 255));
          }
      return true;
    }
    for (int k = 0; k < 3; ++k) {
      base[0][k] = expand5(c[k]);
      base[1][k] = expand5(c[k] + d[k]);
    }
  }
  const int t[2] = {static_cast<int>((w >> 37) & 7), static_cast<int>((w >> 34) & 7)};
  for (int y = 0; y < 4; ++y)
    for (int x = 0; x < 4; ++x) {
      const int pi  = 4 * x + y;
      const int idx = static_cast<int>((((w >> (16 + pi)) & 1) << 1) | ((w >> pi) & 1));
      const int s   = flip ? (y >= 2) : (x >= 2);
      const int m   = etc_mod(t[s], idx);
      for (int ch = 0; ch < 3; ++ch)
        rgb[3 * (4 * y + x) + ch] = static_cast<uint8_t>(clampi(base[s][ch] + m, 0, 255));
    }
  return true;
}

void bc1_encode_guided(const BlockPixels &px, const BlockHints &h, const EncodeOptions &o, uint8_t out[8]) {
  Rgb m;
  float my;
  block_mean(px, m, my);
  float ymin = px.y[0], ymax = px.y[0];
  for (int i = 1; i < 16; ++i) {
    ymin = std::min(ymin, px.y[i]);
    ymax = std::max(ymax, px.y[i]);
  }
  if (h.valid && h.flat) {
    bc1_try(px, m, m, true, out);
    return;
  }
  // The colour line parameterized by luma: each channel regressed on Y.
  float vy = 0, cr = 0, cg = 0, cb = 0;
  for (int i = 0; i < 16; ++i) {
    const float dy = px.y[i] - my;
    vy += dy * dy;
    cr += dy * (px.r[i] - m.r);
    cg += dy * (px.g[i] - m.g);
    cb += dy * (px.b[i] - m.b);
  }
  if (vy < 1e-3f) {
    // No luma variation: an iso-luminant block (or a flat one).  Luma cannot place the
    // pixels, so this block takes the full-pixel encoder.
    bc1_encode_reference(px, out);
    return;
  }
  const Rgb s{cr / vy, cg / vy, cb / vy};
  const Rgb hi{m.r + s.r * (ymax - my), m.g + s.g * (ymax - my), m.b + s.b * (ymax - my)};
  const Rgb lo{m.r + s.r * (ymin - my), m.g + s.g * (ymin - my), m.b + s.b * (ymin - my)};
  double sse = bc1_try(px, hi, lo, o.luma_indices, out);
  for (int it = 0; it < o.refine_iters; ++it) sse = bc1_refine(px, o.luma_indices, out, sse);
}

void bc1_encode_reference(const BlockPixels &px, uint8_t out[8]) {
  Rgb m;
  float my;
  block_mean(px, m, my);
  double cov[3][3] = {};
  for (int i = 0; i < 16; ++i) {
    const double d[3] = {px.r[i] - m.r, px.g[i] - m.g, px.b[i] - m.b};
    for (int p = 0; p < 3; ++p)
      for (int q = 0; q < 3; ++q) cov[p][q] += d[p] * d[q];
  }
  // Principal axis by power iteration.
  double v[3] = {cov[0][0] + cov[0][1] + cov[0][2], cov[1][0] + cov[1][1] + cov[1][2],
                 cov[2][0] + cov[2][1] + cov[2][2]};
  double n    = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (n < 1e-9) {
    bc1_try(px, m, m, false, out);
    return;
  }
  for (int it = 0; it < 8; ++it) {
    const double nv[3] = {cov[0][0] * v[0] + cov[0][1] * v[1] + cov[0][2] * v[2],
                          cov[1][0] * v[0] + cov[1][1] * v[1] + cov[1][2] * v[2],
                          cov[2][0] * v[0] + cov[2][1] * v[1] + cov[2][2] * v[2]};
    n                  = std::sqrt(nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]);
    if (n < 1e-12) break;
    for (int k = 0; k < 3; ++k) v[k] = nv[k] / n;
  }
  n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  for (double &c : v) c /= n;
  float pmin = 1e30f, pmax = -1e30f;
  for (int i = 0; i < 16; ++i) {
    const float p =
        static_cast<float>((px.r[i] - m.r) * v[0] + (px.g[i] - m.g) * v[1] + (px.b[i] - m.b) * v[2]);
    pmin = std::min(pmin, p);
    pmax = std::max(pmax, p);
  }
  const float inset = (pmax - pmin) / 16.0f;
  pmin += inset;
  pmax -= inset;
  const Rgb hi{m.r + static_cast<float>(v[0]) * pmax, m.g + static_cast<float>(v[1]) * pmax,
               m.b + static_cast<float>(v[2]) * pmax};
  const Rgb lo{m.r + static_cast<float>(v[0]) * pmin, m.g + static_cast<float>(v[1]) * pmin,
               m.b + static_cast<float>(v[2]) * pmin};
  double sse = bc1_try(px, hi, lo, false, out);
  for (int it = 0; it < 2; ++it) sse = bc1_refine(px, false, out, sse);
}

void etc2_encode_guided(const BlockPixels &px, const BlockHints &h, const EncodeOptions &o,
                        uint8_t out[8]) {
  int flip;
  if (h.valid) {
    // HL (horizontal high-pass) energy means the left and right halves differ: split
    // them (flip 0).  LH energy: top and bottom differ (flip 1).
    flip = (h.e_lh > h.e_hl) ? 1 : 0;
  } else {
    // Without hints: the split with the smaller luma variance inside the sub-blocks.
    double v[2] = {0, 0};
    for (int f = 0; f < 2; ++f)
      for (int s = 0; s < 2; ++s) {
        int list[8];
        subblock_pixels(f, s, list);
        float my = 0;
        for (int n = 0; n < 8; ++n) my += px.y[list[n]];
        my /= 8;
        for (int n = 0; n < 8; ++n) v[f] += (px.y[list[n]] - my) * (px.y[list[n]] - my);
      }
    flip = v[1] < v[0] ? 1 : 0;
  }
  double best = etc_encode_etc1(px, flip, o.luma_fit, false, out);
  if (o.both_flips) {
    uint8_t cand[8];
    const double e = etc_encode_etc1(px, 1 - flip, o.luma_fit, false, cand);
    if (e < best) {
      best = e;
      std::memcpy(out, cand, 8);
    }
  }
  const bool smooth = h.valid ? (h.flat || (h.e_hl + h.e_lh + h.e_hh) < o.planar_energy) : false;
  if (smooth) {
    uint8_t cand[8];
    const double e = etc_encode_planar(px, cand);
    if (e < best) std::memcpy(out, cand, 8);
  }
}

void etc2_encode_reference(const BlockPixels &px, uint8_t out[8]) {
  double best = std::numeric_limits<double>::max();
  uint8_t cand[8];
  for (int flip = 0; flip < 2; ++flip) {
    const double e = etc_encode_etc1(px, flip, false, true, cand);
    if (e < best) {
      best = e;
      std::memcpy(out, cand, 8);
    }
  }
  const double e = etc_encode_planar(px, cand);
  if (e < best) std::memcpy(out, cand, 8);
}

}  // namespace gputex
