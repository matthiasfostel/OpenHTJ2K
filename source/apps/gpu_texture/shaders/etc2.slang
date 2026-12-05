// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// ETC2 RGB8 block encoder: the GPU counterpart of etc2_encode_guided() and
// etc2_encode_reference() in block_codecs.cpp (individual, differential and planar modes;
// T and H are not produced).
//
// The 64-bit ETC2 word is kept as two 32-bit halves, hi = bits 63..32 and lo = bits
// 31..0 (no 64-bit integers: WebGPU baseline).  A block is returned as two words in the
// byte order of the file: the word's bytes are big-endian, so each half is byte-swapped.

import bc1;

static const int kTable[16] = { 2, 8, 5, 17, 9, 29, 13, 42, 18, 60, 24, 80, 33, 106, 47, 183 };

int etc_mod(int table, int idx) {
  int m = kTable[2 * table + (idx & 1)];
  return (idx & 2) != 0 ? -m : m;
}
int expand4(int c) { return (c << 4) | c; }
int expand5(int c) { return (c << 3) | (c >> 2); }
int expand6(int c) { return (c << 2) | (c >> 4); }
int expand7(int c) { return (c << 1) | (c >> 6); }
int sext3(int v) { return (v & 4) != 0 ? v - 8 : v; }

// Whether pixel i (row-major) is in sub-block 1 for a flip bit.
int sub_of(int flip, int i) { return flip != 0 ? int((i >> 2) >= 2) : int((i & 3) >= 2); }

float3 px_rgb_c(BlockPx p, int i) { return float3(clamp255(p.r[i]), clamp255(p.g[i]), clamp255(p.b[i])); }

// Decodes this encoder's modes and returns the squared error against the pixels.
float etc_sse(BlockPx p, uint hi, uint lo) {
  int diff = int((hi >> 1) & 1), flip = int(hi & 1);
  int3 base[2];
  if (diff == 0) {
    base[0] = int3(expand4(int((hi >> 28) & 15)), expand4(int((hi >> 20) & 15)), expand4(int((hi >> 12) & 15)));
    base[1] = int3(expand4(int((hi >> 24) & 15)), expand4(int((hi >> 16) & 15)), expand4(int((hi >> 8) & 15)));
  } else {
    int3 c = int3(int((hi >> 27) & 31), int((hi >> 19) & 31), int((hi >> 11) & 31));
    int3 d = int3(sext3(int((hi >> 24) & 7)), sext3(int((hi >> 16) & 7)), sext3(int((hi >> 8) & 7)));
    if (c.z + d.z < 0 || c.z + d.z > 31) {
      // Planar.
      int3 O = int3(expand6(int((hi >> 25) & 63)),
                    expand7(int((((hi >> 24) & 1) << 6) | ((hi >> 17) & 63))),
                    expand6(int((((hi >> 16) & 1) << 5) | (((hi >> 11) & 3) << 3) | ((hi >> 7) & 7))));
      int3 H = int3(expand6(int((((hi >> 2) & 31) << 1) | (hi & 1))), expand7(int((lo >> 25) & 127)),
                    expand6(int((lo >> 19) & 63)));
      int3 V = int3(expand6(int((lo >> 13) & 63)), expand7(int((lo >> 6) & 127)), expand6(int(lo & 63)));
      float e = 0.0;
      [ForceUnroll]
      for (int i = 0; i < 16; ++i) {
        int x = i & 3, y = i >> 2;
        int3 v = clamp((x * (H - O) + y * (V - O) + 4 * O + 2) >> 2, int3(0, 0, 0), int3(255, 255, 255));
        float3 dd = float3(v) - px_rgb_c(p, i);
        e += dot(dd, dd);
      }
      return e;
    }
    base[0] = int3(expand5(c.x), expand5(c.y), expand5(c.z));
    base[1] = int3(expand5(c.x + d.x), expand5(c.y + d.y), expand5(c.z + d.z));
  }
  int t0 = int((hi >> 5) & 7), t1 = int((hi >> 2) & 7);
  float e = 0.0;
  // Unrolled: the pixel arrays are indexed by constants only (else they go to scratch memory).
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    int x = i & 3, y = i >> 2;
    int pi  = 4 * x + y;
    int idx = int((((lo >> (16 + pi)) & 1) << 1) | ((lo >> pi) & 1));
    bool s1 = sub_of(flip, i) != 0;
    int m   = etc_mod(s1 ? t1 : t0, idx);
    int3 v  = clamp((s1 ? base[1] : base[0]) + int3(m, m, m), int3(0, 0, 0), int3(255, 255, 255));
    float3 dd = float3(v) - px_rgb_c(p, i);
    e += dot(dd, dd);
  }
  return e;
}

// The 8 pixels of sub-block s for a flip bit, in increasing (row-major) order: their clamped
// colours, unclamped colours, luma and index bit positions (ETC pixel order, column-major).
// Unrolled with selects between constant indices, so that the pixel arrays stay in registers.
struct SubPx {
  float3 c[8];
  float3 raw[8];
  float y[8];
  int pi[8];
};
SubPx sub_pixels(BlockPx p, int flip, int s) {
  SubPx q;
  [ForceUnroll]
  for (int j = 0; j < 8; ++j) {
    const int a = (j >> 1) * 4 + (j & 1);  // flip 0: columns 0..1 (s = 0) or 2..3 (s = 1)
    const int b = j;                       // flip 1: rows 0..1 (s = 0) or 2..3 (s = 1)
    float3 r00 = float3(p.r[a], p.g[a], p.b[a]), r01 = float3(p.r[a + 2], p.g[a + 2], p.b[a + 2]);
    float3 r10 = float3(p.r[b], p.g[b], p.b[b]), r11 = float3(p.r[b + 8], p.g[b + 8], p.b[b + 8]);
    float y00 = p.y[a], y01 = p.y[a + 2], y10 = p.y[b], y11 = p.y[b + 8];
    int i00 = a, i01 = a + 2, i10 = b, i11 = b + 8;
    float3 raw;
    float yy;
    int i;
    if (flip != 0) {
      raw = s != 0 ? r11 : r10;
      yy  = s != 0 ? y11 : y10;
      i   = s != 0 ? i11 : i10;
    } else {
      raw = s != 0 ? r01 : r00;
      yy  = s != 0 ? y01 : y00;
      i   = s != 0 ? i01 : i00;
    }
    q.raw[j] = raw;
    q.c[j]   = float3(clamp255(raw.x), clamp255(raw.y), clamp255(raw.z));
    q.y[j]   = yy;
    q.pi[j]  = 4 * (i & 3) + (i >> 2);
  }
  return q;
}

// Best table of a sub-block for a base colour; sets the pixels' index bits in lo.  With
// by_luma the fit uses luma alone (an ETC modifier moves the ICT luma by exactly itself).
int fit_subblock(SubPx q, int3 base, bool by_luma, inout uint lo) {
  float ybase   = 0.299 * float(base.x) + 0.587 * float(base.y) + 0.114 * float(base.z);
  float best    = 3.0e38;
  int best_t    = 0;
  uint best_bits = 0;
  for (int t = 0; t < 8; ++t) {
    // The table's four colours (they do not depend on the pixel).
    float3 cand[4];
    int mod[4];
    [ForceUnroll]
    for (int k = 0; k < 4; ++k) {
      mod[k]  = etc_mod(t, k);
      cand[k] = float3(clamp(base + int3(mod[k], mod[k], mod[k]), int3(0, 0, 0), int3(255, 255, 255)));
    }
    float err = 0.0;
    uint bits = 0;
    [ForceUnroll]
    for (int j = 0; j < 8; ++j) {
      float be = 3.0e38;
      int bk   = 0;
      [ForceUnroll]
      for (int k = 0; k < 4; ++k) {
        float e;
        if (by_luma) {
          float d = q.y[j] - (ybase + float(mod[k]));
          e       = d * d;
        } else {
          float3 dd = cand[k] - q.c[j];
          e         = dot(dd, dd);
        }
        if (e < be) {
          be = e;
          bk = k;
        }
      }
      err += be;
      bits |= (uint(bk >> 1) << (16 + q.pi[j])) | (uint(bk & 1) << q.pi[j]);
    }
    if (err < best) {
      best      = err;
      best_t    = t;
      best_bits = bits;
    }
  }
  lo |= best_bits;
  return best_t;
}

float3 sub_mean(SubPx q) {
  float3 m = float3(0, 0, 0);
  [ForceUnroll]
  for (int j = 0; j < 8; ++j) m += q.raw[j];
  return m / 8.0;
}

// ETC1-style block (differential, or individual where the delta does not fit; try_both:
// also the individual mode when the differential one fits).  Returns the squared error.
float encode_etc1(BlockPx p, int flip, bool by_luma, bool try_both, out uint2 blk) {
  SubPx q0 = sub_pixels(p, flip, 0), q1 = sub_pixels(p, flip, 1);
  float3 m0 = sub_mean(q0), m1 = sub_mean(q1);
  int3 a = int3(quant(m0.x, 31), quant(m0.y, 31), quant(m0.z, 31));
  int3 b = int3(quant(m1.x, 31), quant(m1.y, 31), quant(m1.z, 31));
  int3 d = b - a;
  bool diff_ok = all(d >= int3(-4, -4, -4)) && all(d <= int3(3, 3, 3));
  float best = 3.0e38;
  blk        = uint2(0, 0);
  if (diff_ok) {
    uint hi = 2u | uint(flip);
    hi |= (uint(a.x) << 27) | (uint(d.x & 7) << 24) | (uint(a.y) << 19) | (uint(d.y & 7) << 16) | (uint(a.z) << 11)
          | (uint(d.z & 7) << 8);
    uint lo = 0;
    int3 b0 = int3(expand5(a.x), expand5(a.y), expand5(a.z));
    int3 b1 = int3(expand5(b.x), expand5(b.y), expand5(b.z));
    int t0  = fit_subblock(q0, b0, by_luma, lo);
    int t1  = fit_subblock(q1, b1, by_luma, lo);
    hi |= (uint(t0) << 5) | (uint(t1) << 2);
    float e = etc_sse(p, hi, lo);
    if (e < best) {
      best = e;
      blk  = uint2(hi, lo);
    }
  }
  if (!diff_ok || try_both) {
    int3 c0 = int3(quant(m0.x, 15), quant(m0.y, 15), quant(m0.z, 15));
    int3 c1 = int3(quant(m1.x, 15), quant(m1.y, 15), quant(m1.z, 15));
    uint hi = uint(flip);
    hi |= (uint(c0.x) << 28) | (uint(c1.x) << 24) | (uint(c0.y) << 20) | (uint(c1.y) << 16) | (uint(c0.z) << 12)
          | (uint(c1.z) << 8);
    uint lo = 0;
    int t0  = fit_subblock(q0, int3(expand4(c0.x), expand4(c0.y), expand4(c0.z)), by_luma, lo);
    int t1  = fit_subblock(q1, int3(expand4(c1.x), expand4(c1.y), expand4(c1.z)), by_luma, lo);
    hi |= (uint(t0) << 5) | (uint(t1) << 2);
    float e = etc_sse(p, hi, lo);
    if (e < best) {
      best = e;
      blk  = uint2(hi, lo);
    }
  }
  return best;
}

// Planar mode: a least-squares plane c(x, y) = O + x (H - O) / 4 + y (V - O) / 4.
float encode_planar(BlockPx p, out uint2 blk) {
  // Normal equations of the basis (1 - x/4 - y/4, x/4, y/4), the same for every channel.
  float3x3 M   = float3x3(0, 0, 0, 0, 0, 0, 0, 0, 0);
  float3 rhs_r = float3(0, 0, 0), rhs_g = float3(0, 0, 0), rhs_b = float3(0, 0, 0);
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    float x = float(i & 3), y = float(i >> 2);
    float3 a = float3(1.0 - x / 4.0 - y / 4.0, x / 4.0, y / 4.0);
    M[0] += a.x * a;
    M[1] += a.y * a;
    M[2] += a.z * a;
    rhs_r += a * p.r[i];
    rhs_g += a * p.g[i];
    rhs_b += a * p.b[i];
  }
  float det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
              + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
  float3x3 inv;
  inv[0][0] = (M[1][1] * M[2][2] - M[1][2] * M[2][1]) / det;
  inv[0][1] = (M[0][2] * M[2][1] - M[0][1] * M[2][2]) / det;
  inv[0][2] = (M[0][1] * M[1][2] - M[0][2] * M[1][1]) / det;
  inv[1][0] = (M[1][2] * M[2][0] - M[1][0] * M[2][2]) / det;
  inv[1][1] = (M[0][0] * M[2][2] - M[0][2] * M[2][0]) / det;
  inv[1][2] = (M[0][2] * M[1][0] - M[0][0] * M[1][2]) / det;
  inv[2][0] = (M[1][0] * M[2][1] - M[1][1] * M[2][0]) / det;
  inv[2][1] = (M[0][1] * M[2][0] - M[0][0] * M[2][1]) / det;
  inv[2][2] = (M[0][0] * M[1][1] - M[0][1] * M[1][0]) / det;
  // [O, H, V] per channel.
  float3 vr = float3(dot(inv[0], rhs_r), dot(inv[1], rhs_r), dot(inv[2], rhs_r));
  float3 vg = float3(dot(inv[0], rhs_g), dot(inv[1], rhs_g), dot(inv[2], rhs_g));
  float3 vb = float3(dot(inv[0], rhs_b), dot(inv[1], rhs_b), dot(inv[2], rhs_b));
  uint RO = uint(quant(vr.x, 63)), RH = uint(quant(vr.y, 63)), RV = uint(quant(vr.z, 63));
  uint GO = uint(quant(vg.x, 127)), GH = uint(quant(vg.y, 127)), GV = uint(quant(vg.z, 127));
  uint BO = uint(quant(vb.x, 63)), BH = uint(quant(vb.y, 63)), BV = uint(quant(vb.z, 63));
  uint hi = (RO << 25) | (((GO >> 6) & 1) << 24) | ((GO & 63) << 17) | (((BO >> 5) & 1) << 16)
            | (((BO >> 3) & 3) << 11) | ((BO & 7) << 7) | (((RH >> 1) & 31) << 2) | (RH & 1) | 2u;
  uint lo = (GH << 25) | (BH << 19) | (RV << 13) | (GV << 6) | BV;
  // Free bits: R and G must not overflow, B must (that selects planar).
  hi |= ((hi >> 26) & 1) << 31;
  hi |= ((hi >> 18) & 1) << 23;
  uint s1 = (hi >> 11) & 3, s2 = (hi >> 8) & 3;
  if (s1 + s2 <= 3)
    hi |= 1u << 10;
  else
    hi |= 7u << 13;
  blk = uint2(hi, lo);
  return etc_sse(p, hi, lo);
}

uint bswap(uint v) { return (v >> 24) | ((v >> 8) & 0xff00) | ((v << 8) & 0xff0000) | (v << 24); }
// The block in file byte order, as two little-endian words.
uint2 file_order(uint2 blk) { return uint2(bswap(blk.x), bswap(blk.y)); }

// hint_valid, flat, e_hl, e_lh, e_hh: the wavelet hints (see BlockHints in block_codecs.hpp).
public uint2 etc2_encode_guided(BlockPx p, bool hint_valid, bool flat, float e_hl, float e_lh, float e_hh,
                                bool luma_fit, bool both_flips, float planar_energy) {
  int flip;
  if (hint_valid) {
    flip = e_lh > e_hl ? 1 : 0;
  } else {
    float v[2] = { 0.0, 0.0 };
    [ForceUnroll]
    for (int f = 0; f < 2; ++f)
      [ForceUnroll]
      for (int s = 0; s < 2; ++s) {
        float my = 0.0;
        [ForceUnroll]
        for (int i = 0; i < 16; ++i)
          if (sub_of(f, i) == s) my += p.y[i];
        my /= 8.0;
        [ForceUnroll]
        for (int i = 0; i < 16; ++i)
          if (sub_of(f, i) == s) v[f] += (p.y[i] - my) * (p.y[i] - my);
      }
    flip = v[1] < v[0] ? 1 : 0;
  }
  uint2 best_blk;
  float best = encode_etc1(p, flip, luma_fit, false, best_blk);
  if (both_flips) {
    uint2 cand;
    float e = encode_etc1(p, 1 - flip, luma_fit, false, cand);
    if (e < best) {
      best     = e;
      best_blk = cand;
    }
  }
  bool smooth = hint_valid && (flat || (e_hl + e_lh + e_hh) < planar_energy);
  if (smooth) {
    uint2 cand;
    float e = encode_planar(p, cand);
    if (e < best) best_blk = cand;
  }
  return file_order(best_blk);
}

public uint2 etc2_encode_reference(BlockPx p) {
  float best = 3.0e38;
  uint2 best_blk = uint2(0, 0);
  for (int flip = 0; flip < 2; ++flip) {
    uint2 cand;
    float e = encode_etc1(p, flip, false, true, cand);
    if (e < best) {
      best     = e;
      best_blk = cand;
    }
  }
  uint2 cand;
  float e = encode_planar(p, cand);
  if (e < best) best_blk = cand;
  return file_order(best_blk);
}
