// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// BC1 (DXT1, RGB) block encoders: the GPU counterparts of bc1_encode_guided() and
// bc1_encode_reference() in block_codecs.cpp, step for step.
//   guided:    endpoints from the colour line regressed on luma, indices by nearest
//              RGB, least-squares refinements (the CPU defaults)
//   reference: principal axis (power iteration), inset, nearest-RGB indices, 2
//              least-squares refinements; also the guided encoder's fallback for
//              iso-luminant blocks
// A block is returned as two 32-bit words, little-endian: colour0 | colour1 << 16, then
// the 2-bit indices (pixel i = 4 y + x at bits 2 i).

// A 4x4 block: pixel (x, y) at index 4 y + x.  RGB on the 0..255 scale (not clamped),
// and the luma of each pixel.
public struct BlockPx {
  public float r[16];
  public float g[16];
  public float b[16];
  public float y[16];
};

public float clamp255(float v) { return clamp(v, 0.0, 255.0); }

// 0..255 -> 0..maxq, rounding half up (the CPU's lround on non-negative values).
public int quant(float v, int maxq) {
  return clamp(int(floor(clamp255(v) * float(maxq) / 255.0 + 0.5)), 0, maxq);
}

uint q565(float3 c) { return uint((quant(c.x, 31) << 11) | (quant(c.y, 63) << 5) | quant(c.z, 31)); }

int3 unpack565(uint c) {
  int r5 = int((c >> 11) & 31), g6 = int((c >> 5) & 63), b5 = int(c & 31);
  return int3((r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4), (b5 << 3) | (b5 >> 2));
}

int3 pal_color(uint c0, uint c1, uint k) {
  int3 a = unpack565(c0), b = unpack565(c1);
  if (k == 0) return a;
  if (k == 1) return b;
  if (c0 > c1) return k == 2 ? (2 * a + b) / 3 : (a + 2 * b) / 3;
  return k == 2 ? (a + b) / 2 : int3(0, 0, 0);
}

float3 px_rgb(BlockPx p, int i) { return float3(clamp255(p.r[i]), clamp255(p.g[i]), clamp255(p.b[i])); }

// Indices by nearest palette colour (full RGB, 4-colour mode).
uint indices_rgb(BlockPx p, uint c0, uint c1) {
  float3 pal[4];
  [ForceUnroll]
  for (uint k = 0; k < 4; ++k) pal[k] = float3(pal_color(c0, c1, k));
  uint bits = 0;
  // Unrolled: arrays indexed by constants only stay in registers (else: scratch memory).
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    float3 v    = px_rgb(p, i);
    float best  = 3.0e38;
    uint bk     = 0;
    [ForceUnroll]
    for (uint k = 0; k < 4; ++k) {
      float3 d = v - pal[k];
      float e  = dot(d, d);
      if (e < best) {
        best = e;
        bk   = k;
      }
    }
    bits |= bk << (2 * i);
  }
  return bits;
}

float block_sse(BlockPx p, uint2 blk) {
  uint c0 = blk.x & 0xffff, c1 = blk.x >> 16;
  // The palette once, picked by selects (an index from the data would put an array in memory).
  float3 q0 = float3(pal_color(c0, c1, 0)), q1 = float3(pal_color(c0, c1, 1));
  float3 q2 = float3(pal_color(c0, c1, 2)), q3 = float3(pal_color(c0, c1, 3));
  float e = 0.0;
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    uint k   = (blk.y >> (2 * i)) & 3;
    float3 c = k == 0 ? q0 : (k == 1 ? q1 : (k == 2 ? q2 : q3));
    float3 d = c - px_rgb(p, i);
    e += dot(d, d);
  }
  return e;
}

// Encodes with endpoints a, b; returns the block's squared error.
float bc1_try(BlockPx p, float3 a, float3 b, out uint2 blk) {
  uint c0 = q565(a), c1 = q565(b);
  uint bits = 0;
  if (c0 != c1) {
    if (c0 < c1) {
      uint t = c0;
      c0     = c1;
      c1     = t;
    }
    bits = indices_rgb(p, c0, c1);
  }
  // c0 == c1: one colour, 3-colour mode with every index 0.
  blk = uint2(c0 | (c1 << 16), bits);
  return block_sse(p, blk);
}

// Least-squares endpoints for fixed indices (4-colour mode).
bool ls_endpoints(BlockPx p, uint bits, out float3 e0, out float3 e1) {
  float aa = 0, ab = 0, bb = 0;
  float3 ax = float3(0, 0, 0), bx = float3(0, 0, 0);
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    uint k  = (bits >> (2 * i)) & 3;
    float a = k == 0 ? 1.0 : (k == 1 ? 0.0 : (k == 2 ? 2.0 / 3.0 : 1.0 / 3.0));
    float b = 1.0 - a;
    float3 v = float3(p.r[i], p.g[i], p.b[i]);
    aa += a * a;
    ab += a * b;
    bb += b * b;
    ax += a * v;
    bx += b * v;
  }
  float det = aa * bb - ab * ab;
  e0        = float3(0, 0, 0);
  e1        = float3(0, 0, 0);
  if (abs(det) < 1e-6) return false;
  float f = 1.0 / det;
  e0      = (ax * bb - bx * ab) * f;
  e1      = (bx * aa - ax * ab) * f;
  return true;
}

float bc1_refine(BlockPx p, inout uint2 blk, float sse) {
  uint c0 = blk.x & 0xffff, c1 = blk.x >> 16;
  if (c0 <= c1) return sse;
  float3 e0, e1;
  if (!ls_endpoints(p, blk.y, e0, e1)) return sse;
  uint2 cand;
  float s = bc1_try(p, e0, e1, cand);
  if (s < sse) {
    blk = cand;
    return s;
  }
  return sse;
}

public float3 block_mean(BlockPx p) {
  float3 m = float3(0, 0, 0);
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) m += float3(p.r[i], p.g[i], p.b[i]);
  return m / 16.0;
}

public uint2 bc1_encode_reference(BlockPx p) {
  float3 m = block_mean(p);
  float3x3 cov = float3x3(0, 0, 0, 0, 0, 0, 0, 0, 0);
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    float3 d = float3(p.r[i], p.g[i], p.b[i]) - m;
    cov[0] += d.x * d;
    cov[1] += d.y * d;
    cov[2] += d.z * d;
  }
  uint2 blk;
  float3 v = float3(cov[0].x + cov[0].y + cov[0].z, cov[1].x + cov[1].y + cov[1].z, cov[2].x + cov[2].y + cov[2].z);
  float n  = length(v);
  if (n < 1e-9) {
    bc1_try(p, m, m, blk);
    return blk;
  }
  for (int it = 0; it < 8; ++it) {
    float3 nv = float3(dot(cov[0], v), dot(cov[1], v), dot(cov[2], v));
    n         = length(nv);
    if (n < 1e-12) break;
    v = nv / n;
  }
  v          = normalize(v);
  float pmin = 1e30, pmax = -1e30;
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    float t = dot(float3(p.r[i], p.g[i], p.b[i]) - m, v);
    pmin    = min(pmin, t);
    pmax    = max(pmax, t);
  }
  float inset = (pmax - pmin) / 16.0;
  pmin += inset;
  pmax -= inset;
  float sse = bc1_try(p, m + v * pmax, m + v * pmin, blk);
  for (int it = 0; it < 2; ++it) sse = bc1_refine(p, blk, sse);
  return blk;
}

public uint2 bc1_encode_guided(BlockPx p, int refine_iters, bool flat) {
  float3 m = block_mean(p);
  float my = 0, ymin = p.y[0], ymax = p.y[0];
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    my += p.y[i];
    ymin = min(ymin, p.y[i]);
    ymax = max(ymax, p.y[i]);
  }
  my /= 16.0;
  uint2 blk;
  if (flat) {
    // A flat block (wavelet hints): one colour, the block's mean.
    bc1_try(p, m, m, blk);
    return blk;
  }
  // The colour line parameterized by luma: each channel regressed on Y.
  float vy = 0;
  float3 cv = float3(0, 0, 0);
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    float dy = p.y[i] - my;
    vy += dy * dy;
    cv += dy * (float3(p.r[i], p.g[i], p.b[i]) - m);
  }
  if (vy < 1e-3) return bc1_encode_reference(p);  // iso-luminant or flat
  float3 s  = cv / vy;
  float3 hi = m + s * (ymax - my);
  float3 lo = m + s * (ymin - my);
  float sse = bc1_try(p, hi, lo, blk);
  for (int it = 0; it < refine_iters; ++it) sse = bc1_refine(p, blk, sse);
  return blk;
}
