// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// Alpha block encoders: the GPU counterparts of bc3_alpha_encode() and eac_alpha_encode()
// in block_codecs.cpp, step for step and on integers only, so that the same 8-bit alpha
// gives the same block.
//   BC3: the 8-value mode on endpoints around the block's range (+-1), then one round of
//        least squares; where the block has a 0 or a 255, also the 6-value mode (with
//        exact 0 and 255) around the range of the other pixels.
//   EAC (ETC2 RGBA8): every table, with the two multipliers and three base values around
//        those that span the block's range.
// The lowest sum of squared errors wins (the first on ties).  A block is returned as two
// 32-bit words in file byte order (little-endian words of the block's bytes).

// A pixel's alpha on 8 bits: clamped to 0..255, rounded half up (alpha8() on the CPU).
public uint alpha8(float a) { return uint(floor(clamp(a, 0.0, 255.0) + 0.5)); }

int floor_div(int p, int q) { return p >= 0 ? p / q : -((-p + q - 1) / q); }

// Puts 3 bits at bit s of a 48-bit field held as hi (bits 32..47) and lo (bits 0..31).
void put3(uint v, int s, inout uint hi, inout uint lo) {
  if (s >= 32) {
    hi |= v << uint(s - 32);
  } else {
    lo |= v << uint(s);
    if (s > 29) hi |= v >> uint(32 - s);
  }
}

// The eight values of a BC3 alpha block.
void bc3_values(int a0, int a1, out int v[8]) {
  v[0] = a0;
  v[1] = a1;
  if (a0 > a1) {
    [ForceUnroll]
    for (int k = 1; k <= 6; ++k) v[k + 1] = ((7 - k) * a0 + k * a1 + 3) / 7;
  } else {
    [ForceUnroll]
    for (int k = 1; k <= 4; ++k) v[k + 1] = ((5 - k) * a0 + k * a1 + 2) / 5;
    v[6] = 0;
    v[7] = 255;
  }
}

// Sum of squared errors with each pixel at its nearest value (the first on ties); idx gets
// the choices.  Stops (returning limit) once the sum reaches limit.
int alpha_fit(uint a[16], int v[8], out uint idx[16], int limit) {
  int sse = 0;
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) idx[i] = 0;
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    int best = 0x40000000;
    uint bi  = 0;
    [ForceUnroll]
    for (int k = 0; k < 8; ++k) {
      int d = int(a[i]) - v[k];
      if (d * d < best) {
        best = d * d;
        bi   = uint(k);
      }
    }
    idx[i] = bi;
    sse += best;
    if (sse >= limit) return limit;
  }
  return sse;
}

struct Bc3Best {
  int sse;
  int a0, a1;
  uint idx[16];
};

void bc3_try(uint a[16], int a0, int a1, inout Bc3Best b) {
  if (a0 < 0 || a0 > 255 || a1 < 0 || a1 > 255) return;
  int v[8];
  uint idx[16];
  bc3_values(a0, a1, v);
  int e = alpha_fit(a, v, idx, b.sse);
  if (e < b.sse) {
    b.sse = e;
    b.a0  = a0;
    b.a1  = a1;
    b.idx = idx;
  }
}

// The weight of a0 in value k, in sevenths (8 values) or fifths (6 values); -1: 0 or 255.
int bc3_weight(bool mode8, uint k) {
  if (k == 0) return mode8 ? 7 : 5;
  if (k == 1) return 0;
  if (mode8) return 8 - int(k);
  return k < 6 ? 6 - int(k) : -1;
}

void bc3_refine(uint a[16], bool mode8, inout Bc3Best b) {
  int den = mode8 ? 7 : 5;
  int aa = 0, ab = 0, bb = 0, ax = 0, bx = 0;
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    int w = bc3_weight(mode8, b.idx[i]);
    if (w >= 0) {
      int wb = den - w;
      aa += w * w;
      ab += w * wb;
      bb += wb * wb;
      ax += w * int(a[i]);
      bx += wb * int(a[i]);
    }
  }
  int det = aa * bb - ab * ab;
  if (det == 0) return;
  int c0 = floor_div(2 * den * (ax * bb - bx * ab) + det, 2 * det);
  int c1 = floor_div(2 * den * (bx * aa - ax * ab) + det, 2 * det);
  for (int d0 = -1; d0 <= 1; ++d0)
    for (int d1 = -1; d1 <= 1; ++d1) {
      int a0 = c0 + d0, a1 = c1 + d1;
      if ((a0 > a1) == mode8) bc3_try(a, a0, a1, b);
    }
}

public uint2 bc3_alpha_encode(uint a[16]) {
  int mn = 255, mx = 0, mn6 = 255, mx6 = 0;
  bool ext = false;
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    int v = int(a[i]);
    mn    = min(mn, v);
    mx    = max(mx, v);
    if (v == 0 || v == 255) {
      ext = true;
    } else {
      mn6 = min(mn6, v);
      mx6 = max(mx6, v);
    }
  }
  Bc3Best b;
  b.sse = 0x40000000;
  b.a0  = mn;
  b.a1  = mn;
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) b.idx[i] = 0;
  if (mn == mx) {
    b.sse = 0;
  } else {
    Bc3Best b8 = b;
    for (int d0 = -1; d0 <= 1; ++d0)
      for (int d1 = -1; d1 <= 1; ++d1)
        if (mx + d0 > mn + d1) bc3_try(a, mx + d0, mn + d1, b8);
    int prev = -1;
    for (int it = 0; it < 1 && b8.sse > 0 && b8.sse != prev; ++it) {
      prev = b8.sse;
      bc3_refine(a, true, b8);
    }
    b = b8;
    if (ext && b.sse > 0) {
      Bc3Best b6 = b;
      if (mn6 > mx6) {
        mn6 = 0;
        mx6 = 0;
      }
      for (int d0 = -1; d0 <= 1; ++d0)
        for (int d1 = -1; d1 <= 1; ++d1)
          if (mn6 + d0 <= mx6 + d1) bc3_try(a, mn6 + d0, mx6 + d1, b6);
      prev = -1;
      for (int it = 0; it < 1 && b6.sse > 0 && b6.a0 <= b6.a1 && b6.sse != prev; ++it) {
        prev = b6.sse;
        bc3_refine(a, false, b6);
      }
      b = b6;
    }
  }
  // Bytes: a0, a1, then the 3-bit indices (pixel i at bit 3 i of the next 6 bytes).
  uint hi = 0, lo = 0;
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) put3(b.idx[i] & 7u, 3 * i, hi, lo);
  return uint2(uint(b.a0) | (uint(b.a1) << 8) | ((lo & 0xffffu) << 16), (lo >> 16) | (hi << 16));
}

static const int kEac[128] = {
  -3, -6, -9, -15, 2, 5, 8, 14,  -3, -7, -10, -13, 2, 6, 9, 12,  -2, -5, -8, -13, 1, 4, 7, 12,
  -2, -4, -6, -13, 1, 3, 5, 12,  -3, -6, -8, -12, 2, 5, 7, 11,   -3, -7, -9, -11, 2, 6, 8, 10,
  -4, -7, -8, -11, 3, 6, 7, 10,  -3, -5, -8, -11, 2, 4, 7, 10,   -2, -6, -8, -10, 1, 5, 7, 9,
  -2, -5, -8, -10, 1, 4, 7, 9,   -2, -4, -8, -10, 1, 3, 7, 9,    -2, -5, -7, -10, 1, 4, 6, 9,
  -3, -4, -7, -10, 2, 3, 6, 9,   -1, -2, -3, -10, 0, 1, 2, 9,    -4, -6, -8, -9, 3, 5, 7, 8,
  -3, -5, -7, -9, 2, 4, 6, 8};

uint bswap32(uint v) { return (v >> 24) | ((v >> 8) & 0xff00u) | ((v << 8) & 0xff0000u) | (v << 24); }

public uint2 eac_alpha_encode(uint a[16], bool fast) {
  int mn = 255, mx = 0;
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    mn = min(mn, int(a[i]));
    mx = max(mx, int(a[i]));
  }
  int best = 0x40000000, bbase = mn, bmult = 1, btab = 13;
  uint bidx[16];
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) bidx[i] = 4;  // table 13, index 4: modifier 0
  if (mn != mx) {
    for (int t = 0; t < 16 && best > 0; ++t) {
      int lo = kEac[8 * t + 3], hi = kEac[8 * t + 7];
      int m0 = max(1, (mx - mn) / (hi - lo)), m1 = min(15, m0 + 1), dbr = 1;
      if (fast) {
        m0  = min(15, max(1, ((mx - mn) * 2 + (hi - lo)) / (2 * (hi - lo))));
        m1  = m0;
        dbr = 0;
      }
      for (int m = m0; m <= m1; ++m) {
        int bc = (2 * (mx + mn) - (hi + lo) * m * 2 + 2) / 4;
        for (int db = -dbr; db <= dbr; ++db) {
          int base = bc + db;
          if (base < 0 || base > 255) continue;
          int v[8];
          [ForceUnroll]
          for (int k = 0; k < 8; ++k) v[k] = clamp(base + kEac[8 * t + k] * m, 0, 255);
          uint idx[16];
          int e = alpha_fit(a, v, idx, best);
          if (e < best) {
            best  = e;
            bbase = base;
            bmult = m;
            btab  = t;
            bidx  = idx;
          }
        }
      }
    }
  }
  // 64 bits, big-endian: base, multiplier, table, then the indices column by column
  // (pixel (x, y) is the (4 x + y)-th), the first in the highest bits.
  uint hi = 0, lo = 0;
  [ForceUnroll]
  for (int x = 0; x < 4; ++x)
    [ForceUnroll]
    for (int y = 0; y < 4; ++y) put3(bidx[4 * y + x], 45 - 3 * (4 * x + y), hi, lo);
  uint w_hi = (uint(bbase) << 24) | (uint(bmult) << 20) | (uint(btab) << 16) | hi;
  return uint2(bswap32(w_hi), bswap32(lo));
}
