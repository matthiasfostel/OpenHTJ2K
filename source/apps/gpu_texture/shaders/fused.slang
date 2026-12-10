// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// Stage 4 of the texture pipeline: one workgroup per 32 x 32 region of the finest
// resolution of a tile.  The GPU counterpart of the fused-region loop of
// texture_pipeline.cpp (Pipeline::tile, stage 4):
//   - luma-like components (Y, or each of R, G, B, or grey): the last two synthesis levels
//     with a halo, from the full LL plane two levels down (stage 3) - the intermediate
//     half-resolution window gives mip 1 as well;
//   - chroma components: one synthesis level from the full LL plane one level down;
//   - the region's pixels of mips 0 and 1 kept in workgroup memory as fp16 pairs.
//   - an alpha component (alpha formats) like a luma-like one, but out of the hints;
// Output: the region's pixels of mips 0 and 1 (pix); fused_encode then writes the BC1 or
// ETC2 blocks (BC3 / ETC2 RGBA8: an alpha block first), and on request the RGB pixels of
// mips 0 and 1 as debug images.
//
// Workgroup memory (WebGPU baseline: 16 KB): SW 2112 floats (synthesis scratch: extended
// window <= 40 x 40, half-resolution window <= 22 x 22) = 8448 bytes.  256 invocations.
// The pixels go to the pix buffer, and fused_encode (one invocation per block) encodes
// them.

struct PlaneDesc {
  uint offset;
  int x0, y0, x1, y1;
  uint stride;
  uint buf;  // which component buffer (data0 .. data3) holds the plane
  uint pad1;
};

struct CompParams {
  PlaneDesc llsrc;    // luma-like: LL of resolution nl - 2; chroma: LL of nl - 1
  PlaneDesc b1[3];    // HL, LH, HH of resolution nl - 1 (luma-like only)
  PlaneDesc b0[3];    // HL, LH, HH of resolution nl
  float unit;         // coefficient -> 8-bit sample scale
  float dc8;          // DC offset on the 8-bit scale
  float g1;           // gain of the LL band of resolution nl - 1 (ll_gain)
  uint luma_like;
  float u8;           // sample -> 8-bit scale (for the RCT, which works on integer samples)
  float gl0, gl1;     // hints: gains of the LL bands they read for mips 0 and 1
  uint pad0;
  PlaneDesc b2[3];    // hints: HL, LH, HH of resolution nl - 2 (mip 1, luma-like)
  PlaneDesc llk1;     // hints for mip 1: luma-like LL of nl - 3; chroma LL of nl - 2
};

struct FusedParams {
  CompParams comp[4];  // colour (nc), then alpha
  int U0, U1, V0, V1;          // resolution nl of the tile (absolute)
  int R1u0, R1u1, R1v0, R1v1;  // resolution nl - 1 of the tile
  int ox0, oy0, ox1, oy1;      // texture origins (absolute coordinates of texel 0) of mips 0 and 1
  uint w0, h0, w1, h1;         // sizes of mips 0 and 1
  uint nc, ycc, transformation, gy0;  // gy0: the dispatch's first row of regions
  uint out0, out1, pix1, pad2;  // float offsets of the mip 0 and mip 1 debug images; pix: mip 1's planes
  uint flags;                   // 1: debug images, 2: blocks, 4: reference encoder, 8: ETC2 (else BC1),
                                // 16: wavelet hints, 32: ETC2 luma fit, 64: ETC2 both flips,
                                // 128: EAC fast
  uint bw0, bw1;                // blocks per row of mips 0 and 1
  uint refine;                  // least-squares refinements of the guided encoder
  uint blk0, blk1, pitch0, pitch1;  // word offsets of the mip 0 and mip 1 blocks; pix: words per row
  float flat_thr, planar_energy;
  uint nl;
  uint alpha;  // the alpha component (its planes, comp[], pix), ~0u: none (alpha 255)
};

// Components synthesized: colour, then alpha.
uint ncp() { return P.nc + (P.alpha != 0xffffffffu ? 1u : 0u); }

[[vk::binding(0, 0)]] ConstantBuffer<FusedParams> P;
// The tile's planes: one buffer per component (WebGPU caps the size of one binding;
// 128 MB in the baseline).
[[vk::binding(1, 0)]] StructuredBuffer<float> data0;
[[vk::binding(2, 0)]] StructuredBuffer<float> data1;
[[vk::binding(3, 0)]] StructuredBuffer<float> data2;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> outbuf;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> blocks;
// The pixels of mips 0 and 1 between fused_region and fused_encode, per component (DC-free,
// on the 8-bit scale, as fp16 pairs: two texels to a word, row pitch pitch0 / pitch1
// words): mip 0 of component c at c * pitch0 * h0; mip 1 at pix1 + c * pitch1 * h1 (the
// luma-like components; chroma's mip 1 is its LL plane, read straight away).
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> pix;
// The wavelet hints of the mip 0 blocks (flag 16), 5 floats per block (e_hl, e_lh, e_hh,
// ll_step, e_chroma; see hints()), gathered by fused_region from the subband samples it
// has loaded anyway, for fused_encode; then those of the mip 1 blocks (hint1_base()).
[[vk::binding(7, 0)]] RWStructuredBuffer<float> hintbuf;
// The alpha component's planes (of RGBA; grey + alpha has it in data1).
[[vk::binding(8, 0)]] StructuredBuffer<float> data3;

import bc1;
import etc2;
import alpha;

static const int REGION = 32;
static const int EXTMAX = 1600;  // (32 + 2 * 4)^2
static const int W1BASE = 1600;  // half-resolution window, <= 22 x 22 (512 floats)
groupshared float SW[2112];
groupshared float HG[192];  // hints: mean |detail| one level down, per block and orientation
groupshared float HE[320];  // hints: e_hl, e_lh, e_hh, ll_step, e_chroma per block (64 each)
// Mip 1 hints of the region's 4 x 4 blocks: mean |detail| at nl - 1 (HF1) and nl - 2 (HG1)
// per orientation and block, and e_hl, e_lh, e_hh, ll_step, e_chroma per block (16 each).
groupshared float HF1[48];
groupshared float HG1[48];
groupshared float HE1[80];

// The window synth() loaded last (absolute coordinates of SW[0], its size, the resolution's
// extent), and the region, for the hints.
static int g_sx0, g_sy0, g_sW, g_sH, g_u0, g_u1, g_v0, g_v1;
static int g_rx0, g_ry0;
static int g_m1x0, g_m1y0;  // the region's first mip 1 sample (resolution nl - 1)
static bool g_hint1;        // gather the mip 1 hints too

// Where the mip 1 hints start in hintbuf (after the mip 0 blocks').
uint hint1_base() { return 5u * P.bw0 * ((P.h0 + 3u) / 4u); }

static const float kAlpha = -1.586134342059924;
static const float kBeta  = -0.052980118572961;
static const float kGamma = 0.882911075530934;
static const float kDelta = 0.443506852043971;

// Whole-sample symmetric extension of [i0, i1): reflections instead of a modulo (the
// windows reach at most a few samples past the ends; a short extent reflects repeatedly).
int pse(int i, int i0, int i1) {
  if (i1 - i0 <= 1) return i0;
  while (i < i0 || i >= i1) i = i < i0 ? 2 * i0 - i : 2 * (i1 - 1) - i;
  return i;
}

float fetch(PlaneDesc b, int x, int y) {
  uint i = b.offset + uint(y - b.y0) * b.stride + uint(x - b.x0);
  if (b.buf == 0u) return data0[i];
  if (b.buf == 1u) return data1[i];
  if (b.buf == 2u) return data2[i];
  return data3[i];
}

int margin() { return P.transformation == 0 ? 4 : 2; }

// Range [l0, l1) of LL samples read to synthesize [w0, w1) of a resolution [u0, u1).
void ll_range(int u0, int u1, int w0, int w1, out int l0, out int l1) {
  int m  = (u1 - u0 > 1) ? margin() : 0;
  int lo = 0x7fffffff, hi = -0x7fffffff;
  for (int i = w0 - m; i < w1 + m; ++i) {
    int j = pse(i, u0, u1);
    if ((j & 1) != 0) continue;
    lo = min(lo, j >> 1);
    hi = max(hi, j >> 1);
  }
  l0 = lo;
  l1 = hi + 1;
}

// One lifting step over every line: positions p in [1, n - 1) whose absolute index
// first + p has parity par.  The 16 x 16 invocations take lines by ly and positions by lx.
void lift_step(int nlines, int n, int W, int first, int par, float c, uint mode, bool along_x, uint2 lt) {
  int p0  = 1 + (((par - (first + 1)) % 2 + 2) % 2);  // first position of that parity
  int cnt = n - 1 > p0 ? (n - p0) / 2 : 0;            // positions p0, p0 + 2, ... < n - 1
  for (int line = int(lt.y); line < nlines; line += 16)
  for (int j = int(lt.x); j < cnt; j += 16) {
    int p    = p0 + 2 * j;
    int at   = along_x ? line * W + p : p * W + line;
    int step = along_x ? 1 : W;
    float a  = SW[at - step];
    float b  = SW[at + step];
    float x  = SW[at];
    if (mode == 0)
      x = x - c * (a + b);
    else if (mode == 1)
      x = x - floor((a + b + 2.0) * 0.25);
    else
      x = x + floor((a + b) * 0.5);
    SW[at] = x;
  }
  GroupMemoryBarrierWithGroupSync();
}

void lift_all(int nlines, int n, int W, int first, bool along_x, uint2 lt) {
  if (P.transformation == 0) {
    lift_step(nlines, n, W, first, 0, kDelta, 0, along_x, lt);
    lift_step(nlines, n, W, first, 1, kGamma, 0, along_x, lt);
    lift_step(nlines, n, W, first, 0, kBeta, 0, along_x, lt);
    lift_step(nlines, n, W, first, 1, kAlpha, 0, along_x, lt);
  } else {
    lift_step(nlines, n, W, first, 0, 0.0, 1, along_x, lt);
    lift_step(nlines, n, W, first, 1, 0.0, 2, along_x, lt);
  }
}

// Sample (bx, by) of a plane whose samples sit at (2 bx + px, 2 by + py) of the window
// synth() loaded: from SW where the window holds it (unextended), else from the buffer.
// The same value either way.
float sw_or_fetch(PlaneDesc b, int bx, int by, int px, int py) {
  int xx = 2 * bx + px, yy = 2 * by + py;
  int qx = xx - g_sx0, qy = yy - g_sy0;
  if (xx >= g_u0 && xx < g_u1 && yy >= g_v0 && yy < g_v1 && qx >= 0 && qy >= 0 && qx < g_sW && qy < g_sH)
    return SW[qy * g_sW + qx];
  return fetch(b, bx, by);
}
// mean_abs() of a detail band of orientation o (0 HL, 1 LH, 2 HH) of the loaded window.
float mean_abs_sw(PlaneDesc b, int o, int x0, int x1, int y0, int y1) {
  x0 = max(x0, b.x0);
  y0 = max(y0, b.y0);
  x1 = min(x1, b.x1);
  y1 = min(y1, b.y1);
  if (x0 >= x1 || y0 >= y1) return 0.0;
  int px = o == 1 ? 0 : 1, py = o == 0 ? 0 : 1;
  float s = 0.0;
  for (int y = y0; y < y1; ++y)
    for (int x = x0; x < x1; ++x) s += abs(sw_or_fetch(b, x, y, px, py));
  return s / float((x1 - x0) * (y1 - y0));
}
// An LL sample of the loaded window (even positions), coordinates clamped to the plane.
float ll_sw_clamped(PlaneDesc b, int x, int y) {
  x = clamp(x, b.x0, b.x1 - 1);
  y = clamp(y, b.y0, b.y1 - 1);
  return sw_or_fetch(b, x, y, 0, 0);
}

// hints() for the region's mip 0 blocks, a step at a time as fused_region loads the samples,
// with the same arithmetic in the same order:
//   1: a luma-like component's level nl - 1 window: mean |b1| per orientation (into HG) and
//      the LL step of its LL plane;
//   2: its level nl window: mean |b0|, added to HE with HG as hints() adds them;
//   3: a chroma component's level nl window: the spread of its LL plane.
// And hints(1, ...) for its mip 1 blocks, in the same steps (b1 is in the window of step 1;
// b2 and the LL bands two levels down are read from the planes, as hints() reads them):
//   1: mean |b1| (HF1) and |b2| (HG1) per orientation, and the LL step of llk1;
//   2: HF1 and HG1 added to HE1 as hints() adds them;
//   3: a chroma component's spread of llk1.
void hint_gather(uint mode, CompParams cp, uint tid) {
  hint_gather0(mode, cp, tid);
  if (!g_hint1) return;
  uint b  = tid % 16;
  int ax = g_m1x0 + 4 * int(b % 4), ay = g_m1y0 + 4 * int(b / 4);
  if (mode == 1) {
    if (tid < 48) {
      int o   = int(tid / 16);
      int fx0 = (ax >> 1) - 1, fx1 = ((ax + 4) >> 1) + 1, fy0 = (ay >> 1) - 1, fy1 = ((ay + 4) >> 1) + 1;
      HF1[tid] = mean_abs_sw(cp.b1[o], o, fx0, fx1, fy0, fy1);
    } else if (tid >= 64 && tid < 112) {
      int o    = int(tid - 64) / 16;
      int gx0 = (ax >> 2) - 1, gx1 = (ax >> 2) + 2, gy0 = (ay >> 2) - 1, gy1 = (ay >> 2) + 2;
      HG1[tid - 64] = mean_abs(cp.b2[o], gx0, gx1, gy0, gy1);
    } else if (tid >= 128 && tid < 144) {
      PlaneDesc L = cp.llk1;
      float gl    = cp.gl1;
      int lx = clamp(ax >> 2, L.x0, L.x1 - 1), ly = clamp(ay >> 2, L.y0, L.y1 - 1);
      float v0 = fetch(L, lx, ly);
      float m  = HE1[48 + b];
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) m = max(m, abs(fetch_clamped(L, lx + dx, ly + dy) - v0) * cp.unit * gl);
      HE1[48 + b] = m;
    }
  } else if (mode == 2) {
    if (tid >= 192 && tid < 240) HE1[tid - 192] += 0.5 * cp.unit * (HF1[tid - 192] + HG1[tid - 192]);
  } else if (tid >= 64 && tid < 80) {
    PlaneDesc C = cp.llk1;
    float gc    = cp.gl1;
    float mn = 3.0e38, mx = -3.0e38;
    for (int y = (ay >> 1) - 1; y < (ay >> 1) + 3; ++y)
      for (int x = (ax >> 1) - 1; x < (ax >> 1) + 3; ++x) {
        float v = fetch_clamped(C, x, y);
        mn      = min(mn, v);
        mx      = max(mx, v);
      }
    HE1[64 + b] = max(HE1[64 + b], (mx - mn) * cp.unit * gc);
  }
}

void hint_gather0(uint mode, CompParams cp, uint tid) {
  uint blk = tid % 64;
  int ax = g_rx0 + 4 * int(blk % 8), ay = g_ry0 + 4 * int(blk / 8);
  if (mode == 1) {
    if (tid < 192) {
      int o   = int(tid / 64);
      int gx0 = (ax >> 2) - 1, gx1 = (ax >> 2) + 2, gy0 = (ay >> 2) - 1, gy1 = (ay >> 2) + 2;
      HG[tid] = mean_abs_sw(cp.b1[o], o, gx0, gx1, gy0, gy1);
    } else {
      PlaneDesc L = cp.llsrc;
      float gl    = cp.gl0;
      int lx = clamp(ax >> 2, L.x0, L.x1 - 1), ly = clamp(ay >> 2, L.y0, L.y1 - 1);
      float v0 = sw_or_fetch(L, lx, ly, 0, 0);
      float m  = HE[192 + blk];
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) m = max(m, abs(ll_sw_clamped(L, lx + dx, ly + dy) - v0) * cp.unit * gl);
      HE[192 + blk] = m;
    }
  } else if (mode == 2) {
    if (tid < 192) {
      int o   = int(tid / 64);
      int fx0 = (ax >> 1) - 1, fx1 = ((ax + 4) >> 1) + 1, fy0 = (ay >> 1) - 1, fy1 = ((ay + 4) >> 1) + 1;
      HE[tid] += 0.5 * cp.unit * (mean_abs_sw(cp.b0[o], o, fx0, fx1, fy0, fy1) + HG[tid]);
    }
  } else if (tid < 64) {
    PlaneDesc C = cp.llsrc;
    float gc    = cp.gl0;
    float mn = 3.0e38, mx = -3.0e38;
    for (int y = (ay >> 1) - 1; y < (ay >> 1) + 3; ++y)
      for (int x = (ax >> 1) - 1; x < (ax >> 1) + 3; ++x) {
        float v = ll_sw_clamped(C, x, y);
        mn      = min(mn, v);
        mx      = max(mx, v);
      }
    HE[256 + blk] = max(HE[256 + blk], (mx - mn) * cp.unit * gc);
  }
}

// The half-resolution window held in SW[W1BASE...] (an LL source for the last level).
struct Window {
  int x0, y0, w;
};

// Synthesizes window [wx0, wx1) x [wy0, wy1) of a resolution [u0, u1) x [v0, v1) into
// SW[0 ...] (extended: (wx1 - wx0 + 2 mx) wide, my rows above).  The LL source is the
// window in SW[W1BASE ...] when ll_shared, else the plane ll.
void synth(int u0, int u1, int v0, int v1, int wx0, int wx1, int wy0, int wy1, bool ll_shared, Window lw,
           PlaneDesc ll, PlaneDesc hl, PlaneDesc lh, PlaneDesc hh, uint2 lt, out int W, out int mx,
           out int my, uint hmode, CompParams cp) {
  uint tid = lt.y * 16 + lt.x;
  bool xs = (u1 - u0) == 1;
  bool ys = (v1 - v0) == 1;
  mx      = xs ? 0 : margin();
  my      = ys ? 0 : margin();
  W       = (wx1 - wx0) + 2 * mx;
  int H   = (wy1 - wy0) + 2 * my;
  for (int k = int(lt.y); k < H; k += 16)
  for (int q = int(lt.x); q < W; q += 16) {
    int idx = k * W + q;
    int yy  = pse(wy0 - my + k, v0, v1);
    int xx  = pse(wx0 - mx + q, u0, u1);
    int bx = xx >> 1, by = yy >> 1;
    float v;
    if ((yy & 1) == 0) {
      if ((xx & 1) == 0)
        v = ll_shared ? SW[W1BASE + (by - lw.y0) * lw.w + (bx - lw.x0)] : fetch(ll, bx, by);
      else
        v = fetch(hl, bx, by);
    } else {
      v = ((xx & 1) == 0) ? fetch(lh, bx, by) : fetch(hh, bx, by);
    }
    SW[idx] = v;
  }
  GroupMemoryBarrierWithGroupSync();
  if (hmode != 0) {
    // The hints read the subband samples just loaded, before the lifting overwrites them.
    g_sx0 = wx0 - mx;
    g_sy0 = wy0 - my;
    g_sW  = W;
    g_sH  = H;
    g_u0  = u0;
    g_u1  = u1;
    g_v0  = v0;
    g_v1  = v1;
    hint_gather(hmode, cp, tid);
    GroupMemoryBarrierWithGroupSync();
  }
  if (!xs) {
    lift_all(H, W, W, wx0 - mx, true, lt);
  } else if ((u0 & 1) != 0 && P.transformation == 1) {
    for (int idx = int(tid); idx < W * H; idx += 256) SW[idx] *= 0.5;
    GroupMemoryBarrierWithGroupSync();
  }
  if (!ys) {
    lift_all(W, H, W, wy0 - my, false, lt);
  } else if ((v0 & 1) != 0 && P.transformation == 1) {
    for (int idx = int(tid); idx < W * H; idx += 256) SW[idx] = floor(SW[idx] * 0.5);
    GroupMemoryBarrierWithGroupSync();
  }
}

uint pack2(float a, float b) { return f32tof16(a) | (f32tof16(b) << 16); }
// Texel (x, y) of component c of mip k (texture coordinates) from pix.
float pix_at(uint k, uint c, int x, int y) {
  uint base = k == 0 ? c * P.pitch0 * P.h0 + uint(y) * P.pitch0 : P.pix1 + c * P.pitch1 * P.h1 + uint(y) * P.pitch1;
  uint w    = pix[base + uint(x >> 1)];
  return f16tof32((x & 1) != 0 ? (w >> 16) : (w & 0xffff));
}

// Component values (8-bit scale, DC-free) -> RGB on the 0..255 scale.
float3 to_rgb(float3 v) {
  if (P.nc == 1) {
    float s = v.x + P.comp[0].dc8;
    return float3(s, s, s);
  }
  float a = v.x, b = v.y, c = v.z;
  if (P.ycc != 0) {
    if (P.transformation == 1) {
      // The RCT on integer samples: the fp16 values, rescaled, round back to them
      // exactly (|error| < 0.5 sample for bit depths up to 16).
      float Y  = round(a / P.comp[0].u8);
      float Cb = round(b / P.comp[1].u8);
      float Cr = round(c / P.comp[2].u8);
      float G  = Y - floor((Cb + Cr) * 0.25);
      a        = (Cr + G) * P.comp[0].u8;
      b        = G * P.comp[1].u8;
      c        = (Cb + G) * P.comp[2].u8;
    } else {
      float Y = a, Cb = b, Cr = c;
      a = Y + 1.402 * Cr;
      b = Y - 0.714136286 * Cr - 0.344136286 * Cb;
      c = Y + 1.772 * Cb;
    }
  }
  return float3(a + P.comp[0].dc8, b + P.comp[1].dc8, c + P.comp[2].dc8);
}

// Wavelet hints of a block (the GPU counterpart of Pipeline::hints): mean absolute luma
// detail per orientation over the block's footprint at its two finest levels, the largest
// LL step around it two levels down, and the spread of chroma one level down.
struct Hints {
  bool valid;
  bool flat;
  float e_hl, e_lh, e_hh, ll_step, e_chroma;
};

float mean_abs(PlaneDesc b, int x0, int x1, int y0, int y1) {
  x0 = max(x0, b.x0);
  y0 = max(y0, b.y0);
  x1 = min(x1, b.x1);
  y1 = min(y1, b.y1);
  if (x0 >= x1 || y0 >= y1) return 0.0;
  float s = 0.0;
  for (int y = y0; y < y1; ++y)
    for (int x = x0; x < x1; ++x) s += abs(fetch(b, x, y));
  return s / float((x1 - x0) * (y1 - y0));
}

float fetch_clamped(PlaneDesc b, int x, int y) { return fetch(b, clamp(x, b.x0, b.x1 - 1), clamp(y, b.y0, b.y1 - 1)); }

// k: 0 for mip 0, 1 for mip 1; (ax, ay): the block's top-left pixel at resolution nl - k.
Hints hints(int k, int ax, int ay) {
  Hints h = { false, false, 0.0, 0.0, 0.0, 0.0, 0.0 };
  if ((P.flags & 16) == 0) return h;
  if (int(P.nl) - k - 2 < 0) return h;  // the LL band two levels down does not exist
  h.valid = true;
  for (uint c = 0; c < P.nc; ++c) {
    CompParams cp = P.comp[c];
    if (cp.luma_like != 0) {
      int fx0 = (ax >> 1) - 1, fx1 = ((ax + 4) >> 1) + 1, fy0 = (ay >> 1) - 1, fy1 = ((ay + 4) >> 1) + 1;
      int gx0 = (ax >> 2) - 1, gx1 = (ax >> 2) + 2, gy0 = (ay >> 2) - 1, gy1 = (ay >> 2) + 2;
      PlaneDesc f0 = k == 0 ? cp.b0[0] : cp.b1[0], f1 = k == 0 ? cp.b0[1] : cp.b1[1], f2 = k == 0 ? cp.b0[2] : cp.b1[2];
      PlaneDesc g0 = k == 0 ? cp.b1[0] : cp.b2[0], g1 = k == 0 ? cp.b1[1] : cp.b2[1], g2 = k == 0 ? cp.b1[2] : cp.b2[2];
      h.e_hl += 0.5 * cp.unit * (mean_abs(f0, fx0, fx1, fy0, fy1) + mean_abs(g0, gx0, gx1, gy0, gy1));
      h.e_lh += 0.5 * cp.unit * (mean_abs(f1, fx0, fx1, fy0, fy1) + mean_abs(g1, gx0, gx1, gy0, gy1));
      h.e_hh += 0.5 * cp.unit * (mean_abs(f2, fx0, fx1, fy0, fy1) + mean_abs(g2, gx0, gx1, gy0, gy1));
      PlaneDesc L = k == 0 ? cp.llsrc : cp.llk1;
      float gl    = k == 0 ? cp.gl0 : cp.gl1;
      int lx = clamp(ax >> 2, L.x0, L.x1 - 1), ly = clamp(ay >> 2, L.y0, L.y1 - 1);
      float v0 = fetch(L, lx, ly);
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
          h.ll_step = max(h.ll_step, abs(fetch_clamped(L, lx + dx, ly + dy) - v0) * cp.unit * gl);
    } else {
      PlaneDesc C = k == 0 ? cp.llsrc : cp.llk1;
      float gc    = k == 0 ? cp.gl0 : cp.gl1;
      float mn = 3.0e38, mx = -3.0e38;
      for (int y = (ay >> 1) - 1; y < (ay >> 1) + 3; ++y)
        for (int x = (ax >> 1) - 1; x < (ax >> 1) + 3; ++x) {
          float v = fetch_clamped(C, x, y);
          mn      = min(mn, v);
          mx      = max(mx, v);
        }
      h.e_chroma = max(h.e_chroma, (mx - mn) * cp.unit * gc);
    }
  }
  h.flat = (h.e_hl + h.e_lh + h.e_hh) < P.flat_thr && h.ll_step < P.flat_thr && h.e_chroma < P.flat_thr;
  return h;
}

// The hints of mip 0 block bi, as fused_region gathered them (hints(0, ...) of the block).
Hints hints_mip0(uint bi) {
  Hints h = { false, false, 0.0, 0.0, 0.0, 0.0, 0.0 };
  if ((P.flags & 16) == 0 || int(P.nl) - 2 < 0) return h;
  h.valid    = true;
  h.e_hl     = hintbuf[5 * bi];
  h.e_lh     = hintbuf[5 * bi + 1];
  h.e_hh     = hintbuf[5 * bi + 2];
  h.ll_step  = hintbuf[5 * bi + 3];
  h.e_chroma = hintbuf[5 * bi + 4];
  h.flat = (h.e_hl + h.e_lh + h.e_hh) < P.flat_thr && h.ll_step < P.flat_thr && h.e_chroma < P.flat_thr;
  return h;
}

// The hints of mip 1 block bi, as fused_region gathered them (hints(1, ...) of the block).
Hints hints_mip1(uint bi) {
  Hints h = { false, false, 0.0, 0.0, 0.0, 0.0, 0.0 };
  if ((P.flags & 16) == 0 || int(P.nl) - 3 < 0) return h;
  uint at    = hint1_base() + 5 * bi;
  h.valid    = true;
  h.e_hl     = hintbuf[at];
  h.e_lh     = hintbuf[at + 1];
  h.e_hh     = hintbuf[at + 2];
  h.ll_step  = hintbuf[at + 3];
  h.e_chroma = hintbuf[at + 4];
  h.flat = (h.e_hl + h.e_lh + h.e_hh) < P.flat_thr && h.ll_step < P.flat_thr && h.e_chroma < P.flat_thr;
  return h;
}

// Encodes a block in the selected format, as two words in file byte order.
// fused_encode_bc1.slang and fused_encode_etc2.slang compile this file again with ENC_BC1 or
// ENC_ETC2: an encode kernel with one encoder is smaller and needs fewer registers (with
// both, the unrolled BC1 encoder slowed the ETC2 one down).
// fused_encode_bc3.slang and fused_encode_etc2a.slang add ENC_ALPHA_BC3 / ENC_ALPHA_EAC: an
// alpha block before each colour block (4 words a block).
#if defined(ENC_BC1) && defined(ENC_ALPHA_BC3)
  #define ENC_ENTRY fused_encode_bc3
#elif defined(ENC_ETC2) && defined(ENC_ALPHA_EAC)
  #define ENC_ENTRY fused_encode_etc2a
#elif defined(ENC_BC1)
  #define ENC_ENTRY fused_encode_bc1
#elif defined(ENC_ETC2)
  #define ENC_ENTRY fused_encode_etc2
#else
  #define ENC_ENTRY fused_encode
#endif
#if defined(ENC_ALPHA_BC3) || defined(ENC_ALPHA_EAC)
static const uint BLOCK_WORDS = 4;
#else
static const uint BLOCK_WORDS = 2;
#endif

// The alpha block of 8-bit alpha (encode kernels with an alpha encoder).
uint2 encode_alpha(uint a[16]) {
#if defined(ENC_ALPHA_BC3)
  return bc3_alpha_encode(a);
#elif defined(ENC_ALPHA_EAC)
  return eac_alpha_encode(a, (P.flags & 128) != 0);
#else
  return uint2(0, 0);
#endif
}

// A block's words: [the alpha block,] the colour block.
void put_block(uint at, uint a[16], uint2 colour) {
#if defined(ENC_ALPHA_BC3) || defined(ENC_ALPHA_EAC)
  uint2 ab          = encode_alpha(a);
  blocks[at]        = ab.x;
  blocks[at + 1u]   = ab.y;
  blocks[at + 2u]   = colour.x;
  blocks[at + 3u]   = colour.y;
#else
  blocks[at]      = colour.x;
  blocks[at + 1u] = colour.y;
#endif
}

// A pixel's 8-bit alpha from pix (mip k, texture coordinates), or 255 without alpha.
uint alpha_at(uint k, int x, int y) {
  if (P.alpha == 0xffffffffu) return 255u;
  return alpha8(pix_at(k, P.alpha, x, y) + P.comp[P.alpha].dc8);
}
uint2 encode(BlockPx p, Hints h) {
  bool ref = (P.flags & 4) != 0;
#if !defined(ENC_BC1)
  if ((P.flags & 8) != 0) {
    if (ref) return etc2_encode_reference(p);
    return etc2_encode_guided(p, h.valid, h.flat, h.e_hl, h.e_lh, h.e_hh, (P.flags & 32) != 0, (P.flags & 64) != 0,
                              P.planar_energy);
  }
#endif
#if !defined(ENC_ETC2)
  if (ref) return bc1_encode_reference(p);
  return bc1_encode_guided(p, int(P.refine), h.valid && h.flat);
#else
  return uint2(0, 0);
#endif
}

[shader("compute")]
[numthreads(16, 16, 1)]
void fused_region(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
  uint tid = ltid.y * 16 + ltid.x;
  int rx0  = P.U0 + int(gid.x) * REGION;
  int ry0  = P.V0 + (int(gid.y) + int(P.gy0)) * REGION;
  if (rx0 >= P.U1 || ry0 >= P.V1) return;  // the same for the whole workgroup
  int rx1 = min(rx0 + REGION, P.U1);
  int ry1 = min(ry0 + REGION, P.V1);
  // The region's share of mip 1.
  int m1x0 = P.R1u0 + (rx0 - P.U0) / 2;
  int m1x1 = (rx1 == P.U1) ? P.R1u1 : P.R1u0 + (rx0 - P.U0 + REGION) / 2;
  int m1y0 = P.R1v0 + (ry0 - P.V0) / 2;
  int m1y1 = (ry1 == P.V1) ? P.R1v1 : P.R1v0 + (ry0 - P.V0 + REGION) / 2;
  int rw = rx1 - rx0, rh = ry1 - ry0;
  // The mip 0 hints (gathered with the synthesis when the encoder wants them).
  uint hmode0 = (P.flags & 18u) == 18u && int(P.nl) >= 2 ? 1u : 0u;
  g_rx0       = rx0;
  g_ry0       = ry0;
  // The mip 1 hints too, where hints(1, ...) has its bands (nl >= 3) and there is a mip 1.
  g_hint1     = hmode0 != 0 && int(P.nl) >= 3 && P.w1 > 0;
  g_m1x0      = m1x0;
  g_m1y0      = m1y0;
  for (int i = int(tid); i < 320; i += 256) HE[i] = 0.0;
  if (tid < 80) HE1[tid] = 0.0;
  GroupMemoryBarrierWithGroupSync();

  for (uint c = 0; c < ncp(); ++c) {
    CompParams cp = P.comp[c];
    int W, mx, my;
    Window none = {0, 0, 0};
    // Alpha takes no part in the hints (they guide the colour encoder).
    uint hm = c == P.alpha ? 0u : hmode0;
    if (cp.luma_like != 0) {
      // Level nl - 1: the half-resolution window the last level and mip 1 need.
      int lx0, lx1, ly0, ly1;
      ll_range(P.U0, P.U1, rx0, rx1, lx0, lx1);
      ll_range(P.V0, P.V1, ry0, ry1, ly0, ly1);
      lx0 = min(lx0, m1x0);
      lx1 = max(lx1, m1x1);
      ly0 = min(ly0, m1y0);
      ly1 = max(ly1, m1y1);
      synth(P.R1u0, P.R1u1, P.R1v0, P.R1v1, lx0, lx1, ly0, ly1, false, none, cp.llsrc, cp.b1[0], cp.b1[1],
            cp.b1[2], ltid.xy, W, mx, my, hm != 0 ? 1u : 0u, cp);
      Window lw = {lx0, ly0, lx1 - lx0};
      for (int idx = int(tid); idx < (lx1 - lx0) * (ly1 - ly0); idx += 256) {
        int k = idx / lw.w;
        int q = idx - k * lw.w;
        SW[W1BASE + idx] = SW[(k + my) * W + q + mx];
      }
      GroupMemoryBarrierWithGroupSync();
      // Mip 1 pixels of this component (fp16 pairs, 16 x 16), to pix.
      for (int p = int(tid); p < 128; p += 256) {
        int ly = p / 8, lx = (p - ly * 8) * 2;
        float v0 = 0.0, v1 = 0.0;
        int x = m1x0 + lx, y = m1y0 + ly;
        int tx = x - P.ox1, ty = y - P.oy1;  // even: regions start on multiples of 8 texels
        if (y < m1y1 && x < m1x1 && tx >= 0 && ty >= 0 && uint(tx) < P.w1 && uint(ty) < P.h1) {
          v0 = SW[W1BASE + (y - lw.y0) * lw.w + (x - lw.x0)] * cp.unit * cp.g1;
          if (x + 1 < m1x1) v1 = SW[W1BASE + (y - lw.y0) * lw.w + (x + 1 - lw.x0)] * cp.unit * cp.g1;
          pix[P.pix1 + c * P.pitch1 * P.h1 + uint(ty) * P.pitch1 + uint(tx >> 1)] = pack2(v0, v1);
        }
      }
      // Level nl from the half-resolution window.
      synth(P.U0, P.U1, P.V0, P.V1, rx0, rx1, ry0, ry1, true, lw, cp.llsrc, cp.b0[0], cp.b0[1], cp.b0[2],
            ltid.xy, W, mx, my, hm != 0 ? 2u : 0u, cp);
    } else {
      // Chroma: level nl from the full LL plane of resolution nl - 1.
      synth(P.U0, P.U1, P.V0, P.V1, rx0, rx1, ry0, ry1, false, none, cp.llsrc, cp.b0[0], cp.b0[1], cp.b0[2],
            ltid.xy, W, mx, my, hm != 0 ? 3u : 0u, cp);
    }
    // Mip 0 pixels of this component (fp16 pairs, 32 x 32), to pix.
    for (int p = int(tid); p < 512; p += 256) {
      int ly = p / 16, lx = (p - ly * 16) * 2;
      int tx = rx0 - P.ox0 + lx, ty = ry0 - P.oy0 + ly;  // tx even
      if (ly < rh && lx < rw && tx >= 0 && ty >= 0 && uint(tx) < P.w0 && uint(ty) < P.h0) {
        float v0 = SW[(ly + my) * W + lx + mx] * cp.unit;
        float v1 = lx + 1 < rw ? SW[(ly + my) * W + lx + 1 + mx] * cp.unit : 0.0;
        pix[c * P.pitch0 * P.h0 + uint(ty) * P.pitch0 + uint(tx >> 1)] = pack2(v0, v1);
      }
    }
    GroupMemoryBarrierWithGroupSync();
  }
  // The mip 0 hints, for fused_encode.
  if (hmode0 != 0 && tid < 64) {
    int tx  = rx0 - P.ox0 + 4 * int(tid % 8);
    int ty  = ry0 - P.oy0 + 4 * int(tid / 8);
    int txe = min(rx1 - P.ox0, int(P.w0));
    int tye = min(ry1 - P.oy0, int(P.h0));
    if (tx < txe && ty < tye) {
      uint bi = uint(ty / 4) * P.bw0 + uint(tx / 4);
      for (uint k = 0; k < 5; ++k) hintbuf[5 * bi + k] = HE[k * 64 + tid];
    }
  }
  // The mip 1 hints, the blocks fused_encode encodes (as it finds them).
  if (g_hint1 && tid >= 64 && tid < 80) {
    uint t  = tid - 64;
    int tx  = m1x0 - P.ox1 + 4 * int(t % 4);
    int ty  = m1y0 - P.oy1 + 4 * int(t / 4);
    int sxe = min(m1x1 - P.ox1, int(P.w1));
    int sye = min(m1y1 - P.oy1, int(P.h1));
    if (tx >= 0 && ty >= 0 && tx < sxe && ty < sye) {
      uint at = hint1_base() + 5 * (uint(ty / 4) * P.bw1 + uint(tx / 4));
      for (uint k = 0; k < 5; ++k) hintbuf[at + k] = HE1[k * 16 + t];
    }
  }
}

// The blocks of a row of regions (gid.x, gid.y + gy0): workgroup z = 0 encodes the 8 x 8
// blocks of mip 0, one per invocation; z = 1 the 4 x 4 blocks of mip 1.  From the pixels
// fused_region left in pix, so that every invocation encodes (a workgroup of
// fused_region has 256 invocations for at most 80 blocks).
[shader("compute")]
[numthreads(64, 1, 1)]
void ENC_ENTRY(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
  uint tid = ltid.x;
  int rx0  = P.U0 + int(gid.x) * REGION;
  int ry0  = P.V0 + (int(gid.y) + int(P.gy0)) * REGION;
  if (rx0 >= P.U1 || ry0 >= P.V1) return;
  int rx1  = min(rx0 + REGION, P.U1);
  int ry1  = min(ry0 + REGION, P.V1);
  int m1x0 = P.R1u0 + (rx0 - P.U0) / 2;
  int m1x1 = (rx1 == P.U1) ? P.R1u1 : P.R1u0 + (rx0 - P.U0 + REGION) / 2;
  int m1y0 = P.R1v0 + (ry0 - P.V0) / 2;
  int m1y1 = (ry1 == P.V1) ? P.R1v1 : P.R1v0 + (ry0 - P.V0 + REGION) / 2;
  int rw = rx1 - rx0, rh = ry1 - ry0;

  if ((P.flags & 2) != 0) {
    if (gid.z == 0) {
      int tx  = rx0 - P.ox0 + 4 * int(tid % 8);
      int ty  = ry0 - P.oy0 + 4 * int(tid / 8);
      int txe = min(rx1 - P.ox0, int(P.w0));
      int tye = min(ry1 - P.oy0, int(P.h0));
      if (tx < txe && ty < tye) {
        BlockPx p;
        uint a[16];
        [ForceUnroll]
        for (int i = 0; i < 16; ++i) {
          int px   = min(tx + (i & 3), txe - 1);  // texture coordinates, edges replicated
          int py   = min(ty + (i >> 2), tye - 1);
          a[i]     = BLOCK_WORDS == 4 ? alpha_at(0, px, py) : 255u;
          float3 v = float3(pix_at(0, 0, px, py), 0, 0);
          if (P.nc > 1) {
            v.y = pix_at(0, 1, px, py);
            v.z = pix_at(0, 2, px, py);
          }
          float3 rgb = to_rgb(v);
          p.r[i]     = rgb.x;
          p.g[i]     = rgb.y;
          p.b[i]     = rgb.z;
          p.y[i]     = 0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z;
        }
        uint bi   = uint(ty / 4) * P.bw0 + uint(tx / 4);
        uint2 blk = encode(p, hints_mip0(bi));
        put_block(P.blk0 + BLOCK_WORDS * bi, a, blk);
      }
    } else if (tid < 16) {
      uint t  = tid;
      int tx  = m1x0 - P.ox1 + 4 * int(t % 4);
      int ty  = m1y0 - P.oy1 + 4 * int(t / 4);
      int sxe = min(m1x1 - P.ox1, int(P.w1));
      int sye = min(m1y1 - P.oy1, int(P.h1));
      if (tx < sxe && ty < sye) {
        BlockPx p;
        uint a[16];
        [ForceUnroll]
        for (int i = 0; i < 16; ++i) {
          int x    = min(tx + (i & 3), sxe - 1) + P.ox1;  // absolute, edges replicated
          int y    = min(ty + (i >> 2), sye - 1) + P.oy1;
          a[i]     = BLOCK_WORDS == 4 ? alpha_at(1, x - P.ox1, y - P.oy1) : 255u;
          float3 v = float3(0, 0, 0);
          for (uint c = 0; c < P.nc; ++c) {
            CompParams cp = P.comp[c];
            float val = cp.luma_like != 0 ? pix_at(1, c, x - P.ox1, y - P.oy1) : fetch(cp.llsrc, x, y) * cp.unit * cp.g1;
            if (c == 0) v.x = val;
            else if (c == 1) v.y = val;
            else v.z = val;
          }
          float3 rgb = to_rgb(v);
          p.r[i]     = rgb.x;
          p.g[i]     = rgb.y;
          p.b[i]     = rgb.z;
          p.y[i]     = 0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z;
        }
        uint bi1  = uint(ty / 4) * P.bw1 + uint(tx / 4);
        uint2 blk = encode(p, hints_mip1(bi1));
        put_block(P.blk1 + BLOCK_WORDS * bi1, a, blk);
      }
    }
  }
  if ((P.flags & 1) == 0) return;

  // Debug output: the RGB pixels of mips 0 and 1 (float RGB).
  if (gid.z == 0)
  for (int idx = int(tid); idx < REGION * REGION; idx += 64) {
    int ly = idx / REGION, lx = idx - ly * REGION;
    int tx = rx0 + lx - P.ox0, ty = ry0 + ly - P.oy0;
    if (lx >= rw || ly >= rh || tx < 0 || ty < 0 || uint(tx) >= P.w0 || uint(ty) >= P.h0) continue;
    float3 v = float3(0, 0, 0);
    v.x      = pix_at(0, 0, tx, ty);
    if (P.nc > 1) {
      v.y = pix_at(0, 1, tx, ty);
      v.z = pix_at(0, 2, tx, ty);
    }
    float3 rgb = to_rgb(v);
    uint o     = P.out0 + (uint(ty) * P.w0 + uint(tx)) * 3;
    outbuf[o]     = rgb.x;
    outbuf[o + 1] = rgb.y;
    outbuf[o + 2] = rgb.z;
  }
  if (gid.z == 1)
  for (int idx = int(tid); idx < 256; idx += 64) {
    int ly = idx / 16, lx = idx - ly * 16;
    int x = m1x0 + lx, y = m1y0 + ly;
    int tx = x - P.ox1, ty = y - P.oy1;
    if (x >= m1x1 || y >= m1y1 || tx < 0 || ty < 0 || uint(tx) >= P.w1 || uint(ty) >= P.h1) continue;
    float3 v = float3(0, 0, 0);
    for (uint c = 0; c < P.nc; ++c) {
      CompParams cp = P.comp[c];
      float val     = cp.luma_like != 0 ? pix_at(1, c, tx, ty) : fetch(cp.llsrc, x, y) * cp.unit * cp.g1;
      if (c == 0) v.x = val;
      else if (c == 1) v.y = val;
      else v.z = val;
    }
    float3 rgb = to_rgb(v);
    uint o     = P.out1 + (uint(ty) * P.w1 + uint(tx)) * 3;
    outbuf[o]     = rgb.x;
    outbuf[o + 1] = rgb.y;
    outbuf[o + 2] = rgb.z;
  }
}
