// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// One level of inverse DWT (ISO/IEC 15444-1 Annex F) over a window of a tile-component:
// the GPU counterpart of synth_window() in wavelet_synth.cpp, sample for sample.
//
// Each workgroup (16 x 16 invocations) produces a 32 x 32 tile of the window.  It loads
// the interleaved coefficients of the tile plus a halo (4 samples for 9/7, 2 for 5/3)
// with whole-sample symmetric extension into workgroup memory, runs the lifting steps
// along rows and then columns (a barrier between steps), and writes the tile.
//
// WebGPU baseline: 32-bit types, 6400 bytes of workgroup memory, 256 invocations, one
// storage buffer.

struct PlaneDesc {
  uint offset;  // first sample, in floats, in the data buffer
  int x0, y0, x1, y1;
  uint stride;
  uint pad0, pad1;
};

struct SynthParams {
  PlaneDesc ll, hl, lh, hh, dst;
  int u0, u1, v0, v1;       // the resolution's extent (absolute)
  int wx0, wy0, wx1, wy1;   // the window to produce (absolute)
  uint transformation;      // 0 = 9/7 irreversible, 1 = 5/3 reversible
  uint pad0, pad1, pad2;
};

[[vk::binding(0, 0)]] ConstantBuffer<SynthParams> P;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> data;

static const int TILE = 32;
static const int MAXW = TILE + 8;
groupshared float sh[MAXW * MAXW];

static const float kAlpha = -1.586134342059924;
static const float kBeta  = -0.052980118572961;
static const float kGamma = 0.882911075530934;
static const float kDelta = 0.443506852043971;

// Whole-sample symmetric extension of [i0, i1): reflections instead of a modulo.
int pse(int i, int i0, int i1) {
  if (i1 - i0 <= 1) return i0;
  while (i < i0 || i >= i1) i = i < i0 ? 2 * i0 - i : 2 * (i1 - 1) - i;
  return i;
}

float fetch(PlaneDesc b, int x, int y) {
  return data[b.offset + uint(y - b.y0) * b.stride + uint(x - b.x0)];
}

// One lifting step over every line: positions p in [1, n - 1) whose absolute index
// first + p has the given parity.  along_x: lines are rows (stride 1), else columns.
// The 16 x 16 invocations take lines by ly and the positions of that parity by lx.
void lift_step(int nlines, int n, int W, int first, int par, float c, uint mode, bool along_x, uint2 lt) {
  int p0  = 1 + (((par - (first + 1)) % 2 + 2) % 2);  // first position of that parity
  int cnt = n - 1 > p0 ? (n - p0) / 2 : 0;            // positions p0, p0 + 2, ... < n - 1
  for (int line = int(lt.y); line < nlines; line += 16)
  for (int j = int(lt.x); j < cnt; j += 16) {
    int p    = p0 + 2 * j;
    int at   = along_x ? line * W + p : p * W + line;
    int step = along_x ? 1 : W;
    float a  = sh[at - step];
    float b  = sh[at + step];
    float x  = sh[at];
    if (mode == 0)
      x = x - c * (a + b);                     // 9/7
    else if (mode == 1)
      x = x - floor((a + b + 2.0) * 0.25);     // 5/3, even samples
    else
      x = x + floor((a + b) * 0.5);            // 5/3, odd samples
    sh[at] = x;
  }
  GroupMemoryBarrierWithGroupSync();
}

void lift_all(int nlines, int n, int W, int first, bool along_x, uint2 lt) {
  int ev = 0, od = 1;  // parities of the low- and high-pass samples
  if (P.transformation == 0) {
    lift_step(nlines, n, W, first, ev, kDelta, 0, along_x, lt);
    lift_step(nlines, n, W, first, od, kGamma, 0, along_x, lt);
    lift_step(nlines, n, W, first, ev, kBeta, 0, along_x, lt);
    lift_step(nlines, n, W, first, od, kAlpha, 0, along_x, lt);
  } else {
    lift_step(nlines, n, W, first, ev, 0.0, 1, along_x, lt);
    lift_step(nlines, n, W, first, od, 0.0, 2, along_x, lt);
  }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void synth_level(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
  uint tid = ltid.y * 16 + ltid.x;
  int tx0  = P.wx0 + int(gid.x) * TILE;
  int ty0  = P.wy0 + int(gid.y) * TILE;
  int tx1  = min(tx0 + TILE, P.wx1);
  int ty1  = min(ty0 + TILE, P.wy1);
  if (tx0 >= tx1 || ty0 >= ty1) return;  // the same for the whole workgroup

  bool xs = (P.u1 - P.u0) == 1;
  bool ys = (P.v1 - P.v0) == 1;
  int m   = P.transformation == 0 ? 4 : 2;
  int mx  = xs ? 0 : m;
  int my  = ys ? 0 : m;
  int W   = (tx1 - tx0) + 2 * mx;
  int H   = (ty1 - ty0) + 2 * my;

  // 2D_INTERLEAVE of the extended tile.
  for (int k = int(ltid.y); k < H; k += 16)
  for (int q = int(ltid.x); q < W; q += 16) {
    int idx = k * W + q;
    int yy = pse(ty0 - my + k, P.v0, P.v1);
    int xx = pse(tx0 - mx + q, P.u0, P.u1);
    float v;
    if ((yy & 1) == 0)
      v = ((xx & 1) == 0) ? fetch(P.ll, xx >> 1, yy >> 1) : fetch(P.hl, xx >> 1, yy >> 1);
    else
      v = ((xx & 1) == 0) ? fetch(P.lh, xx >> 1, yy >> 1) : fetch(P.hh, xx >> 1, yy >> 1);
    sh[idx] = v;
  }
  GroupMemoryBarrierWithGroupSync();

  // HOR_SR, then VER_SR.  A lone sample is halved for 5/3 only (as the library does).
  if (!xs) {
    lift_all(H, W, W, tx0 - mx, true, ltid.xy);
  } else if ((P.u0 & 1) != 0 && P.transformation == 1) {
    for (int idx = int(tid); idx < W * H; idx += 256) sh[idx] *= 0.5;
    GroupMemoryBarrierWithGroupSync();
  }
  if (!ys) {
    lift_all(W, H, W, ty0 - my, false, ltid.xy);
  } else if ((P.v0 & 1) != 0 && P.transformation == 1) {
    for (int idx = int(tid); idx < W * H; idx += 256) sh[idx] = floor(sh[idx] * 0.5);
    GroupMemoryBarrierWithGroupSync();
  }

  // The tile's interior.
  int tw = tx1 - tx0, th = ty1 - ty0;
  for (int idx = int(tid); idx < tw * th; idx += 256) {
    int k = idx / tw;
    int q = idx - k * tw;
    int x = tx0 + q, y = ty0 + k;
    data[P.dst.offset + uint(y - P.dst.y0) * P.dst.stride + uint(x - P.dst.x0)] = sh[(k + my) * W + q + mx];
  }
}
