// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// coarse_hints: the wavelet hints of mip 2's blocks, per tile (the GPU counterpart of
// Pipeline::hints(..., 2, ...) on the CPU path, with the same arithmetic in the same order):
// mean absolute luma detail per orientation over the block's footprint at resolutions nl - 2
// and nl - 3, the largest LL step around it at nl - 4, the spread of chroma's LL at nl - 3.
// One invocation per block whose top-left pixel lies in the tile; 5 floats per block (e_hl,
// e_lh, e_hh, ll_step, e_chroma) into hintbuf, which coarse_encode reads for mip 2.

struct PlaneDesc {
  uint offset;
  int x0, y0, x1, y1;
  uint stride;
  uint buf;  // which component buffer (data0, data1, data2) holds the plane
  uint pad1;
};

struct HintComp {
  PlaneDesc f[3];  // luma-like: HL, LH, HH at resolution nl - 2
  PlaneDesc g[3];  // luma-like: HL, LH, HH at resolution nl - 3
  PlaneDesc L;     // luma-like: LL of nl - 4; chroma: LL of nl - 3
  float unit;      // coefficient -> 0..255 scale
  float gl;        // the LL gain of L
  uint luma_like, pad;
};

struct HintParams {
  HintComp comp[3];
  int u0, u1, v0, v1;      // the tile at resolution nl - 2 (absolute)
  int ox, oy;              // mip 2's origin (absolute)
  uint bx0, by0;           // the tile's first block
  uint nbx, nby, bw2, nc;  // its blocks per row and column; mip 2's blocks per row; components
  uint base, pad0, pad1, pad2;  // where mip 2's hints start in hintbuf
};

[[vk::binding(0, 0)]] ConstantBuffer<HintParams> P;
[[vk::binding(1, 0)]] StructuredBuffer<float> data0;
[[vk::binding(2, 0)]] StructuredBuffer<float> data1;
[[vk::binding(3, 0)]] StructuredBuffer<float> data2;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> hintbuf;

float fetch(PlaneDesc b, int x, int y) {
  uint i = b.offset + uint(y - b.y0) * b.stride + uint(x - b.x0);
  if (b.buf == 0u) return data0[i];
  if (b.buf == 1u) return data1[i];
  return data2[i];
}
float fetch_clamped(PlaneDesc b, int x, int y) { return fetch(b, clamp(x, b.x0, b.x1 - 1), clamp(y, b.y0, b.y1 - 1)); }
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

[shader("compute")]
[numthreads(8, 8, 1)]
void coarse_hints(uint3 id : SV_DispatchThreadID) {
  if (id.x >= P.nbx || id.y >= P.nby) return;
  uint bx = P.bx0 + id.x, by = P.by0 + id.y;
  int ax = P.ox + 4 * int(bx), ay = P.oy + 4 * int(by);
  float e_hl = 0.0, e_lh = 0.0, e_hh = 0.0, ll_step = 0.0, e_chroma = 0.0;
  for (uint c = 0; c < P.nc; ++c) {
    HintComp hc = P.comp[c];
    if (hc.luma_like != 0) {
      int fx0 = (ax >> 1) - 1, fx1 = ((ax + 4) >> 1) + 1, fy0 = (ay >> 1) - 1, fy1 = ((ay + 4) >> 1) + 1;
      int gx0 = (ax >> 2) - 1, gx1 = (ax >> 2) + 2, gy0 = (ay >> 2) - 1, gy1 = (ay >> 2) + 2;
      e_hl += 0.5 * hc.unit * (mean_abs(hc.f[0], fx0, fx1, fy0, fy1) + mean_abs(hc.g[0], gx0, gx1, gy0, gy1));
      e_lh += 0.5 * hc.unit * (mean_abs(hc.f[1], fx0, fx1, fy0, fy1) + mean_abs(hc.g[1], gx0, gx1, gy0, gy1));
      e_hh += 0.5 * hc.unit * (mean_abs(hc.f[2], fx0, fx1, fy0, fy1) + mean_abs(hc.g[2], gx0, gx1, gy0, gy1));
      PlaneDesc L = hc.L;
      int lx = clamp(ax >> 2, L.x0, L.x1 - 1), ly = clamp(ay >> 2, L.y0, L.y1 - 1);
      float v0 = fetch(L, lx, ly);
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
          ll_step = max(ll_step, abs(fetch_clamped(L, lx + dx, ly + dy) - v0) * hc.unit * hc.gl);
    } else {
      PlaneDesc C = hc.L;
      float mn = 3.0e38, mx = -3.0e38;
      for (int y = (ay >> 1) - 1; y < (ay >> 1) + 3; ++y)
        for (int x = (ax >> 1) - 1; x < (ax >> 1) + 3; ++x) {
          float v = fetch_clamped(C, x, y);
          mn      = min(mn, v);
          mx      = max(mx, v);
        }
      e_chroma = max(e_chroma, (mx - mn) * hc.unit * hc.gl);
    }
  }
  uint at          = P.base + 5u * (by * P.bw2 + bx);
  hintbuf[at]      = e_hl;
  hintbuf[at + 1u] = e_lh;
  hintbuf[at + 2u] = e_hh;
  hintbuf[at + 3u] = ll_step;
  hintbuf[at + 4u] = e_chroma;
}
