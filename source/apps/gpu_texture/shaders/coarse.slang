// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// The coarse mips (2 and smaller): the GPU counterparts of the CPU pipeline's deferred
// mips (texture_pipeline.cpp: the LL bands into float RGB images, box filtering past the
// decomposition levels, encode_rgbf).  Three entry points, all with one binding layout:
//   coarse_gather      one tile's LL band of one resolution -> that mip's RGB image
//                      (one invocation per sample)
//   coarse_downsample  2 x 2 box filter, mip k - 1 -> mip k (one invocation per pixel)
//   coarse_encode      a mip's RGB image -> BC1 / ETC2 blocks, without wavelet hints
//                      (one invocation per block); coarse_encode_bc1.slang and
//                      coarse_encode_etc2.slang compile it with one encoder each
//                      (coarse_encode_bc1, coarse_encode_etc2): with both, the ETC2 path
//                      paid the registers of the unrolled BC1 encoder
// Images are float RGBA (0..255; alpha 255 without an alpha component) in the images
// buffer; they are 1/16 of the pixels and less.  coarse_encode_bc3.slang and
// coarse_encode_etc2a.slang add an alpha block before each colour block.

import bc1;
import etc2;
import alpha;

struct PlaneDesc {
  uint offset;
  int x0, y0, x1, y1;
  uint stride;
  uint buf;  // which component buffer (data0 .. data3) holds the plane
  uint pad1;
};

struct CoarseParams {
  PlaneDesc ll[4];       // gather: the LL band of each component (colour, then alpha)
  float4 scale;          // gather: coefficient -> sample units, LL gain included
  float4 dc;             // gather: DC offsets (sample units)
  float4 u8;             // gather: sample -> 0..255 scale
  int x0, y0, x1, y1;    // gather: the band's region (absolute)
  int ox, oy;            // gather: texture origin of the mip (absolute)
  uint nc, ycc;
  uint transformation, flags, refine, alpha;  // flags: 4 reference, 8 ETC2, 32 luma fit, 64 both flips, 128 EAC fast;
                                             // alpha: its component (ll, scale, dc, u8), ~0u: none
  uint src_off, src_w, src_h, pad1;          // downsample / encode: source image
  uint dst_off, dst_w, dst_h, pad2;          // gather / downsample: destination image
  uint blk_off, bw, bh, hint2;               // encode: ...; where mip 2's hints start in hintbuf (~0u: none)
  float planar_energy, flat_thr, pad5, pad6;
  // encode: the coarse mips of one dispatch, by workgroup z: {source image offset,
  // width | height << 16, block word offset, blocks per row | per column << 16}.
  uint4 mips[16];
};

[[vk::binding(0, 0)]] ConstantBuffer<CoarseParams> P;
// The tile's planes: one buffer per component (WebGPU caps the size of one binding;
// 128 MB in the baseline).
[[vk::binding(1, 0)]] StructuredBuffer<float> data0;
[[vk::binding(2, 0)]] StructuredBuffer<float> data1;
[[vk::binding(3, 0)]] StructuredBuffer<float> data2;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> images;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> blocks;
// The wavelet hints of mip 2's blocks (coarse_hints.slang), 5 floats per block.
[[vk::binding(6, 0)]] RWStructuredBuffer<float> hintbuf;
// The alpha component's planes (of RGBA; grey + alpha has it in data1).
[[vk::binding(7, 0)]] StructuredBuffer<float> data3;

float fetch(PlaneDesc b, int x, int y) {
  uint i = b.offset + uint(y - b.y0) * b.stride + uint(x - b.x0);
  if (b.buf == 0u) return data0[i];
  if (b.buf == 1u) return data1[i];
  if (b.buf == 2u) return data2[i];
  return data3[i];
}

float comp4(float4 v, uint c) { return c == 0u ? v.x : c == 1u ? v.y : c == 2u ? v.z : v.w; }

[shader("compute")]
[numthreads(16, 16, 1)]
void coarse_gather(uint3 id : SV_DispatchThreadID) {
  int x = P.x0 + int(id.x), y = P.y0 + int(id.y);
  if (x >= P.x1 || y >= P.y1) return;
  int tx = x - P.ox, ty = y - P.oy;
  if (tx < 0 || ty < 0 || uint(tx) >= P.dst_w || uint(ty) >= P.dst_h) return;
  float3 rgb;
  if (P.nc == 1) {
    float s = (fetch(P.ll[0], x, y) * P.scale.x + P.dc.x) * P.u8.x;
    rgb     = float3(s, s, s);
  } else {
    float a = fetch(P.ll[0], x, y) * P.scale.x;
    float b = fetch(P.ll[1], x, y) * P.scale.y;
    float c = fetch(P.ll[2], x, y) * P.scale.z;
    if (P.ycc != 0) {
      if (P.transformation == 1) {
        float G = a - floor((b + c) * 0.25);
        float R = c + G, B = b + G;
        a = R;
        b = G;
        c = B;
      } else {
        float Y = a, Cb = b, Cr = c;
        a = Y + 1.402 * Cr;
        b = Y - 0.714136286 * Cr - 0.344136286 * Cb;
        c = Y + 1.772 * Cb;
      }
    }
    rgb = float3((a + P.dc.x) * P.u8.x, (b + P.dc.y) * P.u8.y, (c + P.dc.z) * P.u8.z);
  }
  float a = 255.0;
  if (P.alpha != 0xffffffffu)
    a = (fetch(P.ll[P.alpha], x, y) * comp4(P.scale, P.alpha) + comp4(P.dc, P.alpha)) * comp4(P.u8, P.alpha);
  uint o         = P.dst_off + (uint(ty) * P.dst_w + uint(tx)) * 4;
  images[o]      = rgb.x;
  images[o + 1]  = rgb.y;
  images[o + 2]  = rgb.z;
  images[o + 3]  = a;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void coarse_downsample(uint3 id : SV_DispatchThreadID) {
  if (id.x >= P.dst_w || id.y >= P.dst_h) return;
  float4 acc = float4(0, 0, 0, 0);
  for (uint j = 0; j < 2; ++j)
    for (uint i = 0; i < 2; ++i) {
      uint sx = min(2 * id.x + i, P.src_w - 1), sy = min(2 * id.y + j, P.src_h - 1);
      uint s  = P.src_off + (sy * P.src_w + sx) * 4;
      acc += float4(images[s], images[s + 1], images[s + 2], images[s + 3]);
    }
  uint o        = P.dst_off + (id.y * P.dst_w + id.x) * 4;
  images[o]     = acc.x * 0.25;
  images[o + 1] = acc.y * 0.25;
  images[o + 2] = acc.z * 0.25;
  images[o + 3] = acc.w * 0.25;
}

#if defined(ENC_BC1) && defined(ENC_ALPHA_BC3)
  #define COARSE_ENTRY coarse_encode_bc3
#elif defined(ENC_ETC2) && defined(ENC_ALPHA_EAC)
  #define COARSE_ENTRY coarse_encode_etc2a
#elif defined(ENC_BC1)
  #define COARSE_ENTRY coarse_encode_bc1
#elif defined(ENC_ETC2)
  #define COARSE_ENTRY coarse_encode_etc2
#else
  #define COARSE_ENTRY coarse_encode
#endif

[shader("compute")]
[numthreads(8, 8, 1)]
void COARSE_ENTRY(uint3 id : SV_DispatchThreadID) {
  uint4 m       = P.mips[id.z];
  uint src_off  = m.x, src_w = m.y & 0xffffu, src_h = m.y >> 16;
  uint blk_off  = m.z, bw = m.w & 0xffffu, bh = m.w >> 16;
  if (id.x >= bw || id.y >= bh) return;
  BlockPx p;
  uint a[16];
  // Unrolled: the pixel arrays indexed by constants stay in registers (a loop index sends
  // them to scratch memory).
  [ForceUnroll]
  for (int i = 0; i < 16; ++i) {
    uint x   = min(id.x * 4 + uint(i & 3), src_w - 1);
    uint y   = min(id.y * 4 + uint(i >> 2), src_h - 1);
    uint s   = src_off + (y * src_w + x) * 4;
    p.r[i]   = images[s];
    p.g[i]   = images[s + 1];
    p.b[i]   = images[s + 2];
    p.y[i]   = 0.299 * p.r[i] + 0.587 * p.g[i] + 0.114 * p.b[i];
    a[i]     = alpha8(images[s + 3]);
  }
  bool ref  = (P.flags & 4) != 0;
  uint2 blk = uint2(0, 0);
  // Mip 2 (z = 0) with its hints, as the CPU path encodes it; the smaller mips without.
  bool hv = false, flat = false;
  float e_hl = 0.0, e_lh = 0.0, e_hh = 0.0;
  if (id.z == 0 && P.hint2 != 0xffffffffu) {
    uint at        = P.hint2 + 5u * (id.y * bw + id.x);
    e_hl           = hintbuf[at];
    e_lh           = hintbuf[at + 1u];
    e_hh           = hintbuf[at + 2u];
    float ll_step  = hintbuf[at + 3u];
    float e_chroma = hintbuf[at + 4u];
    hv             = true;
    flat           = (e_hl + e_lh + e_hh) < P.flat_thr && ll_step < P.flat_thr && e_chroma < P.flat_thr;
  }
#if !defined(ENC_BC1)
  if ((P.flags & 8) != 0)
    blk = ref ? etc2_encode_reference(p)
              : etc2_encode_guided(p, hv, flat, e_hl, e_lh, e_hh, (P.flags & 32) != 0, (P.flags & 64) != 0,
                                   P.planar_energy);
#endif
#if !defined(ENC_ETC2)
  if ((P.flags & 8) == 0) blk = ref ? bc1_encode_reference(p) : bc1_encode_guided(p, int(P.refine), hv && flat);
#endif
  uint bi = id.y * bw + id.x;
#if defined(ENC_ALPHA_BC3) || defined(ENC_ALPHA_EAC)
  #if defined(ENC_ALPHA_BC3)
  uint2 ab = bc3_alpha_encode(a);
  #else
  uint2 ab = eac_alpha_encode(a, (P.flags & 128) != 0);
  #endif
  blocks[blk_off + 4 * bi]     = ab.x;
  blocks[blk_off + 4 * bi + 1] = ab.y;
  blocks[blk_off + 4 * bi + 2] = blk.x;
  blocks[blk_off + 4 * bi + 3] = blk.y;
#else
  blocks[blk_off + 2 * bi]     = blk.x;
  blocks[blk_off + 2 * bi + 1] = blk.y;
#endif
}
