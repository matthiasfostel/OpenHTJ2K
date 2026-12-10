// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).

#include "texture_pipeline.hpp"

#include "cpu_topology.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

#include "decoder.hpp"
#include "tile_model.hpp"

namespace gputex {

using open_htj2k::subband_codeblock_info;
using open_htj2k::SUBBAND_HH;
using open_htj2k::SUBBAND_HL;
using open_htj2k::SUBBAND_LH;
using open_htj2k::subband_tile;

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

struct Rect {
  int32_t x0, y0, x1, y1;
};

using RgbF = RgbImage;

inline uint32_t blocks_of(uint32_t n) { return (n + 3) / 4; }

// One block, block_bytes(o.format) bytes: with alpha, the alpha block then the colour block.
void encode_block(const BlockPixels &px, const BlockHints &h, const PipelineOptions &o, uint8_t *out) {
  if (format_has_alpha(o.format)) {
    uint8_t a[16];
    for (int i = 0; i < 16; ++i) a[i] = alpha8(px.a[i]);
    if (o.format == TexFormat::BC3)
      bc3_alpha_encode(a, out);
    else
      eac_alpha_encode(a, out, o.enc.eac_fast);
    out += 8;
  }
  if (!format_is_etc(o.format)) {
    if (o.guided)
      bc1_encode_guided(px, h, o.enc, out);
    else
      bc1_encode_reference(px, out);
  } else {
    if (o.guided)
      etc2_encode_guided(px, h, o.enc, out);
    else
      etc2_encode_reference(px, out);
  }
}

// Encodes a float image block by block, replicating edge pixels into partial blocks; with
// the blocks' hints (row-major) or none.
void encode_rgbf(const RgbF &img, const PipelineOptions &o, MipLevel &m,
                 const std::vector<BlockHints> *hints = nullptr) {
  m.width           = img.w;
  m.height          = img.h;
  const uint32_t bw = blocks_of(img.w), bh = blocks_of(img.h);
  const size_t bb = block_bytes(o.format);
  m.blocks.assign(static_cast<size_t>(bw) * bh * bb, 0);
  const BlockHints none;
  for (uint32_t by = 0; by < bh; ++by)
    for (uint32_t bx = 0; bx < bw; ++bx) {
      BlockPixels px;
      for (int i = 0; i < 16; ++i) {
        const uint32_t x = std::min(bx * 4 + static_cast<uint32_t>(i % 4), img.w - 1);
        const uint32_t y = std::min(by * 4 + static_cast<uint32_t>(i / 4), img.h - 1);
        const float *p   = img.px(x, y);
        px.r[i]          = p[0];
        px.g[i]          = p[1];
        px.b[i]          = p[2];
        px.y[i]          = luma(p[0], p[1], p[2]);
        px.a[i]          = p[3];
      }
      const size_t bi = static_cast<size_t>(by) * bw + bx;
      encode_block(px, hints != nullptr && bi < hints->size() ? (*hints)[bi] : none, o, &m.blocks[bi * bb]);
    }
}

RgbF downsample(const RgbF &s) {
  RgbF d;
  d.init(std::max(1u, s.w / 2), std::max(1u, s.h / 2));
  for (uint32_t y = 0; y < d.h; ++y)
    for (uint32_t x = 0; x < d.w; ++x) {
      float acc[4] = {0, 0, 0, 0};
      for (uint32_t j = 0; j < 2; ++j)
        for (uint32_t i = 0; i < 2; ++i) {
          const float *p = s.px(std::min(2 * x + i, s.w - 1), std::min(2 * y + j, s.h - 1));
          for (int k = 0; k < 4; ++k) acc[k] += p[k];
        }
      float *q = d.px(x, y);
      for (int k = 0; k < 4; ++k) q[k] = acc[k] * 0.25f;
    }
  return d;
}

inline int32_t clampi(int32_t v, int32_t lo, int32_t hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Mean absolute value of a band over [x0, x1) x [y0, y1), clipped to the band.
float mean_abs(const PlaneRef &b, int32_t x0, int32_t x1, int32_t y0, int32_t y1) {
  x0 = std::max(x0, b.x0);
  y0 = std::max(y0, b.y0);
  x1 = std::min(x1, b.x1);
  y1 = std::min(y1, b.y1);
  if (x0 >= x1 || y0 >= y1) return 0.0f;
  float s = 0;
  for (int32_t y = y0; y < y1; ++y)
    for (int32_t x = x0; x < x1; ++x) s += std::fabs(b.at(x, y));
  return s / static_cast<float>((x1 - x0) * (y1 - y0));
}

struct Pipeline {
  const PipelineOptions &o;
  TextureResult &res;
  bool ycc            = false;
  uint16_t nc         = 0;   // colour components (1 or 3)
  int alpha           = -1;  // the alpha component (alpha formats), or none
  uint16_t ncp() const { return static_cast<uint16_t>(nc + (alpha >= 0 ? 1 : 0)); }  // components used
  size_t bb           = 8;   // bytes per block
  uint8_t nl_expected = 0;
  uint32_t num_mips   = 1;
  std::vector<uint32_t> mip_w, mip_h;
  // Texture origin (absolute coordinates of texel 0) of mips 0 and 1, and of the
  // resolution of every mip that comes from an LL band.
  std::vector<int32_t> ox, oy;
  bool have_origin = false;
  std::vector<RgbF> deferred;                          // mips 2.. (index k)
  std::vector<BlockHints> hints2;                      // mip 2's blocks (with hints, nl >= 4)
  std::map<uint16_t, std::vector<Rect>> chroma_rects;  // decoded finest chroma code-blocks
  double sink_ms = 0;

  Pipeline(const PipelineOptions &opt, TextureResult &r) : o(opt), res(r) {}

  void allocate(uint32_t width, uint32_t height) {
    res.width  = width;
    res.height = height;
    num_mips   = 1;
    if (o.mips) {
      uint32_t m = std::max(width, height);
      while (m > 1) {
        m >>= 1;
        ++num_mips;
      }
    }
    res.mips.resize(num_mips);
    deferred.resize(num_mips);
    for (uint32_t k = 0; k < num_mips; ++k) {
      MipLevel &m = res.mips[k];
      m.width     = std::max(1u, width >> k);
      m.height    = std::max(1u, height >> k);
      m.blocks.assign(static_cast<size_t>(blocks_of(m.width)) * blocks_of(m.height) * bb, 0);
      if (k >= 2) deferred[k].init(m.width, m.height);
    }
    if (num_mips > 2) hints2.assign(static_cast<size_t>(blocks_of(res.mips[2].width)) * blocks_of(res.mips[2].height), BlockHints());
    if (o.capture_pixels) {
      res.mip0_rgb.assign(static_cast<size_t>(width) * height * 3, 0.0f);
      if (num_mips > 1)
        res.mip1_rgb.assign(static_cast<size_t>(res.mips[1].width) * res.mips[1].height * 3, 0.0f);
    }
  }

  // Luma-like components (synthesized to full resolution in the fused stage): alpha too.
  bool luma_like(uint16_t c) const { return !ycc || c == 0 || static_cast<int>(c) == alpha; }
  // The alpha component's value (normalized sample) on the 0..255 scale.
  float to_alpha(const TileComp *tc, float v) const {
    const TileComp &a = tc[static_cast<size_t>(alpha)];
    return (v * a.to_sample() + a.dc()) * a.to_unorm8();
  }

  // Coefficient values (decoder units) of the components -> RGB on the 0..255 scale.
  void to_rgb(const TileComp *tc, const float *v, float rgb[3]) const {
    if (nc == 1) {
      const float s = (v[0] * tc[0].to_sample() + tc[0].dc()) * tc[0].to_unorm8();
      rgb[0] = rgb[1] = rgb[2] = s;
      return;
    }
    float a = v[0] * tc[0].to_sample(), b = v[1] * tc[1].to_sample(), c = v[2] * tc[2].to_sample();
    if (ycc) {
      if (tc[0].transformation() == 1)
        inverse_rct(a, b, c);
      else
        inverse_ict(a, b, c);
    }
    rgb[0] = (a + tc[0].dc()) * tc[0].to_unorm8();
    rgb[1] = (b + tc[1].dc()) * tc[1].to_unorm8();
    rgb[2] = (c + tc[2].dc()) * tc[2].to_unorm8();
  }

  // Wavelet hints of a block whose top-left pixel is (ax, ay) at resolution nl - k.
  // planes[c][r]: the full LL planes kept from the coarse stage.
  BlockHints hints(const TileComp *tc, const std::vector<std::vector<Plane>> &planes, uint8_t nl, int k,
                   int32_t ax, int32_t ay) const {
    BlockHints h;
    if (!o.use_hints) return h;
    const int r1 = nl - k, r2 = nl - k - 1, rll = nl - k - 2;
    if (r2 < 1 || rll < 0) return h;
    h.valid = true;
    for (uint16_t c = 0; c < nc; ++c) {
      const float unit = tc[c].to_sample() * tc[c].to_unorm8();
      if (luma_like(c)) {
        const uint8_t R1 = static_cast<uint8_t>(r1), R2 = static_cast<uint8_t>(r2);
        const int32_t fx0 = (ax >> 1) - 1, fx1 = ((ax + 4) >> 1) + 1;
        const int32_t fy0 = (ay >> 1) - 1, fy1 = ((ay + 4) >> 1) + 1;
        const int32_t gx0 = (ax >> 2) - 1, gx1 = (ax >> 2) + 2;
        const int32_t gy0 = (ay >> 2) - 1, gy1 = (ay >> 2) + 2;
        h.e_hl += 0.5f * unit
                  * (mean_abs(tc[c].band(R1, SUBBAND_HL), fx0, fx1, fy0, fy1)
                     + mean_abs(tc[c].band(R2, SUBBAND_HL), gx0, gx1, gy0, gy1));
        h.e_lh += 0.5f * unit
                  * (mean_abs(tc[c].band(R1, SUBBAND_LH), fx0, fx1, fy0, fy1)
                     + mean_abs(tc[c].band(R2, SUBBAND_LH), gx0, gx1, gy0, gy1));
        h.e_hh += 0.5f * unit
                  * (mean_abs(tc[c].band(R1, SUBBAND_HH), fx0, fx1, fy0, fy1)
                     + mean_abs(tc[c].band(R2, SUBBAND_HH), gx0, gx1, gy0, gy1));
        const Plane &L   = planes[c][static_cast<size_t>(rll)];
        const int32_t lx = clampi(ax >> 2, L.x0, L.x1 - 1), ly = clampi(ay >> 2, L.y0, L.y1 - 1);
        const float gl = tc[c].ll_gain(static_cast<uint8_t>(rll));
        const float v0 = L.at(lx, ly);
        for (int32_t dy = -1; dy <= 1; ++dy)
          for (int32_t dx = -1; dx <= 1; ++dx) {
            const float v = L.at(clampi(lx + dx, L.x0, L.x1 - 1), clampi(ly + dy, L.y0, L.y1 - 1));
            h.ll_step     = std::max(h.ll_step, std::fabs(v - v0) * unit * gl);
          }
      } else {
        // Chroma: the spread of the LL samples (one level down) around the block.
        const Plane &C = planes[c][static_cast<size_t>(r2)];
        float mn = 1e30f, mx = -1e30f;
        for (int32_t y = (ay >> 1) - 1; y < (ay >> 1) + 3; ++y)
          for (int32_t x = (ax >> 1) - 1; x < (ax >> 1) + 3; ++x) {
            const float v = C.at(clampi(x, C.x0, C.x1 - 1), clampi(y, C.y0, C.y1 - 1));
            mn            = std::min(mn, v);
            mx            = std::max(mx, v);
          }
        h.e_chroma = std::max(h.e_chroma, (mx - mn) * unit * tc[c].ll_gain(static_cast<uint8_t>(r2)));
      }
    }
    h.flat = (h.e_hl + h.e_lh + h.e_hh) < o.flat_threshold && h.ll_step < o.flat_threshold
             && h.e_chroma < o.flat_threshold;
    return h;
  }

  void tile(const subband_tile &t) {
    const auto t0 = Clock::now();
    const uint16_t np = ncp();
    if (t.components.size() < np) throw std::runtime_error("tile without all components");
    TileComp tc[4] = {};
    for (uint16_t c = 0; c < np; ++c) tc[c].tc = &t.components[c];
    const uint8_t nl = tc[0].nl();
    if (nl < 2) throw std::runtime_error("the pipeline needs at least 2 decomposition levels");
    for (uint16_t c = 1; c < np; ++c) {
      if (tc[c].nl() != nl || tc[c].transformation() != tc[0].transformation())
        throw std::runtime_error("components differ in their decomposition levels or wavelet");
      for (uint8_t r = 0; r <= nl; ++r)
        if (tc[c].u0(r) != tc[0].u0(r) || tc[c].u1(r) != tc[0].u1(r) || tc[c].v0(r) != tc[0].v0(r)
            || tc[c].v1(r) != tc[0].v1(r))
          throw std::runtime_error("subsampled components are not supported yet");
    }
    if (!have_origin) {
      // The texture: the image at the finest resolution decoded (known from the first tile).
      const open_htj2k::subband_tile_component &c0 = t.components[0];
      allocate(c0.image_x1 - c0.image_x0, c0.image_y1 - c0.image_y0);
      // Tile 0 holds the image origin.
      ox.resize(nl + 1);
      oy.resize(nl + 1);
      for (int k = 0; k <= nl; ++k) {
        ox[static_cast<size_t>(k)] = tc[0].u0(static_cast<uint8_t>(nl - k));
        oy[static_cast<size_t>(k)] = tc[0].v0(static_cast<uint8_t>(nl - k));
      }
      have_origin = true;
    }
    const uint8_t R0 = nl, R1 = static_cast<uint8_t>(nl - 1);
    if ((tc[0].u0(R0) - ox[0]) % 8 != 0 || (tc[0].v0(R0) - oy[0]) % 8 != 0
        || (tc[0].u0(R1) - ox[1]) % 4 != 0 || (tc[0].v0(R1) - oy[1]) % 4 != 0)
      throw std::runtime_error("tiles must start on multiples of 8 pixels (texture blocks span tiles)");

    // ---- Stage 3: coarse synthesis, full planes ----------------------------------
    // Luma-like components up to resolution nl - 2, chroma up to nl - 1.
    std::vector<std::vector<Plane>> planes(np);
    for (uint16_t c = 0; c < np; ++c) {
      const uint8_t top = luma_like(c) ? static_cast<uint8_t>(nl - 2) : static_cast<uint8_t>(nl - 1);
      planes[c].reserve(top + 1u);
      {
        const PlaneRef l = tc[c].ll0();
        Plane p(l.x0, l.y0, l.x1, l.y1);
        for (int32_t y = l.y0; y < l.y1; ++y)
          for (int32_t x = l.x0; x < l.x1; ++x) p.at(x, y) = l.at(x, y);
        planes[c].push_back(std::move(p));
      }
      for (uint8_t r = 1; r <= top; ++r)
        planes[c].push_back(
            tc[c].synth(r, planes[c][r - 1u].ref(), tc[c].u0(r), tc[c].u1(r), tc[c].v0(r), tc[c].v1(r)));
    }
    // Mips 2..nl straight from the LL bands.
    for (uint32_t k = 2; k <= nl && k < num_mips; ++k) {
      const uint8_t r = static_cast<uint8_t>(nl - k);
      RgbF &img       = deferred[k];
      const float gk  = tc[0].ll_gain(r);
      for (int32_t y = tc[0].v0(r); y < tc[0].v1(r); ++y) {
        const int32_t ty = y - oy[k];
        if (ty < 0 || static_cast<uint32_t>(ty) >= img.h) continue;
        for (int32_t x = tc[0].u0(r); x < tc[0].u1(r); ++x) {
          const int32_t tx = x - ox[k];
          if (tx < 0 || static_cast<uint32_t>(tx) >= img.w) continue;
          float v[3] = {0, 0, 0};
          for (uint16_t c = 0; c < nc; ++c) v[c] = gk * planes[c][r].at(x, y);
          float *q = img.px(static_cast<uint32_t>(tx), static_cast<uint32_t>(ty));
          to_rgb(tc, v, q);
          if (alpha >= 0) q[3] = to_alpha(tc, gk * planes[static_cast<size_t>(alpha)][r].at(x, y));
        }
      }
    }
    // The hints of mip 2's blocks whose top-left pixel lies in this tile (hints(2, ...)
    // reads the bands two and three levels below mip 2 and the LL four levels below).
    if (o.use_hints && nl >= 4 && num_mips > 2) {
      const uint8_t r    = static_cast<uint8_t>(nl - 2);
      const uint32_t bw2 = blocks_of(res.mips[2].width), bh2 = blocks_of(res.mips[2].height);
      for (uint32_t by = 0; by < bh2; ++by) {
        const int32_t ay = oy[2] + static_cast<int32_t>(4 * by);
        if (ay < tc[0].v0(r) || ay >= tc[0].v1(r)) continue;
        for (uint32_t bx = 0; bx < bw2; ++bx) {
          const int32_t ax = ox[2] + static_cast<int32_t>(4 * bx);
          if (ax < tc[0].u0(r) || ax >= tc[0].u1(r)) continue;
          hints2[static_cast<size_t>(by) * bw2 + bx] = hints(tc, planes, nl, 2, ax, ay);
        }
      }
    }
    const auto t1 = Clock::now();
    res.stats.t_coarse_ms += ms_since(t0);

    // ---- Stage 4: fused regions ------------------------------------------------------
    const uint8_t tr = tc[0].transformation();
    const int32_t U0 = tc[0].u0(R0), U1 = tc[0].u1(R0), V0 = tc[0].v0(R0), V1 = tc[0].v1(R0);
    const std::vector<Rect> *crects = nullptr;
    {
      auto it = chroma_rects.find(t.tile);
      if (it != chroma_rects.end()) crects = &it->second;
    }
    MipLevel &m0       = res.mips[0];
    MipLevel *m1       = num_mips > 1 ? &res.mips[1] : nullptr;
    const uint32_t bw0 = blocks_of(m0.width), bw1 = m1 ? blocks_of(m1->width) : 0;

    for (int32_t ry0 = V0; ry0 < V1; ry0 += 32) {
      const int32_t ry1 = std::min(ry0 + 32, V1);
      for (int32_t rx0 = U0; rx0 < U1; rx0 += 32) {
        const int32_t rx1 = std::min(rx0 + 32, U1);
        ++res.stats.regions;
        // The region's share of mip 1.
        const int32_t m1x0 = tc[0].u0(R1) + (rx0 - U0) / 2;
        const int32_t m1x1 = (rx1 == U1) ? tc[0].u1(R1) : tc[0].u0(R1) + (rx0 - U0 + 32) / 2;
        const int32_t m1y0 = tc[0].v0(R1) + (ry0 - V0) / 2;
        const int32_t m1y1 = (ry1 == V1) ? tc[0].v1(R1) : tc[0].v0(R1) + (ry0 - V0 + 32) / 2;

        // Luma-like components: two synthesis levels with a halo.
        Plane full[4], half[4];
        int32_t lx0, lx1, ly0, ly1;
        ll_range_for(U0, U1, rx0, rx1, tr, lx0, lx1);
        ll_range_for(V0, V1, ry0, ry1, tr, ly0, ly1);
        lx0 = std::min(lx0, m1x0);
        lx1 = std::max(lx1, m1x1);
        ly0 = std::min(ly0, m1y0);
        ly1 = std::max(ly1, m1y1);
        for (uint16_t c = 0; c < np; ++c) {
          if (!luma_like(c)) continue;
          half[c] = tc[c].synth(R1, planes[c][nl - 2u].ref(), lx0, lx1, ly0, ly1);
          full[c] = tc[c].synth(R0, half[c].ref(), rx0, rx1, ry0, ry1);
        }
        // Chroma at full resolution: synthesized where finest chroma detail was decoded
        // (or on request), otherwise each LL1 sample covers 2 x 2 pixels.
        bool chroma_synth = false;
        if (ycc) {
          if (o.chroma_upsample == ChromaUpsample::Synth) {
            chroma_synth = true;
          } else if (crects != nullptr) {
            int32_t hx0, hx1, hy0, hy1;
            h_range_for(U0, U1, rx0, rx1, tr, hx0, hx1);
            h_range_for(V0, V1, ry0, ry1, tr, hy0, hy1);
            hx0 = std::min(hx0, lx0);
            hx1 = std::max(hx1, lx1);
            hy0 = std::min(hy0, ly0);
            hy1 = std::max(hy1, ly1);
            for (const Rect &q : *crects)
              if (q.x0 < hx1 && hx0 < q.x1 && q.y0 < hy1 && hy0 < q.y1) {
                chroma_synth = true;
                break;
              }
          }
          if (chroma_synth) {
            ++res.stats.regions_chroma_synth;
            for (uint16_t c = 1; c < nc; ++c)  // the chroma (not alpha: luma-like)
              full[c] = tc[c].synth(R0, planes[c][R1].ref(), rx0, rx1, ry0, ry1);
          }
        }
        // Values in sample-normalized units: the LL bands carry the 9/7 gain (ll_gain).
        const float g1  = tc[0].ll_gain(R1);
        auto value_full = [&](uint16_t c, int32_t x, int32_t y) -> float {
          if (luma_like(c) || chroma_synth) return full[c].at(x, y);
          const Plane &C = planes[c][R1];
          return g1 * C.at(clampi(x >> 1, C.x0, C.x1 - 1), clampi(y >> 1, C.y0, C.y1 - 1));
        };
        auto value_half = [&](uint16_t c, int32_t x, int32_t y) -> float {
          return g1 * (luma_like(c) ? half[c].at(x, y) : planes[c][R1].at(x, y));
        };

        // Mip 0 blocks of the region.
        const int32_t txe = std::min<int32_t>(rx1 - ox[0], static_cast<int32_t>(m0.width));
        const int32_t tye = std::min<int32_t>(ry1 - oy[0], static_cast<int32_t>(m0.height));
        for (int32_t ty = ry0 - oy[0]; ty < tye; ty += 4)
          for (int32_t tx = rx0 - ox[0]; tx < txe; tx += 4) {
            BlockPixels px;
            for (int i = 0; i < 16; ++i) {
              const int32_t x = ox[0] + std::min(tx + i % 4, txe - 1);
              const int32_t y = oy[0] + std::min(ty + i / 4, tye - 1);
              float v[3]      = {0, 0, 0}, rgb[3];
              for (uint16_t c = 0; c < nc; ++c) v[c] = value_full(c, x, y);
              to_rgb(tc, v, rgb);
              px.r[i] = rgb[0];
              px.g[i] = rgb[1];
              px.b[i] = rgb[2];
              px.y[i] = luma(rgb[0], rgb[1], rgb[2]);
              px.a[i] = alpha >= 0 ? to_alpha(tc, value_full(static_cast<uint16_t>(alpha), x, y)) : 255.0f;
              if (o.capture_pixels && tx + i % 4 < txe && ty + i / 4 < tye) {
                float *d = &res.mip0_rgb[(static_cast<size_t>(ty + i / 4) * m0.width
                                          + static_cast<size_t>(tx + i % 4))
                                         * 3];
                d[0]     = rgb[0];
                d[1]     = rgb[1];
                d[2]     = rgb[2];
              }
            }
            const BlockHints h = hints(tc, planes, nl, 0, ox[0] + tx, oy[0] + ty);
            ++res.stats.blocks_mip0;
            if (h.flat) ++res.stats.blocks_flat;
            encode_block(px, h, o,
                         &m0.blocks[(static_cast<size_t>(ty / 4) * bw0 + static_cast<size_t>(tx / 4)) * bb]);
          }
        // Mip 1 blocks of the region.
        if (m1 != nullptr) {
          const int32_t sxe = std::min<int32_t>(m1x1 - ox[1], static_cast<int32_t>(m1->width));
          const int32_t sye = std::min<int32_t>(m1y1 - oy[1], static_cast<int32_t>(m1->height));
          for (int32_t ty = m1y0 - oy[1]; ty < sye; ty += 4)
            for (int32_t tx = m1x0 - ox[1]; tx < sxe; tx += 4) {
              BlockPixels px;
              for (int i = 0; i < 16; ++i) {
                const int32_t x = ox[1] + std::min(tx + i % 4, sxe - 1);
                const int32_t y = oy[1] + std::min(ty + i / 4, sye - 1);
                float v[3]      = {0, 0, 0}, rgb[3];
                for (uint16_t c = 0; c < nc; ++c) v[c] = value_half(c, x, y);
                to_rgb(tc, v, rgb);
                px.r[i] = rgb[0];
                px.g[i] = rgb[1];
                px.b[i] = rgb[2];
                px.y[i] = luma(rgb[0], rgb[1], rgb[2]);
                px.a[i] = alpha >= 0 ? to_alpha(tc, value_half(static_cast<uint16_t>(alpha), x, y)) : 255.0f;
                if (o.capture_pixels && tx + i % 4 < sxe && ty + i / 4 < sye) {
                  float *d = &res.mip1_rgb[(static_cast<size_t>(ty + i / 4) * m1->width
                                            + static_cast<size_t>(tx + i % 4))
                                           * 3];
                  d[0]     = rgb[0];
                  d[1]     = rgb[1];
                  d[2]     = rgb[2];
                }
              }
              const BlockHints h = hints(tc, planes, nl, 1, ox[1] + tx, oy[1] + ty);
              encode_block(
                  px, h, o,
                  &m1->blocks[(static_cast<size_t>(ty / 4) * bw1 + static_cast<size_t>(tx / 4)) * bb]);
            }
        }
      }
    }
    res.stats.t_fused_ms += ms_since(t1);
    sink_ms += ms_since(t0);
  }
};

}  // namespace

bool plan_codeblock(const PipelineOptions &opt, bool ycc, uint8_t nl, const subband_codeblock_info &i) {
  // Only the chroma (components 1 and 2 of YCbCr) may lose its finest detail: luma and alpha
  // keep theirs.
  if (!ycc || i.component == 0 || i.component > 2 || i.resolution != nl) return true;
  switch (opt.chroma_detail) {
    case ChromaDetail::Skip:
      return false;
    case ChromaDetail::Full:
      return true;
    case ChromaDetail::Auto:
    default: {
      const double area = static_cast<double>(i.x1 - i.x0) * static_cast<double>(i.y1 - i.y0);
      return area > 0 && 8.0 * i.length / area > opt.chroma_bits_per_coef;
    }
  }
}

int alpha_component(const PipelineOptions &opt, uint16_t ncomp) {
  if (!format_has_alpha(opt.format)) return -1;
  if (ncomp == 2) return 1;  // grey + alpha
  if (ncomp >= 4) return 3;  // RGB + alpha
  return -1;                 // opaque: alpha 255
}

bool codestream_is_ht(const std::vector<uint8_t> &cs) {
  const size_t n = std::min<size_t>(cs.size(), 65536);
  size_t at      = SIZE_MAX;
  for (size_t i = 0; i + 3 < n; ++i)
    if (cs[i] == 0xFF && cs[i + 1] == 0x4F && cs[i + 2] == 0xFF && cs[i + 3] == 0x51) {
      at = i + 2;
      break;
    }
  if (at == SIZE_MAX) return false;
  // The main header's marker segments, up to the first tile (SOT) or the data.
  while (at + 4 <= cs.size()) {
    if (cs[at] != 0xFF) return false;
    const uint8_t m = cs[at + 1];
    if (m == 0x90 || m == 0x93 || m == 0xD9) return false;  // SOT, SOD, EOC
    const size_t len = (size_t{cs[at + 2]} << 8) | cs[at + 3];
    if (m == 0x50 && len >= 6 && at + 8 <= cs.size()) {    // CAP: Pcap
      const uint32_t pcap = (uint32_t{cs[at + 4]} << 24) | (uint32_t{cs[at + 5]} << 16) |
                            (uint32_t{cs[at + 6]} << 8) | cs[at + 7];
      return (pcap & (uint32_t{1} << (32 - 15))) != 0;
    }
    if (len < 2) return false;
    at += 2 + len;
  }
  return false;
}

uint32_t pipeline_threads(const PipelineOptions &opt, bool ht) { return resolve_threads(opt.threads, ht); }

uint32_t pipeline_strip_tail(const PipelineOptions &opt, bool ht) {
  if (opt.strip_tail != PipelineOptions::kAuto) return opt.strip_tail;
  return ht ? 0u : 128u;
}

TextureResult run_pipeline(const std::vector<uint8_t> &codestream, const PipelineOptions &opt) {
  const auto t_start = Clock::now();
  TextureResult res;
  Pipeline P(opt, res);

  open_htj2k::openhtj2k_decoder dec(codestream.data(), codestream.size(), opt.reduce,
                                    pipeline_threads(opt, codestream_is_ht(codestream)));
  dec.parse();
  const uint16_t ncomp = dec.get_num_component();
  if (ncomp == 0) throw std::runtime_error("no components");
  P.nc    = ncomp >= 3 ? 3 : 1;
  P.alpha = alpha_component(opt, ncomp);
  P.bb    = block_bytes(opt.format);
  P.ycc   = P.nc == 3 && dec.get_mct() != 0;
  const uint8_t levels = dec.get_minumum_DWT_levels();
  if (levels < opt.reduce + 2)
    throw std::runtime_error("the pipeline needs at least 2 decomposition levels");
  P.nl_expected = static_cast<uint8_t>(levels - opt.reduce);

  // Stage 1: the code-block plan.
  auto filter = [&](const subband_codeblock_info &i) -> bool {
    PipelineStats &s = res.stats;
    ++s.cblk_total;
    s.cblk_bytes_total += i.length;
    // Components past colour and alpha are not decoded.
    const bool decode = i.component < P.ncp() && plan_codeblock(opt, P.ycc, P.nl_expected, i);
    if (P.ycc && i.component > 0 && i.component < 3 && i.resolution == P.nl_expected) {
      ++s.chroma_fine_cblk;
      if (decode) {
        ++s.chroma_fine_cblk_decoded;
        P.chroma_rects[i.tile].push_back(Rect{static_cast<int32_t>(i.x0), static_cast<int32_t>(i.y0),
                                              static_cast<int32_t>(i.x1), static_cast<int32_t>(i.y1)});
      }
    }
    if (decode) {
      ++s.cblk_decoded;
      s.cblk_bytes_decoded += i.length;
    }
    return decode;
  };
  // Stages 2-4.
  dec.invoke_subbands(filter, [&](const subband_tile &t) { P.tile(t); });

  // Coarse mips: from the LL bands, then (past the decomposition levels) box filtered.
  const auto t_def = Clock::now();
  encode_coarse_mips(P.deferred, P.nl_expected, opt, res, P.hints2.empty() ? nullptr : &P.hints2);
  res.stats.t_deferred_ms = ms_since(t_def);
  res.stats.t_total_ms    = ms_since(t_start);
  res.stats.t_decode_ms   = res.stats.t_total_ms - P.sink_ms - res.stats.t_deferred_ms;
  return res;
}

void encode_coarse_mips(std::vector<RgbImage> &deferred, uint32_t nl, const PipelineOptions &opt,
                        TextureResult &res, const std::vector<BlockHints> *hints2) {
  for (uint32_t k = 2; k < res.mips.size(); ++k) {
    if (k > nl) deferred[k] = downsample(deferred[k - 1]);
    encode_rgbf(deferred[k], opt, res.mips[k], k == 2 ? hints2 : nullptr);
  }
}

TextureResult encode_rgb_reference(const std::vector<uint8_t> &rgb, uint32_t w, uint32_t h, TexFormat f,
                                   bool mips, const std::vector<uint8_t> *alpha) {
  TextureResult res;
  res.width  = w;
  res.height = h;
  PipelineOptions o;
  o.format = f;
  o.guided = false;
  RgbF img;
  img.init(w, h);
  for (size_t i = 0; i < size_t{w} * h; ++i) {
    for (int k = 0; k < 3; ++k) img.d[4 * i + static_cast<size_t>(k)] = rgb[3 * i + static_cast<size_t>(k)];
    if (alpha != nullptr) img.d[4 * i + 3] = (*alpha)[i];
  }
  const auto t0 = Clock::now();
  for (;;) {
    res.mips.emplace_back();
    encode_rgbf(img, o, res.mips.back());
    if (!mips || (img.w == 1 && img.h == 1)) break;
    img = downsample(img);
  }
  res.stats.t_total_ms = ms_since(t0);
  return res;
}

std::vector<uint8_t> decode_texture(const MipLevel &m, TexFormat f) {
  std::vector<uint8_t> out(static_cast<size_t>(m.width) * m.height * 3);
  const uint32_t bw = blocks_of(m.width), bh = blocks_of(m.height);
  for (uint32_t by = 0; by < bh; ++by)
    for (uint32_t bx = 0; bx < bw; ++bx) {
      uint8_t rgb[48];
      const uint8_t *blk = &m.blocks[(static_cast<size_t>(by) * bw + bx) * block_bytes(f)];
      if (format_has_alpha(f)) blk += 8;  // the colour block
      if (!format_is_etc(f))
        bc1_decode(blk, rgb);
      else if (!etc2_decode(blk, rgb))
        std::memset(rgb, 255, sizeof(rgb));
      for (int i = 0; i < 16; ++i) {
        const uint32_t x = bx * 4 + static_cast<uint32_t>(i % 4), y = by * 4 + static_cast<uint32_t>(i / 4);
        if (x >= m.width || y >= m.height) continue;
        std::memcpy(&out[(static_cast<size_t>(y) * m.width + x) * 3], &rgb[3 * i], 3);
      }
    }
  return out;
}

std::vector<uint8_t> decode_alpha(const MipLevel &m, TexFormat f) {
  std::vector<uint8_t> out(static_cast<size_t>(m.width) * m.height, 255);
  if (!format_has_alpha(f)) return out;
  const uint32_t bw = blocks_of(m.width), bh = blocks_of(m.height);
  for (uint32_t by = 0; by < bh; ++by)
    for (uint32_t bx = 0; bx < bw; ++bx) {
      uint8_t a[16];
      const uint8_t *blk = &m.blocks[(static_cast<size_t>(by) * bw + bx) * 16];
      if (f == TexFormat::BC3)
        bc3_alpha_decode(blk, a);
      else
        eac_alpha_decode(blk, a);
      for (int i = 0; i < 16; ++i) {
        const uint32_t x = bx * 4 + static_cast<uint32_t>(i % 4), y = by * 4 + static_cast<uint32_t>(i / 4);
        if (x < m.width && y < m.height) out[static_cast<size_t>(y) * m.width + x] = a[i];
      }
    }
  return out;
}

}  // namespace gputex
