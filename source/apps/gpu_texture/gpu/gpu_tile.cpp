// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).

#include "gpu_tile.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

#include "gputex_kernels.hpp"

namespace gputex {
namespace gpu {

namespace {

struct SynthParams {
  PlaneDesc ll, hl, lh, hh, dst;
  int32_t u0, u1, v0, v1;
  int32_t wx0, wy0, wx1, wy1;
  uint32_t transformation;
  uint32_t pad0, pad1, pad2;
};
static_assert(sizeof(SynthParams) == 5 * 32 + 48, "SynthParams layout");

constexpr uint32_t kTile = 32;

PlaneDesc desc(uint16_t c, size_t offset, int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
  if (offset > UINT32_MAX) throw std::runtime_error("tile too large for 32-bit offsets");
  return PlaneDesc{static_cast<uint32_t>(offset), x0, y0, x1, y1, static_cast<uint32_t>(x1 - x0), c, 0};
}

}  // namespace

GpuTile::GpuTile(Device &dev) : dev_(dev) {
  synth_ =
      dev_.create_pipeline(kernel_synth_level(), {BindingKind::Uniform, BindingKind::StorageReadWrite});
  expand_ = dev_.create_pipeline(kernel_expand_int16(), {BindingKind::StorageRead, BindingKind::StorageRead,
                                                         BindingKind::StorageReadWrite});
}

GpuTile::~GpuTile() {
  for (Comp &cp : comps_) {
    if (cp.buf != UINT32_MAX) dev_.destroy_buffer(cp.buf);
    if (cp.ibuf != UINT32_MAX) dev_.destroy_buffer(cp.ibuf);
  }
  if (params_ != UINT32_MAX) dev_.destroy_buffer(params_);
  if (xplanes_ != UINT32_MAX) dev_.destroy_buffer(xplanes_);
}

void GpuTile::upload(const open_htj2k::subband_tile &t, uint16_t nc, bool zero) {
  using Clock = std::chrono::steady_clock;
  auto ms     = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  if (comps_.size() < nc) comps_.resize(nc);
  struct Expand {
    uint16_t c;
    size_t at, size;
    uint32_t groups;
  };
  std::vector<Expand> expands;
  std::vector<uint32_t> xlist;  // the plane lists of every component
  for (uint16_t c = 0; c < nc; ++c) {
    Comp &cp          = comps_[c];
    const auto t_pack = Clock::now();
    // The layout: the LL band, the detail bands level by level, then room for the LL
    // planes the synthesis writes (never uploaded: the kernel writes every sample).
    size_t floats = 0;
    std::vector<const open_htj2k::subband_plane *> src;
    std::vector<PlaneDesc> dst;
    auto place = [&](const open_htj2k::subband_plane &p) -> PlaneDesc {
      const PlaneDesc d = desc(c, floats, static_cast<int32_t>(p.x0), static_cast<int32_t>(p.y0),
                               static_cast<int32_t>(p.x1), static_cast<int32_t>(p.y1));
      floats += size_t{p.x1 - p.x0} * size_t{p.y1 - p.y0};
      src.push_back(&p);
      dst.push_back(d);
      return d;
    };
    cp.tc            = TileComp{};
    cp.tc.tc         = &t.components[c];
    const uint8_t nl = cp.tc.nl();
    cp.ll.assign(nl + 1u, PlaneDesc{});
    cp.bands.assign(3u * (nl + 1u), PlaneDesc{});
    cp.ll[0] = place(t.components[c].planes[0]);
    for (uint8_t r = 1; r <= nl; ++r)
      for (uint8_t o = 1; o <= 3; ++o) cp.bands[3u * r + o - 1] = place(t.components[c].band(r, o));
    const size_t subband_floats = floats;
    for (uint8_t r = 1; r <= nl; ++r) {
      cp.ll[r] = desc(c, floats, cp.tc.u0(r), cp.tc.v0(r), cp.tc.u1(r), cp.tc.v1(r));
      floats +=
          static_cast<size_t>(cp.tc.u1(r) - cp.tc.u0(r)) * static_cast<size_t>(cp.tc.v1(r) - cp.tc.v0(r));
    }
    const size_t bytes = floats * sizeof(float);
    const auto t_write = Clock::now();
    pack_ms += ms(t_pack, t_write);
    if (bytes > dev_.max_storage_binding()) {
      throw std::runtime_error("a tile-component needs " + std::to_string(bytes >> 20)
                               + " MB on the GPU, more than one binding may hold on this device ("
                               + std::to_string(dev_.max_storage_binding() >> 20)
                               + " MB): use smaller tiles or -reduce");
    }
    if (bytes > cp.cap) {
      if (cp.buf != UINT32_MAX) dev_.destroy_buffer(cp.buf);
      cp.buf = dev_.create_buffer(bytes, BufferKind::Storage);
      cp.cap = bytes;
    }
    if (zero) {
      // Every coded block of the tile is decoded on the GPU: the subbands start as zeros.
      dev_.zero_buffer(cp.buf, 0, subband_floats * sizeof(float));
    } else {
      // The 16-bit planes: packed in cp.ibuf, each from an even sample (a word boundary),
      // with a list for the expand kernel (see shaders/expand.slang).
      std::vector<uint32_t> list(4, 0);
      size_t isamples = 0;
      uint32_t groups = 0;
      for (size_t i = 0; i < src.size(); ++i) {
        const open_htj2k::subband_plane &p = *src[i];
        const size_t n                     = size_t{p.x1 - p.x0} * size_t{p.y1 - p.y0};
        if (n == 0 || p.idata == nullptr) continue;
        if (isamples + n > UINT32_MAX) throw std::runtime_error("tile too large for 32-bit offsets");
        uint32_t scale;
        std::memcpy(&scale, &p.iscale, sizeof(scale));
        const uint32_t e[8] = {static_cast<uint32_t>(isamples),
                               dst[i].offset,
                               static_cast<uint32_t>(n),
                               groups,
                               scale,
                               0,
                               0,
                               0};
        list.insert(list.end(), e, e + 8);
        ++list[0];
        groups += static_cast<uint32_t>((n + 511) / 512);
        isamples += (n + 1) & ~size_t{1};
      }
      list[1] = groups;
      if (groups != 0) {
        const size_t ibytes = isamples * sizeof(int16_t) + 4;
        if (ibytes > cp.icap) {
          if (cp.ibuf != UINT32_MAX) dev_.destroy_buffer(cp.ibuf);
          cp.ibuf = dev_.create_buffer(ibytes, BufferKind::Storage);
          cp.icap = ibytes;
        }
        const size_t at = xlist.size() * sizeof(uint32_t);
        xlist.insert(xlist.end(), list.begin(), list.end());
        xlist.resize((xlist.size() + 63) & ~size_t{63}, 0);  // 256-byte binding offsets
        expands.push_back(Expand{c, at, list.size() * sizeof(uint32_t), groups});
      }
      size_t ioff = 0;
      for (size_t i = 0; i < src.size(); ++i) {
        const open_htj2k::subband_plane &p = *src[i];
        const size_t w = p.x1 - p.x0, h = p.y1 - p.y0;
        if (w == 0 || h == 0) continue;
        if (p.idata != nullptr) {
          dev_.write_rows(cp.ibuf, ioff * sizeof(int16_t), p.idata, w * sizeof(int16_t),
                          size_t{p.stride} * sizeof(int16_t), h);
          ioff += (w * h + 1) & ~size_t{1};
          int16_bytes += w * h * sizeof(int16_t);
        } else if (p.data == nullptr) {
          // A plane the library did not make (subband_options::skip_unused_planes): zeros.
          dev_.zero_buffer(cp.buf, size_t{dst[i].offset} * sizeof(float), w * h * sizeof(float));
        } else {
          dev_.write_rows(cp.buf, size_t{dst[i].offset} * sizeof(float), p.data, w * sizeof(float),
                          size_t{p.stride} * sizeof(float), h);
          float_bytes += w * h * sizeof(float);
        }
      }
    }
    write_ms += ms(t_write, Clock::now());
  }
  if (!expands.empty()) {
    const size_t bytes = xlist.size() * sizeof(uint32_t);
    if (bytes > xplanes_cap_) {
      if (xplanes_ != UINT32_MAX) dev_.destroy_buffer(xplanes_);
      xplanes_cap_ = std::max<size_t>(bytes, 4096);
      xplanes_     = dev_.create_buffer(xplanes_cap_, BufferKind::Storage);
    }
    dev_.write_buffer(xplanes_, 0, xlist.data(), bytes);
    // The components' buffers are distinct: their expansions may run side by side.
    dev_.set_stage(GPU_STAGE_EXPAND);
    dev_.set_overlap(true);
    for (const Expand &e : expands) {
      const Comp &cp = comps_[e.c];
      dev_.dispatch(expand_, {{0, xplanes_, e.at, e.size}, {1, cp.ibuf, 0, 0}, {2, cp.buf, 0, 0}},
                    std::min<uint32_t>(e.groups, 65535u), (e.groups + 65534u) / 65535u, 1);
    }
    dev_.set_overlap(false);
  }
  nc_          = nc;
  params_used_ = 0;
}

void GpuTile::synthesize(uint16_t c, uint8_t top) {
  const Comp &cp     = comps_.at(c);
  const TileComp &tc = cp.tc;
  const size_t align = dev_.uniform_alignment();
  // Parameters of every level of every component of the tile live side by side.
  const size_t need = params_used_ + align * (top + 1u);
  if (need > params_cap_) {
    if (params_used_ != 0) dev_.submit();  // the old buffer is in use by recorded work
    if (params_ != UINT32_MAX) dev_.destroy_buffer(params_);
    params_cap_  = std::max<size_t>(align * 64, need * 2);
    params_      = dev_.create_buffer(params_cap_, BufferKind::Uniform);
    params_used_ = 0;
  }
  for (uint8_t r = 1; r <= top; ++r) {
    SynthParams sp{};
    sp.ll             = cp.ll[r - 1u];
    sp.hl             = cp.bands[3u * r + 0];
    sp.lh             = cp.bands[3u * r + 1];
    sp.hh             = cp.bands[3u * r + 2];
    sp.dst            = cp.ll[r];
    sp.u0             = tc.u0(r);
    sp.u1             = tc.u1(r);
    sp.v0             = tc.v0(r);
    sp.v1             = tc.v1(r);
    sp.wx0            = tc.u0(r);
    sp.wy0            = tc.v0(r);
    sp.wx1            = tc.u1(r);
    sp.wy1            = tc.v1(r);
    sp.transformation = tc.transformation();
    const size_t at   = params_used_;
    params_used_ += align;
    dev_.write_buffer(params_, at, &sp, sizeof(sp));
    const uint32_t w = static_cast<uint32_t>(sp.wx1 - sp.wx0), h = static_cast<uint32_t>(sp.wy1 - sp.wy0);
    if (w == 0 || h == 0) continue;
    dev_.set_stage(GPU_STAGE_SYNTH);
    dev_.dispatch(synth_, {{0, params_, at, sizeof(sp)}, {1, cp.buf, 0, 0}}, (w + kTile - 1) / kTile,
                  (h + kTile - 1) / kTile, 1);
  }
}

Plane GpuTile::read(const PlaneDesc &d) const {
  Plane p(d.x0, d.y0, d.x1, d.y1);
  if (!p.d.empty())
    dev_.read_buffer(comps_.at(d.buf).buf, size_t{d.offset} * sizeof(float), p.d.data(),
                     p.d.size() * sizeof(float));
  return p;
}

}  // namespace gpu
}  // namespace gputex
