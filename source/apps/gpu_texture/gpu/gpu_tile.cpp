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
  layout(t, nc, zero);
  upload_rows(t);
}

void GpuTile::layout(const open_htj2k::subband_tile &t, uint16_t nc, bool zero) {
  using Clock   = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  if (comps_.size() < nc) comps_.resize(nc);
  for (uint16_t c = 0; c < nc; ++c) {
    Comp &cp                                      = comps_[c];
    const open_htj2k::subband_tile_component &stc = t.components[c];
    // The layout: the LL band, the detail bands level by level (the order of
    // stc.planes), then room for the LL planes the synthesis writes (never uploaded: the
    // kernel writes every sample).
    size_t floats = 0, isamples = 0;
    cp.tc            = TileComp{};
    cp.tc.tc         = &stc;
    const uint8_t nl = cp.tc.nl();
    if (stc.planes.size() != 1u + 3u * nl) throw std::runtime_error("unexpected subband planes");
    cp.planes.assign(stc.planes.size(), PlaneDesc{});
    cp.ioff.assign(stc.planes.size(), SIZE_MAX);
    cp.done.assign(stc.planes.size(), 0);
    for (size_t i = 0; i < stc.planes.size(); ++i) {
      const open_htj2k::subband_plane &p = stc.planes[i];
      cp.planes[i]   = desc(c, floats, static_cast<int32_t>(p.x0), static_cast<int32_t>(p.y0),
                            static_cast<int32_t>(p.x1), static_cast<int32_t>(p.y1));
      const size_t n = size_t{p.x1 - p.x0} * size_t{p.y1 - p.y0};
      floats += n;
      cp.done[i] = p.y0;
      // A 16-bit plane goes up as such (shaders/expand.slang).
      if (p.idata != nullptr && n != 0) {
        cp.ioff[i] = isamples;
        isamples += (n + 1) & ~size_t{1};
      }
    }
    cp.ll.assign(nl + 1u, PlaneDesc{});
    cp.bands.assign(3u * (nl + 1u), PlaneDesc{});
    cp.ll[0] = cp.planes[0];
    for (uint8_t r = 1; r <= nl; ++r)
      for (uint8_t o = 1; o <= 3; ++o) cp.bands[3u * r + o - 1] = cp.planes[1u + 3u * (r - 1u) + (o - 1u)];
    const size_t subband_floats = floats;
    for (uint8_t r = 1; r <= nl; ++r) {
      cp.ll[r] = desc(c, floats, cp.tc.u0(r), cp.tc.v0(r), cp.tc.u1(r), cp.tc.v1(r));
      floats +=
          static_cast<size_t>(cp.tc.u1(r) - cp.tc.u0(r)) * static_cast<size_t>(cp.tc.v1(r) - cp.tc.v0(r));
    }
    const size_t bytes = floats * sizeof(float);
    if (bytes > dev_.max_storage_binding()) {
      throw std::runtime_error("a tile-component needs " + std::to_string(bytes >> 20)
                               + " MB on the GPU, more than one binding may hold on this device ("
                               + std::to_string(dev_.max_storage_binding() >> 20)
                               + " MB): use smaller tiles or -reduce");
    }
    if (isamples > UINT32_MAX) throw std::runtime_error("tile too large for 32-bit offsets");
    if (bytes > cp.cap) {
      if (cp.buf != UINT32_MAX) dev_.destroy_buffer(cp.buf);
      cp.buf = dev_.create_buffer(bytes, BufferKind::Storage);
      cp.cap = bytes;
    }
    const size_t ibytes = isamples * sizeof(int16_t) + 4;
    if (isamples != 0 && ibytes > cp.icap) {
      if (cp.ibuf != UINT32_MAX) dev_.destroy_buffer(cp.ibuf);
      cp.ibuf = dev_.create_buffer(ibytes, BufferKind::Storage);
      cp.icap = ibytes;
    }
    if (zero) {
      // Every coded block of the tile is decoded on the GPU: the subbands start as zeros.
      dev_.zero_buffer(cp.buf, 0, subband_floats * sizeof(float));
      for (size_t i = 0; i < stc.planes.size(); ++i) cp.done[i] = stc.planes[i].y1;
    }
  }
  nc_          = nc;
  params_used_ = 0;
  xused_       = 0;
  pack_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void GpuTile::upload_rows(const open_htj2k::subband_tile &t) {
  using Clock   = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  struct Expand {
    uint16_t c;
    size_t at, size;
    uint32_t groups;
  };
  std::vector<Expand> expands;
  std::vector<uint32_t> xlist;  // the plane lists of every component
  for (uint16_t c = 0; c < nc_; ++c) {
    Comp &cp                                      = comps_[c];
    const open_htj2k::subband_tile_component &stc = t.components[c];
    std::vector<uint32_t> list(4, 0);
    uint32_t groups = 0;
    for (size_t i = 0; i < stc.planes.size(); ++i) {
      const open_htj2k::subband_plane &p = stc.planes[i];
      // The rows that became final since the last call.
      const uint32_t a = cp.done[i], b = std::min(p.y_done, p.y1);
      if (b <= a) continue;
      cp.done[i]        = b;
      const size_t w    = p.x1 - p.x0;
      const size_t rows = b - a, skip = a - p.y0;
      if (w == 0) continue;
      const PlaneDesc &d = cp.planes[i];
      if (p.idata != nullptr && cp.ioff[i] != SIZE_MAX) {
        const size_t first = cp.ioff[i] + skip * w;  // in int16 samples
        const int16_t *src = p.idata + skip * p.stride;
        if (first % 2 == 0) {
          dev_.write_new_rows(cp.ibuf, first * sizeof(int16_t), src, w * sizeof(int16_t),
                              size_t{p.stride} * sizeof(int16_t), rows);
        } else {
          // Writes start on a word: begin with the sample before (the row above's last,
          // uploaded already, the same value).
          std::vector<int16_t> tmp(1 + rows * w);
          tmp[0] = src[-static_cast<ptrdiff_t>(p.stride) + static_cast<ptrdiff_t>(w) - 1];
          for (size_t y = 0; y < rows; ++y)
            std::memcpy(&tmp[1 + y * w], src + y * p.stride, w * sizeof(int16_t));
          // (The sample before is the same value: rewriting it is harmless to work in flight.)
          dev_.write_new_rows(cp.ibuf, (first - 1) * sizeof(int16_t), tmp.data(),
                              tmp.size() * sizeof(int16_t), tmp.size() * sizeof(int16_t), 1);
        }
        uint32_t scale;
        std::memcpy(&scale, &p.iscale, sizeof(scale));
        const size_t n      = rows * w;
        const uint32_t e[8] = {static_cast<uint32_t>(first),
                               static_cast<uint32_t>(d.offset + skip * w),
                               static_cast<uint32_t>(n),
                               groups,
                               scale,
                               0,
                               0,
                               0};
        list.insert(list.end(), e, e + 8);
        ++list[0];
        groups += static_cast<uint32_t>((n + 511) / 512);
        int16_bytes += n * sizeof(int16_t);
      } else if (p.data != nullptr) {
        dev_.write_new_rows(cp.buf, (size_t{d.offset} + skip * w) * sizeof(float), p.data + skip * p.stride,
                            w * sizeof(float), size_t{p.stride} * sizeof(float), rows);
        float_bytes += rows * w * sizeof(float);
      } else {
        // A plane the library did not make (subband_options::skip_unused_planes): zeros.
        dev_.zero_buffer(cp.buf, (size_t{d.offset} + skip * w) * sizeof(float), rows * w * sizeof(float));
      }
    }
    list[1] = groups;
    if (groups != 0) {
      const size_t at = xlist.size() * sizeof(uint32_t);
      xlist.insert(xlist.end(), list.begin(), list.end());
      xlist.resize((xlist.size() + 63) & ~size_t{63}, 0);  // 256-byte binding offsets
      expands.push_back(Expand{c, at, list.size() * sizeof(uint32_t), groups});
    }
  }
  if (!expands.empty()) {
    // The lists of every call of a tile go one after another: work in flight may still
    // read the ones before (Device::flush).
    const size_t bytes = xlist.size() * sizeof(uint32_t);
    if (xplanes_ == UINT32_MAX || xused_ + bytes > xplanes_cap_) {
      if (xplanes_ != UINT32_MAX) dev_.destroy_buffer(xplanes_);
      xplanes_cap_ = std::max<size_t>(std::max<size_t>(bytes, 65536), xplanes_cap_ * 2);
      xplanes_     = dev_.create_buffer(xplanes_cap_, BufferKind::Storage);
      xused_       = 0;
    }
    dev_.write_buffer(xplanes_, xused_, xlist.data(), bytes);
    // The components' buffers are distinct: their expansions may run side by side.
    dev_.set_stage(GPU_STAGE_EXPAND);
    dev_.set_overlap(true);
    for (const Expand &e : expands) {
      const Comp &cp = comps_[e.c];
      dev_.dispatch(expand_, {{0, xplanes_, xused_ + e.at, e.size}, {1, cp.ibuf, 0, 0}, {2, cp.buf, 0, 0}},
                    std::min<uint32_t>(e.groups, 65535u), (e.groups + 65534u) / 65535u, 1);
    }
    dev_.set_overlap(false);
    xused_ += bytes;
  }
  write_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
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
