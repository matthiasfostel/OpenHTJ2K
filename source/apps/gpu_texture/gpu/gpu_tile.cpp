// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).

#include "gpu_tile.hpp"

#include <chrono>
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
}

GpuTile::~GpuTile() {
  for (Comp &cp : comps_)
    if (cp.buf != UINT32_MAX) dev_.destroy_buffer(cp.buf);
  if (params_ != UINT32_MAX) dev_.destroy_buffer(params_);
}

void GpuTile::upload(const open_htj2k::subband_tile &t, uint16_t nc, bool zero) {
  using Clock = std::chrono::steady_clock;
  auto ms     = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  if (comps_.size() < nc) comps_.resize(nc);
  for (uint16_t c = 0; c < nc; ++c) {
    Comp &cp          = comps_[c];
    const auto t_pack = Clock::now();
    // The layout: the LL band, the detail bands level by level, then room for the LL
    // planes the synthesis writes (never uploaded: the kernel writes every sample).
    size_t floats = 0;
    std::vector<PlaneRef> src;
    std::vector<PlaneDesc> dst;
    auto place = [&](const PlaneRef &p) -> PlaneDesc {
      const PlaneDesc d = desc(c, floats, p.x0, p.y0, p.x1, p.y1);
      floats += static_cast<size_t>(p.width()) * static_cast<size_t>(p.height());
      src.push_back(p);
      dst.push_back(d);
      return d;
    };
    cp.tc            = TileComp{};
    cp.tc.tc         = &t.components[c];
    const uint8_t nl = cp.tc.nl();
    cp.ll.assign(nl + 1u, PlaneDesc{});
    cp.bands.assign(3u * (nl + 1u), PlaneDesc{});
    cp.ll[0] = place(cp.tc.ll0());
    for (uint8_t r = 1; r <= nl; ++r)
      for (uint8_t o = 1; o <= 3; ++o) cp.bands[3u * r + o - 1] = place(cp.tc.band(r, o));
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
      for (size_t i = 0; i < src.size(); ++i) {
        const PlaneRef &p = src[i];
        if (p.width() <= 0 || p.height() <= 0) continue;
        if (p.d == nullptr) {
          // A plane the library did not make (subband_options::skip_unused_planes): zeros.
          dev_.zero_buffer(
              cp.buf, size_t{dst[i].offset} * sizeof(float),
              static_cast<size_t>(p.width()) * static_cast<size_t>(p.height()) * sizeof(float));
          continue;
        }
        dev_.write_rows(cp.buf, size_t{dst[i].offset} * sizeof(float), p.d,
                        static_cast<size_t>(p.width()) * sizeof(float),
                        static_cast<size_t>(p.stride) * sizeof(float), static_cast<size_t>(p.height()));
      }
    }
    write_ms += ms(t_write, Clock::now());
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
