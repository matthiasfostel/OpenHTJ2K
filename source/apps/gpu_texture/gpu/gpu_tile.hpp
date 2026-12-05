// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// One tile on the GPU: a data buffer per component holding its subbands and the planes
// the synthesis produces, and the kernels that work on it.  One buffer per component
// keeps each binding under WebGPU's binding size limit (128 MB in the baseline) for
// larger tiles: a single 4K tile of three components needs ~230 MB in all.
//   stage 3: synthesize(c, top)  - resolutions 1..top of component c, whole planes
//            (synth_level, shaders/synth.slang)
//   stage 4: fused_region pass   - see gpu_fused.hpp
#pragma once
#include <cstdint>
#include <vector>

#include "../tile_model.hpp"
#include "gpu_device.hpp"

namespace gputex {
namespace gpu {

// Mirror of the kernels' PlaneDesc (std140: 32 bytes).
struct PlaneDesc {
  uint32_t offset;  // first sample, in floats, in its component's buffer
  int32_t x0, y0, x1, y1;
  uint32_t stride;
  uint32_t buf;  // the component (its buffer: GpuTile::data(buf))
  uint32_t pad1;
};
static_assert(sizeof(PlaneDesc) == 32, "PlaneDesc layout");

class GpuTile {
 public:
  explicit GpuTile(Device &dev);
  ~GpuTile();
  GpuTile(const GpuTile &)            = delete;
  GpuTile &operator=(const GpuTile &) = delete;

  // Uploads every subband of the tile's first nc components and reserves a plane for
  // every resolution 1..nl of each.  zero: the subbands hold nothing yet (every coded
  // block is decoded on the GPU), so they are zeroed on the device instead of uploaded.
  // Planes the library keeps as 16-bit integers (subband_plane::idata) go up as such and
  // are expanded to floats on the GPU (shaders/expand.slang), recorded here.
  void upload(const open_htj2k::subband_tile &t, uint16_t nc, bool zero = false);
  // upload() in two parts, for a tile handed over in strips (subband_options::strip_rows):
  // layout() places the planes (zero: as in upload(), and nothing is uploaded later), and
  // each upload_rows() uploads the rows that became final since the call before
  // (subband_plane::y_done).
  void layout(const open_htj2k::subband_tile &t, uint16_t nc, bool zero = false);
  void upload_rows(const open_htj2k::subband_tile &t);
  // Records the synthesis of resolutions 1..top of component c.
  void synthesize(uint16_t c, uint8_t top);
  // Runs what was recorded.
  void submit() { dev_.submit(); }
  // Host time spent in upload(), since construction (wall clock, ms).
  double pack_ms = 0, write_ms = 0;
  // Bytes of subband samples uploaded as floats and as 16-bit integers, since construction.
  size_t float_bytes = 0, int16_bytes = 0;

  const PlaneDesc &ll(uint16_t c, uint8_t r) const { return comps_[c].ll[r]; }
  // Orientation o = SUBBAND_HL, LH or HH of resolution r >= 1.
  const PlaneDesc &band(uint16_t c, uint8_t r, uint8_t o) const { return comps_[c].bands[3u * r + o - 1]; }
  const TileComp &comp(uint16_t c) const { return comps_[c].tc; }
  BufferId data(uint16_t c) const { return comps_.at(c).buf; }
  uint16_t num_components() const { return nc_; }
  // Reads a plane back (after submit).
  Plane read(const PlaneDesc &d) const;

 private:
  struct Comp {
    TileComp tc;
    BufferId buf  = UINT32_MAX;
    size_t cap    = 0;
    BufferId ibuf = UINT32_MAX;  // the 16-bit planes
    size_t icap   = 0;
    std::vector<PlaneDesc> planes;  // of the subbands, in the order of the tile's planes
    std::vector<size_t> ioff;       // each plane's first sample in ibuf (SIZE_MAX: none)
    std::vector<uint32_t> done;     // each plane's rows uploaded: [y0, done)
    std::vector<PlaneDesc> ll;      // resolution r = 0..nl
    std::vector<PlaneDesc> bands;   // [3 r + o - 1]
  };
  Device &dev_;
  PipelineId synth_, expand_;
  BufferId xplanes_   = UINT32_MAX;  // the expand kernel's plane lists, one per component
  size_t xplanes_cap_ = 0, xused_ = 0;
  BufferId params_   = UINT32_MAX;
  size_t params_cap_ = 0, params_used_ = 0;
  uint16_t nc_ = 0;
  std::vector<Comp> comps_;  // grows, never shrinks: the buffers are reused tile to tile
};

}  // namespace gpu
}  // namespace gputex
