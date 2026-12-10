// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// Stages 3 and 4 on the GPU for a whole image, tile by tile: the coarse synthesis
// (synth_level) and the fused region kernel (fused_region, shaders/fused.slang), which
// encodes the BC1 or ETC2 blocks of mips 0 and 1.  Mips 2.. come from the LL bands of the
// coarse synthesis (coarse.slang): each tile's band is gathered into the mip's float RGB
// image on the GPU; finish() box-filters the mips past the decomposition levels and
// encodes them all.  Every mip's blocks end up in one GPU buffer, from which the texture
// is filled directly.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "../texture_pipeline.hpp"
#include "gpu_device.hpp"
#include "gpu_htdec.hpp"
#include "gpu_tile.hpp"

namespace gputex {
namespace gpu {

struct FusedParams;

class FusedPass {
 public:
  struct Options {
    TexFormat format     = TexFormat::BC1;
    bool debug_pixels    = false;  // also write the RGB pixels of mips 0 and 1
    bool reference       = false;  // the reference encoders instead of the guided ones
    bool hints           = true;   // wavelet hints
    bool mips            = true;   // mips 1.. (else mip 0 only)
    float flat_threshold = 1.0f;
    EncodeOptions enc;
    bool gpu_decode       = false;  // tiles carry deferred HT code-blocks: decode them on the GPU
    uint32_t region_batch = 16;     // strips: dispatch the fused regions in at least this many rows
    uint32_t tail_rows    = 0;      // ... except in the tile's last tail_rows rows of regions (strip_tail)
  };
  FusedPass(Device &dev, const Options &opt);
  ~FusedPass();

  // One tile of the image (tiles in codestream order; tile 0 first).  nc: 1 or 3
  // components used; ycc: the colour transform is in use.  A tile handed over in strips
  // (subband_options::strip_rows) comes in several calls: each records the work its new
  // rows allow and starts it without waiting (Device::flush); the last waits for it all.
  // nc colour components (1 or 3), ycc, and the alpha component (alpha formats), or -1.
  void tile(const open_htj2k::subband_tile &t, uint16_t nc, bool ycc, int alpha = -1);

  uint32_t width() const { return w0_; }
  uint32_t height() const { return h0_; }
  uint32_t num_mips() const { return num_mips_; }
  const GpuHtDecoder *ht_decoder() const { return ht_.get(); }
  const GpuTile &gpu_tile() const { return tile_; }
  double wait_ms() const { return wait_ms_; }  // host time in submits (wall clock)
  uint8_t levels() const { return nl_; }
  // After the last tile:
  std::vector<float> mip0_rgb() const;  // debug images, float RGB on the 0..255 scale
  std::vector<float> mip1_rgb() const;
  // After the last tile: the coarse mips (downsample and encode on the GPU).
  void finish();
  // After finish(): the blocks of mip k (8 bytes per block, row-major), and where they are
  // on the GPU.
  std::vector<uint8_t> blocks(uint32_t k) const;
  BufferId blocks_buffer() const { return blocks_; }
  size_t blocks_offset(uint32_t k) const { return blk_off_[k]; }

 private:
  void start(const open_htj2k::subband_tile_component &c0, uint8_t nl);
  void open_tile(const open_htj2k::subband_tile &t, uint16_t nc, bool ycc, int alpha);
  // Synthesized like luma: Y (or every colour component without the colour transform), alpha.
  bool luma_like(uint16_t c) const { return !ycc_ || c == 0 || static_cast<int>(c) == alpha_; }
  bool region_ready(const open_htj2k::subband_tile &t, uint32_t gy) const;
  void dispatch_regions(uint32_t gy0, uint32_t n);
  size_t fused_slot() const;
  void gather_coarse(uint16_t nc, bool ycc);
  size_t coarse_slot();
  BufferId tdata(uint16_t c) const;
  uint32_t coarse_flags() const;
  size_t coarse_slot_size() const;
  Device &dev_;
  Options opt_;
  PipelineId fused_, fenc_, gather_, downsample_, encode_, hints2_;
  GpuTile tile_;
  std::unique_ptr<GpuHtDecoder> ht_;
  double wait_ms_  = 0;
  BufferId params_ = UINT32_MAX, out_ = UINT32_MAX, blocks_ = UINT32_MAX;
  BufferId images_ = UINT32_MAX, cparams_ = UINT32_MAX, pix_ = UINT32_MAX, hint_ = UINT32_MAX;
  BufferId hparams_ = UINT32_MAX;  // coarse_hints parameters, a slot per tile
  size_t hslot_     = 0;
  size_t hint2_     = SIZE_MAX;    // where mip 2's hints start in hint_ (floats), or none
  void mip2_hints(uint16_t nc, bool ycc);
  uint32_t pitch0_ = 0, pitch1_ = 0, pix1_ = 0;  // the pixels between the fused kernels
  size_t cslot_ = 0;                             // next free slot of cparams_
  size_t fslot_ = 0;                             // next free slot of params_
  std::unique_ptr<FusedParams> fp_;              // the current tile's, but for gy0
  // The current tile, while its strips come in.
  bool tile_open_ = false, coarse_done_ = false, ycc_ = false;
  uint16_t nc_ = 0;     // colour components
  int alpha_    = -1;    // the alpha component, or none
  uint16_t ncp_ = 0;     // components used: colour, then alpha
  std::vector<uint8_t> synth_done_;
  uint32_t gx_ = 0, gy_count_ = 0, next_gy_ = 0;  // regions per row, rows, first not dispatched
  bool started_      = false;
  uint8_t nl_        = 0;
  uint32_t num_mips_ = 1;
  uint32_t w0_ = 0, h0_ = 0, w1_ = 0, h1_ = 0, bw0_ = 0, bh0_ = 0, bw1_ = 0, bh1_ = 0;
  std::vector<int32_t> ox_, oy_;  // texture origins of mips 0..nl (absolute coordinates)
  std::vector<size_t> blk_off_;   // byte offset of each mip's blocks
  std::vector<size_t> img_off_;   // float offset of each coarse mip's image (k >= 2)
};

// The whole pipeline on the GPU: the HT code-blocks (stage 2, unless opt.gpu_decode is
// false; other code-blocks are decoded by the library on the CPU), the fused pass (stages
// 3 and 4), then the coarse mips.  With a device that samples the format, the texture
// is also uploaded through buffer -> texture copies (exercising that path).
// Whether the pipeline decodes the HT code-blocks on the GPU (PipelineOptions::block_decode),
// with this many decoding threads.
bool gpu_block_decode(const PipelineOptions &opt, uint32_t threads);

TextureResult run_gpu_pipeline(const std::vector<uint8_t> &codestream, const PipelineOptions &opt,
                               Device &dev);

}  // namespace gpu
}  // namespace gputex
