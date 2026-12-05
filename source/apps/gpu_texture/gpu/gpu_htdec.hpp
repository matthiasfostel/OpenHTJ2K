// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// Stage 2 on the GPU: the tile's HT code-blocks, which the library hands over undecoded
// (open_htj2k::subband_options::defer_ht), decoded by the ht_decode kernel
// (shaders/ht_decode.slang) straight into the subband planes of a GpuTile.  One
// workgroup per code-block.  The output is bit-identical to the library's decoder.
#pragma once
#include <cstdint>
#include <vector>

#include "gpu_device.hpp"
#include "gpu_tile.hpp"

namespace gputex {
namespace gpu {

class GpuHtDecoder {
 public:
  explicit GpuHtDecoder(Device &dev);
  ~GpuHtDecoder();
  GpuHtDecoder(const GpuHtDecoder &)            = delete;
  GpuHtDecoder &operator=(const GpuHtDecoder &) = delete;

  // Records the decoding of t's deferred code-blocks of components 0..nc-1 into tile's
  // planes; call after tile.upload(t, nc), before the work that reads the planes.
  void decode(const open_htj2k::subband_tile &t, const GpuTile &tile, uint16_t nc);
  // After the recorded work ran (of every decode() since the last check): throws if a
  // block was malformed (as the library would), and warns once if one needed its
  // magnitude exponent clamped.
  void check();
  // Blocks and bytes decoded so far.
  uint64_t blocks() const { return blocks_; }
  uint64_t bytes() const { return bytes_; }

 private:
  struct Job {
    uint32_t data, Lcup, Scup, Lref;
    uint32_t dst, stride, w, h;
    uint32_t pLSB, passes, causal, transformation;
    uint32_t pLSB_dq;
    float scale;
    uint32_t comp, pad;
  };
  static_assert(sizeof(Job) == 64, "Job layout");
  void reserve(BufferId &b, size_t &cap, size_t bytes);
  Device &dev_;
  // Any block; blocks of at most 64 x 64 samples; such blocks with the cleanup pass only.
  PipelineId pipe_, pipe_small_, pipe_cleanup_;
  BufferId params_ = UINT32_MAX, tables_ = UINT32_MAX, jobs_ = UINT32_MAX, bytes_buf_ = UINT32_MAX;
  BufferId status_   = UINT32_MAX;
  BufferId dummy_[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
  size_t jobs_cap_ = 0, bytes_cap_ = 0, status_cap_ = 0;
  uint32_t params_slots_ = 0;
  // The status words of the decode() calls not yet checked.
  struct Segment {
    BufferId buf;
    size_t offset;
    uint32_t n;
  };
  std::vector<Segment> segments_;
  std::vector<BufferId> old_status_;  // full status buffers, until check()
  size_t status_used_ = 0;
  bool warned_        = false;
  uint64_t blocks_ = 0, bytes_ = 0;
};

}  // namespace gpu
}  // namespace gputex
