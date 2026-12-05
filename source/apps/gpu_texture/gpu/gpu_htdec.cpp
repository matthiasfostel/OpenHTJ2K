// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).

#include "gpu_htdec.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "decoder.hpp"
#include "gputex_kernels.hpp"

namespace gputex {
namespace gpu {

namespace {}  // namespace

GpuHtDecoder::GpuHtDecoder(Device &dev) : dev_(dev) {
  pipe_ = dev_.create_pipeline(
      kernel_ht_decode(),
      {BindingKind::Uniform, BindingKind::StorageRead, BindingKind::StorageRead, BindingKind::StorageRead,
       BindingKind::StorageReadWrite, BindingKind::StorageReadWrite, BindingKind::StorageReadWrite,
       BindingKind::StorageReadWrite});
  pipe_small_ = dev_.create_pipeline(
      kernel_ht_decode_small(),
      {BindingKind::Uniform, BindingKind::StorageRead, BindingKind::StorageRead, BindingKind::StorageRead,
       BindingKind::StorageReadWrite, BindingKind::StorageReadWrite, BindingKind::StorageReadWrite,
       BindingKind::StorageReadWrite});
  pipe_cleanup_ = dev_.create_pipeline(
      kernel_ht_decode_cleanup(),
      {BindingKind::Uniform, BindingKind::StorageRead, BindingKind::StorageRead, BindingKind::StorageRead,
       BindingKind::StorageReadWrite, BindingKind::StorageReadWrite, BindingKind::StorageReadWrite,
       BindingKind::StorageReadWrite});
  // Bound for the plane buffers of components a tile does not have.
  for (BufferId &d : dummy_) d = dev_.create_buffer(16, BufferKind::Storage);
  // The tables, widened to words: CxtVLC 0 | CxtVLC 1 | UVLC 0 | UVLC 1.
  const open_htj2k::subband_ht_tables t = open_htj2k::openhtj2k_decoder::ht_tables();
  std::vector<uint32_t> w;
  w.reserve(1024 + 1024 + 320 + 256);
  w.insert(w.end(), t.cxt_vlc0, t.cxt_vlc0 + 1024);
  w.insert(w.end(), t.cxt_vlc1, t.cxt_vlc1 + 1024);
  w.insert(w.end(), t.uvlc0, t.uvlc0 + 320);
  w.insert(w.end(), t.uvlc1, t.uvlc1 + 256);
  tables_ = dev_.create_buffer(w.size() * 4, BufferKind::Storage);
  dev_.write_buffer(tables_, 0, w.data(), w.size() * 4);
}

GpuHtDecoder::~GpuHtDecoder() {
  for (BufferId b : {params_, tables_, jobs_, bytes_buf_, status_, dummy_[0], dummy_[1], dummy_[2]})
    if (b != UINT32_MAX) dev_.destroy_buffer(b);
  for (BufferId b : old_status_) dev_.destroy_buffer(b);
}

void GpuHtDecoder::reserve(BufferId &b, size_t &cap, size_t bytes) {
  bytes = std::max<size_t>(bytes, 16);
  if (bytes <= cap) return;
  if (b != UINT32_MAX) dev_.destroy_buffer(b);
  cap = bytes + bytes / 4;
  b   = dev_.create_buffer(cap, BufferKind::Storage);
}

void GpuHtDecoder::decode(const open_htj2k::subband_tile &t, const GpuTile &tile, uint16_t nc) {
  std::vector<Job> jobs;
  jobs.reserve(t.ht_blocks.size());
  // Groups g = 3 k + kind: the blocks of components 3 k .. 3 k + 2 (the kernel binds three
  // plane buffers; the pipeline has at most 3 components, checks may have more), by the
  // kernel that decodes them, the one with the least workgroup memory that can: 0 blocks
  // of at most 64 x 64 samples with the cleanup pass only, 1 other blocks of at most
  // 64 x 64 samples, 2 larger blocks.  A group is one dispatch, and the dispatches may
  // overlap (they write disjoint samples).  Jobs of group g: first[g] .. first[g + 1] - 1.
  auto kind = [](const open_htj2k::subband_ht_block &b) -> uint32_t {
    if (b.width > 64 || b.height > 64) return 2;
    return b.num_ht_passes > 1 ? 1u : 0u;
  };
  const uint32_t ng = 3u * ((nc + 2u) / 3u);
  std::vector<uint32_t> first(ng + 1u, 0);
  for (uint32_t g = 0; g < ng; ++g) {
    first[g] = static_cast<uint32_t>(jobs.size());
    for (const open_htj2k::subband_ht_block &b : t.ht_blocks) {
      if (b.component >= nc || b.component / 3u != g / 3u || kind(b) != g % 3u) continue;
      const PlaneDesc &d =
          b.resolution == 0 ? tile.ll(b.component, 0) : tile.band(b.component, b.resolution, b.orientation);
      const int32_t bx = static_cast<int32_t>(b.x0), by = static_cast<int32_t>(b.y0);
      if (bx < d.x0 || by < d.y0 || bx + b.width > d.x1 || by + b.height > d.y1)
        throw std::runtime_error("an HT code-block lies outside its subband");
      Job j{};
      j.data   = b.offset;
      j.Lcup   = b.Lcup;
      j.Scup   = b.Scup;
      j.Lref   = b.Lref;
      j.dst    = d.offset + static_cast<uint32_t>(by - d.y0) * d.stride + static_cast<uint32_t>(bx - d.x0);
      j.stride = d.stride;
      j.w      = b.width;
      j.h      = b.height;
      j.pLSB   = b.pLSB;
      j.passes = b.num_ht_passes;
      j.causal = b.causal;
      j.transformation = b.transformation;
      j.pLSB_dq        = 31u - b.M_b;
      j.scale          = b.scale;
      j.comp           = b.component % 3u;
      // The kernel's workgroup memory holds the line buffers and states of any code-block
      // the standard allows (at most 1024 samples wide, 4096 in all).
      const size_t QW = (b.width + 1u) / 2u, QH = (b.height + 1u) / 2u;
      if (QW + 8 > 520 || (2 * QW + 4) * (2 * QH + 2) > 8208)
        throw std::runtime_error("an HT code-block is larger than the standard allows");
      jobs.push_back(j);
      bytes_ += b.Lcup + b.Lref;
    }
  }
  first[ng] = static_cast<uint32_t>(jobs.size());
  if (jobs.empty()) return;
  if (jobs.size() > size_t{65535} * 65535) throw std::runtime_error("too many HT code-blocks in one tile");
  const size_t nbytes = (t.ht_data.size() + 3) & ~size_t{3};
  reserve(jobs_, jobs_cap_, jobs.size() * sizeof(Job));
  reserve(bytes_buf_, bytes_cap_, nbytes);
  // Each decode() keeps its status words until check(): calls since the last check()
  // follow one another in the buffer (binding offsets: multiples of 256 bytes), and a full
  // buffer is set aside for check() to read.
  const size_t sbytes = (jobs.size() * 4 + 255) & ~size_t{255};
  if (status_ == UINT32_MAX || status_used_ + sbytes > status_cap_) {
    if (status_ != UINT32_MAX) {
      if (status_used_ == 0) {
        dev_.destroy_buffer(status_);
      } else {
        old_status_.push_back(status_);
      }
    }
    status_cap_  = std::max<size_t>(std::max<size_t>(sbytes, 65536), status_cap_ * 2);
    status_      = dev_.create_buffer(status_cap_, BufferKind::Storage);
    status_used_ = 0;
  }
  const size_t sat = status_used_;
  status_used_ += sbytes;
  segments_.push_back({status_, sat, static_cast<uint32_t>(jobs.size())});
  dev_.write_buffer(jobs_, 0, jobs.data(), jobs.size() * sizeof(Job));
  std::vector<uint8_t> padded(t.ht_data);
  padded.resize(nbytes, 0);
  dev_.write_buffer(bytes_buf_, 0, padded.data(), padded.size());
  const uint32_t n = static_cast<uint32_t>(jobs.size());
  // A parameter slot per group (one dispatch each).
  if (ng > params_slots_) {
    if (params_ != UINT32_MAX) dev_.destroy_buffer(params_);
    params_slots_ = ng;
    params_       = dev_.create_buffer(dev_.uniform_alignment() * ng, BufferKind::Uniform);
  }
  // Component c's plane buffer; distinct stand-ins past the last (WebGPU refuses one
  // buffer in two writable bindings).
  auto plane = [&](uint32_t g, uint32_t k) {
    const uint32_t c = 3u * (g / 3u) + k;
    return c < nc ? tile.data(static_cast<uint16_t>(c)) : dummy_[k];
  };
  dev_.set_stage(GPU_STAGE_HT);
  dev_.set_overlap(true);
  // Larger and refined blocks first: they take longest.
  for (uint32_t i = 0; i < ng; ++i) {
    const uint32_t g  = 3u * (i / 3u) + (2u - i % 3u);
    const uint32_t cn = first[g + 1u] - first[g];
    if (cn == 0) continue;
    const uint32_t params[4] = {cn, first[g], 0, 0};
    const size_t at          = dev_.uniform_alignment() * g;
    dev_.write_buffer(params_, at, params, sizeof(params));
    dev_.dispatch(g % 3u == 0   ? pipe_cleanup_
                  : g % 3u == 1 ? pipe_small_
                                : pipe_,
                  {{0, params_, at, sizeof(params)},
                   {1, jobs_, 0, 0},
                   {2, bytes_buf_, 0, 0},
                   {3, tables_, 0, 0},
                   {4, plane(g, 0), 0, 0},
                   {5, plane(g, 1), 0, 0},
                   {6, plane(g, 2), 0, 0},
                   {7, status_, sat, sbytes}},
                  std::min<uint32_t>(cn, 65535), (cn + 65534) / 65535, 1);  // a workgroup per block
  }
  dev_.set_overlap(false);
  blocks_ += n;
}

void GpuHtDecoder::check() {
  if (segments_.empty()) return;
  uint32_t any = 0;
  for (const Segment &g : segments_) {
    std::vector<uint32_t> st(g.n);
    dev_.read_buffer(g.buf, g.offset, st.data(), st.size() * 4);
    for (uint32_t v : st) any |= v;
  }
  segments_.clear();
  for (BufferId b : old_status_) dev_.destroy_buffer(b);
  old_status_.clear();
  status_used_ = 0;
  if (any & 1u) throw std::runtime_error("a code-block's data is malformed.");
  if ((any & 2u) && !warned_) {
    std::fprintf(stderr,
                 "WARNING: HT cleanup pass: U_q exceeds the code-block precision — malformed input.\n");
    warned_ = true;
  }
}

}  // namespace gpu
}  // namespace gputex
