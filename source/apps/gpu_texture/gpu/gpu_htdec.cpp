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

namespace {
constexpr uint32_t kGroup = 64;  // numthreads of ht_decode
}  // namespace

GpuHtDecoder::GpuHtDecoder(Device &dev) : dev_(dev) {
  pipe_ = dev_.create_pipeline(
      kernel_ht_decode(),
      {BindingKind::Uniform, BindingKind::StorageRead, BindingKind::StorageRead, BindingKind::StorageRead,
       BindingKind::StorageReadWrite, BindingKind::StorageReadWrite, BindingKind::StorageReadWrite});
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
  for (BufferId b : {params_, tables_, jobs_, bytes_buf_, scratch_, status_})
    if (b != UINT32_MAX) dev_.destroy_buffer(b);
}

void GpuHtDecoder::reserve(BufferId &b, size_t &cap, size_t bytes) {
  bytes = std::max<size_t>(bytes, 16);
  if (bytes <= cap) return;
  if (b != UINT32_MAX) dev_.destroy_buffer(b);
  cap = bytes + bytes / 4;
  b   = dev_.create_buffer(cap, BufferKind::Storage);
}

void GpuHtDecoder::decode(const open_htj2k::subband_tile &t, const GpuTile &tile, uint16_t nc) {
  if (pending_ != 0) throw std::runtime_error("GpuHtDecoder::check() was not called");
  std::vector<Job> jobs;
  jobs.reserve(t.ht_blocks.size());
  std::vector<uint32_t> first(nc + 1u, 0);  // jobs of component c: first[c] .. first[c + 1] - 1
  size_t scratch_words = 0;
  for (uint16_t c = 0; c < nc; ++c) {
    first[c] = static_cast<uint32_t>(jobs.size());
    for (const open_htj2k::subband_ht_block &b : t.ht_blocks) {
      if (b.component != c) continue;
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
      // Scratch (ht_decode.slang): 3 rows of QW + 8 words, and the refinement states.
      const size_t QW = (b.width + 1u) / 2u, QH = (b.height + 1u) / 2u;
      size_t words = 3 * (QW + 8);
      if (b.num_ht_passes > 1) words += ((2 * QW + 4) * (2 * QH + 2) + 3) / 4;
      if (scratch_words > UINT32_MAX - words) throw std::runtime_error("HT decoder scratch exceeds 16 GiB");
      j.scratch = static_cast<uint32_t>(scratch_words);
      scratch_words += words;
      jobs.push_back(j);
      bytes_ += b.Lcup + b.Lref;
    }
  }
  first[nc] = static_cast<uint32_t>(jobs.size());
  if (jobs.empty()) return;
  if (jobs.size() > size_t{kGroup} * 65535) throw std::runtime_error("too many HT code-blocks in one tile");
  const size_t nbytes = (t.ht_data.size() + 3) & ~size_t{3};
  reserve(jobs_, jobs_cap_, jobs.size() * sizeof(Job));
  reserve(bytes_buf_, bytes_cap_, nbytes);
  reserve(scratch_, scratch_cap_, scratch_words * 4);
  reserve(status_, status_cap_, jobs.size() * 4);
  dev_.write_buffer(jobs_, 0, jobs.data(), jobs.size() * sizeof(Job));
  std::vector<uint8_t> padded(t.ht_data);
  padded.resize(nbytes, 0);
  dev_.write_buffer(bytes_buf_, 0, padded.data(), padded.size());
  const uint32_t n = static_cast<uint32_t>(jobs.size());
  // A parameter slot per component (one dispatch each).
  if (nc > params_slots_) {
    if (params_ != UINT32_MAX) dev_.destroy_buffer(params_);
    params_slots_ = nc;
    params_       = dev_.create_buffer(dev_.uniform_alignment() * nc, BufferKind::Uniform);
  }
  for (uint16_t c = 0; c < nc; ++c) {
    const uint32_t cn = first[c + 1u] - first[c];
    if (cn == 0) continue;
    const uint32_t params[4] = {cn, first[c], 0, 0};
    const size_t at          = dev_.uniform_alignment() * c;
    dev_.write_buffer(params_, at, params, sizeof(params));
    dev_.set_stage(GPU_STAGE_HT);
    dev_.dispatch(pipe_,
                  {{0, params_, at, sizeof(params)},
                   {1, jobs_, 0, 0},
                   {2, bytes_buf_, 0, 0},
                   {3, tables_, 0, 0},
                   {4, tile.data(c), 0, 0},
                   {5, scratch_, 0, 0},
                   {6, status_, 0, 0}},
                  (cn + kGroup - 1) / kGroup, 1, 1);
  }
  pending_ = n;
  blocks_ += n;
}

void GpuHtDecoder::check() {
  if (pending_ == 0) return;
  std::vector<uint32_t> st(pending_);
  dev_.read_buffer(status_, 0, st.data(), st.size() * 4);
  pending_     = 0;
  uint32_t any = 0;
  for (uint32_t s : st) any |= s;
  if (any & 1u) throw std::runtime_error("a code-block's data is malformed.");
  if ((any & 2u) && !warned_) {
    std::fprintf(stderr,
                 "WARNING: HT cleanup pass: U_q exceeds the code-block precision — malformed input.\n");
    warned_ = true;
  }
}

}  // namespace gpu
}  // namespace gputex
