// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
//    modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
//    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
//    FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
//    DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
//    SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
//    CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "subband_extract.hpp"

#include <atomic>
#include <cstring>
#include <exception>
#include <memory>
#include <thread>
#include <vector>

#include "block_decoding.hpp"
#include "dec_CxtVLC_tables.hpp"
#include "ht_block_decoding.hpp"
#include "message_internal.hpp"
#include "utils.hpp"
#ifdef OPENHTJ2K_THREAD
  #include "ThreadPool.hpp"
#endif

namespace open_htj2k {

namespace {

// Scratch state of one code-block decode (the same buffers the strip decoder hands out).
// 32-byte aligned: the SIMD block decoders and dequantizers use aligned vector loads.
template <typename T>
struct aligned_buf {
  T *p                                        = nullptr;
  size_t n                                    = 0;
  aligned_buf()                               = default;
  aligned_buf(const aligned_buf &)            = delete;
  aligned_buf &operator=(const aligned_buf &) = delete;
  ~aligned_buf() {
    if (p != nullptr) aligned_mem_free(p);
  }
  T *get(size_t want) {
    if (want > n) {
      if (p != nullptr) aligned_mem_free(p);
      p = static_cast<T *>(aligned_mem_alloc(want * sizeof(T), 32));
      if (p == nullptr) open_htj2k::detail::fail("out of memory for code-block scratch.");
      n = want;
    }
    return p;
  }
};

struct block_scratch {
  aligned_buf<int32_t> samples;
  aligned_buf<uint8_t> states;
  aligned_buf<uint32_t> contexts;
};

struct block_job {
  j2k_codeblock *block;
  sprec_t *dst;  // the block's top-left sample in its subband plane
};

void decode_one(const block_job &job, uint8_t ROIshift, block_scratch &s) {
  j2k_codeblock *block         = job.block;
  const uint32_t QW            = round_up(block->size.x, 8U);
  const uint32_t QH            = round_up(block->size.y, 8U);
  const size_t ns              = static_cast<size_t>(QW) * QH;
  const size_t nst             = static_cast<size_t>(QW + 2) * (QH + 2);
  const size_t nctx            = static_cast<size_t>(QH / 4 + 2) * (QW + 2);
  block->sample_buf            = s.samples.get(ns);
  block->blksampl_stride       = QW;
  block->block_states          = s.states.get(nst);
  block->blkstate_stride       = QW + 2;
  block->block_contexts        = s.contexts.get(nctx);
  block->block_contexts_stride = QW + 2;
  block->band_buf              = job.dst;
  block->dequant_i32           = false;

  const bool is_ht = (block->Cmodes & HT) >> 6;
  if (!is_ht) {
    std::memset(block->sample_buf, 0, ns * sizeof(int32_t));
    std::memset(block->block_contexts, 0, nctx * sizeof(uint32_t));
    j2k_decode(block, ROIshift);
  } else {
    if (block->num_passes > 1) std::memset(block->block_states, 0, nst);
    if (!htj2k_decode(block, ROIshift)) {
      open_htj2k::detail::fail("a code-block's data is malformed.");
    }
  }
}

// Decodes the jobs, on the thread pool when there is one.
void decode_jobs(const std::vector<block_job> &jobs, uint8_t ROIshift) {
  if (jobs.empty()) return;
#ifdef OPENHTJ2K_THREAD
  ThreadPool *pool = ThreadPool::get();
  if (pool != nullptr && pool->num_threads() > 1 && jobs.size() > 1) {
    const size_t workers = std::min(jobs.size(), static_cast<size_t>(pool->num_threads()));
    std::atomic<size_t> next{0};
    std::atomic<int> pending{static_cast<int>(workers)};
    std::atomic<bool> failed{false};
    std::exception_ptr first_error;
    std::atomic<bool> error_taken{false};
    auto work = [&]() {
      block_scratch s;
      try {
        for (size_t i = next.fetch_add(1); i < jobs.size(); i = next.fetch_add(1)) {
          if (failed.load(std::memory_order_relaxed)) break;
          decode_one(jobs[i], ROIshift, s);
        }
      } catch (...) {
        failed.store(true);
        if (!error_taken.exchange(true)) first_error = std::current_exception();
      }
      pending.fetch_sub(1, std::memory_order_release);
    };
    // The pool's tasks hold a small capture: hand them a pointer to the worker.
    auto *work_ptr = &work;
    for (size_t w = 1; w < workers; ++w) pool->push([work_ptr]() { (*work_ptr)(); });
    work();
    while (pending.load(std::memory_order_acquire) > 0) {
      if (!pool->try_run_one()) std::this_thread::yield();
    }
    if (first_error) std::rethrow_exception(first_error);
    return;
  }
#endif
  block_scratch s;
  for (const block_job &job : jobs) decode_one(job, ROIshift, s);
}

// The segment checks and lengths of the library's HT decoder (htj2k_dec_setup in
// ht_block_decoding.cpp), without its warnings: a block that fails them is left to the
// library, which reports it.  False also for a block with only placeholder passes.
bool ht_defer_setup(j2k_codeblock *block, subband_ht_block &out) {
  uint8_t P0 = 0;
  if (block->num_passes > 3) {
    for (uint32_t i = 0; i < block->pass_length_count; i++) {
      if (block->pass_length[i] != 0) break;
      P0++;
    }
    P0 /= 3;
  } else if (block->length == 0 && block->num_passes != 0) {
    P0 = 1;
  }
  const uint32_t empty_passes = 3U * P0;
  if (block->num_passes <= empty_passes) return false;
  const uint32_t num_ht_passes = block->num_passes - empty_passes;

  uint32_t segs[4];
  uint32_t num_segments = 0;
  for (uint32_t i = 0; i < block->pass_length_count; i++) {
    if (block->pass_length[i] != 0) {
      if (num_segments >= 4) return false;
      segs[num_segments++] = i;
    }
  }
  if (num_segments == 0) return false;
  const uint32_t Lcup = block->pass_length[segs[0]];
  if (Lcup < 2 || Lcup > block->length) return false;
  uint32_t Lref = 0;
  for (uint32_t i = 1; i < num_segments; i++) Lref += block->pass_length[segs[i]];
  if (Lref > block->length - Lcup) return false;
  // htj2k_dec_setup reads the refinement segment only when there is one (Dref != nullptr).
  if (!(block->num_passes > 1 && num_segments > 1)) Lref = 0;
  const uint32_t S_blk = P0 + block->num_ZBP;
  if (S_blk >= 30) return false;
  const uint8_t *Dcup = block->get_compressed_data();
  const uint32_t Scup = (static_cast<uint32_t>(Dcup[Lcup - 1]) << 4) + (Dcup[Lcup - 2] & 0x0FU);
  if (Scup < 2 || Scup > Lcup || Scup > 4079) return false;
  const uint8_t M_b = block->get_Mb();
  if (M_b > 31) return false;

  out.width          = static_cast<uint16_t>(block->size.x);
  out.height         = static_cast<uint16_t>(block->size.y);
  out.num_ht_passes  = static_cast<uint8_t>(num_ht_passes > 3 ? 3 : num_ht_passes);
  out.pLSB           = static_cast<uint8_t>(30 - S_blk);
  out.causal         = (block->Cmodes & CAUSAL) ? 1 : 0;
  out.transformation = block->transformation;
  out.M_b            = M_b;
  // The scale of j2k_codeblock::dequantize, computed the same way.
  float fscale = block->stepsize;
  fscale *= static_cast<float>(1 << FRACBITS);
  if (M_b <= 31) {
    fscale /= (static_cast<float>(1 << (31 - M_b)));
  } else {
    fscale *= (static_cast<float>(1 << (M_b - 31)));
  }
  out.scale = fscale;
  out.Lcup  = Lcup;
  out.Scup  = Scup;
  out.Lref  = Lref;
  return true;
}

}  // namespace

subband_ht_tables subband_ht_vlc_tables() {
  return subband_ht_tables{dec_CxtVLC_table0_fast_16, dec_CxtVLC_table1_fast_16, uvlc_dec_0, uvlc_dec_1};
}

void decode_tile_subbands(j2k_tile &tile, j2k_main_header &hdr, uint16_t tile_idx, uint8_t reduce_NL,
                          const std::function<bool(const subband_codeblock_info &)> &filter,
                          const std::function<void(const subband_tile &)> &sink,
                          const subband_options &options) {
  if (!tile.has_samples(reduce_NL)) return;
  const uint16_t NC = tile.get_num_components();

  subband_tile out;
  out.tile = tile_idx;
  out.mct  = tile.uses_MCT() ? 1 : 0;
  out.components.resize(NC);

  // Owns the planes until the sink returns.  32-byte aligned, as the decoder's own
  // subband buffers: the SIMD dequantizers store whole aligned vectors.
  struct aligned_free {
    void operator()(float *p) const { aligned_mem_free(p); }
  };
  std::vector<std::unique_ptr<float, aligned_free>> storage;
  std::vector<block_job> jobs;

  for (uint16_t c = 0; c < NC; ++c) {
    j2k_tile_component *tc = tile.get_tile_component(c);
    const uint8_t NL       = tc->get_dwt_levels();
    if (reduce_NL > NL) open_htj2k::detail::fail("reduce_NL exceeds the decomposition levels.");
    const uint8_t nl = static_cast<uint8_t>(NL - reduce_NL);

    subband_tile_component &stc = out.components[c];
    stc.component               = c;
    stc.num_levels              = nl;
    stc.transformation          = tc->get_transformation();
    stc.bitdepth                = tc->bitdepth;
    stc.is_signed               = hdr.SIZ->is_signed(c);
    if (stc.transformation > 1) {
      open_htj2k::detail::fail("subband access supports the 9/7 and 5/3 transforms only (no ATK).");
    }
    {
      element_siz siz, Osiz, Rsiz;
      hdr.SIZ->get_image_size(siz);
      hdr.SIZ->get_image_origin(Osiz);
      hdr.SIZ->get_subsampling_factor(Rsiz, c);
      auto at_res = [&](uint32_t v, uint32_t r) {
        return static_cast<uint32_t>(ceil_div_pow2(ceil_int(v, r), reduce_NL));
      };
      stc.image_x0 = at_res(Osiz.x, Rsiz.x);
      stc.image_y0 = at_res(Osiz.y, Rsiz.y);
      stc.image_x1 = at_res(siz.x, Rsiz.x);
      stc.image_y1 = at_res(siz.y, Rsiz.y);
    }
    const uint8_t ROIshift = tc->get_ROIshift();

    for (uint8_t r = 0; r <= nl; ++r) {
      j2k_resolution *res = tc->access_resolution(r);
      stc.res_x0.push_back(res->get_pos0().x);
      stc.res_y0.push_back(res->get_pos0().y);
      stc.res_x1.push_back(res->get_pos1().x);
      stc.res_y1.push_back(res->get_pos1().y);
      if (r > 0 && (res->transform_direction != DWT_BIDIR || res->num_bands != 3)) {
        open_htj2k::detail::fail("subband access supports the standard (bidirectional) DWT only (no DFS).");
      }
      for (uint8_t b = 0; b < res->num_bands; ++b) {
        j2k_subband *sb = res->access_subband(b);
        subband_plane pl{};
        pl.resolution  = r;
        pl.orientation = sb->orientation;
        pl.x0          = sb->get_pos0().x;
        pl.y0          = sb->get_pos0().y;
        pl.x1          = sb->get_pos1().x;
        pl.y1          = sb->get_pos1().y;
        pl.stride      = sb->stride;
        // The block decoders store whole groups of rows and columns (code-block sizes
        // rounded up to 8), so the plane gets that much slack below and to the right.
        const size_t n = static_cast<size_t>(pl.stride) * (round_up(pl.y1 - pl.y0, 8U) + 8U) + 64U;
        float *data    = nullptr;
        auto allocate  = [&]() {
          data = static_cast<float *>(aligned_mem_alloc(n * sizeof(float), 32));
          if (data == nullptr) open_htj2k::detail::fail("out of memory for a subband plane.");
          std::memset(data, 0, n * sizeof(float));
          storage.emplace_back(data);
        };
        // Without skip_unused_planes every plane exists; with it, a plane is made when the
        // first code-block to decode into it turns up.
        if (!options.skip_unused_planes) allocate();
        const size_t plane_index = stc.planes.size();
        pl.data                  = data;
        stc.planes.push_back(pl);

        // Code-blocks of this subband, in every precinct.
        const uint32_t np = res->npw * res->nph;
        for (uint32_t p = 0; p < np; ++p) {
          j2k_precinct *cp          = res->access_precinct(p);
          j2k_precinct_subband *cpb = cp->access_pband(b);
          if (!cpb->is_built()) continue;
          const uint32_t ncb = cpb->num_codeblock_x * cpb->num_codeblock_y;
          for (uint32_t i = 0; i < ncb; ++i) {
            j2k_codeblock *block = cpb->access_codeblock(i);
            if (block->num_passes == 0 || block->get_compressed_data() == nullptr) continue;
            if (filter) {
              subband_codeblock_info info{};
              info.tile        = tile_idx;
              info.component   = c;
              info.resolution  = r;
              info.orientation = sb->orientation;
              info.x0          = block->get_pos0().x;
              info.y0          = block->get_pos0().y;
              info.x1          = block->get_pos1().x;
              info.y1          = block->get_pos1().y;
              info.num_passes  = block->num_passes;
              info.length      = block->length;
              if (!filter(info)) continue;
            }
            if (block->band_stride != pl.stride) {
              open_htj2k::detail::fail("code-block stride %u differs from its subband plane's %u",
                                       block->band_stride, pl.stride);
            }
            const size_t off = static_cast<size_t>(block->get_pos0().y - pl.y0) * pl.stride
                               + (block->get_pos0().x - pl.x0);
            if (options.defer_ht && ROIshift == 0 && (block->Cmodes & HT)) {
              subband_ht_block hb{};
              if (ht_defer_setup(block, hb)) {
                hb.component    = c;
                hb.resolution   = r;
                hb.orientation  = sb->orientation;
                hb.x0           = block->get_pos0().x;
                hb.y0           = block->get_pos0().y;
                const size_t at = out.ht_data.size();
                if (at + hb.Lcup + hb.Lref > UINT32_MAX) {
                  open_htj2k::detail::fail("deferred HT code-block data exceeds 4 GiB in one tile.");
                }
                hb.offset          = static_cast<uint32_t>(at);
                const uint8_t *src = block->get_compressed_data();
                out.ht_data.insert(out.ht_data.end(), src, src + hb.Lcup + hb.Lref);
                out.ht_blocks.push_back(hb);
                if (!options.also_decode) continue;
              }
            }
            if (data == nullptr) {
              allocate();
              stc.planes[plane_index].data = data;
            }
            jobs.push_back({block, data + off});
          }
        }
      }
    }
    decode_jobs(jobs, ROIshift);
    jobs.clear();
  }
  if (!out.ht_blocks.empty()) out.ht_data.resize(out.ht_data.size() + 8, 0);
  sink(out);
}

}  // namespace open_htj2k
