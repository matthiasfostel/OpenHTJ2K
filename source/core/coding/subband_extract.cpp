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

#include <algorithm>
#include <atomic>
#include <cmath>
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
  sprec_t *dst;   // the block's top-left sample in its float subband plane, or
  int16_t *idst;  // ... in its 16-bit plane (subband_options::int16_planes)
  size_t off;     // of that sample in the plane
  uint32_t plane;
};

// Hands the block the scratch buffers; the sizes in samples, states and contexts.
void setup_scratch(j2k_codeblock *block, block_scratch &s, size_t &ns, size_t &nst, size_t &nctx) {
  const uint32_t QW            = round_up(block->size.x, 8U);
  const uint32_t QH            = round_up(block->size.y, 8U);
  ns                           = static_cast<size_t>(QW) * QH;
  nst                          = static_cast<size_t>(QW + 2) * (QH + 2);
  nctx                         = static_cast<size_t>(QH / 4 + 2) * (QW + 2);
  block->sample_buf            = s.samples.get(ns);
  block->blksampl_stride       = QW;
  block->block_states          = s.states.get(nst);
  block->blkstate_stride       = QW + 2;
  block->block_contexts        = s.contexts.get(nctx);
  block->block_contexts_stride = QW + 2;
  block->dequant_i32           = false;
}

void decode_float(j2k_codeblock *block, sprec_t *dst, uint8_t ROIshift, block_scratch &s) {
  size_t ns, nst, nctx;
  setup_scratch(block, s, ns, nst, nctx);
  block->band_buf  = dst;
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

// The block's quantization indices into its 16-bit plane (no ROI shift), as integers i
// with float(i) * scale equal to the library's float sample (j2k_dequant), scale being
// 1 for the 5/3 transform and fscale_direct * 2^(30 - M_b) for the 9/7: that sample is
// float(mag) * fscale_direct with the magnitude mag = |i| << (30 - M_b) of at most 15
// bits, exact in a float either way.  False if a sample does not fit that form.
bool decode_int16(j2k_codeblock *block, int16_t *dst, block_scratch &s) {
  size_t ns, nst, nctx;
  setup_scratch(block, s, ns, nst, nctx);
  // An empty HT block leaves the samples as they are.
  std::memset(block->sample_buf, 0, ns * sizeof(int32_t));
  const bool is_ht = (block->Cmodes & HT) >> 6;
  if (!is_ht) {
    std::memset(block->block_contexts, 0, nctx * sizeof(uint32_t));
    j2k_decode_indices(block, 0);
  } else {
    if (block->num_passes > 1) std::memset(block->block_states, 0, nst);
    if (!htj2k_decode_indices(block)) {
      open_htj2k::detail::fail("a code-block's data is malformed.");
    }
  }
  const int32_t M_b     = block->get_Mb();
  const uint32_t w      = block->size.x;
  const uint32_t h      = block->size.y;
  const uint32_t stride = block->band_stride;
  if (block->transformation == 1) {
    // j2k_dequant_rev_scalar: ((mag >> pLSB) ^ smask) - smask; |.| < 2^M_b.
    if (M_b > 15) return false;
    const int32_t pLSB = 31 - M_b;
    for (uint32_t y = 0; y < h; ++y) {
      const int32_t *src = block->sample_buf + static_cast<size_t>(y) * block->blksampl_stride;
      int16_t *out       = dst + static_cast<size_t>(y) * stride;
      for (uint32_t x = 0; x < w; ++x) {
        const int32_t smask = src[x] >> 31;
        const int32_t mag   = src[x] & INT32_MAX;
        out[x]              = static_cast<int16_t>(((mag >> pLSB) ^ smask) - smask);
      }
    }
    return true;
  }
  // The mid-point marker is at bit 30 - M_b or above: the index and it fit M_b + 1 bits.
  if (M_b > 14) return false;
  const int32_t sh   = 30 - M_b;
  const uint32_t low = (1U << sh) - 1U;
  uint32_t lost      = 0;  // bits below 30 - M_b, or a sign without a magnitude
  for (uint32_t y = 0; y < h; ++y) {
    const int32_t *src = block->sample_buf + static_cast<size_t>(y) * block->blksampl_stride;
    int16_t *out       = dst + static_cast<size_t>(y) * stride;
    for (uint32_t x = 0; x < w; ++x) {
      const uint32_t mag = static_cast<uint32_t>(src[x]) & 0x7FFFFFFFU;
      const int32_t q    = static_cast<int32_t>(mag >> sh);
      const bool neg     = src[x] < 0;
      lost |= (mag & low) | static_cast<uint32_t>(neg && q == 0);
      out[x] = static_cast<int16_t>(neg ? -q : q);
    }
  }
  return lost == 0;
}

void decode_one(const block_job &job, uint8_t ROIshift, block_scratch &s, std::atomic<bool> *bad) {
  if (job.idst != nullptr) {
    if (!decode_int16(job.block, job.idst, s)) bad[job.plane].store(true, std::memory_order_relaxed);
  } else {
    decode_float(job.block, job.dst, ROIshift, s);
  }
}

// Decodes the jobs, on the thread pool when there is one.
void decode_jobs(const std::vector<block_job> &jobs, uint8_t ROIshift, std::atomic<bool> *bad) {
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
          decode_one(jobs[i], ROIshift, s, bad);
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
  for (const block_job &job : jobs) decode_one(job, ROIshift, s, bad);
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
    void operator()(void *p) const { aligned_mem_free(p); }
  };
  std::vector<std::unique_ptr<void, aligned_free>> storage;
  auto alloc_zeros = [&](size_t bytes) -> void * {
    void *p = aligned_mem_alloc(bytes, 32);
    if (p == nullptr) open_htj2k::detail::fail("out of memory for a subband plane.");
    std::memset(p, 0, bytes);
    storage.emplace_back(p);
    return p;
  };
  // A float plane: the block decoders store whole groups of rows and columns (code-block
  // sizes rounded up to 8), so it gets that much slack below and to the right.
  auto float_plane = [&](const subband_plane &pl) {
    const size_t n = static_cast<size_t>(pl.stride) * (round_up(pl.y1 - pl.y0, 8U) + 8U) + 64U;
    return static_cast<float *>(alloc_zeros(n * sizeof(float)));
  };
  // Every plane of the tile, numbered across the components (the 16-bit fallbacks and
  // the strips keep per-plane state).
  struct plane_ref {
    uint16_t c;
    uint32_t pi;
    bool use16;
    bool strip;
  };
  std::vector<plane_ref> prefs;
  // The code-blocks to decode and the HT blocks to hand over, each with its step: 0 for
  // the planes outside the strips, 1 + its strip otherwise (see subband_options).
  struct step_job {
    block_job job;
    uint8_t ROIshift;
    uint32_t gplane;
    uint32_t step;
    uint32_t y0;
  };
  struct step_defer {
    subband_ht_block hb;
    const uint8_t *src;
    uint32_t gplane;
    uint32_t step;
  };
  std::vector<step_job> jobs;
  std::vector<step_defer> defers;
  const bool strips  = options.strip_rows > 0;
  uint32_t num_steps = 1;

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
      // A subband row of resolution r spans 2^(nl - r + 1) rows of resolution nl (the LL
      // band of resolution 0: 2^nl).
      const uint32_t row_shift = static_cast<uint32_t>(nl - r) + (r > 0 ? 1U : 0U);
      const bool strip_res     = strips && (!options.strip_plane || options.strip_plane(c, r));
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
        pl.y_done      = pl.y1;
        // 16-bit planes: see decode_int16.
        const bool use16 = options.int16_planes && ROIshift == 0
                           && (stc.transformation == 1 ? sb->M_b <= 15 : sb->M_b <= 14);
        float *data    = nullptr;
        int16_t *idata = nullptr;
        // Without skip_unused_planes or int16_planes every plane exists; with them, a plane
        // is made when the first code-block to decode into it turns up.
        if (!options.skip_unused_planes && !use16) data = float_plane(pl);
        const size_t plane_index = stc.planes.size();
        const auto gplane        = static_cast<uint32_t>(prefs.size());
        pl.data                  = data;
        stc.planes.push_back(pl);
        prefs.push_back({c, static_cast<uint32_t>(plane_index), use16, strip_res});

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
            const uint32_t by0 = block->get_pos0().y;
            const size_t off = static_cast<size_t>(by0 - pl.y0) * pl.stride + (block->get_pos0().x - pl.x0);
            uint32_t step    = 0;
            if (strip_res) {
              const uint64_t row = static_cast<uint64_t>(by0 - pl.y0) << row_shift;
              step               = 1 + static_cast<uint32_t>(row / options.strip_rows);
              num_steps          = std::max(num_steps, step + 1);
            }
            if (options.defer_ht && ROIshift == 0 && (block->Cmodes & HT)) {
              subband_ht_block hb{};
              if (ht_defer_setup(block, hb)) {
                hb.component   = c;
                hb.resolution  = r;
                hb.orientation = sb->orientation;
                hb.x0          = block->get_pos0().x;
                hb.y0          = by0;
                defers.push_back({hb, block->get_compressed_data(), gplane, step});
                if (!options.also_decode) continue;
              }
            }
            subband_plane &spl = stc.planes[plane_index];
            if (use16) {
              if (idata == nullptr) {
                idata = static_cast<int16_t *>(
                    alloc_zeros(static_cast<size_t>(pl.stride) * (pl.y1 - pl.y0) * sizeof(int16_t)));
                spl.idata = idata;
                // j2k_dequant's fscale_direct, times 2^(30 - M_b) for the index units.
                if (stc.transformation == 1) {
                  spl.iscale = 1.0f;
                } else {
                  float fscale = block->stepsize;
                  fscale *= static_cast<float>(1 << FRACBITS);
                  fscale /= (static_cast<float>(1 << (31 - sb->M_b)));
                  spl.iscale = std::ldexp(fscale, 30 - sb->M_b);
                }
              }
              jobs.push_back({{block, nullptr, idata + off, off, static_cast<uint32_t>(plane_index)},
                              ROIshift,
                              gplane,
                              step,
                              by0});
              continue;
            }
            if (data == nullptr) {
              data     = float_plane(pl);
              spl.data = data;
            }
            jobs.push_back({{block, data + off, nullptr, off, static_cast<uint32_t>(plane_index)},
                            ROIshift,
                            gplane,
                            step,
                            by0});
          }
        }
      }
    }
  }

  // The first row of every plane that a later step still writes: rows_from[step][gplane].
  const size_t NP = prefs.size();
  std::vector<uint32_t> first_row(num_steps * NP, UINT32_MAX);
  for (const step_job &j : jobs) {
    uint32_t &v = first_row[j.step * NP + j.gplane];
    v           = std::min(v, j.y0);
  }
  for (const step_defer &d : defers) {
    uint32_t &v = first_row[d.step * NP + d.gplane];
    v           = std::min(v, d.hb.y0);
  }
  std::unique_ptr<std::atomic<bool>[]> bad(new std::atomic<bool>[NP]);
  for (size_t i = 0; i < NP; ++i) bad[i].store(false);
  std::vector<uint8_t> was_bad(NP, 0);

  std::vector<block_job> todo;
  for (uint32_t s = 0; s < num_steps; ++s) {
    const bool last = s + 1 == num_steps;
    // Decode the step's blocks, plane by plane in the order of the components (the
    // ROI shift belongs to the component).
    bool any = false;
    for (uint16_t c = 0; c < NC; ++c) {
      todo.clear();
      uint8_t roi = 0;
      for (const step_job &j : jobs)
        if (j.step == s && prefs[j.gplane].c == c) {
          todo.push_back(j.job);
          roi = j.ROIshift;
        }
      if (todo.empty()) continue;
      any = true;
      // decode_jobs flags planes by their index within the component.
      std::atomic<bool> *cbad = bad.get();
      size_t base             = 0;
      while (prefs[base].c != c) ++base;
      decode_jobs(todo, roi, cbad + base);
      // A 16-bit plane with a sample that does not fit: every block decoded into it so
      // far, again, into floats (the rows handed over already hold the same values).
      todo.clear();
      for (size_t i = base; i < NP && prefs[i].c == c; ++i) {
        if (!bad[i].load() || was_bad[i]) continue;
        was_bad[i]         = 1;
        subband_plane &spl = out.components[c].planes[prefs[i].pi];
        float *data        = float_plane(spl);
        spl.data           = data;
        spl.idata          = nullptr;
        for (step_job &j : jobs) {
          if (j.gplane != i) continue;
          j.job.dst  = data + j.job.off;
          j.job.idst = nullptr;
          if (j.step <= s) todo.push_back(j.job);
        }
      }
      decode_jobs(todo, roi, cbad + base);
    }
    // The step's HT blocks.
    out.ht_blocks.clear();
    out.ht_data.clear();
    for (const step_defer &d : defers) {
      if (d.step != s) continue;
      subband_ht_block hb = d.hb;
      const size_t at     = out.ht_data.size();
      if (at + hb.Lcup + hb.Lref > UINT32_MAX) {
        open_htj2k::detail::fail("deferred HT code-block data exceeds 4 GiB in one tile.");
      }
      hb.offset = static_cast<uint32_t>(at);
      out.ht_data.insert(out.ht_data.end(), d.src, d.src + hb.Lcup + hb.Lref);
      out.ht_blocks.push_back(hb);
    }
    if (!out.ht_blocks.empty()) {
      out.ht_data.resize(out.ht_data.size() + 8, 0);
      any = true;
    }
    if (!any && !last) continue;
    // Rows final after this step: up to the first row a later step writes.
    for (size_t i = 0; i < NP; ++i) {
      subband_plane &spl = out.components[prefs[i].c].planes[prefs[i].pi];
      uint32_t y         = spl.y1;
      for (uint32_t t = s + 1; t < num_steps; ++t) y = std::min(y, first_row[t * NP + i]);
      spl.y_done = std::max(spl.y0, std::min(y, spl.y1));
    }
    out.step = s;
    out.last = last;
    sink(out);
  }
}

}  // namespace open_htj2k
