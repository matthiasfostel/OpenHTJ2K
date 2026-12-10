// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).

#include "gpu_fused.hpp"

#include "../cpu_topology.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <thread>

#include "decoder.hpp"
#include "gputex_kernels.hpp"

namespace gputex {
namespace gpu {

// Mirrors of the shader's structures (std140).
struct CompParams {
  PlaneDesc llsrc;
  PlaneDesc b1[3];
  PlaneDesc b0[3];
  float unit, dc8, g1;
  uint32_t luma_like;
  float u8, gl0, gl1;
  uint32_t pad0;
  PlaneDesc b2[3];
  PlaneDesc llk1;
};
struct FusedParams {
  CompParams comp[4];  // colour, then alpha
  int32_t U0, U1, V0, V1;
  int32_t R1u0, R1u1, R1v0, R1v1;
  int32_t ox0, oy0, ox1, oy1;
  uint32_t w0, h0, w1, h1;
  uint32_t nc, ycc, transformation, gy0;  // gy0: the dispatch's first row of regions
  uint32_t out0, out1, pix1, pad2;
  uint32_t flags, bw0, bw1, refine;
  uint32_t blk0, blk1, pitch0, pitch1;
  float flat_thr, planar_energy;
  uint32_t nl, alpha;  // alpha: its component, ~0u: none
};
static_assert(sizeof(CompParams) == 12 * 32, "CompParams layout");
static_assert(sizeof(FusedParams) == 4 * sizeof(CompParams) + 144, "FusedParams layout");

namespace {

struct CoarseParams {
  PlaneDesc ll[4];  // colour, then alpha
  float scale[4], dc[4], u8[4];
  int32_t x0, y0, x1, y1;
  int32_t ox, oy;
  uint32_t nc, ycc;
  uint32_t transformation, flags, refine, alpha;  // alpha: its component, ~0u: none
  uint32_t src_off, src_w, src_h, pad1;
  uint32_t dst_off, dst_w, dst_h, pad2;
  uint32_t blk_off, bw, bh, hint2;  // hint2: where mip 2's hints start in the hint buffer, ~0u: none
  float planar_energy, flat_thr, pad5, pad6;
  // encode: the coarse mips of one dispatch, by workgroup z: {source image offset,
  // width | height << 16, block word offset, blocks per row | per column << 16}.
  uint32_t mips[16][4];
};
static_assert(sizeof(CoarseParams) == 544, "CoarseParams layout");

// coarse_hints (shaders/coarse_hints.slang).
struct HintComp {
  PlaneDesc f[3], g[3], L;
  float unit, gl;
  uint32_t luma_like, pad;
};
struct HintParams {
  HintComp comp[3];
  int32_t u0, u1, v0, v1;
  int32_t ox, oy;
  uint32_t bx0, by0;
  uint32_t nbx, nby, bw2, nc;
  uint32_t base, pad0, pad1, pad2;
};
static_assert(sizeof(HintParams) == 784, "HintParams layout");
constexpr size_t kHintSlots = 32;

constexpr int32_t kRegion     = 32;
constexpr size_t kFusedSlots  = 64;   // fused parameter slots per tile (dispatches of region rows)
constexpr size_t kCoarseSlots = 160;  // parameter slots: per tile, or for finish()

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

}  // namespace

FusedPass::FusedPass(Device &dev, const Options &opt) : dev_(dev), opt_(opt), tile_(dev) {
  // Parameters, the tile's three component buffers, the output, the blocks.
  const std::vector<BindingKind> fl = {BindingKind::Uniform,          BindingKind::StorageRead,
                                       BindingKind::StorageRead,      BindingKind::StorageRead,
                                       BindingKind::StorageReadWrite, BindingKind::StorageReadWrite};
  // ... and the pixels between the two fused kernels.
  // ... and the alpha component's buffer (binding 8): 8 storage buffers, WebGPU's baseline.
  const std::vector<BindingKind> fl7 = {BindingKind::Uniform,          BindingKind::StorageRead,
                                        BindingKind::StorageRead,      BindingKind::StorageRead,
                                        BindingKind::StorageReadWrite, BindingKind::StorageReadWrite,
                                        BindingKind::StorageReadWrite, BindingKind::StorageReadWrite,
                                        BindingKind::StorageRead};
  fused_                             = dev_.create_pipeline(kernel_fused_region(), fl7);
  fenc_                              = dev_.create_pipeline(opt_.format == TexFormat::ETC2        ? kernel_fused_encode_etc2()
                                                            : opt_.format == TexFormat::BC3       ? kernel_fused_encode_bc3()
                                                            : opt_.format == TexFormat::ETC2_RGBA ? kernel_fused_encode_etc2a()
                                                                                                   : kernel_fused_encode_bc1(),
                                                            fl7);
  params_ = dev_.create_buffer(fused_slot() * kFusedSlots, BufferKind::Uniform);
  fp_.reset(new FusedParams());
  // The coarse kernels: ... and the mip 2 hints (coarse_encode reads them).
  const std::vector<BindingKind> cl = {BindingKind::Uniform,          BindingKind::StorageRead,
                                       BindingKind::StorageRead,      BindingKind::StorageRead,
                                       BindingKind::StorageReadWrite, BindingKind::StorageReadWrite,
                                       BindingKind::StorageReadWrite, BindingKind::StorageRead};
  gather_                            = dev_.create_pipeline(kernel_coarse_gather(), cl);
  downsample_                        = dev_.create_pipeline(kernel_coarse_downsample(), cl);
  encode_ = dev_.create_pipeline(opt_.format == TexFormat::ETC2        ? kernel_coarse_encode_etc2()
                                 : opt_.format == TexFormat::BC3       ? kernel_coarse_encode_bc3()
                                 : opt_.format == TexFormat::ETC2_RGBA ? kernel_coarse_encode_etc2a()
                                                                        : kernel_coarse_encode_bc1(),
                                 cl);
  cparams_ = dev_.create_buffer(coarse_slot_size() * kCoarseSlots, BufferKind::Uniform);
  hints2_  = dev_.create_pipeline(kernel_coarse_hints(),
                                  {BindingKind::Uniform, BindingKind::StorageRead, BindingKind::StorageRead,
                                   BindingKind::StorageRead, BindingKind::StorageReadWrite});
  const size_t a = dev_.uniform_alignment();
  hparams_       = dev_.create_buffer((sizeof(HintParams) + a - 1) / a * a * kHintSlots, BufferKind::Uniform);
}

FusedPass::~FusedPass() {
  if (params_ != UINT32_MAX) dev_.destroy_buffer(params_);
  if (out_ != UINT32_MAX) dev_.destroy_buffer(out_);
  if (blocks_ != UINT32_MAX) dev_.destroy_buffer(blocks_);
  if (images_ != UINT32_MAX) dev_.destroy_buffer(images_);
  if (pix_ != UINT32_MAX) dev_.destroy_buffer(pix_);
  if (hint_ != UINT32_MAX) dev_.destroy_buffer(hint_);
  if (cparams_ != UINT32_MAX) dev_.destroy_buffer(cparams_);
  if (hparams_ != UINT32_MAX) dev_.destroy_buffer(hparams_);
}

void FusedPass::start(const open_htj2k::subband_tile_component &c0, uint8_t nl) {
  nl_       = nl;
  w0_       = c0.image_x1 - c0.image_x0;
  h0_       = c0.image_y1 - c0.image_y0;
  w1_       = std::max(1u, w0_ >> 1);
  h1_       = std::max(1u, h0_ >> 1);
  bw0_      = (w0_ + 3) / 4;
  bh0_      = (h0_ + 3) / 4;
  bw1_      = (w1_ + 3) / 4;
  bh1_      = (h1_ + 3) / 4;
  num_mips_ = 1;
  if (opt_.mips)
    for (uint32_t m = std::max(w0_, h0_); m > 1; m >>= 1) ++num_mips_;
  // Tile 0 holds the image origin.
  ox_.resize(nl + 1u);
  oy_.resize(nl + 1u);
  for (int k = 0; k <= nl; ++k) {
    ox_[static_cast<size_t>(k)] = static_cast<int32_t>(c0.res_x0[static_cast<size_t>(nl - k)]);
    oy_[static_cast<size_t>(k)] = static_cast<int32_t>(c0.res_y0[static_cast<size_t>(nl - k)]);
  }
  // Every mip's blocks in one buffer; the coarse mips' images in another.
  blk_off_.assign(num_mips_ + 1, 0);
  img_off_.assign(num_mips_ + 1, 0);
  size_t blk = 0, img = 0;
  for (uint32_t k = 0; k < num_mips_; ++k) {
    const uint32_t w = std::max(1u, w0_ >> k), h = std::max(1u, h0_ >> k);
    blk_off_[k] = blk;
    blk += size_t{(w + 3) / 4} * ((h + 3) / 4) * block_bytes(opt_.format);
    img_off_[k] = img;
    if (k >= 2) img += size_t{w} * h * 4;  // RGBA
  }
  blk_off_[num_mips_] = blk;
  const size_t npix   = opt_.debug_pixels ? (size_t{w0_} * h0_ + size_t{w1_} * h1_) * 3 : 1;
  out_                = dev_.create_buffer(npix * sizeof(float), BufferKind::Storage);
  blocks_             = dev_.create_buffer(std::max<size_t>(blk, 8), BufferKind::Storage);
  // Mips 0 and 1 of three components as fp16 pairs (see pix in shaders/fused.slang).
  pitch0_            = (w0_ + 1) / 2;
  pitch1_            = opt_.mips ? (w1_ + 1) / 2 : 0;
  // A plane per component, colour and alpha (RGBA: 4).
  const uint32_t np  = std::max<uint32_t>(3, ncp_);
  pix1_              = np * pitch0_ * h0_;
  const size_t words = size_t{np} * pitch0_ * h0_ + size_t{np} * pitch1_ * (opt_.mips ? h1_ : 0);
  if (words > UINT32_MAX) throw std::runtime_error("image too large for 32-bit pixel offsets");
  pix_ = dev_.create_buffer(std::max<size_t>(words, 1) * 4, BufferKind::Storage);
  // The hints between the kernels, 5 floats per block (when the encoder uses them): those of
  // mip 0, of mip 1, then of mip 2 (coarse_hints, where there are the levels for them).
  size_t nhint = opt_.hints ? (size_t{bw0_} * bh0_ + size_t{bw1_} * bh1_) * 5 : 4;
  hint2_       = SIZE_MAX;
  if (opt_.hints && nl >= 4 && num_mips_ > 2) {
    const size_t bw2 = (std::max(1u, w0_ >> 2) + 3) / 4, bh2 = (std::max(1u, h0_ >> 2) + 3) / 4;
    hint2_           = nhint;
    nhint += bw2 * bh2 * 5;
  }
  hint_ = dev_.create_buffer(nhint * sizeof(float), BufferKind::Storage);
  images_  = dev_.create_buffer(std::max<size_t>(img, 1) * sizeof(float), BufferKind::Storage);
  started_ = true;
}

void FusedPass::tile(const open_htj2k::subband_tile &t, uint16_t nc, bool ycc, int alpha) {
  if (!tile_open_) open_tile(t, nc, ycc, alpha);
  // Stage 2 and the uploads: the rows that became final, then the HT code-blocks the
  // library deferred in this step (their rows are among them).
  tile_.upload_rows(t);
  if (!t.ht_blocks.empty()) {
    if (!opt_.gpu_decode) throw std::runtime_error("deferred HT code-blocks without gpu_decode");
    if (!ht_) ht_.reset(new GpuHtDecoder(dev_));
    ht_->decode(t, tile_, ncp_);  // colour and alpha
  }
  // Stage 3: the full LL planes the regions start from, once their subbands are final;
  // then the coarse mips' share of the tile (they read those LL planes).
  const uint8_t nl = nl_;
  bool all_synth   = true;
  for (uint16_t c = 0; c < ncp_; ++c) {
    if (synth_done_[c]) continue;
    const uint8_t top = static_cast<uint8_t>(luma_like(c) ? nl - 2 : nl - 1);
    bool ready           = true;
    for (const open_htj2k::subband_plane &p : t.components[c].planes)
      if (p.resolution <= top && p.y_done < p.y1) ready = false;
    if (ready) {
      tile_.synthesize(c, top);
      synth_done_[c] = 1;
    } else {
      all_synth = false;
    }
  }
  if (all_synth && !coarse_done_) {
    gather_coarse(nc_, ycc_);
    coarse_done_ = true;
  }
  // Stage 4: the rows of regions whose subbands are final, halos included.
  if (all_synth) {
    uint32_t gy = next_gy_;
    while (gy < gy_count_ && region_ready(t, gy)) ++gy;
    // Batches of at least region_batch rows of regions (except the tile's last): a
    // dispatch of a few rows leaves most of a large GPU idle for its last wave.
    const uint32_t want = std::max<uint32_t>(1, opt_.region_batch);
    // In the tile's last strip_rows rows, which the library cuts into smaller strips
    // (strip_tail), whatever is ready: less is left for after the last strip.
    const bool tail = opt_.tail_rows > 0 && gy_count_ - gy < opt_.tail_rows;
    if (gy > next_gy_ && (gy - next_gy_ >= want || gy == gy_count_ || t.last || tail)) {
      dispatch_regions(next_gy_, gy - next_gy_);
      next_gy_ = gy;
    }
  }
  if (!t.last) {
    dev_.flush();  // the GPU works on it while the library decodes the next strip
    return;
  }
  if (next_gy_ != gy_count_ || !coarse_done_) throw std::runtime_error("a tile's regions were left out");
  // The tile's buffers are reused by the next tile.
  const auto t_wait = Clock::now();
  tile_.submit();
  wait_ms_ += ms_since(t_wait);
  if (ht_) ht_->check();
  cslot_     = 0;
  tile_open_ = false;
}

void FusedPass::open_tile(const open_htj2k::subband_tile &t, uint16_t nc, bool ycc, int alpha) {
  nc_     = nc;
  ycc_    = ycc;
  alpha_  = alpha;
  ncp_    = static_cast<uint16_t>(nc + (alpha >= 0 ? 1 : 0));
  if (alpha >= 0 && alpha != nc) throw std::runtime_error("the alpha component follows the colour ones");
  if (t.components.size() < ncp_) throw std::runtime_error("tile without all components");
  const open_htj2k::subband_tile_component &c0 = t.components[0];
  const uint8_t nl                             = c0.num_levels;
  if (nl < 2) throw std::runtime_error("the pipeline needs at least 2 decomposition levels");
  if (!started_) start(c0, nl);
  if (nl != nl_) throw std::runtime_error("tiles differ in their decomposition levels");
  const int32_t U0 = static_cast<int32_t>(c0.res_x0[nl]), V0 = static_cast<int32_t>(c0.res_y0[nl]);
  const int32_t R1u0 = static_cast<int32_t>(c0.res_x0[nl - 1u]),
                R1v0 = static_cast<int32_t>(c0.res_y0[nl - 1u]);
  if ((U0 - ox_[0]) % 8 != 0 || (V0 - oy_[0]) % 8 != 0 || (R1u0 - ox_[1]) % 4 != 0
      || (R1v0 - oy_[1]) % 4 != 0)
    throw std::runtime_error("tiles must start on multiples of 8 pixels (texture blocks span tiles)");
  for (uint16_t c = 1; c < ncp_; ++c) {
    const auto &cc = t.components[c];
    if (cc.num_levels != nl || cc.transformation != c0.transformation || cc.res_x0 != c0.res_x0
        || cc.res_x1 != c0.res_x1 || cc.res_y0 != c0.res_y0 || cc.res_y1 != c0.res_y1)
      throw std::runtime_error(
          "components differ in geometry, levels or wavelet (subsampling unsupported)");
  }
  // No plane holds CPU-decoded data (every block is deferred to the GPU, or none is
  // coded): the subbands are zeroed on the device in one go.
  bool none = true;
  for (uint16_t c = 0; c < ncp_; ++c)
    for (const open_htj2k::subband_plane &p : t.components[c].planes)
      if (p.data != nullptr || p.idata != nullptr) none = false;
  tile_.layout(t, ncp_, none);
  synth_done_.assign(ncp_, 0);
  coarse_done_ = false;
  next_gy_     = 0;
  fslot_       = 0;
  tile_open_   = true;

  FusedParams &fp = *fp_;
  fp              = FusedParams{};
  for (uint16_t c = 0; c < ncp_; ++c) {
    const bool luma_like = this->luma_like(c);
    const uint8_t top    = static_cast<uint8_t>(luma_like ? nl - 2 : nl - 1);
    const TileComp &tc   = tile_.comp(c);
    CompParams &cp       = fp.comp[c];
    cp.llsrc             = tile_.ll(c, top);
    for (uint8_t o = 1; o <= 3; ++o) {
      cp.b1[o - 1] = tile_.band(c, static_cast<uint8_t>(nl - 1), o);
      cp.b0[o - 1] = tile_.band(c, nl, o);
      if (nl >= 3) cp.b2[o - 1] = tile_.band(c, static_cast<uint8_t>(nl - 2), o);
    }
    cp.unit      = tc.to_sample() * tc.to_unorm8();
    cp.dc8       = tc.dc() * tc.to_unorm8();
    cp.g1        = tc.ll_gain(static_cast<uint8_t>(nl - 1));
    cp.luma_like = luma_like ? 1u : 0u;
    cp.u8        = tc.to_unorm8();
    // The LL bands the hints read: two levels down for luma, one for chroma.
    if (luma_like) {
      cp.gl0 = tc.ll_gain(static_cast<uint8_t>(nl - 2));
      if (nl >= 3) {
        cp.llk1 = tile_.ll(c, static_cast<uint8_t>(nl - 3));
        cp.gl1  = tc.ll_gain(static_cast<uint8_t>(nl - 3));
      }
    } else {
      cp.gl0  = tc.ll_gain(static_cast<uint8_t>(nl - 1));
      cp.llk1 = tile_.ll(c, static_cast<uint8_t>(nl - 2));
      cp.gl1  = tc.ll_gain(static_cast<uint8_t>(nl - 2));
    }
  }

  // Stage 4 parameters.
  fp.U0             = U0;
  fp.U1             = static_cast<int32_t>(c0.res_x1[nl]);
  fp.V0             = V0;
  fp.V1             = static_cast<int32_t>(c0.res_y1[nl]);
  fp.R1u0           = R1u0;
  fp.R1u1           = static_cast<int32_t>(c0.res_x1[nl - 1u]);
  fp.R1v0           = R1v0;
  fp.R1v1           = static_cast<int32_t>(c0.res_y1[nl - 1u]);
  fp.ox0            = ox_[0];
  fp.oy0            = oy_[0];
  fp.ox1            = ox_[1];
  fp.oy1            = oy_[1];
  fp.w0             = w0_;
  fp.h0             = h0_;
  fp.w1             = opt_.mips ? w1_ : 0;  // no mip 1 blocks
  fp.h1             = opt_.mips ? h1_ : 0;
  fp.nc             = nc;
  fp.alpha          = alpha >= 0 ? static_cast<uint32_t>(alpha) : 0xffffffffu;
  fp.ycc            = ycc ? 1u : 0u;
  fp.transformation = c0.transformation;
  fp.out0           = 0;
  fp.out1           = opt_.debug_pixels ? w0_ * h0_ * 3 : 0;
  fp.pix1           = pix1_;
  fp.pitch0         = pitch0_;
  fp.pitch1         = pitch1_;
  fp.flags          = 2u | (opt_.debug_pixels ? 1u : 0u) | (opt_.reference ? 4u : 0u)
             | (format_is_etc(opt_.format) ? 8u : 0u) | (opt_.hints ? 16u : 0u)
             | (opt_.enc.luma_fit ? 32u : 0u) | (opt_.enc.both_flips ? 64u : 0u) | (opt_.enc.eac_fast ? 128u : 0u);
  // GPUTEX_NO_ENCODE=1 (timing only, the texture is left empty): the fused regions
  // synthesize their pixels but encode no blocks, to time the two apart.
  if (const char *ne = std::getenv("GPUTEX_NO_ENCODE"))
    if (*ne != 0 && *ne != '0') fp.flags &= ~2u;
  fp.bw0           = bw0_;
  fp.bw1           = bw1_;
  fp.refine        = static_cast<uint32_t>(opt_.enc.refine_iters);
  fp.blk0          = 0;
  fp.blk1          = static_cast<uint32_t>(blk_off_[std::min<uint32_t>(1, num_mips_)] / 4);
  fp.flat_thr      = opt_.flat_threshold;
  fp.planar_energy = opt_.enc.planar_energy;
  fp.nl            = nl;
  const int32_t gx = (fp.U1 - fp.U0 + kRegion - 1) / kRegion;
  const int32_t gy = (fp.V1 - fp.V0 + kRegion - 1) / kRegion;
  gx_              = gx > 0 ? static_cast<uint32_t>(gx) : 0;
  gy_count_        = gx > 0 && gy > 0 ? static_cast<uint32_t>(gy) : 0;
}

// Whether region row gy (rows [V0 + 32 gy, V0 + 32 gy + 32) of the finest resolution) can
// run: the rows of the subbands its synthesis reads, halos included (9/7: 4 samples per
// level, generously rounded), are final.
bool FusedPass::region_ready(const open_htj2k::subband_tile &t, uint32_t gy) const {
  const FusedParams &fp = *fp_;
  const int64_t ry1     = std::min<int64_t>(int64_t{fp.V0} + int64_t{kRegion} * (gy + 1), fp.V1);
  for (uint16_t c = 0; c < ncp_; ++c) {
    const bool luma_like = this->luma_like(c);
    for (const open_htj2k::subband_plane &p : t.components[c].planes) {
      int64_t need;
      if (p.resolution == nl_) {
        need = ry1 / 2 + 6;
      } else if (p.resolution + 1 == nl_ && luma_like) {
        need = ry1 / 4 + 8;
      } else {
        need = INT64_MAX;  // read whole (synthesized from) - final already
      }
      if (int64_t{p.y_done} < std::min<int64_t>(need, p.y1)) return false;
    }
  }
  return true;
}

size_t FusedPass::fused_slot() const {
  const size_t a = dev_.uniform_alignment();
  return (sizeof(FusedParams) + a - 1) / a * a;
}

void FusedPass::dispatch_regions(uint32_t gy0, uint32_t n) {
  FusedParams fp    = *fp_;
  fp.gy0            = gy0;
  const size_t slot = fused_slot();
  if (fslot_ >= kFusedSlots) {
    // Out of parameter slots: let the work so far finish first.
    tile_.submit();
    fslot_ = 0;
  }
  const size_t at = slot * fslot_++;
  dev_.write_buffer(params_, at, &fp, sizeof(fp));
  dev_.set_stage(GPU_STAGE_FUSED);
  dev_.dispatch(fused_,
                {{0, params_, at, sizeof(fp)},
                 {1, tdata(0), 0, 0},
                 {2, tdata(1), 0, 0},
                 {3, tdata(2), 0, 0},
                 {4, out_, 0, 0},
                 {5, blocks_, 0, 0},
                 {6, pix_, 0, 0},
                 {7, hint_, 0, 0},
                 {8, tdata(3), 0, 0}},
                gx_, n, 1);
  if ((fp.flags & 3u) == 0) return;  // GPUTEX_NO_ENCODE
  dev_.set_stage(GPU_STAGE_ENCODE);
  dev_.dispatch(fenc_,
                {{0, params_, at, sizeof(fp)},
                 {1, tdata(0), 0, 0},
                 {2, tdata(1), 0, 0},
                 {3, tdata(2), 0, 0},
                 {4, out_, 0, 0},
                 {5, blocks_, 0, 0},
                 {6, pix_, 0, 0},
                 {7, hint_, 0, 0},
                 {8, tdata(3), 0, 0}},
                gx_, n, fp.w1 > 0 ? 2u : 1u);
}

// The buffer of component c of the tile, for the kernels' data0..2 bindings (WebGPU needs
// every binding bound: a single-component tile binds its buffer three times, read-only).
BufferId FusedPass::tdata(uint16_t c) const {
  const uint16_t n = tile_.num_components();
  return tile_.data(c < n ? c : static_cast<uint16_t>(n - 1));
}

size_t FusedPass::coarse_slot_size() const {
  const size_t a = dev_.uniform_alignment();
  return (sizeof(CoarseParams) + a - 1) / a * a;
}

size_t FusedPass::coarse_slot() {
  if (cslot_ >= kCoarseSlots) throw std::runtime_error("too many coarse-mip dispatches in one batch");
  return coarse_slot_size() * cslot_++;
}

uint32_t FusedPass::coarse_flags() const {
  return (opt_.reference ? 4u : 0u) | (format_is_etc(opt_.format) ? 8u : 0u)
         | (opt_.enc.luma_fit ? 32u : 0u) | (opt_.enc.both_flips ? 64u : 0u) | (opt_.enc.eac_fast ? 128u : 0u);
}

// Mips 2..nl of the tile: its LL bands into the mips' RGB images.
void FusedPass::gather_coarse(uint16_t nc, bool ycc) {
  for (uint32_t k = 2; k < num_mips_ && k <= nl_; ++k) {
    const uint8_t r = static_cast<uint8_t>(nl_ - k);
    CoarseParams cp{};
    for (uint16_t c = 0; c < ncp_; ++c) {  // colour, then alpha
      const TileComp &tc = tile_.comp(c);
      cp.ll[c]           = tile_.ll(c, r);
      cp.scale[c]        = tc.ll_gain(r) * tc.to_sample();
      cp.dc[c]           = tc.dc();
      cp.u8[c]           = tc.to_unorm8();
    }
    const PlaneDesc &L = cp.ll[0];
    cp.x0              = L.x0;
    cp.y0              = L.y0;
    cp.x1              = L.x1;
    cp.y1              = L.y1;
    cp.ox              = ox_[k];
    cp.oy              = oy_[k];
    cp.nc              = nc;
    cp.alpha           = alpha_ >= 0 ? static_cast<uint32_t>(alpha_) : 0xffffffffu;
    cp.ycc             = ycc ? 1u : 0u;
    cp.transformation  = tile_.comp(0).transformation();
    cp.dst_off         = static_cast<uint32_t>(img_off_[k]);
    cp.dst_w           = std::max(1u, w0_ >> k);
    cp.dst_h           = std::max(1u, h0_ >> k);
    const uint32_t w = static_cast<uint32_t>(L.x1 - L.x0), h = static_cast<uint32_t>(L.y1 - L.y0);
    if (w == 0 || h == 0) continue;
    const size_t at = coarse_slot();
    dev_.write_buffer(cparams_, at, &cp, sizeof(cp));
    dev_.set_stage(GPU_STAGE_COARSE);
    dev_.dispatch(gather_,
                  {{0, cparams_, at, sizeof(cp)},
                   {1, tdata(0), 0, 0},
                   {2, tdata(1), 0, 0},
                   {3, tdata(2), 0, 0},
                   {4, images_, 0, 0},
                   {5, blocks_, 0, 0},
                   {6, hint_, 0, 0},
                   {7, tdata(3), 0, 0}},
                  (w + 15) / 16, (h + 15) / 16, 1);
  }
  mip2_hints(nc, ycc);
}

// The hints of mip 2's blocks whose top-left pixel lies in this tile (coarse_hints).
void FusedPass::mip2_hints(uint16_t nc, bool ycc) {
  if (hint2_ == SIZE_MAX) return;
  const uint8_t nl = nl_;
  const uint8_t r2 = static_cast<uint8_t>(nl - 2), r3 = static_cast<uint8_t>(nl - 3),
                r4 = static_cast<uint8_t>(nl - 4);
  HintParams hp{};
  for (uint16_t c = 0; c < nc; ++c) {
    const TileComp &tc = tile_.comp(c);
    HintComp &h        = hp.comp[c];
    h.unit             = tc.to_sample() * tc.to_unorm8();
    h.luma_like        = !ycc || c == 0 ? 1u : 0u;
    if (h.luma_like != 0) {
      for (uint8_t o = 1; o <= 3; ++o) {
        h.f[o - 1] = tile_.band(c, r2, o);
        h.g[o - 1] = tile_.band(c, r3, o);
      }
      h.L  = tile_.ll(c, r4);
      h.gl = tc.ll_gain(r4);
    } else {
      h.L  = tile_.ll(c, r3);
      h.gl = tc.ll_gain(r3);
    }
  }
  // The tile at resolution nl - 2, as the LL plane there spans it.
  const PlaneDesc ext = tile_.ll(0, r2);
  hp.u0               = ext.x0;
  hp.u1               = ext.x1;
  hp.v0               = ext.y0;
  hp.v1               = ext.y1;
  hp.ox               = ox_[2];
  hp.oy               = oy_[2];
  const int32_t bw2 = static_cast<int32_t>((std::max(1u, w0_ >> 2) + 3) / 4);
  const int32_t bh2 = static_cast<int32_t>((std::max(1u, h0_ >> 2) + 3) / 4);
  // Blocks bx with ox + 4 bx in [u0, u1).
  auto first = [](int32_t a, int32_t o) { return a <= o ? 0 : (a - o + 3) / 4; };
  const int32_t bx0 = std::min(first(hp.u0, hp.ox), bw2), bx1 = std::min(first(hp.u1, hp.ox), bw2);
  const int32_t by0 = std::min(first(hp.v0, hp.oy), bh2), by1 = std::min(first(hp.v1, hp.oy), bh2);
  if (bx1 <= bx0 || by1 <= by0) return;
  hp.bx0  = static_cast<uint32_t>(bx0);
  hp.by0  = static_cast<uint32_t>(by0);
  hp.nbx  = static_cast<uint32_t>(bx1 - bx0);
  hp.nby  = static_cast<uint32_t>(by1 - by0);
  hp.bw2  = static_cast<uint32_t>(bw2);
  hp.nc   = nc;
  hp.base = static_cast<uint32_t>(hint2_);
  const size_t a    = dev_.uniform_alignment();
  const size_t slot = (sizeof(HintParams) + a - 1) / a * a;
  if (hslot_ >= kHintSlots) {
    // Out of parameter slots: let the work so far finish first.
    tile_.submit();
    hslot_ = 0;
  }
  const size_t at = slot * hslot_++;
  dev_.write_buffer(hparams_, at, &hp, sizeof(hp));
  dev_.set_stage(GPU_STAGE_COARSE);
  dev_.dispatch(hints2_,
                {{0, hparams_, at, sizeof(hp)},
                 {1, tdata(0), 0, 0},
                 {2, tdata(1), 0, 0},
                 {3, tdata(2), 0, 0},
                 {4, hint_, 0, 0}},
                (hp.nbx + 7) / 8, (hp.nby + 7) / 8, 1);
}

void FusedPass::finish() {
  if (!started_) throw std::runtime_error("no tile");
  cslot_ = 0;
  // The mips past the decomposition levels, box filtered each from the one before (cheap).
  for (uint32_t k = nl_ + 1; k < num_mips_; ++k) {
    if (k < 2) continue;
    CoarseParams cp{};
    cp.src_off      = static_cast<uint32_t>(img_off_[k - 1]);
    cp.src_w        = std::max(1u, w0_ >> (k - 1));
    cp.src_h        = std::max(1u, h0_ >> (k - 1));
    cp.dst_off      = static_cast<uint32_t>(img_off_[k]);
    cp.dst_w        = std::max(1u, w0_ >> k);
    cp.dst_h        = std::max(1u, h0_ >> k);
    const size_t at = coarse_slot();
    dev_.write_buffer(cparams_, at, &cp, sizeof(cp));
    dev_.set_stage(GPU_STAGE_COARSE);
    dev_.dispatch(downsample_,
                  {{0, cparams_, at, sizeof(cp)},
                   {1, tdata(0), 0, 0},
                   {2, tdata(1), 0, 0},
                   {3, tdata(2), 0, 0},
                   {4, images_, 0, 0},
                   {5, blocks_, 0, 0},
                   {6, hint_, 0, 0},
                   {7, tdata(3), 0, 0}},
                  (cp.dst_w + 15) / 16, (cp.dst_h + 15) / 16, 1);
  }
  // Then every coarse mip's blocks in one dispatch (workgroup z: the mip).  One dispatch a
  // mip took about one block's encoding time each (few waves, long per-block search: ETC2
  // ~0.1 ms) one after the other.
  if (num_mips_ > 2) {
    if (num_mips_ - 2 > 16) throw std::runtime_error("more than 16 coarse mips (an image over 131072 pixels)");
    CoarseParams cp{};
    cp.flags         = coarse_flags();
    cp.refine        = static_cast<uint32_t>(opt_.enc.refine_iters);
    cp.planar_energy = opt_.enc.planar_energy;
    cp.flat_thr      = opt_.flat_threshold;
    cp.hint2         = hint2_ != SIZE_MAX ? static_cast<uint32_t>(hint2_) : 0xffffffffu;
    uint32_t gx = 0, gy = 0;
    for (uint32_t k = 2; k < num_mips_ && k - 2 < 16; ++k) {
      const uint32_t w = std::max(1u, w0_ >> k), h = std::max(1u, h0_ >> k);
      const uint32_t bw = (w + 3) / 4, bh = (h + 3) / 4;
      uint32_t *m = cp.mips[k - 2];
      m[0]        = static_cast<uint32_t>(img_off_[k]);
      m[1]        = w | (h << 16);
      m[2]        = static_cast<uint32_t>(blk_off_[k] / 4);
      m[3]        = bw | (bh << 16);
      gx          = std::max(gx, (bw + 7) / 8);
      gy          = std::max(gy, (bh + 7) / 8);
    }
    const size_t at = coarse_slot();
    dev_.write_buffer(cparams_, at, &cp, sizeof(cp));
    dev_.set_stage(GPU_STAGE_COARSE);
    dev_.dispatch(encode_,
                  {{0, cparams_, at, sizeof(cp)},
                   {1, tdata(0), 0, 0},
                   {2, tdata(1), 0, 0},
                   {3, tdata(2), 0, 0},
                   {4, images_, 0, 0},
                   {5, blocks_, 0, 0},
                   {6, hint_, 0, 0},
                   {7, tdata(3), 0, 0}},
                  gx, gy, std::min<uint32_t>(num_mips_ - 2, 16));
  }
  const auto t_wait = Clock::now();
  dev_.submit();
  wait_ms_ += ms_since(t_wait);
  cslot_ = 0;
  hslot_ = 0;
}

std::vector<uint8_t> FusedPass::blocks(uint32_t k) const {
  std::vector<uint8_t> v(blk_off_.at(k + 1) - blk_off_.at(k));
  if (!v.empty()) dev_.read_buffer(blocks_, blk_off_[k], v.data(), v.size());
  return v;
}

std::vector<float> FusedPass::mip0_rgb() const {
  if (!opt_.debug_pixels) return {};
  std::vector<float> v(size_t{w0_} * h0_ * 3);
  if (!v.empty()) dev_.read_buffer(out_, 0, v.data(), v.size() * sizeof(float));
  return v;
}

std::vector<float> FusedPass::mip1_rgb() const {
  if (!opt_.debug_pixels) return {};
  std::vector<float> v(size_t{w1_} * h1_ * 3);
  if (!v.empty())
    dev_.read_buffer(out_, size_t{w0_} * h0_ * 3 * sizeof(float), v.data(), v.size() * sizeof(float));
  return v;
}

bool gpu_block_decode(const PipelineOptions &opt, uint32_t threads) {
  switch (opt.block_decode) {
    case PipelineOptions::BlockDecode::Cpu:
      return false;
    case PipelineOptions::BlockDecode::Gpu:
      return true;
    default:
      return threads < 4;
  }
}

TextureResult run_gpu_pipeline(const std::vector<uint8_t> &codestream, const PipelineOptions &opt,
                               Device &dev) {
  if (opt.chroma_upsample != ChromaUpsample::Synth)
    throw std::runtime_error("the GPU path synthesizes chroma (-upsample synth)");
  if (opt.enc.luma_indices)
    throw std::runtime_error("the GPU BC1 encoder picks indices by RGB (no -luma_indices)");
  const auto t_start     = Clock::now();
  const bool ht          = codestream_is_ht(codestream);
  const uint32_t threads = pipeline_threads(opt, ht);
  const uint32_t tail    = pipeline_strip_tail(opt, ht);
  TextureResult res;
  FusedPass::Options fo;
  fo.format         = opt.format;
  fo.debug_pixels   = opt.capture_pixels;
  fo.reference      = !opt.guided;
  fo.hints          = opt.use_hints && (format_is_etc(opt.format) || opt.gpu_bc1_hints);
  fo.mips           = opt.mips;
  fo.flat_threshold = opt.flat_threshold;
  fo.enc            = opt.enc;
  fo.gpu_decode     = gpu_block_decode(opt, threads);
  fo.region_batch   = opt.region_batch;
  fo.tail_rows      = opt.strip_rows > 0 && tail > 0 ? (opt.strip_rows + 31) / 32 : 0;
  FusedPass pass(dev, fo);
  res.stats.t_setup_ms = ms_since(t_start);

  open_htj2k::openhtj2k_decoder dec(codestream.data(), codestream.size(), opt.reduce, threads);
  dec.parse();
  const uint16_t ncomp = dec.get_num_component();
  if (ncomp == 0) throw std::runtime_error("no components");
  const uint16_t nc    = ncomp >= 3 ? 3 : 1;
  const int alpha      = alpha_component(opt, ncomp);
  const uint16_t ncp   = static_cast<uint16_t>(nc + (alpha >= 0 ? 1 : 0));
  const bool ycc       = nc == 3 && dec.get_mct() != 0;
  const uint8_t levels = dec.get_minumum_DWT_levels();
  if (levels < opt.reduce + 2)
    throw std::runtime_error("the pipeline needs at least 2 decomposition levels");
  const uint8_t nl = static_cast<uint8_t>(levels - opt.reduce);
  double sink_ms   = 0;
  open_htj2k::subband_options so;
  so.defer_ht             = fo.gpu_decode;
  res.stats.blocks_on_gpu = fo.gpu_decode;
  so.skip_unused_planes   = true;              // planes without CPU-decoded blocks are zeroed on the GPU
  so.int16_planes         = opt.int16_upload;  // expanded to floats on the GPU
  // Strips: the planes the synthesis reads whole first (all but the luma-like finest two
  // levels and the chroma finest level), then the rest top to bottom, so that the GPU
  // works on the regions of one strip while the library decodes the next.
  so.strip_rows  = opt.strip_rows;
  so.strip_tail  = tail;
  so.strip_halo  = 8;  // what region_ready() asks of the finest two levels
  so.strip_plane = [&](uint16_t c, uint8_t r) {
    const bool luma_like = !ycc || c == 0 || static_cast<int>(c) == alpha;
    return r + (luma_like ? 2u : 1u) > nl;
  };
  dec.invoke_subbands(
      [&](const open_htj2k::subband_codeblock_info &i) {
        ++res.stats.cblk_total;
        res.stats.cblk_bytes_total += i.length;
        // Components past colour and alpha are not decoded.
        const bool d = i.component < ncp && plan_codeblock(opt, ycc, nl, i);
        if (d) {
          ++res.stats.cblk_decoded;
          res.stats.cblk_bytes_decoded += i.length;
        }
        return d;
      },
      [&](const open_htj2k::subband_tile &t) {
        const auto t0 = Clock::now();
        // Every block to decode was deferred to the GPU: no plane holds CPU-decoded data.
        pass.tile(t, nc, ycc, alpha);
        sink_ms += ms_since(t0);
      },
      so);
  res.stats.t_fused_ms = sink_ms;
  if (const GpuHtDecoder *ht = pass.ht_decoder()) {
    res.stats.gpu_cblk_decoded = ht->blocks();
    res.stats.gpu_cblk_bytes   = ht->bytes();
  }

  res.width  = pass.width();
  res.height = pass.height();
  res.mips.resize(pass.num_mips());
  for (uint32_t k = 0; k < res.mips.size(); ++k) {
    res.mips[k].width  = std::max(1u, res.width >> k);
    res.mips[k].height = std::max(1u, res.height >> k);
  }
  // The coarse mips: mip 2 with its hints (where the image has the levels), the smaller ones
  // without (as on the CPU path).
  const auto t_def = Clock::now();
  pass.finish();
  res.stats.t_deferred_ms = ms_since(t_def);
  const auto t_rb         = Clock::now();
  for (uint32_t k = 0; k < res.mips.size(); ++k) res.mips[k].blocks = pass.blocks(k);
  res.stats.t_host_readback_ms = ms_since(t_rb);
  if (opt.capture_pixels) {
    res.mip0_rgb = pass.mip0_rgb();
    res.mip1_rgb = pass.mip1_rgb();
  }

  // The texture itself: blocks are copied from a buffer into the image, mip by mip.
  const BlockFormat bf = opt.format == TexFormat::BC1   ? BlockFormat::BC1_RGB
                         : opt.format == TexFormat::BC3 ? BlockFormat::BC3_RGBA
                         : opt.format == TexFormat::ETC2_RGBA ? BlockFormat::ETC2_RGBA8
                                                              : BlockFormat::ETC2_RGB8;
  if (opt.upload_texture && dev.supports(bf)) {
    // Straight from the GPU buffer the blocks were encoded into.
    const TextureId tex =
        dev.create_texture(bf, res.width, res.height, static_cast<uint32_t>(res.mips.size()));
    dev.set_stage(GPU_STAGE_TEXTURE);
    for (uint32_t k = 0; k < res.mips.size(); ++k)
      dev.copy_to_texture(pass.blocks_buffer(), pass.blocks_offset(k), tex, k);
    dev.submit();
    dev.destroy_texture(tex);
    res.uploaded = true;
  }
  res.stats.t_host_pack_ms     = pass.gpu_tile().pack_ms;
  res.stats.t_host_write_ms    = pass.gpu_tile().write_ms;
  res.stats.upload_int16_bytes = pass.gpu_tile().int16_bytes;
  res.stats.upload_float_bytes = pass.gpu_tile().float_bytes;
  res.stats.t_host_wait_ms     = pass.wait_ms();
  res.stats.t_total_ms         = ms_since(t_start) - res.stats.t_setup_ms;
  res.stats.t_decode_ms        = res.stats.t_total_ms - sink_ms - res.stats.t_deferred_ms;
  return res;
}

}  // namespace gpu
}  // namespace gputex
