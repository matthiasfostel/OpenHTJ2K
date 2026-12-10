// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// The JPEG 2000 -> GPU texture pipeline (CPU reference implementation).
//
//   stage 1  plan:    choose the code-blocks to decode (chroma detail of the finest level
//                     only where its coded bytes say it carries real detail)
//   stage 2  decode:  code-blocks -> dequantized subband planes (library, invoke_subbands)
//   stage 3  coarse:  full-plane synthesis of the coarse levels; mips 2.. from the LL bands
//   stage 4  fused:   per 32x32 region, the last two luma levels synthesized with a halo,
//                     chroma from LL1 (or synthesized where its detail was decoded), and
//                     the blocks of mips 0 and 1 encoded straight away
//
// No full-resolution RGB image is ever formed (except on request, for evaluation).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "block_codecs.hpp"
#include "subband_access.hpp"

namespace gputex {

// BC1 and ETC2 RGB8: 8-byte blocks, opaque.  BC3 (DXT5) and ETC2 RGBA8 (EAC alpha):
// 16-byte blocks, an alpha block then the colour block, with the alpha from the codestream's
// alpha component (component 3 of RGBA, 1 of grey + alpha; 255 where there is none).
enum class TexFormat { BC1, ETC2, BC3, ETC2_RGBA };
inline bool format_is_etc(TexFormat f) { return f == TexFormat::ETC2 || f == TexFormat::ETC2_RGBA; }
inline bool format_has_alpha(TexFormat f) { return f == TexFormat::BC3 || f == TexFormat::ETC2_RGBA; }
inline uint32_t block_bytes(TexFormat f) { return format_has_alpha(f) ? 16u : 8u; }
inline const char *format_name(TexFormat f) {
  switch (f) {
    case TexFormat::BC1:
      return "BC1";
    case TexFormat::ETC2:
      return "ETC2 RGB8";
    case TexFormat::BC3:
      return "BC3";
    default:
      return "ETC2 RGBA8";
  }
}
enum class ChromaDetail { Skip, Auto, Full };
enum class ChromaUpsample { Nearest, Synth };

struct PipelineOptions {
  TexFormat format               = TexFormat::BC1;
  ChromaDetail chroma_detail     = ChromaDetail::Auto;
  ChromaUpsample chroma_upsample = ChromaUpsample::Synth;
  // Auto: decode a finest-level chroma code-block when it holds more coded bits than
  // this per coefficient.
  float chroma_bits_per_coef = 0.5f;
  bool guided                = true;  // guided encoders (false: reference encoders)
  bool use_hints             = true;  // wavelet hints for the guided encoders
  // GPU path: BC1 uses the hints only when asked (-hints).  There they only mark flat blocks,
  // which are rare: the texture barely changed (-0.01 dB) for up to 1.6 ms of GPU time.
  // ETC2 keeps them: they are worth 1-2 dB to its guided encoder.
  bool gpu_bc1_hints   = false;
  float flat_threshold = 1.0f;  // hint energy below which a block is flat (8-bit units)
  EncodeOptions enc;
  bool mips           = true;
  uint8_t reduce      = 0;
  uint32_t threads    = 1;
  bool capture_pixels = false;  // keep mip 0's pre-encode pixels (evaluation only)
  // GPU path: where the HT code-blocks are decoded (stage 2).  Auto: on the CPU when the
  // decode has at least 4 threads, else on the GPU.  (RX 7800 XT, 16 threads: the CPU, with
  // the strips overlapping the GPU work, was faster on every HT test file.)
  enum class BlockDecode { Auto, Cpu, Gpu };
  BlockDecode block_decode = BlockDecode::Auto;
  bool int16_upload        = true;  // GPU path: CPU-decoded subbands go up as 16-bit integers where exact
  // GPU path: decode and process the finest levels in strips of this many rows (0: off),
  // and run the texture regions in batches of at least this many rows of 32x32 regions.
  uint32_t strip_rows   = 512;
  uint32_t region_batch = 16;
  // GPU path: the tile's last strip_rows rows in strips halving down to this many rows, with
  // regions dispatched as they are ready there (0: off), to shorten the GPU work left after
  // the CPU's last strip.  kAuto: 128 for a Part 1 codestream (the GPU waits for the CPU:
  // final wait 0.97 -> 0.52 ms on the mosaic), off for HTJ2K (no gain, slightly slower).
  static constexpr uint32_t kAuto = 0xffffffffu;
  uint32_t strip_tail             = kAuto;
  // GPU path: also fill a texture on this device from the encoded blocks (where the device
  // samples the format).  The blocks are read back either way; a caller that hands them to
  // another API (WebGL, the Node addon) turns this off.
  bool upload_texture = true;
};

// A float RGBA image (0..255), for the small coarse mips; alpha 255 unless set.
struct RgbImage {
  uint32_t w = 0, h = 0;
  std::vector<float> d;
  void init(uint32_t aw, uint32_t ah) {
    w = aw;
    h = ah;
    d.assign(static_cast<size_t>(w) * h * 4, 0.0f);
    for (size_t i = 3; i < d.size(); i += 4) d[i] = 255.0f;
  }
  float *px(uint32_t x, uint32_t y) { return &d[(static_cast<size_t>(y) * w + x) * 4]; }
  const float *px(uint32_t x, uint32_t y) const { return &d[(static_cast<size_t>(y) * w + x) * 4]; }
};

struct MipLevel {
  uint32_t width = 0, height = 0;
  std::vector<uint8_t> blocks;  // block_bytes(format) per 4x4 block, row-major
};

struct PipelineStats {
  double t_decode_ms = 0, t_coarse_ms = 0, t_fused_ms = 0, t_deferred_ms = 0, t_total_ms = 0;
  double t_setup_ms   = 0;  // GPU path: pipeline creation (kernel compilation by the driver)
  uint64_t cblk_total = 0, cblk_decoded = 0, cblk_bytes_total = 0, cblk_bytes_decoded = 0;
  uint64_t chroma_fine_cblk = 0, chroma_fine_cblk_decoded = 0;
  uint64_t regions = 0, regions_chroma_synth = 0;
  uint64_t blocks_mip0 = 0, blocks_flat = 0;
  uint64_t gpu_cblk_decoded = 0, gpu_cblk_bytes = 0;  // GPU path: HT code-blocks decoded there
  bool blocks_on_gpu = false;                         // GPU path: HT code-blocks go to the GPU
  // GPU path, host side (wall clock): packing the planes for upload, writing them to the
  // device, waiting for submitted work, reading the blocks back.
  double t_host_pack_ms = 0, t_host_write_ms = 0, t_host_wait_ms = 0, t_host_readback_ms = 0;
  size_t upload_int16_bytes = 0, upload_float_bytes = 0;  // CPU-decoded subbands sent to the GPU
};

struct TextureResult {
  uint32_t width = 0, height = 0;
  std::vector<MipLevel> mips;
  PipelineStats stats;
  std::vector<float> mip0_rgb;  // capture_pixels: width * height * 3, 0..255
  std::vector<float> mip1_rgb;  // capture_pixels: mip 1, likewise
  bool uploaded = false;        // GPU path: also uploaded to a GPU texture
};

TextureResult run_pipeline(const std::vector<uint8_t> &codestream, const PipelineOptions &opt);

// Whether a codestream is HTJ2K (Part 15: its main header has a CAP marker with the Part 15
// bit), as the automatic settings (threads, strip_tail) tell Part 1 from HTJ2K.  Looks at
// the first SOC + SIZ found in the first 64 KB (a bare codestream or a JP2/JPH file).
bool codestream_is_ht(const std::vector<uint8_t> &codestream);
// The alpha component of a codestream with ncomp components for opt.format: 1 of grey +
// alpha, 3 of RGB + alpha, -1 for an opaque format or a codestream without one.
int alpha_component(const PipelineOptions &opt, uint16_t ncomp);
// opt.threads and opt.strip_tail with the automatic values resolved for this codestream.
uint32_t pipeline_threads(const PipelineOptions &opt, bool ht);
uint32_t pipeline_strip_tail(const PipelineOptions &opt, bool ht);

// Encodes mips 2.. of res from deferred[k] (the images made from the LL bands, k <= nl);
// mips past nl are box-filtered from the one before.  hints2: the wavelet hints of mip 2's
// blocks (row-major), or null: then the coarse mips are encoded without hints.
void encode_coarse_mips(std::vector<RgbImage> &deferred, uint32_t nl, const PipelineOptions &opt,
                        TextureResult &res, const std::vector<BlockHints> *hints2 = nullptr);

// Stage 1, the code-block plan: whether to decode a code-block.  ycc: the image uses the
// colour transform; nl: the finest resolution decoded.
bool plan_codeblock(const PipelineOptions &opt, bool ycc, uint8_t nl,
                    const open_htj2k::subband_codeblock_info &i);

// Reference path for comparisons: encodes an 8-bit RGB image with the reference encoders,
// including a box-filtered mip chain when mips is set.
TextureResult encode_rgb_reference(const std::vector<uint8_t> &rgb, uint32_t w, uint32_t h, TexFormat f,
                                   bool mips, const std::vector<uint8_t> *alpha = nullptr);

// Decodes mip 0 of a texture to 8-bit RGB.
std::vector<uint8_t> decode_texture(const MipLevel &m, TexFormat f);
// The alpha of a mip, width * height bytes (255 for the opaque formats).
std::vector<uint8_t> decode_alpha(const MipLevel &m, TexFormat f);

}  // namespace gputex
