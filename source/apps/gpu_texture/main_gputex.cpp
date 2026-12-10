// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// open_htj2k_gputex (EXPERIMENTAL): JPEG 2000 / HTJ2K codestream -> GPU block-compressed
// texture (BC1 or ETC2 RGB8), from the wavelet coefficients, without decoding to a
// full-resolution bitmap first.  This is the CPU reference of a GPU compute pipeline; see
// docs/gpu_texture.md.

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "decoder.hpp"
#include "texture_io.hpp"
#include "texture_pipeline.hpp"
#include "cpu_topology.hpp"
#include "tile_model.hpp"
#ifdef GPUTEX_GPU
  #include "gpu/gpu_device.hpp"
  #include "gpu/gpu_fused.hpp"
  #include "gpu/gpu_htdec.hpp"
  #include "gpu/gpu_tile.hpp"
#endif

using namespace gputex;

namespace {

std::string g_backend;  // -backend: the GPU backend (empty: the first built in)

void usage(const char *prog) {
  std::printf(
      "%s: JPEG 2000 -> GPU texture (EXPERIMENTAL)\n"
      "USAGE: %s -i input.(j2c|j2k|jhc|jph) [-o output.(ktx|dds)] [options]\n\n"
      "  -format F               texture format (default bc1): bc1, etc2 (ETC2 RGB8), or with alpha\n"
      "                          from the codestream's alpha component (RGBA: 4th; grey + alpha:\n"
      "                          2nd; else opaque): bc3, etc2a (ETC2 RGBA8 with EAC alpha)\n"
      "  -chroma auto|skip|full  decoding of the finest-level chroma detail (default auto)\n"
      "  -chroma_bpc F           auto: decode a chroma code-block above F coded bits per\n"
      "                          coefficient (default 0.5)\n"
      "  -upsample nearest|synth chroma where its finest detail was not decoded (default synth)\n"
      "  -reference              reference (full-pixel) encoders instead of the guided ones\n"
      "  -nohints                guided encoders without wavelet hints\n"
      "  -hints                  with -gpu and BC1: use the hints (off by default there: little gain)\n"
      "  -flat F                 flat-block threshold of the hints, 8-bit units (default 1)\n"
      "  -refine N               BC1 guided: least-squares endpoint refinements (default 2)\n"
      "  -luma_indices           BC1 guided: indices from luma alone (faster, ~0.7 dB worse)\n"
      "  -luma_fit               ETC2 guided: tables/modifiers fitted on luma (~0.3 dB worse)\n"
      "  -hinted_flip            ETC2 guided: only the flip the hints choose (~0.4 dB worse)\n"
      "  -planar_energy F        ETC2 guided: try planar below this hint energy (default 20)\n"
      "  -eac_fast               etc2a: faster EAC alpha search (~2.5x, 0.4-1 dB less alpha)\n"
      "  -nomips                 mip 0 only\n"
      "  -reduce N               drop the N finest resolution levels\n"
      "  -threads N              threads for code-block decoding (default 1; 0: HTJ2K one per physical\n"
      "                          core, Part 1 every hardware thread)\n"
      "  -ppm file.ppm           write mip 0, decoded from the texture\n"
      "  -compare                also decode with the library and encode its pixels with the\n"
      "                          reference encoder; print PSNR and timings\n"
      "  -expect_alpha_psnr DB   with -compare: fail if mip 0's alpha is below DB (tests)\n"
      "  -original file.ppm      with -compare: the source image, for PSNR against it\n"
      "  -verify                 check the wavelet synthesis against the library's decode\n"
      "  -verify_ll              also check the LL bands (as images) against -reduce 1..3\n"
      "  -gpu                    run the pipeline on the GPU\n"
      "  -backend vulkan|webgpu  GPU backend for -gpu and the -gpu_verify* modes (default: the first\n"
      "                          one built in)\n"
      "  -gpu_verify             check the GPU synthesis kernel against the CPU reference\n"
      "  -gpu_verify_fused       check the GPU fused region kernel's pixels (mips 0, 1) against the CPU\n"
      "  -gpu_verify_decode      check the GPU HT block decoder against the library's, bit for bit\n"
      "  -gpu_verify_int16       check the 16-bit subband upload (expanded on the GPU), bit for bit\n"
      "  -bench N                time N runs after a warm-up (with -gpu: GPU time by stage), and\n"
      "                          the library's decode to RGB as the baseline; no output files\n"
      "  -cpu_decode, -gpu_decode  with -gpu: decode the HT code-blocks on the CPU / on the GPU\n"
      "                          (default: the CPU with 4 or more -threads, else the GPU)\n"
      "  -float_upload           with -gpu: upload CPU-decoded subbands as floats, not 16-bit integers\n"
      "  -strip_rows N           with -gpu: hand the finest levels to the GPU in strips of N rows while\n"
      "                          the rest decodes (default 512; 0: the whole tile at once)\n"
      "  -region_batch N         with strips: run the texture regions in batches of at least N rows of\n"
      "                          32x32 regions (default 16)\n"
      "  -strip_tail N           with strips: the last strip_rows rows in strips halving down to N rows,\n"
      "                          their regions run as they are ready (default: 128 for Part 1, 0: off\n"
      "                          for HTJ2K)\n",
      prog, prog);
}

double psnr(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) {
  double e = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - b[i];
    e += d * d;
  }
  e /= static_cast<double>(a.size());
  return e == 0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / e);
}
double psnr(const std::vector<float> &a, const std::vector<uint8_t> &b) {
  double e = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double v = std::min(255.0, std::max(0.0, std::floor(a[i] + 0.5)));
    const double d = v - b[i];
    e += d * d;
  }
  e /= static_cast<double>(a.size());
  return e == 0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / e);
}

// The library's own decode (8-bit RGB or grey replicated), and its time; with alpha, also
// that component (8-bit) where the format has one (else all 255).
std::vector<uint8_t> library_decode(const std::vector<uint8_t> &cs, uint8_t reduce, uint32_t threads,
                                    uint32_t &w, uint32_t &h, double &ms, std::vector<uint8_t> *alpha = nullptr,
                                    const PipelineOptions *opt = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  open_htj2k::openhtj2k_decoder dec(cs.data(), cs.size(), reduce, threads);
  dec.parse();
  std::vector<int32_t *> buf;
  std::vector<uint32_t> W, H;
  std::vector<uint8_t> D;
  std::vector<bool> S;
  dec.invoke_line_based(buf, W, H, D, S);
  ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  w  = W[0];
  h  = H[0];
  const size_t nc = buf.size() >= 3 ? 3 : 1;
  std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
  auto to8 = [&](size_t c, size_t i) {
    int32_t v = buf[c][i];
    if (!S[c]) v = static_cast<int32_t>(std::lround(v * 255.0 / ((1 << D[c]) - 1)));
    return static_cast<uint8_t>(std::min(255, std::max(0, v)));
  };
  for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i)
    for (size_t k = 0; k < 3; ++k) rgb[i * 3 + k] = to8(nc == 3 ? k : 0, i);
  if (alpha != nullptr) {
    alpha->assign(static_cast<size_t>(w) * h, 255);
    const int ac = opt != nullptr ? alpha_component(*opt, static_cast<uint16_t>(buf.size())) : -1;
    if (ac >= 0)
      for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) (*alpha)[i] = to8(static_cast<size_t>(ac), i);
  }
  for (int32_t *p : buf) delete[] p;
  return rgb;
}

// -verify: synthesizes every component of every tile to full resolution with the
// reference synthesis and compares the samples with the library's decode.
int verify(const std::vector<uint8_t> &cs, uint8_t reduce, uint8_t below = 0) {
  open_htj2k::openhtj2k_decoder ref(cs.data(), cs.size(), static_cast<uint8_t>(reduce + below), 1);
  ref.parse();
  std::vector<int32_t *> buf;
  std::vector<uint32_t> W, H;
  std::vector<uint8_t> D;
  std::vector<bool> S;
  ref.invoke_line_based(buf, W, H, D, S);
  const bool mct = ref.get_mct() != 0 && buf.size() >= 3;

  open_htj2k::openhtj2k_decoder dec(cs.data(), cs.size(), reduce, 1);
  dec.parse();
  // Each component's origin (absolute coordinates of its first sample): from tile 0.
  std::vector<int32_t> ox, oy;
  long long n = 0, mismatches = 0;
  int32_t max_diff = 0;
  dec.invoke_subbands(nullptr, [&](const open_htj2k::subband_tile &t) {
    const size_t nc = t.components.size();
    std::vector<TileComp> tc(nc);
    std::vector<Plane> full(nc);
    for (size_t c = 0; c < nc; ++c) {
      tc[c].tc        = &t.components[c];
      const uint8_t r = static_cast<uint8_t>(tc[c].nl() - below);
      full[c]         = tc[c].synth_full(r);
      for (float &v : full[c].d) v *= tc[c].ll_gain(r);
    }
    if (ox.empty()) {
      for (size_t c = 0; c < nc; ++c) {
        ox.push_back(full[c].x0);
        oy.push_back(full[c].y0);
      }
    }
    // With MCT the first three components share one geometry; otherwise each goes alone.
    const bool use_mct = mct && full[0].x0 == full[1].x0 && full[0].width() == full[1].width()
                         && full[0].width() == full[2].width() && full[0].height() == full[2].height();
    for (size_t c = 0; c < nc; ++c) {
      for (int32_t y = full[c].y0; y < full[c].y1; ++y)
        for (int32_t x = full[c].x0; x < full[c].x1; ++x) {
          float s_f;
          if (use_mct && c < 3) {
            float v[3] = {full[0].at(x, y) * tc[0].to_sample(), full[1].at(x, y) * tc[1].to_sample(),
                          full[2].at(x, y) * tc[2].to_sample()};
            if (tc[0].transformation() == 1)
              inverse_rct(v[0], v[1], v[2]);
            else
              inverse_ict(v[0], v[1], v[2]);
            s_f = v[c];
          } else {
            s_f = full[c].at(x, y) * tc[c].to_sample();
          }
          const int32_t maxv = S[c] ? (1 << (D[c] - 1)) - 1 : (1 << D[c]) - 1;
          const int32_t minv = S[c] ? -(1 << (D[c] - 1)) : 0;
          int32_t s          = static_cast<int32_t>(std::floor(s_f + tc[c].dc() + 0.5f));
          s                  = std::min(maxv, std::max(minv, s));
          const int32_t r = buf[c][static_cast<size_t>(y - oy[c]) * W[c] + static_cast<size_t>(x - ox[c])];
          const int32_t d = std::abs(s - r);
          max_diff        = std::max(max_diff, d);
          if (d != 0) ++mismatches;
          ++n;
        }
    }
  });
  for (int32_t *p : buf) delete[] p;
  std::printf("verify%s: %lld samples, %lld differ, max |diff| %d\n",
              below ? (" LL -" + std::to_string(below)).c_str() : "", n, mismatches, max_diff);
  return max_diff <= 1 ? 0 : 1;
}

// -bench N: one warm-up run, then N timed runs of the pipeline (GPU with -gpu), with the
// library's own decode to RGB as the baseline.  On the GPU the device, and the driver's
// shader cache, stay warm between runs; each run still creates its pipelines, which is
// reported apart.
struct Series {
  std::vector<double> v;
  void add(double x) { v.push_back(x); }
  double median() const {
    if (v.empty()) return 0;
    std::vector<double> w = v;
    std::sort(w.begin(), w.end());
    return w.size() % 2 ? w[w.size() / 2] : 0.5 * (w[w.size() / 2 - 1] + w[w.size() / 2]);
  }
  double min() const { return v.empty() ? 0 : *std::min_element(v.begin(), v.end()); }
};

int bench(const std::vector<uint8_t> &cs, const PipelineOptions &opt, bool use_gpu, int runs) {
  Series total, cpu, setup, pack, write, wait, readback;
  std::vector<Series> stage;
  bool timed = false;
  TextureResult last;
#ifdef GPUTEX_GPU
  std::unique_ptr<gpu::Device> dev;
  if (use_gpu) {
    std::string err;
    dev = gpu::create_device(g_backend, err);
    if (!dev) throw std::runtime_error("no GPU device: " + err);
    std::printf("device: %s\n", dev->name().c_str());
  }
#else
  if (use_gpu)
    throw std::runtime_error(
        "built without a GPU backend (OPENHTJ2K_GPUTEX_VULKAN / OPENHTJ2K_GPUTEX_WEBGPU)");
#endif
  for (int i = 0; i <= runs; ++i) {
#ifdef GPUTEX_GPU
    if (use_gpu && i == 1) {
      timed = dev->enable_timing();
      stage.assign(gpu::GPU_NUM_STAGES, Series());
    }
    if (timed) dev->reset_timing();
    last = use_gpu ? gpu::run_gpu_pipeline(cs, opt, *dev) : run_pipeline(cs, opt);
#else
    last = run_pipeline(cs, opt);
#endif
    if (i == 0) {
      std::printf("warm-up run: %.2f ms (+ %.2f ms pipeline creation)\n", last.stats.t_total_ms,
                  last.stats.t_setup_ms);
      continue;
    }
    total.add(last.stats.t_total_ms);
    cpu.add(last.stats.t_decode_ms);
    setup.add(last.stats.t_setup_ms);
    pack.add(last.stats.t_host_pack_ms);
    write.add(last.stats.t_host_write_ms);
    wait.add(last.stats.t_host_wait_ms);
    readback.add(last.stats.t_host_readback_ms);
#ifdef GPUTEX_GPU
    if (timed) {
      const std::vector<double> ms = dev->stage_ms();
      for (size_t k = 0; k < ms.size() && k < stage.size(); ++k) stage[k].add(ms[k]);
    }
#endif
  }
  size_t tex_bytes = 0;
  for (const MipLevel &m : last.mips) tex_bytes += m.blocks.size();
  size_t rgba_bytes = 0;
  for (const MipLevel &m : last.mips) rgba_bytes += size_t{m.width} * m.height * 4;

  std::printf("bench: %ux%u -> %s, %zu mips, %d runs after a warm-up: median (min) in ms\n", last.width,
              last.height, format_name(opt.format), last.mips.size(), runs);
  std::printf("  pipeline end to end             %9.2f (%.2f)\n", total.median(), total.min());
  std::printf(
      "    CPU: parse, CPU-decoded blocks %8.2f (%.2f)   threads %u%s%s\n", cpu.median(), cpu.min(),
      pipeline_threads(opt, codestream_is_ht(cs)),
      opt.threads != 0 ? "" : codestream_is_ht(cs) ? " (auto, HTJ2K: physical cores)" : " (auto, Part 1: all hardware threads)",
      !use_gpu || !codestream_is_ht(cs) ? ""  // Part 1: no HT blocks
      : last.stats.blocks_on_gpu        ? ", HT blocks on the GPU"
                                        : ", HT blocks on the CPU");
  if (use_gpu) {
    std::printf("    pipeline creation, not above  %9.2f (%.2f)\n", setup.median(), setup.min());
    std::printf("  host side (wall clock):\n");
    std::printf("    packing planes for upload     %9.2f (%.2f)\n", pack.median(), pack.min());
    std::printf("    writing them to the device    %9.2f (%.2f)   %.1f MB as 16-bit, %.1f MB as floats\n",
                write.median(), write.min(), static_cast<double>(last.stats.upload_int16_bytes) / 1048576.0,
                static_cast<double>(last.stats.upload_float_bytes) / 1048576.0);
    std::printf("    waiting for submitted work    %9.2f (%.2f)\n", wait.median(), wait.min());
    std::printf("    reading the blocks back       %9.2f (%.2f)\n", readback.median(), readback.min());
    if (timed) {
      double sum = 0;
      std::printf("  GPU time by stage (timestamps):\n");
#ifdef GPUTEX_GPU
      for (size_t k = 0; k < stage.size(); ++k) {
        if (stage[k].median() == 0 && stage[k].min() == 0) continue;
        std::printf("    %-29s %9.3f (%.3f)\n", gpu::gpu_stage_name(static_cast<uint32_t>(k)),
                    stage[k].median(), stage[k].min());
        sum += stage[k].median();
      }
#endif
      std::printf("    %-29s %9.3f\n", "sum of the medians", sum);
    } else {
      std::printf("  GPU time by stage: not available on this backend\n");
    }
  }
  // Baseline: the library's decode to RGB (what a full bitmap decode costs).
  for (uint32_t th : {opt.threads, 0u}) {
    if (th == 0 && opt.threads == 0) continue;
    Series lib;
    uint32_t w = 0, h = 0;
    for (int i = 0; i <= runs; ++i) {
      double t = 0;
      library_decode(cs, opt.reduce, th, w, h, t);
      if (i > 0) lib.add(t);
    }
    std::printf("  baseline: library decode to RGB %9.2f (%.2f)   threads %s\n", lib.median(), lib.min(),
                th == 0 ? "auto" : std::to_string(th).c_str());
  }
  std::printf("  data for the GPU: %.2f MB compressed texture (all mips) vs %.2f MB as RGBA8\n",
              static_cast<double>(tex_bytes) / 1048576.0, static_cast<double>(rgba_bytes) / 1048576.0);
  return 0;
}

#ifdef GPUTEX_GPU
// -gpu_verify: the GPU synthesis (stage 3 kernel) against the CPU reference, for every
// resolution of every tile-component.
int gpu_verify(const std::vector<uint8_t> &cs, uint8_t reduce) {
  std::string err;
  std::unique_ptr<gpu::Device> dev = gpu::create_device(g_backend, err);
  if (!dev) {
    std::fprintf(stderr, "no GPU device: %s\n", err.c_str());
    return 77;  // "skipped" for CTest
  }
  std::printf("device: %s\n", dev->name().c_str());
  gpu::GpuTile tile(*dev);
  open_htj2k::openhtj2k_decoder dec(cs.data(), cs.size(), reduce, 1);
  dec.parse();
  double max_err = 0;  // in sample units
  long long n = 0, exact_mismatch = 0;
  bool have_rev = false;
  dec.invoke_subbands(nullptr, [&](const open_htj2k::subband_tile &t) {
    const uint16_t nc = static_cast<uint16_t>(t.components.size());
    tile.upload(t, nc);
    for (uint16_t c = 0; c < nc; ++c) tile.synthesize(c, tile.comp(c).nl());
    tile.submit();
    for (uint16_t c = 0; c < nc; ++c) {
      const TileComp &tc = tile.comp(c);
      Plane cpu          = tc.synth_full(0);
      for (uint8_t r = 0; r <= tc.nl(); ++r) {
        if (r > 0) cpu = tc.synth(r, cpu.ref(), tc.u0(r), tc.u1(r), tc.v0(r), tc.v1(r));
        const Plane g     = tile.read(tile.ll(c, r));
        const double unit = tc.to_sample() * tc.ll_gain(r);
        for (size_t i = 0; i < cpu.d.size(); ++i) {
          const double d = std::fabs(static_cast<double>(g.d[i]) - cpu.d[i]) * unit;
          max_err        = std::max(max_err, d);
          if (tc.transformation() == 1 && g.d[i] != cpu.d[i]) ++exact_mismatch;
          ++n;
        }
      }
      if (tc.transformation() == 1) have_rev = true;
    }
  });
  std::printf("gpu_verify: %lld samples, max |GPU - CPU| %.6f (sample units)", n, max_err);
  if (have_rev) std::printf(", 5/3 samples not bit-exact: %lld", exact_mismatch);
  std::printf("\n");
  return (max_err <= 0.01 && exact_mismatch == 0) ? 0 : 1;
}

// -gpu_verify_decode: the GPU HT block decoder (stage 2 kernel) against the library's own,
// bit for bit, on every HT code-block of every tile-component.  The planes go to the GPU
// with the blocks' samples set to NaN, so that each one must be written by the kernel.
int gpu_verify_decode(const std::vector<uint8_t> &cs, uint8_t reduce, uint32_t threads) {
  std::string err;
  std::unique_ptr<gpu::Device> dev = gpu::create_device(g_backend, err);
  if (!dev) {
    std::fprintf(stderr, "no GPU device: %s\n", err.c_str());
    return 77;  // "skipped" for CTest
  }
  std::printf("device: %s\n", dev->name().c_str());
  gpu::GpuTile tile(*dev);
  gpu::GpuHtDecoder ht(*dev);
  open_htj2k::openhtj2k_decoder dec(cs.data(), cs.size(), reduce, threads);
  dec.parse();
  open_htj2k::subband_options so;
  so.defer_ht      = true;
  so.also_decode   = true;
  long long blocks = 0, samples = 0, mismatch = 0, by_passes[4] = {0, 0, 0, 0};
  const float nan  = std::numeric_limits<float>::quiet_NaN();
  auto plane_index = [](uint8_t r, uint8_t o) -> size_t {
    return r == 0 ? 0 : 1 + 3u * (r - 1u) + (o - 1u);
  };
  dec.invoke_subbands(
      nullptr,
      [&](const open_htj2k::subband_tile &t) {
        const uint16_t nc          = static_cast<uint16_t>(t.components.size());
        open_htj2k::subband_tile p = t;
        std::vector<std::vector<float>> store;
        for (uint16_t c = 0; c < nc; ++c)
          for (open_htj2k::subband_plane &pl : p.components[c].planes) {
            const size_t n = size_t{pl.stride} * (pl.y1 - pl.y0);
            store.emplace_back(pl.data, pl.data + n);
            pl.data = store.back().data();
          }
        for (const open_htj2k::subband_ht_block &b : t.ht_blocks) {
          const open_htj2k::subband_plane &pl =
              p.components[b.component].planes[plane_index(b.resolution, b.orientation)];
          float *d = const_cast<float *>(pl.data);
          for (uint32_t y = 0; y < b.height; ++y)
            for (uint32_t x = 0; x < b.width; ++x)
              d[size_t{b.y0 - pl.y0 + y} * pl.stride + (b.x0 - pl.x0 + x)] = nan;
        }
        tile.upload(p, nc);
        ht.decode(p, tile, nc);
        tile.submit();
        ht.check();
        std::vector<std::vector<Plane>> gpu_planes(nc);
        for (const open_htj2k::subband_ht_block &b : t.ht_blocks) {
          std::vector<Plane> &gp = gpu_planes[b.component];
          const size_t pi        = plane_index(b.resolution, b.orientation);
          if (gp.empty()) gp.resize(t.components[b.component].planes.size());
          if (gp[pi].d.empty())
            gp[pi] = tile.read(b.resolution == 0 ? tile.ll(b.component, 0)
                                                 : tile.band(b.component, b.resolution, b.orientation));
          const open_htj2k::subband_plane &cpu = t.components[b.component].planes[pi];
          long long bad                        = 0;
          for (uint32_t y = 0; y < b.height; ++y)
            for (uint32_t x = 0; x < b.width; ++x) {
              const float g = gp[pi].at(static_cast<int32_t>(b.x0 + x), static_cast<int32_t>(b.y0 + y));
              const float c = cpu.data[size_t{b.y0 - cpu.y0 + y} * cpu.stride + (b.x0 - cpu.x0 + x)];
              if (std::memcmp(&g, &c, sizeof(float)) != 0) {
                if (mismatch + bad < 4) std::printf("  sample (%u, %u): GPU %g, library %g\n", x, y, g, c);
                ++bad;
              }
            }
          if (bad != 0 && mismatch == 0)
            std::printf(
                "first mismatch: tile %u component %u resolution %u band %u block (%u, %u) %ux%u, %u "
                "passes: %lld samples\n",
                t.tile, b.component, b.resolution, b.orientation, b.x0, b.y0, b.width, b.height,
                b.num_ht_passes, bad);
          mismatch += bad;
          samples += static_cast<long long>(b.width) * b.height;
          ++blocks;
          ++by_passes[b.num_ht_passes];
        }
      },
      so);
  std::printf(
      "gpu_verify_decode: %lld HT code-blocks (cleanup only %lld, + SigProp %lld, + MagRef %lld), "
      "%lld samples, not bit-exact: %lld\n",
      blocks, by_passes[1], by_passes[2], by_passes[3], samples, mismatch);
  if (blocks == 0) {
    std::printf("no HT code-blocks to check\n");
    return 77;
  }
  return mismatch == 0 ? 0 : 1;
}

// -gpu_verify_int16: the subbands the library keeps as 16-bit integers, uploaded and
// expanded to floats on the GPU, against the library's float planes, bit for bit.
int gpu_verify_int16(const std::vector<uint8_t> &cs, uint8_t reduce, uint32_t threads) {
  std::string err;
  std::unique_ptr<gpu::Device> dev = gpu::create_device(g_backend, err);
  if (!dev) {
    std::fprintf(stderr, "no GPU device: %s\n", err.c_str());
    return 77;  // "skipped" for CTest
  }
  std::printf("device: %s\n", dev->name().c_str());
  // The library's float planes of every tile, as the reference.
  std::vector<std::vector<std::vector<Plane>>> ref;
  {
    open_htj2k::openhtj2k_decoder dec(cs.data(), cs.size(), reduce, threads);
    dec.parse();
    dec.invoke_subbands(nullptr, [&](const open_htj2k::subband_tile &t) {
      ref.emplace_back();
      for (const open_htj2k::subband_tile_component &tc : t.components) {
        ref.back().emplace_back();
        for (const open_htj2k::subband_plane &pl : tc.planes) {
          const PlaneRef r = to_ref(pl);
          Plane p(r.x0, r.y0, r.x1, r.y1);
          for (int32_t y = r.y0; y < r.y1; ++y)
            for (int32_t x = r.x0; x < r.x1; ++x) p.at(x, y) = r.at(x, y);
          ref.back().back().push_back(std::move(p));
        }
      }
    });
  }
  gpu::GpuTile tile(*dev);
  open_htj2k::openhtj2k_decoder dec(cs.data(), cs.size(), reduce, threads);
  dec.parse();
  open_htj2k::subband_options so;
  so.skip_unused_planes = true;
  so.int16_planes       = true;
  long long planes16 = 0, planes32 = 0, samples = 0, mismatch = 0;
  size_t ti = 0;
  dec.invoke_subbands(
      nullptr,
      [&](const open_htj2k::subband_tile &t) {
        const uint16_t nc = static_cast<uint16_t>(t.components.size());
        tile.upload(t, nc);
        tile.submit();
        for (uint16_t c = 0; c < nc; ++c) {
          const open_htj2k::subband_tile_component &tc = t.components[c];
          for (size_t pi = 0; pi < tc.planes.size(); ++pi) {
            const open_htj2k::subband_plane &pl = tc.planes[pi];
            if (pl.idata != nullptr)
              ++planes16;
            else if (pl.data != nullptr)
              ++planes32;
            const Plane g  = tile.read(pi == 0 ? tile.ll(c, 0)
                                               : tile.band(c, static_cast<uint8_t>(1 + (pi - 1) / 3),
                                                           static_cast<uint8_t>(1 + (pi - 1) % 3)));
            const Plane &r = ref.at(ti).at(c).at(pi);
            long long bad  = 0;
            for (size_t i = 0; i < r.d.size(); ++i)
              if (std::memcmp(&g.d[i], &r.d[i], sizeof(float)) != 0) {
                if (mismatch + bad < 4)
                  std::printf("  tile %zu component %u plane %zu sample %zu: GPU %g, library %g%s\n", ti, c,
                              pi, i, g.d[i], r.d[i], pl.idata != nullptr ? " (16-bit)" : "");
                ++bad;
              }
            mismatch += bad;
            samples += static_cast<long long>(r.d.size());
          }
        }
        ++ti;
      },
      so);
  std::printf(
      "gpu_verify_int16: %lld planes as 16-bit integers, %lld as floats, %lld samples, "
      "not bit-exact: %lld\n",
      planes16, planes32, samples, mismatch);
  if (planes16 == 0) {
    std::printf("no 16-bit planes to check\n");
    return mismatch == 0 ? 77 : 1;
  }
  return mismatch == 0 ? 0 : 1;
}

// -gpu_verify_fused: the GPU pipeline (stages 3-4 on the GPU) against the CPU pipeline:
// the pixels of mips 0 and 1 the encoders see, and the blocks of every mip.
int gpu_verify_fused(const std::vector<uint8_t> &cs, const PipelineOptions &opt_in) {
  std::string err;
  std::unique_ptr<gpu::Device> dev = gpu::create_device(g_backend, err);
  if (!dev) {
    std::fprintf(stderr, "no GPU device: %s\n", err.c_str());
    return 77;
  }
  std::printf("device: %s\n", dev->name().c_str());
  PipelineOptions opt     = opt_in;
  opt.capture_pixels      = true;
  opt.mips                = true;
  const TextureResult cpu = run_pipeline(cs, opt);
  const TextureResult gpu = gpu::run_gpu_pipeline(cs, opt, *dev);
  int rc                  = 0;
  auto report = [&](const char *name, const std::vector<float> &g, const std::vector<float> &c) {
    if (g.size() != c.size()) {
      std::printf("%s: size differs (GPU %zu, CPU %zu)\n", name, g.size(), c.size());
      rc = 1;
      return;
    }
    double maxd = 0, se = 0;
    for (size_t i = 0; i < g.size(); ++i) {
      const double d = std::fabs(static_cast<double>(g[i]) - c[i]);
      maxd           = std::max(maxd, d);
      se += d * d;
    }
    const double mse = g.empty() ? 0 : se / static_cast<double>(g.size());
    std::printf("%s: %zu values, max |GPU - CPU| %.4f, PSNR %.2f dB (0..255 scale)\n", name, g.size(), maxd,
                mse == 0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse));
    if (maxd > 0.5) rc = 1;  // fp16 pixels: |error| <= 0.0625 (8-bit) plus rounding
  };
  report("mip 0 pixels", gpu.mip0_rgb, cpu.mip0_rgb);
  report("mip 1 pixels", gpu.mip1_rgb, cpu.mip1_rgb);
  if (gpu.mips.size() != cpu.mips.size()) {
    std::printf("mip count differs (GPU %zu, CPU %zu)\n", gpu.mips.size(), cpu.mips.size());
    return 1;
  }
  const char *fname = format_name(opt.format);
  const size_t bb    = block_bytes(opt.format);
  size_t rest_same = 0, rest_n = 0;
  for (size_t k = 0; k < cpu.mips.size(); ++k) {
    const MipLevel &gm = gpu.mips[k], &cm = cpu.mips[k];
    if (gm.blocks.size() != cm.blocks.size()) {
      std::printf("mip %zu: block count differs\n", k);
      rc = 1;
      continue;
    }
    size_t same = 0;
    for (size_t b = 0; b < gm.blocks.size(); b += bb)
      if (std::memcmp(&gm.blocks[b], &cm.blocks[b], bb) == 0) ++same;
    const size_t n = gm.blocks.size() / bb;
    if (k > 4) {  // the rest in one line
      rest_same += same;
      rest_n += n;
      if (k + 1 == cpu.mips.size())
        std::printf("mips 5..%zu %s: %zu / %zu blocks identical\n", k, fname, rest_same, rest_n);
      continue;
    }
    const std::vector<uint8_t> gd = decode_texture(gm, opt.format), cd = decode_texture(cm, opt.format);
    std::printf("mip %zu %s: %zu / %zu blocks identical (%.2f%%)", k, fname, same, n,
                100.0 * static_cast<double>(same) / static_cast<double>(n));
    if (k < 2) {
      const std::vector<float> &pix = k == 0 ? cpu.mip0_rgb : cpu.mip1_rgb;
      const double pg = psnr(pix, gd), pc = psnr(pix, cd);
      std::printf("; PSNR vs CPU pixels: GPU %.2f dB, CPU %.2f dB", pg, pc);
      if (std::fabs(pg - pc) > 0.1) rc = 1;
    } else {
      std::printf("; PSNR GPU vs CPU texture %.2f dB", psnr(gd, cd));
    }
    // Alpha: the fp16 pixels between the GPU kernels can turn an alpha that rounds near a
    // half step by 1 (lossy alpha); at least 50 dB, else something is broken.
    if (format_has_alpha(opt.format)) {
      const double pa = psnr(decode_alpha(gm, opt.format), decode_alpha(cm, opt.format));
      std::printf("; alpha GPU vs CPU %.2f dB", pa);
      if (pa < 50.0) rc = 1;
    }
    std::printf("\n");
  }
  std::printf("GPU texture upload: %s\n", gpu.uploaded ? "done" : "format not supported by the device");
  return rc;
}
#endif

void print_stats(const PipelineStats &s) {
  if (s.t_setup_ms > 0)
    std::printf("  GPU setup (pipeline creation) %.2f ms, not in the total below\n", s.t_setup_ms);
  std::printf("  time  total %.2f ms = decode %.2f + coarse %.2f + fused %.2f + coarse mips %.2f\n",
              s.t_total_ms, s.t_decode_ms, s.t_coarse_ms, s.t_fused_ms, s.t_deferred_ms);
  std::printf("  code-blocks decoded %llu / %llu (bytes %llu / %llu)\n",
              static_cast<unsigned long long>(s.cblk_decoded),
              static_cast<unsigned long long>(s.cblk_total),
              static_cast<unsigned long long>(s.cblk_bytes_decoded),
              static_cast<unsigned long long>(s.cblk_bytes_total));
  std::printf(
      "  finest chroma code-blocks decoded %llu / %llu; regions with chroma synthesis %llu / %llu\n",
      static_cast<unsigned long long>(s.chroma_fine_cblk_decoded),
      static_cast<unsigned long long>(s.chroma_fine_cblk),
      static_cast<unsigned long long>(s.regions_chroma_synth), static_cast<unsigned long long>(s.regions));
  if (s.gpu_cblk_decoded > 0)
    std::printf("  HT code-blocks decoded on the GPU %llu (bytes %llu)\n",
                static_cast<unsigned long long>(s.gpu_cblk_decoded),
                static_cast<unsigned long long>(s.gpu_cblk_bytes));
  std::printf("  mip 0 blocks %llu, flat by hints %llu\n", static_cast<unsigned long long>(s.blocks_mip0),
              static_cast<unsigned long long>(s.blocks_flat));
}

}  // namespace

int main(int argc, char *argv[]) {
  std::string in, out, ppm, original;
  PipelineOptions opt;
  double expect_alpha_psnr = 0;  // -compare: fail if mip 0's alpha is below this (dB)
  bool compare = false, do_verify = false, verify_ll = false, do_gpu_verify = false, do_gpu_fused = false,
       do_gpu_decode = false, do_gpu_int16 = false, use_gpu = false;
  int bench_runs = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next           = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value after %s\n", a.c_str());
        std::exit(EXIT_FAILURE);
      }
      return argv[++i];
    };
    if (a == "-i")
      in = next();
    else if (a == "-o")
      out = next();
    else if (a == "-format") {
      const std::string v = next();
      if (v == "bc1")
        opt.format = TexFormat::BC1;
      else if (v == "etc2")
        opt.format = TexFormat::ETC2;
      else if (v == "bc3")
        opt.format = TexFormat::BC3;
      else if (v == "etc2a" || v == "etc2_rgba")
        opt.format = TexFormat::ETC2_RGBA;
      else {
        usage(argv[0]);
        return EXIT_FAILURE;
      }
    } else if (a == "-chroma") {
      const std::string v = next();
      if (v == "auto")
        opt.chroma_detail = ChromaDetail::Auto;
      else if (v == "skip")
        opt.chroma_detail = ChromaDetail::Skip;
      else if (v == "full")
        opt.chroma_detail = ChromaDetail::Full;
      else {
        usage(argv[0]);
        return EXIT_FAILURE;
      }
    } else if (a == "-chroma_bpc")
      opt.chroma_bits_per_coef = std::stof(next());
    else if (a == "-upsample") {
      const std::string v = next();
      opt.chroma_upsample = (v == "synth") ? ChromaUpsample::Synth : ChromaUpsample::Nearest;
    } else if (a == "-reference")
      opt.guided = false;
    else if (a == "-nohints")
      opt.use_hints = false;
    else if (a == "-hints")
      opt.gpu_bc1_hints = true;
    else if (a == "-flat")
      opt.flat_threshold = std::stof(next());
    else if (a == "-nomips")
      opt.mips = false;
    else if (a == "-refine")
      opt.enc.refine_iters = std::stoi(next());
    else if (a == "-luma_indices")
      opt.enc.luma_indices = true;
    else if (a == "-luma_fit")
      opt.enc.luma_fit = true;
    else if (a == "-hinted_flip")
      opt.enc.both_flips = false;
    else if (a == "-eac_fast")
      opt.enc.eac_fast = true;
    else if (a == "-planar_energy")
      opt.enc.planar_energy = std::stof(next());
    else if (a == "-reduce")
      opt.reduce = static_cast<uint8_t>(std::stoi(next()));
    else if (a == "-threads")
      opt.threads = static_cast<uint32_t>(std::stoi(next()));
    else if (a == "-ppm")
      ppm = next();
    else if (a == "-compare")
      compare = true;
    else if (a == "-expect_alpha_psnr")
      expect_alpha_psnr = std::stod(next());
    else if (a == "-original")
      original = next();
    else if (a == "-verify")
      do_verify = true;
    else if (a == "-verify_ll")
      do_verify = verify_ll = true;
    else if (a == "-gpu_verify")
      do_gpu_verify = true;
    else if (a == "-gpu_verify_fused")
      do_gpu_fused = true;
    else if (a == "-gpu_verify_int16")
      do_gpu_int16 = true;
    else if (a == "-gpu_verify_decode")
      do_gpu_decode = true;
    else if (a == "-bench")
      bench_runs = std::max(1, std::stoi(next()));
    else if (a == "-region_batch")
      opt.region_batch = static_cast<uint32_t>(std::stoul(next()));
    else if (a == "-strip_tail")
      opt.strip_tail = static_cast<uint32_t>(std::stoul(next()));
    else if (a == "-strip_rows")
      opt.strip_rows = static_cast<uint32_t>(std::stoul(next()));
    else if (a == "-float_upload")
      opt.int16_upload = false;
    else if (a == "-cpu_decode")
      opt.block_decode = PipelineOptions::BlockDecode::Cpu;
    else if (a == "-gpu_decode")
      opt.block_decode = PipelineOptions::BlockDecode::Gpu;
    else if (a == "-gpu")
      use_gpu = true;
    else if (a == "-backend")
      g_backend = next();
    else if (a == "-h" || a == "--help") {
      usage(argv[0]);
      return EXIT_SUCCESS;
    } else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      usage(argv[0]);
      return EXIT_FAILURE;
    }
  }
  if (in.empty()) {
    usage(argv[0]);
    return EXIT_FAILURE;
  }
  try {
    const std::vector<uint8_t> cs = read_file(in);
    if (do_gpu_verify || do_gpu_fused || do_gpu_decode || do_gpu_int16) {
#ifdef GPUTEX_GPU
      if (do_gpu_decode) return gpu_verify_decode(cs, opt.reduce, opt.threads);
      if (do_gpu_int16) return gpu_verify_int16(cs, opt.reduce, opt.threads);
      return do_gpu_fused ? gpu_verify_fused(cs, opt) : gpu_verify(cs, opt.reduce);
#else
      std::fprintf(stderr,
                   "built without a GPU backend (OPENHTJ2K_GPUTEX_VULKAN / OPENHTJ2K_GPUTEX_WEBGPU)\n");
      return EXIT_FAILURE;
#endif
    }
    if (do_verify) {
      int rc = verify(cs, opt.reduce);
      for (uint8_t k = 1; k <= (verify_ll ? 3 : 0); ++k) {
        try {
          rc |= verify(cs, opt.reduce, k);
        } catch (std::exception &) {
          break;
        }
      }
      return rc;
    }

    if (bench_runs > 0) return bench(cs, opt, use_gpu, bench_runs);
    opt.capture_pixels = compare;
    TextureResult tex;
    if (use_gpu) {
#ifdef GPUTEX_GPU
      std::string err;
      std::unique_ptr<gpu::Device> dev = gpu::create_device(g_backend, err);
      if (!dev) throw std::runtime_error("no GPU device: " + err);
      std::printf("device: %s\n", dev->name().c_str());
      tex = gpu::run_gpu_pipeline(cs, opt, *dev);
      std::printf("GPU texture upload: %s\n", tex.uploaded ? "done" : "format not supported by the device");
#else
      throw std::runtime_error(
          "built without a GPU backend (OPENHTJ2K_GPUTEX_VULKAN / OPENHTJ2K_GPUTEX_WEBGPU)");
#endif
    } else {
      tex = run_pipeline(cs, opt);
    }
    const char *fmtname = format_name(opt.format);
    std::printf("%s: %ux%u -> %s, %zu mip level(s)\n", in.c_str(), tex.width, tex.height, fmtname,
                tex.mips.size());
    print_stats(tex.stats);
    if (!out.empty()) {
      const bool dds = out.size() > 4 && out.substr(out.size() - 4) == ".dds";
      if (dds)
        write_dds(out, tex, opt.format);
      else
        write_ktx(out, tex, opt.format);
    }
    const std::vector<uint8_t> mip0 = decode_texture(tex.mips[0], opt.format);
    if (!ppm.empty()) write_ppm(ppm, mip0, tex.width, tex.height);

    bool compare_failed = false;
    if (compare) {
      uint32_t w, h;
      double t_lib;
      const bool has_alpha = format_has_alpha(opt.format);
      std::vector<uint8_t> lib_a;
      const std::vector<uint8_t> lib =
          library_decode(cs, opt.reduce, opt.threads, w, h, t_lib, &lib_a, &opt);
      const auto t0      = std::chrono::steady_clock::now();
      TextureResult reft = encode_rgb_reference(lib, w, h, opt.format, false, &lib_a);
      const double t_ref =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      const std::vector<uint8_t> ref0 = decode_texture(reft.mips[0], opt.format);
      std::printf("compare (mip 0, PSNR in dB against the library's decode):\n");
      std::printf("  pipeline pixels before encoding  %6.2f   (chroma skipping / upsampling)\n",
                  psnr(tex.mip0_rgb, lib));
      std::printf("  pipeline texture                 %6.2f\n", psnr(mip0, lib));
      std::printf("  full decode + reference encoder  %6.2f\n", psnr(ref0, lib));
      if (has_alpha) {
        const double pa = psnr(decode_alpha(tex.mips[0], opt.format), lib_a);
        std::printf("  alpha: pipeline texture %6.2f, full decode + reference encoder %6.2f\n", pa,
                    psnr(decode_alpha(reft.mips[0], opt.format), lib_a));
        if (pa < expect_alpha_psnr) {
          std::printf("alpha below the expected %.2f dB\n", expect_alpha_psnr);
          compare_failed = true;
        }
      }
      std::printf(
          "  time: library decode %.2f ms + reference encode %.2f ms (mip 0 only) vs pipeline %.2f ms\n",
          t_lib, t_ref, tex.stats.t_total_ms);
      // Mips taken from the LL bands, against the library's decode at reduced resolution.
      for (size_t k = 1; k < tex.mips.size() && k <= 4; ++k) {
        uint32_t rw, rh;
        double t_r;
        std::vector<uint8_t> red, red_a;
        try {
          red = library_decode(cs, static_cast<uint8_t>(opt.reduce + k), 1, rw, rh, t_r, &red_a, &opt);
        } catch (std::exception &) {
          break;
        }
        const MipLevel &m              = tex.mips[k];
        const std::vector<uint8_t> dec = decode_texture(m, opt.format);
        const uint32_t cw = std::min(rw, m.width), ch = std::min(rh, m.height);
        std::vector<uint8_t> a, b;
        for (uint32_t y = 0; y < ch; ++y)
          for (uint32_t x = 0; x < cw; ++x)
            for (size_t q = 0; q < 3; ++q) {
              a.push_back(dec[(static_cast<size_t>(y) * m.width + x) * 3 + q]);
              b.push_back(red[(static_cast<size_t>(y) * rw + x) * 3 + q]);
            }
        const TextureResult rr          = encode_rgb_reference(red, rw, rh, opt.format, false, &red_a);
        const std::vector<uint8_t> rdec = decode_texture(rr.mips[0], opt.format);
        std::vector<uint8_t> c2;
        for (uint32_t y = 0; y < ch; ++y)
          for (uint32_t x = 0; x < cw; ++x)
            for (size_t q = 0; q < 3; ++q) c2.push_back(rdec[(static_cast<size_t>(y) * rw + x) * 3 + q]);
        std::printf("  mip %zu (vs library decode at -reduce %zu): pipeline %6.2f, reference %6.2f", k,
                    opt.reduce + k, psnr(a, b), psnr(c2, b));
        if (has_alpha) {
          const std::vector<uint8_t> da = decode_alpha(m, opt.format), ra = decode_alpha(rr.mips[0], opt.format);
          std::vector<uint8_t> pa, qa, la;
          for (uint32_t y = 0; y < ch; ++y)
            for (uint32_t x = 0; x < cw; ++x) {
              pa.push_back(da[static_cast<size_t>(y) * m.width + x]);
              qa.push_back(ra[static_cast<size_t>(y) * rw + x]);
              la.push_back(red_a[static_cast<size_t>(y) * rw + x]);
            }
          std::printf("; alpha %6.2f, reference %6.2f", psnr(pa, la), psnr(qa, la));
        }
        std::printf("\n");
      }
      if (!original.empty()) {
        std::vector<uint8_t> org;
        uint32_t ow, oh;
        if (read_ppm(original, org, ow, oh) && ow == w && oh == h) {
          std::printf("against the original:\n");
          std::printf("  library decode                   %6.2f\n", psnr(lib, org));
          std::printf("  pipeline texture                 %6.2f\n", psnr(mip0, org));
          std::printf("  full decode + reference encoder  %6.2f\n", psnr(ref0, org));
        } else {
          std::printf("(original %s not read or of another size)\n", original.c_str());
        }
      }
    }
    if (compare_failed) return EXIT_FAILURE;
  } catch (std::exception &e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
