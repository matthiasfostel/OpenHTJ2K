# JPEG 2000 → GPU texture pipeline (EXPERIMENTAL)

`open_htj2k_gputex` turns a JPEG 2000 / HTJ2K codestream into a GPU block-compressed
texture (BC1 or ETC2 RGB8, or with alpha BC3 or ETC2 RGBA8, with mips) **from the wavelet
coefficients**, without first
decoding a full-resolution RGB bitmap. It is the CPU reference implementation of a GPU
compute pipeline: every stage is written as the kernel it is meant to become, so the GPU
port can be checked against it sample for sample.

## Pipeline

```
codestream ─► 1 plan ─► 2 block decode ─► 3 coarse synthesis ─► 4 fused synthesis + encode ─► KTX/DDS
              (filter)   (library)          (full LL planes,       (per 32x32 region: 2 luma
                                             mips 2.. from LL)       levels + halo, chroma, BC1/ETC2
                                                                     blocks of mips 0 and 1)
```

| Stage | Code | What it does |
|---|---|---|
| 1 plan | `texture_pipeline.cpp`, `run_pipeline` (filter) | Decides per code-block whether to decode it. Finest-level chroma detail is decoded only when its coded size says it carries detail (`-chroma auto`, threshold in coded bits per coefficient). |
| 2 decode | `source/core/coding/subband_extract.cpp` | New library entry point `openhtj2k_decoder::invoke_subbands()`: code-blocks → dequantized subband planes, handed over tile by tile. No IDWT, no colour transform. |
| 3 coarse | `Pipeline::tile` (stage 3) | Full-plane synthesis of the coarse levels: luma to LL2, chroma to LL1. Mips 2..NL come straight from the LL bands. |
| 4 fused | `Pipeline::tile` (stage 4) | Per 32×32 region: the last two luma levels synthesized with a halo (4 samples for 9/7, 2 for 5/3); chroma synthesized from LL1 with zero detail where its finest detail was skipped; mip 0 and mip 1 blocks encoded at once. |
| synthesis | `wavelet_synth.cpp` | Window synthesis with whole-sample symmetric extension; identical inside the window to synthesizing the whole tile. |
| codecs | `block_codecs.cpp` | BC1 and ETC2 (individual, differential, planar) encoders, guided and reference, the BC3 and EAC alpha block encoders, plus decoders. |

Only mips 2 and smaller (1/16 of the pixels and less) are assembled as small float images
before encoding. Mip 0 and mip 1 exist only per region.

## Library addition

`source/core/interface/subband_access.hpp` and `openhtj2k_decoder::invoke_subbands(filter, sink)`
(additive; no existing behaviour changes, the full test suite passes):

- `filter(const subband_codeblock_info&)` is asked about every code-block with coded data
  (tile, component, resolution, orientation, position, passes, bytes); `false` skips its
  block decoding (its samples are zero).
- `sink(const subband_tile&)` receives every subband plane of a tile.
- Units: 5/3 coefficients are integers in sample units. 9/7 coefficients have K and 1/K
  already applied and are scaled by 2^(13 − bitdepth). Synthesis = the Annex F lifting
  steps without the K step, horizontal pass first.
- An intermediate 9/7 LL band is K times too large per axis for every level above it
  (the decoder folds K into dequantization for the finest decoded resolution).
  `TileComp::ll_gain()` corrects for this wherever an LL band is used as an image.
- Supported: 9/7 and 5/3, any tiling, Part 1 and HT block coders. Not supported: ATK and
  DFS (Part 2).
- `invoke_subbands(filter, sink, options)` with `subband_options::defer_ht` hands the HT
  code-blocks over undecoded: `subband_tile::ht_blocks` (position, size, passes, `pLSB`,
  `M_b`, the library's own dequantization scale, segment lengths `Lcup`, `Scup`, `Lref`)
  and their bytes in `subband_tile::ht_data`. The library first runs its own segment checks,
  and it still decodes the blocks it would refuse or warn about in setup, Part 1 blocks,
  region-of-interest components and blocks with only placeholder passes.
  `also_decode` decodes the deferred blocks too, so a second decoder can be checked against
  the library. `openhtj2k_decoder::ht_tables()` exposes the cleanup pass's CxtVLC and UVLC
  tables.
- `skip_unused_planes` allocates only the planes the library decodes a block into; the
  others have `data == nullptr` (all zeros, or filled by the deferred blocks).
- `int16_planes` keeps a plane as 16-bit integers (`subband_plane::idata`, half the memory)
  when its quantization indices fit: no ROI shift and `M_b` ≤ 15 for 5/3, ≤ 14 for 9/7
  (one more bit for the reconstruction mid-point). Sample = `float(idata[i]) * iscale`,
  which is the library's float sample bit for bit: the integer has at most 15 significant
  bits, so the conversion is exact, and the one multiply rounds as `j2k_dequant`'s does. The
  blocks are decoded to indices (`j2k_decode_indices`, `htj2k_decode_indices`) and
  converted with a per-sample check; a plane with a sample that does not fit is decoded
  again into floats.
- `strip_rows` hands a tile over in steps: first the planes `strip_plane(component,
  resolution)` leaves out, complete, then the others in strips of that many rows of the
  finest resolution, top to bottom. Every call carries the same planes; `y_done` says how
  many rows of each are final, and `ht_blocks` holds the step's deferred blocks. A plane
  with deferred HT blocks goes whole in step 0 (the GPU decodes all of them at once; in
  strips its HT kernel ran 4× slower). The thread pool decodes the blocks in step order
  without stopping between steps, so the sink overlaps the next step's decoding.
  `strip_halo` puts each code-block into the strip that first needs it (its rows minus
  the consumer's filter reach), so the regions of a strip can run right after it.
  `strip_tail` cuts the tile's last `strip_rows` rows into smaller strips, halving toward
  the bottom down to that many rows (512 and 64: ..., 512, 256, 128, 64, 64), so that less
  is left for the caller after the last step. Code-blocks set the granularity: a 64-row
  code-block of the finest level spans 128 rows of it, so smaller strips merge.

## Usage

```
open_htj2k_gputex -i in.j2c -o out.ktx -format bc1|etc2|bc3|etc2a [-compare -original src.ppm]
open_htj2k_gputex -i in.j2c -o out.dds -format bc1|bc3
open_htj2k_gputex -i in.j2c -verify      # synthesis vs the library's decode
```

`-compare` also decodes with the library, encodes those pixels with the reference
encoder, and prints PSNR for mip 0 and for mips 1–4 against the library's `-reduce k`
decode (with alpha formats, also the alpha's PSNR). `-h` lists the encoder switches used
for the measurements below.

## Alpha: BC3 and ETC2 RGBA8

`-format bc3` (DXT5) and `-format etc2a` (ETC2 RGBA8 with EAC alpha) write 16-byte blocks:
an alpha block, then the colour block of BC1 / ETC2 RGB8 (BC3 always decodes its colour
block in 4-colour mode; the BC1 encoders never use the 3-colour mode's black, so they serve
as they are). The alpha comes from the codestream's alpha component: the 4th of an RGBA
codestream, the 2nd of grey + alpha; a codestream without one gets alpha 255. The opaque
formats no longer decode a 4th component at all (an RGBA stream as BC1: 139 of 221
code-blocks decoded instead of 203).

The alpha component goes through the pipeline like luma: its finest detail is never
skipped (it is not chroma), it is synthesized to full resolution with the other luma-like
components (on the GPU: a fourth tile buffer, which keeps the fused kernels at 8 storage
buffers, WebGPU's baseline, and a fourth plane of fp16 pixels), and it takes no part in the
wavelet hints, which guide the colour encoder. The coarse mips' images are RGBA.

The alpha block encoders (`bc3_alpha_encode`, `eac_alpha_encode`; `shaders/alpha.slang`
step for step) work on 8-bit alpha (rounded half up) with integer arithmetic only, so that
the same alpha gives the same block on the CPU and the GPU:
- BC3: the 8-value mode on endpoints around the block's range (±1), then one round of
  least squares (exact integer rounding); where the block has a 0 or a 255, also the
  6-value mode (exact 0 and 255) around the other pixels' range.
- EAC: every table, with the multiplier that spans the block's range and the next one, and
  bases around the centred one (±1), stopping a candidate once it is worse.
- EAC fast (`-eac_fast`, Node `eacFast`, `EncodeOptions::eac_fast`): per table only the
  multiplier that spans the range, rounded to the nearest, and the centred base: 1 fit per
  table instead of up to 6. About 2.5 times faster on the CPU (1.9–2.4 µs against 4.7–5.2 µs a
  non-constant block in the search harness). On the 768×512 RGBA test image: 0.5 dB less alpha at mip 0
  (60.28 against 60.76 dB), 1.6 dB at mip 1, 0.6–0.8 dB at mips 2–4; still far above the
  colour's PSNR. (Rounding the multiplier down instead of to the nearest cost another 2 dB
  on lossy-looking alpha at the same speed. Least-squares fits of base and multiplier per
  table were tried as well: no better than the grid search for their cost.)
Constant blocks and hard 0 / 255 edges come out exact; smooth ramps within a few per cent
of the brute-force optimum; edges next to ramps leave some error (a local optimum the
search does not leave), which on real alpha planes was negligible:

| RGBA kodim23 + synthetic alpha, 768×512, HT Q90 | BC3 | ETC2 RGBA8 |
|---|---|---|
| mip 0 alpha, CPU pipeline / full decode + reference encoder | 61.29 / 61.29 dB | 60.74 / 60.74 dB |
| mip 0 alpha, GPU pipeline | 60.74 dB | 60.28 dB |
| mips 1–4 alpha (CPU = reference) | 53.5 / 47.6 / 42.9 / 38.0 | 52.3 / 48.0 / 43.8 / 37.4 |

The GPU's alpha passes through fp16 between its two fused kernels: values near a half step
can round the other way (lossy alpha only: lossless alpha planes give identical blocks on
the CPU and the GPU, all 32,770). CPU cost per block: BC3 1.2 µs, EAC 3.0 µs.

The searches were narrowed after measuring on an RX 7800 XT (2048² mosaic with a synthetic
alpha plane, BC3 vs BC1 and ETC2 RGBA8 vs ETC2): wider ones (endpoints ±2 and 4
least-squares rounds; 4 multipliers × 5 bases) added 1.2 ms (BC3) and 3.4 ms (EAC) of GPU
time to mips 0 and 1 for 0.1–0.3 dB of alpha at mip 0 (up to 1.25 dB at mips 1 and 2, where
blocks hold more edges; alpha stays far above the colour's PSNR either way). On the CPU the
narrow searches are 3.5 (BC3) and 2.1 (EAC) times faster on lossy-looking alpha.

Tests: `gputex_{bc3,etc2a}_*` and `gputex_etc2a_fast_*` (CPU, alpha at least 45 dB against the library's decode),
`gputex_{gpu,wgpu}_fused_{bc3,etc2a}_*` (GPU against CPU, HT blocks decoded on either: alpha
within 50 dB), on `tests/data/gputex_rgba.j2c`, `gputex_rgba_lossless.j2c` and
`gputex_grey_alpha.j2c` (a 256 × 192 crop of kodim23 with an alpha plane of a ramp, a soft
ring, hard edges and a half-transparent band), and the Node test's RGBA stream.

## Node.js addon

`-DOPENHTJ2K_GPUTEX_NODE=ON` also builds `bin/open_htj2k_gputex_node.node`, a Node-API 8 addon
(Node 16 and later, Electron, NW.js) with the same pipeline and GPU backends as the tool. It
takes a codestream in memory and returns the blocks of every mip, for an upload through another
API (WebGL's `compressedTexImage2D`, WebGPU, an engine). The texture this device would have
filled is skipped there (`PipelineOptions::upload_texture = false`).

```js
const { Encoder, info } = require('./source/apps/gpu_texture/node');   // finds build/bin, or $OPENHTJ2K_GPUTEX_ADDON
const enc = new Encoder({ format: 'bc1', backend: 'auto' });   // 'auto': first GPU backend, else the CPU
const tex = await enc.encode(codestreamBytes, { reduce: 0 });
// tex.width, tex.height, tex.format, tex.gpu, tex.ms, tex.mips[k] = { width, height, data: Buffer }
enc.close();
```

An `Encoder` opens one device (`enc.device`; null on the CPU, with the reason in
`enc.deviceError`). Encodes run on the libuv thread pool; on one device they take turns, on the
CPU several run at once (`UV_THREADPOOL_SIZE`). The node is built position-independent, with
the library beside it (`$ORIGIN` run path).

The device keeps the GPU buffers of finished encodes for the next ones (see "Devices keep
their pipelines and buffers" below). `new Encoder({ bufferPoolMB })` sets how much it may keep
(default 512, or `$GPUTEX_BUFFER_POOL_MB`; 0 keeps none), `enc.unusedBufferBytes` shows how
much it keeps, and `enc.releaseUnusedBuffers()` frees it, for example before other GPU work
needs the memory: at once (returns true), or when the running encode finishes (false).

CTest `gputex_node_cpu` (and `gputex_node_vulkan` /
`gputex_node_webgpu`, labelled `gpu`) checks that the addon's blocks equal the tool's KTX for
lossy, lossless, tiled, odd-sized and RGBA HT streams, BC1, ETC2, BC3 and ETC2 RGBA8, at
reduce 0 and 1, plus
concurrent encodes, kept buffers and their release, options and errors.

## Verification

- **Synthesis:** `-verify` matches the library's decode on all 70 conformance codestreams
  the hook supports. Lossless (5/3) is bit-exact; lossy (9/7) differs by at most 1 LSB on
  a handful of samples (float rounding).
- **LL bands as images:** `-verify_ll` matches `-reduce 1..3` decodes to within 1 LSB on
  the supported layouts. *Open item:* streams with 3×3- or 37×37-pixel tiles at odd
  offsets (`p1_05`, `p1_06`, `ds1_ht_05_b11`) differ at LL−2/−3. The pipeline rejects
  those layouts anyway.
- **Bitstreams:**
  - BC1: Pillow's DDS decoder reproduces the BC1 output exactly. Mesa (llvmpipe) differs
    by at most ±1 on interpolated colours, which is normal BC1 decoder rounding.
  - ETC2: Mesa's GLES ETC2 decoder reproduces the output bit-exactly, including the
    planar, differential and individual modes.
- **Tests:** CTest `gputex_*` (22 tests): synthesis checks, both formats end to end, and
  rejection of unaligned tiles.

## Results (kodim23, 768×512; PSNR in dB against the library's decode)

"Pipeline" is this tool with its defaults; "reference" is the library decode + the
full-pixel reference encoder (PCA + 2 least-squares refinements for BC1; both flips, both
modes, and planar for ETC2).

| Stream | Format | Bytes decoded | Pixels before encode | Mip 0 pipeline / reference |
|---|---|---:|---:|---:|
| Qfactor 70 | BC1 | 99.5% | 51.6 | 38.60 / 38.91 |
| Qfactor 70 | ETC2 | 99.5% | 51.6 | 39.59 / 39.71 |
| Qfactor 90 | BC1 | 98.7% | 49.9 | 38.43 / 38.80 |
| Qfactor 90 | ETC2 | 98.7% | 49.9 | 38.94 / 39.17 |
| Qfactor 98 | BC1 | 96.7% | 49.3 | 38.32 / 38.72 |
| lossless 5/3 | BC1 | 100% | exact | 38.49 / 38.64 |
| 256×256 tiles, Qfactor 90 | BC1 | 98.7% | 49.9 | 38.44 / 38.80 |
| greyscale | ETC2 | 100% | exact | 41.88 / 42.15 |

Mips (Qfactor 90, against `-reduce k`), pipeline / reference:

| Format | Mip 1 | Mip 2 | Mip 3 | Mip 4 |
|---|---:|---:|---:|---:|
| BC1 | 36.53 / 36.74 | 34.24 / 34.51 | 31.23 / 31.71 | 27.69 / 28.09 |
| ETC2 | 36.04 / 36.49 | 32.66 / 33.72 | 29.63 / 30.41 | 27.17 / 27.53 |

## Findings

1. **The finest-level chroma detail is nearly free to skip.** Upsampling chroma from LL1
   by synthesis with zero detail costs 0.2–0.45 dB after block compression. The decode
   saving depends on the stream:
   - 0.5–3.5% of the bytes for Qfactor-coded lossy streams (visual weighting already
     removes most of that detail);
   - 40% for lossless streams, where `-chroma skip` must be chosen explicitly
     (`auto` decodes them).
2. **Nearest-neighbour chroma (2×2 per block) is not worth it.** It costs another
   ~0.85 dB compared with zero-detail synthesis.
3. **The luma-only shortcuts cost quality.** This was measured on identical pixels, with
   the default kept on the better side:
   - BC1 indices chosen from luma alone: −0.7 dB.
   - ETC2 tables and modifiers fitted on luma alone: −0.3 dB.
   - The ICT argument (a grey-axis offset changes luma only) is exact, but the clamping
     and quantized endpoints make the luma ranking slightly wrong.
4. **Endpoints from the luma regression are nearly as good as PCA.** BC1 with luma-fitted
   endpoints, RGB indices and 2 refinements comes within 0.14 dB of PCA.
5. **The wavelet hints pay off in two places:**
   - ETC2 flip choice and planar gating together: +1.1 dB over the pixel-only fallback
     (flip by sub-block variance, no planar) when only one flip is tried;
   - flat early-out: at threshold 1.0, 2.4% of blocks skip encoding at a cost of
     0.01 dB; this photo has few flat areas.
6. **Intermediate 9/7 LL bands carry a K² gain per level** in this decoder (see above).
   Ignoring it makes every value read from an LL band (mips, nearest chroma) about 51% too
   large per level.

## GPU backend (in progress)

Kernels are written in **Slang** (`source/apps/gpu_texture/shaders/`). They keep to the
WebGPU baseline: 32-bit types only, ≤16 KB of workgroup memory, ≤256 invocations per
workgroup, ≤8 storage buffers, and parameters in a uniform buffer. Every kernel is
compiled at build time to SPIR-V and WGSL (both embedded and used) and to Metal (written
next to them, compile-checked for a later backend).

The host side is a small backend-neutral interface, `gpu/gpu_device.hpp`: buffers,
compute pipelines, dispatch, format query, and buffer → texture copy. It has two
implementations, both loading their library at run time:

- **Vulkan**, `gpu/vk_device.cpp` (`libvulkan`), running the SPIR-V.
- **WebGPU**, `gpu/wgpu_device.cpp`, on Dawn's native library (`webgpu.h` of Dawn 138,
  for example the `webgpu-dawn-138.0.7204.168` binary release Slang's own tests use),
  running the WGSL. Dawn's WGSL compiler (Tint) validates every kernel against the WebGPU
  rules when its pipeline is created: all six pass. The device keeps the baseline limits,
  except for the buffer sizes, which go up to what the adapter allows. It turns on BC and
  ETC2 texture compression where the adapter has them, and it refuses Dawn's null backend.
  The run-time library is `$GPUTEX_DAWN_LIB`, else the one the build was configured with.

`-backend vulkan|webgpu` picks one (default: the first built in). Through Dawn on Linux,
WebGPU runs on Vulkan, so both backends run on Mesa lavapipe here.

Build (off by default):

```
cmake -B build -DOPENHTJ2K_GPUTEX_VULKAN=ON -DOPENHTJ2K_GPUTEX_WEBGPU=ON \
      -DOPENHTJ2K_SLANGC=/path/to/slangc \
      -DOPENHTJ2K_VULKAN_INCLUDE_DIR=/path/to/Vulkan-Headers/include \
      -DOPENHTJ2K_DAWN_DIR=/path/to/webgpu-dawn-138.0.7204.168-linux-x86_64
open_htj2k_gputex -i in.j2c -gpu -o out.ktx   # stages 2 (HT blocks), 3 and 4 on the GPU
open_htj2k_gputex -i in.j2c -gpu -cpu_decode -o out.ktx   # HT blocks on the CPU (-gpu_decode: on the GPU)
open_htj2k_gputex -i in.j2c -gpu_verify_decode   # GPU HT block decoder vs the library, bit for bit
open_htj2k_gputex -i in.j2c -gpu_verify_int16    # 16-bit subband upload vs the library, bit for bit
open_htj2k_gputex -i in.j2c -gpu_verify      # GPU synthesis vs the CPU reference
open_htj2k_gputex -i in.j2c -format etc2 -gpu_verify_fused   # GPU pipeline vs CPU pipeline
open_htj2k_gputex -i in.j2c -gpu -backend webgpu -o out.ktx   # the same through WebGPU
open_htj2k_gputex -i in.j2c -gpu -bench 10 -threads 8   # timing: median of 10 runs, GPU time by stage
```

`-bench N` runs the pipeline once to warm up, then N more times, and reports the median
and the minimum. It splits the time into the CPU part (parsing, non-HT blocks) and the GPU
time of each stage, measured with Vulkan timestamp queries. Kernel compilation is listed
apart. As the baseline, it times the library's own decode to RGB. On a discrete GPU, the
Vulkan backend keeps storage buffers in video memory and writes and reads them through
staging buffers; `GPUTEX_VK_STAGING=1` forces that path on any device (for testing).

**Strips: the GPU works while the CPU decodes.** Single-tile images are the common case,
and there the CPU decoding all code-blocks and the GPU work ran one after the other. With
`-gpu`, the library now hands the tile over in strips (`-strip_rows N`, default 512; 0
turns it off). First come every plane the synthesis reads whole: all but the two finest
levels of a luma-like component, and all but the finest of chroma. Then the finest levels
come in strips, top to bottom. After each step the pipeline uploads the rows that became
final, decodes that step's HT blocks, synthesizes the coarse LL planes once they are
complete, and runs the rows of fused regions whose subband rows, with the 9/7 filter's
halo, are final, in batches of at least 16 rows of regions (`-region_batch`; smaller
dispatches leave a large GPU idle for most of their last wave). `Device::flush()` starts that work without waiting, so the CPU decodes
the next strip meanwhile; only the last step waits. On Vulkan, batches in flight each have
their own command buffers and fence, later batches start with a barrier, and host writes
to mapped buffers go through staging copies while work is in flight. Textures are
byte-identical with and without strips (strips of 4 to 128 rows, both backends, with
forced staging, Part 1 and HT streams, tiled and odd-sized). `-strip_tail N` (default 128
for Part 1, off for HTJ2K) cuts the last strip into smaller ones and runs their regions as they are ready
(no minimum batch in the tile's last `strip_rows` rows), to shorten the GPU work left after
the CPU's last strip; textures are byte-identical with it (strips 16 to 512 rows, tails 1
to 64, both backends).

**Resizable BAR (opt-in, `GPUTEX_VK_BAR=1`).** Where the host can map all of video memory
(a heap of 1 GB or more behind a resizable BAR, on a GPU that also has video memory the
host cannot see), the Vulkan backend can put its storage buffers there and write the
uploaded rows straight into them (`Device::write_new_rows`: the caller vouches that no work
in flight touches those bytes; streaming stores), so the GPU spends no time on staging
copies; reads still go through a copy. Measured on the RX 7800 XT (cached HT mosaic): GPU
copies 1.6 → 0.2 ms and the final wait 3.4 → 0.8 ms, but the host writes the 24 MB at only
~4.4 GB/s (5.4 ms against 1.6 ms into staging), so end to end is level (10.75 against
10.5 ms). It trades ~1.5 ms of GPU time for ~3.8 ms of one CPU core: an engine's choice,
hence off by default. The 256 MB window of a GPU without resizable BAR is never used. The
device name says when the path is in use; `GPUTEX_VK_BAR=force` treats mapped buffers as
such memory (testing).

**Uploading the CPU-decoded subbands.** Part 1 code-blocks (and every block with
`-cpu_decode`) are decoded on the CPU. The pipeline asks the library for 16-bit planes
(`subband_options::int16_planes`) and uploads those, half the bytes of floats; the
`expand_int16` kernel (`shaders/expand.slang`, one dispatch per component, the components
side by side) turns them into the float planes before the HT kernel and the synthesis run.
Planes that do not fit 16 bits go up as floats, and planes without a CPU-decoded block are
zero-filled on the device. `-float_upload` turns the 16-bit path off. `-gpu_verify_int16`
checks the expanded planes against the library's float planes bit for bit, and the
textures are byte-identical with and without it on both backends.

WebGPU against Vulkan, on the same device (lavapipe): every check passes on both, with the
same numbers. The HT block decoder is bit-exact on all 45 HT conformance streams, the
5/3 synthesis is bit-exact, and the 9/7 synthesis has the same maximum error. Textures
from `-gpu` are byte-identical for most streams. A few streams differ in 2–3 blocks of
about 33,000, where float rounding in the encoders goes the other way: Tint's code
differs from Slang's SPIR-V. Texture PSNR is the same.

The WebGPU mapping, as `wgpu_device.cpp` implements it:

- `write_buffer` and `write_rows` put the bytes straight into upload buffers mapped for
  writing (a pool of 8 MB buffers, mapped again with `mapAsync` once the GPU has copied
  from them) and record copies into an upload command buffer, submitted before the batch.
  Like the Vulkan backend's staging, a write lands before the next batch's commands, so
  callers write a buffer region once per batch (parameter slots). This replaced
  `queue.writeBuffer`, which copied every write once more into Dawn's own staging memory:
  on the RX 7800 XT, writing the 24 MB of a 2048² image took 5.6 ms that way against
  1.6 ms through Vulkan. `zero_buffer` is a clear in the upload command buffer.
- GPU time by stage (`-bench`), where the adapter has timestamp queries: a timestamp (an
  empty compute pass writing one at its end) where a batch starts, where its stage changes
  and where it ends, and around each upload command buffer. Dawn's timestamp quantization
  is turned off for this.
- All dispatches of a batch go into one compute pass. WebGPU synchronizes dispatches that
  share buffers by itself.
- `read_buffer` copies into a mappable staging buffer, submits that copy on its own, then
  maps the staging buffer.
- BC1 is `BC1RGBAUnorm` (WebGPU has no RGB-only BC1, and the encoders never use the
  transparent index). ETC2 is `ETC2RGB8Unorm`. Compressed texture sizes must be multiples
  of 4, so the base level is rounded up. Block rows that are not a multiple of 256 bytes
  are copied one at a time.

**Devices keep their pipelines and buffers between images.** `create_pipeline` returns the
existing pipeline for the same kernel and binding layout. `destroy_buffer` keeps the buffer
on the device once no submitted work uses it, and `create_buffer` hands out a kept buffer
of the same kind that is large enough and at most a quarter larger. New buffers are
allocated with their size rounded up to a step of 1/8 of its power of two, so a slightly
larger next image still fits. On a 768×512 test image the first image allocates 19 buffers and
every later image none. Kept buffers count against `GPUTEX_BUFFER_POOL_MB` (default 512;
the oldest are freed first), and `Device::release_unused_buffers()` frees them all. Kernels
are bound to the size asked for, not the allocated one, and a buffer's contents are
undefined when it is handed out, as with a new Vulkan buffer.

**The tile buffer is split per component.** A single 4K tile with three components needs
about 230 MB on the GPU. That is over WebGPU's 128 MB baseline for one storage binding,
and over lavapipe's own Vulkan `maxStorageBufferRange` (128 MB): the Vulkan backend had been
binding it anyway, undefined behaviour that happened to work. Each component's planes are
now a buffer of their own, about 77 MB at 4K. The fused and coarse kernels bind three
(`data0..2`, chosen by `PlaneDesc::buf`), and the synthesis and HT kernels are dispatched
per component. A tile-component that still exceeds the device's limit (an 8K single tile,
for example) fails with a clear message that suggests smaller tiles or `-reduce`.

| Stage | GPU status |
|---|---|
| 3: synthesis (`synth.slang`, `synth_level`) | Done. Each 16×16-invocation workgroup synthesizes a 32×32 tile with a halo in 6.4 KB of workgroup memory. Matches the CPU on all 70 supported conformance streams, on Mesa lavapipe: 5/3 bit-exact; 9/7 within 0.0003 of a sample step (FMA rounding). |
| 4: fused synthesis (`fused.slang`, `fused_region`) | Step 1 done: one workgroup per 32×32 region synthesizes the last two luma levels and the chroma, keeping the pixels of mips 0 and 1 as fp16 pairs. Workgroup memory: 16,128 bytes. `-gpu_verify_fused` compares those pixels with the CPU pipeline's: exact for 8-bit lossless; within 0.1 of an 8-bit step for lossy (85–88 dB), from fp16. |
| 4: BC1 encoding in the kernel (`bc1.slang`) | Step 2 done: one invocation per 4×4 block, 64 for mip 0 and 16 for mip 1 per region, with the guided encoder (luma-regression endpoints, RGB indices, 2 refinements) or the reference one (`-reference`). Against the CPU encoder on the same streams, the texture PSNR is equal within 0.01 dB. 95–98% of blocks are identical for lossy streams and 99.9% for lossless; the others differ where fp16 pixels or float rounding fall on the other side of a quantization step. Wavelet hints (flat early-out) are not ported yet. |
| 4: ETC2 in the kernel (`etc2.slang`), wavelet hints | Step 3 done. Individual, differential and planar modes, with the 64-bit block word kept as two 32-bit halves. The hints (flip, planar gating, flat blocks) are computed per block from the subbands in the tile buffer, as on the CPU, with the same arithmetic: `fused_region` gathers those of mips 0 and 1 while it synthesizes (mip 0 from the samples it has loaded, mip 1 partly so), 5 floats per block in a buffer that the encode kernel reads. Against the CPU: texture PSNR equal within 0.01 dB; identical blocks 100% for 8-bit lossless, 97–99% otherwise. Mesa decodes the GPU-made ETC2 file bit-exactly. |
| Coarse mips (`coarse.slang`: `coarse_gather`, `coarse_downsample`, `coarse_encode`; `coarse_hints.slang`) | Done. Per tile, the LL bands stage 3 left in the tile buffer are gathered into each coarse mip's float RGB image on the GPU, and `coarse_hints` computes the wavelet hints of the mip 2 blocks whose top-left pixel lies in the tile (bands at nl − 2 and nl − 3, LL at nl − 4: images with at least 4 levels), as the CPU path does. After the last tile, the mips past the decomposition levels are box-filtered from the one before, then one dispatch encodes every coarse mip (workgroup z: the mip), mip 2 with its hints, the smaller ones without. The mip 2 hints raised ETC2 mip 2 by 0.09–0.29 dB on three test streams (768×512 colour +0.29, mono +0.23, 4K +0.09; two 128×128 streams unchanged) and left BC1 unchanged. One dispatch per mip had cost 0.86 ms of GPU time for ETC2 on an RX 7800 XT (each small dispatch lasts about one block's search), one dispatch 0.22 ms. Against the CPU: mips 3 and smaller 100% identical (including the box-filtered ones); mip 2 differs in at most 1 block of 1536 (float rounding). |
| End to end: `-gpu` | Done. The HT code-blocks are decoded on the GPU (stage 2, below); the library decodes the rest on the CPU (Part 1 blocks, ROI). Everything else runs on the GPU. All mips' blocks end in one GPU buffer, from which the texture is filled with buffer → texture copies, with no host round trip. Writes KTX/DDS, works with `-compare`, and uploads the texture through buffer → texture copies where the device samples the format (lavapipe: BC1 yes, ETC2 no, like desktop GPUs). Pipeline creation (kernel compilation by the driver) is reported separately. |
| 2: HT block decoding (`ht_decode.slang`, `ht_decode`) | Done. One workgroup of 32 invocations per code-block, straight into the tile buffer's subband planes: the cleanup pass (MEL, VLC and MagSgn readers, CxtVLC/UVLC tables in a storage buffer), SigProp, MagRef and dequantization. It is a port of the library's scalar decoder, operation for operation, with 32-bit types only (the 64-bit bit windows are two words). The passes are serial, so invocation 0 runs them, but from workgroup memory: the workgroup first copies the block's bytes there (up to 4 KB; the rest is read from the storage buffer), and the line buffers (rho bytes, v_n words) and one state byte per sample live there too (15.4 KB in all). The refinement passes only record their bits in the states; then all invocations apply them and dequantize the block. A per-block status word reports a malformed quad (the library refuses it; so does `-gpu`) or a clamped U_q (warning). **Bit-exact** against the library on every HT code-block of every HT conformance stream: 45 streams, about 58,000 blocks and 95 million samples, about 21,000 of the blocks with SigProp and/or MagRef, including the causal mode and 1- to 4096-sample blocks. `-gpu` with and without `-cpu_decode` writes byte-identical textures. |

Notes:

- Slang names the SPIR-V entry point `main` unless `-fvk-use-entrypoint-name` is given;
  the build passes it.
- Metal reserves `main` as a name, so kernels use other entry-point names.
- The RCT floor must be taken on integer samples. Above 8 bits, the kernel rounds its
  rescaled fp16 values back to integers first; without that, 10-bit lossless was off by
  up to one 8-bit step.
- The WGSL output is validated by Dawn (Tint) when the WebGPU backend creates the
  pipelines. It has not been run through Naga (wgpu, Firefox) or in a browser.
- CTest GPU tests are added for each backend built: `gputex_gpu_*` (Vulkan) and
  `gputex_wgpu_*` (WebGPU). The checks are skipped (exit code 77) where the backend has
  no device.
- One fuzzed test stream (`tests/data/security_dwt32_levels_fuzzed.jph`) has a malformed
  block whose U_q the decoder clamps. On it, the GPU kernel matches the library's scalar
  decoder (an `ENABLE_AVX2=OFF` build) bit for bit, but not its AVX2 decoder: the library's
  own SIMD and scalar paths disagree on that malformed block. Valid streams are not
  affected.
- The first HT kernel ran one invocation per code-block, with its data in device memory.
  On an RX 7800 XT that took 31–51 ms for a 2048×2048 image (2,192 blocks): about 35
  waves for the whole GPU, each one waiting on device memory. Now each block gets a
  workgroup, with its data in workgroup memory. Spreading the MagSgn step over the lanes
  (its bit offsets are a prefix sum over a row's quads) is the next step if timings call
  for it.

## Timings on an RX 7800 XT

2048×2048 RGB, BC1 with 12 mips, Vulkan, `-bench 10 -threads 0` (16 threads), 2026-12-05
(medians, ms; the library's decode to RGB with auto threads for comparison):

| Stream | `-gpu` (HT blocks on the GPU) | `-gpu -cpu_decode` | Library decode to RGB |
|---|---|---|---|
| Part 1 mosaic | 22.5 (all blocks on the CPU) | — | ~32 |
| HT mosaic | 17.0 | 13.0 | ~13.6 |
| HT, with SigProp/MagRef | 14.7 | 10.4 | |
| HT, cleanup only (q90) | 10.3 | 9.7 | |
| HT, lossless | 19.5 | 12.6 | |

With 16 threads the CPU decodes HT blocks faster than the GPU kernel (whose serial
passes leave it latency-bound), and with the strips the CPU work overlaps the GPU's. So
`-gpu` now decodes HT blocks on the CPU when it has 4 or more threads, and on the GPU
otherwise (`-cpu_decode` / `-gpu_decode` force one). On the HT mosaic the GPU wins with 1
or 2 threads (15.6 ms against 33.6 and 18.7) and the CPU from 4 (11.5 against 16.4; 10.3
against 16.1 with 8). The strips default to 512 rows and the region batches to
16 rows: on these two files the sweep over 128/256/512 rows and 8/16/32-row batches put
512 rows best or level, and the batch sizes within noise of each other.

**Thread count** (cached mosaic, HTJ2K, 2026-12-10, medians of 10 runs, two sweeps): BC1
1 → 12.0–15.1 ms (HT blocks on the GPU), 4 → 11.6, 6 → 9.6–9.9, 8 → 9.6–9.7, 12 → 9.8,
16 → 11.0–11.5; ETC2 4 → 13.7, 6 → 12.6–12.7, 8 → 12.3–12.6, 12 → 12.2–12.7, 16 → 14.5.
6–12 threads are best on that 8-core, 16-thread CPU; with 16 the thread that hands each
strip to the GPU competes with the decoders and the final wait doubles. So `-threads 0`,
and the Node addon by default, use one thread per physical core for HTJ2K (`cpu_topology.cpp`:
Linux CPU topology within the process's affinity, macOS `hw.physicalcpu`, Windows processor
cores; else half the hardware threads). Part 1 is different: its block decoding is several
times heavier and the GPU waits for it, so it gets every hardware thread (Part 1 mosaic,
BC1: 22.4 ms with 16 threads against 29.5 ms with 8). The pipeline tells them apart by the
codestream's CAP marker (`codestream_is_ht`). It also cuts Part 1's last strip smaller by
default (`-strip_tail` 128: final wait 0.97 → 0.52 ms, end to end 29.8 → 29.5 ms with 8
threads); for the HTJ2K cache that gained nothing (9.12 against 9.27 ms), so it stays off.

Earlier (2026-12-04, 8 threads, before the 16-bit upload, strips and kernel tuning): HT
mosaic `-gpu` 16.9 ms, `-cpu_decode` 21.5–24 ms, Part 1 111.6 ms.

## Timing note

The CPU timings printed by `-compare` are **not** the performance story. The library's
SIMD decoder takes ~5 ms for this image; this reference code is plain scalar C++ written
for clarity and kernel-shaped structure (fused stage ~50 ms for BC1). The performance
claim to test is the GPU port.

## Limitations

- At least 2 decomposition levels.
- 1 or 3 colour components, and an alpha component for BC3 / ETC2 RGBA8 (grey + alpha, or
  RGB + alpha); further components are ignored.
- Components must not be subsampled (no 4:2:0 / 4:2:2 yet).
- Tiles must start on multiples of 8 pixels.
- No ATK / DFS.
- T and H ETC2 modes are not produced.

## Next steps

1. The Metal backend, the WebGPU backend in a browser (Emscripten, Dawn's
   `emdawnwebgpu` port), and timings on real GPUs (including the stage 2 kernel's
   occupancy).
2. Add 4:2:0 input: chroma is already handled at LL1.
3. Add BC7 mode 6 and ASTC 4×4 targets.
4. Allow tile layouts that are not multiples of 8 pixels, via per-tile block overlap.
