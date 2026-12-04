// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// Stage 2 on the GPU: decoding of HT code-blocks (ISO/IEC 15444-15) straight into the
// subband planes of the tile buffer.  The cleanup pass (MEL, VLC and MagSgn streams), the
// SigProp and MagRef refinement passes, and the dequantization are a port of the
// library's scalar decoder (ht_block_decoding.cpp: ht_cleanup_step1_nway,
// ht_cleanup_step2, ht_sigprop_decode, ht_magref_decode and j2k_codeblock::dequantize),
// operation for operation, so that the output is bit-identical, including on malformed
// data.  32-bit types only (WebGPU).
//
// One workgroup (32 invocations) decodes one code-block.  The passes are serial by
// nature (each symbol's context depends on the ones before it), so invocation 0 runs
// them; what makes it fast is where their data lives.  The workgroup first copies the
// block's bytes into workgroup memory (up to 4 KB; longer blocks read the rest from the
// storage buffer), and the passes keep their line buffers and per-sample states there
// too, so the serial chain waits on workgroup memory, not on device memory, and the GPU
// runs one workgroup per block at once rather than one invocation.  The refinement passes
// only record their bits in the states; all invocations then apply them and dequantize
// the block in parallel.
//
// The library checks each block's segments before deferring it (subband_ht_block); a
// quad that would need 128 or more MagSgn bits, which the library refuses, sets bit 0 of
// the block's status word, and a clamped U_q (the library warns) sets bit 1.

// One dispatch per component (each component's planes are a buffer of their own): jobs
// first .. first + num_jobs - 1.
struct HtParams {
  uint num_jobs;
  uint first;
  uint pad1, pad2;
};

struct HtJob {
  uint data;            // first byte of the block in the bytes buffer
  uint Lcup, Scup, Lref;
  uint dst, stride;     // float index of the block's top-left sample in the tile buffer; row stride
  uint w, h;
  uint pLSB;            // 30 - S_blk
  uint passes;          // 1..3
  uint causal;          // vertically causal SigProp context
  uint transformation;  // 1 reversible
  uint pLSB_dq;         // 31 - M_b
  float scale;          // lossy dequantization scale
  uint pad0;
  uint pad;
};

[[vk::binding(0, 0)]] ConstantBuffer<HtParams> P;
[[vk::binding(1, 0)]] StructuredBuffer<HtJob> jobs;
[[vk::binding(2, 0)]] StructuredBuffer<uint> bytes;
[[vk::binding(3, 0)]] StructuredBuffer<uint> tables;  // CxtVLC 0 | CxtVLC 1 | UVLC 0 | UVLC 1
// The tile's planes, as raw words: the refinement passes keep sign-magnitude integers
// there until the block is dequantized, so no value passes through a float register.
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> data;  // the component's buffer
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> status;

static const uint kLanes = 32;

// Workgroup memory (15.4 KB in all for any block the standard allows):
//  - the block's first 4 KB of coded bytes;
//  - two rows of quad rho bits (bytes: the line-pair above and the current one) and a
//    row of v_n words, past the last quad zero;
//  - the per-sample state bytes, (2 QW + 4) x (2 QH + 2) of them, at most 8208 (4 x 1024
//    samples): bit 0 sigma, 2 pi, 3 ref, 4 scan, as the library's block_states, plus
//    bit 5 the SigProp sign bit and bit 6 the MagRef bit, applied after the passes.
//
// ht_decode_small.slang compiles this file again with HT_SMALL for code-blocks of at most
// 64 x 64 samples (QW, QH <= 32): 7.8 KB, so that twice as many blocks are resident on a
// compute unit.
// ht_decode_cleanup.slang compiles it with HT_SMALL and HT_CLEANUP_ONLY for such blocks
// with no refinement passes: no states, 3.3 KB.
#if defined(HT_SMALL) && defined(HT_CLEANUP_ONLY)
static const uint kByteWords  = 768;  // 3 KB
static const uint kRowBytes   = 40;   // QW + 8
static const uint kRhoWords   = 20;   // 2 x 40 bytes
static const uint kVnWords    = 40;   // QW + 8
static const uint kStateWords = 1;    // unused
static const bool kRefine     = false;
#define HT_ENTRY ht_decode_cleanup
#elif defined(HT_SMALL)
// The states as bit masks, 3 words per state row (68 columns), 66 rows: sigma, ref, the
// SigProp sign and the MagRef bit, 3.1 KB (6.5 KB in all).
#define HT_MASKS 1
static const uint kByteWords  = 768;  // 3 KB
static const uint kRowBytes   = 40;   // QW + 8
static const uint kRhoWords   = 20;   // 2 x 40 bytes
static const uint kVnWords    = 40;   // QW + 8
static const uint kStateWords = 1;    // unused
static const uint kMW         = 3;    // mask words per state row
static const uint kMaskWords  = 198;  // 66 rows
static const bool kRefine     = true;
#define HT_ENTRY ht_decode_small
#else
static const uint kByteWords  = 1024;  // 4 KB
static const uint kRowBytes   = 520;   // QW + 8
static const uint kRhoWords   = 260;   // 2 x 520 bytes
static const uint kVnWords    = 520;   // QW + 8
static const uint kStateWords = 2052;  // 8208 bytes
static const bool kRefine     = true;
#define HT_ENTRY ht_decode
#endif
groupshared uint g_bytes[kByteWords];
groupshared uint g_rho[kRhoWords];
groupshared uint g_vn[kVnWords];
groupshared uint g_st[kStateWords];
#ifdef HT_MASKS
groupshared uint g_msig[kMaskWords];
groupshared uint g_mref[kMaskWords];
groupshared uint g_msps[kMaskWords];
groupshared uint g_mmrb[kMaskWords];
#endif
groupshared uint g_flag;  // status of invocation 0's passes

// The block being decoded (per invocation; set before any reader runs).
static uint g_base;    // its first byte in the bytes buffer
static uint g_cached;  // its bytes in g_bytes

static const uint T_CXT0  = 0;
static const uint T_CXT1  = 1024;
static const uint T_UVLC0 = 2048;
static const uint T_UVLC1 = 2048 + 320;

// Byte i of the block: from workgroup memory, past 4 KB from the bytes buffer.
uint rd8(uint i) {
  if (i < g_cached) return (g_bytes[i >> 2] >> ((i & 3u) * 8u)) & 0xFFu;
  uint a = g_base + i;
  return (bytes[a >> 2] >> ((a & 3u) * 8u)) & 0xFFu;
}

// ---------------------------------------------------------------------------------------
// MEL decoder (MEL_dec): bits from the MSB down, from Dcup + Lcup - Scup on, Scup - 1
// bytes (the last of them with 0xF ORed in), then 0xFF.  A byte after 0xFF gives 7 bits
// (ORed one position up, as the library's accumulator does).
struct Mel {
  uint base, n, idx;
  uint tmp;
  int bits;
  uint unstuff;
  int k;

  [mutating] void init(uint b, uint count) {
    base = b; n = count; idx = 0; tmp = 0; bits = 0; unstuff = 0; k = 0;
  }
  [mutating] void fill() {
    while (bits <= 24) {
      uint d = 0xFFu;
      if (idx < n) {
        d = rd8(base + idx);
        if (idx == n - 1u) d |= 0xFu;
      }
      ++idx;
      int db = 8 - int(unstuff);
      tmp |= d << uint(32 - bits - db);
      bits += db;
      unstuff = (d == 0xFFu) ? 1u : 0u;
    }
  }
  [mutating] int get_run() {
    if (bits < 6) fill();
    static const int MEL_E[13] = { 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5 };
    int e = MEL_E[k];
    int run;
    if ((tmp >> 31) != 0u) {
      run = ((1 << e) - 1) << 1;
      k   = min(k + 1, 12);
      tmp <<= 1;
      bits -= 1;
    } else {
      run  = int((tmp >> uint(31 - e)) & ((1u << uint(e)) - 1u));
      k    = max(k - 1, 0);
      tmp <<= uint(e + 1);
      bits -= e + 1;
      run = (run << 1) + 1;
    }
    return run;
  }
};

// ---------------------------------------------------------------------------------------
// VLC decoder (rev_buf): bits from the LSB up, backwards from Dcup + Lcup - 2 (its upper
// nibble), Scup - 2 more bytes, then zeros.
struct Vlc {
  uint pos, left;
  uint creg, bits, unstuff;

  [mutating] void init(uint data, uint Lcup, uint Scup) {
    uint p  = data + Lcup - 2u;
    uint d  = rd8(p);
    creg    = d >> 4;
    bits    = 4u - (((creg & 7u) == 7u) ? 1u : 0u);
    unstuff = ((d | 0xFu) > 0x8Fu) ? 1u : 0u;
    pos     = p;  // the next byte is pos - 1
    left    = Scup - 2u;
  }
  [mutating] uint peek() {
    while (bits <= 24u) {
      uint d = 0;
      if (left > 0u) {
        --pos;
        d = rd8(pos);
        --left;
      }
      uint db = 8u - ((unstuff != 0u && (d & 0x7Fu) == 0x7Fu) ? 1u : 0u);
      creg |= d << bits;
      bits += db;
      unstuff = (d > 0x8Fu) ? 1u : 0u;
    }
    return creg;
  }
  [mutating] void advance(uint n) {
    creg >>= n;
    bits -= n;
  }
};

// ---------------------------------------------------------------------------------------
// MagSgn reader (fwd_buf<0xFF>): bits from the LSB up, forwards from Dcup, Pcup bytes
// with the MSB after each 0xFF dropped, then ones.  A 64-bit window in two words.
struct MagSgn {
  uint pos, left;
  uint lo, hi, n;
  uint prev_ff;

  [mutating] void init(uint data, uint Pcup) {
    pos = data; left = Pcup; lo = 0; hi = 0; n = 0; prev_ff = 0;
  }
  [mutating] uint fetch() {
    while (n <= 56u) {
      uint v = 0xFFu, nb = 8u;
      if (left > 0u) {
        uint b = rd8(pos);
        ++pos;
        --left;
        if (prev_ff != 0u) {
          v  = b & 0x7Fu;
          nb = 7u;
        } else {
          v = b;
        }
        prev_ff = (b == 0xFFu) ? 1u : 0u;
      }
      if (n < 32u) {
        lo |= v << n;
        if (n > 24u) hi |= v >> (32u - n);
      } else {
        hi |= v << (n - 32u);
      }
      n += nb;
    }
    return lo;
  }
  // m <= 32 (after fetch(), n >= 57)
  [mutating] void advance(uint m) {
    if (m == 0u) return;
    if (m >= 32u) {
      lo = hi;
      hi = 0;
    } else {
      lo = (lo >> m) | (hi << (32u - m));
      hi >>= m;
    }
    n -= m;
  }
};

// ---------------------------------------------------------------------------------------
// SigProp (SP_dec) and MagRef (MR_dec) bit readers of the refinement segment.
struct SpDec {
  uint pos, left, tmp, bits, last;
  [mutating] void init(uint b, uint L) { pos = b; left = L; tmp = 0; bits = 0; last = 0; }
  [mutating] uint bit() {
    if (bits == 0u) {
      bits = (last == 0xFFu) ? 7u : 8u;
      if (left > 0u) {
        tmp = rd8(pos);
        ++pos;
        --left;
      } else {
        tmp = 0;
      }
      last = tmp;
    }
    uint v = tmp & 1u;
    tmp >>= 1;
    --bits;
    return v;
  }
};

struct MrDec {
  uint base;
  int pos;
  uint tmp, bits, last;
  [mutating] void init(uint b, uint L) { base = b; pos = int(L) - 1; tmp = 0; bits = 0; last = 0xFFu; }
  [mutating] uint bit() {
    if (bits == 0u) {
      if (pos >= 0) {
        tmp = rd8(base + uint(pos));
        --pos;
      } else {
        tmp = 0;
      }
      bits = 8u;
      if (last > 0x8Fu && (tmp & 0x7Fu) == 0x7Fu) bits = 7u;
      last = tmp;
    }
    uint v = tmp & 1u;
    tmp >>= 1;
    --bits;
    return v;
  }
};

// ---------------------------------------------------------------------------------------
// Per-sample states of the refinement passes, one byte each (the library's
// block_states): bit 0 sigma, 2 pi, 3 ref, 4 scan.  (2 QH + 2) rows of 2 QW + 4 bytes,
// with a border row and column on each side.
static const uint SH_SIGMA = 0;
static const uint SH_PI    = 2;
static const uint SH_REF   = 3;
static const uint SH_SCAN  = 4;

static const uint SH_SPSIGN = 5;
static const uint SH_MRBIT  = 6;
uint st_get(uint i) { return (g_st[i >> 2] >> ((i & 3u) * 8u)) & 0xFFu; }
void st_or(uint i, uint v) {
  if (v != 0u) g_st[i >> 2] |= v << ((i & 3u) * 8u);
}

// The states of state row r, column c (the sample at row r - 1, column c - 1).  Two
// representations behind the same functions: a byte per sample (the library's layout),
// or, in the small kernel, bit masks per row.  The masks keep what the passes read: the
// SigProp context ORs over the neighbours their sigma bits and the AND of their ref and
// scan bits, and since a sample's ref bit is set in the step that sets its scan bit,
// that AND is the OR of their ref bits; pi and scan need not be kept.
static uint g_sw;  // state row length (bytes)
#ifdef HT_MASKS
uint m_get(uint b, uint c, uint which) {
  uint i = b + (c >> 5);
  uint w = which == 0u ? g_msig[i] : which == 1u ? g_mref[i] : which == 2u ? g_msps[i] : g_mmrb[i];
  return (w >> (c & 31u)) & 1u;
}
void m_set(uint r, uint c, uint which) {
  uint i = r * kMW + (c >> 5), v = 1u << (c & 31u);
  if (which == 1u) g_mref[i] |= v;
  else if (which == 2u) g_msps[i] |= v;
  else g_mmrb[i] |= v;
}
// Columns c .. c + 2 of row r of sigma | ref.
uint m_three(uint r, uint c) {
  uint i = r * kMW + (c >> 5), sh = c & 31u;
  uint lo = g_msig[i] | g_mref[i];
  uint hi = (c >> 5) + 1u < kMW ? (g_msig[i + 1u] | g_mref[i + 1u]) : 0u;
  uint v  = sh == 0u ? lo : ((lo >> sh) | (hi << (32u - sh)));
  return v & 7u;
}
#endif

// Cleanup: sigma of 4 columns from c of state rows r (top) and r + 1 (bottom), as nibbles.
void st_sigma4(uint r, uint c, uint top, uint bot) {
#ifdef HT_MASKS
  uint i = r * kMW + (c >> 5), sh = c & 31u;
  g_msig[i] |= top << sh;
  g_msig[i + kMW] |= bot << sh;
  if (sh > 28u) {
    g_msig[i + 1u] |= top >> (32u - sh);
    g_msig[i + kMW + 1u] |= bot >> (32u - sh);
  }
#else
  uint r0 = r * g_sw + c, r1 = r0 + g_sw;
  for (uint k = 0; k < 4u; ++k) {
    st_or(r0 + k, (top >> k) & 1u);
    st_or(r1 + k, (bot >> k) & 1u);
  }
#endif
}
uint st_sigma(uint r, uint c) {
#ifdef HT_MASKS
  return m_get(r * kMW, c, 0u);
#else
  return st_get(r * g_sw + c) & 1u;
#endif
}
uint st_ref(uint r, uint c) {
#ifdef HT_MASKS
  return m_get(r * kMW, c, 1u);
#else
  return (st_get(r * g_sw + c) >> 3) & 1u;
#endif
}
// The bits the final phase applies, in the byte layout: 0 sigma, 3 ref, 5 SigProp sign,
// 6 MagRef bit.
uint st_final(uint r, uint c) {
#ifdef HT_MASKS
  uint b = r * kMW;
  return m_get(b, c, 0u) | (m_get(b, c, 1u) << 3) | (m_get(b, c, 2u) << 5) | (m_get(b, c, 3u) << 6);
#else
  return st_get(r * g_sw + c);
#endif
}
void st_set_sign(uint r, uint c) {
#ifdef HT_MASKS
  m_set(r, c, 2u);
#else
  st_or(r * g_sw + c, 1u << 5);
#endif
}
void st_set_mr(uint r, uint c) {
#ifdef HT_MASKS
  m_set(r, c, 3u);
#else
  st_or(r * g_sw + c, 1u << 6);
#endif
}
uint rho_get(uint row, uint q) {
  uint i = row * kRowBytes + q;
  return (g_rho[i >> 2] >> ((i & 3u) * 8u)) & 0xFFu;
}
void rho_set(uint row, uint q, uint v) {
  uint i = row * kRowBytes + q, sh = (i & 3u) * 8u;
  g_rho[i >> 2] = (g_rho[i >> 2] & ~(0xFFu << sh)) | ((v & 0xFFu) << sh);
}

uint dequant(HtJob j, uint val) {
  if (j.transformation == 1u) {
    int s   = int(val) >> 31;
    int mag = int((val & 0x7FFFFFFFu) >> j.pLSB_dq);
    return asuint(float((mag ^ s) - s));
  }
  float f = float(int(val & 0x7FFFFFFFu)) * j.scale;
  return asuint(f) | (val & 0x80000000u);
}

// MagSgn decoding of sample i (0..3) of a quad: ht_cleanup_step2 / ms_decode_sample.
uint ms_sample(inout MagSgn ms, uint inf, uint U_q, uint i, uint pLSB, out uint v_n) {
  if (((inf >> (4u + i)) & 1u) == 0u) {
    v_n = 0;
    return 0;
  }
  uint m      = U_q - ((inf >> (12u + i)) & 1u);
  uint ms_val = ms.fetch();
  ms.advance(m);
  uint v = ms_val & ((m >= 32u) ? 0xFFFFFFFFu : ((1u << m) - 1u));
  v |= ((inf >> (8u + i)) & 1u) << m;
  v |= 1u;
  v_n = v;
  return (ms_val << 31) | ((v + 2u) << (pLSB - 1u));
}

void put(HtJob j, uint y, uint x, uint val) {
  if (y < j.h && x < j.w) {
    uint o = j.dst + y * j.stride + x;
    // One pass: the dequantized value.  More: the raw value, refined after the passes.
    data[o] = j.passes == 1u ? dequant(j, val) : val;
  }
}

uint calc_mbr(uint sw, uint i, uint j, uint cc) {
  uint r0 = i * sw + j, r1 = r0 + sw, r2 = r1 + sw;
  uint mbr0 = st_get(r0) | st_get(r0 + 1u) | st_get(r0 + 2u);
  uint mbr1 = st_get(r1) | st_get(r1 + 2u);
  uint mbr2 = st_get(r2) | st_get(r2 + 1u) | st_get(r2 + 2u);
  uint mbr  = mbr0 | mbr1 | (mbr2 & cc);
  mbr |= (mbr0 >> SH_REF) & (mbr0 >> SH_SCAN);
  mbr |= (mbr1 >> SH_REF) & (mbr1 >> SH_SCAN);
  mbr |= (mbr2 >> SH_REF) & (mbr2 >> SH_SCAN) & cc;
  return mbr & 1u;
}

// SigProp: the context of sample (i, c), not significant yet; then its scan, with the
// magnitude bit read when the context is set (bit: 0 or 1).
uint st_context(uint i, uint c, uint cc) {
#ifdef HT_MASKS
  uint m = m_three(i, c) | (m_three(i + 1u, c) & 5u);
  if (cc != 0u) m |= m_three(i + 2u, c);
  return m != 0u ? 1u : 0u;
#else
  return calc_mbr(g_sw, i, c, cc);
#endif
}
void st_scanned(uint i, uint c, uint mbr, uint bit) {
#ifdef HT_MASKS
  if (bit != 0u) m_set(i + 1u, c + 1u, 1u);
#else
  uint add = 1u << SH_SCAN;
  if (mbr != 0u) add |= (1u << SH_PI) | (bit << SH_REF);
  st_or((i + 1u) * g_sw + c + 1u, add);
#endif
}

// The serial passes, by invocation 0.  Returns the status bits.
uint decode_passes(HtJob j, uint sw) {
  uint st = 0;
  uint QW = (j.w + 1u) / 2u, QH = (j.h + 1u) / 2u;
  bool refine = kRefine && j.passes > 1u;

  Mel mel;
  mel.init(j.Lcup - j.Scup, j.Scup - 1u);
  Vlc vlc;
  vlc.init(0u, j.Lcup, j.Scup);
  MagSgn ms;
  ms.init(0u, j.Lcup - j.Scup);
  uint U_max = (30u - j.pLSB) + 2u;

  int mel_run = mel.get_run();
  for (uint row = 0; row < QH; ++row) {
    uint prev = (row + 1u) & 1u;  // the line-pair above
    uint cur  = row & 1u;
    uint context;
    if (row == 0u) {
      context = 0;
    } else {
      // w, sw, nw are 0 at the head of a row
      context = ((rho_get(prev, 0u) & 0xA0u) << 2) | ((rho_get(prev, 1u) & 0x20u) << 4);
    }
    uint prev_v_n = 0;
    for (uint q = 0; q < QW; q += 2u) {
      bool two_q = q + 1u < QW;
      // ---- step 1: significance, EMB patterns and residual offsets of quads q, q + 1
      uint vv = vlc.peek();
      uint t0 = tables[(row == 0u ? T_CXT0 : T_CXT1) + (vv & 0x7Fu) + context];
      if (context == 0u) {
        mel_run -= 2;
        if (mel_run != -1) t0 = 0;
        if (mel_run < 0) mel_run = mel.get_run();
      }
      if (row == 0u) {
        context = ((t0 & 0xE0u) << 2) | ((t0 & 0x10u) << 3);
      } else {
        context = ((t0 & 0x40u) << 2) | ((t0 & 0x80u) << 1);
        context |= (rho_get(prev, q) & 0x80u) | ((rho_get(prev, q + 1u) & 0xA0u) << 2);
        context |= (rho_get(prev, q + 2u) & 0x20u) << 4;
      }
      vlc.advance((t0 & 0xFu) >> 1);

      vv      = vlc.peek();
      uint t1 = tables[(row == 0u ? T_CXT0 : T_CXT1) + (vv & 0x7Fu) + context];
      if (context == 0u && two_q) {
        mel_run -= 2;
        if (mel_run != -1) t1 = 0;
        if (mel_run < 0) mel_run = mel.get_run();
      }
      if (!two_q) t1 = 0;
      if (row == 0u) {
        context = ((t1 & 0xE0u) << 2) | ((t1 & 0x10u) << 3);
      } else {
        context = ((t1 & 0x40u) << 2) | ((t1 & 0x80u) << 1);
        context |= (rho_get(prev, q + 1u) & 0x80u) | ((rho_get(prev, q + 2u) & 0xA0u) << 2);
        context |= (rho_get(prev, q + 3u) & 0x20u) << 4;
      }
      vlc.advance((t1 & 0xFu) >> 1);
      rho_set(cur, q, t0 & 0xF0u);
      rho_set(cur, q + 1u, t1 & 0xF0u);

      if (refine) {
        // sigma of the 4 x 2 samples (also past the block's right and bottom edges, as
        // the library writes them)
        uint top = ((t0 >> 4) & 1u) | (((t0 >> 6) & 1u) << 1) | (((t1 >> 4) & 1u) << 2) | (((t1 >> 6) & 1u) << 3);
        uint bot = ((t0 >> 5) & 1u) | (((t0 >> 7) & 1u) << 1) | (((t1 >> 5) & 1u) << 2) | (((t1 >> 7) & 1u) << 3);
        st_sigma4(2u * row + 1u, 1u + 2u * q, top, bot);
      }

      uint u_off0 = t0 & 1u, u_off1 = t1 & 1u;
      uint mel_offset = 0;
      if (row == 0u && (u_off0 & u_off1) != 0u) {
        mel_run -= 2;
        if (mel_run == -1) mel_offset = 0x40u;
      }
      if (mel_run < 0) mel_run = mel.get_run();
      vv       = vlc.peek();
      uint idx = (vv & 0x3Fu) + (u_off0 << 6) + (u_off1 << 7) + mel_offset;
      uint r   = tables[(row == 0u ? T_UVLC0 : T_UVLC1) + idx];
      vlc.advance(r & 7u);
      r >>= 3;
      uint len = r & 0xFu;
      vv       = vlc.peek();
      uint tmp = vv & ((1u << len) - 1u);
      vlc.advance(len);
      r >>= 4;
      len = r & 7u;
      r >>= 3;
      uint u0 = (r & 7u) + (tmp & ~(0xFFu << len));
      uint u1 = (r >> 3) + (tmp >> len);
      if (row == 0u) {
        u0 += 1u;
        u1 += 1u;
      }

      // ---- step 2: MagSgn of quads q and q + 1
      for (uint k = 0; k < 2u; ++k) {
        uint qq = q + k;
        if (qq >= QW) break;
        uint inf = k == 0u ? t0 : t1;
        uint U_q = k == 0u ? u0 : u1;
        uint x   = 2u * qq, y = 2u * row;
        if (row > 0u) {
          uint gamma = inf & 0xF0u;
          gamma &= gamma - 0x10u;
          uint emax = g_vn[qq] | g_vn[qq + 1u];
          emax      = firstbithigh(emax | 2u);
          U_q += (gamma != 0u) ? emax : 1u;
        }
        bool two_c = x + 1u < j.w;
        if (U_q > U_max) {
          uint total = 0;
          for (uint i = 0; i < (two_c ? 4u : 2u); ++i)
            if (((inf >> (4u + i)) & 1u) != 0u) total += U_q - ((inf >> (12u + i)) & 1u);
          if (total >= 128u) return st | 1u;
          st |= 2u;
          U_q = U_max;
        }
        uint v1 = 0, v3 = 0, vx;
        if ((inf & 0xF0u) != 0u) {
          put(j, y, x, ms_sample(ms, inf, U_q, 0u, j.pLSB, vx));
          put(j, y + 1u, x, ms_sample(ms, inf, U_q, 1u, j.pLSB, v1));
          if (two_c) {
            put(j, y, x + 1u, ms_sample(ms, inf, U_q, 2u, j.pLSB, vx));
            put(j, y + 1u, x + 1u, ms_sample(ms, inf, U_q, 3u, j.pLSB, v3));
          }
        } else {
          put(j, y, x, 0u);
          put(j, y + 1u, x, 0u);
          if (two_c) {
            put(j, y, x + 1u, 0u);
            put(j, y + 1u, x + 1u, 0u);
          }
        }
        g_vn[qq] = prev_v_n | v1;
        prev_v_n = v3;
      }
    }
    g_vn[QW] = prev_v_n;
    // zeros past the last quad of the row, for the contexts of the next one
    rho_set(cur, QW, 0u);
    rho_set(cur, QW + 1u, 0u);
    rho_set(cur, QW + 2u, 0u);
  }

  if (refine && j.pLSB > 1u) {
    // The refinement passes record their bits in the states; refine() applies them.
    // ---- SigProp: stripes of 4 rows, 4 columns at a time; magnitudes, then signs
    SpDec sp;
    sp.init(j.Lcup, j.Lref);
    for (uint i0 = 0; i0 < j.h; i0 += 4u) {
      uint bh = min(i0 + 4u, j.h);
      for (uint j0 = 0; j0 < j.w; j0 += 4u) {
        uint bw = min(j0 + 4u, j.w);
        for (uint c = j0; c < bw; ++c) {
          for (uint i = i0; i < bh; ++i) {
            uint cc  = (j.causal == 0u || i != bh - 1u) ? 1u : 0u;
            uint mbr = 0;
            if (st_sigma(i + 1u, c + 1u) == 0u) mbr = st_context(i, c, cc);
            uint bit = mbr != 0u ? sp.bit() : 0u;
            st_scanned(i, c, mbr, bit);
          }
        }
        for (uint c = j0; c < bw; ++c) {
          for (uint i = i0; i < bh; ++i) {
            if (st_ref(i + 1u, c + 1u) != 0u && sp.bit() != 0u) st_set_sign(i + 1u, c + 1u);
          }
        }
      }
    }
    // ---- MagRef: stripes of 4 rows, column by column
    if (j.passes > 2u) {
      MrDec mr;
      mr.init(j.Lcup, j.Lref);
      for (uint i0 = 0; i0 < j.h; i0 += 4u) {
        uint bh = min(i0 + 4u, j.h);
        for (uint c = 0; c < j.w; ++c) {
          for (uint i = i0; i < bh; ++i) {
            if (st_sigma(i + 1u, c + 1u) != 0u && mr.bit() != 0u) st_set_mr(i + 1u, c + 1u);
          }
        }
      }
    }
  }
  return st;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void HT_ENTRY(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  uint n    = gid.x + gid.y * 65535u;  // the job within this dispatch
  uint lane = tid.x;
  if (n >= P.num_jobs) return;  // uniform over the workgroup
  uint jid = P.first + n;
  HtJob j  = jobs[jid];

  uint QW = (j.w + 1u) / 2u, QH = (j.h + 1u) / 2u;
  uint sw     = 2u * QW + 4u;
  uint nst    = sw * (2u * QH + 2u);
  bool refine = kRefine && j.passes > 1u;

  // The block's bytes, line buffers and states into workgroup memory.
  g_base       = j.data;
  uint nbytes  = j.Lcup + j.Lref;
  g_cached     = min(nbytes, kByteWords * 4u);
  uint nwords  = (g_cached + 3u) / 4u;
  for (uint i = lane; i < nwords; i += kLanes) {
    // A job's bytes need not start on a word: two words, shifted (the bytes buffer has
    // padding after the last job).
    uint a  = j.data + 4u * i;
    uint w0 = bytes[a >> 2], w1 = bytes[(a >> 2) + 1u];
    uint sh = (a & 3u) * 8u;
    g_bytes[i] = sh == 0u ? w0 : ((w0 >> sh) | (w1 << (32u - sh)));
  }
  for (uint i = lane; i < kRhoWords; i += kLanes) g_rho[i] = 0;
  for (uint i = lane; i < QW + 8u; i += kLanes) g_vn[i] = 0;
  g_sw = sw;
#ifdef HT_MASKS
  if (refine)
    for (uint i = lane; i < kMaskWords; i += kLanes) {
      g_msig[i] = 0;
      g_mref[i] = 0;
      g_msps[i] = 0;
      g_mmrb[i] = 0;
    }
#else
  if (refine)
    for (uint i = lane; i < (nst + 3u) / 4u; i += kLanes) g_st[i] = 0;
#endif
  GroupMemoryBarrierWithGroupSync();

  if (lane == 0u) g_flag = decode_passes(j, sw);
  // The cleanup pass's raw values of a refined block, and the flag, for every invocation.
  AllMemoryBarrierWithGroupSync();
  uint st = g_flag;

  if (refine && (st & 1u) == 0u) {
    // Apply the refinement bits and dequantize, a sample per invocation.
    bool passes_on = j.pLSB > 1u;
    uint pl        = j.pLSB - 1u;
    for (uint k = lane; k < j.w * j.h; k += kLanes) {
      uint i = k / j.w, c = k - i * j.w;
      uint o = j.dst + i * j.stride + c;
      uint v = data[o];
      if (passes_on) {
        uint s = st_final(i + 1u, c + 1u);
        if (((s >> SH_REF) & 1u) != 0u) v |= (1u << pl) | (1u << (pl - 1u)) | (((s >> SH_SPSIGN) & 1u) << 31);
        if (j.passes > 2u && (s & 1u) != 0u)
          v = (v & ((0xFFFFFFFEu | ((s >> SH_MRBIT) & 1u)) << pl)) | (1u << (pl - 1u));
      }
      data[o] = dequant(j, v);
    }
  }
  if (lane == 0u) status[jid] = st;
}
