// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// The subbands the library keeps as 16-bit integers (subband_options::int16_planes), to
// floats: sample = float(i) * scale, the library's float sample bit for bit (the integer
// has at most 15 significant bits, so the conversion is exact, and one multiply rounds
// once, as on the CPU).  Uploading them as 16 bits halves the host -> GPU traffic.
//
// One dispatch per component: the planes of the component, packed one after another
// (each starting at an even sample) in idata, two samples to a word, low half first.
// Each workgroup expands 512 consecutive samples of one plane into the component's data
// buffer, whose planes are packed (stride = width), so a plane is one run of floats.
//
// planes: a header {nplanes, groups, 0, 0}, then per plane {src (int16 sample), dst
// (float), n (samples), first (its first workgroup), scale (float bits), 0, 0, 0}.

[[vk::binding(0, 0)]] StructuredBuffer<uint> planes;
[[vk::binding(1, 0)]] StructuredBuffer<uint> idata;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> data;

static const uint PER_GROUP = 512u;

[shader("compute")]
[numthreads(256, 1, 1)]
void expand_int16(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint g = gid.y * 65535u + gid.x;
  if (g >= planes[1]) return;
  // The last plane whose first workgroup is at or before g.
  uint lo = 0u, hi = planes[0];
  while (hi - lo > 1u) {
    const uint mid = (lo + hi) >> 1;
    if (planes[4u + 8u * mid + 3u] <= g) lo = mid;
    else hi = mid;
  }
  const uint b      = 4u + 8u * lo;
  const uint src    = planes[b];
  const uint dst    = planes[b + 1u];
  const uint n      = planes[b + 2u];
  const float scale = asfloat(planes[b + 4u]);
  const uint i      = (g - planes[b + 3u]) * PER_GROUP + 2u * tid.x;
  if (i >= n) return;
  const uint w = idata[(src + i) >> 1];
  data[dst + i] = float(int(w << 16) >> 16) * scale;
  if (i + 1u < n) data[dst + i + 1u] = float(int(w) >> 16) * scale;
}
