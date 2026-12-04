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

#pragma once
#include <functional>
#include "coding_units.hpp"
#include "../interface/subband_access.hpp"

namespace open_htj2k {

// After tile.create_tile_buf(): decodes the code-blocks of every component of the tile,
// at the resolutions up to NL - reduce_NL, into whole-subband planes (instead of the
// line decoder's strip buffers) and hands them to sink.  filter, when set, is asked
// about each code-block that has coded data; a false return leaves it undecoded (zero).
// options.defer_ht hands the HT code-blocks over undecoded (subband_tile::ht_blocks).
void decode_tile_subbands(j2k_tile &tile, j2k_main_header &hdr, uint16_t tile_idx, uint8_t reduce_NL,
                          const std::function<bool(const subband_codeblock_info &)> &filter,
                          const std::function<void(const subband_tile &)> &sink,
                          const subband_options &options);

// The HT cleanup pass tables (see subband_ht_tables).
subband_ht_tables subband_ht_vlc_tables();

}  // namespace open_htj2k
