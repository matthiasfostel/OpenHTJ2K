// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// ht_decode.slang for code-blocks of at most 64 x 64 samples with the cleanup pass only:
// no per-sample states, the least workgroup memory.
#define HT_SMALL 1
#define HT_CLEANUP_ONLY 1
#include "ht_decode.slang"
