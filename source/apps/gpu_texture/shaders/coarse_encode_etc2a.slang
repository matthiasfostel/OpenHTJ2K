// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// The encode kernel of shaders/coarse.slang with the ETC2 encoder and an alpha block before each
// colour block (ETC2 RGBA8, EAC alpha): coarse_encode_etc2a.
#define ENC_ETC2 1
#define ENC_ALPHA_EAC 1
#include "coarse.slang"
