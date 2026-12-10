// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// The encode kernel of shaders/coarse.slang with the BC1 encoder and an alpha block before each
// colour block (BC3): coarse_encode_bc3.
#define ENC_BC1 1
#define ENC_ALPHA_BC3 1
#include "coarse.slang"
