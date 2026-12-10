// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// The compiled kernels, embedded at build time (embed_kernels.cmake).  One function per
// kernel entry point of shaders/*.slang.
#pragma once
#include "gpu_device.hpp"

namespace gputex {
namespace gpu {

KernelCode kernel_synth_level();
KernelCode kernel_fused_region();
KernelCode kernel_fused_encode_bc1();
KernelCode kernel_fused_encode_etc2();
KernelCode kernel_coarse_gather();
KernelCode kernel_coarse_downsample();
KernelCode kernel_coarse_encode_bc1();
KernelCode kernel_coarse_encode_etc2();
KernelCode kernel_coarse_hints();
KernelCode kernel_fused_encode_bc3();
KernelCode kernel_fused_encode_etc2a();
KernelCode kernel_coarse_encode_bc3();
KernelCode kernel_coarse_encode_etc2a();
KernelCode kernel_ht_decode();
KernelCode kernel_ht_decode_small();
KernelCode kernel_ht_decode_cleanup();
KernelCode kernel_expand_int16();

}  // namespace gpu
}  // namespace gputex
