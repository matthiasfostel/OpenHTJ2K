// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).

#include <stdexcept>

#include "gpu_device.hpp"

namespace gputex {
namespace gpu {

const char *gpu_stage_name(uint32_t stage) {
  static const char *const names[GPU_NUM_STAGES] = {"host -> GPU copies", "16-bit subbands to floats",
                                                    "HT block decoding",  "synthesis",
                                                    "fused regions",      "coarse mips",
                                                    "texture copies"};
  return stage < GPU_NUM_STAGES ? names[stage] : "?";
}

std::vector<std::string> device_backends() {
  std::vector<std::string> v;
#ifdef GPUTEX_HAVE_VULKAN
  v.push_back("vulkan");
#endif
#ifdef GPUTEX_HAVE_WEBGPU
  v.push_back("webgpu");
#endif
  return v;
}

std::unique_ptr<Device> create_device(const std::string &backend, std::string &error) {
  const std::vector<std::string> all = device_backends();
  const std::string b                = backend.empty() ? (all.empty() ? std::string() : all[0]) : backend;
#ifdef GPUTEX_HAVE_VULKAN
  if (b == "vulkan") return create_vulkan_device(error);
#endif
#ifdef GPUTEX_HAVE_WEBGPU
  if (b == "webgpu") return create_webgpu_device(error);
#endif
  error = b.empty() ? "no GPU backend built" : "GPU backend '" + b + "' is not built in";
  return nullptr;
}

}  // namespace gpu
}  // namespace gputex
