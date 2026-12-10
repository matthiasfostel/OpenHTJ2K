// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// Vulkan backend of the GPU compute interface.  libvulkan is loaded at run time, so the
// application runs (on the CPU path) where Vulkan is not installed.
//
// Simplifications of this first version: buffers live in host-visible, coherent memory
// (always true on integrated GPUs and software drivers; on a discrete GPU they are
// visible system memory - correct, not fastest); one queue; one batch in flight.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#if defined(__SSE2__) || defined(_M_X64)
  #include <emmintrin.h>
#endif

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu_device.hpp"

namespace gputex {
namespace gpu {

namespace {

#define GPUTEX_VK_INSTANCE_FUNCS(X)           \
  X(vkDestroyInstance)                        \
  X(vkEnumeratePhysicalDevices)               \
  X(vkGetPhysicalDeviceProperties)            \
  X(vkGetPhysicalDeviceQueueFamilyProperties) \
  X(vkGetPhysicalDeviceMemoryProperties)      \
  X(vkGetPhysicalDeviceFeatures)              \
  X(vkGetPhysicalDeviceFormatProperties)      \
  X(vkCreateDevice)                           \
  X(vkGetDeviceProcAddr)

#define GPUTEX_VK_DEVICE_FUNCS(X)  \
  X(vkDestroyDevice)               \
  X(vkGetDeviceQueue)              \
  X(vkCreateBuffer)                \
  X(vkDestroyBuffer)               \
  X(vkGetBufferMemoryRequirements) \
  X(vkAllocateMemory)              \
  X(vkFreeMemory)                  \
  X(vkBindBufferMemory)            \
  X(vkMapMemory)                   \
  X(vkCreateShaderModule)          \
  X(vkDestroyShaderModule)         \
  X(vkCreateDescriptorSetLayout)   \
  X(vkDestroyDescriptorSetLayout)  \
  X(vkCreatePipelineLayout)        \
  X(vkDestroyPipelineLayout)       \
  X(vkCreateComputePipelines)      \
  X(vkDestroyPipeline)             \
  X(vkCreateDescriptorPool)        \
  X(vkDestroyDescriptorPool)       \
  X(vkResetDescriptorPool)         \
  X(vkAllocateDescriptorSets)      \
  X(vkUpdateDescriptorSets)        \
  X(vkCreateCommandPool)           \
  X(vkDestroyCommandPool)          \
  X(vkAllocateCommandBuffers)      \
  X(vkBeginCommandBuffer)          \
  X(vkEndCommandBuffer)            \
  X(vkResetCommandBuffer)          \
  X(vkCmdBindPipeline)             \
  X(vkCmdBindDescriptorSets)       \
  X(vkCmdDispatch)                 \
  X(vkCmdPipelineBarrier)          \
  X(vkCmdCopyBufferToImage)        \
  X(vkCmdCopyBuffer)               \
  X(vkCmdFillBuffer)               \
  X(vkCreateQueryPool)             \
  X(vkDestroyQueryPool)            \
  X(vkCmdResetQueryPool)           \
  X(vkCmdWriteTimestamp)           \
  X(vkGetQueryPoolResults)         \
  X(vkQueueSubmit)                 \
  X(vkCreateFence)                 \
  X(vkDestroyFence)                \
  X(vkWaitForFences)               \
  X(vkResetFences)                 \
  X(vkCreateImage)                 \
  X(vkDestroyImage)                \
  X(vkGetImageMemoryRequirements)  \
  X(vkBindImageMemory)

void check(VkResult r, const char *what) {
  if (r != VK_SUCCESS)
    throw std::runtime_error(std::string("Vulkan: ") + what + " failed (" + std::to_string(r) + ")");
}

VkFormat vk_format(BlockFormat f) {
  switch (f) {
    case BlockFormat::BC1_RGB:
      return VK_FORMAT_BC1_RGB_UNORM_BLOCK;
    case BlockFormat::BC3_RGBA:
      return VK_FORMAT_BC3_UNORM_BLOCK;
    case BlockFormat::ETC2_RGBA8:
      return VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK;
    default:
      return VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK;
  }
}

// Copies n bytes with streaming (non-temporal) stores where the CPU has them: for
// write-combined memory, which ordinary stores fill a few bytes at a time.
inline void copy_streaming(uint8_t *d, const uint8_t *s, size_t n) {
#if defined(__SSE2__) || defined(_M_X64)
  const size_t head = std::min<size_t>(n, (16 - (reinterpret_cast<uintptr_t>(d) & 15)) & 15);
  std::memcpy(d, s, head);
  d += head;
  s += head;
  n -= head;
  for (; n >= 64; n -= 64, d += 64, s += 64) {
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s));
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s + 16));
    const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s + 32));
    const __m128i e = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s + 48));
    _mm_stream_si128(reinterpret_cast<__m128i *>(d), a);
    _mm_stream_si128(reinterpret_cast<__m128i *>(d + 16), b);
    _mm_stream_si128(reinterpret_cast<__m128i *>(d + 32), c);
    _mm_stream_si128(reinterpret_cast<__m128i *>(d + 48), e);
  }
  for (; n >= 16; n -= 16, d += 16, s += 16)
    _mm_stream_si128(reinterpret_cast<__m128i *>(d), _mm_loadu_si128(reinterpret_cast<const __m128i *>(s)));
#endif
  std::memcpy(d, s, n);
}
inline void streaming_fence() {
#if defined(__SSE2__) || defined(_M_X64)
  _mm_sfence();
#endif
}

class VulkanDevice final : public Device {
 public:
  VulkanDevice() = default;
  ~VulkanDevice() override { shutdown(); }

  bool init(std::string &error) {
    lib_ = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (lib_ == nullptr) lib_ = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (lib_ == nullptr) {
      error = "libvulkan not found";
      return false;
    }
    gipa_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib_, "vkGetInstanceProcAddr"));
    if (gipa_ == nullptr) {
      error = "vkGetInstanceProcAddr not found";
      return false;
    }
    auto create_instance =
        reinterpret_cast<PFN_vkCreateInstance>(gipa_(VK_NULL_HANDLE, "vkCreateInstance"));
    VkApplicationInfo app{};
    app.sType            = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "open_htj2k_gputex";
    app.apiVersion       = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{};
    ici.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (create_instance(&ici, nullptr, &instance_) != VK_SUCCESS) {
      error = "vkCreateInstance failed";
      return false;
    }
#define LOAD_I(f) f = reinterpret_cast<PFN_##f>(gipa_(instance_, #f));
    GPUTEX_VK_INSTANCE_FUNCS(LOAD_I)
#undef LOAD_I

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance_, &n, nullptr);
    if (n == 0) {
      error = "no Vulkan device";
      return false;
    }
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(instance_, &n, pds.data());
    int best_score = -1;
    for (VkPhysicalDevice pd : pds) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(pd, &p);
      uint32_t nq = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
      std::vector<VkQueueFamilyProperties> qf(nq);
      vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
      for (uint32_t q = 0; q < nq; ++q) {
        if (!(qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
        const int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 3
                          : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2
                                                                                   : 1;
        if (score > best_score) {
          best_score = score;
          pdev_      = pd;
          qfam_      = q;
          props_     = p;
          ts_bits_   = qf[q].timestampValidBits;
        }
        break;
      }
    }
    if (best_score < 0) {
      error = "no Vulkan device with a compute queue";
      return false;
    }
    vkGetPhysicalDeviceMemoryProperties(pdev_, &memprops_);
    VkPhysicalDeviceFeatures avail{}, want{};
    vkGetPhysicalDeviceFeatures(pdev_, &avail);
    want.textureCompressionBC   = avail.textureCompressionBC;
    want.textureCompressionETC2 = avail.textureCompressionETC2;
    const float prio            = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qfam_;
    qci.queueCount       = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{};
    dci.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos    = &qci;
    dci.pEnabledFeatures     = &want;
    if (vkCreateDevice(pdev_, &dci, nullptr, &device_) != VK_SUCCESS) {
      error = "vkCreateDevice failed";
      return false;
    }
#define LOAD_D(f) f = reinterpret_cast<PFN_##f>(vkGetDeviceProcAddr(device_, #f));
    GPUTEX_VK_DEVICE_FUNCS(LOAD_D)
#undef LOAD_D
    vkGetDeviceQueue(device_, qfam_, 0, &queue_);

    VkCommandPoolCreateInfo cpi{};
    cpi.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = qfam_;
    check(vkCreateCommandPool(device_, &cpi, nullptr, &cmdpool_), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cai{};
    cai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool        = cmdpool_;
    cai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(device_, &cai, &cmd_), "vkAllocateCommandBuffers");
    check(vkAllocateCommandBuffers(device_, &cai, &ucmd_), "vkAllocateCommandBuffers");
    const char *force = std::getenv("GPUTEX_VK_STAGING");
    force_staging_    = force != nullptr && *force != 0 && *force != '0';
    // Resizable BAR: video memory the host can map, in a heap of (nearly) all of it.  With
    // GPUTEX_VK_BAR=1 the storage buffers go there and the host writes uploads straight into
    // them: no staging copies over PCIe on the GPU's time, but on the RX 7800 XT one core
    // writes that memory at only ~4.4 GB/s (24 MB: 5.4 ms against 1.6 ms into staging), so
    // the GPU saves ~1.5 ms and the host spends ~3.8 ms more: an application's choice, off by
    // default.  The 256 MB window of a GPU without resizable BAR is never used (the rest of
    // an application, an engine's own uploads, needs it).  =force (testing) treats any mapped
    // storage buffer as such memory.
    {
      const char *bar                  = std::getenv("GPUTEX_VK_BAR");
      const bool off                   = bar == nullptr || std::strcmp(bar, "1") != 0;
      bar_force_                       = bar != nullptr && std::strcmp(bar, "force") == 0;
      const VkMemoryPropertyFlags dlhv = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                                         | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                         | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      bool hidden_vram = false;  // a discrete GPU: video memory the host cannot see
      for (uint32_t i = 0; i < memprops_.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = memprops_.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
          hidden_vram = true;
      }
      for (uint32_t i = 0; i < memprops_.memoryTypeCount && !off && hidden_vram; ++i) {
        const VkMemoryType &t = memprops_.memoryTypes[i];
        if ((t.propertyFlags & dlhv) == dlhv
            && memprops_.memoryHeaps[t.heapIndex].size >= (VkDeviceSize{1} << 30)) {
          bar_type_ = i;
          break;
        }
      }
    }
    const char *trace = std::getenv("GPUTEX_TRACE");
    trace_            = trace != nullptr && *trace != 0 && *trace != '0';

    const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4096},
                                          {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16384}};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets       = 4096;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes    = sizes;
    check(vkCreateDescriptorPool(device_, &dpi, nullptr, &dpool_), "vkCreateDescriptorPool");
    return true;
  }

  std::string name() const override {
    return std::string("Vulkan: ") + props_.deviceName
           + (bar_type_ != UINT32_MAX ? " (resizable BAR: uploads straight to video memory)" : "");
  }
  size_t max_storage_binding() const override {
    return static_cast<size_t>(props_.limits.maxStorageBufferRange);
  }
  size_t uniform_alignment() const override {
    return std::max<size_t>(256, static_cast<size_t>(props_.limits.minUniformBufferOffsetAlignment));
  }

  BufferId create_buffer(size_t bytes, BufferKind kind) override {
    bytes                 = std::max<size_t>(bytes, 16);
    const BufferId reused = pool_.take(kind, bytes);
    if (reused != UINT32_MAX) {
      bufs_[reused].size = bytes;
      return reused;
    }
    Buf b{};
    b.size = bytes;
    b.kind = kind;
    b.cap  = BufferPool::capacity(bytes, max_storage_binding());
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size  = b.cap;
    bi.usage = (kind == BufferKind::Uniform ? VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                                            : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
               | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device_, &bi, nullptr, &b.buf), "vkCreateBuffer");
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(device_, b.buf, &mr);
    const VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                     | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = UINT32_MAX;
    if (kind == BufferKind::Storage && bar_type_ != UINT32_MAX && !force_staging_
        && (mr.memoryTypeBits & (1u << bar_type_))) {
      VkMemoryAllocateInfo ai{};
      ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      ai.allocationSize  = mr.size;
      ai.memoryTypeIndex = bar_type_;
      if (vkAllocateMemory(device_, &ai, nullptr, &b.mem) == VK_SUCCESS) {
        b.bar = true;  // else (out of that heap): the usual video memory, staged
        check(vkBindBufferMemory(device_, b.buf, b.mem, 0), "vkBindBufferMemory");
        check(vkMapMemory(device_, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
        return add_buffer(b);
      }
    }
    if (kind == BufferKind::Storage) {
      // Storage buffers live in video memory that the host cannot see where there is
      // such memory (a discrete GPU): the kernels read them at full speed, and host writes
      // and reads go through staging buffers.  Elsewhere (integrated GPUs, lavapipe) all
      // device memory is host-visible, and it is mapped.
      type = find_type(mr.memoryTypeBits, dl, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
      if (type != UINT32_MAX) b.staged = true;
    }
    if (type == UINT32_MAX) type = find_type(mr.memoryTypeBits, dl | hv, 0);
    if (type == UINT32_MAX) type = find_type(mr.memoryTypeBits, hv, 0);
    if (type == UINT32_MAX) throw std::runtime_error("Vulkan: no suitable memory type");
    if (kind == BufferKind::Storage && force_staging_) b.staged = true;
    b.mem = allocate_type(mr.size, type);
    check(vkBindBufferMemory(device_, b.buf, b.mem, 0), "vkBindBufferMemory");
    if (!b.staged) check(vkMapMemory(device_, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
    if (kind == BufferKind::Storage && !b.staged && bar_force_) b.bar = true;
    return add_buffer(b);
  }
  template <typename B>  // Buf, declared below
  BufferId add_buffer(const B &b) {
    for (size_t i = 0; i < bufs_.size(); ++i)
      if (bufs_[i].buf == VK_NULL_HANDLE) {
        bufs_[i] = b;
        return static_cast<BufferId>(i);
      }
    bufs_.push_back(b);
    return static_cast<BufferId>(bufs_.size() - 1);
  }
  // Kept for later create_buffer calls once no work in flight may use it.
  void keep(BufferId id) {
    const Buf &b = bufs_.at(id);
    for (BufferId f : pool_.put(id, b.kind, b.cap)) free_buffer(f);
  }
  void free_buffer(BufferId id) {
    Buf &b = bufs_.at(id);
    if (b.buf == VK_NULL_HANDLE) return;
    vkDestroyBuffer(device_, b.buf, nullptr);
    vkFreeMemory(device_, b.mem, nullptr);
    b = Buf{};
  }
  void release_unused_buffers() override {
    for (BufferId id : pool_.take_all()) free_buffer(id);
  }
  void set_buffer_pool_limit(size_t bytes) override {
    for (BufferId id : pool_.set_limit(bytes)) free_buffer(id);
  }
  size_t unused_buffer_bytes() const override { return pool_.bytes(); }
  void destroy_buffer(BufferId id) override {
    if (bufs_.at(id).buf == VK_NULL_HANDLE) return;
    if (!inflight_.empty())
      dead_.push_back(id);  // work in flight may use it: kept after the wait
    else
      keep(id);
  }
  // A write reaches the GPU before the next submit's commands (a mapped buffer: at once;
  // a staged one: by a copy that the submit runs first).
  void write_buffer(BufferId id, size_t offset, const void *src, size_t bytes) override {
    Buf &b = bufs_.at(id);
    if (offset + bytes > b.size) throw std::runtime_error("write_buffer out of range");
    if (bytes == 0) return;
    if (direct(b)) {
      std::memcpy(static_cast<uint8_t *>(b.map) + offset, src, bytes);
      return;
    }
    Stage &st = stage_space(bytes);
    std::memcpy(static_cast<uint8_t *>(st.map) + st.used, src, bytes);
    begin_upload();
    VkBufferCopy c{st.used, offset, bytes};
    vkCmdCopyBuffer(ucmd_, st.buf, b.buf, 1, &c);
    st.used = (st.used + bytes + 15) & ~size_t{15};
  }
  void write_rows(BufferId id, size_t offset, const void *src, size_t row_bytes, size_t src_stride,
                  size_t rows) override {
    Buf &b             = bufs_.at(id);
    const size_t bytes = row_bytes * rows;
    if (offset + bytes > b.size) throw std::runtime_error("write_rows out of range");
    if (bytes == 0) return;
    const uint8_t *s = static_cast<const uint8_t *>(src);
    uint8_t *d;
    Stage *st = nullptr;
    if (direct(b)) {
      d = static_cast<uint8_t *>(b.map) + offset;
    } else {
      st = &stage_space(bytes);
      d  = static_cast<uint8_t *>(st->map) + st->used;
    }
    if (src_stride == row_bytes) {
      std::memcpy(d, s, bytes);
    } else {
      for (size_t y = 0; y < rows; ++y) std::memcpy(d + y * row_bytes, s + y * src_stride, row_bytes);
    }
    if (st != nullptr) {
      begin_upload();
      VkBufferCopy c{st->used, offset, bytes};
      vkCmdCopyBuffer(ucmd_, st->buf, b.buf, 1, &c);
      st->used = (st->used + bytes + 15) & ~size_t{15};
    }
  }
  // The caller vouches that no work in flight touches these bytes: mapped memory (video memory
  // behind a resizable BAR, or host memory) takes them at once.
  void write_new_rows(BufferId id, size_t offset, const void *src, size_t row_bytes, size_t src_stride,
                      size_t rows) override {
    Buf &b = bufs_.at(id);
    if (b.staged) {
      write_rows(id, offset, src, row_bytes, src_stride, rows);
      return;
    }
    if (offset + row_bytes * rows > b.size) throw std::runtime_error("write_new_rows out of range");
    const uint8_t *s = static_cast<const uint8_t *>(src);
    uint8_t *d       = static_cast<uint8_t *>(b.map) + offset;
    if (b.bar) {
      // Write-combined video memory: streaming stores fill whole lines for the PCIe writes.
      for (size_t y = 0; y < rows; ++y) copy_streaming(d + y * row_bytes, s + y * src_stride, row_bytes);
      streaming_fence();
    } else if (src_stride == row_bytes) {
      std::memcpy(d, s, row_bytes * rows);
    } else {
      for (size_t y = 0; y < rows; ++y) std::memcpy(d + y * row_bytes, s + y * src_stride, row_bytes);
    }
  }
  void zero_buffer(BufferId id, size_t offset, size_t bytes) override {
    Buf &b = bufs_.at(id);
    if (offset + bytes > b.size) throw std::runtime_error("zero_buffer out of range");
    if (offset % 4 != 0 || bytes % 4 != 0) throw std::runtime_error("zero_buffer: not a multiple of 4");
    if (bytes == 0) return;
    if (direct(b)) {
      std::memset(static_cast<uint8_t *>(b.map) + offset, 0, bytes);
      return;
    }
    begin_upload();
    vkCmdFillBuffer(ucmd_, b.buf, offset, bytes, 0);
  }
  void read_buffer(BufferId id, size_t offset, void *dst, size_t bytes) override {
    Buf &b = bufs_.at(id);
    if (offset + bytes > b.size) throw std::runtime_error("read_buffer out of range");
    if (bytes == 0) return;
    // Mapped video memory is slow to read from the host (uncached): it goes through a copy too.
    if (!b.staged && !b.bar) {
      if (!inflight_.empty()) submit();  // work in flight may still write it
      std::memcpy(dst, static_cast<const uint8_t *>(b.map) + offset, bytes);
      return;
    }
    submit();  // pending writes and work first
    if (bytes > readback_.size) {
      free_stage(readback_);
      readback_ = make_stage(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    }
    begin_upload();
    VkBufferCopy c{offset, 0, bytes};
    vkCmdCopyBuffer(ucmd_, b.buf, readback_.buf, 1, &c);
    submit();
    std::memcpy(dst, readback_.map, bytes);
  }

  PipelineId create_pipeline(const KernelCode &code, const std::vector<BindingKind> &layout) override {
    const std::string key = pipeline_key(code, layout);
    const auto known      = pipe_ids_.find(key);
    if (known != pipe_ids_.end()) return known->second;
    Pipe p{};
    std::vector<VkDescriptorSetLayoutBinding> lb(layout.size());
    for (size_t i = 0; i < layout.size(); ++i) {
      lb[i].binding         = static_cast<uint32_t>(i);
      lb[i].descriptorType  = layout[i] == BindingKind::Uniform ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                                                : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      lb[i].descriptorCount = 1;
      lb[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    p.kinds = layout;
    VkDescriptorSetLayoutCreateInfo li{};
    li.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    li.bindingCount = static_cast<uint32_t>(lb.size());
    li.pBindings    = lb.data();
    check(vkCreateDescriptorSetLayout(device_, &li, nullptr, &p.dsl), "vkCreateDescriptorSetLayout");
    VkPipelineLayoutCreateInfo pli{};
    pli.sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts    = &p.dsl;
    check(vkCreatePipelineLayout(device_, &pli, nullptr, &p.layout), "vkCreatePipelineLayout");
    VkShaderModuleCreateInfo smi{};
    smi.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = code.size;
    smi.pCode    = reinterpret_cast<const uint32_t *>(code.data);
    VkShaderModule sm;
    check(vkCreateShaderModule(device_, &smi, nullptr, &sm), "vkCreateShaderModule");
    VkComputePipelineCreateInfo cpi{};
    cpi.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = sm;
    cpi.stage.pName  = code.entry.c_str();
    cpi.layout       = p.layout;
    const VkResult r = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpi, nullptr, &p.pipe);
    vkDestroyShaderModule(device_, sm, nullptr);
    check(r, "vkCreateComputePipelines");
    pipes_.push_back(p);
    const PipelineId id = static_cast<PipelineId>(pipes_.size() - 1);
    pipe_ids_[key]      = id;
    return id;
  }

  void dispatch(PipelineId pid, const std::vector<Binding> &bindings, uint32_t gx, uint32_t gy,
                uint32_t gz) override {
    Pipe &p = pipes_.at(pid);
    begin();
    VkDescriptorSet set = allocate_set(p.dsl);
    std::vector<VkDescriptorBufferInfo> infos(bindings.size());
    std::vector<VkWriteDescriptorSet> writes(bindings.size());
    for (size_t i = 0; i < bindings.size(); ++i) {
      const Binding &b          = bindings[i];
      const Buf &buf            = bufs_.at(b.buffer);
      infos[i].buffer           = buf.buf;
      infos[i].offset           = b.offset;
      infos[i].range            = b.size ? b.size : buf.size - b.offset;  // not the capacity
      writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet          = set;
      writes[i].dstBinding      = b.slot;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType  = p.kinds.at(b.slot) == BindingKind::Uniform
                                      ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                      : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo     = &infos[i];
    }
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    if (!overlap_ || !overlap_started_) barrier(cmd_);
    overlap_started_ = overlap_;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
    vkCmdDispatch(cmd_, gx, gy, gz);
    mark_time();
  }

  // Starts the staged copies, then the recorded work, without waiting.  Later batches
  // are ordered after it: they start with a barrier, and their writes to mapped buffers
  // go through staging copies while it runs (direct()).
  void flush() override {
    if (!recording_ && !uploading_) return;
    VkCommandBuffer cbs[2];
    uint32_t n = 0;
    if (uploading_) {
      barrier(ucmd_);
      if (timing_ && uq_ != UINT32_MAX)
        vkCmdWriteTimestamp(ucmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool_, kQueries + 2 * uq_ + 1);
      check(vkEndCommandBuffer(ucmd_), "vkEndCommandBuffer");
      cbs[n++] = ucmd_;
    }
    if (recording_) {
      barrier(cmd_);
      check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
      cbs[n++] = cmd_;
    }
    VkFence f;
    if (!free_fences_.empty()) {
      f = free_fences_.back();
      free_fences_.pop_back();
    } else {
      VkFenceCreateInfo fci{};
      fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
      check(vkCreateFence(device_, &fci, nullptr, &f), "vkCreateFence");
    }
    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = n;
    si.pCommandBuffers    = cbs;
    check(vkQueueSubmit(queue_, 1, &si, f), "vkQueueSubmit");
    InFlight b;
    b.cmd     = cmd_;
    b.ucmd    = ucmd_;
    b.fence   = f;
    b.rec     = recording_;
    b.up      = uploading_;
    b.q_first = q_first_;
    b.q_end   = q_used_;
    b.uq      = uq_;
    b.host_ms = trace_ ? now_ms() : 0.0;
    inflight_.push_back(b);
    cmd_       = take_cmd();
    ucmd_      = take_cmd();
    recording_ = uploading_ = false;
  }
  // flush(), then waits for every batch in flight.
  void submit() override {
    const double wait_start = trace_ ? now_ms() : 0.0;
    flush();
    if (inflight_.empty()) return;
    std::vector<VkFence> fences;
    for (const InFlight &b : inflight_) fences.push_back(b.fence);
    check(
        vkWaitForFences(device_, static_cast<uint32_t>(fences.size()), fences.data(), VK_TRUE, UINT64_MAX),
        "vkWaitForFences");
    if (trace_ && timing_ && inflight_.size() > 1) trace_batches(wait_start);
    for (const InFlight &b : inflight_) {
      if (timing_) collect_times(b);
      vkResetFences(device_, 1, &b.fence);
      free_fences_.push_back(b.fence);
      vkResetCommandBuffer(b.cmd, 0);
      vkResetCommandBuffer(b.ucmd, 0);
      free_cmds_.push_back(b.cmd);
      free_cmds_.push_back(b.ucmd);
    }
    inflight_.clear();
    vkResetDescriptorPool(device_, dpool_, 0);
    q_used_  = 0;
    uq_next_ = 0;
    for (BufferId id : dead_) keep(id);
    dead_.clear();
    recycle_stages();
  }

  bool enable_timing() override {
    if (ts_bits_ == 0 || props_.limits.timestampPeriod <= 0.0f) return false;
    if (qpool_ == VK_NULL_HANDLE) {
      submit();
      VkQueryPoolCreateInfo qi{};
      qi.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qi.queryType  = VK_QUERY_TYPE_TIMESTAMP;
      qi.queryCount = kQueries + 2 * kUpPairs;  // the work's, then the staged copies' begin and end
      check(vkCreateQueryPool(device_, &qi, nullptr, &qpool_), "vkCreateQueryPool");
    }
    timing_ = true;
    q_stage_.assign(kQueries, 0);
    reset_timing();
    return true;
  }
  void set_overlap(bool on) override {
    overlap_         = on;
    overlap_started_ = false;
  }
  void set_stage(uint32_t stage) override { stage_ = stage < GPU_NUM_STAGES ? stage : 0; }
  void reset_timing() override { stage_ns_.assign(GPU_NUM_STAGES, 0.0); }
  std::vector<double> stage_ms() const override {
    std::vector<double> v(stage_ns_.size());
    for (size_t i = 0; i < v.size(); ++i) v[i] = stage_ns_[i] * 1e-6;
    return v;
  }

  bool supports(BlockFormat f) const override {
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(pdev_, vk_format(f), &fp);
    return (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
  }

  TextureId create_texture(BlockFormat f, uint32_t width, uint32_t height, uint32_t mips) override {
    Tex t{};
    VkImageCreateInfo ii{};
    ii.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType     = VK_IMAGE_TYPE_2D;
    ii.format        = vk_format(f);
    ii.extent        = {width, height, 1};
    ii.mipLevels     = mips;
    ii.arrayLayers   = 1;
    ii.samples       = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ii.usage         = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ii.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check(vkCreateImage(device_, &ii, nullptr, &t.img), "vkCreateImage");
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(device_, t.img, &mr);
    t.mem = allocate(mr, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    check(vkBindImageMemory(device_, t.img, t.mem, 0), "vkBindImageMemory");
    t.width  = width;
    t.height = height;
    t.mips   = mips;
    texs_.push_back(t);
    return static_cast<TextureId>(texs_.size() - 1);
  }
  void destroy_texture(TextureId id) override {
    Tex &t = texs_.at(id);
    if (t.img != VK_NULL_HANDLE) {
      vkDestroyImage(device_, t.img, nullptr);
      vkFreeMemory(device_, t.mem, nullptr);
      t = Tex{};
    }
  }
  void copy_to_texture(BufferId src, size_t offset, TextureId dst, uint32_t mip) override {
    Tex &t = texs_.at(dst);
    begin();
    barrier(cmd_);
    if (!t.in_transfer_layout) {
      VkImageMemoryBarrier ib{};
      ib.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      ib.srcAccessMask       = 0;
      ib.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
      ib.oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED;
      ib.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      ib.image               = t.img;
      ib.subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, t.mips, 0, 1};
      vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                           nullptr, 0, nullptr, 1, &ib);
      t.in_transfer_layout = true;
    }
    VkBufferImageCopy c{};
    c.bufferOffset     = offset;
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1};
    c.imageExtent      = {std::max(1u, t.width >> mip), std::max(1u, t.height >> mip), 1};
    vkCmdCopyBufferToImage(cmd_, bufs_.at(src).buf, t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    mark_time();
  }

 private:
  struct Buf {
    VkBuffer buf       = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *map          = nullptr;
    size_t size        = 0;  // as asked for (bindings, range checks)
    size_t cap         = 0;  // allocated
    BufferKind kind    = BufferKind::Storage;
    bool staged        = false;  // not host-visible: written and read through staging buffers
    bool bar           = false;  // mapped video memory (resizable BAR): written directly, read via a copy
  };
  // A host-visible buffer for staged copies.
  struct Stage {
    VkBuffer buf       = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *map          = nullptr;
    size_t size = 0, used = 0;
  };
  enum : uint32_t { kQueries = 4096, kUpPairs = 64 };  // timestamps until a wait

  // A batch submitted by flush() and not waited for yet.
  struct InFlight {
    VkCommandBuffer cmd = VK_NULL_HANDLE, ucmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool rec = false, up = false;
    uint32_t q_first = 0, q_end = 0;  // its work's timestamps
    uint32_t uq    = UINT32_MAX;      // its staged copies' pair of timestamps
    double host_ms = 0;               // when it was submitted (GPUTEX_TRACE)
  };
  static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  // GPUTEX_TRACE=1 (with timing on, as -bench sets it): for each wait on more than one
  // batch, when each batch was submitted and when the GPU ran it, in ms from the first.
  void trace_batches(double wait_start) {
    const uint64_t mask = ts_bits_ >= 64 ? ~uint64_t{0} : ((uint64_t{1} << ts_bits_) - 1);
    const double period = static_cast<double>(props_.limits.timestampPeriod) * 1e-6;
    auto ts             = [&](uint32_t q) -> uint64_t {
      uint64_t t = 0;
      vkGetQueryPoolResults(device_, qpool_, q, 1, sizeof(t), &t, sizeof(t),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      return t & mask;
    };
    uint64_t g0     = 0;
    const double h0 = inflight_.front().host_ms;
    std::fprintf(stderr, "trace: %zu batches, wait called at %.2f ms\n", inflight_.size(), wait_start - h0);
    for (size_t k = 0; k < inflight_.size(); ++k) {
      const InFlight &b = inflight_[k];
      const bool up     = b.up && b.uq != UINT32_MAX;
      const bool rec    = b.rec && b.q_end > b.q_first;
      if (!up && !rec) continue;
      const uint64_t start = up ? ts(kQueries + 2 * b.uq) : ts(b.q_first);
      const uint64_t end   = rec ? ts(b.q_end - 1) : ts(kQueries + 2 * b.uq + 1);
      if (k == 0) g0 = start;
      std::vector<double> st(GPU_NUM_STAGES, 0.0);
      if (rec)
        for (uint32_t q = b.q_first + 1; q < b.q_end; ++q)
          st[q_stage_[q]] += static_cast<double>((ts(q) - ts(q - 1)) & mask) * period;
      std::fprintf(stderr, "  batch %2zu: submitted %7.2f  GPU %7.2f .. %7.2f ", k, b.host_ms - h0,
                   static_cast<double>((start - g0) & mask) * period,
                   static_cast<double>((end - g0) & mask) * period);
      for (uint32_t i = 0; i < GPU_NUM_STAGES; ++i)
        if (st[i] > 0.005) std::fprintf(stderr, " %s %.2f", gpu_stage_name(i), st[i]);
      std::fprintf(stderr, "\n");
    }
  }
  // Host writes go straight into a mapped buffer only when no batch in flight may use it.
  bool direct(const Buf &b) const { return !b.staged && inflight_.empty(); }
  VkCommandBuffer take_cmd() {
    if (!free_cmds_.empty()) {
      VkCommandBuffer c = free_cmds_.back();
      free_cmds_.pop_back();
      return c;
    }
    VkCommandBufferAllocateInfo cai{};
    cai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool        = cmdpool_;
    cai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer c;
    check(vkAllocateCommandBuffers(device_, &cai, &c), "vkAllocateCommandBuffers");
    return c;
  }

  uint32_t find_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags forbid) const {
    for (uint32_t i = 0; i < memprops_.memoryTypeCount; ++i) {
      if (!(bits & (1u << i))) continue;
      const VkMemoryPropertyFlags f = memprops_.memoryTypes[i].propertyFlags;
      if ((f & want) == want && (f & forbid) == 0) return i;
    }
    return UINT32_MAX;
  }
  VkDeviceMemory allocate_type(VkDeviceSize size, uint32_t type) {
    VkMemoryAllocateInfo ai{};
    ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize  = size;
    ai.memoryTypeIndex = type;
    VkDeviceMemory mem;
    check(vkAllocateMemory(device_, &ai, nullptr, &mem), "vkAllocateMemory");
    return mem;
  }
  Stage make_stage(size_t bytes, VkBufferUsageFlags usage, bool cached) {
    Stage st;
    st.size = bytes;
    VkBufferCreateInfo bi{};
    bi.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size        = bytes;
    bi.usage       = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device_, &bi, nullptr, &st.buf), "vkCreateBuffer");
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(device_, st.buf, &mr);
    const VkMemoryPropertyFlags hv =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = UINT32_MAX;
    // Reads back: cached host memory.  Uploads: host memory, not video memory over the BAR.
    if (cached) type = find_type(mr.memoryTypeBits, hv | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
    if (type == UINT32_MAX) type = find_type(mr.memoryTypeBits, hv, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == UINT32_MAX) type = find_type(mr.memoryTypeBits, hv, 0);
    if (type == UINT32_MAX) throw std::runtime_error("Vulkan: no host-visible memory for staging");
    st.mem = allocate_type(mr.size, type);
    check(vkBindBufferMemory(device_, st.buf, st.mem, 0), "vkBindBufferMemory");
    check(vkMapMemory(device_, st.mem, 0, VK_WHOLE_SIZE, 0, &st.map), "vkMapMemory");
    return st;
  }
  void free_stage(Stage &st) {
    if (st.buf == VK_NULL_HANDLE) return;
    vkDestroyBuffer(device_, st.buf, nullptr);
    vkFreeMemory(device_, st.mem, nullptr);
    st = Stage{};
  }
  // Room for bytes of staged writes in this batch.
  Stage &stage_space(size_t bytes) {
    if (!up_.empty() && up_.back().used + bytes <= up_.back().size) return up_.back();
    up_.push_back(
        make_stage(std::max<size_t>(bytes, size_t{64} << 20), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false));
    return up_.back();
  }
  // After a submit: keep the largest staging buffer for the next batch.
  void recycle_stages() {
    if (up_.empty()) return;
    size_t keep = 0;
    for (size_t i = 1; i < up_.size(); ++i)
      if (up_[i].size > up_[keep].size) keep = i;
    for (size_t i = 0; i < up_.size(); ++i)
      if (i != keep) free_stage(up_[i]);
    Stage st = up_[keep];
    st.used  = 0;
    up_.assign(1, st);
  }
  void begin_upload() {
    if (uploading_) return;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(ucmd_, &bi), "vkBeginCommandBuffer");
    // After the batches in flight (their reads of what these copies overwrite).
    if (!inflight_.empty()) barrier(ucmd_);
    uq_ = UINT32_MAX;
    if (timing_ && uq_next_ < kUpPairs) {
      uq_ = uq_next_++;
      vkCmdResetQueryPool(ucmd_, qpool_, kQueries + 2 * uq_, 2);
      vkCmdWriteTimestamp(ucmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool_, kQueries + 2 * uq_);
    }
    uploading_ = true;
  }
  // Timestamp after the command just recorded (the batch's commands are serialized by
  // barriers, so consecutive timestamps bound one command).
  void mark_time() {
    if (!timing_) return;
    if (q_used_ >= kQueries) return;  // more commands than queries: the rest go untimed
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool_, q_used_);
    q_stage_[q_used_] = stage_;
    ++q_used_;
  }
  void collect_times(const InFlight &b) {
    const uint64_t mask = ts_bits_ >= 64 ? ~uint64_t{0} : ((uint64_t{1} << ts_bits_) - 1);
    const double period = static_cast<double>(props_.limits.timestampPeriod);
    if (b.up && b.uq != UINT32_MAX) {
      uint64_t t[2];
      if (vkGetQueryPoolResults(device_, qpool_, kQueries + 2 * b.uq, 2, sizeof(t), t, sizeof(uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)
          == VK_SUCCESS)
        stage_ns_[GPU_STAGE_UPLOAD] += static_cast<double>((t[1] - t[0]) & mask) * period;
    }
    if (b.rec && b.q_end > b.q_first + 1) {
      std::vector<uint64_t> t(b.q_end - b.q_first);
      if (vkGetQueryPoolResults(device_, qpool_, b.q_first, static_cast<uint32_t>(t.size()),
                                t.size() * sizeof(uint64_t), t.data(), sizeof(uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)
          == VK_SUCCESS)
        for (size_t i = 1; i < t.size(); ++i)
          stage_ns_[q_stage_[b.q_first + i]] += static_cast<double>((t[i] - t[i - 1]) & mask) * period;
    }
  }
  struct Pipe {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout   = VK_NULL_HANDLE;
    VkPipeline pipe           = VK_NULL_HANDLE;
    std::vector<BindingKind> kinds;
  };
  struct Tex {
    VkImage img        = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint32_t width = 0, height = 0, mips = 0;
    bool in_transfer_layout = false;
  };

  VkDeviceMemory allocate(const VkMemoryRequirements &mr, VkMemoryPropertyFlags want,
                          bool fallback_any = false) {
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < memprops_.memoryTypeCount; ++i) {
      if (!(mr.memoryTypeBits & (1u << i))) continue;
      if ((memprops_.memoryTypes[i].propertyFlags & want) == want) {
        type = i;
        break;
      }
    }
    if (type == UINT32_MAX && fallback_any) {
      for (uint32_t i = 0; i < memprops_.memoryTypeCount; ++i)
        if (mr.memoryTypeBits & (1u << i)) {
          type = i;
          break;
        }
    }
    if (type == UINT32_MAX) throw std::runtime_error("Vulkan: no suitable memory type");
    VkMemoryAllocateInfo ai{};
    ai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize  = mr.size;
    ai.memoryTypeIndex = type;
    VkDeviceMemory mem;
    check(vkAllocateMemory(device_, &ai, nullptr, &mem), "vkAllocateMemory");
    return mem;
  }

  void begin() {
    if (recording_) return;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
    recording_       = true;
    overlap_started_ = false;  // the batch's first dispatch waits for the batches before
    q_first_         = q_used_;
    if (timing_ && q_used_ < kQueries) {
      vkCmdResetQueryPool(cmd_, qpool_, q_used_, kQueries - q_used_);
      vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool_, q_used_);
      ++q_used_;
    }
  }

  // Every write before is visible to every read after (compute, transfer and host).
  void barrier(VkCommandBuffer cb) {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT
                       | VK_ACCESS_HOST_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
  }

  VkDescriptorSet allocate_set(VkDescriptorSetLayout dsl) {
    VkDescriptorSetAllocateInfo ai{};
    ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool     = dpool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts        = &dsl;
    VkDescriptorSet set;
    VkResult r = vkAllocateDescriptorSets(device_, &ai, &set);
    if (r == VK_ERROR_OUT_OF_POOL_MEMORY || r == VK_ERROR_FRAGMENTED_POOL) {
      // The batch used up the pool: run it, which also resets the pool.
      submit();
      begin();
      r = vkAllocateDescriptorSets(device_, &ai, &set);
    }
    check(r, "vkAllocateDescriptorSets");
    return set;
  }

  void shutdown() {
    if (device_ != VK_NULL_HANDLE) {
      try {
        submit();
      } catch (...) {
      }
      for (VkFence f : free_fences_) vkDestroyFence(device_, f, nullptr);
      for (size_t i = 0; i < texs_.size(); ++i) destroy_texture(static_cast<TextureId>(i));
      pool_.take_all();
      for (size_t i = 0; i < bufs_.size(); ++i) free_buffer(static_cast<BufferId>(i));
      for (Pipe &p : pipes_) {
        vkDestroyPipeline(device_, p.pipe, nullptr);
        vkDestroyPipelineLayout(device_, p.layout, nullptr);
        vkDestroyDescriptorSetLayout(device_, p.dsl, nullptr);
      }
      for (Stage &st : up_) free_stage(st);
      free_stage(readback_);
      if (qpool_ != VK_NULL_HANDLE) vkDestroyQueryPool(device_, qpool_, nullptr);
      vkDestroyDescriptorPool(device_, dpool_, nullptr);
      vkDestroyCommandPool(device_, cmdpool_, nullptr);
      vkDestroyDevice(device_, nullptr);
      device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
      vkDestroyInstance(instance_, nullptr);
      instance_ = VK_NULL_HANDLE;
    }
    if (lib_ != nullptr) {
      dlclose(lib_);
      lib_ = nullptr;
    }
  }

  void *lib_                      = nullptr;
  PFN_vkGetInstanceProcAddr gipa_ = nullptr;
  VkInstance instance_            = VK_NULL_HANDLE;
  VkPhysicalDevice pdev_          = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties props_{};
  VkPhysicalDeviceMemoryProperties memprops_{};
  uint32_t qfam_          = 0;
  VkDevice device_        = VK_NULL_HANDLE;
  VkQueue queue_          = VK_NULL_HANDLE;
  VkCommandPool cmdpool_  = VK_NULL_HANDLE;
  VkCommandBuffer cmd_    = VK_NULL_HANDLE;
  VkDescriptorPool dpool_ = VK_NULL_HANDLE;
  bool recording_         = false;
  VkCommandBuffer ucmd_   = VK_NULL_HANDLE;  // the batch's staged copies, run before cmd_
  bool uploading_         = false;
  bool force_staging_     = false;       // GPUTEX_VK_STAGING=1: stage every storage buffer (testing)
  bool bar_force_         = false;       // GPUTEX_VK_BAR=force: treat mapped storage buffers as BAR memory
  uint32_t bar_type_      = UINT32_MAX;  // memory type of video memory behind a resizable BAR
  bool trace_             = false;       // GPUTEX_TRACE=1: print a timeline of the batches
  std::vector<Stage> up_;
  Stage readback_;
  uint32_t ts_bits_  = 0;
  VkQueryPool qpool_ = VK_NULL_HANDLE;
  bool timing_       = false;
  bool overlap_ = false, overlap_started_ = false;
  uint32_t stage_  = 0;
  uint32_t q_used_ = 0, q_first_ = 0;
  uint32_t uq_ = UINT32_MAX, uq_next_ = 0;
  std::vector<uint32_t> q_stage_;  // the stage of each work timestamp's command
  std::vector<InFlight> inflight_;
  std::vector<VkCommandBuffer> free_cmds_;
  std::vector<VkFence> free_fences_;
  std::vector<BufferId> dead_;  // destroyed while in flight
  BufferPool pool_;  // destroyed while in flight
  std::vector<double> stage_ns_;
  std::vector<Buf> bufs_;
  std::vector<Pipe> pipes_;
  std::map<std::string, PipelineId> pipe_ids_;  // create_pipeline's cache
  std::vector<Tex> texs_;

#define DECL(f) PFN_##f f = nullptr;
  GPUTEX_VK_INSTANCE_FUNCS(DECL)
  GPUTEX_VK_DEVICE_FUNCS(DECL)
#undef DECL
};

}  // namespace

std::unique_ptr<Device> create_vulkan_device(std::string &error) {
  std::unique_ptr<VulkanDevice> d(new VulkanDevice());
  try {
    if (!d->init(error)) return nullptr;
  } catch (std::exception &e) {
    error = e.what();
    return nullptr;
  }
  return std::unique_ptr<Device>(d.release());
}

}  // namespace gpu
}  // namespace gputex
