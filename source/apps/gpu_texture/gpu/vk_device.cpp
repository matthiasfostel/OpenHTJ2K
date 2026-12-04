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

#include <dlfcn.h>

#include <algorithm>
#include <cstring>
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
  return f == BlockFormat::BC1_RGB ? VK_FORMAT_BC1_RGB_UNORM_BLOCK : VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK;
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
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    check(vkCreateFence(device_, &fci, nullptr, &fence_), "vkCreateFence");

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

  std::string name() const override { return std::string("Vulkan: ") + props_.deviceName; }
  size_t max_storage_binding() const override {
    return static_cast<size_t>(props_.limits.maxStorageBufferRange);
  }
  size_t uniform_alignment() const override {
    return std::max<size_t>(256, static_cast<size_t>(props_.limits.minUniformBufferOffsetAlignment));
  }

  BufferId create_buffer(size_t bytes, BufferKind kind) override {
    Buf b{};
    b.size = std::max<size_t>(bytes, 16);
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size  = b.size;
    bi.usage = (kind == BufferKind::Uniform ? VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                                            : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
               | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device_, &bi, nullptr, &b.buf), "vkCreateBuffer");
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(device_, b.buf, &mr);
    b.mem = allocate(mr, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    check(vkBindBufferMemory(device_, b.buf, b.mem, 0), "vkBindBufferMemory");
    check(vkMapMemory(device_, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
    bufs_.push_back(b);
    return static_cast<BufferId>(bufs_.size() - 1);
  }
  void destroy_buffer(BufferId id) override {
    Buf &b = bufs_.at(id);
    if (b.buf != VK_NULL_HANDLE) {
      vkDestroyBuffer(device_, b.buf, nullptr);
      vkFreeMemory(device_, b.mem, nullptr);
      b = Buf{};
    }
  }
  void write_buffer(BufferId id, size_t offset, const void *src, size_t bytes) override {
    Buf &b = bufs_.at(id);
    if (offset + bytes > b.size) throw std::runtime_error("write_buffer out of range");
    std::memcpy(static_cast<uint8_t *>(b.map) + offset, src, bytes);
  }
  void read_buffer(BufferId id, size_t offset, void *dst, size_t bytes) override {
    Buf &b = bufs_.at(id);
    if (offset + bytes > b.size) throw std::runtime_error("read_buffer out of range");
    std::memcpy(dst, static_cast<const uint8_t *>(b.map) + offset, bytes);
  }

  PipelineId create_pipeline(const KernelCode &code, const std::vector<BindingKind> &layout) override {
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
    return static_cast<PipelineId>(pipes_.size() - 1);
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
      infos[i].range            = b.size ? b.size : VK_WHOLE_SIZE;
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
    barrier();
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
    vkCmdDispatch(cmd_, gx, gy, gz);
  }

  void submit() override {
    if (!recording_) return;
    barrier();
    check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cmd_;
    check(vkQueueSubmit(queue_, 1, &si, fence_), "vkQueueSubmit");
    check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    vkResetFences(device_, 1, &fence_);
    vkResetCommandBuffer(cmd_, 0);
    vkResetDescriptorPool(device_, dpool_, 0);
    recording_ = false;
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
    barrier();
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
  }

 private:
  struct Buf {
    VkBuffer buf       = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *map          = nullptr;
    size_t size        = 0;
  };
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
    recording_ = true;
  }

  // Every write before is visible to every read after (compute, transfer and host).
  void barrier() {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT
                       | VK_ACCESS_HOST_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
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
      for (size_t i = 0; i < texs_.size(); ++i) destroy_texture(static_cast<TextureId>(i));
      for (size_t i = 0; i < bufs_.size(); ++i) destroy_buffer(static_cast<BufferId>(i));
      for (Pipe &p : pipes_) {
        vkDestroyPipeline(device_, p.pipe, nullptr);
        vkDestroyPipelineLayout(device_, p.layout, nullptr);
        vkDestroyDescriptorSetLayout(device_, p.dsl, nullptr);
      }
      vkDestroyDescriptorPool(device_, dpool_, nullptr);
      vkDestroyFence(device_, fence_, nullptr);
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
  VkFence fence_          = VK_NULL_HANDLE;
  VkDescriptorPool dpool_ = VK_NULL_HANDLE;
  bool recording_         = false;
  std::vector<Buf> bufs_;
  std::vector<Pipe> pipes_;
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
