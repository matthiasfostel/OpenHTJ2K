// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// The WebGPU backend, on Dawn's native library (webgpu.h of Dawn 138), loaded at run time.
// It runs the WGSL that Slang makes of each kernel, so Dawn's WGSL compiler (Tint)
// validates every kernel against the WebGPU rules when the pipeline is created.
//
// The Device interface maps onto WebGPU as follows:
//  - write_buffer: queue.writeBuffer.  Like the Vulkan backend's mapped memory, a write
//    reaches the GPU before the next submit's commands, so a buffer region is written once
//    per batch (the callers keep to that: parameter slots).
//  - dispatch: one compute pass per batch; WebGPU orders the dispatches of a pass that
//    share buffers by itself (each dispatch is a usage scope).
//  - read_buffer: a copy into a mappable staging buffer, submitted on its own, then mapped.
//  - textures: BC1 is BC1RGBAUnorm (WebGPU has no RGB-only BC1; the encoders never use the
//    transparent index), ETC2 is ETC2RGB8Unorm.  WebGPU wants compressed textures whose
//    size is a multiple of the block size, so the base level is rounded up to 4; a copy
//    whose block rows are not a multiple of 256 bytes goes row by row.

#include <dlfcn.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define WGPU_SKIP_DECLARATIONS
#include <dawn/webgpu.h>

#include "gpu_device.hpp"

#ifndef GPUTEX_DAWN_LIBRARY
  #define GPUTEX_DAWN_LIBRARY "libdawn.so"
#endif

namespace gputex {
namespace gpu {

namespace {

#define GPUTEX_WGPU_PROCS(X)              \
  X(CreateInstance)                       \
  X(InstanceRequestAdapter)               \
  X(InstanceWaitAny)                      \
  X(InstanceProcessEvents)                \
  X(InstanceRelease)                      \
  X(AdapterGetInfo)                       \
  X(AdapterHasFeature)                    \
  X(AdapterGetLimits)                     \
  X(AdapterRequestDevice)                 \
  X(AdapterRelease)                       \
  X(AdapterInfoFreeMembers)               \
  X(DeviceGetQueue)                       \
  X(DeviceGetLimits)                      \
  X(DeviceHasFeature)                     \
  X(DeviceCreateBuffer)                   \
  X(DeviceCreateShaderModule)             \
  X(DeviceCreateBindGroupLayout)          \
  X(DeviceCreatePipelineLayout)           \
  X(DeviceCreateComputePipeline)          \
  X(DeviceCreateBindGroup)                \
  X(DeviceCreateCommandEncoder)           \
  X(DeviceCreateTexture)                  \
  X(DevicePushErrorScope)                 \
  X(DevicePopErrorScope)                  \
  X(DeviceDestroy)                        \
  X(DeviceRelease)                        \
  X(QueueWriteBuffer)                     \
  X(QueueSubmit)                          \
  X(QueueOnSubmittedWorkDone)             \
  X(QueueRelease)                         \
  X(BufferMapAsync)                       \
  X(BufferGetConstMappedRange)            \
  X(BufferUnmap)                          \
  X(BufferDestroy)                        \
  X(BufferRelease)                        \
  X(ShaderModuleRelease)                  \
  X(BindGroupLayoutRelease)               \
  X(PipelineLayoutRelease)                \
  X(ComputePipelineRelease)               \
  X(BindGroupRelease)                     \
  X(CommandEncoderBeginComputePass)       \
  X(CommandEncoderCopyBufferToBuffer)     \
  X(CommandEncoderCopyBufferToTexture)    \
  X(CommandEncoderFinish)                 \
  X(CommandEncoderRelease)                \
  X(CommandBufferRelease)                 \
  X(ComputePassEncoderSetPipeline)        \
  X(ComputePassEncoderSetBindGroup)       \
  X(ComputePassEncoderDispatchWorkgroups) \
  X(ComputePassEncoderEnd)                \
  X(ComputePassEncoderRelease)            \
  X(TextureDestroy)                       \
  X(TextureRelease)

struct Procs {
#define GPUTEX_WGPU_DECL(n) WGPUProc##n n = nullptr;
  GPUTEX_WGPU_PROCS(GPUTEX_WGPU_DECL)
#undef GPUTEX_WGPU_DECL
};

WGPUStringView sv(const char *s) { return WGPUStringView{s, WGPU_STRLEN}; }
WGPUStringView sv(const std::string &s) { return WGPUStringView{s.data(), s.size()}; }
std::string str(WGPUStringView v) {
  if (v.data == nullptr) return {};
  return v.length == WGPU_STRLEN ? std::string(v.data) : std::string(v.data, v.length);
}

WGPUTextureFormat wgpu_format(BlockFormat f) {
  return f == BlockFormat::BC1_RGB ? WGPUTextureFormat_BC1RGBAUnorm : WGPUTextureFormat_ETC2RGB8Unorm;
}

class WebGpuDevice final : public Device {
 public:
  WebGpuDevice() = default;
  ~WebGpuDevice() override { shutdown(); }

  bool init(std::string &error) {
    const char *env = std::getenv("GPUTEX_DAWN_LIB");
    // Dawn's own symbols first (glibc's RTLD_DEEPBIND): a host process can export libraries
    // Dawn also contains under the same names, and Dawn must not call into those.  Node.js
    // exports V8's Abseil, a different version: Dawn crashed in its Vulkan start-up there.
    int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_DEEPBIND
    flags |= RTLD_DEEPBIND;
#endif
    for (const char *path : {env, GPUTEX_DAWN_LIBRARY, "libdawn.so"}) {
      if (path == nullptr || *path == 0) continue;
      lib_ = dlopen(path, flags);
      if (lib_ != nullptr) break;
    }
    if (lib_ == nullptr) {
      error = "Dawn (libdawn.so) not found; set GPUTEX_DAWN_LIB";
      return false;
    }
#define GPUTEX_WGPU_LOAD(n)                                     \
  p_.n = reinterpret_cast<WGPUProc##n>(dlsym(lib_, "wgpu" #n)); \
  if (p_.n == nullptr) {                                        \
    error = "Dawn: wgpu" #n " not found";                       \
    return false;                                               \
  }
    GPUTEX_WGPU_PROCS(GPUTEX_WGPU_LOAD)
#undef GPUTEX_WGPU_LOAD

    // Synchronous waits on futures (WaitAny with a timeout).
    WGPUInstanceDescriptor idesc            = WGPU_INSTANCE_DESCRIPTOR_INIT;
    idesc.capabilities.timedWaitAnyEnable   = 1;
    idesc.capabilities.timedWaitAnyMaxCount = 1;
    instance_                               = p_.CreateInstance(&idesc);
    if (instance_ == nullptr) {
      error = "Dawn: wgpuCreateInstance failed";
      return false;
    }

    // An adapter: a hardware one if there is one, else a fallback (CPU) one.
    for (int fallback = 0; fallback < 2 && adapter_ == nullptr; ++fallback) {
      WGPURequestAdapterOptions ao = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
      ao.featureLevel              = WGPUFeatureLevel_Core;
      ao.powerPreference           = WGPUPowerPreference_HighPerformance;
      ao.forceFallbackAdapter      = static_cast<WGPUBool>(fallback);
      struct R {
        WGPUAdapter a = nullptr;
        std::string msg;
      } r;
      WGPURequestAdapterCallbackInfo cb = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
      cb.mode                           = WGPUCallbackMode_WaitAnyOnly;
      cb.callback = [](WGPURequestAdapterStatus status, WGPUAdapter a, WGPUStringView m, void *u1, void *) {
        R *rr = static_cast<R *>(u1);
        if (status == WGPURequestAdapterStatus_Success) rr->a = a;
        rr->msg = str(m);
      };
      cb.userdata1 = &r;
      wait(p_.InstanceRequestAdapter(instance_, &ao, cb), "requestAdapter");
      adapter_ = r.a;
      if (adapter_ == nullptr) error = "Dawn: no adapter (" + r.msg + ")";
    }
    if (adapter_ == nullptr) return false;
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    if (p_.AdapterGetInfo(adapter_, &info) == WGPUStatus_Success) {
      static const char *const backends[] = {"undefined", "null",   "WebGPU", "D3D11",   "D3D12",
                                             "Metal",     "Vulkan", "OpenGL", "OpenGLES"};
      const unsigned bt                   = static_cast<unsigned>(info.backendType);
      name_ = "WebGPU (Dawn, " + std::string(bt < 9 ? backends[bt] : "?") + "): " + str(info.device);
      const bool null_backend = info.backendType == WGPUBackendType_Null;
      p_.AdapterInfoFreeMembers(info);
      // Dawn's null backend executes nothing: it is no usable adapter.
      if (null_backend) {
        error = "Dawn: no WebGPU adapter (only the null backend)";
        return false;
      }
    }

    // The device: baseline limits (what every WebGPU implementation offers) except for the
    // buffer sizes, which a single-tile 4K image passes (its tile buffer is ~230 MB against
    // a baseline binding limit of 128 MB): those are raised to what the adapter allows.
    // Texture compression where the adapter has it.
    WGPULimits want = WGPU_LIMITS_INIT;
    {
      WGPULimits have = WGPU_LIMITS_INIT;
      if (p_.AdapterGetLimits(adapter_, &have) == WGPUStatus_Success) {
        want.maxStorageBufferBindingSize = have.maxStorageBufferBindingSize;
        want.maxBufferSize               = have.maxBufferSize;
      }
    }
    std::vector<WGPUFeatureName> features;
    for (WGPUFeatureName f : {WGPUFeatureName_TextureCompressionBC, WGPUFeatureName_TextureCompressionETC2})
      if (p_.AdapterHasFeature(adapter_, f)) features.push_back(f);
    WGPUDeviceDescriptor dd                 = WGPU_DEVICE_DESCRIPTOR_INIT;
    dd.label                                = sv("open_htj2k_gputex");
    dd.requiredFeatureCount                 = features.size();
    dd.requiredFeatures                     = features.data();
    dd.requiredLimits                       = &want;
    dd.uncapturedErrorCallbackInfo.callback = [](WGPUDevice const *, WGPUErrorType, WGPUStringView m,
                                                 void *u1, void *) {
      WebGpuDevice *self = static_cast<WebGpuDevice *>(u1);
      if (self->error_.empty()) self->error_ = str(m);
    };
    dd.uncapturedErrorCallbackInfo.userdata1 = this;
    dd.deviceLostCallbackInfo.mode           = WGPUCallbackMode_AllowSpontaneous;
    dd.deviceLostCallbackInfo.callback       = [](WGPUDevice const *, WGPUDeviceLostReason reason,
                                            WGPUStringView m, void *u1, void *) {
      WebGpuDevice *self = static_cast<WebGpuDevice *>(u1);
      if (reason != WGPUDeviceLostReason_Destroyed && reason != WGPUDeviceLostReason_CallbackCancelled
          && self->error_.empty())
        self->error_ = "device lost: " + str(m);
    };
    dd.deviceLostCallbackInfo.userdata1 = this;
    struct D {
      WGPUDevice d = nullptr;
      std::string msg;
    } dr;
    WGPURequestDeviceCallbackInfo dcb = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    dcb.mode                          = WGPUCallbackMode_WaitAnyOnly;
    dcb.callback = [](WGPURequestDeviceStatus status, WGPUDevice d, WGPUStringView m, void *u1, void *) {
      D *r = static_cast<D *>(u1);
      if (status == WGPURequestDeviceStatus_Success) r->d = d;
      r->msg = str(m);
    };
    dcb.userdata1 = &dr;
    wait(p_.AdapterRequestDevice(adapter_, &dd, dcb), "requestDevice");
    device_ = dr.d;
    if (device_ == nullptr) {
      error = "Dawn: requestDevice failed (" + dr.msg + ")";
      return false;
    }
    queue_         = p_.DeviceGetQueue(device_);
    WGPULimits lim = WGPU_LIMITS_INIT;
    p_.DeviceGetLimits(device_, &lim);
    uniform_align_ = lim.minUniformBufferOffsetAlignment;
    max_binding_   = static_cast<size_t>(lim.maxStorageBufferBindingSize);
    return true;
  }

  std::string name() const override { return name_; }
  size_t uniform_alignment() const override { return uniform_align_; }
  size_t max_storage_binding() const override { return max_binding_; }

  BufferId create_buffer(size_t bytes, BufferKind kind) override {
    Buf b;
    b.size                 = std::max<size_t>((bytes + 3) & ~size_t{3}, 4);
    WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
    d.size                 = b.size;
    d.usage                = kind == BufferKind::Uniform
                                 ? (WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst)
                                 : (WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
    b.buf                  = p_.DeviceCreateBuffer(device_, &d);
    if (b.buf == nullptr) throw std::runtime_error("WebGPU: createBuffer failed");
    raise_errors("createBuffer");
    return put(bufs_, b);
  }
  void destroy_buffer(BufferId id) override {
    Buf &b = bufs_.at(id);
    if (b.buf == nullptr) return;
    // A buffer that recorded work uses stays alive until that work is submitted.
    if (encoder_ != nullptr || inflight_) {
      retired_.push_back(b.buf);
    } else {
      p_.BufferDestroy(b.buf);
      p_.BufferRelease(b.buf);
    }
    b.buf = nullptr;
  }
  void write_buffer(BufferId id, size_t offset, const void *src, size_t bytes) override {
    Buf &b = bufs_.at(id);
    if (offset + bytes > b.size) throw std::runtime_error("write_buffer out of range");
    if (offset % 4 != 0) throw std::runtime_error("WebGPU: write_buffer offset must be a multiple of 4");
    if (bytes == 0) return;
    // WebGPU writes multiples of 4 bytes: the aligned part goes straight from src, the last
    // 1-3 bytes are padded with zeros (no copy of the whole buffer).
    const size_t head = bytes & ~size_t{3}, tail = bytes - head;
    if (head != 0) p_.QueueWriteBuffer(queue_, b.buf, offset, src, head);
    if (tail != 0) {
      if (offset + head + 4 > b.size) throw std::runtime_error("write_buffer out of range");
      uint8_t pad[4] = {0, 0, 0, 0};
      std::memcpy(pad, static_cast<const uint8_t *>(src) + head, tail);
      p_.QueueWriteBuffer(queue_, b.buf, offset + head, pad, 4);
    }
  }
  void read_buffer(BufferId id, size_t offset, void *dst, size_t bytes) override {
    Buf &b = bufs_.at(id);
    if (offset + bytes > b.size) throw std::runtime_error("read_buffer out of range");
    if (bytes == 0) return;
    const size_t o0 = offset & ~size_t{3};
    const size_t n  = std::min(b.size - o0, ((offset + bytes + 3) & ~size_t{3}) - o0);
    if (n > staging_size_) {
      if (staging_ != nullptr) {
        p_.BufferDestroy(staging_);
        p_.BufferRelease(staging_);
      }
      WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
      d.size                 = n;
      d.usage                = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
      staging_               = p_.DeviceCreateBuffer(device_, &d);
      staging_size_          = n;
    }
    WGPUCommandEncoder enc = p_.DeviceCreateCommandEncoder(device_, nullptr);
    p_.CommandEncoderCopyBufferToBuffer(enc, b.buf, o0, staging_, 0, n);
    WGPUCommandBuffer cb = p_.CommandEncoderFinish(enc, nullptr);
    p_.QueueSubmit(queue_, 1, &cb);
    p_.CommandBufferRelease(cb);
    p_.CommandEncoderRelease(enc);
    struct M {
      bool ok = false;
      std::string msg;
    } m;
    WGPUBufferMapCallbackInfo mcb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    mcb.mode                      = WGPUCallbackMode_WaitAnyOnly;
    mcb.callback                  = [](WGPUMapAsyncStatus status, WGPUStringView msg, void *u1, void *) {
      M *mm   = static_cast<M *>(u1);
      mm->ok  = status == WGPUMapAsyncStatus_Success;
      mm->msg = str(msg);
    };
    mcb.userdata1 = &m;
    wait(p_.BufferMapAsync(staging_, WGPUMapMode_Read, 0, n, mcb), "mapAsync");
    raise_errors("read_buffer");
    if (!m.ok) throw std::runtime_error("WebGPU: mapAsync failed: " + m.msg);
    const uint8_t *p = static_cast<const uint8_t *>(p_.BufferGetConstMappedRange(staging_, 0, n));
    std::memcpy(dst, p + (offset - o0), bytes);
    p_.BufferUnmap(staging_);
  }

  PipelineId create_pipeline(const KernelCode &code, const std::vector<BindingKind> &layout) override {
    if (code.wgsl == nullptr) throw std::runtime_error("WebGPU: kernel " + code.entry + " has no WGSL");
    Pipe p;
    std::vector<WGPUBindGroupLayoutEntry> e(layout.size());
    for (size_t i = 0; i < layout.size(); ++i) {
      e[i]             = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
      e[i].binding     = static_cast<uint32_t>(i);
      e[i].visibility  = WGPUShaderStage_Compute;
      e[i].buffer.type = layout[i] == BindingKind::Uniform       ? WGPUBufferBindingType_Uniform
                         : layout[i] == BindingKind::StorageRead ? WGPUBufferBindingType_ReadOnlyStorage
                                                                 : WGPUBufferBindingType_Storage;
    }
    p_.DevicePushErrorScope(device_, WGPUErrorFilter_Validation);
    WGPUBindGroupLayoutDescriptor bld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    bld.entryCount                    = e.size();
    bld.entries                       = e.data();
    p.bgl                             = p_.DeviceCreateBindGroupLayout(device_, &bld);
    WGPUPipelineLayoutDescriptor pld  = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pld.bindGroupLayoutCount          = 1;
    pld.bindGroupLayouts              = &p.bgl;
    p.layout                          = p_.DeviceCreatePipelineLayout(device_, &pld);
    WGPUShaderSourceWGSL src          = WGPU_SHADER_SOURCE_WGSL_INIT;
    src.code                          = WGPUStringView{code.wgsl, code.wgsl_size};
    WGPUShaderModuleDescriptor smd    = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    smd.nextInChain                   = &src.chain;
    smd.label                         = sv(code.entry);
    WGPUShaderModule sm               = p_.DeviceCreateShaderModule(device_, &smd);
    WGPUComputePipelineDescriptor cpd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    cpd.label                         = sv(code.entry);
    cpd.layout                        = p.layout;
    cpd.compute.module                = sm;
    cpd.compute.entryPoint            = sv(code.entry);
    p.pipe                            = p_.DeviceCreateComputePipeline(device_, &cpd);
    p_.ShaderModuleRelease(sm);
    struct S {
      bool error = false;
      std::string msg;
    } s;
    WGPUPopErrorScopeCallbackInfo ecb = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
    ecb.mode                          = WGPUCallbackMode_WaitAnyOnly;
    ecb.callback = [](WGPUPopErrorScopeStatus status, WGPUErrorType type, WGPUStringView m, void *u1,
                      void *) {
      S *ss = static_cast<S *>(u1);
      if (status != WGPUPopErrorScopeStatus_Success || type != WGPUErrorType_NoError) {
        ss->error = true;
        ss->msg   = str(m);
      }
    };
    ecb.userdata1 = &s;
    wait(p_.DevicePopErrorScope(device_, ecb), "popErrorScope");
    if (s.error || p.pipe == nullptr)
      throw std::runtime_error("WebGPU: kernel " + code.entry + " rejected:\n" + s.msg);
    return put(pipes_, p);
  }

  void dispatch(PipelineId pid, const std::vector<Binding> &bindings, uint32_t gx, uint32_t gy,
                uint32_t gz) override {
    Pipe &p = pipes_.at(pid);
    std::vector<WGPUBindGroupEntry> e(bindings.size());
    for (size_t i = 0; i < bindings.size(); ++i) {
      const Buf &b = bufs_.at(bindings[i].buffer);
      e[i]         = WGPU_BIND_GROUP_ENTRY_INIT;
      e[i].binding = bindings[i].slot;
      e[i].buffer  = b.buf;
      e[i].offset  = bindings[i].offset;
      e[i].size    = bindings[i].size == 0 ? WGPU_WHOLE_SIZE : bindings[i].size;
    }
    WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    bgd.layout                  = p.bgl;
    bgd.entryCount              = e.size();
    bgd.entries                 = e.data();
    WGPUBindGroup bg            = p_.DeviceCreateBindGroup(device_, &bgd);
    begin_pass();
    p_.ComputePassEncoderSetPipeline(pass_, p.pipe);
    p_.ComputePassEncoderSetBindGroup(pass_, 0, bg, 0, nullptr);
    p_.ComputePassEncoderDispatchWorkgroups(pass_, gx, gy, gz);
    p_.BindGroupRelease(bg);
  }

  // queue.writeBuffer and submits are ordered on the queue: a flush needs no more.
  void flush() override {
    if (encoder_ == nullptr) return;
    end_pass();
    WGPUCommandBuffer cb = p_.CommandEncoderFinish(encoder_, nullptr);
    p_.CommandEncoderRelease(encoder_);
    encoder_ = nullptr;
    p_.QueueSubmit(queue_, 1, &cb);
    p_.CommandBufferRelease(cb);
    inflight_ = true;
  }
  void submit() override {
    flush();
    if (!inflight_) return;
    WGPUQueueWorkDoneCallbackInfo wcb = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
    wcb.mode                          = WGPUCallbackMode_WaitAnyOnly;
    wcb.callback                      = [](WGPUQueueWorkDoneStatus, void *, void *) {};
    wait(p_.QueueOnSubmittedWorkDone(queue_, wcb), "onSubmittedWorkDone");
    inflight_ = false;
    for (WGPUBuffer b : retired_) {
      p_.BufferDestroy(b);
      p_.BufferRelease(b);
    }
    retired_.clear();
    raise_errors("submit");
  }

  bool supports(BlockFormat f) const override {
    return p_.DeviceHasFeature(device_, f == BlockFormat::BC1_RGB ? WGPUFeatureName_TextureCompressionBC
                                                                  : WGPUFeatureName_TextureCompressionETC2);
  }

  TextureId create_texture(BlockFormat f, uint32_t width, uint32_t height, uint32_t mips) override {
    if (!supports(f)) throw std::runtime_error("WebGPU: the device does not sample this format");
    Tex t;
    t.width                 = width;
    t.height                = height;
    WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
    d.usage                 = WGPUTextureUsage_CopyDst | WGPUTextureUsage_TextureBinding;
    d.dimension             = WGPUTextureDimension_2D;
    d.size                  = WGPUExtent3D{(width + 3) & ~3u, (height + 3) & ~3u, 1};
    d.format                = wgpu_format(f);
    d.mipLevelCount         = mips;
    d.sampleCount           = 1;
    t.tex                   = p_.DeviceCreateTexture(device_, &d);
    raise_errors("createTexture");
    return put(texs_, t);
  }
  void destroy_texture(TextureId id) override {
    Tex &t = texs_.at(id);
    if (t.tex == nullptr) return;
    p_.TextureDestroy(t.tex);
    p_.TextureRelease(t.tex);
    t.tex = nullptr;
  }
  void copy_to_texture(BufferId src, size_t offset, TextureId dst, uint32_t mip) override {
    const Tex &t       = texs_.at(dst);
    const uint32_t bw  = (std::max(1u, t.width >> mip) + 3) / 4;
    const uint32_t bh  = (std::max(1u, t.height >> mip) + 3) / 4;
    const uint32_t row = bw * 8;
    begin_encoder();
    end_pass();
    WGPUTexelCopyBufferInfo s  = {};
    s.buffer                   = bufs_.at(src).buf;
    WGPUTexelCopyTextureInfo d = {};
    d.texture                  = t.tex;
    d.mipLevel                 = mip;
    d.aspect                   = WGPUTextureAspect_All;
    if (bh == 1 || row % 256 == 0) {
      s.layout.offset       = offset;
      s.layout.bytesPerRow  = bh == 1 ? WGPU_COPY_STRIDE_UNDEFINED : row;
      s.layout.rowsPerImage = WGPU_COPY_STRIDE_UNDEFINED;
      WGPUExtent3D ext{bw * 4, bh * 4, 1};
      p_.CommandEncoderCopyBufferToTexture(encoder_, &s, &d, &ext);
    } else {
      // bytesPerRow must be a multiple of 256: one block row at a time.
      for (uint32_t y = 0; y < bh; ++y) {
        s.layout.offset       = offset + size_t{y} * row;
        s.layout.bytesPerRow  = WGPU_COPY_STRIDE_UNDEFINED;
        s.layout.rowsPerImage = WGPU_COPY_STRIDE_UNDEFINED;
        d.origin              = WGPUOrigin3D{0, y * 4, 0};
        WGPUExtent3D ext{bw * 4, 4, 1};
        p_.CommandEncoderCopyBufferToTexture(encoder_, &s, &d, &ext);
      }
    }
  }

 private:
  struct Buf {
    WGPUBuffer buf = nullptr;
    size_t size    = 0;
  };
  struct Pipe {
    WGPUBindGroupLayout bgl   = nullptr;
    WGPUPipelineLayout layout = nullptr;
    WGPUComputePipeline pipe  = nullptr;
  };
  struct Tex {
    WGPUTexture tex = nullptr;
    uint32_t width = 0, height = 0;
  };
  template <typename T>
  static uint32_t put(std::vector<T> &v, const T &x) {
    v.push_back(x);
    return static_cast<uint32_t>(v.size() - 1);
  }

  void wait(WGPUFuture f, const char *what) {
    WGPUFutureWaitInfo w{f, 0};
    const WGPUWaitStatus st = p_.InstanceWaitAny(instance_, 1, &w, UINT64_MAX);
    if (st != WGPUWaitStatus_Success || !w.completed)
      throw std::runtime_error(std::string("WebGPU: waiting for ") + what + " failed");
  }
  void raise_errors(const char *what) {
    p_.InstanceProcessEvents(instance_);
    if (!error_.empty()) {
      std::string e = error_;
      error_.clear();
      throw std::runtime_error(std::string("WebGPU error (") + what + "): " + e);
    }
  }
  void begin_encoder() {
    if (encoder_ == nullptr) encoder_ = p_.DeviceCreateCommandEncoder(device_, nullptr);
  }
  void begin_pass() {
    begin_encoder();
    if (pass_ == nullptr) pass_ = p_.CommandEncoderBeginComputePass(encoder_, nullptr);
  }
  void end_pass() {
    if (pass_ == nullptr) return;
    p_.ComputePassEncoderEnd(pass_);
    p_.ComputePassEncoderRelease(pass_);
    pass_ = nullptr;
  }

  void shutdown() {
    if (device_ != nullptr) {
      if (pass_ != nullptr) {
        p_.ComputePassEncoderEnd(pass_);
        p_.ComputePassEncoderRelease(pass_);
      }
      if (encoder_ != nullptr) p_.CommandEncoderRelease(encoder_);
      for (WGPUBuffer b : retired_) p_.BufferRelease(b);
      for (Buf &b : bufs_)
        if (b.buf != nullptr) p_.BufferRelease(b.buf);
      for (Tex &t : texs_)
        if (t.tex != nullptr) p_.TextureRelease(t.tex);
      for (Pipe &p : pipes_) {
        p_.ComputePipelineRelease(p.pipe);
        p_.PipelineLayoutRelease(p.layout);
        p_.BindGroupLayoutRelease(p.bgl);
      }
      if (staging_ != nullptr) p_.BufferRelease(staging_);
      if (queue_ != nullptr) p_.QueueRelease(queue_);
      p_.DeviceRelease(device_);
    }
    if (adapter_ != nullptr) p_.AdapterRelease(adapter_);
    if (instance_ != nullptr) p_.InstanceRelease(instance_);
    // libdawn stays loaded: its threads and atexit handlers may outlive the device.
  }

  void *lib_ = nullptr;
  Procs p_;
  WGPUInstance instance_       = nullptr;
  WGPUAdapter adapter_         = nullptr;
  WGPUDevice device_           = nullptr;
  WGPUQueue queue_             = nullptr;
  WGPUCommandEncoder encoder_  = nullptr;
  WGPUComputePassEncoder pass_ = nullptr;
  WGPUBuffer staging_          = nullptr;
  size_t staging_size_         = 0;
  size_t uniform_align_        = 256;
  size_t max_binding_          = size_t{128} << 20;
  std::string name_, error_;
  std::vector<Buf> bufs_;
  std::vector<Pipe> pipes_;
  std::vector<Tex> texs_;
  std::vector<WGPUBuffer> retired_;
  bool inflight_ = false;  // flush() started work not waited for yet
};

}  // namespace

std::unique_ptr<Device> create_webgpu_device(std::string &error) {
  std::unique_ptr<WebGpuDevice> d(new WebGpuDevice());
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
