// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// The WebGPU backend, on Dawn's native library (webgpu.h of Dawn 138), loaded at run time.
// It runs the WGSL that Slang makes of each kernel, so Dawn's WGSL compiler (Tint)
// validates every kernel against the WebGPU rules when the pipeline is created.
//
// The Device interface maps onto WebGPU as follows:
//  - write_buffer / write_rows: the bytes go straight into upload buffers that are mapped
//    for writing (a pool of 8 MB buffers, mapped again once the GPU has copied from them),
//    and a copy into the target is recorded in an upload command buffer that is submitted
//    before the batch.  So, like the Vulkan backend's staging, a write reaches the GPU
//    before the next batch's commands, and a buffer region is written once per batch (the
//    callers keep to that: parameter slots).  queue.writeBuffer copied every write once more
//    into Dawn's own staging memory (24 MB per 2048² image: ~4 ms on an RX 7800 XT).
//  - zero_buffer: a clear in the upload command buffer.
//  - dispatch: one compute pass per batch; WebGPU orders the dispatches of a pass that
//    share buffers by itself (each dispatch is a usage scope).
//  - read_buffer: a copy into a mappable staging buffer, submitted on its own, then mapped.
//  - textures: BC1 is BC1RGBAUnorm (WebGPU has no RGB-only BC1; the encoders never use the
//    transparent index), ETC2 is ETC2RGB8Unorm.  WebGPU wants compressed textures whose
//    size is a multiple of the block size, so the base level is rounded up to 4; a copy
//    whose block rows are not a multiple of 256 bytes goes row by row.
//  - timing (adapters with timestamp queries): a timestamp (an empty compute pass that
//    writes one at its end) where a batch starts, where its stage changes and where it ends,
//    and around each upload command buffer; Dawn's timestamp quantization is turned off.

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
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
  X(BufferGetMappedRange)                 \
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
  X(CommandEncoderClearBuffer)            \
  X(CommandEncoderResolveQuerySet)        \
  X(DeviceCreateQuerySet)                 \
  X(QuerySetDestroy)                      \
  X(QuerySetRelease)                      \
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
  switch (f) {
    case BlockFormat::BC1_RGB:
      return WGPUTextureFormat_BC1RGBAUnorm;
    case BlockFormat::BC3_RGBA:
      return WGPUTextureFormat_BC3RGBAUnorm;
    case BlockFormat::ETC2_RGBA8:
      return WGPUTextureFormat_ETC2RGBA8Unorm;
    default:
      return WGPUTextureFormat_ETC2RGB8Unorm;
  }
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
    for (WGPUFeatureName f : {WGPUFeatureName_TextureCompressionBC, WGPUFeatureName_TextureCompressionETC2,
                              WGPUFeatureName_TimestampQuery})
      if (p_.AdapterHasFeature(adapter_, f)) features.push_back(f);
    // Timestamps to the nanosecond, for -bench (Dawn rounds them by default).
    WGPUDawnTogglesDescriptor toggles = WGPU_DAWN_TOGGLES_DESCRIPTOR_INIT;
    off_names_.push_back("timestamp_quantization");
    // Experiments with Dawn's toggles (unsafe: not for shipping):
    //   GPUTEX_WGPU_TOGGLES=a,-b,... toggles to enable (a) or disable (-b), e.g.
    //                                disable_robustness, disable_workgroup_init,
    //                                disable_polyfills_on_integer_div_and_mod,
    //                                -lazy_clear_resource_on_first_use
    //   GPUTEX_WGPU_NO_ROBUSTNESS=1  shorthand for disable_robustness (WebGPU's bounds
    //                                checks on buffer accesses; a browser cannot turn them off)
    std::string list;
    if (const char *t = std::getenv("GPUTEX_WGPU_TOGGLES")) list = t;
    const char *nr = std::getenv("GPUTEX_WGPU_NO_ROBUSTNESS");
    if (nr != nullptr && *nr != 0 && *nr != '0') list += ",disable_robustness";
    for (size_t a = 0; a < list.size();) {
      size_t b = list.find(',', a);
      if (b == std::string::npos) b = list.size();
      if (b > a + 1 && list[a] == '-')
        off_names_.push_back(list.substr(a + 1, b - a - 1));
      else if (b > a)
        toggle_names_.push_back(list.substr(a, b - a));
      a = b + 1;
    }
    if (!toggle_names_.empty() || off_names_.size() > 1) {
      std::string shown;
      for (const std::string &t : toggle_names_) shown += (shown.empty() ? "" : ", ") + t;
      for (size_t k = 1; k < off_names_.size(); ++k) shown += (shown.empty() ? "-" : ", -") + off_names_[k];
      name_ += " [" + shown + "]";
      toggle_names_.push_back("allow_unsafe_apis");
      for (const std::string &t : toggle_names_) toggle_ptrs_.push_back(t.c_str());
      toggles.enabledToggleCount = toggle_ptrs_.size();
      toggles.enabledToggles     = toggle_ptrs_.data();
    }
    for (const std::string &t : off_names_) off_ptrs_.push_back(t.c_str());
    toggles.disabledToggleCount = off_ptrs_.size();
    toggles.disabledToggles     = off_ptrs_.data();
    WGPUDeviceDescriptor dd                 = WGPU_DEVICE_DESCRIPTOR_INIT;
    dd.nextInChain                          = &toggles.chain;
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
    const char *trace = std::getenv("GPUTEX_TRACE");
    trace_            = trace != nullptr && *trace != 0 && *trace != '0';
    max_binding_   = static_cast<size_t>(lim.maxStorageBufferBindingSize);
    return true;
  }

  std::string name() const override { return name_; }
  size_t uniform_alignment() const override { return uniform_align_; }
  size_t max_storage_binding() const override { return max_binding_; }

  BufferId create_buffer(size_t bytes, BufferKind kind) override {
    bytes                 = std::max<size_t>((bytes + 3) & ~size_t{3}, 4);
    const BufferId reused = pool_.take(kind, bytes);
    if (reused != UINT32_MAX) {
      bufs_[reused].size = bytes;
      return reused;
    }
    Buf b;
    b.size                 = bytes;
    b.kind                 = kind;
    b.cap                  = (BufferPool::capacity(bytes, max_binding_) + 3) & ~size_t{3};
    WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
    d.size                 = b.cap;
    d.usage                = kind == BufferKind::Uniform
                                 ? (WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst)
                                 : (WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
    b.buf                  = p_.DeviceCreateBuffer(device_, &d);
    if (b.buf == nullptr) throw std::runtime_error("WebGPU: createBuffer failed");
    raise_errors("createBuffer");
    for (size_t i = 0; i < bufs_.size(); ++i)
      if (bufs_[i].buf == nullptr) {
        bufs_[i] = b;
        return static_cast<BufferId>(i);
      }
    return put(bufs_, b);
  }
  void release_unused_buffers() override {
    for (BufferId id : pool_.take_all()) free_buffer(id);
  }
  void set_buffer_pool_limit(size_t bytes) override {
    for (BufferId id : pool_.set_limit(bytes)) free_buffer(id);
  }
  size_t unused_buffer_bytes() const override { return pool_.bytes(); }
  void destroy_buffer(BufferId id) override {
    if (bufs_.at(id).buf == nullptr) return;
    // A buffer that recorded or submitted work uses is kept once that work is done.
    if (encoder_ != nullptr || upload_ != nullptr || inflight_)
      retired_.push_back(id);
    else
      keep(id);
  }
  void write_buffer(BufferId id, size_t offset, const void *src, size_t bytes) override {
    Buf &b = bufs_.at(id);
    check_write(b, offset, bytes, "write_buffer");
    const uint8_t *s = static_cast<const uint8_t *>(src);
    stage_write(b, offset, bytes, [s](uint8_t *out, size_t at, size_t n) { std::memcpy(out, s + at, n); });
  }
  void write_rows(BufferId id, size_t offset, const void *src, size_t row_bytes, size_t src_stride,
                  size_t rows) override {
    Buf &b = bufs_.at(id);
    check_write(b, offset, row_bytes * rows, "write_rows");
    if (row_bytes == 0) return;
    const uint8_t *s = static_cast<const uint8_t *>(src);
    // Bytes [at, at + n) of the packed rows.
    stage_write(b, offset, row_bytes * rows, [=](uint8_t *out, size_t at, size_t n) {
      size_t y = at / row_bytes, x = at % row_bytes;
      while (n != 0) {
        const size_t k = std::min(n, row_bytes - x);
        std::memcpy(out, s + y * src_stride + x, k);
        out += k;
        n -= k;
        ++y;
        x = 0;
      }
    });
  }
  // Upload buffers are written by the host only: new rows need nothing else.
  void write_new_rows(BufferId id, size_t offset, const void *src, size_t row_bytes, size_t src_stride,
                      size_t rows) override {
    write_rows(id, offset, src, row_bytes, src_stride, rows);
  }
  void zero_buffer(BufferId id, size_t offset, size_t bytes) override {
    Buf &b = bufs_.at(id);
    check_write(b, offset, bytes, "zero_buffer");
    if (bytes % 4 != 0) throw std::runtime_error("WebGPU: zero_buffer size must be a multiple of 4");
    if (bytes == 0) return;
    begin_upload();
    p_.CommandEncoderClearBuffer(upload_, b.buf, offset, bytes);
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
    submit_uploads();  // the writes recorded so far come first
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
    const std::string key = pipeline_key(code, layout);
    const auto known      = pipe_ids_.find(key);
    if (known != pipe_ids_.end()) return known->second;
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
    const PipelineId id = put(pipes_, p);
    pipe_ids_[key]      = id;
    return id;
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
      e[i].size    = bindings[i].size != 0 ? bindings[i].size : b.size - bindings[i].offset;  // not the capacity
    }
    WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    bgd.layout                  = p.bgl;
    bgd.entryCount              = e.size();
    bgd.entries                 = e.data();
    WGPUBindGroup bg            = p_.DeviceCreateBindGroup(device_, &bgd);
    begin_encoder();
    time_segment();
    begin_pass();
    p_.ComputePassEncoderSetPipeline(pass_, p.pipe);
    p_.ComputePassEncoderSetBindGroup(pass_, 0, bg, 0, nullptr);
    p_.ComputePassEncoderDispatchWorkgroups(pass_, gx, gy, gz);
    p_.BindGroupRelease(bg);
  }

  // The upload command buffer, then the batch's: submits are ordered on the queue.
  void flush() override {
    if (upload_ == nullptr && encoder_ == nullptr) return;
    const double t0 = trace_ ? now_ms() : 0.0;
    flush_work();
    if (trace_ && timing_) {
      batches_.push_back(Batch{t0, now_ms() - t0});
      batch_ = static_cast<uint32_t>(batches_.size());
    }
  }
  void flush_work() {
    if (upload_ != nullptr) {
      submit_uploads();
      inflight_ = true;
    }
    if (encoder_ == nullptr) return;
    end_segment();
    resolve_queries(encoder_);
    end_pass();
    WGPUCommandBuffer cb = p_.CommandEncoderFinish(encoder_, nullptr);
    p_.CommandEncoderRelease(encoder_);
    encoder_ = nullptr;
    p_.QueueSubmit(queue_, 1, &cb);
    p_.CommandBufferRelease(cb);
    inflight_ = true;
  }
  void submit() override {
    wait_start_ = trace_ ? now_ms() : 0.0;
    flush();
    if (!inflight_) return;
    WGPUQueueWorkDoneCallbackInfo wcb = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
    wcb.mode                          = WGPUCallbackMode_WaitAnyOnly;
    wcb.callback                      = [](WGPUQueueWorkDoneStatus, void *, void *) {};
    wait(p_.QueueOnSubmittedWorkDone(queue_, wcb), "onSubmittedWorkDone");
    inflight_ = false;
    for (BufferId id : retired_) keep(id);
    retired_.clear();
    p_.InstanceProcessEvents(instance_);  // upload buffers mapped again
    if (timing_) collect_times();
    raise_errors("submit");
  }

  bool enable_timing() override {
    if (timing_) return true;
    if (!p_.DeviceHasFeature(device_, WGPUFeatureName_TimestampQuery)) return false;
    WGPUQuerySetDescriptor qd = WGPU_QUERY_SET_DESCRIPTOR_INIT;
    qd.type                   = WGPUQueryType_Timestamp;
    qd.count                  = kQueries;
    queries_                  = p_.DeviceCreateQuerySet(device_, &qd);
    WGPUBufferDescriptor d    = WGPU_BUFFER_DESCRIPTOR_INIT;
    d.size                    = size_t{kQueries} * 8;
    d.usage                   = WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc;
    resolved_                 = p_.DeviceCreateBuffer(device_, &d);
    d.usage                   = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
    times_                    = p_.DeviceCreateBuffer(device_, &d);
    raise_errors("enable_timing");
    timing_ = queries_ != nullptr && resolved_ != nullptr && times_ != nullptr;
    reset_timing();
    return timing_;
  }
  void set_stage(uint32_t stage) override { stage_ = stage < GPU_NUM_STAGES ? stage : 0; }
  void reset_timing() override { stage_ns_.assign(GPU_NUM_STAGES, 0.0); }
  std::vector<double> stage_ms() const override {
    std::vector<double> v(stage_ns_.size());
    for (size_t i = 0; i < v.size(); ++i) v[i] = stage_ns_[i] * 1e-6;
    return v;
  }

  bool supports(BlockFormat f) const override {
    return p_.DeviceHasFeature(device_, block_format_is_bc(f) ? WGPUFeatureName_TextureCompressionBC
                                                               : WGPUFeatureName_TextureCompressionETC2);
  }

  TextureId create_texture(BlockFormat f, uint32_t width, uint32_t height, uint32_t mips) override {
    if (!supports(f)) throw std::runtime_error("WebGPU: the device does not sample this format");
    Tex t;
    t.width                 = width;
    t.height                = height;
    t.block_bytes           = block_format_bytes(f);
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
    const uint32_t row = bw * t.block_bytes;
    begin_encoder();
    time_segment();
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
    WGPUBuffer buf  = nullptr;
    size_t size     = 0;  // as asked for (bindings, range checks), a multiple of 4
    size_t cap      = 0;  // allocated
    BufferKind kind = BufferKind::Storage;
  };
  void keep(BufferId id) {
    const Buf &b = bufs_.at(id);
    for (BufferId f : pool_.put(id, b.kind, b.cap)) free_buffer(f);
  }
  void free_buffer(BufferId id) {
    Buf &b = bufs_.at(id);
    if (b.buf == nullptr) return;
    p_.BufferDestroy(b.buf);
    p_.BufferRelease(b.buf);
    b = Buf{};
  }
  struct Pipe {
    WGPUBindGroupLayout bgl   = nullptr;
    WGPUPipelineLayout layout = nullptr;
    WGPUComputePipeline pipe  = nullptr;
  };
  struct Tex {
    WGPUTexture tex = nullptr;
    uint32_t width = 0, height = 0;
    uint32_t block_bytes = 8;
  };
  template <typename T>
  static uint32_t put(std::vector<T> &v, const T &x) {
    v.push_back(x);
    return static_cast<uint32_t>(v.size() - 1);
  }

  // --- uploads ---------------------------------------------------------------------------
  static constexpr size_t kChunk = size_t{8} << 20;
  struct Chunk {
    WGPUBuffer buf = nullptr;
    size_t size = 0, used = 0;
    uint8_t *ptr = nullptr;  // mapped for writing, else null
    bool ready   = false;    // mapped again after its copies (mapAsync done)
    bool failed  = false;
  };
  void check_write(const Buf &b, size_t offset, size_t bytes, const char *what) const {
    if (b.buf == nullptr || offset > b.size || bytes > b.size - offset)
      throw std::runtime_error(std::string(what) + " out of range");
    if (offset % 4 != 0) throw std::runtime_error(std::string("WebGPU: ") + what + " offset must be a multiple of 4");
  }
  void begin_upload() {
    if (upload_ != nullptr) return;
    upload_ = p_.DeviceCreateCommandEncoder(device_, nullptr);
    up_q0_  = timestamp(upload_);
  }
  // A mapped upload buffer with free space: the one being filled, else one mapped again,
  // else a new one.
  Chunk &upload_space() {
    if (cur_ != nullptr && cur_->used < cur_->size) return *cur_;
    p_.InstanceProcessEvents(instance_);
    Chunk *c = nullptr;
    for (std::unique_ptr<Chunk> &k : chunks_)
      if (k->ready) {
        c        = k.get();
        c->ready = false;
        c->used  = 0;
        c->ptr   = static_cast<uint8_t *>(p_.BufferGetMappedRange(c->buf, 0, c->size));
        break;
      }
    if (c == nullptr) {
      chunks_.emplace_back(new Chunk());
      c                      = chunks_.back().get();
      c->size                = kChunk;
      WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
      d.size                 = c->size;
      d.usage                = WGPUBufferUsage_MapWrite | WGPUBufferUsage_CopySrc;
      d.mappedAtCreation     = 1;
      c->buf                 = p_.DeviceCreateBuffer(device_, &d);
      if (c->buf != nullptr) c->ptr = static_cast<uint8_t *>(p_.BufferGetMappedRange(c->buf, 0, c->size));
    }
    if (c->ptr == nullptr) throw std::runtime_error("WebGPU: no mapped upload buffer");
    filled_.push_back(c);
    cur_ = c;
    return *c;
  }
  // bytes bytes at offset of b, produced by fill(out, at, n) (bytes [at, at + n) of the
  // data), through the upload buffers; the last 1-3 bytes of a size not a multiple of 4 are
  // padded with zeros (WebGPU copies multiples of 4 bytes; buffer sizes are such).
  template <typename Fill>
  void stage_write(Buf &b, size_t offset, size_t bytes, Fill fill) {
    if (bytes == 0) return;
    const size_t padded = (bytes + 3) & ~size_t{3};
    if (offset + padded > b.size) throw std::runtime_error("write out of range");
    begin_upload();
    for (size_t done = 0; done < padded;) {
      Chunk &c       = upload_space();
      const size_t n = std::min(c.size - c.used, padded - done);
      const size_t r = done < bytes ? std::min(n, bytes - done) : 0;
      fill(c.ptr + c.used, done, r);
      if (r < n) std::memset(c.ptr + c.used + r, 0, n - r);
      p_.CommandEncoderCopyBufferToBuffer(upload_, c.buf, c.used, b.buf, offset + done, n);
      c.used += n;
      done += n;
    }
  }
  // Submits the recorded writes; their upload buffers are mapped again once the GPU is done
  // with them.
  void submit_uploads() {
    if (upload_ == nullptr) return;
    if (up_q0_ != kNoQuery) {
      const uint32_t q1 = timestamp(upload_);
      if (q1 != kNoQuery) spans_.push_back(Span{up_q0_, q1, GPU_STAGE_UPLOAD, batch_});
    }
    WGPUCommandBuffer cb = p_.CommandEncoderFinish(upload_, nullptr);
    p_.CommandEncoderRelease(upload_);
    upload_ = nullptr;
    for (Chunk *c : filled_) {
      p_.BufferUnmap(c->buf);
      c->ptr = nullptr;
    }
    p_.QueueSubmit(queue_, 1, &cb);
    p_.CommandBufferRelease(cb);
    for (Chunk *c : filled_) {
      WGPUBufferMapCallbackInfo m = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
      m.mode                      = WGPUCallbackMode_AllowProcessEvents;
      m.callback                  = [](WGPUMapAsyncStatus status, WGPUStringView, void *u1, void *) {
        Chunk *k = static_cast<Chunk *>(u1);
        if (status == WGPUMapAsyncStatus_Success)
          k->ready = true;
        else
          k->failed = true;
      };
      m.userdata1 = c;
      p_.BufferMapAsync(c->buf, WGPUMapMode_Write, 0, c->size, m);
    }
    filled_.clear();
    cur_ = nullptr;
  }

  // --- timing ------------------------------------------------------------------------------
  static constexpr uint32_t kQueries = 4096, kNoQuery = UINT32_MAX;
  struct Span {
    uint32_t q0, q1, stage;  // GPU time between two timestamps, and its stage
    uint32_t batch;          // the flush() it went out with (GPUTEX_TRACE)
  };
  struct Batch {
    double host_ms;    // when flush() was called
    double submit_ms;  // how long flush() took (Dawn: finish, validation, submit)
  };
  static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  // A timestamp in enc after the commands recorded before (an empty pass writing one at its
  // end), or kNoQuery.
  uint32_t timestamp(WGPUCommandEncoder enc) {
    if (!timing_ || used_q_ >= kQueries) return kNoQuery;
    const uint32_t q             = used_q_++;
    WGPUPassTimestampWrites tw   = WGPU_PASS_TIMESTAMP_WRITES_INIT;
    tw.querySet                  = queries_;
    tw.endOfPassWriteIndex       = q;
    WGPUComputePassDescriptor pd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
    pd.timestampWrites           = &tw;
    WGPUComputePassEncoder pass  = p_.CommandEncoderBeginComputePass(enc, &pd);
    p_.ComputePassEncoderEnd(pass);
    p_.ComputePassEncoderRelease(pass);
    return q;
  }
  // Before work of the current stage in the batch: a timestamp where the batch starts or its
  // stage changes.
  void time_segment() {
    if (!timing_) return;
    if (seg_q_ != kNoQuery && seg_stage_ == stage_) return;
    end_pass();
    const uint32_t q = timestamp(encoder_);
    if (seg_q_ != kNoQuery && q != kNoQuery) spans_.push_back(Span{seg_q_, q, seg_stage_, batch_});
    seg_q_     = q;
    seg_stage_ = stage_;
  }
  void end_segment() {
    if (seg_q_ == kNoQuery) return;
    end_pass();
    const uint32_t q = timestamp(encoder_);
    if (q != kNoQuery) spans_.push_back(Span{seg_q_, q, seg_stage_, batch_});
    seg_q_ = kNoQuery;
  }
  // Resolves the timestamps written since the last resolve into the mappable buffer (from a
  // multiple of 32: resolve offsets are multiples of 256 bytes).
  void resolve_queries(WGPUCommandEncoder enc) {
    if (!timing_ || used_q_ <= resolved_q_) return;
    const uint64_t at = uint64_t{resolved_q_} * 8, n = uint64_t{used_q_ - resolved_q_} * 8;
    p_.CommandEncoderResolveQuerySet(enc, queries_, resolved_q_, used_q_ - resolved_q_, resolved_, at);
    p_.CommandEncoderCopyBufferToBuffer(enc, resolved_, at, times_, at, n);
    used_q_     = std::min<uint32_t>(uint32_t{kQueries}, (used_q_ + 31) & ~31u);
    resolved_q_ = used_q_;
  }
  // After a wait: the spans' times added to their stages.
  void collect_times() {
    if (used_q_ == 0) return;
    if (used_q_ > resolved_q_) {
      WGPUCommandEncoder enc = p_.DeviceCreateCommandEncoder(device_, nullptr);
      resolve_queries(enc);
      WGPUCommandBuffer cb = p_.CommandEncoderFinish(enc, nullptr);
      p_.QueueSubmit(queue_, 1, &cb);
      p_.CommandBufferRelease(cb);
      p_.CommandEncoderRelease(enc);
    }
    const size_t n = size_t{used_q_} * 8;
    struct M {
      bool ok = false;
    } m;
    WGPUBufferMapCallbackInfo mcb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    mcb.mode                      = WGPUCallbackMode_WaitAnyOnly;
    mcb.callback                  = [](WGPUMapAsyncStatus status, WGPUStringView, void *u1, void *) {
      static_cast<M *>(u1)->ok = status == WGPUMapAsyncStatus_Success;
    };
    mcb.userdata1 = &m;
    wait(p_.BufferMapAsync(times_, WGPUMapMode_Read, 0, n, mcb), "mapAsync (timestamps)");
    if (m.ok) {
      const uint64_t *t = static_cast<const uint64_t *>(p_.BufferGetConstMappedRange(times_, 0, n));
      for (const Span &s : spans_)
        if (t[s.q1] > t[s.q0]) stage_ns_[s.stage] += static_cast<double>(t[s.q1] - t[s.q0]);
      if (trace_ && batches_.size() > 1) trace_batches(t);
      p_.BufferUnmap(times_);
    }
    spans_.clear();
    batches_.clear();
    batch_ = 0;
    used_q_ = resolved_q_ = 0;
  }

  // GPUTEX_TRACE=1 (with timing on, as -bench sets it): for each wait on more than one
  // batch, when each batch was submitted, how long submitting took on the host, and when the
  // GPU ran it, in ms from the first (as the Vulkan backend prints it, plus the submit time).
  void trace_batches(const uint64_t *t) {
    const double h0 = batches_.front().host_ms;
    std::fprintf(stderr, "trace: %zu batches, wait called at %.2f ms\n", batches_.size(), wait_start_ - h0);
    uint64_t g0 = 0;
    for (const Span &s : spans_)
      if (s.batch == 0 && (g0 == 0 || t[s.q0] < g0)) g0 = t[s.q0];
    for (uint32_t k = 0; k < batches_.size(); ++k) {
      uint64_t a = 0, b = 0;
      std::vector<double> st(GPU_NUM_STAGES, 0.0);
      for (const Span &s : spans_) {
        if (s.batch != k || t[s.q1] < t[s.q0]) continue;
        if (a == 0 || t[s.q0] < a) a = t[s.q0];
        if (t[s.q1] > b) b = t[s.q1];
        st[s.stage] += static_cast<double>(t[s.q1] - t[s.q0]) * 1e-6;
      }
      if (a == 0) continue;
      if (g0 == 0) g0 = a;
      // Each command buffer's first and last timestamp: the uploads, then the batch's work.
      uint64_t ua = 0, ub = 0, wa = 0, wb = 0;
      for (const Span &s : spans_) {
        if (s.batch != k || t[s.q1] < t[s.q0]) continue;
        uint64_t &x = s.stage == GPU_STAGE_UPLOAD ? ua : wa, &y = s.stage == GPU_STAGE_UPLOAD ? ub : wb;
        if (x == 0 || t[s.q0] < x) x = t[s.q0];
        if (t[s.q1] > y) y = t[s.q1];
      }
      auto rel = [&](uint64_t v) { return v == 0 ? -1.0 : (static_cast<double>(v) - static_cast<double>(g0)) * 1e-6; };
      std::fprintf(stderr, "            uploads %7.2f .. %7.2f  work %7.2f .. %7.2f\n", rel(ua), rel(ub), rel(wa),
                   rel(wb));
      std::fprintf(stderr, "  batch %2u: submitted %7.2f (took %5.2f)  GPU %7.2f .. %7.2f ", k,
                   batches_[k].host_ms - h0, batches_[k].submit_ms,
                   (static_cast<double>(a) - static_cast<double>(g0)) * 1e-6,
                   (static_cast<double>(b) - static_cast<double>(g0)) * 1e-6);
      for (uint32_t i = 0; i < GPU_NUM_STAGES; ++i)
        if (st[i] > 0.005) std::fprintf(stderr, " %s %.2f", gpu_stage_name(i), st[i]);
      std::fprintf(stderr, "\n");
    }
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
      if (upload_ != nullptr) p_.CommandEncoderRelease(upload_);
      for (std::unique_ptr<Chunk> &c : chunks_)
        if (c->buf != nullptr) p_.BufferRelease(c->buf);
      if (queries_ != nullptr) p_.QuerySetRelease(queries_);
      if (resolved_ != nullptr) p_.BufferRelease(resolved_);
      if (times_ != nullptr) p_.BufferRelease(times_);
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
  std::map<std::string, PipelineId> pipe_ids_;  // create_pipeline's cache
  std::vector<Tex> texs_;
  std::vector<BufferId> retired_;  // destroyed while work may use them: kept after the wait
  BufferPool pool_;
  bool inflight_ = false;  // flush() started work not waited for yet
  std::vector<std::string> toggle_names_;  // GPUTEX_WGPU_TOGGLES
  std::vector<const char *> toggle_ptrs_;
  std::vector<std::string> off_names_;  // toggles to disable
  std::vector<const char *> off_ptrs_;
  // uploads
  WGPUCommandEncoder upload_ = nullptr;  // writes recorded since the last submit
  std::vector<std::unique_ptr<Chunk>> chunks_;
  std::vector<Chunk *> filled_;  // the upload buffers upload_ copies from
  Chunk *cur_ = nullptr;         // the one being filled
  // timing
  bool timing_          = false;
  WGPUQuerySet queries_ = nullptr;
  WGPUBuffer resolved_ = nullptr, times_ = nullptr;
  uint32_t used_q_ = 0, resolved_q_ = 0;
  uint32_t stage_ = 0, seg_stage_ = 0, seg_q_ = kNoQuery, up_q0_ = kNoQuery;
  std::vector<Span> spans_;
  bool trace_ = false;  // GPUTEX_TRACE=1: print a timeline of the batches
  std::vector<Batch> batches_;
  uint32_t batch_    = 0;
  double wait_start_ = 0;
  std::vector<double> stage_ns_;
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
