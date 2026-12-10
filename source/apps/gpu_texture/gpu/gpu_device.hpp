// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// Backend-neutral GPU compute interface of the texture pipeline.
//
// Deliberately small, so that every backend (Vulkan now; Metal and WebGPU later) maps
// onto it directly:
//  - buffers: storage (read or read-write in a kernel) and uniform (kernel parameters);
//    WebGPU has no push constants, so parameters always travel in a uniform buffer
//  - compute pipelines built from a compiled kernel (SPIR-V / MSL / WGSL) and a binding
//    layout: an ordered list of binding slots, all in set / group 0
//  - dispatches recorded into a batch, executed in order with a full memory barrier
//    between them, by submit()
//  - texture formats query and buffer -> texture copies (compressed blocks are always
//    produced in a buffer first: no aliasing of compressed images)
// Kernels keep to the WebGPU baseline: 32-bit scalar types, <= 16 KB of workgroup memory,
// <= 256 invocations per workgroup, at most 8 storage buffers per kernel.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace gputex {
namespace gpu {

enum class BufferKind { Storage, Uniform };
enum class BindingKind { Uniform, StorageRead, StorageReadWrite };
enum class BlockFormat { BC1_RGB, ETC2_RGB8, BC3_RGBA, ETC2_RGBA8 };
inline uint32_t block_format_bytes(BlockFormat f) {
  return f == BlockFormat::BC3_RGBA || f == BlockFormat::ETC2_RGBA8 ? 16u : 8u;
}
inline bool block_format_is_bc(BlockFormat f) { return f == BlockFormat::BC1_RGB || f == BlockFormat::BC3_RGBA; }

using BufferId   = uint32_t;
using PipelineId = uint32_t;
using TextureId  = uint32_t;

struct KernelCode {
  const uint8_t *data = nullptr;  // SPIR-V words for Vulkan
  size_t size         = 0;        // bytes
  std::string entry;
  const char *wgsl = nullptr;  // WGSL source for WebGPU
  size_t wgsl_size = 0;        // bytes (no terminator)
  KernelCode()     = default;
  KernelCode(const uint8_t *data_, size_t size_, std::string entry_, const char *wgsl_, size_t wgsl_size_)
      : data(data_), size(size_), entry(std::move(entry_)), wgsl(wgsl_), wgsl_size(wgsl_size_) {}
};

struct Binding {
  uint32_t slot   = 0;
  BufferId buffer = 0;
  size_t offset   = 0;
  size_t size     = 0;  // 0: to the end of the buffer
  Binding()       = default;
  Binding(uint32_t slot_, BufferId buffer_, size_t offset_ = 0, size_t size_ = 0)
      : slot(slot_), buffer(buffer_), offset(offset_), size(size_) {}
};

// The kept buffers of a device (see Device::create_buffer).  Backends allocate a buffer
// with capacity(bytes), the size rounded up to a step of 1/8 of its power of two (so the
// next image, a little larger, still fits), and keep their own handles in the buffer's slot.
class BufferPool {
 public:
  BufferPool() {
    const char *mb = std::getenv("GPUTEX_BUFFER_POOL_MB");
    if (mb != nullptr && *mb != 0) limit_ = static_cast<size_t>(std::strtoull(mb, nullptr, 10)) << 20;
  }
  // bytes rounded up as described, but not past max_size unless bytes is.
  static size_t capacity(size_t bytes, size_t max_size) {
    size_t p = 256;
    while (p < bytes) p <<= 1;
    const size_t step = std::max<size_t>(p / 8, 256);
    const size_t cap  = (bytes + step - 1) / step * step;
    return cap > max_size ? std::max(bytes, max_size) : cap;
  }
  // A kept buffer of this kind with room for bytes and at most 1/4 more (+ 4 KB), the
  // smallest; UINT32_MAX if there is none.
  BufferId take(BufferKind kind, size_t bytes) {
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < kept_.size(); ++i) {
      const Kept &k = kept_[i];
      if (k.kind != kind || k.cap < bytes || k.cap > bytes + bytes / 4 + 4096) continue;
      if (best == SIZE_MAX || k.cap < kept_[best].cap) best = i;
    }
    if (best == SIZE_MAX) return UINT32_MAX;
    const BufferId id = kept_[best].id;
    bytes_ -= kept_[best].cap;
    kept_.erase(kept_.begin() + static_cast<std::ptrdiff_t>(best));
    return id;
  }
  // Keeps a buffer; returns those to free now (the oldest, past the limit).
  std::vector<BufferId> put(BufferId id, BufferKind kind, size_t cap) {
    kept_.push_back(Kept{id, kind, cap});
    bytes_ += cap;
    std::vector<BufferId> out;
    while (bytes_ > limit_ && !kept_.empty()) {
      out.push_back(kept_.front().id);
      bytes_ -= kept_.front().cap;
      kept_.erase(kept_.begin());
    }
    return out;
  }
  // A new limit; returns the buffers to free now (the oldest, past it).
  std::vector<BufferId> set_limit(size_t bytes) {
    limit_ = bytes;
    std::vector<BufferId> out;
    while (bytes_ > limit_ && !kept_.empty()) {
      out.push_back(kept_.front().id);
      bytes_ -= kept_.front().cap;
      kept_.erase(kept_.begin());
    }
    return out;
  }
  size_t bytes() const { return bytes_; }
  std::vector<BufferId> take_all() {
    std::vector<BufferId> out;
    for (const Kept &k : kept_) out.push_back(k.id);
    kept_.clear();
    bytes_ = 0;
    return out;
  }

 private:
  struct Kept {
    BufferId id;
    BufferKind kind;
    size_t cap;
  };
  std::vector<Kept> kept_;
  size_t bytes_ = 0, limit_ = size_t{512} << 20;
};

// Identifies a kernel's compiled code and a binding layout (the code is static data).
inline std::string pipeline_key(const KernelCode &code, const std::vector<BindingKind> &layout) {
  std::string k(reinterpret_cast<const char *>(&code.data), sizeof(code.data));
  k.append(reinterpret_cast<const char *>(&code.size), sizeof(code.size));
  k.append(reinterpret_cast<const char *>(&code.wgsl), sizeof(code.wgsl));
  k.append(reinterpret_cast<const char *>(&code.wgsl_size), sizeof(code.wgsl_size));
  for (BindingKind b : layout) k.push_back(static_cast<char>('0' + static_cast<int>(b)));
  k.push_back('|');
  k += code.entry;
  return k;
}

class Device {
 public:
  virtual ~Device()                = default;
  virtual std::string name() const = 0;

  // Offsets of uniform bindings must be multiples of this (256 in WebGPU).
  virtual size_t uniform_alignment() const = 0;
  // The largest storage buffer one binding may cover (128 MB in the WebGPU baseline).
  virtual size_t max_storage_binding() const = 0;

  // Between set_overlap(true) and set_overlap(false), dispatches after the first need not
  // wait for each other (they touch disjoint data); a backend may run them concurrently.
  virtual void set_overlap(bool) {}

  // Optional GPU timing.  enable_timing() returns false where the backend cannot time
  // work on the GPU.  Once enabled, the GPU time of the work recorded after set_stage(s) is
  // added to stage s (GpuStage) when it has run; stage_ms() returns the sums since
  // reset_timing(), in milliseconds.
  virtual bool enable_timing() { return false; }
  virtual void set_stage(uint32_t) {}
  virtual void reset_timing() {}
  virtual std::vector<double> stage_ms() const { return std::vector<double>(); }

  // Buffers are pooled: destroy_buffer keeps the buffer on the device (once no submitted
  // work uses it), and create_buffer hands out a kept one of the same kind that is large
  // enough and not much larger, so a device converting image after image allocates (and,
  // on WebGPU, zero-fills) its buffers once.  A buffer's contents are undefined when
  // created, as before.  Kept buffers count against a limit (GPUTEX_BUFFER_POOL_MB,
  // default 512 MB; the oldest go first); release_unused_buffers() frees them all.
  virtual BufferId create_buffer(size_t bytes, BufferKind kind)                       = 0;
  virtual void destroy_buffer(BufferId b)                                             = 0;
  virtual void release_unused_buffers() {}
  // The limit on kept buffers (frees the oldest past it); their bytes.
  virtual void set_buffer_pool_limit(size_t) {}
  virtual size_t unused_buffer_bytes() const { return 0; }
  virtual void write_buffer(BufferId b, size_t offset, const void *src, size_t bytes) = 0;
  virtual void read_buffer(BufferId b, size_t offset, void *dst, size_t bytes)        = 0;
  // write_buffer of rows rows of row_bytes each, src_stride bytes apart in src, to
  // consecutive bytes at offset.  The default packs them and calls write_buffer.
  virtual void write_rows(BufferId b, size_t offset, const void *src, size_t row_bytes, size_t src_stride,
                          size_t rows) {
    std::vector<uint8_t> tmp(row_bytes * rows);
    for (size_t y = 0; y < rows; ++y)
      std::memcpy(tmp.data() + y * row_bytes, static_cast<const uint8_t *>(src) + y * src_stride,
                  row_bytes);
    write_buffer(b, offset, tmp.data(), tmp.size());
  }
  // write_rows() of bytes that no work started before and not yet waited for reads or writes
  // (the caller vouches for it: new rows of a plane, say).  A backend may then put them
  // straight into the buffer even while that work runs.  Default: write_rows().
  virtual void write_new_rows(BufferId b, size_t offset, const void *src, size_t row_bytes,
                              size_t src_stride, size_t rows) {
    write_rows(b, offset, src, row_bytes, src_stride, rows);
  }
  // Zeros bytes at offset (both multiples of 4), ordered like write_buffer.
  virtual void zero_buffer(BufferId b, size_t offset, size_t bytes) {
    const std::vector<uint8_t> zeros(std::min<size_t>(bytes, size_t{16} << 20), 0);
    for (size_t done = 0; done < bytes; done += zeros.size())
      write_buffer(b, offset + done, zeros.data(), std::min(zeros.size(), bytes - done));
  }

  // A pipeline for a kernel and binding layout.  A device keeps its pipelines: asking again
  // for the same kernel (same compiled code) and layout returns the same one, so each
  // image after the first creates none.
  virtual PipelineId create_pipeline(const KernelCode &code, const std::vector<BindingKind> &layout) = 0;

  // Records a dispatch of groups (x, y, z) into the current batch.
  virtual void dispatch(PipelineId p, const std::vector<Binding> &bindings, uint32_t gx, uint32_t gy,
                        uint32_t gz) = 0;
  // Executes the batch and waits for it (and for every batch flush() started).
  virtual void submit() = 0;
  // Starts the batch without waiting for it, so that the host can prepare the next one
  // meanwhile.  Batches run in order, and writes after flush() (write_buffer and the
  // like) do not reach the GPU before the batches already started are done with it.
  // Buffers destroyed meanwhile stay alive until then.  Default: submit().
  virtual void flush() { submit(); }

  virtual bool supports(BlockFormat f) const = 0;
  // A sampled 2-D texture with mips; regions are filled by copy_to_texture.
  virtual TextureId create_texture(BlockFormat f, uint32_t width, uint32_t height, uint32_t mips) = 0;
  virtual void destroy_texture(TextureId t)                                                       = 0;
  // Records a copy of whole 8-byte blocks, row-major, from a buffer into a mip level.
  virtual void copy_to_texture(BufferId src, size_t offset, TextureId dst, uint32_t mip) = 0;
};

// Stages of GPU work, for the optional timing (Device::enable_timing).
enum GpuStage : uint32_t {
  GPU_STAGE_UPLOAD = 0,  // host -> GPU copies (backends that stage their writes)
  GPU_STAGE_EXPAND,      // 16-bit subbands to floats
  GPU_STAGE_HT,          // HT block decoding
  GPU_STAGE_SYNTH,       // synthesis of the LL planes
  GPU_STAGE_FUSED,       // fused regions: last levels, pixels of mips 0 and 1
  GPU_STAGE_ENCODE,      // the blocks of mips 0 and 1
  GPU_STAGE_COARSE,      // coarse mips: gather, downsample, encode
  GPU_STAGE_TEXTURE,     // buffer -> texture copies
  GPU_NUM_STAGES
};
const char *gpu_stage_name(uint32_t stage);

// The first Vulkan device with a compute queue (a discrete GPU if there is one).
// Returns null and sets error if Vulkan is not available.
std::unique_ptr<Device> create_vulkan_device(std::string &error);
// A WebGPU device through Dawn's native library (loaded at run time: $GPUTEX_DAWN_LIB, else
// the path the build was configured with, else libdawn.so).  Baseline WebGPU limits; BC and
// ETC2 texture compression are enabled where the adapter has them.  Returns null and sets
// error if Dawn or an adapter is not available.
std::unique_ptr<Device> create_webgpu_device(std::string &error);
// The backends this build has, in order of preference ("vulkan", "webgpu").
std::vector<std::string> device_backends();
// A device of the named backend (empty: the first of device_backends()).  Returns null and
// sets error if that backend is not built in or has no device.
std::unique_ptr<Device> create_device(const std::string &backend, std::string &error);

}  // namespace gpu
}  // namespace gputex
