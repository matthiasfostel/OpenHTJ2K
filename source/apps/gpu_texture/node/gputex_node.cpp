// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// Node.js addon (Node-API 8) for the GPU texture pipeline: a JPEG 2000 / HTJ2K codestream
// in memory -> BC1 or ETC2 blocks with mips, ready for a compressed-texture upload in
// another API (WebGL, WebGPU, a game engine).  See node/index.d.ts for the JavaScript API.
// Also decode(): the library's own decode to 8-bit pixels, for images used as data (a
// height map, a sculpt map) rather than drawn.
//
// An Encoder owns one GPU device (Vulkan or WebGPU, when built in and present) and runs
// encodes on the libuv thread pool.  Encodes on one device take turns (the device is not
// shared between threads at once); without a device they run on the CPU reference pipeline,
// several at a time.
#include <node_api.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <algorithm>
#include <climits>
#include <string>
#include <utility>
#include <vector>

#include "../../../core/common/open_htj2k_version.hpp"
#include "../texture_pipeline.hpp"
#include "decoder.hpp"
#if defined(GPUTEX_GPU)
  #include "../gpu/gpu_device.hpp"
  #include "../gpu/gpu_fused.hpp"
#endif

namespace {

using gputex::PipelineOptions;
using gputex::TexFormat;
using gputex::TextureResult;

#define NAPI_OK(call)                                    \
  do {                                                   \
    if ((call) != napi_ok) return throw_last_error(env); \
  } while (0)

napi_value throw_last_error(napi_env env) {
  const napi_extended_error_info *info = nullptr;
  napi_get_last_error_info(env, &info);
  bool pending = false;
  napi_is_exception_pending(env, &pending);
  if (!pending)
    napi_throw_error(env, nullptr, info && info->error_message ? info->error_message : "Node-API error");
  return nullptr;
}

struct Encoder {
  PipelineOptions base;  // format, threads, mips
#if defined(GPUTEX_GPU)
  std::unique_ptr<gputex::gpu::Device> dev;
#endif
  std::string device_name;   // empty: the CPU pipeline
  std::string device_error;  // why no device was opened (backend "auto")
  std::mutex gpu_mutex;      // one encode at a time on the device
  std::atomic<int> pending{0};
  bool closed = false;
  std::atomic<bool> release_requested{false};  // releaseUnusedBuffers() during an encode
  std::atomic<double> unused_bytes{0};          // the device's kept buffers, after the last encode

  // With gpu_mutex held.
  void after_gpu_work() {
#if defined(GPUTEX_GPU)
    if (release_requested.exchange(false)) dev->release_unused_buffers();
    unused_bytes = static_cast<double>(dev->unused_buffer_bytes());
#endif
  }

  bool has_device() const {
#if defined(GPUTEX_GPU)
    return dev != nullptr;
#else
    return false;
#endif
  }
  void release_device() {
#if defined(GPUTEX_GPU)
    dev.reset();
#endif
  }
};

struct Job {
  Encoder *enc           = nullptr;
  napi_ref owner         = nullptr;  // keeps the Encoder's JS object alive while the job runs
  napi_async_work work   = nullptr;
  napi_deferred deferred = nullptr;
  std::vector<uint8_t> codestream;
  PipelineOptions opt;
  TextureResult result;
  bool on_gpu = false;
  double ms   = 0;
  std::string error;
};

std::string get_string(napi_env env, napi_value v) {
  size_t len = 0;
  napi_get_value_string_utf8(env, v, nullptr, 0, &len);
  std::string s(len, '\0');
  napi_get_value_string_utf8(env, v, &s[0], len + 1, &len);
  return s;
}

// Reads obj[name]; false when it is missing or undefined.
bool get_prop(napi_env env, napi_value obj, const char *name, napi_value *out) {
  napi_valuetype t;
  if (!obj || napi_typeof(env, obj, &t) != napi_ok || t != napi_object) return false;
  bool has = false;
  if (napi_has_named_property(env, obj, name, &has) != napi_ok || !has) return false;
  if (napi_get_named_property(env, obj, name, out) != napi_ok) return false;
  napi_typeof(env, *out, &t);
  return t != napi_undefined && t != napi_null;
}

bool get_uint(napi_env env, napi_value obj, const char *name, uint32_t *out, std::string &err) {
  napi_value v;
  if (!get_prop(env, obj, name, &v)) return true;
  double d;
  if (napi_get_value_double(env, v, &d) != napi_ok || !(d >= 0) || d > 4294967295.0
      || d != static_cast<uint32_t>(d)) {
    err = std::string(name) + " must be a non-negative integer";
    return false;
  }
  *out = static_cast<uint32_t>(d);
  return true;
}

bool get_bool(napi_env env, napi_value obj, const char *name, bool *out) {
  napi_value v;
  if (!get_prop(env, obj, name, &v)) return true;
  napi_coerce_to_bool(env, v, &v);
  return napi_get_value_bool(env, v, out) == napi_ok;
}

std::string format_id(TexFormat f) {
  switch (f) {
    case TexFormat::BC1:
      return "bc1";
    case TexFormat::ETC2:
      return "etc2";
    case TexFormat::BC3:
      return "bc3";
    default:
      return "etc2a";
  }
}

void finalize_encoder(napi_env, void *data, void *) { delete static_cast<Encoder *>(data); }

// new Encoder({ format, backend, threads, mips, bufferPoolMB })
napi_value encoder_new(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1], self;
  NAPI_OK(napi_get_cb_info(env, info, &argc, argv, &self, nullptr));
  napi_value opts   = argc > 0 ? argv[0] : nullptr;
  auto enc          = std::make_unique<Encoder>();
  enc->base.threads = 0;  // per codestream: HTJ2K one per physical core, Part 1 all hardware threads
  std::string err;
  napi_value v;
  if (get_prop(env, opts, "format", &v)) {
    const std::string f = get_string(env, v);
    if (f == "bc1")
      enc->base.format = TexFormat::BC1;
    else if (f == "etc2")
      enc->base.format = TexFormat::ETC2;
    else if (f == "bc3")
      enc->base.format = TexFormat::BC3;
    else if (f == "etc2a")
      enc->base.format = TexFormat::ETC2_RGBA;
    else
      err = "format must be 'bc1', 'etc2', 'bc3' or 'etc2a'";
  }
  if (err.empty()) get_uint(env, opts, "threads", &enc->base.threads, err);
  if (err.empty()) get_bool(env, opts, "mips", &enc->base.mips);
  if (err.empty()) get_bool(env, opts, "eacFast", &enc->base.enc.eac_fast);
  uint32_t pool_mb = UINT32_MAX;
  if (err.empty()) get_uint(env, opts, "bufferPoolMB", &pool_mb, err);
  std::string backend = "auto";
  if (err.empty() && get_prop(env, opts, "backend", &v)) backend = get_string(env, v);
  if (err.empty() && backend != "auto" && backend != "cpu" && backend != "vulkan" && backend != "webgpu")
    err = "backend must be 'auto', 'cpu', 'vulkan' or 'webgpu'";
  if (!err.empty()) {
    napi_throw_type_error(env, nullptr, err.c_str());
    return nullptr;
  }
  if (backend != "cpu") {
#if defined(GPUTEX_GPU)
    std::string derr;
    try {
      enc->dev = gputex::gpu::create_device(backend == "auto" ? std::string() : backend, derr);
    } catch (const std::exception &e) {
      derr = e.what();
    }
    if (enc->dev) {
      enc->device_name = enc->dev->name();
      if (pool_mb != UINT32_MAX) enc->dev->set_buffer_pool_limit(size_t{pool_mb} << 20);
    } else if (backend != "auto") {
      napi_throw_error(env, nullptr, ("no " + backend + " device: " + derr).c_str());
      return nullptr;
    } else {
      enc->device_error = derr;
    }
#else
    if (backend != "auto") {
      napi_throw_error(env, nullptr,
                       "built without a GPU backend (OPENHTJ2K_GPUTEX_VULKAN / OPENHTJ2K_GPUTEX_WEBGPU)");
      return nullptr;
    }
    enc->device_error = "built without a GPU backend";
#endif
  }
  NAPI_OK(napi_wrap(env, self, enc.get(), finalize_encoder, nullptr, nullptr));
  enc.release();
  return self;
}

Encoder *unwrap(napi_env env, napi_value self) {
  void *p = nullptr;
  napi_unwrap(env, self, &p);
  return static_cast<Encoder *>(p);
}

napi_value encoder_device(napi_env env, napi_callback_info info) {
  napi_value self, out;
  napi_get_cb_info(env, info, nullptr, nullptr, &self, nullptr);
  Encoder *enc = unwrap(env, self);
  if (!enc || enc->device_name.empty()) {
    napi_get_null(env, &out);
    return out;
  }
  napi_create_string_utf8(env, enc->device_name.c_str(), enc->device_name.size(), &out);
  return out;
}

napi_value encoder_device_error(napi_env env, napi_callback_info info) {
  napi_value self, out;
  napi_get_cb_info(env, info, nullptr, nullptr, &self, nullptr);
  Encoder *enc        = unwrap(env, self);
  const std::string s = enc ? enc->device_error : std::string();
  napi_create_string_utf8(env, s.c_str(), s.size(), &out);
  return out;
}

napi_value encoder_format(napi_env env, napi_callback_info info) {
  napi_value self, out;
  napi_get_cb_info(env, info, nullptr, nullptr, &self, nullptr);
  Encoder *enc        = unwrap(env, self);
  const std::string s = format_id(enc ? enc->base.format : TexFormat::BC1);
  napi_create_string_utf8(env, s.c_str(), s.size(), &out);
  return out;
}

void execute(napi_env, void *data) {
  Job *job      = static_cast<Job *>(data);
  const auto t0 = std::chrono::steady_clock::now();
  try {
#if defined(GPUTEX_GPU)
    if (job->enc->has_device()) {
      std::lock_guard<std::mutex> lock(job->enc->gpu_mutex);
      job->on_gpu = true;
      try {
        job->result = gputex::gpu::run_gpu_pipeline(job->codestream, job->opt, *job->enc->dev);
      } catch (...) {
        job->enc->after_gpu_work();
        throw;
      }
      job->enc->after_gpu_work();
    } else
#endif
    {
      job->result = gputex::run_pipeline(job->codestream, job->opt);
    }
  } catch (const std::exception &e) {
    job->error = e.what();
  } catch (...) {
    job->error = "unknown error";
  }
  job->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  job->codestream.clear();
  job->codestream.shrink_to_fit();
}

void set_num(napi_env env, napi_value obj, const char *name, double v) {
  napi_value n;
  napi_create_double(env, v, &n);
  napi_set_named_property(env, obj, name, n);
}

void complete(napi_env env, napi_status status, void *data) {
  std::unique_ptr<Job> job(static_cast<Job *>(data));
  Encoder *enc = job->enc;
  if (--enc->pending == 0 && enc->closed) enc->release_device();
  if (status == napi_cancelled && job->error.empty()) job->error = "cancelled";
  if (!job->error.empty()) {
    napi_value msg, err;
    napi_create_string_utf8(env, job->error.c_str(), job->error.size(), &msg);
    napi_create_error(env, nullptr, msg, &err);
    napi_reject_deferred(env, job->deferred, err);
  } else {
    const TextureResult &r = job->result;
    napi_value out, mips, str, b;
    napi_create_object(env, &out);
    set_num(env, out, "width", r.width);
    set_num(env, out, "height", r.height);
    const std::string f = format_id(job->opt.format);
    napi_create_string_utf8(env, f.c_str(), f.size(), &str);
    napi_set_named_property(env, out, "format", str);
    napi_get_boolean(env, job->on_gpu, &b);
    napi_set_named_property(env, out, "gpu", b);
    set_num(env, out, "ms", job->ms);
    napi_create_array_with_length(env, r.mips.size(), &mips);
    for (uint32_t k = 0; k < r.mips.size(); ++k) {
      napi_value m, buf;
      napi_create_object(env, &m);
      set_num(env, m, "width", r.mips[k].width);
      set_num(env, m, "height", r.mips[k].height);
      void *copy = nullptr;
      napi_create_buffer_copy(env, r.mips[k].blocks.size(), r.mips[k].blocks.data(), &copy, &buf);
      napi_set_named_property(env, m, "data", buf);
      napi_set_element(env, mips, k, m);
    }
    napi_set_named_property(env, out, "mips", mips);
    napi_resolve_deferred(env, job->deferred, out);
  }
  napi_delete_async_work(env, job->work);
  napi_delete_reference(env, job->owner);
}

// encoder.encode(codestream, { reduce }) -> Promise
napi_value encoder_encode(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2], self;
  NAPI_OK(napi_get_cb_info(env, info, &argc, argv, &self, nullptr));
  Encoder *enc = unwrap(env, self);
  napi_value promise;
  auto job = std::make_unique<Job>();
  NAPI_OK(napi_create_promise(env, &job->deferred, &promise));
  auto reject = [&](const std::string &m) {
    napi_value msg, err;
    napi_create_string_utf8(env, m.c_str(), m.size(), &msg);
    napi_create_type_error(env, nullptr, msg, &err);
    napi_reject_deferred(env, job->deferred, err);
    return promise;
  };
  if (!enc) return reject("not an Encoder");
  if (enc->closed) return reject("the encoder is closed");
  bool is_typed = false, is_buf = false;
  if (argc > 0) {
    napi_is_typedarray(env, argv[0], &is_typed);
    napi_is_buffer(env, argv[0], &is_buf);
  }
  if (!is_typed && !is_buf) return reject("codestream must be a Buffer or Uint8Array");
  void *data   = nullptr;
  size_t bytes = 0;
  if (is_typed) {
    napi_typedarray_type t;
    size_t len;
    napi_value ab;
    size_t off;
    napi_get_typedarray_info(env, argv[0], &t, &len, &data, &ab, &off);
    if (t != napi_uint8_array) return reject("codestream must be a Buffer or Uint8Array");
    bytes = len;
  } else {
    napi_get_buffer_info(env, argv[0], &data, &bytes);
  }
  job->codestream.assign(static_cast<uint8_t *>(data), static_cast<uint8_t *>(data) + bytes);
  job->opt                = enc->base;
  job->opt.upload_texture = false;  // the caller uploads the blocks to its own API
  uint32_t reduce         = 0;
  std::string err;
  if (argc > 1 && !get_uint(env, argv[1], "reduce", &reduce, err)) return reject(err);
  if (reduce > 32) return reject("reduce must be 32 or less");
  job->opt.reduce = static_cast<uint8_t>(reduce);
  job->enc        = enc;
  NAPI_OK(napi_create_reference(env, self, 1, &job->owner));
  napi_value name;
  napi_create_string_utf8(env, "gputex.encode", NAPI_AUTO_LENGTH, &name);
  NAPI_OK(napi_create_async_work(env, nullptr, name, execute, complete, job.get(), &job->work));
  ++enc->pending;
  if (napi_queue_async_work(env, job->work) != napi_ok) {
    --enc->pending;
    napi_delete_async_work(env, job->work);
    napi_delete_reference(env, job->owner);
    return reject("could not queue the encode");
  }
  job.release();
  return promise;
}

// encoder.close(): no more encodes; the device is released once the running ones finish.
napi_value encoder_close(napi_env env, napi_callback_info info) {
  napi_value self;
  napi_get_cb_info(env, info, nullptr, nullptr, &self, nullptr);
  if (Encoder *enc = unwrap(env, self)) {
    enc->closed = true;
    if (enc->pending == 0) enc->release_device();
  }
  return nullptr;
}

// releaseUnusedBuffers(): frees the device's kept buffers now if no encode is running
// (true), else as soon as the running one finishes (false).
napi_value encoder_release_unused_buffers(napi_env env, napi_callback_info info) {
  napi_value self, out;
  napi_get_cb_info(env, info, nullptr, nullptr, &self, nullptr);
  bool now = true;
  Encoder *enc = unwrap(env, self);
#if defined(GPUTEX_GPU)
  if (enc != nullptr && enc->has_device()) {
    std::unique_lock<std::mutex> lock(enc->gpu_mutex, std::try_to_lock);
    if (lock.owns_lock()) {
      enc->dev->release_unused_buffers();
      enc->unused_bytes = static_cast<double>(enc->dev->unused_buffer_bytes());
    } else {
      enc->release_requested = true;
      now = false;
    }
  }
#else
  (void)enc;
#endif
  napi_get_boolean(env, now, &out);
  return out;
}

napi_value encoder_unused_buffer_bytes(napi_env env, napi_callback_info info) {
  napi_value self, out;
  napi_get_cb_info(env, info, nullptr, nullptr, &self, nullptr);
  Encoder *enc = unwrap(env, self);
  napi_create_double(env, enc != nullptr ? enc->unused_bytes.load() : 0.0, &out);
  return out;
}

// ---------------------------------------------------------------- decode()

struct DecodeJob {
  napi_async_work work   = nullptr;
  napi_deferred deferred = nullptr;
  std::vector<uint8_t> codestream;
  uint8_t reduce   = 0;
  uint32_t threads = 1;
  uint32_t width = 0, height = 0, components = 0, depth = 0;
  bool truncated = false;
  std::vector<uint8_t> pixels;
  double ms = 0;
  std::string error;
};

// The library's decode, as 8-bit samples interleaved per pixel (component 0 first), each
// component scaled to 0-255 from its bit depth (signed components shifted to unsigned
// first). A subsampled component is sampled at the nearest of its positions, so the
// output has component 0's size.
void decode_execute(napi_env, void *data) {
  DecodeJob *job = static_cast<DecodeJob *>(data);
  const auto t0  = std::chrono::steady_clock::now();
  std::vector<int32_t *> buf;
  try {
    open_htj2k::openhtj2k_decoder dec(job->codestream.data(), job->codestream.size(), job->reduce,
                                      job->threads);
    dec.parse();
    const uint8_t levels = dec.get_minumum_DWT_levels();
    if (job->reduce > levels)
      throw std::runtime_error("reduce " + std::to_string(job->reduce) + " is more than the "
                               + std::to_string(levels) + " decomposition levels");
    std::vector<uint32_t> W, H;
    std::vector<uint8_t> D;
    std::vector<bool> S;
    dec.invoke_line_based(buf, W, H, D, S);
    job->truncated  = dec.is_truncated();
    const size_t nc = buf.size();
    if (nc == 0 || W.empty() || W[0] == 0 || H[0] == 0) throw std::runtime_error("no image");
    const uint32_t w = W[0], h = H[0];
    job->width      = w;
    job->height     = h;
    job->components = static_cast<uint32_t>(nc);
    job->depth      = D[0];
    job->pixels.resize(static_cast<size_t>(w) * h * nc);
    for (size_t c = 0; c < nc; ++c) {
      const uint32_t wc = W[c], hc = H[c];
      const int32_t offset = S[c] ? (1 << (D[c] - 1)) : 0;
      const int32_t maxv   = D[c] >= 31 ? INT32_MAX : (1 << D[c]) - 1;
      for (uint32_t y = 0; y < h; ++y) {
        const uint32_t yc = std::min(hc - 1, static_cast<uint32_t>(static_cast<uint64_t>(y) * hc / h));
        for (uint32_t x = 0; x < w; ++x) {
          const uint32_t xc = std::min(wc - 1, static_cast<uint32_t>(static_cast<uint64_t>(x) * wc / w));
          int64_t v         = static_cast<int64_t>(buf[c][static_cast<size_t>(yc) * wc + xc]) + offset;
          if (D[c] != 8) v = (v * 255 + maxv / 2) / maxv;
          job->pixels[(static_cast<size_t>(y) * w + x) * nc + c] =
              static_cast<uint8_t>(std::min<int64_t>(255, std::max<int64_t>(0, v)));
        }
      }
    }
  } catch (const std::exception &e) {
    job->error = e.what();
  } catch (...) {
    job->error = "unknown error";
  }
  for (int32_t *p : buf) delete[] p;
  job->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  job->codestream.clear();
  job->codestream.shrink_to_fit();
}

void decode_complete(napi_env env, napi_status status, void *data) {
  std::unique_ptr<DecodeJob> job(static_cast<DecodeJob *>(data));
  if (status == napi_cancelled && job->error.empty()) job->error = "cancelled";
  if (!job->error.empty()) {
    napi_value msg, err;
    napi_create_string_utf8(env, job->error.c_str(), job->error.size(), &msg);
    napi_create_error(env, nullptr, msg, &err);
    napi_reject_deferred(env, job->deferred, err);
  } else {
    napi_value out, buf, b;
    napi_create_object(env, &out);
    set_num(env, out, "width", job->width);
    set_num(env, out, "height", job->height);
    set_num(env, out, "components", job->components);
    set_num(env, out, "depth", job->depth);
    napi_get_boolean(env, job->truncated, &b);
    napi_set_named_property(env, out, "truncated", b);
    set_num(env, out, "ms", job->ms);
    void *copy = nullptr;
    napi_create_buffer_copy(env, job->pixels.size(), job->pixels.data(), &copy, &buf);
    napi_set_named_property(env, out, "data", buf);
    napi_resolve_deferred(env, job->deferred, out);
  }
  napi_delete_async_work(env, job->work);
}

// decode(codestream, { reduce, threads }) -> Promise
napi_value decode(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  NAPI_OK(napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr));
  napi_value promise;
  auto job = std::make_unique<DecodeJob>();
  NAPI_OK(napi_create_promise(env, &job->deferred, &promise));
  auto reject = [&](const std::string &m) {
    napi_value msg, err;
    napi_create_string_utf8(env, m.c_str(), m.size(), &msg);
    napi_create_type_error(env, nullptr, msg, &err);
    napi_reject_deferred(env, job->deferred, err);
    return promise;
  };
  bool is_typed = false, is_buf = false;
  if (argc > 0) {
    napi_is_typedarray(env, argv[0], &is_typed);
    napi_is_buffer(env, argv[0], &is_buf);
  }
  if (!is_typed && !is_buf) return reject("codestream must be a Buffer or Uint8Array");
  void *data   = nullptr;
  size_t bytes = 0;
  if (is_typed) {
    napi_typedarray_type t;
    size_t len, off;
    napi_value ab;
    napi_get_typedarray_info(env, argv[0], &t, &len, &data, &ab, &off);
    if (t != napi_uint8_array) return reject("codestream must be a Buffer or Uint8Array");
    bytes = len;
  } else {
    napi_get_buffer_info(env, argv[0], &data, &bytes);
  }
  job->codestream.assign(static_cast<uint8_t *>(data), static_cast<uint8_t *>(data) + bytes);
  uint32_t reduce = 0, threads = 1;
  std::string err;
  if (argc > 1 && !get_uint(env, argv[1], "reduce", &reduce, err)) return reject(err);
  if (argc > 1 && !get_uint(env, argv[1], "threads", &threads, err)) return reject(err);
  if (reduce > 32) return reject("reduce must be 32 or less");
  job->reduce  = static_cast<uint8_t>(reduce);
  job->threads = threads;
  napi_value name;
  napi_create_string_utf8(env, "gputex.decode", NAPI_AUTO_LENGTH, &name);
  NAPI_OK(
      napi_create_async_work(env, nullptr, name, decode_execute, decode_complete, job.get(), &job->work));
  if (napi_queue_async_work(env, job->work) != napi_ok) {
    napi_delete_async_work(env, job->work);
    return reject("could not queue the decode");
  }
  job.release();
  return promise;
}

// info() -> { version, backends }
napi_value info(napi_env env, napi_callback_info) {
  napi_value out, ver, list;
  napi_create_object(env, &out);
#define GPUTEX_STR2(x) #x
#define GPUTEX_STR(x) GPUTEX_STR2(x)
  napi_create_string_utf8(env,
                          GPUTEX_STR(OPENHTJ2K_VERSION_MAJOR) "." GPUTEX_STR(
                              OPENHTJ2K_VERSION_MINOR) "." GPUTEX_STR(OPENHTJ2K_VERSION_PATCH),
                          NAPI_AUTO_LENGTH, &ver);
  napi_set_named_property(env, out, "version", ver);
  std::vector<std::string> backends;
#if defined(GPUTEX_GPU)
  backends = gputex::gpu::device_backends();
#endif
  napi_create_array_with_length(env, backends.size(), &list);
  for (uint32_t i = 0; i < backends.size(); ++i) {
    napi_value s;
    napi_create_string_utf8(env, backends[i].c_str(), backends[i].size(), &s);
    napi_set_element(env, list, i, s);
  }
  napi_set_named_property(env, out, "backends", list);
  return out;
}

napi_value init(napi_env env, napi_value exports) {
  napi_property_descriptor props[] = {
      {"encode", nullptr, encoder_encode, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"close", nullptr, encoder_close, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"releaseUnusedBuffers", nullptr, encoder_release_unused_buffers, nullptr, nullptr, nullptr, napi_default,
       nullptr},
      {"unusedBufferBytes", nullptr, nullptr, encoder_unused_buffer_bytes, nullptr, nullptr, napi_default,
       nullptr},
      {"device", nullptr, nullptr, encoder_device, nullptr, nullptr, napi_default, nullptr},
      {"deviceError", nullptr, nullptr, encoder_device_error, nullptr, nullptr, napi_default, nullptr},
      {"format", nullptr, nullptr, encoder_format, nullptr, nullptr, napi_default, nullptr},
  };
  napi_value cls, fn;
  if (napi_define_class(env, "Encoder", NAPI_AUTO_LENGTH, encoder_new, nullptr,
                        sizeof props / sizeof props[0], props, &cls)
      != napi_ok)
    return nullptr;
  napi_set_named_property(env, exports, "Encoder", cls);
  napi_create_function(env, "info", NAPI_AUTO_LENGTH, info, nullptr, &fn);
  napi_set_named_property(env, exports, "info", fn);
  napi_create_function(env, "decode", NAPI_AUTO_LENGTH, decode, nullptr, &fn);
  napi_set_named_property(env, exports, "decode", fn);
  return exports;
}

}  // namespace

NAPI_MODULE(NODE_GYP_MODULE_NAME, init)
