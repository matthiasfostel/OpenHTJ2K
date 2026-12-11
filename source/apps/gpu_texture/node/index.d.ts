/**
 * Block-compressed texture format. Opaque, 8-byte blocks: BC1 (desktop GPUs, S3TC) or ETC2
 * RGB8 (mobile, GLES 3). With alpha, 16-byte blocks (an alpha block, then the colour block):
 * BC3 (DXT5) or 'etc2a', ETC2 RGBA8 with EAC alpha. The alpha comes from the codestream's
 * alpha component (the 4th of RGBA, the 2nd of grey + alpha); without one it is 255.
 */
export type TextureFormat = 'bc1' | 'etc2' | 'bc3' | 'etc2a';

export interface EncoderOptions {
  /** Default 'bc1'. */
  format?: TextureFormat;
  /**
   * 'auto' (default): the first GPU backend built in, else the CPU reference pipeline.
   * 'vulkan' / 'webgpu': that backend, or the constructor throws. 'cpu': no GPU.
   */
  backend?: 'auto' | 'cpu' | 'vulkan' | 'webgpu';
  /**
   * Threads for the library's code-block decoding, per encode. Default 0: chosen per file.
   * HTJ2K: one per physical CPU core (on an 8-core, 16-thread CPU, 8 were faster than 16
   * and twice as fast as 1). Part 1: every hardware thread (its block decoding is heavier:
   * 16 threads 22.4 ms against 8 threads 29.5 ms). With fewer than 4, HT code-blocks are
   * decoded on the GPU instead.
   */
  threads?: number;
  /** Mips 1 and smaller. Default true. */
  mips?: boolean;
  /**
   * 'etc2a' only: a faster EAC alpha search (one multiplier and base per table), about
   * 2.5 times faster on the CPU for 0.4-1 dB less alpha PSNR. Default false.
   */
  eacFast?: boolean;
  /**
   * The GPU device keeps the buffers of finished encodes for the next ones (no allocation
   * per image), up to this many MB (default 512, or $GPUTEX_BUFFER_POOL_MB); past it the
   * oldest are freed. 0: keep none.
   */
  bufferPoolMB?: number;
}

export interface EncodeOptions {
  /** Resolution levels to drop first (each halves the size). Default 0. */
  reduce?: number;
}

export interface MipLevel {
  width: number;
  height: number;
  /** 8 bytes (bc1, etc2) or 16 bytes (bc3, etc2a) per 4x4 block, row-major (ceil(width / 4) x ceil(height / 4) blocks). */
  data: Buffer;
}

export interface EncodedTexture {
  width: number;
  height: number;
  format: TextureFormat;
  /** Mip 0 first. */
  mips: MipLevel[];
  /** Encoded on the GPU. */
  gpu: boolean;
  /** Time on the worker thread, including the wait for the device. */
  ms: number;
}

export class Encoder {
  constructor(options?: EncoderOptions);
  /** The GPU device in use, or null for the CPU pipeline. */
  readonly device: string | null;
  /** With backend 'auto' and no device: why. */
  readonly deviceError: string;
  readonly format: TextureFormat;
  /**
   * Encodes on the libuv thread pool. Encodes take turns on the GPU device; on the CPU
   * several run at once (UV_THREADPOOL_SIZE). Supported input: 1 or 3 components (a
   * 4th, alpha, is used by the alpha formats), not subsampled, at least 2 decomposition levels after
   * `reduce`, tiles starting on multiples of 8 pixels.
   */
  encode(codestream: Uint8Array, options?: EncodeOptions): Promise<EncodedTexture>;
  /** No more encodes; the device is released once the running ones finish. */
  close(): void;
  /**
   * Frees the buffers the GPU device keeps between encodes (see bufferPoolMB), e.g. before
   * other GPU work needs the memory. Returns true if they were freed now, false if an
   * encode was running: then once it finishes. Later encodes allocate again.
   */
  releaseUnusedBuffers(): boolean;
  /** Bytes of GPU memory in kept buffers, as of the last encode or release (0 on the CPU). */
  readonly unusedBufferBytes: number;
}

export function info(): { version: string; backends: string[] };

export interface DecodeOptions {
  /** Resolution levels to drop (each halves the size), at most the codestream's decomposition levels. Default 0. */
  reduce?: number;
  /** Threads for the library's decode: 1 (default) on the libuv worker only, 0 one per hardware thread. */
  threads?: number;
}

export interface DecodedImage {
  width: number;
  height: number;
  /** Components per pixel, as in the codestream. */
  components: number;
  /** Bit depth of component 0 in the codestream (the output is always 8-bit). */
  depth: number;
  /** The codestream lacked data (cut short): what there was is decoded. */
  truncated: boolean;
  /**
   * width x height pixels, top row first, `components` bytes each (component 0 first),
   * scaled to 0-255 from each component's bit depth; signed components are shifted to
   * unsigned. Subsampled components are sampled at the nearest position.
   */
  data: Buffer;
  /** Time on the worker thread. */
  ms: number;
}

/**
 * The library's own decode to 8-bit pixels on the libuv thread pool, for images used as
 * data (height maps, sculpt maps) rather than as textures. Any component count, Part 1 or
 * HTJ2K; lossless codestreams decode exactly.
 */
export function decode(codestream: Uint8Array, options?: DecodeOptions): Promise<DecodedImage>;
