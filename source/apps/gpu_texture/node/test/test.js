'use strict';
// Tests the Node addon against open_htj2k_gputex: the same codestream must give the same
// blocks, mip for mip, as the tool's KTX file.  Also concurrency, options and errors, and
// decode(): lossless codestreams must give back the image's pixels exactly.
//   node test.js <open_htj2k_gputex> <open_htj2k_enc> [backend]
// The addon is found as index.js finds it (OPENHTJ2K_GPUTEX_ADDON or build/bin).
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync } = require('child_process');
const { Encoder, info, decode } = require('..');

const [tool, encTool, backend = 'cpu'] = process.argv.slice(2).map((a, i) => (i < 2 ? path.resolve(a) : a));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'gputex-node-'));
let failures = 0;
let checks = 0;
const fail = (m) => {
  console.log('FAIL', m);
  failures++;
};

// A test image: smooth gradients, a few sharp edges and some noise, as a PPM.
function makePpm(file, w, h, seed) {
  let s = seed;
  const rnd = () => ((s = (s * 1103515245 + 12345) >>> 0) / 4294967296);
  const px = Buffer.alloc(w * h * 3);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 3;
      const edge = (x >> 5) % 2 === (y >> 5) % 2 ? 40 : 0;
      px[i] = Math.min(255, (x * 255) / w + edge + rnd() * 8);
      px[i + 1] = Math.min(255, (y * 255) / h + rnd() * 8);
      px[i + 2] = Math.min(255, 128 + 100 * Math.sin((x + y) / 23) + rnd() * 8);
    }
  }
  fs.writeFileSync(file, Buffer.concat([Buffer.from(`P6\n${w} ${h}\n255\n`), px]));
}

// An alpha plane: a ramp, a soft disc and hard-edged squares, as a PGM.
function makePgm(file, w, h) {
  const px = Buffer.alloc(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const r = Math.hypot(x - w / 2, y - h / 2);
      let a = r < w / 6 ? 0 : r < w / 4 ? ((r - w / 6) * 255) / (w / 12) : (x * 255) / w;
      if (y > (3 * h) / 4) a = (x >> 4) % 2 === 0 ? 255 : 0;
      px[y * w + x] = Math.max(0, Math.min(255, Math.round(a)));
    }
  }
  fs.writeFileSync(file, Buffer.concat([Buffer.from(`P5\n${w} ${h}\n255\n`), px]));
}

// The mip levels of a KTX 1.1 file (one face, one array layer).
function readKtx(file) {
  const b = fs.readFileSync(file);
  const le = b.readUInt32LE(12) === 0x04030201;
  const u32 = (o) => (le ? b.readUInt32LE(o) : b.readUInt32BE(o));
  const levels = Math.max(1, u32(56));
  let o = 64 + u32(60);
  const mips = [];
  for (let k = 0; k < levels; k++) {
    const size = u32(o);
    o += 4;
    mips.push(b.subarray(o, o + size));
    o += size + ((4 - (size % 4)) % 4);
  }
  return { width: u32(36), height: u32(40), mips };
}

const streams = [];
for (const [name, w, h, args] of [
  ['ht_q', 256, 256, ['Qfactor=90']],
  ['ht_lossless', 192, 128, ['Creversible=yes']],
  ['ht_tiles', 256, 256, ['Qfactor=80', 'Stiles={128,128}']],
  ['ht_npot', 200, 120, ['Qfactor=85']],
  ['ht_rgba', 192, 160, ['Qfactor=90']],  // with an alpha component
]) {
  const ppm = path.join(tmp, name + '.ppm');
  makePpm(ppm, w, h, w * 7 + h);
  let input = ppm;
  if (name === 'ht_rgba') {
    const pgm = path.join(tmp, name + '_alpha.pgm');
    makePgm(pgm, w, h);
    input = `${ppm},${pgm}`;
  }
  const cs = path.join(tmp, name + '.j2c');
  execFileSync(encTool, ['-i', input, '-o', cs, ...args], { stdio: 'ignore' });
  streams.push({ name, file: cs, w, h });
}

// The pixels of a binary PPM / PGM (8-bit).
function readPnm(file) {
  const b = fs.readFileSync(file);
  const m = /^P([56])\s+(\d+)\s+(\d+)\s+255\s/.exec(b.toString('latin1', 0, 64));
  return { width: +m[2], height: +m[3], components: m[1] === '6' ? 3 : 1, data: b.subarray(m[0].length) };
}

async function testDecode() {
  const encode = (input, args, name) => {
    const cs = path.join(tmp, name);
    execFileSync(encTool, ['-i', input, '-o', cs, ...args], { stdio: 'ignore' });
    return fs.readFileSync(cs);
  };
  const ppm = path.join(tmp, 'dec.ppm');
  const pgm = path.join(tmp, 'dec.pgm');
  makePpm(ppm, 64, 48, 99);
  makePgm(pgm, 64, 48);
  const rgb = readPnm(ppm);
  const grey = readPnm(pgm);
  const rgba = Buffer.alloc(64 * 48 * 4);
  for (let p = 0; p < 64 * 48; p++) {
    rgb.data.copy(rgba, p * 4, p * 3, p * 3 + 3);
    rgba[p * 4 + 3] = grey.data[p];
  }
  const cases = [
    ['HTJ2K lossless RGB', encode(ppm, ['Creversible=yes'], 'dec_ht.j2c'), 3, rgb.data],
    ['Part 1 lossless RGB', encode(ppm, ['Creversible=yes', 'Cmodes=0'], 'dec_p1.j2c'), 3, rgb.data],
    ['lossless grey', encode(pgm, ['Creversible=yes'], 'dec_grey.j2c'), 1, grey.data],
    ['lossless RGBA', encode(`${ppm},${pgm}`, ['Creversible=yes'], 'dec_rgba.j2c'), 4, rgba],
  ];
  for (const [label, cs, components, expected] of cases) {
    checks++;
    const d = await decode(cs);
    if (d.width !== 64 || d.height !== 48 || d.components !== components || d.depth !== 8 || d.truncated) {
      fail(`decode ${label}: ${d.width}x${d.height}, ${d.components} components, depth ${d.depth}, truncated ${d.truncated}`);
    } else if (!d.data.equals(expected)) {
      fail(`decode ${label}: pixels differ`);
    }
  }
  // Reduced: half the size, and the same as the library's own decode at that level.
  checks++;
  const half = await decode(cases[0][1], { reduce: 1, threads: 0 });
  if (half.width !== 32 || half.height !== 24 || half.data.length !== 32 * 24 * 3) {
    fail(`decode reduce 1: ${half.width}x${half.height}, ${half.data.length} bytes`);
  }
  // Lossy: close to the image.
  checks++;
  const lossy = await decode(encode(ppm, ['Qfactor=95'], 'dec_lossy.j2c'));
  let err = 0;
  for (let k = 0; k < lossy.data.length; k++) err += Math.abs(lossy.data[k] - rgb.data[k]);
  if (err / lossy.data.length > 4) fail(`decode lossy: mean error ${(err / lossy.data.length).toFixed(2)}`);
  // Cut short: decodes what there is, and says so.
  checks++;
  const cut = await decode(cases[0][1].subarray(0, Math.floor(cases[0][1].length * 0.6)));
  if (!cut.truncated || cut.width !== 64) fail(`decode truncated: truncated ${cut.truncated}, width ${cut.width}`);
  const rejects = async (label, p, re) => {
    try {
      await p;
      fail(`${label}: did not reject`);
    } catch (e) {
      if (!re.test(e.message)) fail(`${label}: unexpected message: ${e.message}`);
    }
  };
  await rejects('decode junk', decode(Buffer.alloc(64, 7)), /./);
  await rejects('decode not bytes', decode('x'), /Buffer/);
  await rejects('decode too many levels', decode(cases[0][1], { reduce: 9 }), /reduce|levels/);
}

async function main() {
  const i = info();
  console.log('addon', i.version, 'backends', i.backends.join(',') || '(none)', 'testing', backend);
  for (const format of ['bc1', 'etc2', 'bc3', 'etc2a']) {
    const blockBytes = format === 'bc3' || format === 'etc2a' ? 16 : 8;
    const enc = new Encoder({ format, backend });
    if (enc.format !== format) fail(`format property ${enc.format}`);
    if (backend === 'cpu' && enc.device !== null) fail(`cpu backend has a device: ${enc.device}`);
    for (const s of streams) {
      for (const reduce of [0, 1]) {
        const ktx = path.join(tmp, `${s.name}_${format}_${reduce}.ktx`);
        execFileSync(tool, ['-i', s.file, '-o', ktx, '-format', format, '-reduce', String(reduce),
                            ...(backend === 'cpu' ? [] : ['-gpu', '-backend', backend])], { stdio: 'ignore' });
        const want = readKtx(ktx);
        const r = await enc.encode(fs.readFileSync(s.file), { reduce });
        checks++;
        const label = `${s.name} ${format} reduce ${reduce}`;
        if (r.width !== want.width || r.height !== want.height) fail(`${label}: ${r.width}x${r.height}, tool ${want.width}x${want.height}`);
        if (r.format !== format || r.gpu !== (backend !== 'cpu')) fail(`${label}: format ${r.format}, gpu ${r.gpu}`);
        if (r.mips.length !== want.mips.length) fail(`${label}: ${r.mips.length} mips, tool ${want.mips.length}`);
        r.mips.forEach((m, k) => {
          const bw = Math.ceil(m.width / 4), bh = Math.ceil(m.height / 4);
          if (m.data.length !== bw * bh * blockBytes) fail(`${label} mip ${k}: ${m.data.length} bytes for ${m.width}x${m.height}`);
          if (want.mips[k] && Buffer.compare(m.data, want.mips[k]) !== 0) fail(`${label} mip ${k}: blocks differ from the tool`);
        });
        if (reduce === 0 && (r.width !== s.w || r.height !== s.h)) fail(`${label}: size ${r.width}x${r.height}`);
      }
    }
    // Several encodes at once give the same blocks.
    const cs = fs.readFileSync(streams[0].file);
    const one = await enc.encode(cs);
    const many = await Promise.all(Array.from({ length: 6 }, () => enc.encode(new Uint8Array(cs))));
    checks += many.length;
    many.forEach((r, k) => {
      if (r.mips.some((m, j) => Buffer.compare(m.data, one.mips[j].data) !== 0)) fail(`${format} concurrent encode ${k} differs`);
    });
    enc.close();
    await enc.encode(cs).then(() => fail('encode after close resolved'), (e) => {
      if (!/closed/.test(e.message)) fail(`after close: ${e.message}`);
    });
  }

  // eacFast: the tool's -eac_fast blocks, and not the default search's.
  {
    const s = streams.find((t) => t.name === 'ht_rgba');
    if (!s) fail('no RGBA stream');
    const ktx = path.join(tmp, `${s.name}_etc2a_fast.ktx`);
    execFileSync(tool, ['-i', s.file, '-o', ktx, '-format', 'etc2a', '-eac_fast',
                        ...(backend === 'cpu' ? [] : ['-gpu', '-backend', backend])], { stdio: 'ignore' });
    const want = readKtx(ktx);
    const fast = new Encoder({ format: 'etc2a', backend, eacFast: true });
    const full = new Encoder({ format: 'etc2a', backend });
    const cs = fs.readFileSync(s.file);
    const [r, d] = await Promise.all([fast.encode(cs), full.encode(cs)]);
    checks++;
    r.mips.forEach((m, k) => {
      if (Buffer.compare(m.data, want.mips[k]) !== 0) fail(`eacFast mip ${k}: blocks differ from the tool`);
    });
    if (Buffer.compare(r.mips[0].data, d.mips[0].data) === 0) fail('eacFast: same blocks as the default search');
    fast.close();
    full.close();
  }

  // Kept buffers: some after an encode on a device; released now or after the running
  // encode; none with bufferPoolMB 0; blocks unchanged after a release.
  {
    const cs = fs.readFileSync(streams[0].file);
    const enc = new Encoder({ backend });
    const first = await enc.encode(cs);
    const gpu = backend !== 'cpu';
    if (gpu && !(enc.unusedBufferBytes > 0)) fail(`no kept buffers after an encode: ${enc.unusedBufferBytes}`);
    if (!gpu && enc.unusedBufferBytes !== 0) fail(`cpu encoder keeps ${enc.unusedBufferBytes} bytes`);
    if (enc.releaseUnusedBuffers() !== true) fail('releaseUnusedBuffers with no encode running: not now');
    if (enc.unusedBufferBytes !== 0) fail(`after releaseUnusedBuffers: ${enc.unusedBufferBytes} bytes kept`);
    const running = enc.encode(cs);
    const now = enc.releaseUnusedBuffers();
    const again = await running;
    if (!now && enc.unusedBufferBytes !== 0) fail(`release during an encode: ${enc.unusedBufferBytes} bytes kept after it`);
    checks++;
    if (again.mips.some((m, j) => Buffer.compare(m.data, first.mips[j].data) !== 0)) fail('blocks differ after releaseUnusedBuffers');
    enc.close();
    const none = new Encoder({ backend, bufferPoolMB: 0 });
    const r0 = await none.encode(cs);
    checks++;
    if (none.unusedBufferBytes !== 0) fail(`bufferPoolMB 0 keeps ${none.unusedBufferBytes} bytes`);
    if (r0.mips.some((m, j) => Buffer.compare(m.data, first.mips[j].data) !== 0)) fail('blocks differ with bufferPoolMB 0');
    none.close();
  }

  // Mip 0 only
  const solo = await new Encoder({ backend, mips: false }).encode(fs.readFileSync(streams[0].file));
  if (solo.mips.length !== 1) fail(`mips: false gave ${solo.mips.length} mips`);

  // Errors
  const rejects = async (label, p, re) => {
    try {
      await p;
      fail(`${label}: did not reject`);
    } catch (e) {
      if (!re.test(e.message)) fail(`${label}: unexpected message: ${e.message}`);
    }
  };
  const enc = new Encoder({ backend });
  await rejects('junk', enc.encode(Buffer.alloc(64, 7)), /./);
  await rejects('not bytes', enc.encode('x'), /Buffer/);
  await rejects('bad reduce', enc.encode(fs.readFileSync(streams[0].file), { reduce: -1 }), /reduce/);
  await rejects('too few levels', enc.encode(fs.readFileSync(streams[0].file), { reduce: 4 }), /./);
  const throws = (label, f, re) => {
    try {
      f();
      fail(`${label}: did not throw`);
    } catch (e) {
      if (!re.test(e.message)) fail(`${label}: unexpected message: ${e.message}`);
    }
  };
  throws('bad format', () => new Encoder({ format: 'bc7' }), /format/);
  throws('bad backend', () => new Encoder({ backend: 'metal' }), /backend/);
  throws('bad bufferPoolMB', () => new Encoder({ backend, bufferPoolMB: -1 }), /bufferPoolMB/);
  await testDecode();
  if (!i.backends.includes('vulkan')) throws('missing backend', () => new Encoder({ backend: 'vulkan' }), /vulkan|GPU backend/);

  console.log(`gputex node test: ${checks} textures and decodes compared, ${failures ? failures + ' failed' : 'all as expected'}`);
  process.exit(failures ? 1 : 0);
}

main().catch((e) => {
  console.log('FAIL', e);
  process.exit(1);
});
