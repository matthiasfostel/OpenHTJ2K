'use strict';
// open_htj2k_gputex for Node.js: JPEG 2000 / HTJ2K codestream -> BC1 or ETC2 blocks with
// mips, on the GPU (Vulkan or WebGPU, when built in) or the CPU reference pipeline.
// See index.d.ts.
const path = require('path');

function loadAddon() {
  const candidates = [
    process.env.OPENHTJ2K_GPUTEX_ADDON,
    path.join(__dirname, 'open_htj2k_gputex_node.node'),
    path.join(__dirname, '..', '..', '..', '..', 'build', 'bin', 'open_htj2k_gputex_node.node'),
  ].filter(Boolean);
  let last;
  for (const p of candidates) {
    try {
      return require(p);
    } catch (e) {
      last = e;
    }
  }
  throw new Error('open_htj2k_gputex_node.node not found: build with -DOPENHTJ2K_GPUTEX_NODE=ON (' +
                  (last && last.message) + ')');
}

const addon = loadAddon();
module.exports = {
  Encoder: addon.Encoder,
  info: () => addon.info(),
  decode: (codestream, options) => addon.decode(codestream, options),
};
