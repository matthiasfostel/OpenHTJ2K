// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).
//
// The number of decoding threads to use when the caller leaves it to us (threads = 0).
#pragma once

#include <cstdint>

namespace gputex {

// Physical CPU cores this process may run on (Linux: the CPU topology of its affinity mask;
// macOS: hw.physicalcpu; Windows: the processor cores), or 0 where that cannot be read.
uint32_t physical_cores();

// Hardware threads this process may run on (Linux: its affinity mask), at least 1.
uint32_t hardware_threads();

// The default number of decoding threads for an HTJ2K codestream (ht) or a Part 1 one.
// HTJ2K: one per physical core.  On the RX 7800 XT test machine (8 cores, 16 hardware
// threads) 6-12 threads were best for the GPU pipeline on the HT mosaic and 16 slower (the
// thread that hands each strip to the GPU then competes with the decoders).  Where the cores
// cannot be counted: half the hardware threads (assuming two per core), at least 1.
// Part 1: every hardware thread.  Its block decoding is several times heavier and the GPU
// waits for it: the Part 1 mosaic took 22.4 ms with 16 threads against 29.5 ms with 8.
uint32_t default_threads(bool ht = true);

// threads, or default_threads(ht) for 0.
inline uint32_t resolve_threads(uint32_t threads, bool ht = true) {
  return threads != 0 ? threads : default_threads(ht);
}

}  // namespace gputex
