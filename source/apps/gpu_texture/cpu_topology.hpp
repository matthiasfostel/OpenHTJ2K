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

// The default number of decoding threads: one per physical core.  On the RX 7800 XT test
// machine (8 cores, 16 hardware threads) 6-12 threads were best for the GPU pipeline and 16
// slower (the thread that hands each strip to the GPU then competes with the decoders).
// Where the cores cannot be counted: half the hardware threads (assuming two per core), at
// least 1.
uint32_t default_threads();

// threads, or default_threads() for 0.
inline uint32_t resolve_threads(uint32_t threads) { return threads != 0 ? threads : default_threads(); }

}  // namespace gputex
