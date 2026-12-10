// Copyright (c) 2026, the OpenHTJ2K contributors
// All rights reserved.  BSD 3-Clause license (see LICENSE).

#include "cpu_topology.hpp"

#include <algorithm>
#include <thread>

#if defined(__linux__)
  #include <sched.h>

  #include <cstdio>
  #include <set>
  #include <tuple>
#elif defined(__APPLE__)
  #include <sys/sysctl.h>
  #include <sys/types.h>
#elif defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>

  #include <vector>
#endif

namespace gputex {

namespace {

#if defined(__linux__)
// An integer from a sysfs file, or -1.
long read_long(const char *path) {
  FILE *f = std::fopen(path, "r");
  if (f == nullptr) return -1;
  long v = -1;
  if (std::fscanf(f, "%ld", &v) != 1) v = -1;
  std::fclose(f);
  return v;
}
#endif

}  // namespace

uint32_t physical_cores() {
#if defined(__linux__)
  // The cores (package, die, core id) of the CPUs this process may run on.  The die is part
  // of the key: some multi-die CPUs number the cores of each die from 0 (die_id is absent
  // on older kernels, then 0).
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) != 0) return 0;
  std::set<std::tuple<long, long, long>> cores;
  for (size_t cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (!CPU_ISSET(cpu, &set)) continue;
    char path[128];
    std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%zu/topology/physical_package_id", cpu);
    const long pkg = read_long(path);
    std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%zu/topology/die_id", cpu);
    const long die = std::max(0L, read_long(path));
    std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%zu/topology/core_id", cpu);
    const long core = read_long(path);
    if (pkg < 0 || core < 0) return 0;  // no topology (some containers): unknown
    cores.insert(std::make_tuple(pkg, die, core));
  }
  return static_cast<uint32_t>(cores.size());
#elif defined(__APPLE__)
  int n      = 0;
  size_t len = sizeof(n);
  if (sysctlbyname("hw.physicalcpu", &n, &len, nullptr, 0) != 0 || n <= 0) return 0;
  return static_cast<uint32_t>(n);
#elif defined(_WIN32)
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
  if (len == 0) return 0;
  std::vector<unsigned char> buf(len);
  auto *info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buf.data());
  if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len)) return 0;
  uint32_t n = 0;
  for (DWORD at = 0; at < len;) {
    auto *e = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buf.data() + at);
    if (e->Relationship == RelationProcessorCore) ++n;
    at += e->Size;
  }
  return n;
#else
  return 0;
#endif
}

uint32_t hardware_threads() {
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    const int n = CPU_COUNT(&set);
    if (n > 0) return static_cast<uint32_t>(n);
  }
#endif
  return std::max<uint32_t>(1, std::thread::hardware_concurrency());
}

uint32_t default_threads(bool ht) {
  static const uint32_t cores = [] {
    const uint32_t c = physical_cores();
    if (c != 0) return c;
    return std::max<uint32_t>(1, std::thread::hardware_concurrency() / 2);
  }();
  static const uint32_t all = hardware_threads();
  return ht ? cores : all;
}

}  // namespace gputex
