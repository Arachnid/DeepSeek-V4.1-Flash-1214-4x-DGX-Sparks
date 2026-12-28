// Unified-memory host/device free memory helpers (GB10: cudaDevAttrIntegrated == 1).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdio>

#include <cuda_runtime.h>

namespace common {

// /proc/meminfo's MemAvailable (free pages plus reclaimable page cache), bytes.
inline size_t mem_available() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  size_t kb = 0;
  while (std::fgets(line, sizeof line, f)) {
    if (std::sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
  }
  std::fclose(f);
  return kb << 10;
}

// On unified-memory GPUs (e.g. GB10), cudaMemGetInfo() tracks Linux MemFree and excludes
// reclaimable Inactive(file) page cache. Return max(dfree, MemAvailable) capped at dtotal
// so stale file cache on any rank does not falsely shrink session-store or prefill budgets.
inline size_t effective_device_free(size_t dfree, size_t dtotal) {
  int dev = 0, integrated = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess || !integrated) {
    return dfree;
  }
  return std::min(dtotal, std::max(dfree, mem_available()));
}

}  // namespace common
