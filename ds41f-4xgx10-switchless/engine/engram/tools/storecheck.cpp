// Checks the row store end to end against plain pread: for many requests (1 .. 2048 positions,
// both layers, repeated n-grams so the cache-hit and join paths run), every record the store
// returns must equal the record read directly from the source.
//   engram_storecheck <hashmap.bin> rank <r> <shard-l1> <shard-l14> [requests] [hint_qd]   kit shards of rank r
// With hint_qd: small requests, read_batch=1, hit/miss hints, clear while pending, and shutdown (try 1 and 64).
//   engram_storecheck <hashmap.bin> ckpt <r|-1> <checkpoint-dir> [requests]      the checkpoint (r = -1: every row)
//   engram_storecheck --engram-ram    synthetic packed shards, no model files or io_uring
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/check.h"
#include "engram/engram.h"
#include "weights/safetensors.h"

using namespace engram;

static int check_ram() {
  HashMap map;
  map.layer_ids[0] = 1;
  map.layer_ids[1] = 14;
  map.num_embeddings[0] = 37 * kWorld + 1;
  map.num_embeddings[1] = 43 * kWorld + 3;
  const Split sp = Split::of(map);
  StoreConfig cfg;
  cfg.rank = kWorld - 1;
  cfg.ram = true;
  cfg.spin_us = 0;
  cfg.keepalive_ms = 1;
  cfg.prefault_cache = true;  // ignored, as are keepalive and hints
  cfg.cache_bytes = 4096;
  int fd[kLayers];
  std::vector<uint8_t> ref[kLayers];
  for (int l = 0; l < kLayers; ++l) {
    char name[] = "/tmp/engram-storecheck-XXXXXX";
    fd[l] = mkstemp(name);
    if (fd[l] < 0) die("mkstemp failed");
    cfg.shard[l] = name;
    const uint64_t lo = sp.lo[l][cfg.rank], hi = sp.lo[l][cfg.rank + 1];
    const uint64_t header[] = {0x31344E4531565344ull, uint64_t(map.layer_ids[l]), lo, hi,
                               uint64_t(map.num_embeddings[l]), kRowBytes};
    ref[l].resize((hi - lo) * kRowBytes);
    for (size_t i = 0; i < ref[l].size(); ++i) ref[l][i] = uint8_t(71 * l + i * 13 + i / kRowBytes);
    if (pwrite(fd[l], header, sizeof header, 0) != sizeof header ||
        pwrite(fd[l], ref[l].data(), ref[l].size(), 4096) != ssize_t(ref[l].size())) die("write test shard");
  }
  // Exercise each header check and both length mismatches. die() aborts.
  for (int i = 0; i < 8; ++i) {
    const off_t size = 4096 + ref[0].size();
    uint64_t field = 0;
    if (i < 6) {
      if (pread(fd[0], &field, 8, i * 8) != 8) die("read test header");
      const uint64_t bad = field ^ 1;
      if (pwrite(fd[0], &bad, 8, i * 8) != 8) die("alter test header");
    } else if (ftruncate(fd[0], size + (i == 6 ? 1 : -1))) die("resize test shard");
    const pid_t pid = fork();
    if (pid == 0) {
      rlimit zero{};
      setrlimit(RLIMIT_CORE, &zero);
      close(STDERR_FILENO);
      Store store(cfg, map);
      _exit(0);
    }
    int status = 0;
    if (pid < 0 || waitpid(pid, &status, 0) != pid || !WIFSIGNALED(status) || WTERMSIG(status) != SIGABRT)
      die("storecheck: bad shard case %d accepted or wrong failure", i);
    if (i < 6) {
      if (pwrite(fd[0], &field, 8, i * 8) != 8) die("restore test header");
    } else if (ftruncate(fd[0], size) || pwrite(fd[0], &ref[0].back(), 1, size - 1) != 1) die("restore test shard");
  }

  constexpr int n = 5;
  uint32_t ids[n * kLayers * kCols];
  std::vector<uint8_t> out[kLayers], expected[kLayers];
  std::atomic<uint64_t> done[kLayers]{};
  Request req[kLayers];
  uint64_t checked = 0;
  {
    Store store(cfg, map);
    for (int l = 0; l < kLayers; ++l) {
      if (pread(fd[l], ref[l].data(), ref[l].size(), 4096) != ssize_t(ref[l].size())) die("reference read");
      if (unlink(cfg.shard[l].c_str()) || ftruncate(fd[l], 0)) die("remove test shard");
      close(fd[l]);
    }
    for (int q = 0; q < 300; ++q) {
      for (int l = 0; l < kLayers; ++l) {
        const uint32_t lo = sp.lo[l][cfg.rank], hi = sp.lo[l][cfg.rank + 1];
        expected[l].clear();
        for (int i = 0; i < n * kCols; ++i) {
          const uint32_t row = q % 3 == 0 || (q % 3 == 1 && i % 4 == 0) ? lo - 1
                               : i % 3 == 0 ? lo : i % 3 == 1 ? hi - 1 : lo + i % (hi - lo);
          ids[(i / kCols * kLayers + l) * kCols + i % kCols] = row;
          if (row < lo) continue;
          const uint8_t* rec = ref[l].data() + (row - lo) * kRowBytes;
          expected[l].insert(expected[l].end(), rec, rec + kRowBytes);
          ++checked;
        }
        expected[l].push_back(0xa5);
        out[l].assign(expected[l].size(), 0xa5);
        req[l] = {l, ids, n, out[l].data(), &done[l], uint64_t(q + 1)};
      }
      store.prefetch(ids);
      for (const auto& r : req) store.submit(r);
      if (q % 7 == 0) store.clear_cache();
      if (q == 299) break;  // destructor must drain the last two demands
      for (const auto& r : req) {
        Store::wait(r);
        if (out[r.layer] != expected[r.layer]) die("RAM packing mismatch");
      }
      const auto st = store.stats();
      if (st.ram_loads != checked || st.lookups != checked || st.requests != uint64_t(q + 1) * kLayers ||
          st.hits || st.joined || st.reads || st.read_bytes || st.evictions || st.pad_reads) die("RAM stats mismatch");
    }
  }
  for (const auto& r : req)
    if (r.done->load(std::memory_order_acquire) != r.seq || out[r.layer] != expected[r.layer]) die("RAM drain failed");
  std::printf("Engram RAM TP=%d: %llu records equal, 8 malformed shards rejected, zero SSD submissions\n",
              kWorld, (unsigned long long)checked);
  return 0;
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--engram-ram") return check_ram();
  if (argc < 5) die("usage: see the header of storecheck.cpp");
  const HashMap map = HashMap::load(argv[1]);
  const std::string mode = argv[2];
  StoreConfig cfg;
  cfg.rank = std::atoi(argv[3]);
  cfg.cache_bytes = size_t(64) << 20;  // small, so eviction runs too
  cfg.queue_depth = 64;
  cfg.read_batch = 8;  // padding reads run alongside the real ones
  int n_req = 300;
  const bool hints = mode == "rank" && argc > 7;
  if (hints) {
    cfg.queue_depth = std::atoi(argv[7]);
    cfg.read_batch = 1;
    cfg.keepalive_ms = 0;
    cfg.spin_us = 0;
    cfg.cache_bytes = 64 * kRowBytes;
  }
  // reference reader: record of (layer, row) by pread
  std::vector<int> ref_fd(kLayers), ref_sfd(kLayers);
  std::vector<uint64_t> ref_base(kLayers), ref_sbase(kLayers), ref_lo(kLayers);
  bool ref_two = false;
  if (mode == "rank") {
    if (argc < 6) die("rank mode needs both shards");
    cfg.source = Source::KitShard;
    cfg.shard[0] = argv[4];
    cfg.shard[1] = argv[5];
    if (argc > 6) n_req = std::atoi(argv[6]);
    for (int l = 0; l < kLayers; l++) {
      ref_fd[l] = open(cfg.shard[l].c_str(), O_RDONLY);
      uint64_t h[6];
      if (ref_fd[l] < 0 || pread(ref_fd[l], h, sizeof(h), 0) != sizeof(h)) die("open %s", cfg.shard[l].c_str());
      ref_base[l] = 4096;
      ref_lo[l] = h[2];
    }
  } else if (mode == "ckpt") {
    cfg.source = Source::Checkpoint;
    cfg.checkpoint = argv[4];
    if (argc > 5) n_req = std::atoi(argv[5]);
    const dsw::Checkpoint ck = dsw::Checkpoint::open(cfg.checkpoint);
    ref_two = true;
    for (int l = 0; l < kLayers; l++) {
      const std::string pre = "layers." + std::to_string(map.layer_ids[l]) + ".engram.embed.";
      const dsw::SrcTensor& w = ck.at(pre + "weight");
      const dsw::SrcTensor& s = ck.at(pre + "scale");
      ref_fd[l] = open(ck.shards[w.shard].c_str(), O_RDONLY);
      ref_sfd[l] = open(ck.shards[s.shard].c_str(), O_RDONLY);
      ref_base[l] = w.offset;
      ref_sbase[l] = s.offset;
    }
  } else {
    die("mode is rank or ckpt");
  }
  Store store(cfg, map);
  const Split& sp = store.split();
  // With no demands or keepalives yet, a read proves the worker submitted
  // a hint. Clear immediately, including at QD=1, before checking demands.
  const char* pf = std::getenv("DSGB10_ENGRAM_PREFETCH");
  if (hints && (!pf || std::atoi(pf))) {
    uint32_t cold[kLayers * kCols];
    for (int i = 0; i < kLayers * kCols; ++i) cold[i] = sp.lo[i / kCols][cfg.rank] + i;
    store.prefetch(cold);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!store.stats().reads)
      if (std::chrono::steady_clock::now() >= until) die("storecheck: no speculative read submitted");
    store.clear_cache();
  }

  // a token stream with repeats: random tokens, and every so often a replay of an earlier span
  uint64_t x = 0x1234567ull;
  auto rnd = [&]() {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return x;
  };
  std::vector<int32_t> toks;
  while (toks.size() < 200000) {
    if (toks.size() > 1000 && rnd() % 4 == 0) {
      const size_t from = rnd() % (toks.size() - 500), len = 20 + rnd() % 400;
      for (size_t i = 0; i < len; i++) toks.push_back(toks[from + i]);
    } else {
      for (int i = 0; i < 200; i++) toks.push_back(int32_t(rnd() % map.n_tokens));
    }
  }
  const int sizes[] = {1, 6, 1, 64, 6, 512, 1, 2048};
  long checked = 0, bad = 0;
  size_t pos = 0;
  std::atomic<uint64_t> done{0};
  std::vector<uint32_t> ids;
  std::vector<uint8_t> out;
  for (int q = 0; q < n_req; q++) {
    const int n = sizes[q % (hints ? 3 : 8)];
    if (pos + n > toks.size()) pos = rnd() % 1000;
    ids.resize(size_t(n) * kLayers * kCols);
    hash_positions(map, toks.data(), nullptr, int64_t(pos), n, ids.data());
    if (hints) {
      uint32_t hint[kLayers * kCols];
      std::memcpy(hint, ids.data(), sizeof hint);
      if (q % 3 == 1) {  // a different valid key for each row
        for (int i = 0; i < kLayers * kCols; ++i) hint[i] ^= 1;
      }
      store.prefetch(hint);
      std::memset(hint, 0xff, sizeof hint);
      store.prefetch(hint);  // invalid rows or full mailbox
      if (q % 5 == 0) store.clear_cache();
    }
    for (int layer = 0; layer < kLayers; layer++) {
      CellMap cm;
      cm.build(sp, layer, ids.data(), n);
      const size_t recs = cfg.rank >= 0 ? cm.count[cfg.rank] : size_t(n) * kCols;
      out.assign(recs * kRowBytes + 1, 0xA5);
      Request r;
      r.layer = layer;
      r.ids = ids.data();
      r.n_pos = n;
      r.out = out.data();
      r.done = &done;
      r.seq = uint64_t(q) * 2 + layer + 1;
      store.submit(r);
      Store::wait(r);
      if (out[recs * kRowBytes] != 0xA5) die("store wrote past its segment");
      for (int p = 0; p < n; p++)
        for (int c = 0; c < kCols; c++) {
          if (cfg.rank >= 0 && cm.owner[size_t(p) * kCols + c] != cfg.rank) continue;
          const uint32_t row = ids[(size_t(p) * kLayers + layer) * kCols + c];
          const size_t at = cfg.rank >= 0 ? cm.index[size_t(p) * kCols + c] : size_t(p) * kCols + c;
          uint8_t want[kRowBytes];
          bool ok;
          if (!ref_two) {
            ok = pread(ref_fd[layer], want, kRowBytes, off_t(ref_base[layer] + (row - ref_lo[layer]) * kRowBytes)) ==
                 kRowBytes;
          } else {
            ok = pread(ref_fd[layer], want, kWeightBytes, off_t(ref_base[layer] + uint64_t(row) * kWeightBytes)) ==
                     kWeightBytes &&
                 pread(ref_sfd[layer], want + kWeightBytes, 8, off_t(ref_sbase[layer] + uint64_t(row) * 8)) == 8;
          }
          if (!ok) die("reference read failed");
          checked++;
          if (std::memcmp(want, out.data() + at * kRowBytes, kRowBytes) != 0 && bad++ < 5)
            std::printf("  request %d layer %d pos %d col %d row %u differs\n", q, layer, p, c, row);
        }
    }
    pos += size_t(n);
  }
  if (hints && !ids.empty()) store.prefetch(ids.data());
  const StoreStats s = store.stats();
  std::printf("%s, rank %d: %d requests x 2 layers, %ld records checked: %s\n",
              mode == "rank" ? "kit shards" : "checkpoint", cfg.rank, n_req, checked, bad ? "MISMATCH" : "all equal");
  std::printf("  lookups %llu, cache hits %llu (%.1f%%), joined in-flight %llu, reads %llu, evictions %llu, padding reads %llu\n",
              (unsigned long long)s.lookups, (unsigned long long)s.hits, 100.0 * double(s.hits) / double(s.lookups),
              (unsigned long long)s.joined, (unsigned long long)s.reads, (unsigned long long)s.evictions,
              (unsigned long long)s.pad_reads);
  return bad ? 1 : 0;
}
