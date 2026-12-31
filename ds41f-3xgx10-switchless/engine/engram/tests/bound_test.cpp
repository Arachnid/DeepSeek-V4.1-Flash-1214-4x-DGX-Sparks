// engram_bound_test: verifies max_cols_per_rank() exact interval-overlap bound against
// HashMap + Split geometry and CellMap::seg_bytes() on random, repeated, and vision-blocked inputs.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "engram/engram.h"

namespace {

int fails = 0;
void expect(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++fails;
}

bool is_prime(int64_t n) {
  if (n < 2) return false;
  for (int64_t d = 2; d * d <= n; d++)
    if (n % d == 0) return false;
  return true;
}

engram::HashMap make_real_geometry_hashmap() {
  engram::HashMap m;
  m.n_tokens = 2048;
  m.vocab = 1024;
  m.pad = 0;
  m.layer_ids[0] = 1;
  m.layer_ids[1] = 14;
  int64_t p = 16'000'000 - 1;
  for (int l = 0; l < engram::kLayers; l++) {
    int64_t sum = 0;
    for (int o = 0; o < engram::kOrders; o++) {
      for (int hd = 0; hd < engram::kHeads; hd++) {
        do p++;
        while (!is_prime(p));
        m.prime[l][o][hd] = p;
        m.offset[l][o * engram::kHeads + hd] = sum;
        sum += p;
      }
    }
    m.num_embeddings[l] = sum;
    for (int s = 0; s < engram::kMaxNgram; s++) m.mult[l][s] = 2 * (l * 17 + s * 31 + 5) + 1;
  }
  m.token_map.resize(m.n_tokens);
  for (int i = 0; i < m.n_tokens; i++) m.token_map[i] = i % m.vocab;
  return m;
}

}  // namespace

int main() {
  const engram::HashMap m = make_real_geometry_hashmap();
  const engram::Split sp = engram::Split::of(m);
  const int max_cols = engram::max_cols_per_rank(m, sp);
  std::printf("max_cols_per_rank (kWorld=%d) = %d / %d\n", engram::kWorld, max_cols, engram::kCols);
  expect(engram::kWorld != 3 || max_cols == 9, "TP=3 exact static column bound is 9 of 24");

  const int M = 2048;
  const size_t cap = ((size_t)M * max_cols * engram::kRowBytes + 15) & ~size_t(15);
  std::vector<uint32_t> ids((size_t)M * engram::kLayers * engram::kCols);

  auto check_seq = [&](const char* label, const std::vector<int32_t>& toks) {
    engram::hash_positions(m, toks.data(), nullptr, 0, M, ids.data());
    bool ok = true;
    for (int l = 0; l < engram::kLayers; l++) {
      engram::CellMap cm;
      cm.build(sp, l, ids.data(), M);
      if (cm.seg_bytes() > cap) ok = false;
      for (int r = 0; r < engram::kWorld; r++)
        if (cm.count[r] > (uint32_t)(M * max_cols)) ok = false;
    }
    expect(ok, label);
  };

  std::vector<int32_t> seq(M);
  for (int i = 0; i < M; i++) seq[i] = (i * 131 + 7) % m.n_tokens;
  check_seq("varied token sequence stays within static cap", seq);

  std::fill(seq.begin(), seq.end(), 42);
  check_seq("100% repeated single token stays within static cap", seq);

  std::fill(seq.begin(), seq.end(), -1);
  check_seq("100% vision/pad (-1) tokens stay within static cap", seq);

  for (int i = 0; i < M; i++) seq[i] = (i % 7 == 0) ? -1 : (i % 5);
  check_seq("mixed vision/short-period sequence stays within static cap", seq);

  if (fails) {
    std::fprintf(stderr, "%d checks failed\n", fails);
    return 1;
  }
  return 0;
}
