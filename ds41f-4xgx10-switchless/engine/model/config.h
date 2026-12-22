// DeepSeek-V4.1-Flash on GB10: the shapes and the per-layer roles the runner needs.
// Everything here is fixed by the checkpoint (config.json) and DESIGN.md decision 1.
#pragma once
#include <cstdint>
#include "comm/ring_config.h"

namespace model {

constexpr int kRanks = comm::kRanks;
constexpr int kLayers = 40;
constexpr int kDim = 5120;
constexpr int kHc = 4;                      // residual copies (mHC)
constexpr int kHcDim = kHc * kDim;          // 20480
constexpr int kHcPart = kHcDim / kRanks;
constexpr int kMix = 24;                    // (2 + hc) * hc mixes per sublayer
constexpr int kVocab = 129280;
constexpr int kVocabPart = kVocab / kRanks;
// Rows per step, at most (docs/batching.md, B4): one session's decode (1), verify (<= 6) or prefill-by-steps
// rows (<= kMaxSessRows), or several sessions' runs of consecutive rows (Model::launch_batch) up to 16. The
// step buffers, the StepIn / SampleOut rings, the sampler's grid and the graphs are sized by it; a graph is
// captured on first use, so unused row counts cost nothing.
constexpr int kMaxRows = 64;
// wide64 (docs/wide64.md): steps of 1..kDecodeRows rows run the decode kernels as before (bit for bit); steps of
// kDecodeRows + 1 .. kMaxRows rows (several sessions' rows, launch_batch) run the wide body: the dense projections as
// prefill GEMMs, the MoE as moe_prefill, the attention side in groups of kDecodeRows rows.
constexpr int kDecodeRows = 16;
constexpr int kMaxSlots = 16;               // session slots (Options::slots): live sessions' states, at most
// Rows of one session in a step, at most, whatever kMaxRows is: the attention kernels' contract for a
// step's slot table. attn::decode_prep's fused compressor emit and carry race across CTAs at 16 rows of
// one session (the step runs kv_write and compressor_emit, safe at 16, but the contract holds for any
// caller), and attn can check only steps without a table: the model checks every step it builds
// (next_in, launch_batch). The one-session spec graph's switch has this many bodies.
constexpr int kMaxSessRows = 8;
// Entries a drafted batch step (B3) takes at most, whatever the slots: its graph's if nodes and memory grow
// with them, and past 8 sessions a step of kMaxRows rows leaves no room for a draft each.
constexpr int kMaxSpecEnts = 8;
// Physical session units (Options::big_slots): a slot of the full context is kUnitMul units of the small
// slots' size laid end to end, so every kernel's slot * stride addressing stays uniform (a slot table holds
// units, the server's slots stay logical: cancel bits, Cmd::live).
constexpr int kMaxUnits = 64;
constexpr int kUnitMul = 8;

// Shared live KV: user-visible reservations are rounded in tokens. The guard is
// extra storage per extent, not part of its budget (>=64 entries at ratio 2).
constexpr int kKvQuantum = 2048;
constexpr int kKvGuard = 128;
static_assert(kKvQuantum % kKvGuard == 0);

constexpr bool valid_pool(int pool, int ctx, int slots, int big) {
  return slots >= 1 && slots <= kMaxSlots && (!big || big == slots) &&
         ctx >= kKvQuantum && ctx <= (1 << 20) && ctx % kKvQuantum == 0 &&
         pool >= ctx && pool <= slots * ctx && pool % kKvQuantum == 0;
}

// attention, per rank
constexpr int kQLora = 1280, kQaPart = kQLora / kRanks;
constexpr int kHead = 512, kKvPart = kHead / kRanks;
constexpr int kCompPart = kHead / kRanks;
constexpr int kHeads = 64 / kRanks;
constexpr int kQ = kHeads * kHead;
constexpr int kOGroupRows = 1024, kOGroups = kHeads / 8;
constexpr int kOPart = kOGroups * kOGroupRows;
constexpr int kWoaK = 8 * kHead;
constexpr int kIdxHeads = 32, kIdxDim = 128;             // indexer (replicated)
constexpr int kIdxQ = kIdxHeads * kIdxDim;               // 4096
constexpr int kIdxTopk = 512;
constexpr int kPoolBlocks = 2048;                        // layer 20's candidate pool (blocks of 8)

// MoE
constexpr int kExperts = 384, kGatePart = kExperts / kRanks;
constexpr int kTopK = 6;
constexpr float kRouteScale = 1.5f;
constexpr int kInterPart = 2304 / kRanks;
// Device tiles consume two 32-element quantization blocks at a time. DSW stays unpadded.
constexpr int kInterTile = (kInterPart + 63) / 64 * 64;

constexpr float kNormEps = 1e-20f;

// Engram (layers 1 and 14): 24 rows of 256 e4m3 + 8 ue8m0 per position; wkv per rank is 5 segments
// of kEngramSeg output rows (four keys and the value).
constexpr int kEngramCols = 24, kEngramRow = 264, kEngramK = kEngramCols * 256;  // 6144
constexpr int kEngramSeg = kDim / kRanks;
constexpr int kEngramN = 5 * kEngramSeg;
constexpr int kEngramPartBytes = 8 * 4 + kEngramSeg * 2;  // per row: 4 dots, 4 key sums of squares, value slice

static_assert(kRanks == 4 || kRanks == 8);
static_assert(kVocab % kRanks == 0 && kDim % kRanks == 0 && kQLora % kRanks == 0 &&
              kHead % kRanks == 0 && 64 % kRanks == 0 && kExperts % kRanks == 0 && 2304 % kRanks == 0);
static_assert(kVocabPart % 32 == 0 && kQaPart % 32 == 0 && kKvPart % 32 == 0 && kCompPart % 32 == 0);
static_assert(kHeads % 8 == 0 && kQ == kOGroups * kWoaK && kOPart % 256 == 0);
static_assert(kGatePart % 8 == 0 && kInterPart % 32 == 0 && kInterTile % 64 == 0 &&
              kEngramSeg % 32 == 0 && kHcPart % 512 == 0 && kMix % kRanks == 0);

// Layer roles (config.json: compress_ratios, kv_source_layers, index_source_layers).
constexpr int ratio_of(int L) { return L < 2 ? 0 : L < 20 ? 2 : 1; }
constexpr bool kv_src(int L) { return L == 2 || L == 8 || L == 14 || L == 20; }
constexpr int kv_source(int L) { return L < 2 ? -1 : L < 8 ? 2 : L < 14 ? 8 : L < 20 ? 14 : 20; }
constexpr bool idx_src(int L) { return kv_src(L) || (L >= 24 && L % 4 == 0); }
// The index layer whose top-k this layer attends with (itself when it is one).
constexpr int index_source(int L) { return L < 2 ? -1 : L < 20 ? kv_source(L) : 20 + (L - 20) / 4 * 4; }
constexpr bool reindex(int L) { return L > 20 && idx_src(L); }  // scores only layer 20's pool
constexpr bool engram_layer(int L) { return L == 1 || L == 14; }
constexpr int engram_index(int L) { return L == 1 ? 0 : 1; }
// Per-step index results: one slot per index source, in layer order; compressed caches: one per kv source.
constexpr int kIdxSlots = 8;
constexpr int idx_slot(int L) { return L == 2 ? 0 : L == 8 ? 1 : L == 14 ? 2 : L == 20 ? 3 : 4 + (L - 24) / 4; }
constexpr int kKvSlots = 4;
constexpr int kv_slot(int L) { return L == 2 ? 0 : L == 8 ? 1 : L == 14 ? 2 : 3; }

// Ratio-2 local-pair prefill compression (DSGB10_PF_LOCAL_PAIR=1) skips per-row carry writes,
// so any odd rewind into such a chunk would read unwritten carry state.
constexpr bool prefill_uses_local_pair(int pos, int rows, bool enabled) {
  return enabled && (pos & 7) == 0 && (rows & 1) == 0 && rows >= 64;
}

}  // namespace model
