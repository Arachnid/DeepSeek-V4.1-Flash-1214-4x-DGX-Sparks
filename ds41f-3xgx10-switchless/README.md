# ds41f-3xgx10-switchless

Native C++/CUDA **TP=3 full-mesh (`K3`)** inference engine for **DeepSeek-V4.1-Flash-1214** on **3× DGX Spark / ASUS Ascent GX10 (`GB10`, `sm_121a`)** connected directly with **3× 200G QSFP56 cables** (zero switch, zero 2-hop relay).

> **Scope & base:** This directory is a self-contained TP=3 engine originally authored by [`@aleka07`](https://github.com/aleka07) on top of `MiaAI-Lab` **v1.5** (`d391d1e`) so `ds41f-4xgx10-switchless/` remains completely untouched, and subsequently upgraded with the strictly lossless (0-ULP) prefill and decode optimizations (paired 2-chunk encoder W1/W3 prefill, ragged `AB_FFN`, `SwaGather`, `kDmrDepth=3`, 64-key FP4 `sparse_attn_p64`, persistent 48-CTA mHC + `skip_x_write`, 1024t rank-order RS, `k_moe_down_rg_compact64`, and `gemv_fp8_r16_mt2`). It reuses the topology-agnostic Rust frontend (`../ds41f-4xgx10-switchless/frontend/`) and vision encoder (`../ds41f-4xgx10-switchless/tools/vision/`) rather than duplicating them.

## Why a 3-node K3 triangle?

- **Direct 1-hop full mesh:** 3 nodes with 2× ConnectX-7 ports each form a complete graph $K_3$ with 3 direct QSFP56 cables (2 PCIe domains / RDMA rails per link). Every rank talks to both peers directly with zero 2-hop relay hops or transit routing.
- **Uneven aligned TP=3 sharding (`engine/common/shard.h`):** uniform-prefix ceiling cuts preserve `rank * kPartMax` addressing and tile/scale alignment:
  - Attention heads (`64`): `24 / 24 / 16` (`wo_b`: `3072 / 3072 / 2048`)
  - Vocabulary (`129,280`): `43,136 / 43,136 / 43,008`
  - `wq_a` (`1,280`): `448 / 448 / 384`; `wkv` / compressed KV (`512`): `192 / 192 / 128`
  - MoE experts (`384`, `128`/rank) and intermediate width (`2,304`, `768`/rank) divide evenly by 3.
- **DSW v3 rank files & TOC verifier:** per-rank `.dsw` v3 headers record slice offsets/lengths (`tools/verify_k3_tocs.py` independently verifies all three rank TOCs).
- **Exact compact routed scales (`DSGB10_COMPACT_SCALES=1`):** packs routed MoE W1/W2 scales losslessly to preserve memory headroom on 3× 121 GiB unified-memory nodes (OEA off).
- **Dynamic shared KV block pool (`--kv-blocks`):** instead of fixed big/small slots, up to 16 sessions share a contiguous pool of 128K-token blocks (e.g., `--slots 16 --max-ctx 1048576 --kv-blocks 32` supports 4× 1M, 8× 512K, or 16× 256K concurrent turns, or mixed lengths within the 4M-token budget, with atomic block relocation and compaction in `engine/model/kv_blocks.h`).
- **Startup execution contract (`engine/server/execution_contract.h`):** all 3 ranks exchange executable digest, geometry, and `DSGB10_*` environment hashes before loading weights or capturing graphs, failing fast on rank mismatches.

## Hardware & cabling

Supports both:
- **Switchless 3-cable triangle:** Connect 3 GB10 boxes directly with 3× 200G QSFP56 cables (`MTU 9000`, two `/24` subnets per cable — one per PCIe domain `rocep1s0f*` and `roceP2p1s0f*`). Copy [fleet/k3-example.conf](fleet/k3-example.conf) to `~/fleet-tp3.conf`.
- **Switched 200G RoCE fabric:** Connect all 3 GB10 boxes to a standard 200G RoCE switch (`NEXT_DEV{0,1}` = `PREV_DEV{0,1}`, `NEXT_IP{0,1}` = `PREV_IP{0,1}`). Copy [fleet/k3-switch-example.conf](fleet/k3-switch-example.conf) to `~/fleet-tp3.conf`.

Edit `HOSTNAME`, `SSH`, RDMA device names, link IPs, and paths for your three nodes.

## Build & host tests

On any GB10 host with CUDA 13.0 (`sm_121a`):

```bash
# 1. Build the K3 engine (default K3_FLEET="" writes a placeholder fleet.conf; pass --fleet or FLEET= at runtime)
cmake -S ds41f-3xgx10-switchless/engine -B ds41f-3xgx10-switchless/engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build ds41f-3xgx10-switchless/engine/build -j"$(nproc)" --target dsgb10_rank dsw_convert dsw_verify dsw_patch k3_checks

# 2. Run the offline host test suite (no live GPU cluster required)
ctest --test-dir ds41f-3xgx10-switchless/engine/build --output-on-failure

# 3. Build the shared Rust frontend once (reused by engine/server/service.sh)
cargo build --release --manifest-path ds41f-4xgx10-switchless/frontend/Cargo.toml
```

## Weight preparation

Convert the official `DeepSeek-V4.1-Flash-1214` checkpoint into 3 rank files (`rank0.dsw`..`rank2.dsw`) with `dsw_convert`, verify all three TOCs with `tools/verify_k3_tocs.py`, and generate 3-way Engram shards (`engram-l{1,14}-r{0,1,2}of3.bin`) plus `engram_hashmap.bin`.

## Running a K3 cluster

Quick launcher from the repository root (copies/edits `k3-example.conf` to `~/fleet-tp3.conf`, auto-builds if needed, starts Vision if enabled, and runs the smoke test):

```bash
cp ds41f-3xgx10-switchless/fleet/k3-example.conf ~/fleet-tp3.conf
# Edit ~/fleet-tp3.conf for your 3 nodes, then:
./start-tp3.sh dry-run          # preview plan
./start-tp3.sh                  # start (or restart / status / stop [--forget])
```

Or invoke `service.sh` directly:

```bash
export FLEET=/path/to/your-k3.conf
export DSGB10_ADDR=127.0.0.1
export DSGB10_PORT=8888
export DSGB10_PROD=1
export DSGB10_FRONT_BIN="$(pwd)/ds41f-4xgx10-switchless/frontend/target/release/dsfront"
export DSGB10_ENGINE_ARGS="--max-ctx 1048576 --slots 16 --kv-blocks 32 --session-gib 0.5 --prefill-rows 16320 --weave-rows 8160 --ring-cap 16777216 --engram-cache-mib 512 --disk-gib 32 --setenv DSGB10_DRAFT1=5 --setenv DSGB10_WIDE=64 --setenv DSGB10_COMPACT_SCALES=1"

ds41f-3xgx10-switchless/engine/server/service.sh start
```

## Verified single-triangle results (DeepSeek-V4.1-Flash-1214, OEA off)

Measured directly on a 3× ASUS Ascent GX10 (`GB10`) full-mesh K3 triangle (`--slots 16 --max-ctx 1048576 --kv-blocks 32 --session-gib 0.5 --weave-rows 7680 --setenv DSGB10_DRAFT1=4 --setenv DSGB10_COMPACT_SCALES=1`, native FP8/MXFP4, CED, DSpark, seed 9, thinking off):

| Workload | Single K3 triangle |
| --- | ---: |
| Cold prefill 32K / 64K (`~75.7K` tok) | `9,009 / 9,517 tok/s` |
| Solo greedy decode (code / prose / JSON) | `116.13 / 72.76 / 136.02 tok/s` |
| Solo sampled decode (code) | `105.97 tok/s` |
| 4 concurrent streams aggregate (greedy / sampled) | `125.53 / 139.58 tok/s` |
| Mixed load (32K TTFT / 3 simultaneous decoders) | `9.13 s / 69.21 tok/s` |
| 4× 1M simultaneous cold inputs (`4,025,146` tok total) | `466.01 s` wall, all 4 passkeys matched; warm repeats `0.304–0.353 s` |
| Min available unified RAM across all 3 ranks | `8,881 MiB` |

Verification also included:
- All 13 CTest host checks + ASan/UBSan sweep over 100,000 block-pool layouts + CUDA memcheck on overlapping KV relocations, snapshot trimming, restore, and slot recycling.
- 14 deterministic replays matching baseline token probabilities and tool calls (excluding random call IDs), concurrent SSE streaming, vision, and 7 reasoning modes.

## Credits

- **Native TP=3 K3 engine (`ds41f-3xgx10-switchless/`):** authored by [`@aleka07`](https://github.com/aleka07) (aligned uneven TP=3 sharding, DSW v3 TOC verifier, exact compact routed scales, dynamic shared KV block pool, startup execution contract, and K3 test suite).
- **Core GB10 engine, kernels, RoCE ring, drafter, and multi-user serving:** Andy Shu ([`@blaesus`](https://github.com/blaesus), [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10), MIT) and Pico / Patrick Moorhead ([`@Picom-code`](https://github.com/Picom-code), [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4), MIT).
- **Prefill, decode, and collective optimization techniques ported to TP=3:** Zbigniew Majewski ([`@knapcio`](https://github.com/knapcio), [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast), MIT — paired 2-chunk encoder prefill, ragged `AB_FFN`, `SwaGather`, pipelined Direct-MR W2 `kDmrDepth=3`, `L2_MISS_NORM=2` + L2 discard, 64-key FP4 `sparse_attn_p64`, persistent 48-CTA mHC, 1024-thread 4×-unrolled RS, single-wave `k_moe_down_rg_compact64`, and `gemv_fp8_r16_mt2`) and Michael ([`@michaeldeblok`](https://github.com/michaeldeblok)) / Bonelli Systems ([`@bonellisystems`](https://github.com/bonellisystems), `skip_x_write` dead BF16 store skip).
- **Display-carveout memory lending (`SPARK_ATTIC=1`):** Bertholomus ([`@bertholomus`](https://github.com/bertholomus), [`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic)).
- **TP=3 launcher (`start-tp3.sh`) and K3 lossless optimization port:** Mia's AI Lab ([`@MiaAI-Lab`](https://github.com/MiaAI-Lab)). See root [`CREDITS.md`](../CREDITS.md) and [`NOTICE`](../NOTICE).
