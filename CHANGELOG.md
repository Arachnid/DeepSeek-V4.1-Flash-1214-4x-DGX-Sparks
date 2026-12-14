# Changelog

Detailed upstream engine history is preserved in [`CHANGES.md`](CHANGES.md).

## Unreleased — Prefix Reuse for Image Turns (`#41`)

- **Image turns reuse their prefix (`frontend/src/{session,server}.rs`, `engine/server/serve.cpp`, `docs/vision.md`):**
  - Ported upstream [`Picom-code/pico-dgx-ds4#41`](https://github.com/Picom-code/pico-dgx-ds4/pull/41) (`@imadcat`, a rebase of `@thkempka`'s `#9`). A request with images now plans against the session table like a text request (`plan_images`), reusing a prefix only when every image span inside it has the same `(start, rows, sha256)`; the session is kept (`kFlagKeep`), so an agent's next turn no longer re-prefills its whole transcript once a screenshot is in it.
  - `serve.cpp images()` broadcasts and injects only the spans that end after the reused prefix; a fully reused turn sends no image rows over the ring.
  - Integrated with this tree's `fork_pins`/`PlanGuard` and eviction-on-`finish()`: the image path takes the same `PlanGuard` as the text path, and `finish_images()` returns evicted sessions for release.
  - The session table file format is bumped `DSFT0001` → `DSFT0002` (sessions carry their spans); the first start after upgrading refuses the old table, which costs one cold turn per conversation.
- **Encoder span-row cache (`tools/vision/vision_encoder.py`, `scripts/{config,common}.sh`):**
  - `--cache-mb` (new `VISION_CACHE_MB`, default `1024`, `0` = off) keeps encoded rows by image sha256 in host RAM, so a repeated image skips the ViT. Tests: `tools/vision/test_encoder_cache.py`.

## v1.1 (2026-12-14)

- **`ENCODING=1214` default (`tokenize_prompt` control-token boundaries):**
  - Added `Encoding::V41_1214` (`ENCODING=1214`, default) in `dsfront`, porting DeepSeek-V4.1-Flash-1214's `tokenize_prompt()` semantics: template-emitted control tokens and genuine `<｜deepseek_image｜>` placeholders retain their special token IDs, while special-token spellings inside user text or tool results tokenize as ordinary BPE text (preventing control-token prompt injection). The 8 grounding markers (`<｜ref｜>`, `<｜box｜>`, `<｜point｜>`, `<｜polygon｜>`, and their closing tags) remain special only in assistant content, reasoning, and tool arguments.
  - Added `Tokenizer::encode_plain*` and `Tokenizer::encode_prompt` (parallel BPE without added-token splitting on non-control slices) and `SessionTable::plan_ids` (token-ID prefix matching for `1214`, preventing control-vs-literal collisions in the session cache).
- **`DERISKED=0|1` weight selection flag:**
  - Added `DERISKED=0|1` (default `0`): `0` auto-downloads and serves [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`8108c1f4`, 48 shards); `1` auto-downloads and serves [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) (`aa419736`, 48 shards) under `~/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` and `~/dsgb10/{weights,engram}/ds41f-1214-derisked/`, auto-deriving a matching runtime fleet file from `FLEET_FILE`.
  - Forwarded resolved `DERISKED`, `HF_REPO`, `HF_REVISION`, `CHECKPOINT_DIR`, and `WEIGHTS_SUBDIR` explicitly into `scripts/prepare-weights.sh` during auto-download, and added Blackfrost Research to [`CREDITS.md`](CREDITS.md) and [`README.md`](README.md).
- **Images & video enabled by default (up to 50 images/frames per request):**
  - Enabled the checkpoint's native ViT + aligner side-encoder (`vision_encoder.py` + `video_frames.py`) by default (`VISION=1`, `VISION_PORT=18950`, `VISION_MAX_IMAGES=50`, `VISION_MAX_ROWS=55000`, `VISION_MAX_ROWS_IN_FLIGHT=55000`), preferring a CUDA Python environment with PyAV (`av`) for video frame extraction.
  - Clamped `frame_budget` in `vision_encoder.py` to `min(budget, a.max_images)` so `dsfront`'s 100-frame budget works cleanly with `--max-images 50`.
- **16M total live KV & docs:**
  - Defaulted `BIG_SLOTS=16` (16 × 1M = **16M total live KV**), highlighted 16M KV and `v1.1` in [`README.md`](README.md), and merged PR `#2` (`FoundTheWei`, fixing the `OEA=4,12,9` heading).

## v1.0 (2026-12-14) — Initial Mia's AI Lab 4x DGX Spark Release

### Full Adversarial Review Remediation (Codex `gpt-6.3-astra`)

- **Deployment integrity (`scripts/`, `start.sh`, `stop.sh`):**
  - Atomic `.tmp` staging + revision-bound per-rank manifests (`rank<r>.manifest` with `REPO`, `REVISION`, and verified file byte sizes) so interrupted transfers or revision changes are never treated as ready.
  - Added fleet consistency validation (`check_fleet_consistency`), standalone locking in `prepare-weights.sh`, stale-binary auto-rebuild detection (`REBUILD=1` or newer sources), RFC1918+Tailscale private-IP filtering for `LISTEN_ADDRS=auto`, strict smoke-test timeouts/assertions, and clearing switch-only vars in `ring` mode.
- **Frontend & engine session safety (`frontend/src/`, `engine/server/main.cpp`):**
  - Added refcounted `fork_pins` in `SessionTable` so concurrent `plan()` calls cannot evict a fork parent before submission; added `PlanGuard` RAII cleanup to prevent leaked `busy` sessions on cancellation; enforced table limits after `finish()`.
  - Hashed computation-changing env flags (`DSGB10_OEA`, `DSGB10_WIDE_OEA`, `DSGB10_NORM_EXACT`, `DSGB10_EXACT_SOLO`, `DSGB10_WIDE_EXACT*`, `DSGB10_GSAMPLE`, `DSGB10_GCOUPLE`) into `run_id()` so kept KV state invalidates across semantic flag changes.
  - Prevented malformed Anthropic tool arguments from executing as `{}` (emitted as non-executable text without logging raw argument bytes).
- **Validation suite, systemd & credits (`tools/validate/`, `frontend/tools/smoke_test.py`, `systemd/`, `CREDITS.md`):**
  - Updated `smoke_test.py` for `session_table_sessions`/`session_table_tokens`; fixed `checklib.py` plain `"ok"` `/health` parsing, `anthropiccheck.py` warm-cache `count_tokens` comparison, `validate.py` optional vision skip, and `prompt_reuse.py` strict counter check.
  - Updated `systemd/ds41f-1214.service` timeouts and `ExecReload`, and added full validation-suite author credits (Eduardo Florencio, Alexbob0, Mia's AI Lab) to `CREDITS.md` and `README.md`.

### Engine Spill Hardening & Engram Polish (`#37`, `#55`)

- **Spill & restore safety (`engine/model/{spill.cpp,state.cu}`, `engine/server/serve.cpp`):**
  - Check `fdatasync()` return value in `spill.cpp` buffered fallback.
  - Fail closed on any spill checksum mismatch in `state.cu` (prevents silent cross-rank divergence on corrupted spills).
  - Skip impossible disk restores in `serve.cpp` using `choose()` before reading from disk, avoiding wasted I/O on cold forks and cold replacements.
- **Engram I/O & memory polish:**
  - `#37` (`cawilliamson`): keep `io-wq` workers off the Engram reader's CPU.
  - `#55` (`cryptobandit-builds`): opt-in `--engram-prefault` flag (off by default).

### Stability, Prompt Cache & Mixed-Load Hardening (Codex `gpt-6.3-astra` audit)

- **Deployment stability (`start.sh`, `stop.sh`, `scripts/`):**
  - Fixed `ssh -n` stdin-consumption bug in `run_on_rank` / `ensure_cfmlp` so rank loops always verify all 4 Sparks (`spark1`–`spark4`).
  - Hardened `stop.sh` to validate `FLEET_FILE`, reject unknown arguments, propagate `service.sh stop` failures, and fail if any worker is unreachable during verification.
  - Added lifecycle `flock` (`~/dsgb10/lifecycle.lock`), GPU-busy guard before weight conversion, `--revision` pinning on HF downloads, SHA-256 verification for `cfmlp_cml.bin` across all 4 ranks, and explicit `unset DSGB10_OEA` when `OEA=off`.
- **Prompt cache & prefix reuse (`frontend/src/{session.rs,server.rs,main.rs}`):**
  - Fixed 256-session fork-base eviction bug in `SessionTable::evict` so a fork parent is never evicted before its child submits, plus unit test `evict_protects_fork_base_at_capacity`.
  - Made equal-length prefix tie-breaking deterministic (`longest -> idle in-place -> most recent -> session ID`).
  - Added configurable `--table-sessions` (default `512`) and `--table-tokens` (default `16777216`), bound TCP listeners before loading the saved session table, and exported `tensorfold:session_table_sessions` / `tensorfold:session_table_tokens` in `/metrics`.
- **Mixed-workload throughput:** enabled `DSGB10_END_EARLY=1` (`END_EARLY=1` default) so finished streams close immediately without waiting for longer requests in the same batch.

### Core Recipe Harness & Upstream PR Integrations

- **Weights:** switched default checkpoint to [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`8108c1f4`, 510 GB, 96,085 tensors). Verified identical `config.json`, `tokenizer.json`, `engram_hashmap.bin` (`2405ae1d…`), and tensor inventory against 1017.
- **Engine fixes integrated:**
  - `#40` (`ajclark`): fix `+inf` Gumbel noise in `sample.cu` and `dspark.cu`.
  - `#19` (`grisetio`): apply `DSGB10_NORM_EXACT` in 9–16-row batch graphs when `DSGB10_EXACT_SOLO` is set.
  - `#10` (`SvangenStudios`): RoCE v2 GID lookup by IPv4 address fallback (including direct-mode opposite QPs).
- **Frontend features integrated:**
  - `#39` (`meanaverage`) + `#49` (`piresbruno`): `GET /metrics` (Prometheus / sparkDash counters, TTFT/prefill/queue/decode timings, in-flight context).
  - `#47` (`mfellner`): Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`), reconciled with `#49` so both OpenAI and Anthropic requests feed `/metrics`.
- **Operations & recipe harness:**
  - Added `DSGB10_KEY_FILE=none` support to `ds41f-4xgx10-switchless/engine/server/service.sh` for keyless LAN serving on port `8888`.
  - Added Mia's AI Lab top-level scripts: `start.sh` (200G RoCE switch), `start-switchless.sh` (direct ring), `stop.sh` (with open-request warning, log archiving, and process verification), `status.sh`, and `scripts/{config.sh,common.sh,local.sh.example,prepare-weights.sh}`.
