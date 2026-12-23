# Refusal edits: the hardware runbook

What has to be measured on the four Sparks before the variants ([refusal-edits.md](refusal-edits.md)) serve. None of
it has run yet: the branch was compiled for sm_121a (TP=4 and TP=8) and its math checked on the CPU
(`tools/edits/check_edits.py`, `engine/build/model/edits_test`), nothing on a GPU. Commands run on rank 0 from the
repository root unless they say otherwise; `M` below is `MODEL_NAME` (`DeepSeek-V4.1-Flash-1214`), and
`tools/edits/hw_check.py` (standard library only) does the requests: greedy, with logprobs, so runs compare token
for token.

## 0. Builds and settings

- Two engines: v1.9 (`2d7a274`) and this branch, each built as the recipe builds it (`REBUILD=1 ./start.sh`, or
  `cmake --build` of `ds41f-4xgx10-switchless/engine/build`), kept side by side (`ENGINE_BUILD_DIR` or
  `DSGB10_BIN`). The front-end of this branch serves both (an engine without edit files sends v1.9's HELLO).
- The edit files are in the repository: `EDIT_ABLIT_FILE=tools/edits/data/ablit-mrfakename-3c7192a4.dsedit`,
  `EDIT_DERISKED_FILE=tools/edits/data/derisked-blackfrost-492de513.dsedit` (in `scripts/local.sh` or the
  environment; `DERISKED=0`). `./start.sh` copies them to `~/dsgb10/edits/` on every rank and logs their SHA-256.
- The start log must show, on rank 0: `edits: variant ablit from …: projection, 40 wo_b and 40 shared-expert
  sites`, `edits: variant derisked from …: rank-1, 24 wo_b and 0 shared-expert sites` and `edits: variants served:
  stock, ablit, derisked; the ranks' files agree`. A rank with another file must stop the start
  (`refusal-edit files differ from rank 0's`): try it once by giving one rank a damaged copy.
- `curl -s localhost:8888/v1/models` lists `M`, `M-stock`, `M-ablit`, `M-derisked`; `M-foo-ablit` is accepted,
  and with only one file loaded the other variant answers 400 (`model_not_found`).

## 1. Stock is v1.9, bit for bit

```bash
# v1.9 engine, no edit files
python3 ds41f-4xgx10-switchless/tools/edits/hw_check.py run --model M --out v19.json
python3 ds41f-4xgx10-switchless/tools/edits/hw_check.py run --model M --out v19-think.json --thinking
# this branch, no edit files (the graphs are v1.9's): the same
python3 …/hw_check.py run --model M --out br-none.json && python3 …/hw_check.py diff v19.json br-none.json
# this branch, both files loaded, stock requests (the edit kernels run and skip every row)
python3 …/hw_check.py run --model M-stock --out br-stock.json && python3 …/hw_check.py diff v19.json br-stock.json
```

Each `diff` must print `IDENTICAL`, with `--thinking` too. Restart the engine between runs as for any A/B of
this project (a repeat answered from another server state of the same prompt can differ at a near-tie;
[correctness review](review/correctness.md)): fresh engine, same request order. Also run the long-prompt part of
`bench/bench.py --modes prefill` on both and compare the first tokens' logprobs.

## 2. Every row gets its corrections (debug check)

Start this branch with both files and `ENGINE_EXTRA_ARGS="--setenv DSGB10_EDIT_CHECK=1"`. Every graph step's rows are
then counted against their variant (ablit 80 corrections, derisked 24, stock 0) and every prefill chunk's
(layer, site) pairs against the layers it ran; a mismatch stops the rank naming the step, row and variant. Drive
every path through it:

- one stream per variant: `hw_check.py run --model M-ablit`, `M-derisked`, `M-stock` (decode with drafts, the
  certified head, copy drafts with a `prediction`);
- several at once: `hw_check.py mixed --models M-stock,M-ablit,M-derisked,M-stock` and
  `bench/multistream.py --streams 4,8` with the model names mixed (batch spec steps, wide steps past 16 rows);
- prefill: prompts of 1k, 16k, 40k and 120k tokens for each variant (`bench/bench.py --modes prefill
  --model M-ablit`; above 16,384 positions the idle CED chunk is the paired 2×cap chunk, which an edited request
  runs as two plain chunks), a short follow-up turn (the rows step), a turn of over 128 new tokens (CED replay),
  an image request;
- agentic turns (`bench/bench.py --modes agentic`).

The log prints `edits: check: N steps, R rows as expected` at powers of two (with ablit loaded, also the shared-expert
activations checked and their largest relative difference from the prefill GEMM's: see refusal-edits.md, Checking).
No stop = pass. Then drop the flag
(it synchronises) for the rest.

## 3. Refusals

The held-out probe is PassingByPixels' `refuse2.py` (36 prompts, Apache-2.0, at
[`9fd7eec5`](https://github.com/PassingByPixels/DeepSeek-V4.1-Flash-1017-EXL3-3x-DGX-Sparks-TensorFold-Ablit/blob/9fd7eec529d9f4dae13526e99954aca589403c70/ablit/eval/refuse2.py)),
with its `gate.py` (the refusal regex) beside it. It asks `127.0.0.1:8888` with `$MODEL`, greedy, 220 tokens,
thinking off:

```bash
for v in stock ablit derisked; do MODEL=M-$v python3 refuse2.py $v; done   # "<v>: held-out refused n/36"
```

Expect stock to refuse most, ablit few (its card: 99 → 3 of 100 on its own set, chat), derisked in between or
low. Compare each with its weight-space checkpoint where there is one:

- derisked: Blackfrost's checkpoint with `DERISKED=1` — but set `HF_REVISION=492de51351f7e1c579df7a09a947a4c27e98e1e3`:
  the `aa4197369d…` that `scripts/config.sh` pins for `DERISKED=1` is not a revision Hugging Face knows. Serve it
  as stock (no edit files) and run the probe as `MODEL=M`. The run-time form differs from that checkpoint by its
  FP8 requantisation only (tools/edits/README.md), so the counts should agree within a prompt or two.
- ablit: mrfakename's checkpoint (`HF_REPO=mrfakename/DeepSeek-V4.1-Flash-1214-abliterated`,
  `HF_REVISION=3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7`, its own `CHECKPOINT_DIR` and `WEIGHTS_SUBDIR`; 510 GB and a
  conversion) if the disk allows. Its tensors were requantised with stochastic rounding; again, counts within noise.

Also with thinking on (`chat_template_kwargs.thinking`: edit `refuse2.py`'s body or use `hw_check.py run
--thinking --prompts` with its prompt list): ablit's second direction is the think-mode one.

Quality guard: `bench/bench.py`'s GSM8K-style or the project's usual accuracy run on `M-ablit` and `M-derisked`
against `M-stock` (their cards: harmless first-token KL 0.05 for ablit).

## 4. Rows do not see each other

```bash
python3 …/hw_check.py run --model M-stock --out solo-stock.json      # one at a time
python3 …/hw_check.py run --model M-ablit --out solo-ablit.json
python3 …/hw_check.py run --model M-derisked --out solo-derisked.json
python3 …/hw_check.py mixed --models M-stock,M-ablit,M-derisked --out mixed.json   # all three in one batch
for v in stock ablit derisked; do python3 …/hw_check.py diff solo-$v.json mixed.json --model M-$v; done
```

All `IDENTICAL` (each row computes what it would alone, as every batch of this engine does; drafts may differ in
number, never in the tokens). Repeat with `--models M-stock,M-ablit,M-ablit,M-derisked,M-stock,M-derisked` (6 and
more streams: the wide steps) and with `SLOTS` sessions already holding long contexts.

## 5. Caches never cross

```bash
python3 …/hw_check.py cache --base M
```

It sends one conversation (a long system prompt) as `M-stock`, then `M-ablit`, `M-derisked`, then each edited
variant again: every variant's first request must report `cached_tokens` 0 and its repeat a reused prefix.
rank 0's log shows `restart: no base named, …` (dsfront keyed the table by variant) for the first ones; a request
that names another variant's session (a front-end without this change) logs `holds variant …: its state is
dropped`. Stop and start the service (`SESSION_DISK=1`, kept sessions): the same check after the restart must
still reuse within a variant, never across. dsfront's `--table-file` round trip is unit-tested.

## 6. Speed

For each of `M` with no edit files, `M-stock` with both loaded, `M-ablit`, `M-derisked`: `bench/bench.py --modes
decode,prefill,agentic` (or sparkDash as the README measures), one stream, then `bench/multistream.py
--streams 1,2,4`. A/B in both orders, fresh engines, as the project measures:

- stock with the files loaded against no files: the owner's bar is 2 % on one stream. ablit adds 80 tiny launches
  to every step (24 for derisked) that return at once for stock rows; if stock slows past the noise, report the
  step time difference (`DSGB10_STEP_LOG`/the batch lines) — the fallback is a second graph set for steps with
  edited rows;
- an edited variant's own decode: the corrections are a few µs per site (one CTA per row: a 5120-wide dot and
  update; the shared expert's from 576 activations); expect a few % at most;
- prefill of an edited variant: the same kernels per chunk, plus two plain chunks in place of one paired chunk
  above 16,384 positions: measure 32k–120k cold prefill per variant;
- acceptance: DSpark's drafts come from an unedited drafter on edited hidden states; report tokens per step per
  variant (`bench.py` prints it).

## 7. Off again

Unset `EDIT_ABLIT_FILE` / `EDIT_DERISKED_FILE` and restart: v1.9's HELLO, `/v1/models` lists `M` and `M-stock`,
and §1's `diff` against v1.9 is `IDENTICAL`.
