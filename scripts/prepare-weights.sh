#!/usr/bin/env bash
# Download DeepSeek-V4.1-Flash-1214 (510 GB), convert & verify rank0..3.dsw + Engram shards +
# engram_hashmap.bin, sync over the ConnectX-7 fabric to WORKER/WORKER2/WORKER3, and verify CRCs on
# every Spark.
#
# Usage: ./scripts/prepare-weights.sh
set -euo pipefail
# shellcheck source=scripts/common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
load_config
acquire_lifecycle_lock
check_fleet_consistency

for cmd in python3 rsync ssh sha256sum flock; do
  command -v "$cmd" >/dev/null 2>&1 || fail E_DEPS "Missing required command: $cmd"
done

if pgrep -x dsgb10_rank >/dev/null 2>&1; then
  fail E_BUSY "dsgb10_rank is currently running; stop the service (./stop.sh) before converting weights."
fi

ensure_built

B="$ENGINE_DIR/engine/build/weights"
ENGRAM_PACK="$ENGINE_DIR/engine/build/engram/engram_pack"
STAGING="$HOME/dsgb10/staging-${WEIGHTS_SUBDIR}"
HOSTS=(local "$WORKER" "$WORKER2" "$WORKER3")

mkdir -p "$CHECKPOINT_DIR" "$STAGING"

log "Downloading/verifying $HF_REPO @ $HF_REVISION into $CHECKPOINT_DIR ..."
if command -v hf >/dev/null 2>&1; then
  hf download "$HF_REPO" --revision "$HF_REVISION" --local-dir "$CHECKPOINT_DIR" --max-workers 8
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$HF_REPO" --revision "$HF_REVISION" --local-dir "$CHECKPOINT_DIR" --max-workers 8
else
  fail E_DEPS "Neither 'hf' nor 'huggingface-cli' found in PATH. Install huggingface_hub first."
fi

log "Planning tensor split and generating engram_hashmap.bin ..."
"$B/dsw_convert" --ckpt "$CHECKPOINT_DIR" --rank 0 --plan
python3 "$ENGINE_DIR/engine/engram/py/make_hashmap_stdlib.py" "$CHECKPOINT_DIR" "$STAGING/engram_hashmap.bin"

for r in 0 1 2 3; do
  h="${HOSTS[$r]}"
  run_on_rank "$r" "$h" "mkdir -p ~/dsgb10/bin ~/dsgb10/logs ~/dsgb10/service ~/dsgb10/weights/$WEIGHTS_SUBDIR ~/dsgb10/engram/$WEIGHTS_SUBDIR ~/dsgb10/spill"
  if [[ "$r" == 0 ]]; then
    cp -f "$STAGING/engram_hashmap.bin" "$HOME/dsgb10/engram/$WEIGHTS_SUBDIR/engram_hashmap.bin"
    cp -f "$B/dsw_load" "$HOME/dsgb10/bin/dsw_load"
  else
    rsync -a --partial --inplace -e "ssh -o BatchMode=yes" \
      "$STAGING/engram_hashmap.bin" "$h:~/dsgb10/engram/$WEIGHTS_SUBDIR/engram_hashmap.bin"
    rsync -a --partial --inplace -e "ssh -o BatchMode=yes" \
      "$B/dsw_load" "$h:~/dsgb10/bin/dsw_load"
  fi
done

converted=0
skipped=0
for r in 0 1 2 3; do
  h="${HOSTS[$r]}"
  if [[ "$FORCE_PREPARE" != 1 ]] && rank_manifest_ok "$r" "$h"; then
    log "--- Rank $r ($h): manifest and file sizes verified for $HF_REVISION (set FORCE_PREPARE=1 to rebuild) ---"
    skipped=$((skipped + 1))
    continue
  fi
  log "--- Rank $r ($h) ---"
  if [[ "$r" == 0 ]]; then
    wpath="$HOME/dsgb10/weights/$WEIGHTS_SUBDIR/rank0.dsw"
    edir="$HOME/dsgb10/engram/$WEIGHTS_SUBDIR"
    "$B/dsw_convert" --ckpt "$CHECKPOINT_DIR" --rank 0 --out "${wpath}.tmp"
    "$B/dsw_verify" --ckpt "$CHECKPOINT_DIR" --file "${wpath}.tmp" --threads 4
    "$ENGRAM_PACK" "$CHECKPOINT_DIR" "$STAGING" 0
    "$HOME/dsgb10/bin/dsw_load" "${wpath}.tmp" --verify-crc --rank 0
    mv -f "${wpath}.tmp" "$wpath"
    mv -f "$STAGING/engram-l1-r0of4.bin" "$edir/engram-l1-r0of4.bin"
    mv -f "$STAGING/engram-l14-r0of4.bin" "$edir/engram-l14-r0of4.bin"
  else
    wpath="$STAGING/rank${r}.dsw"
    "$B/dsw_convert" --ckpt "$CHECKPOINT_DIR" --rank "$r" --out "$wpath"
    "$B/dsw_verify" --ckpt "$CHECKPOINT_DIR" --file "$wpath" --threads 4
    "$ENGRAM_PACK" "$CHECKPOINT_DIR" "$STAGING" "$r"
    rsync -a --partial --inplace --info=progress2 -e "ssh -o BatchMode=yes" \
      "$wpath" "$h:~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.dsw.tmp"
    rsync -a --partial --inplace --info=progress2 -e "ssh -o BatchMode=yes" \
      "$STAGING/engram-l1-r${r}of4.bin" "$h:~/dsgb10/engram/$WEIGHTS_SUBDIR/engram-l1-r${r}of4.bin.tmp"
    rsync -a --partial --inplace --info=progress2 -e "ssh -o BatchMode=yes" \
      "$STAGING/engram-l14-r${r}of4.bin" "$h:~/dsgb10/engram/$WEIGHTS_SUBDIR/engram-l14-r${r}of4.bin.tmp"
    ssh -n -o BatchMode=yes "$h" "
      ~/dsgb10/bin/dsw_load ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.dsw.tmp --verify-crc --rank ${r} &&
      mv -f ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.dsw.tmp ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.dsw &&
      mv -f ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram-l1-r${r}of4.bin.tmp ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram-l1-r${r}of4.bin &&
      mv -f ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram-l14-r${r}of4.bin.tmp ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram-l14-r${r}of4.bin
    "
    rm -f "$wpath" "$STAGING/engram-l1-r${r}of4.bin" "$STAGING/engram-l14-r${r}of4.bin"
  fi
  run_on_rank "$r" "$h" "
    cat > ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.manifest.tmp <<MF
REPO=$HF_REPO
REVISION=$HF_REVISION
DSW_BYTES=\$(stat -c %s ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.dsw)
E1_BYTES=\$(stat -c %s ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram-l1-r${r}of4.bin)
E14_BYTES=\$(stat -c %s ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram-l14-r${r}of4.bin)
HM_BYTES=\$(stat -c %s ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram_hashmap.bin)
MF
    mv -f ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.manifest.tmp ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.manifest
  "
  converted=$((converted + 1))
done

ensure_cfmlp
log "Weight preparation complete: $converted rank(s) converted & CRC-verified, $skipped rank(s) already verified."
