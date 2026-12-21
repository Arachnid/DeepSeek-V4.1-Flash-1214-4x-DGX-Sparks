#!/usr/bin/env bash
# Download the checkpoint, convert and CRC-check each rank's weights, and distribute
# the Engram shards and hash map to all workers.
#
# Usage: [TP_RANKS=4|8] ./scripts/prepare-weights.sh
set -euo pipefail
# shellcheck source=scripts/common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
load_config
check_fleet_consistency
if [[ "$TP_RANKS" == 8 && "$DRY_RUN" == 1 ]]; then
  log "DRY_RUN=1 — would prepare ranks 0-7 in $WEIGHTS_SUBDIR with $ENGINE_BUILD_DIR."
  exit 0
fi
check_spark8
acquire_lifecycle_lock

for cmd in python3 rsync ssh sha256sum flock; do
  command -v "$cmd" >/dev/null 2>&1 || fail E_DEPS "Missing required command: $cmd"
done

if pgrep -x dsgb10_rank >/dev/null 2>&1; then
  fail E_BUSY "dsgb10_rank is currently running; stop the service (./stop.sh) before converting weights."
fi

ensure_built

B="$ENGINE_DIR/$ENGINE_BUILD_DIR/weights"
ENGRAM_PACK="$ENGINE_DIR/$ENGINE_BUILD_DIR/engram/engram_pack"
STAGING="$HOME/dsgb10/staging-${WEIGHTS_SUBDIR}"
LOAD_BIN=dsgb10/bin/dsw_load
if [[ "$TP_RANKS" == 8 ]]; then
  LOAD_BIN=dsgb10/bin-tp8/dsw_load
fi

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

for ((r=0; r<TP_RANKS; r++)); do
  h="${RANK_HOSTS[r]}"
  dirs="~/dsgb10/bin ~/dsgb10/logs ~/dsgb10/service ~/dsgb10/spill"
  if [[ "$TP_RANKS" == 8 ]]; then
    dirs="~/dsgb10/bin-tp8 $FLEET_LOG_DIR $FLEET_SERVICE_DIR $(fleet_rank "$(fleet_get "RANK${r}_SPILL")" "$r")"
  fi
  run_on_rank "$r" "$h" "mkdir -p $dirs ~/dsgb10/weights/$WEIGHTS_SUBDIR ~/dsgb10/engram/$WEIGHTS_SUBDIR"
  if [[ "$r" == 0 ]]; then
    cp -f "$STAGING/engram_hashmap.bin" "$HOME/dsgb10/engram/$WEIGHTS_SUBDIR/engram_hashmap.bin"
    cp -f "$B/dsw_load" "$HOME/$LOAD_BIN"
  else
    rsync -a --partial --inplace -e "ssh -o BatchMode=yes" \
      "$STAGING/engram_hashmap.bin" "$h:~/dsgb10/engram/$WEIGHTS_SUBDIR/engram_hashmap.bin"
    rsync -a --partial --inplace -e "ssh -o BatchMode=yes" \
      "$B/dsw_load" "$h:~/$LOAD_BIN"
  fi
done

converted=0
skipped=0
for ((r=0; r<TP_RANKS; r++)); do
  h="${RANK_HOSTS[r]}"
  if [[ "$FORCE_PREPARE" != 1 ]] && rank_manifest_ok "$r" "$h"; then
    log "--- Rank $r ($h): manifest and file sizes verified for $HF_REVISION (set FORCE_PREPARE=1 to rebuild) ---"
    skipped=$((skipped + 1))
    continue
  fi
  log "--- Rank $r ($h) ---"
  e1="engram-l1-r${r}of${TP_RANKS}.bin"
  e14="engram-l14-r${r}of${TP_RANKS}.bin"
  if [[ "$r" == 0 ]]; then
    wpath="$HOME/dsgb10/weights/$WEIGHTS_SUBDIR/rank0.dsw"
    edir="$HOME/dsgb10/engram/$WEIGHTS_SUBDIR"
    "$B/dsw_convert" --ckpt "$CHECKPOINT_DIR" --rank 0 --out "${wpath}.tmp"
    "$B/dsw_verify" --ckpt "$CHECKPOINT_DIR" --file "${wpath}.tmp" --threads 4
    "$ENGRAM_PACK" "$CHECKPOINT_DIR" "$STAGING" 0
    "$HOME/$LOAD_BIN" "${wpath}.tmp" --verify-crc --rank 0
    mv -f "${wpath}.tmp" "$wpath"
    mv -f "$STAGING/$e1" "$edir/$e1"
    mv -f "$STAGING/$e14" "$edir/$e14"
  else
    wpath="$STAGING/rank${r}.dsw"
    "$B/dsw_convert" --ckpt "$CHECKPOINT_DIR" --rank "$r" --out "$wpath"
    "$B/dsw_verify" --ckpt "$CHECKPOINT_DIR" --file "$wpath" --threads 4
    "$ENGRAM_PACK" "$CHECKPOINT_DIR" "$STAGING" "$r"
    rsync -a --partial --inplace --info=progress2 -e "ssh -o BatchMode=yes" \
      "$wpath" "$h:~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.dsw.tmp"
    rsync -a --partial --inplace --info=progress2 -e "ssh -o BatchMode=yes" \
      "$STAGING/$e1" "$h:~/dsgb10/engram/$WEIGHTS_SUBDIR/$e1.tmp"
    rsync -a --partial --inplace --info=progress2 -e "ssh -o BatchMode=yes" \
      "$STAGING/$e14" "$h:~/dsgb10/engram/$WEIGHTS_SUBDIR/$e14.tmp"
    ssh -n -o BatchMode=yes "$h" "
      ~/$LOAD_BIN ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.dsw.tmp --verify-crc --rank ${r} &&
      mv -f ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.dsw.tmp ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.dsw &&
      mv -f ~/dsgb10/engram/$WEIGHTS_SUBDIR/$e1.tmp ~/dsgb10/engram/$WEIGHTS_SUBDIR/$e1 &&
      mv -f ~/dsgb10/engram/$WEIGHTS_SUBDIR/$e14.tmp ~/dsgb10/engram/$WEIGHTS_SUBDIR/$e14
    "
    rm -f "$wpath" "$STAGING/$e1" "$STAGING/$e14"
  fi
  run_on_rank "$r" "$h" "
    cat > ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.manifest.tmp <<MF
REPO=$HF_REPO
REVISION=$HF_REVISION
DSW_BYTES=\$(stat -c %s ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.dsw)
E1_BYTES=\$(stat -c %s ~/dsgb10/engram/$WEIGHTS_SUBDIR/$e1)
E14_BYTES=\$(stat -c %s ~/dsgb10/engram/$WEIGHTS_SUBDIR/$e14)
HM_BYTES=\$(stat -c %s ~/dsgb10/engram/$WEIGHTS_SUBDIR/engram_hashmap.bin)
MF
    mv -f ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.manifest.tmp ~/dsgb10/weights/$WEIGHTS_SUBDIR/rank${r}.manifest
  "
  converted=$((converted + 1))
done

ensure_cfmlp
log "Weight preparation complete: $converted rank(s) converted & CRC-verified, $skipped rank(s) already verified."
