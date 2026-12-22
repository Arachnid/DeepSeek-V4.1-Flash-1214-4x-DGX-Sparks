#!/usr/bin/env bash
# Stop the DeepSeek-V4.1-Flash-1214 service across all DGX Sparks, archive rank/frontend logs
# (keeping the newest LOG_KEEP archives), and verify no stray dsgb10_rank or dsfront processes remain.
# Auto-detects an active TP=8 service when TP_RANKS is not set.
#
# Usage:
#   ./stop.sh              Graceful stop (auto-detects TP=4 or TP=8; keeps sessions for next start)
#   ./stop.sh --forget     Stop and clear kept sessions on every rank
#   TP_RANKS=8 ./stop.sh   Explicitly stop/forget all eight ranks
#   DRY_RUN=1 ./stop.sh    Print plan without stopping
set -euo pipefail
case "${1:-}" in
  help|-h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
esac

# shellcheck source=scripts/common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/scripts/common.sh"
detect_active_tp_ranks
load_config
if [[ "$TP_RANKS" == 8 ]]; then
  check_fleet_consistency
fi
export FLEET="$FLEET_FILE"

FORGET=0
case "${1:-}" in
  "") ;;
  --forget) FORGET=1 ;;
  *) fail E_USAGE "Unknown argument '$1'. Usage: $0 [--forget]" ;;
esac

[[ -f "$FLEET_FILE" ]] \
  || fail E_CONFIG "Fleet file not found: $FLEET_FILE"

if [[ "$TP_RANKS" == 8 && "$DRY_RUN" == 1 ]]; then
  log "DRY_RUN=1 — would stop ranks 0-7 using $FLEET (forget=$FORGET), archive logs and verify shutdown."
  exit 0
fi

# Warn if any requests are currently running or waiting.
open=$(curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/metrics" 2>/dev/null \
  | awk '/^tensorfold:requests_(running|waiting) /{s+=$2} END{if(NR) print s}' || true)
if [[ -n "$open" && "$open" != 0 ]]; then
  warn W_OPEN "$open request(s) currently running or waiting on port $PORT."
fi

if [[ "$DRY_RUN" == 1 ]]; then
  forget_flag=""
  [[ "$FORGET" != 1 ]] || forget_flag=" --forget"
  log "DRY_RUN=1 — would run: FLEET=$FLEET $SERVICE_SH stop${forget_flag}, archive logs to $LOG_ARCHIVE_DIR, and verify ranks 0-$((TP_RANKS - 1)) clean."
  exit 0
fi

acquire_lifecycle_lock

stop_vision_encoder || true

stop_rc=0
if [[ "$FORGET" == 1 ]]; then
  "$SERVICE_SH" stop --forget 9>&- || stop_rc=$?
else
  "$SERVICE_SH" stop 9>&- || stop_rc=$?
fi
# service.sh stop exits 0 on stop or when already stopped; any nonzero exit is a real error.
[[ "$stop_rc" == 0 ]] || fail E_STOP "service.sh stop exited with code $stop_rc."

# Archive current logs from rank 0 (if present).
if [[ -d "$SERVICE_ROOT/logs" ]]; then
  mkdir -p "$LOG_ARCHIVE_DIR"
  archive="$LOG_ARCHIVE_DIR/ds41f-1214-$(date -u +%Y%m%dT%H%M%SZ)-$$.tar.gz"
  tar -czf "$archive.tmp" -C "$SERVICE_ROOT/logs" . 2>/dev/null && mv -f "$archive.tmp" "$archive" || rm -f "$archive.tmp"
  python3 - "$LOG_ARCHIVE_DIR" "$LOG_KEEP" <<'PY'
from pathlib import Path
import sys
archives = sorted(Path(sys.argv[1]).glob("ds41f-1214-*.tar.gz"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
for p in archives[int(sys.argv[2]):]:
    p.unlink()
PY
  log "Logs archived to $archive (newest $LOG_KEEP kept)."
fi

# Verify no stray dsgb10_rank or dsfront processes remain on any Spark (and every Spark answered).
left=""
unreachable=""
while read -r r host; do
  out=""
  rc=0
  out=$(run_on_rank "$r" "$host" 'pgrep -x dsgb10_rank || true; pgrep -x dsfront || true') || rc=$?
  if [[ "$rc" != 0 ]]; then
    unreachable+="rank${r}($host) "
  elif [[ -n "$out" ]]; then
    left+="rank${r}($host) "
  fi
done < <(all_ranks_ssh)
[[ -z "$unreachable" ]] || fail E_SSH "Could not verify shutdown on unreachable Spark(s): ${unreachable% }"
[[ -z "$left" ]] || fail E_STOP "Stray engine/frontend processes still running on: ${left% }"

log "Stopped cleanly across all $TP_RANKS Sparks."
