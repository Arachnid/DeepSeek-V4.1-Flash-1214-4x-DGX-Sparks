#!/usr/bin/env bash
# Show service status, /health, and live /metrics counters for DeepSeek-V4.1-Flash-1214.
#
# Usage: ./status.sh or TP_RANKS=8 ./status.sh
set -euo pipefail
case "${1:-}" in
  help|-h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
esac

# shellcheck source=scripts/common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/scripts/common.sh"
load_config
if [[ "$TP_RANKS" == 8 ]]; then
  check_fleet_consistency
  if [[ "$DRY_RUN" == 1 ]]; then
    log "DRY_RUN=1 — would check ranks 0-7 using $FLEET_FILE."
    exit 0
  fi
fi
export FLEET="$FLEET_FILE"

"$SERVICE_SH" status
if [[ "$VISION" == 1 && -n "$VISION_HOST" ]]; then
  vpid=$(vision_ssh "p=\$(cat '$VISION_REMOTE_DIR/run/vision.pid' 2>/dev/null) && kill -0 \"\$p\" 2>/dev/null && echo \"\$p\"" 2>/dev/null || true)
  if [[ -n "$vpid" ]]; then
    echo "vision: running on $VISION_HOST (pid $vpid, $(vision_addr), max_images=${VISION_MAX_IMAGES})"
  else
    echo "vision: NOT running (expected on $VISION_HOST at $(vision_addr))"
  fi
elif [[ -f "$SERVICE_ROOT/run/vision.pid" ]] && kill -0 "$(cat "$SERVICE_ROOT/run/vision.pid")" 2>/dev/null; then
  echo "vision: running (pid $(cat "$SERVICE_ROOT/run/vision.pid"), $(vision_addr), max_images=${VISION_MAX_IMAGES})"
elif [[ "$VISION" == 1 ]]; then
  echo "vision: NOT running (expected on $(vision_addr))"
fi
echo ""
echo "=== /metrics (http://127.0.0.1:${PORT}/metrics) ==="
curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/metrics" | grep -v '^#' || true
