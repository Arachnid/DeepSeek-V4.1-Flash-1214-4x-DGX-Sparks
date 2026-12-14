#!/usr/bin/env bash
# Show service status, /health, and live /metrics counters for DeepSeek-V4.1-Flash-1214.
#
# Usage: ./status.sh
set -euo pipefail
case "${1:-}" in
  help|-h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
esac

# shellcheck source=scripts/common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/scripts/common.sh"
load_config
export FLEET="$FLEET_FILE"

"$SERVICE_SH" status
if [[ -f "$HOME/dsgb10/service/run/vision.pid" ]] && kill -0 "$(cat "$HOME/dsgb10/service/run/vision.pid")" 2>/dev/null; then
  echo "vision: running (pid $(cat "$HOME/dsgb10/service/run/vision.pid"), 127.0.0.1:${VISION_PORT}, max_images=${VISION_MAX_IMAGES})"
elif [[ "$VISION" == 1 ]]; then
  echo "vision: NOT running (expected on 127.0.0.1:${VISION_PORT})"
fi
echo ""
echo "=== /metrics (http://127.0.0.1:${PORT}/metrics) ==="
curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/metrics" | grep -v '^#' || true
