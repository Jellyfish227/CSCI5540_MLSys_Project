#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env_modern.sh"
MODE="${1:-probe}"
shift || true
case "$MODE" in
  probe)  exec python3 "$PROJECT_ROOT/scripts/stage4/run_probe.py" "$@" ;;
  4b|stage4b)     exec python3 "$PROJECT_ROOT/scripts/stage4/run_stage4b.py" "$@" ;;
  4c|stage4c)     exec python3 "$PROJECT_ROOT/scripts/stage4/run_stage4c.py" "$@" ;;
  *)      echo "Usage: $0 {probe|4b|4c} [args...]"; exit 2 ;;
esac
