#!/usr/bin/env bash
# Stage 2 controlled agent-workload sweeps against the pinned SGLang v0.1.5 server.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
exec python3 scripts/stage2/run_stage2.py "$@"
