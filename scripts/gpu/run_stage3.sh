#!/usr/bin/env bash
# Stage 3 four-way controlled evaluation and age-cap ablation on pinned SGLang v0.1.5.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
exec python3 scripts/stage3/run_stage3.py "$@"
