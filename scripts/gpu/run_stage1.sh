#!/usr/bin/env bash
# Stage 1 matrix: few-shot MMLU and HellaSwag, multi-turn short and long,
# prefix reuse on and off, three timing repeats. No agent harness.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
exec python3 scripts/stage1/run_stage1.py "$@"
