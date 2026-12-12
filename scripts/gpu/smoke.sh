#!/usr/bin/env bash
# Run a single matched Track A pair outside the experiment output directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ ! -x .conda/sglang-v0.1.5/bin/python ]]; then
  echo "Track A is missing. Run bash scripts/gpu/setup.sh A first." >&2
  exit 1
fi
# Preserve an explicitly disabled GPU during a dry run. env.sh defaults empty values to 0.
if [[ -z "${CUDA_VISIBLE_DEVICES-0}" ]]; then
  export CUDA_VISIBLE_DEVICES=-1
fi
source scripts/gpu/env.sh
export HOME="$PROJECT_ROOT/.cache/home"
exec "$PROJECT_ROOT/.conda/sglang-v0.1.5/bin/python" -m scripts.gpu.smoke "$@"
