#!/usr/bin/env bash
# Launch the pinned SGLang server for one Stage 1 condition.
# reuse_on_lpm keeps the default schedule_heuristic=lpm.
# reuse_off adds --model-mode no-cache. Decode KV stays in token_to_kv_pool.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: launch_server.sh CONDITION LOG_PATH [PORT] [MODEL_PATH] [PYTHON]" >&2
  exit 2
fi

condition=$1
log_path=$2
port=${3:-30000}
model_path=${4:-meta-llama/Llama-2-7b-chat-hf}
python_bin=${5:-python}

case "$condition" in
  reuse_on_lpm)
    ;;
  reuse_off)
    ;;
  *)
    echo "Stage 1 launches reuse_on_lpm or reuse_off. Refusing condition: $condition" >&2
    exit 2
    ;;
esac

mkdir -p "$(dirname "$log_path")"
cmd=("$python_bin" -m sglang.launch_server --model-path "$model_path" --port "$port")
if [[ "$condition" == "reuse_off" ]]; then
  cmd+=(--model-mode no-cache)
fi

"${cmd[@]}" 2>&1 | tee -a "$log_path"
exit "${PIPESTATUS[0]}"
