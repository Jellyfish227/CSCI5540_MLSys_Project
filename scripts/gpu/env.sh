#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  echo "Run this script from Bash." >&2
  return 2
fi
# Source this file to activate the repo-local SGLang v0.1.5 environment with
# all caches, models, and temporary files confined inside this repository.
# Usage: source scripts/gpu/env.sh

_ENV_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$(cd "$_ENV_SCRIPT_DIR/../.." && pwd)"

mkdir -p \
  "$PROJECT_ROOT/.cache/home" \
  "$PROJECT_ROOT/.cache/conda_pkgs" \
  "$PROJECT_ROOT/.cache/pip" \
  "$PROJECT_ROOT/.cache/huggingface/hub" \
  "$PROJECT_ROOT/.cache/torch" \
  "$PROJECT_ROOT/.cache/triton" \
  "$PROJECT_ROOT/.cache/nv" \
  "$PROJECT_ROOT/.cache/xdg" \
  "$PROJECT_ROOT/.cache/tiktoken" \
  "$PROJECT_ROOT/.cache/numba" \
  "$PROJECT_ROOT/.cache/tmp" \
  "$PROJECT_ROOT/.conda"

export CONDA_PKGS_DIRS="$PROJECT_ROOT/.cache/conda_pkgs"
export CONDA_ENVS_DIRS="$PROJECT_ROOT/.conda"
export CONDARC="$PROJECT_ROOT/.cache/condarc"
export PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip"
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
export HF_HUB_CACHE="$PROJECT_ROOT/.cache/huggingface/hub"
export HUGGINGFACE_HUB_CACHE="$PROJECT_ROOT/.cache/huggingface/hub"
export TORCH_HOME="$PROJECT_ROOT/.cache/torch"
export TRITON_CACHE_DIR="$PROJECT_ROOT/.cache/triton"
export CUDA_CACHE_PATH="$PROJECT_ROOT/.cache/nv"
export XDG_CACHE_HOME="$PROJECT_ROOT/.cache/xdg"
export TIKTOKEN_CACHE_DIR="$PROJECT_ROOT/.cache/tiktoken"
export NUMBA_CACHE_DIR="$PROJECT_ROOT/.cache/numba"
export MPLCONFIGDIR="$PROJECT_ROOT/.cache/matplotlib"
export VLLM_CACHE_ROOT="$PROJECT_ROOT/.cache/vllm"
export TMPDIR="$PROJECT_ROOT/.cache/tmp"

# Ensure local server traffic never goes through the HTTP proxy.
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost,::1}"
export no_proxy="${no_proxy:-127.0.0.1,localhost,::1}"

# Default to a single GPU (TP=1) so Stage 1 GPU recording picks one device.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"

if [[ -d "$PROJECT_ROOT/.conda/sglang-v0.1.5/bin" ]]; then
  export CONDA_PREFIX="$PROJECT_ROOT/.conda/sglang-v0.1.5"
  export PATH="$PROJECT_ROOT/.conda/sglang-v0.1.5/bin:$PATH"
fi
