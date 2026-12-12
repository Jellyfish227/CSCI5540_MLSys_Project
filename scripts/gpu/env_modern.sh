#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  echo "Run this script from Bash." >&2
  return 2
fi
# Source this file to activate the repo-local modern SGLang environment (Track B: Qwen3.5-9B)
# with ALL caches, wheels, kernels, models, and temporary files strictly inside this repo.
# Zero writes to ~/.
# Usage: source scripts/gpu/env_modern.sh

_ENV_MODERN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$(cd "$_ENV_MODERN_DIR/../.." && pwd)"

mkdir -p \
  "$PROJECT_ROOT/.cache/home_modern" \
  "$PROJECT_ROOT/.cache/conda_pkgs" \
  "$PROJECT_ROOT/.cache/pip" \
  "$PROJECT_ROOT/.cache/uv" \
  "$PROJECT_ROOT/.cache/huggingface/hub" \
  "$PROJECT_ROOT/.cache/torch" \
  "$PROJECT_ROOT/.cache/torch_inductor" \
  "$PROJECT_ROOT/.cache/triton" \
  "$PROJECT_ROOT/.cache/flashinfer" \
  "$PROJECT_ROOT/.cache/nv" \
  "$PROJECT_ROOT/.cache/xdg" \
  "$PROJECT_ROOT/.cache/sglang" \
  "$PROJECT_ROOT/.cache/numba" \
  "$PROJECT_ROOT/.cache/matplotlib" \
  "$PROJECT_ROOT/.cache/tmp" \
  "$PROJECT_ROOT/.conda"

export HOME="$PROJECT_ROOT/.cache/home_modern"
export CONDA_PKGS_DIRS="$PROJECT_ROOT/.cache/conda_pkgs"
export CONDA_ENVS_DIRS="$PROJECT_ROOT/.conda"
export CONDARC="$PROJECT_ROOT/.cache/condarc"
export PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip"
export UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv"
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
export HF_HUB_CACHE="$PROJECT_ROOT/.cache/huggingface/hub"
export HUGGINGFACE_HUB_CACHE="$PROJECT_ROOT/.cache/huggingface/hub"
export TORCH_HOME="$PROJECT_ROOT/.cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$PROJECT_ROOT/.cache/torch_inductor"
export TRITON_CACHE_DIR="$PROJECT_ROOT/.cache/triton"
export FLASHINFER_WORKSPACE_DIR="$PROJECT_ROOT/.cache/flashinfer"
export CUDA_CACHE_PATH="$PROJECT_ROOT/.cache/nv"
export XDG_CACHE_HOME="$PROJECT_ROOT/.cache/xdg"
export SGLANG_CACHE_DIR="$PROJECT_ROOT/.cache/sglang"
export NUMBA_CACHE_DIR="$PROJECT_ROOT/.cache/numba"
export MPLCONFIGDIR="$PROJECT_ROOT/.cache/matplotlib"
export TMPDIR="$PROJECT_ROOT/.cache/tmp"

# Ensure local server traffic never goes through any proxy.
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost,::1}"
export no_proxy="${no_proxy:-127.0.0.1,localhost,::1}"

# Default to GPU 0 (override with CUDA_VISIBLE_DEVICES=...).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1

if [[ -d "$PROJECT_ROOT/.conda/sglang-modern/bin" ]]; then
  export CONDA_PREFIX="$PROJECT_ROOT/.conda/sglang-modern"
  export PATH="$PROJECT_ROOT/.conda/sglang-modern/bin:$PATH"
fi
