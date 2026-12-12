#!/usr/bin/env bash
# Recreate one GPU environment and fetch only its pinned inputs.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$(pwd -P)"
export UV_CACHE_DIR="$root/.cache/uv" UV_PYTHON_INSTALL_DIR="$root/.cache/python"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}" TMPDIR="$root/.cache/tmp"
mkdir -p "$TMPDIR"
if ! command -v uv >/dev/null; then
  echo "Install uv first (see README.md)." >&2
  exit 1
fi
case "${1:-}" in
  A)
    env_dir="$root/.conda/sglang-v0.1.5"
    pin=501f94444529bad2ea944a42c7c38deae986b827
    if [[ ! -d third_party/sglang/.git ]]; then
      git init -q third_party/sglang
    fi
    # An interrupted fetch can leave a valid Git directory with no checkout.
    if ! git -C third_party/sglang rev-parse --verify -q HEAD >/dev/null; then
      git -C third_party/sglang fetch --depth 1 https://github.com/sgl-project/sglang.git "$pin"
      git -C third_party/sglang checkout --detach "$pin"
    fi
    if [[ "$(git -C third_party/sglang rev-parse HEAD)" != "$pin" ]]; then
      echo "Please move the existing third_party/sglang checkout aside before setup." >&2
      exit 1
    fi
    [[ -x "$env_dir/bin/python" ]] || uv venv --python 3.11 "$env_dir"
    uv pip install --python "$env_dir/bin/python" -r env/track-a.lock -e 'third_party/sglang/python[srt]'
    "$env_dir/bin/python" scripts/gpu/prepare_benchmarks.py
    ;;
  B)
    env_dir="$root/.conda/sglang-modern"
    [[ -x "$env_dir/bin/python" ]] || uv venv --python 3.12 "$env_dir"
    uv pip install --python "$env_dir/bin/python" -r env/track-b.lock
    ;;
  *) echo 'Usage: bash scripts/gpu/setup.sh A|B' >&2; exit 2 ;;
esac
"$env_dir/bin/python" scripts/gpu/download_models.py --track "$1"
