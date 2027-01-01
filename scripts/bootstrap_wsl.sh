#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="${SARSIM_VENV:-$HOME/.venvs/sarsim}"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
export UV_LINK_MODE=copy

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv not found on PATH after installation" >&2
    exit 1
fi

uv python install 3.12

mkdir -p "$(dirname "$VENV_DIR")" "$UV_CACHE_DIR"
if [ ! -x "$VENV_DIR/bin/python" ]; then
    uv venv --python 3.12 "$VENV_DIR"
fi

cd "$REPO_ROOT"
UV_PROJECT_ENVIRONMENT="$VENV_DIR" uv sync --extra dev --link-mode=copy

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found in WSL2 environment" >&2
    exit 1
fi

GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "GPU: $GPU_INFO"
if [[ "$GPU_INFO" != *"RTX 5080"* ]]; then
    echo "ERROR: Expected RTX 5080 in nvidia-smi output, got: $GPU_INFO" >&2
    exit 1
fi

"$VENV_DIR/bin/python" -c "import sarkit, sarpy; print('sarkit', sarkit.__version__, 'sarpy', sarpy.__version__)"

echo "STATUS OK"
