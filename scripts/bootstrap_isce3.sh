#!/usr/bin/env bash
set -euo pipefail

MINICONDA_DIR="${SARSIM_MINICONDA_DIR:-$HOME/miniconda3}"
ENV_NAME="${SARSIM_ISCE3_ENV:-isce3_env}"
ENV_DIR="$MINICONDA_DIR/envs/$ENV_NAME"
ALLOW_CPU_FALLBACK=0
FORCE_CPU=0

for arg in "$@"; do
    case "$arg" in
        --allow-cpu-fallback) ALLOW_CPU_FALLBACK=1 ;;
        --cpu-only) FORCE_CPU=1 ;;
        *)
            echo "Usage: $0 [--allow-cpu-fallback] [--cpu-only]" >&2
            exit 2
            ;;
    esac
done

echo "========================================================================"
echo "EXPORT CONTROL NOTICE: ISCE3 (Apache-2.0) is classified as US EAR99 NLR"
echo "(No License Required for most destinations). Verify applicable US export"
echo "control regulations before redistribution or cross-border deployment."
echo "========================================================================"

if [ ! -x "$MINICONDA_DIR/bin/conda" ]; then
    echo "Installing user-space Miniconda into $MINICONDA_DIR (no sudo)..."
    INSTALLER="$(mktemp -p "$HOME" miniconda_installer_XXXXXX.sh)"
    trap 'rm -f "$INSTALLER"' EXIT
    curl -fsSL "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh" -o "$INSTALLER"
    bash "$INSTALLER" -b -p "$MINICONDA_DIR"
    rm -f "$INSTALLER"
    trap - EXIT
else
    echo "Miniconda already present at $MINICONDA_DIR"
fi

CONDA="$MINICONDA_DIR/bin/conda"
export CONDA_NO_PLUGINS=false

echo "Configuring strict conda-forge priority and libmamba solver..."
"$CONDA" config --set channel_priority strict
if "$CONDA" info --json | grep -q '"solver": "libmamba"' || "$CONDA" config --show solver 2>/dev/null | grep -q 'libmamba'; then
    "$CONDA" config --set solver libmamba
else
    "$CONDA" config --set solver libmamba || {
        echo "Installing conda-libmamba-solver from conda-forge..."
        "$CONDA" install -y --override-channels -c conda-forge conda-libmamba-solver
        "$CONDA" config --set solver libmamba
    }
fi

install_spec() {
    local py_ver="$1"
    local pkg="$2"
    echo "Attempting: conda create -y -n $ENV_NAME --override-channels -c conda-forge python=$py_ver $pkg"
    "$CONDA" create -y -n "$ENV_NAME" --solver=libmamba --override-channels -c conda-forge "python=$py_ver" "$pkg" numpy scipy
}

INSTALLED_PKG=""
if [ "$FORCE_CPU" -eq 0 ]; then
    CUDA_OK=0
    for py_ver in 3.12 3.11; do
        if [ -d "$ENV_DIR" ]; then
            rm -rf "$ENV_DIR"
        fi
        ERR_LOG="$(mktemp -p "$HOME" isce3_cuda_err_XXXXXX.log)"
        if install_spec "$py_ver" "isce3-cuda" 2>"$ERR_LOG"; then
            echo "Installed isce3-cuda with Python $py_ver"
            rm -f "$ERR_LOG"
            INSTALLED_PKG="isce3-cuda"
            CUDA_OK=1
            break
        else
            echo "ERROR: isce3-cuda failed for Python $py_ver. Exact stderr:" >&2
            cat "$ERR_LOG" >&2
            rm -f "$ERR_LOG"
        fi
    done

    if [ "$CUDA_OK" -eq 0 ]; then
        if [ "$ALLOW_CPU_FALLBACK" -eq 1 ]; then
            echo "WARNING: Falling back to CPU-only 'isce3' package (--allow-cpu-fallback)." >&2
        else
            echo "ERROR: isce3-cuda installation failed; re-run with --allow-cpu-fallback or --cpu-only to test CPU isce3." >&2
            exit 1
        fi
    fi
fi

if [ -z "$INSTALLED_PKG" ]; then
    for py_ver in 3.12 3.11; do
        if [ -d "$ENV_DIR" ]; then
            rm -rf "$ENV_DIR"
        fi
        if install_spec "$py_ver" "isce3"; then
            echo "Installed CPU isce3 with Python $py_ver"
            INSTALLED_PKG="isce3"
            break
        fi
    done
fi

if [ -z "$INSTALLED_PKG" ]; then
    echo "ERROR: Failed to install both isce3-cuda and CPU isce3." >&2
    exit 1
fi

echo "Verifying $ENV_DIR/bin/python..."
"$ENV_DIR/bin/python" -c "import isce3; print('isce3_version:', isce3.__version__, 'has_cuda:', hasattr(isce3, 'cuda'))"
"$ENV_DIR/bin/python" -c "import isce3; print(isce3.__version__, hasattr(isce3, 'cuda'))"
echo "ISCE3_PACKAGE=$INSTALLED_PKG"
echo "ISCE3_PYTHON=$ENV_DIR/bin/python"
echo "EXPORT_CONTROL=US_EAR99_NLR"
