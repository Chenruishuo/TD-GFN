#!/usr/bin/env bash
# Install the conda env for the hypergrid task (grid/).
# Verified configuration: python 3.10 + torch 2.5.1+cu124 (works on CPU too).
# Usage: bash setup/install_grid.sh [env_name]   (default env_name = gflownet-rl)
set -euo pipefail

ENV=${1:-gflownet-rl}

if ! command -v conda >/dev/null 2>&1; then
  echo "Error: conda not found on PATH. Install miniconda/anaconda first." >&2
  exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  echo "[grid] env '$ENV' already exists; will install/update into it."
else
  echo "[grid] creating conda env '$ENV' (python 3.10) ..."
  conda create -n "$ENV" -y python=3.10
fi

PYTHON="$(conda info --base)/envs/$ENV/bin/python"
PIP="$PYTHON -m pip install --quiet --root-user-action=ignore"

# torch 2.5.1 + CUDA 12.1. Grid task works on CPU too,
# but we install the CUDA build for consistency with the other envs.
echo "[grid] installing torch 2.5.1 ..."
$PIP torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

echo "[grid] installing remaining deps ..."
$PIP "numpy<2" scipy tqdm wandb matplotlib pandas networkx

echo
echo "[grid] done. Activate with:  conda activate $ENV"
