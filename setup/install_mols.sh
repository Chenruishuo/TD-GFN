#!/usr/bin/env bash
# Install the conda env for the molecule design task (mols/).
# Verified configuration: python 3.10 + torch 2.5.1+cu124 + PyG 2.7 + rdkit-pypi.
# Usage: bash setup/install_mols.sh [env_name]   (default env_name = mols)
set -euo pipefail

ENV=${1:-mols}

if ! command -v conda >/dev/null 2>&1; then
  echo "Error: conda not found on PATH. Install miniconda/anaconda first." >&2
  exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  echo "[mols] env '$ENV' already exists; will install/update into it."
else
  echo "[mols] creating conda env '$ENV' (python 3.10) ..."
  conda create -n "$ENV" -y python=3.10
fi

PYTHON="$(conda info --base)/envs/$ENV/bin/python"
PIP="$PYTHON -m pip install --quiet --root-user-action=ignore"

# 1. torch 2.5.1 + CUDA 12.1
echo "[mols] installing torch 2.5.1 ..."
$PIP torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 2. Core deps. numpy is pinned <2 because rdkit-pypi was built against numpy 1.x ABI
#    and crashes on numpy 2.x (ImportError: _ARRAY_API not found).
echo "[mols] installing core deps ..."
$PIP "numpy<2" scipy pandas einops networkx tqdm psutil wandb h5py rdkit-pypi

# 3. PyG (pure-Python).
echo "[mols] installing torch_geometric ..."
$PIP torch_geometric

# 4. torch_scatter / torch_sparse CUDA-extension wheels from PyG's official wheel index.
#    cu124 matches the torch wheel installed above.
echo "[mols] installing torch_scatter / torch_sparse (PyG wheel index) ..."
$PIP torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.5.0+cu124.html

echo
echo "[mols] done. Activate with:  conda activate $ENV"
