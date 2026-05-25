#!/usr/bin/env bash
# Install the conda env for the biological sequence task (bioseq/).
# Verified configuration: python 3.10 + torch 2.5.1+cu124 + biopython 1.84.
# Pulls two GitHub forks (design-bench, clamp-gen-data) — both required by upstream lib code.
# Usage: bash setup/install_bioseq.sh [env_name]   (default env_name = bioseq)
set -euo pipefail

ENV=${1:-bioseq}

if ! command -v conda >/dev/null 2>&1; then
  echo "Error: conda not found on PATH. Install miniconda/anaconda first." >&2
  exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  echo "[bioseq] env '$ENV' already exists; will install/update into it."
else
  echo "[bioseq] creating conda env '$ENV' (python 3.10) ..."
  conda create -n "$ENV" -y python=3.10
fi

PYTHON="$(conda info --base)/envs/$ENV/bin/python"
PIP="$PYTHON -m pip install --quiet --root-user-action=ignore"

# 1. torch 2.5.1 + CUDA 12.1
echo "[bioseq] installing torch 2.5.1 ..."
$PIP torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 2. Core deps + transformers (ProtT5/AlBert oracle features), tensorboard (lib/logging),
#    scikit-learn (design-bench dep), httpx[socks] (in case env has a SOCKS proxy).
echo "[bioseq] installing core deps ..."
$PIP "numpy<2" scipy pandas tqdm wandb h5py tensorboard scikit-learn transformers polyleven "httpx[socks]"

# 3. biopython 1.84: clamp-gen-data imports Bio.Blast.Applications which was removed in 1.85.
echo "[bioseq] installing biopython 1.84 (1.85+ removes Bio.Blast.Applications) ..."
$PIP "biopython==1.84"

# 4. git-lfs (from conda-forge) — required to clone clamp-gen-data which stores oracle weights as LFS objects.
echo "[bioseq] installing git-lfs from conda-forge into env ..."
conda install -n "$ENV" -y -c conda-forge git-lfs
GIT_LFS="$(conda info --base)/envs/$ENV/bin/git-lfs"
PATH="$(conda info --base)/envs/$ENV/bin:$PATH" "$GIT_LFS" install >/dev/null

# 5. design-bench (MJ10 fork). Its setup.py pins torch==1.9.0; install with --no-deps and
#    rely on the env's torch + manually-installed sklearn/transformers.
echo "[bioseq] installing design-bench (MJ10 fork, --no-deps) ..."
$PIP --no-deps "git+https://github.com/MJ10/design-bench.git"

# 6. clamp-common-eval (MJ10 fork). Clone separately so we can:
#    (a) pull LFS oracle weights, and
#    (b) patch setup.py to include subpackages (frame_dataset/, oracles/) that the
#        upstream setup.py's `packages=['clamp_common_eval']` misses.
echo "[bioseq] cloning + patching clamp-gen-data ..."
TMP=$(mktemp -d)
PATH="$(conda info --base)/envs/$ENV/bin:$PATH" \
  git clone --quiet https://github.com/MJ10/clamp-gen-data.git "$TMP/clamp-gen-data"

# Patch setup.py to use find_packages so subdirs are installed too
"$PYTHON" - <<'PY'
import re, pathlib, sys, os
p = pathlib.Path(os.environ['TMP']) / 'clamp-gen-data' / 'setup.py'
src = p.read_text()
src = src.replace(
    "packages=['clamp_common_eval']",
    "packages=['clamp_common_eval', 'clamp_common_eval.frame_dataset', 'clamp_common_eval.oracles']",
)
p.write_text(src)
PY
TMP="$TMP" $PIP "$TMP/clamp-gen-data"
rm -rf "$TMP"

echo
echo "[bioseq] done. Activate with:  conda activate $ENV"
echo
echo "First run downloads ~5GB of ProtT5/AlBert embeddings from HuggingFace."
