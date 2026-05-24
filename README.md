# TD-GFN: Trajectory-Distilled GFlowNet

Official implementation of *Trajectory-Distilled GFlowNet* (ICML 2026).

## Method

TD-GFN is a proxy-free training framework for GFlowNets that operates entirely on offline trajectories. We extract dense edge-level rewards from offline data via inverse reinforcement learning, then guide policy training with DAG pruning and prioritized backward sampling. Gradient updates use only ground-truth terminal rewards, which prevents reward-model error propagation. Empirically TD-GFN converges 2–6× faster than proxy-based and proxy-free baselines.

The main TD-GFN algorithm lives in `mols/offline_mols.py` and is selected via `--obj=dac-fm` (the `dac-` prefix is a development-period name; this *is* TD-GFN). A QM-objective variant is `--obj=dac-qm`.

## Tasks

- `mols/` — sEH binding affinity (primary task)
- `grid/` — Hypergrid
- `bioseq/` — antimicrobial peptide design (AMP)

Note: the `recommend/` (MovieLens-1M) appendix experiment is not included in this open-source release.

## Quickstart (mols)

```bash
# Option A: pip
pip install -r mols/requirements.txt

# Option B: conda (recommended if matching CUDA via pyg wheels is finicky)
# conda env create -n mols -f mols/environment.yml   # if a per-task env file is added later

cd mols
WANDB_MODE=disabled bash run_main_td_gfn_fm.sh
```

`torch-scatter` and `torch-sparse` must match your torch + CUDA version. See <https://data.pyg.org/whl/> for matching wheels.

The `source activate mols` line in the run scripts assumes a conda env literally named `mols`. Adjust to your env name if different, or comment it out and use a pre-activated env.

## Reproducing paper experiments

All scripts live in `mols/`. Each kicks off the multi-seed sweep used in the paper. Use `WANDB_MODE=disabled` prefix or `wandb disabled` if you don't want to log to Weights & Biases.

| Paper experiment | Script |
|---|---|
| **TD-GFN main (FM objective)** | `mols/run_main_td_gfn_fm.sh` |
| TD-GFN with QM objective | `mols/run_td_gfn_qm.sh` |
| Ablation: FM with vs. without DAG mask | `mols/run_ablation_fm_mask.sh` |
| Ablation: online-origin multi-seed | `mols/run_ablation_online_origin.sh` |
| Baselines: CQL + IQL (bundled with TD-GFN main) | `mols/run_main_td_gfn_fm.sh` |
| Baselines: GAIL + BC imitation | `mols/run_imitation_gail_bc.sh` |
| Baseline: BraVE (simplified) | `mols/run_brave.sh` |
| Baseline: BraVE (full, with action branch + BC penalty) | `mols/run_brave_full.sh` |
| Baseline: Online proxy-guided GFlowNet | `mols/run_online.sh` |
| Baseline: QM-objective GFlowNet | `mols/run_qm.sh` |

For grid and bioseq tasks, see the per-task entry points (`grid/conservative.py`, `bioseq/offline_amp.py`).

## Data

Most data required by the mols task is already included under `mols/data/` and `mols/mask_data/` (offline trajectories, forward masks, pretrained proxy). The `1k` smoke-test slice lets you sanity-check training in ~2 minutes:

```bash
cd mols
WANDB_MODE=disabled python offline_mols.py \
  --obj=dac-fm --gail_reward_coef=1.0 --cuda=0 --seed=0 \
  --num_iterations=100 --data_size=1000
```

Larger / external datasets:

- **`mols/data/docked_mols.h5`** — only the gzipped form (`docked_mols.h5.gz`) is shipped; unzip if needed.
- **`grid/*.pt`** — 19 offline trajectory datasets (~600 MB total). If you cloned a release without these, host them externally and add a `download_data.sh`. (Skipping these means you cannot reproduce the grid task.)
- **`bioseq` Python dependencies** — `bioseq/lib/` imports `clamp_common_eval` and `design_bench` at module load. Install via `pip install clamp_common_eval design-bench`. The empty `bioseq/clamp-gen-data/`, `bioseq/design-bench/`, `bioseq/Rostlab/` directories in the source repo are placeholders and do **not** need to be cloned — `clamp-gen-data/data/dataset/*` is only used by `bioseq/new_data.py` (data preparation; skip if using the shipped `offline_dataset/offline_data*.pkl`). `Rostlab/` is the HuggingFace transformers cache directory, populated automatically at runtime.
- **`bioseq/offline_dataset/.../gail_weights_*.pth`** — pretrained GAIL/DAC discriminators *not* included. The bioseq DAC/GAIL objectives will retrain them from scratch on first run.

## Pretrained baselines (mols)

`mols/models/` (CQL/IQL/BC/DAC checkpoints) is *not* shipped. The baseline scripts retrain checkpoints on demand.

## Citation

```bibtex
@inproceedings{tdgfn2026,
  title     = {Trajectory-Distilled GFlowNet},
  author    = {<authors>},
  booktitle = {ICML},
  year      = {2026}
}
```

## License

Top-level MIT (see `LICENSE`). `bioseq/LICENSE.md` carries the upstream license for code derived from external bioseq projects.
