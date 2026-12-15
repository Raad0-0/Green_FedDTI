# Green-FedDTI: Energy-Aware, Parameter-Efficient Federated Fine-Tuning for Multimodal Drug Sensitivity Prediction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

Official implementation for **Green-FedDTI**, an energy-aware federated
learning framework for multimodal drug sensitivity prediction
(ln IC50), by Raad Al Ahnaf with Prof. Dr. Md. Motaharul Islam
(Faculty Supervisor).

## Paper

The manuscript is maintained on Overleaf and is not tracked in this
repository: [paper (Google Drive)](https://drive.google.com/drive/folders/1NRcnfOAU0P1oH1TINTNQjwL9Tfem00_9?usp=sharing).
This repository contains the code, processed data, Stage A
checkpoint, figures, and result summaries needed to reproduce the
paper's results.

## Method

1. **Stage A (centralized pretraining):** a 3-layer Graph Isomorphism
   Network (GIN) for drug molecular graphs and an MLP for
   734-dimensional miRNA expression profiles are pretrained on GDSC1
   (100,184 triplets), then frozen.
2. **Offline embedding caching:** 256-dimensional fused drug-cell
   embeddings are cached locally, so Stage B never re-runs the
   encoders. Caching saves training cost.
3. **Stage B (federated LoRA adaptation):** a single LoRA adapter
   (r = 8, alpha = 16; 5,128 trainable parameters, 1.34% of 381,572)
   in the fusion head is fine-tuned across 4 tissue clients
   (Lung 6,136; Lymphoid 3,658; Breast 2,144;
   Esophagus/Stomach 2,109). LoRA saves transmission cost: only the
   adapter matrices A and B are communicated.
4. **Sample-weighted independent aggregation:**
   A-bar = sum_k (n_k / N) A_k and B-bar = sum_k (n_k / N) B_k, using
   post-split training counts. This is an approximation, since
   B-bar A-bar is not exactly the average of client products B_k A_k.

Protocol: 10 rounds, 3 local epochs per round, batch size 64,
AdamW lr 0.001 (fresh optimizer per client per round), seeded 90/10
train/validation split per client, BatchNorm frozen, validation PCC
per round, held-out test set (19,603 samples from lineages held out
for Stage B) evaluated once at the end. Energy is profiled with
CodeCarbon; CO2 is reported at a constant 630 g/kWh.

## Results (seed 42, 10 rounds)

| Method | PCC | SCC | RMSE | MAE | R2 | Uplink |
|---|---|---|---|---|---|---|
| Local-only (isolated average, 30 epochs) | 0.8379 | 0.8117 | 1.6160 | 1.2222 | 0.6594 | 0 MB |
| Dense FedAvg | 0.8676 | 0.8441 | 1.4187 | 1.0638 | 0.7416 | 58.2233 MB |
| **Green-FedDTI (edge CPU)** | **0.8682** | 0.8428 | 1.4023 | 1.0590 | 0.7475 | **0.7825 MB** |
| Green-FedDTI (Tesla T4) | 0.8676 | 0.8425 | 1.4025 | 1.0574 | 0.7475 | 0.7825 MB |
| Centralized LoRA (reference bound) | 0.8697 | 0.8449 | 1.3788 | 1.0280 | 0.7550 | - |

Green-FedDTI ties dense FedAvg at 98.66% less uplink, beats the
matched-compute isolated average by +0.0303 PCC, and reaches 99.8% of
the centralized LoRA bound. Across seeds 42/123/456, Green-FedDTI PCC
is 0.8680 +/- 0.0007. Per round on edge CPU it uses 11.97 mWh vs
231.91 mWh for dense FedAvg (94.84% less energy, 23.7x faster).

Ablations (seed 42): caching gives a 5.06x speedup and 80.63% energy
saving on Client 1 (1 epoch); LoRA rank is flat (r = 4/8/16 PCC
0.8671/0.8661/0.8665); equal-weight aggregation scored PCC 0.8698 vs
0.8682 sample-weighted on this single run, and sample weighting is
retained as the main method.

## Reproduce

Everything needed is tracked in this branch: processed data, splits,
cached embeddings, and `checkpoints/stageA_best.pt`. Raw GDSC/CCLE
downloads are not included; `preprocessing/` documents how the
processed data was built from them.

```bash
git clone https://github.com/Raad0-0/Green_FedDTI.git
cd Green_FedDTI
git checkout reproducibility
python -m venv .venv
# activate the venv, then:
pip install -r requirements.txt

# Main result (expected PCC 0.8682)
python experiments/run_federated_lora.py --rounds 10 --epochs 3 --seed 42

# Baselines and ablations
python experiments/run_fedavg_dense.py --rounds 10 --epochs 3 --seed 42
python experiments/run_isolated_baselines.py --epochs 30 --seed 42
python experiments/run_rank_ablation.py --rounds 10 --epochs 3 --seed 42
python experiments/run_caching_ablation.py --seed 42
python experiments/run_federated_lora.py --rounds 10 --epochs 3 --seed 42 --unweighted

# Figures (after the seed-42 run recreates test predictions)
python figures_new/make_figures.py --predictions results/test_predictions_cpu.npz --label "Edge CPU, seed 42"
```

Result summaries are in `results/` and `results_seed42/`,
`results_seed123/`, `results_seed456/`; final figures are in
`figures_new/`.

## Repository structure

```text
Green_FedDTI/
|-- checkpoints/stageA_best.pt   # Stage A pretrained backbone (tracked)
|-- data/processed/              # Splits, cached embeddings, drug graphs,
|                                # miRNA features, normalization stats
|-- experiments/                 # Federated, baseline and ablation runners
|-- figures_new/                 # Final paper figures + make_figures.py
|-- preprocessing/               # Raw GDSC/CCLE -> processed data scripts
|-- results/                     # Benchmark and convergence JSON summaries
|-- results_seed42/123/456/      # Per-seed summaries
|-- src/                         # Model, LoRA, dataset, training modules
|-- tests/                       # Unit tests
|-- README.md
`-- requirements.txt
```

## Data sources

- GDSC1 / GDSC2 fitted dose-response data (Stage A pretraining /
  Stage B tissue clients and held-out test)
- CCLE miRNA expression profiles (734-dimensional)
- Drug SMILES structures, featurized into molecular graphs

Processed derivatives used for the reported results are tracked under
`data/processed/` so the experiments reproduce exactly.
