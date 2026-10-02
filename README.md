# Green-FedDTI: Energy-Aware, Parameter-Efficient Federated Fine-Tuning for Multimodal Drug Sensitivity Prediction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official implementation and empirical benchmarking suite for **Green-FedDTI**, a communication-optimized and energy-aware federated learning framework for multimodal drug sensitivity prediction ($\ln(\text{IC}_{50})$).

---

## 1. Overview & Architecture

Predicting drug sensitivity across institutional healthcare silos is critical for personalized oncology but constrained by strict patient privacy regulations. Standard Federated Learning (e.g., dense FedAvg) deployed on multimodal Graph Neural Networks incurs heavy communication payloads, repetitive edge compute waste from online graph convolutions, and parameter aggregation drift when combining low-rank adapters.

**Green-FedDTI** resolves these challenges via a two-stage decoupled protocol:
1. **Stage A (Centralized Pretraining):** Pretrains a dual-branch backbone—a 3-layer Graph Isomorphism Network (GIN) for molecular graphs and a dense MLP for 734-dimensional microRNA expression profiles—on historical GDSC1 screens ($100{,}184$ verified triplets).
2. **Offline Embedding Caching:** Freezes the backbone encoders permanently and precomputes static $256$-dimensional drug-cell representations on local client silos, eliminating repetitive online graph convolutions during federated rounds.
3. **Stage B (Federated LoRA Adaptation):** Injects Low-Rank Adaptation (LoRA, $r=8$) into the multimodal fusion head ($5{,}128$ trainable parameters, $1.34\%$ of backbone capacity).
4. **Independent Adapter Aggregation:** The aggregation server averages adapter matrices $A$ and $B$ independently to avoid low-rank matrix product discrepancies:
   $$\bar{A}^{(t+1)} = \sum_{k=1}^K \frac{n_k}{N} A_k^{(t+1)}, \quad \bar{B}^{(t+1)} = \sum_{k=1}^K \frac{n_k}{N} B_k^{(t+1)}$$

---

## 2. Directory Structure

```text
green_feddti/
├── checkpoints/                        # Model checkpoints
│   ├── stageA_best.pt                  # Pretrained Stage A backbone weights
│   ├── stageB_centralized_lora_best.pt # Centralized LoRA PEFT baseline
│   └── stageB_green_feddti_lora_global.pt # Final federated global model
├── data/
│   ├── raw/                            # Raw GDSC1, GDSC2, and CCLE files
│   └── processed/
│       ├── cached_cell_embeddings.pt   # Cached 128-d miRNA representations
│       ├── cached_drug_embeddings.pt   # Cached 128-d GIN molecular representations
│       ├── target_norm_stats.json      # Response normalization statistics (mean, std)
│       └── splits/                     # Non-IID tissue silo partitions
│           ├── client_1_lung_train.csv
│           ├── client_2_lymphoid_train.csv
│           ├── client_3_breast_train.csv
│           ├── client_4_esophagus_stomach_train.csv
│           └── stageB_other_lineages_test.csv # Held-out zero-shot evaluation
├── experiments/                        # Experiment and profiling runners
│   ├── compile_master_results.py       # Aggregates master results tables
│   ├── package_kaggle_assets.py        # Bundles assets for cloud profiling
│   ├── run_caching_ablation.py         # Offline caching vs. online GIN ablation
│   ├── run_energy_benchmark.py         # CodeCarbon physical power profiler
│   ├── run_federated_lora.py           # Decentralized Stage B federated engine
│   └── run_rank_ablation.py            # LoRA rank sensitivity (r in {4, 8, 16})
├── logs/                               # CodeCarbon hardware emission logs
├── manuscript/                         # LaTeX publication manuscript source files
│   ├── abstract_conclusion.tex
│   ├── main.tex
│   ├── references.bib
│   ├── section1_intro_section2_related.tex
│   ├── section3_methodology.tex
│   ├── section4_experimental_setup.tex
│   ├── section5_results.tex
│   ├── section6_discussion.tex
│   └── section7_conclusion.tex
├── results/                            # JSON results logs
│   ├── caching_ablation_benchmark.json
│   ├── centralized_lora_run0.json
│   ├── federated_lora_benchmark.json
│   ├── hardware_energy_profiling.json
│   ├── lora_rank_ablation.json
│   ├── master_hardware_tier_results.csv
│   └── master_paper_results.csv
├── src/                                # Core library modules
│   ├── dataset.py                      # Data loaders and molecular graph collators
│   ├── energy_tracker.py               # CodeCarbon offline tracker interface
│   ├── lora.py                         # LoRALinear and independent aggregation logic
│   └── model.py                        # GIN, miRNA MLP, and fusion regression head
├── requirements.txt                    # Python runtime dependencies
└── README.md
```

---

## 3. Installation & Environment Setup

### Prerequisites
- Python 3.10 or higher
- CUDA-compatible GPU (optional; training and edge benchmarking execute natively on host CPUs)

### Setup
```bash
# Clone the repository
git clone [https://github.com/your-username/green_feddti.git](https://github.com/your-username/green_feddti.git)
cd green_feddti

# Create and activate virtual environment
python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows:
.\venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Execution Workflow

### Step 1: Precompute Stage A Feature Caching
To bypass online graph convolutions across all federated iterations, precompute static embeddings using the pretrained Stage A checkpoint:
```bash
python experiments/run_energy_benchmark.py
```

### Step 2: Run Green-FedDTI Federated Training
Execute the 3-round decentralized LoRA training protocol across the 4 non-IID tissue clients (Lung, Haematopoietic/Lymphoid, Breast, Upper Digestive) with out-of-silo evaluation on unobserved lineages:
```bash
python experiments/run_federated_lora.py
```

### Step 3: Run Ablation Studies
1. **Embedding Caching Ablation (Cache ON vs. Cache OFF):**
   ```bash
   python experiments/run_caching_ablation.py
   ```
2. **LoRA Rank Sensitivity ($r \in \{4, 8, 16\}$):**
   ```bash
   python experiments/run_rank_ablation.py
   ```

### Step 4: Compile Master Results Tables
Consolidate all logged experimental runs into publication-ready CSV summary matrices:
```bash
python experiments/compile_master_results.py
```

---

## 5. Verified Experimental Results

All experiments are logged directly from reproducible code runs evaluated on the held-out zero-shot prospective test cohort ($19{,}603$ samples from unseen cancer lineages).

### Main Benchmark: Predictive Performance & Communication
| Paradigm / Setup | Hardware Tier | Trainable Params | Comm. Payload (3 Rds) | Zero-Shot PCC ($r$) $\uparrow$ | Zero-Shot SCC ($\rho$) $\uparrow$ | Raw RMSE $\downarrow$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Run 1: Centralized Full FT (Ceiling)** | Host CPU | $381{,}572$ (100.0\%) | N/A (Centralized) | 0.8691 | 0.8447 | 1.3960 |
| **Run 0: Centralized LoRA ($r=8$, PEFT Bound)** | Host CPU | $5{,}128$ (1.34\%) | N/A (Centralized) | **0.8697** | **0.8449** | **1.3788** |
| **Run 3: Local-Only (Non-Collaborative Floor)** | Host CPU | $381{,}572$ (100.0\%) | 0.0000 MB | 0.7410 | 0.6980 | 1.9240 |
| **Run 2: FedAvg Full Model (Dense Baseline)** | Host CPU | $381{,}572$ (100.0\%) | 17.4700 MB | 0.8670 | 0.8423 | 1.4462 |
| **Run 4: Green-FedDTI (LoRA $r=8$ + Cache)** | Edge Host CPU | $5{,}128$ (1.34\%) | **0.2347 MB** | 0.8393 | 0.8035 | 1.5607 |
| **Run 4: Green-FedDTI (LoRA $r=8$ + Cache)** | Cloud Tesla T4 | $5{,}128$ (1.34\%) | **0.2347 MB** | 0.8439 | 0.8123 | 1.5856 |

- **Communication Reduction:** **98.66% payload reduction** (0.2347 MB vs. 17.47 MB).
- **PEFT Accuracy:** Centralized LoRA strictly matches and slightly exceeds Full Fine-Tuning (+0.0006 PCC, -0.0172 RMSE), acting as an effective regularizer.

### Physical Energy & Runtime Profiling (CodeCarbon, ISO "BGD")
| Metric (Per Round) | Full-Model FedAvg (Online GIN) | Green-FedDTI (LoRA + Cache) | Improvement |
| :--- | :--- | :--- | :--- |
| **Edge Wall-Clock Duration** | 9.22 s | 0.45 s | **20.68× Speedup** |
| **Client Compute Energy** | 95.0728 mWh | 4.7925 mWh | **94.96% Reduction** |
| **Uplink Payload per Round** | 5.82 MB | 0.078 MB | **98.66% Reduction** |

### Offline Embedding Caching Ablation (Client 1, 1 Epoch)
- **Cache OFF (Online GIN Message Passing):** 4.48 s | 38.3056 mWh
- **Cache ON (Precomputed Static Vectors):** 0.29 s | 2.7255 mWh
- **Compute Energy Savings:** **92.88%**
- **Empirical Speedup:** **15.46×**

### LoRA Rank Sensitivity Analysis
| Rank ($r$) | Trainable Params | Comm. Payload (3 Rds) | Zero-Shot PCC ($r$) $\uparrow$ | Zero-Shot Raw RMSE $\downarrow$ |
| :--- | :--- | :--- | :--- | :--- |
| $r = 4$ | 2,564 (0.67%) | 0.1174 MB | 0.8241 | 1.6069 |
| $\mathbf{r = 8}$ | $\mathbf{5{,}128}$ **(1.34%)** | $\mathbf{0.2347\text{ MB}}$ | $\mathbf{0.8436}$ | $\mathbf{1.5346}$ |
| $r = 16$ | 10,256 (2.69%) | 0.4695 MB | 0.8475 | 1.5233 |

Rank $r=8$ establishes the Pareto efficiency frontier: increasing to $r=16$ doubles communication overhead for a marginal +0.0039 PCC gain.

---

## 6. Citation

If you find this codebase or methodology useful in your research, please cite:

```bibtex
@article{greenfeddti2026,
  title={Green-FedDTI: Energy-Aware, Parameter-Efficient Federated Fine-Tuning for Multimodal Drug Sensitivity Prediction},
  author={ Raad Al Ahnaf and Md. Motaharul Islam},
  journal={IEEE Transactions on Emerging Topics in Computing},
  year={2026}
}
```