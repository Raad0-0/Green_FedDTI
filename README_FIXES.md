# Green-FedDTI — Fixed 10-round re-run code (branch `fixed-10round-rerun`)

Golden standard: the paper PDF **Green__2.pdf** (the user's current
paper). The GitHub manuscript is ignored entirely — do not use it as
a reference for numbers or method. No manuscript file is touched by
anything in this package, and nothing here has been pushed to GitHub
(see BRANCH_NOTE.md for how to apply this as a new branch).

## Target numbers (PDF, Tables 2–3)

All federated runs: **T=10 rounds, E=3 local epochs, K=4 clients,
LoRA r=8, alpha=16, batch 64, AdamW lr 1e-3 (LoRA) / 5e-4 (dense
FedAvg), 19,603-sample out-of-silo test set.** Metrics everywhere:
PCC, SCC, Raw RMSE, Raw MAE, R², uplink (MB), time/round (s),
energy/round (mWh), CO₂ (g). CodeCarbon, country code BGD.

| PDF Table 2 row | PCC | SCC | RMSE | MAE | R² | Uplink |
|---|---|---|---|---|---|---|
| Run 1 Centralized Full FT | 0.8691 | 0.8447 | 1.3960 | 1.0420 | 0.7490 | – |
| Run 0 Centralized LoRA | 0.8697 | 0.8449 | 1.3788 | 1.0280 | 0.7550 | – |
| Run 3 Local-Only | 0.7410 | 0.6980 | 1.9240 | 1.4890 | 0.5230 | 0.0000 |
| Run 2 FedAvg (dense) | 0.8670 | 0.8423 | 1.4462 | 1.0820 | 0.7310 | 58.2300 |
| Run 4 Green, CPU | 0.8485 | 0.8205 | 1.5634 | 1.1723 | 0.6862 | 0.7825 |
| Run 4 Green, T4 | 0.8581 | 0.8304 | 1.4379 | 1.0890 | 0.7345 | 0.7825 |

PDF Table 3 (energy): FedAvg 8.90 s / 84.43 mWh per round (844.30 mWh,
0.5319 g CO₂ total); Green CPU 0.47 s / 4.73 mWh (47.32 mWh, 0.0298 g);
Green T4 2.89 s / 48.86 mWh (488.60 mWh, 0.3378 g).
PDF Table 4 (per-tissue): Lung 0.8613, Lymphoid 0.9013, Breast 0.8547,
Digestive 0.8746, out-of-silo 0.8485.
PDF Table 6 (rank): r=4 0.8292 / 1.7128 / 0.3912 MB; r=8 0.8519 /
1.4703 / 0.7825 MB; r=16 0.8516 / 1.4977 / 1.5649 MB.

**Do not force the re-run to reproduce these.** They are the numbers
to compare against. Known problems with them (from the earlier check,
`green_feddti_table_methodology_check.md`): the local-only 0.7410 has
no producing run (the repo's own isolated run averages 0.8463); the
FedAvg row mixes 3-round accuracy with scaled 10-round uplink/energy;
Table 6's r=8 (0.8519) disagrees with Table 2's r=8 (0.8485); the
PDF's client counts (4,182 / 3,514 / 3,241 / 3,010) disagree with the
actual train CSVs (6,136 / 3,658 / 2,144 / 2,109) — the runners report
the actual CSV counts, never the PDF counts; and the PDF's T4 CO₂
(0.3378 g) implies 0.691 kg/kWh while its CPU/FedAvg CO₂ imply
0.63 kg/kWh (see the CO₂ fix below).

## What was fixed, and why

### 1. BatchNorm running stats were drifting locally and being discarded
- **Why:** the fusion head contains BatchNorm1d(128). Its running
  stats are buffers, not parameters, so they are never transmitted —
  only LoRA A/B go over the wire. The old code set BN to `.eval()`
  once at construction, but `model.train()` in the client loop switched
  it back to train mode, so stats updated locally and were then
  silently thrown away at aggregation, while the global model kept
  evaluating with stale Stage A stats.
- **Fix:** `src/lora.py` — `LoRAFusionRegressor` now deep-copies
  non-Linear modules (the old code reused them by reference), and adds
  `freeze_batchnorm()` / `set_bn_eval()`. Every client training
  function calls `model.train()` and then immediately
  `freeze_batchnorm(model)`: BN uses the frozen Stage A running stats
  and never updates them, while Dropout stays active.
  `track_running_stats` is deliberately NOT set to False — that would
  change the module's buffers and break `load_state_dict` against the
  Stage A checkpoint.
- **Files:** `src/lora.py`, `experiments/run_federated_lora.py`
  (`client_train_lora`), `experiments/kaggle_t4_runner.py` (same
  pattern, self-contained copy).

### 2. The test set was evaluated every round; there was no validation set
- **Why:** a reviewer will (rightly) ask for a validation split, and
  per-round test numbers invite test-set peeking.
- **Fix:** every federated/dense runner carves a fixed 10% seeded
  validation subset from each client's TRAIN csv only
  (`split_train_val`, seed + 1000×client id, per-client so each
  tissue contributes). Per-round evaluation is on validation only.
  The 19,603-sample test set is evaluated exactly once, after
  training ends. Both are saved: `validation_trajectory` (per round)
  in the trajectory JSON, `final_test` in the benchmark JSON.
- **Files:** all three federated/dense runners.

### 3. No seeds, hardcoded rounds/epochs
- **Why:** nothing was reproducible; the repo federated runner had
  `num_rounds=3, local_epochs=1` hardcoded, the rank sweep had 3/1
  hardcoded, the isolated runner had `total_epochs=3` hardcoded.
- **Fix:** argparse everywhere with the PDF defaults
  (`--rounds 10 --epochs 3 --seed 42`, rank `--rank 8`), plus
  `set_seed()` (random / numpy / torch / CUDA, deterministic cuDNN).
  The rank sweep resets the seed at the start of each rank, so r=4/8/16
  start from identical data order and LoRA initialisation.
- **Files:** all runners.

### 4. Missing metrics: MAE and R² were never computed
- **Why:** the PDF Table 2 reports MAE and R² for every row, but no
  runner produced them.
- **Fix:** `compute_metrics()` in every runner returns PCC, SCC,
  Raw RMSE, Raw MAE, R² (all raw, via y_std; R² is scale-invariant
  so it is identical on normalised values). Degenerate inputs
  (n<2, constant targets, NaN correlations) return 0.0 instead of
  crashing.
- **Files:** all runners.

### 5. Per-tissue breakdown had no producing code
- **Why:** the PDF Table 4 reports per-client-cohort scores, but no
  script computed them (evaluation was global-only).
- **Fix:** every federated/dense runner evaluates the final global
  model on each client's own test split
  (`client_1_lung_test.csv`, etc.) and saves it as `per_tissue`.
  The test set is additionally broken down by its Lineage column
  when present (`per_lineage_test`); if the column is absent the
  runner prints a warning and skips it instead of crashing.
- **Files:** all three federated/dense runners.

### 6. CO₂ used two different grid intensities
- **Why:** in the PDF, CPU CO₂ (0.0298 g / 47.32 mWh) and FedAvg CO₂
  (0.5319 g / 844.30 mWh) both imply 0.63 kg/kWh, but T4 CO₂
  (0.3378 g / 488.60 mWh) implies 0.691 kg/kWh. CPU and T4 tables
  computed on different intensities are not comparable.
- **Fix:** one explicit constant in every runner,
  `CARBON_INTENSITY_G_PER_KWH = 630.0`. Every benchmark JSON saves
  BOTH `co2_total_g_codecarbon` (whatever CodeCarbon reports) and
  `co2_total_g_constant_630` (energy × 630 g/kWh). **Use the constant
  value in the paper table.** At 630 g/kWh the old T4 run would be
  0.3078 g, not 0.3378 g — expect the re-run's constant CO₂ to differ
  from the PDF's T4 CO₂ for this reason, and say so in the table note.
- **Files:** all runners with a tracker.

### 7. Energy wording: negative percentages
- **Why:** the old figure annotated "-94.40% Energy", which reads as
  impossible negative energy consumption.
- **Fix:** no runner prints a negative percentage anywhere. Print
  "Energy Cut" wording only as a positive reduction, and only once a
  re-run FedAvg baseline exists to cut against. The runners print raw
  energy/time/CO₂; compute the cut in the table step below.

### 8. Isolated baselines were not matched compute
- **Why:** the floor was 3 epochs total while the federated run was
  10 rounds × 3 epochs = 30 epochs of local training. Not like-for-like.
- **Fix:** `experiments/run_isolated_baselines.py` defaults to
  `--epochs 30 --seed 42`, keeps full-model isolated training (that
  IS the floor definition — see "Deliberately not changed"), adds
  MAE/R² per client and in the average, and saves the same JSON
  schema plus `epochs` and `seed`.
- **File:** `experiments/run_isolated_baselines.py`.

### 9. Dense FedAvg 10-round row had no runner at all
- **Why:** the PDF's FedAvg row was 3-round accuracy + scaled
  uplink/energy. The cached-embedding path cannot produce a dense
  FedAvg row at all (it never runs the GIN).
- **Fix:** NEW `experiments/run_fedavg_dense.py` — full
  GreenFedDTIModel, standard FedAvg of the full state dict, online
  graph computation, lr 5e-4 (repo FedAvg default), same validation /
  metrics / energy / per-tissue treatment as the LoRA runners. It is
  slow by design and needs torch_geometric; run it locally, not on
  Kaggle. Integer BN buffers (`num_batches_tracked`) are kept from
  the global model instead of being averaged (averaging a counter is
  meaningless; floating BN stats ARE averaged).
- **File:** `experiments/run_fedavg_dense.py` (new).

### 10. Rank ablation used a hardcoded 3-round budget
- **Why:** the sweep ran 3 rounds × 1 epoch while the paper's Table 6
  budget is the 10-round one.
- **Fix:** `experiments/run_rank_ablation.py` — argparse
  `--rounds 10 --epochs 3 --seed 42`, ranks 4/8/16, MAE/R², uplink
  computed from the rounds actually run. Uses the fixed
  `client_train_lora` (BN frozen).
- **File:** `experiments/run_rank_ablation.py`.

### 11. Kaggle runner was 0 bytes on GitHub and had the /kaggle/input bug
- **Why:** the old Kaggle code failed with `unzip: cannot find or
  open kaggle_assets.zip` because Kaggle puts uploaded datasets in
  `/kaggle/input/`, not `/kaggle/working/`.
- **Fix:** `experiments/kaggle_t4_runner.py` — self-contained (no
  `src/` imports, no torch_geometric), based on the Antigravity
  10-round code, with all fixes 1–7 above. `resolve_data_dir()`:
  (1) `--data-dir` if it holds the assets, (2) `/kaggle/input`
  `**/*.zip` extracted to the working dir, else loose files copied,
  (3) `--data-dir` as given. It is a plain `.py` file (no `!pip`
  lines inside — install codecarbon in a notebook cell first).
- **File:** `experiments/kaggle_t4_runner.py`.

## How to run it

Prerequisites (local): the repo at commit 7ab04b9 with
`data/processed/` (splits, cached embeddings, `target_norm_stats.json`),
`checkpoints/stageA_best.pt`, and `pip install codecarbon`
(plus torch_geometric for the dense FedAvg runner only).
Apply this package as branch `fixed-10round-rerun` first (BRANCH_NOTE.md).
Run from the repo root in this order:

```bash
# 1. Green-FedDTI, local CPU (this is the CPU row) -- fast, cached embeddings
python experiments/run_federated_lora.py --rounds 10 --epochs 3 --seed 42

# 2. Dense FedAvg, local CPU (this is the FedAvg row) -- SLOW, full graph passes
python experiments/run_fedavg_dense.py --rounds 10 --epochs 3 --seed 42

# 3. Isolated baselines, matched compute (this is the floor)
python experiments/run_isolated_baselines.py --epochs 30 --seed 42

# 4. Rank ablation (r=4/8/16 at the 10-round budget)
python experiments/run_rank_ablation.py --rounds 10 --epochs 3 --seed 42

# 5. Kaggle runner, locally on CPU — the exact command from the
# Antigravity conversation (it ran there in ~16 s as a smoke test).
# --data-dir . works from the repo root: the script finds the assets
# under data/processed/ by itself.
python experiments/kaggle_t4_runner.py --data-dir . --rounds 10 --epochs 3 --seed 42
```

Repeat the Green run with `--seed 123` and `--seed 456` if you want
mean ± std across seeds (the paper plan was 3 seeds); report the seed
with every number.

### Kaggle (Tesla T4 row)

1. Rebuild the assets zip (the repo's `package_kaggle_assets.py`;
   it must include the 4 client **test** csvs as well as the 4 train
   csvs, plus `cached_*_embeddings.pt`, `target_norm_stats.json`,
   `stageA_best.pt`, `stageB_other_lineages_test.csv` — and
   **overwrite the `kaggle_t4_runner.py` inside the zip with this
   fixed one**; the zip is 10 files, ~4.71 MB in the Antigravity
   conversation).
2. Kaggle notebook: Accelerator **GPU T4**, upload the zip as a
   dataset (it lands in `/kaggle/input/`, not `/kaggle/working/`).
3. Run, in order — this is the exact 3-click flow from the
   Antigravity conversation:
```bash
!unzip -q kaggle_assets.zip -d assets
!pip install -q codecarbon
!python assets/kaggle_t4_runner.py --data-dir assets --rounds 10 --epochs 3 --seed 42
```
`--data-dir assets` works because the script uses it directly when
it holds `target_norm_stats.json`. Two other flows work too, with
the same script:
```bash
# If the zip was uploaded as a Kaggle dataset (auto-unzipped into /kaggle/input):
!pip install -q codecarbon
!python /kaggle/input/kaggle_assets/kaggle_t4_runner.py --data-dir /kaggle/input/kaggle_assets --rounds 10 --epochs 3 --seed 42

# Or let the script find the assets itself (no --data-dir, no unzip):
!pip install -q codecarbon
!python kaggle_t4_runner.py --rounds 10 --epochs 3 --seed 42
```
Do NOT run `!unzip kaggle_assets.zip` while sitting in
`/kaggle/working` expecting the file to be there — that was the old
failure (`unzip: cannot find or open kaggle_assets.zip`).

**Where the results land on Kaggle:** always in
`/kaggle/working/results/` (the working directory), NOT in
`assets/results/` as the Antigravity conversation once said. That
matters because `/kaggle/input/` is read-only, so writing into the
assets folder fails in the dataset flow; the working-dir location
works in all three flows above. Download the JSON/NPZ files from
there.

### Not in this package (from the Antigravity workflow)

The Antigravity conversation also calls
`experiments/run_aggregation_ablation.py`,
`experiments/generate_extended_figures.py` and
`experiments/compile_extended_tables.py` (Figures 3–7, the
per-tissue and extended master tables). Those three scripts are
**not** in this package: their code was never pasted in that
conversation, only their outputs, so they cannot be reconstructed
faithfully here. This package produces the numbers those scripts
consume (benchmark JSONs, trajectory JSONs, prediction NPZs); the
figure/table generators will need to be rebuilt from the local copy
or written fresh once the re-run numbers exist. Do not expect
Figures 3–7 to regenerate from this package alone.

## What to send back (files)

From `results/` on the local machine, and from `/kaggle/working/results/`
on Kaggle — send the JSON files (and the NPZs if they are small enough):

| Run | Files to send back |
|---|---|
| Green, CPU | `federated_lora_benchmark.json`, `convergence_trajectory_cpu.json`, `test_predictions_cpu.npz` |
| Green, T4 (Kaggle) | `kaggle_t4_benchmark.json`, `convergence_trajectory_t4.json`, `test_predictions_t4.npz` |
| Dense FedAvg | `fedavg_dense_benchmark.json`, `convergence_trajectory_fedavg.json`, `test_predictions_fedavg.npz` |
| Isolated floor | `isolated_clients_benchmark.json` |
| Rank ablation | `lora_rank_ablation.json` |

Also send the full terminal output (copy-paste the result block at
the end of each run) and the seed used for each run.

## What numbers to report back (copy the result block)

For each of the Green CPU, Green T4, and dense FedAvg runs, report
exactly these fields from its benchmark JSON — nothing else is needed
for the paper table, and nothing should be copied from the old PDF:

- `config`: rounds, epochs_per_round, seed, rank, lr, train_samples,
  val_samples, test_samples
- `trainable_parameters`, `total_comm_mb`
- `wall_clock_s`, `time_per_round_s`
- `energy_total_mwh`, `energy_per_round_mwh`
- `co2_total_g_codecarbon`, `co2_total_g_constant_630`
  (report the **constant** one in the table; mention the CodeCarbon one)
- `final_test`: pcc, scc, rmse_raw, mae_raw, r2, n
- `per_tissue`: for each client — client_name, n, pcc, scc, rmse_raw,
  mae_raw, r2
- `per_lineage_test` if present (or "no Lineage column" if absent)
- `validation_trajectory`: the per-round val PCC / RMSE / R2 (for the
  convergence figure — do NOT report per-round test numbers, there
  are none by design)

For the isolated run: `average_isolated` (pcc, scc, rmse_raw, mae_raw,
r2) and the per-client rows, plus `epochs` and `seed`.
For the rank ablation: for each rank — rank, trainable_params,
comm_payload_mb, test_pcc, test_scc, test_rmse_raw, test_mae_raw,
test_r2, rounds, epochs_per_round, seed.

Then, in the table step, compute (do not hardcode): uplink reduction
`1 - green_uplink / fedavg_uplink`, energy cut
`1 - green_energy_per_round / fedavg_energy_per_round`, speedup
`fedavg_time_per_round / green_time_per_round`, and the recovery
fraction `(green_pcc - isolated_avg_pcc) / (central_lora_pcc - isolated_avg_pcc)`
using the NEW isolated average — not the old 0.7410.

## Deliberately NOT changed

- **No manuscript files.** Nothing in `manuscript/` is in this package
  or touched by any script here.
- **No GitHub push.** This is a local, branch-ready package only.
- **LoRA aggregation math unchanged.** `aggregate_lora_independent`
  is byte-for-byte the repo's: independent, sample-weighted averaging
  of A and B. The server still makes no attempt to recover the
  averaged product (PDF §3.4).
- **Model architecture unchanged.** GreenFedDTIModel (3-layer GIN +
  miRNA MLP, regressor 256→128→64→1) and the Stage A checkpoint
  (`stageA_best.pt`) are used as-is.
- **Centralized baselines not re-run.** Runs 0/1 (0.8697 / 0.8691)
  are ceilings from the repo's JSONs; no script here recomputes them.
- **Caching ablation not re-run.** Table 5 (15.46× / 92.88%) is not
  reproduced by any script in this package.

## Known remaining limitation

The isolated floor uses **full-model** training while Green-FedDTI
uses LoRA. That is the floor's definition (each client trains its own
model alone, no collaboration, no parameter restriction) — keep it.
It means the floor and Green differ in two ways at once (collaboration
AND parameter count), so the "recovery" fraction mixes both effects.
If a reviewer asks, the clean comparison is Green vs. dense FedAvg
(same collaboration, different parameters) and Green vs. isolated
(same full-model-vs-LoRA difference plus collaboration) — do not
present the recovery fraction as a pure collaboration effect.
Also: single seed (42) by default. For a submission-grade claim, run
seeds 42 / 123 / 456 and report mean ± std; the scripts take `--seed`.
