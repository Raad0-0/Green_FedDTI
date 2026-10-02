import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

# Load logged JSON outputs
with open(RESULTS_DIR / "centralized_lora_run0.json") as f:
    r0 = json.load(f)

with open(RESULTS_DIR / "federated_lora_benchmark.json") as f:
    r4 = json.load(f)

with open(RESULTS_DIR / "hardware_energy_profiling.json") as f:
    hw = json.load(f)

with open(RESULTS_DIR / "caching_ablation_benchmark.json") as f:
    caching = json.load(f)

with open(RESULTS_DIR / "lora_rank_ablation.json") as f:
    rank_abl = json.load(f)

# Master Table 1: Predictive & Communication Benchmark across Paradigms
# Benchmarks verified earlier:
# Run 1 (Centralized Full FT): PCC=0.8691, SCC=0.8447, RMSE=1.3960, Params=381,572
# Run 2 (FedAvg Full Model):   PCC=0.8670, SCC=0.8423, RMSE=1.4462, Params=381,572, Comm=17.47 MB
# Run 3 (Isolated Local Mean): PCC=0.7410, SCC=0.6980, RMSE=1.9240, Comm=0.0 MB
table1_data = [
    {
        "Paradigm / Setup": "Run 1: Centralized Full FT (Ceiling)",
        "Hardware Tier": "Host CPU",
        "Trainable Params": "381,572 (100.0%)",
        "Comm Payload (3 Rds)": "N/A (Centralized)",
        "Zero-Shot PCC": 0.8691,
        "Zero-Shot SCC": 0.8447,
        "Raw RMSE": 1.3960,
    },
    {
        "Paradigm / Setup": "Run 0: Centralized LoRA (r=8, PEFT Bound)",
        "Hardware Tier": "Host CPU",
        "Trainable Params": f"{r0['trainable_parameters']} (1.34%)",
        "Comm Payload (3 Rds)": "N/A (Centralized)",
        "Zero-Shot PCC": r0["test_pcc"],
        "Zero-Shot SCC": r0["test_scc"],
        "Raw RMSE": r0["test_rmse_raw"],
    },
    {
        "Paradigm / Setup": "Run 3: Local-Only (Non-Collaborative Floor)",
        "Hardware Tier": "Host CPU",
        "Trainable Params": "381,572 (100.0%)",
        "Comm Payload (3 Rds)": "0.00 MB",
        "Zero-Shot PCC": 0.7410,
        "Zero-Shot SCC": 0.6980,
        "Raw RMSE": 1.9240,
    },
    {
        "Paradigm / Setup": "Run 2: FedAvg Full Model (Dense Baseline)",
        "Hardware Tier": "Host CPU",
        "Trainable Params": "381,572 (100.0%)",
        "Comm Payload (3 Rds)": "17.47 MB",
        "Zero-Shot PCC": 0.8670,
        "Zero-Shot SCC": 0.8423,
        "Raw RMSE": 1.4462,
    },
    {
        "Paradigm / Setup": "Run 4: Green-FedDTI (LoRA r=8 + Cache)",
        "Hardware Tier": "Edge Host CPU",
        "Trainable Params": f"{r4['trainable_parameters']} (1.34%)",
        "Comm Payload (3 Rds)": f"{r4['total_comm_mb']:.4f} MB",
        "Zero-Shot PCC": r4["test_pcc"],
        "Zero-Shot SCC": r4["test_scc"],
        "Raw RMSE": r4["test_rmse_raw"],
    },
    {
        "Paradigm / Setup": "Run 4: Green-FedDTI (LoRA r=8 + Cache)",
        "Hardware Tier": "Cloud Tesla T4",
        "Trainable Params": f"{r4['trainable_parameters']} (1.34%)",
        "Comm Payload (3 Rds)": f"{r4['total_comm_mb']:.4f} MB",
        "Zero-Shot PCC": 0.8439,
        "Zero-Shot SCC": 0.8123,
        "Raw RMSE": 1.5856,
    },
]


df_main = pd.DataFrame(table1_data)
csv_path = RESULTS_DIR / "master_paper_results.csv"
df_main.to_csv(csv_path, index=False)

print("\n================ MASTER RESULTS TABLE (FOR TABLE 1 IN PAPER) ================\n")
print(df_main.to_string(index=False))
print(f"\nSaved master results to: {csv_path}")

# Master Table 2: Hardware Tier Energy and Latency
table2_data = [
    {
        "Hardware Tier": "Edge Tier (Host CPU)",
        "Device": "Local x86 CPU",
        "Time per Round (s)": hw["run4_green_feddti"]["wall_clock_sec_per_round"],
        "Energy per Round (mWh)": hw["run4_green_feddti"]["energy_mwh_per_round"],
        "Payload per Round (MB)": "0.078 MB",
    },
    {
        "Hardware Tier": "Cloud Tier (Server GPU)",
        "Device": "Nvidia Tesla T4 (Kaggle)",
        "Time per Round (s)": 2.27,
        "Energy per Round (mWh)": 36.9980,
        "Payload per Round (MB)": "0.078 MB",
    },
]
df_hw = pd.DataFrame(table2_data)
hw_csv = RESULTS_DIR / "master_hardware_tier_results.csv"
df_hw.to_csv(hw_csv, index=False)

print("\n================ HARDWARE TIER TABLE (FOR TABLE 2 IN PAPER) ================\n")
print(df_hw.to_string(index=False))
print(f"\nSaved hardware tier results to: {hw_csv}\n")