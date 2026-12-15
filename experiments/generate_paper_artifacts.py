import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load JSON metrics
with open(RESULTS_DIR / "sparsification_benchmark.json", "r") as f:
    sparse_data = json.load(f)

with open(RESULTS_DIR / "memory_ablation_benchmark.json", "r") as f:
    memory_data = json.load(f)

with open(RESULTS_DIR / "isolated_clients_benchmark.json", "r") as f:
    isolated_data = json.load(f)

with open(RESULTS_DIR / "centralized_baseline_benchmark.json", "r") as f:
    central_data = json.load(f)

# 1. Compile Unified Summary Table
table_rows = [
    {
        "method": "Centralized Pooled (Upper Bound)",
        "comm_mb": 0.0,
        "pcc": central_data["test_pcc"],
        "scc": central_data["test_scc"],
        "rmse": central_data["test_rmse_raw"],
    },
    {
        "method": "Isolated Clients (Average)",
        "comm_mb": 0.0,
        "pcc": isolated_data["average_isolated"]["pcc"],
        "scc": isolated_data["average_isolated"]["scc"],
        "rmse": isolated_data["average_isolated"]["rmse_raw"],
    },
]

for row in sparse_data:
    name = "FedAvg (Dense)" if row["keep_ratio"] == 1.0 else f"Green-FedDTI ({row['sparsity']} sparse, No Mem)"
    table_rows.append({
        "method": name,
        "comm_mb": row["total_comm_mb"],
        "pcc": row["test_pcc"],
        "scc": row["test_scc"],
        "rmse": row["test_rmse_raw"],
    })

for row in memory_data:
    if row["use_memory"]:
        table_rows.append({
            "method": f"Green-FedDTI ({row['sparsity']} sparse + Mem)",
            "comm_mb": row["total_comm_mb"],
            "pcc": row["test_pcc"],
            "scc": row["test_scc"],
            "rmse": row["test_rmse_raw"],
        })

# Save Markdown summary
md_path = RESULTS_DIR / "main_benchmark_table.md"
with open(md_path, "w") as f:
    f.write("| Method / Paradigm | Comm (MB) | Out-of-Silo PCC (r) | Out-of-Silo SCC (rho) | Raw RMSE |\n")
    f.write("| :--- | :--- | :--- | :--- | :--- |\n")
    for r in table_rows:
        comm_str = f"{r['comm_mb']:.2f}" if r['comm_mb'] > 0 else "-"
        f.write(f"| {r['method']} | {comm_str} | {r['pcc']:.4f} | {r['scc']:.4f} | {r['rmse']:.4f} |\n")

print(f"Table saved to: {md_path}")

# 2. Plotting Pareto Frontier (Comm MB vs PCC)
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)

points = [
    ("FedAvg (Dense)", 17.47, 0.8670, "blue", "o"),
    ("Green-FedDTI 50%", 8.73, 0.8677, "forestgreen", "s"),
    ("Green-FedDTI 80% + Mem", 3.49, 0.8634, "darkorange", "^"),
    ("Green-FedDTI 90% + Mem", 1.75, 0.8645, "crimson", "D"),
]

for label, comm, pcc, color, marker in points:
    ax.scatter(comm, pcc, color=color, s=80, marker=marker, label=label, zorder=4)

ax.axhline(y=central_data["test_pcc"], color="gray", linestyle="--", linewidth=1.2, label=f"Centralized Upper Bound ({central_data['test_pcc']:.4f})")
ax.axhline(y=isolated_data["average_isolated"]["pcc"], color="black", linestyle=":", linewidth=1.2, label=f"Isolated Mean ({isolated_data['average_isolated']['pcc']:.4f})")

ax.set_xlabel("Total Uplink Communication Payload (MB)", fontsize=11, fontweight="bold")
ax.set_ylabel("Out-of-Silo Zero-Shot PCC ($r$)", fontsize=11, fontweight="bold")
ax.set_title("Communication Efficiency vs. Generalization (Green-FedDTI)", fontsize=12, fontweight="bold")
ax.set_xlim(-1, 20)
ax.legend(frameon=True, fontsize=9, loc="lower right")
plt.tight_layout()

pareto_fig_path = FIGURES_DIR / "comm_vs_pcc_pareto.png"
plt.savefig(pareto_fig_path)
plt.close()
print(f"Figure saved to: {pareto_fig_path}")