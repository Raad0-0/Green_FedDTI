import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

# Configure matplotlib for IEEE/ACM publication style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.titlesize": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def plot_figure_1():
    """Generates Figure 1: Communication Payload vs Out-of-Silo PCC."""
    # Data from verified benchmarks
    paradigms = [
        ("Run 3: Local-Only", 0.001, 0.7410, "red", "X"),
        ("Run 4: Green-FedDTI (r=4)", 0.1174, 0.8241, "#2ca02c", "s"),
        ("Run 4: Green-FedDTI (r=8, CPU)", 0.2347, 0.8393, "#1f77b4", "o"),
        ("Run 4: Green-FedDTI (r=8, T4)", 0.2347, 0.8439, "#9467bd", "D"),
        ("Run 4: Green-FedDTI (r=16)", 0.4695, 0.8475, "#17becf", "^"),
        ("Run 2: Dense FedAvg", 17.4700, 0.8670, "#ff7f0e", "v"),
    ]

    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    for label, comm, pcc, color, marker in paradigms:
        ax.scatter(comm, pcc, color=color, s=80, marker=marker, label=label, zorder=4)

    # Reference ceiling line (Centralized Full FT: 0.8691)
    ax.axhline(0.8691, color="gray", linestyle="--", linewidth=1.2, label="Centralized Ceiling (0.8691)", zorder=2)

    ax.set_xscale("log")
    ax.set_xlabel("Total Uplink Communication Payload (MB, log scale)")
    ax.set_ylabel("Out-of-Silo Prospective PCC ($r$)")
    ax.set_ylim(0.70, 0.90)
    ax.grid(True, which="both", linestyle=":", alpha=0.6, zorder=1)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    plt.tight_layout()
    out_pdf = RESULTS_DIR / "figure1_pareto_comm_vs_pcc.pdf"
    out_png = RESULTS_DIR / "figure1_pareto_comm_vs_pcc.png"
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Figure 1 saved to: {out_pdf}")


def plot_figure_2():
    """Generates Figure 2: Energy and Latency Reduction (Run 2 vs Run 4)."""
    with open(RESULTS_DIR / "hardware_energy_profiling.json") as f:
        hw = json.load(f)

    labels = ["Full FedAvg\n(Online GIN)", "Green-FedDTI\n(LoRA+Cache)"]
    times = [hw["run2_full_fedavg"]["wall_clock_sec_per_round"], hw["run4_green_feddti"]["wall_clock_sec_per_round"]]
    energies = [hw["run2_full_fedavg"]["energy_mwh_per_round"], hw["run4_green_feddti"]["energy_mwh_per_round"]]

    x = np.arange(len(labels))
    width = 0.32

    fig, ax1 = plt.subplots(figsize=(5.5, 3.6))

    # Bar 1: Wall-clock latency (Left axis)
    rects1 = ax1.bar(x - width/2, times, width, label="Latency (sec)", color="#4c72b0", edgecolor="black", linewidth=0.8)
    ax1.set_ylabel("Wall-Clock Latency per Round (s)", color="#4c72b0")
    ax1.tick_params(axis="y", labelcolor="#4c72b0")
    ax1.set_ylim(0, 11)

    # Bar 2: Physical Energy (Right axis)
    ax2 = ax1.twinx()
    rects2 = ax2.bar(x + width/2, energies, width, label="Compute Energy (mWh)", color="#55a868", edgecolor="black", linewidth=0.8)
    ax2.set_ylabel("Energy Consumed per Round (mWh)", color="#55a868")
    ax2.tick_params(axis="y", labelcolor="#55a868")
    ax2.set_ylim(0, 115)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Annotate speedup and energy cut
    ax1.annotate("20.68x Faster", xy=(1 - width/2, times[1]), xytext=(0.7, 4.0),
                 arrowprops=dict(arrowstyle="->", color="black", lw=1), fontsize=9, fontweight="bold")
    ax2.annotate("-94.96% Energy", xy=(1 + width/2, energies[1]), xytext=(1.05, 45.0),
                 arrowprops=dict(arrowstyle="->", color="black", lw=1), fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_pdf = RESULTS_DIR / "figure2_energy_latency_breakdown.pdf"
    out_png = RESULTS_DIR / "figure2_energy_latency_breakdown.png"
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Figure 2 saved to: {out_pdf}")


if __name__ == "__main__":
    plot_figure_1()
    plot_figure_2()