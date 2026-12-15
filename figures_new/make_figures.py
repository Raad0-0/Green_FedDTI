#!/usr/bin/env python3
"""Regenerate Green-FedDTI paper figures from measured seed-42 results.

Usage:
    python make_figures.py
    python make_figures.py --predictions /path/to/test_predictions_cpu.npz --label "Edge CPU"

Default hexbin uses the preserved Tesla T4 predictions as a placeholder
until Raad uploads the CPU test_predictions_cpu.npz from results_seed42.
All other data are embedded below with provenance in README_FIGURES.md.
Validation trajectories were verified against:
  ~/workspace/user/files/federated_lora_benchmark.json
  ~/workspace/green_feddti_results_t4/convergence_trajectory_t4.json
JSON values are used where they differ from rounded terminal output.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

OUT = Path(__file__).resolve().parent

# Consistent palette
GREEN = "#0E7C66"    # Green-FedDTI edge CPU
BLUE = "#2E6FB7"     # Tesla T4
GREY = "#6B7280"     # dense FedAvg / baselines
RED = "#C0392B"      # dense emphasis where needed
ORANGE = "#E67E22"   # unweighted ablation
LIGHT = "#E8F2EF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

ROUNDS = np.arange(1, 11)
# Validation trajectories, JSON-verified (see docstring)
CPU_VAL_PCC = [0.8534, 0.8638, 0.8680, 0.8728, 0.8747, 0.8769, 0.8784, 0.8794, 0.8796, 0.8807]
CPU_VAL_RMSE = [1.4881, 1.4321, 1.4063, 1.3841, 1.3724, 1.3663, 1.3567, 1.3492, 1.3515, 1.3442]
T4_VAL_PCC = [0.8519, 0.8629, 0.8680, 0.8739, 0.8760, 0.8785, 0.8782, 0.8791, 0.8797, 0.8806]
T4_VAL_RMSE = [1.4916, 1.4371, 1.4054, 1.3788, 1.3661, 1.3597, 1.3583, 1.3519, 1.3511, 1.3433]
UNWEIGHTED_VAL_PCC = [0.8492, 0.8587, 0.8640, 0.8682, 0.8706, 0.8729, 0.8755, 0.8769, 0.8779, 0.8792]
CENTRALIZED_LORA_PCC = 0.8697


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {name}.png / .pdf")


def panel_label(ax, text):
    ax.set_title(text, loc="left", fontweight="bold")


def fig_convergence():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharex=True)
    ax = axes[0]
    ax.plot(ROUNDS, CPU_VAL_PCC, "o-", color=GREEN, lw=2, ms=4, label="Edge CPU")
    ax.plot(ROUNDS, T4_VAL_PCC, "s-", color=BLUE, lw=2, ms=4, label="Tesla T4")
    ax.axhline(CENTRALIZED_LORA_PCC, color=GREY, ls="--", lw=1.2,
               label=f"Centralized LoRA bound ({CENTRALIZED_LORA_PCC:.4f})")
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Validation PCC ($r$)")
    ax.set_xticks(ROUNDS)
    ax.legend(frameon=False, loc="lower right")
    panel_label(ax, "(a) Validation PCC")

    ax = axes[1]
    ax.plot(ROUNDS, CPU_VAL_RMSE, "o-", color=GREEN, lw=2, ms=4, label="Edge CPU")
    ax.plot(ROUNDS, T4_VAL_RMSE, "s-", color=BLUE, lw=2, ms=4, label="Tesla T4")
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Validation raw RMSE")
    ax.set_xticks(ROUNDS)
    ax.legend(frameon=False, loc="upper right")
    panel_label(ax, "(b) Validation RMSE")
    fig.tight_layout()
    save(fig, "figure3_convergence_trajectory")


def fig_pareto():
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    # Local-only has 0 uplink; plotted at left edge (x=0.03) with explicit label
    points = [
        (0.03, 0.8379, GREY, "o", "Local-only\n(0 MB)"),
        (0.7825, 0.8682, GREEN, "o", "Green CPU\n0.7825 MB, 0.8682"),
        (0.7825, 0.8676, BLUE, "s", "Green T4\n0.7825 MB, 0.8676"),
        (58.2233, 0.8676, RED, "^", "Dense FedAvg\n58.22 MB, 0.8676"),
    ]
    for x, y, c, m, lab in points:
        ax.scatter([x], [y], s=70, color=c, marker=m, zorder=3, edgecolors="white")
    # Manual label placement: CPU/T4 share x, dense label left of its point
    label_pos = [(0.045, 0.8335), (0.13, 0.8732), (1.15, 0.8625), (7.5, 0.8715)]
    for (x, y, c, m, lab), (lx, ly) in zip(points, label_pos):
        ax.annotate(lab, (x, y), xytext=(lx, ly), fontsize=7.5, color=c,
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.7))
    ax.axhline(CENTRALIZED_LORA_PCC, color=GREY, ls="--", lw=1.2)
    ax.text(0.022, CENTRALIZED_LORA_PCC + 0.0012,
            f"Centralized LoRA bound ({CENTRALIZED_LORA_PCC:.4f})", fontsize=7.5, color=GREY)
    ax.set_xscale("log")
    ax.set_xlim(0.02, 160)
    ax.set_ylim(0.825, 0.880)
    ax.set_xlabel("Total uplink over 10 rounds (MB, log scale)")
    ax.set_ylabel("Test PCC ($r$)")
    ax.annotate("98.66% less traffic\nthan dense FedAvg", xy=(0.7825, 0.8682),
                xytext=(2.6, 0.843), fontsize=8, color=GREEN,
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2))
    fig.tight_layout()
    save(fig, "figure1_pareto_comm_vs_pcc")


def fig_hexbin(predictions_path, label):
    z = np.load(predictions_path)
    pred = np.asarray(z["predictions_raw"], dtype=float)
    obs = np.asarray(z["targets_raw"], dtype=float)
    n = len(obs)
    pcc = np.corrcoef(obs, pred)[0, 1]
    rmse = float(np.sqrt(np.mean((pred - obs) ** 2)))
    slope, intercept = np.polyfit(obs, pred, 1)

    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    lo = min(obs.min(), pred.min())
    hi = max(obs.max(), pred.max())
    pad = 0.03 * (hi - lo)
    hb = ax.hexbin(obs, pred, gridsize=55, cmap="viridis", norm=LogNorm(),
                   mincnt=1, linewidths=0.1)
    ax.plot([lo, hi], [lo, hi], color=RED, ls="--", lw=1.2, label="Identity")
    xs = np.array([lo, hi])
    ax.plot(xs, slope * xs + intercept, color="black", lw=1.4, label="Linear fit")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Observed $\ln(\mathrm{IC}_{50})$")
    ax.set_ylabel(r"Predicted $\ln(\mathrm{IC}_{50})$")
    ax.set_title(f"Predicted vs observed ({label})", loc="left", fontweight="bold")
    ax.text(0.03, 0.97, f"PCC = {pcc:.4f}\nRMSE = {rmse:.4f}\n$N$ = {n:,}",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85,
                      edgecolor=GREY, linewidth=0.6))
    ax.legend(frameon=False, loc="lower right")
    cb = fig.colorbar(hb, ax=ax, shrink=0.92)
    cb.set_label("Count (log scale)", fontsize=8)
    fig.tight_layout()
    save(fig, "figure5_predicted_vs_observed_hexbin")
    print(f"hexbin source={predictions_path} label={label} PCC={pcc:.4f} RMSE={rmse:.4f} N={n}")


def fig_energy():
    labels = ["Dense FedAvg\nhost CPU", "Green-FedDTI\nedge CPU", "Green-FedDTI\nTesla T4"]
    latency = [27.53, 1.16, 2.05]
    energy = [231.91, 11.97, 35.15]
    colors = [RED, GREEN, BLUE]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, vals, ylabel, title, fmt in [
        (axes[0], latency, "Latency per round (s)", "(a) Latency", "{:.2f} s"),
        (axes[1], energy, "Energy per round (mWh)", "(b) Energy", "{:.2f} mWh"),
    ]:
        bars = ax.bar(labels, vals, color=colors, width=0.62)
        ax.set_ylabel(ylabel)
        panel_label(ax, title)
        ax.tick_params(axis="x", labelsize=7.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.03, fmt.format(v),
                    ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, max(vals) * 1.22)
    axes[0].annotate("23.7$\\times$ speedup\n(edge vs dense)", xy=(1, 1.16),
                     xytext=(0.55, 15), fontsize=8, color=GREEN,
                     arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2))
    axes[1].annotate("94.84% less energy\n(edge vs dense)", xy=(1, 11.97),
                     xytext=(0.55, 130), fontsize=8, color=GREEN,
                     arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2))
    fig.tight_layout()
    save(fig, "figure2_energy_latency_breakdown")


def fig_ablation_panel():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))

    # (a) Caching: grouped normalised bars with value labels
    ax = axes[0]
    cats = ["Time\n(s)", "Energy\n(mWh)"]
    on = [0.25, 2.7356]
    off = [1.28, 14.12]
    x = np.arange(2)
    w = 0.36
    # Plot each quantity on its own scale via twin axes is messy at small size;
    # use two bar pairs with explicit value labels and a shared relative axis.
    on_rel = [100 * on[0] / off[0], 100 * on[1] / off[1]]
    off_rel = [100, 100]
    ax.bar(x - w / 2, off_rel, w, color=GREY, label="Cache OFF")
    ax.bar(x + w / 2, on_rel, w, color=GREEN, label="Cache ON")
    for xi, v, raw in zip(x - w / 2, off_rel, ["1.28 s", "14.12 mWh"]):
        ax.text(xi, v + 3, raw, ha="center", fontsize=7.5)
    for xi, v, raw in zip(x + w / 2, on_rel, ["0.25 s", "2.7356 mWh"]):
        ax.text(xi, v + 3, raw, ha="center", fontsize=7.5, color=GREEN)
    ax.set_xticks(x, cats)
    ax.set_ylabel("Relative to cache OFF (%)")
    ax.set_ylim(0, 125)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    panel_label(ax, "(a) Caching: Client 1, 1 epoch\n5.06$\\times$, 80.63% saved")

    # (b) Rank ablation
    ax = axes[1]
    ranks = [4, 8, 16]
    pcc = [0.8671, 0.8661, 0.8665]
    uplink = [0.3912, 0.7825, 1.5649]
    ax.plot(ranks, pcc, "o-", color=GREEN, lw=2, ms=6)
    for r, y, u, dx in zip(ranks, pcc, uplink, [14, 0, -6]):
        ax.annotate(f"{y:.4f}\n{u:.4f} MB", (r, y), textcoords="offset points",
                    xytext=(dx, 9), ha="center", fontsize=7.5)
    ax.set_xticks(ranks)
    ax.set_xlabel("LoRA rank $r$")
    ax.set_ylabel("Test PCC ($r$)")
    ax.set_ylim(0.862, 0.872)
    ax.set_xlim(2.2, 17.8)
    panel_label(ax, "(b) Rank ablation (flat)")

    # (c) Seed stability
    ax = axes[2]
    seeds = [42, 123, 456]
    seed_pcc = [0.8682, 0.8672, 0.8685]
    mean, std = 0.8680, 0.0007
    ax.axhspan(mean - std, mean + std, color=GREEN, alpha=0.15,
               label="Mean $\\pm$ std")
    ax.axhline(mean, color=GREEN, ls="--", lw=1.4, label=f"Mean {mean:.4f}")
    ax.scatter(range(len(seeds)), seed_pcc, s=65, color=GREEN, zorder=3, edgecolors="white")
    for s, y in zip(range(len(seeds)), seed_pcc):
        ax.annotate(f"{y:.4f}", (s, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=7.5)
    ax.set_xticks(range(len(seeds)), seeds)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Test PCC ($r$)")
    ax.set_ylim(0.8655, 0.8705)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    panel_label(ax, "(c) Seed stability\n0.8680 $\\pm$ 0.0007")
    fig.tight_layout()
    save(fig, "figure8_ablation_panel")


def fig_tissue():
    tissues = ["Lung", "Lymphoid", "Breast", "Esophagus/\nStomach", "Unseen\naggregate"]
    global_pcc = [0.8816, 0.9146, 0.8641, 0.8908, 0.8682]
    isolated = [0.8546, 0.8132, 0.8382, 0.8457, np.nan]
    x = np.arange(len(tissues))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    b1 = ax.bar(x - w / 2, global_pcc, w, color=GREEN, label="Global adapter (federated)")
    b2 = ax.bar(x + w / 2, isolated, w, color=GREY, label="Isolated baseline")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.4f}",
                        ha="center", va="bottom", fontsize=7.5)
    for xi, g, iso in zip(x, global_pcc, isolated):
        if np.isfinite(iso):
            ax.annotate(f"+{g - iso:.4f}", (xi, max(g, iso) + 0.028),
                        ha="center", fontsize=8, color=GREEN, fontweight="bold")
    ax.text(x[-1] + w / 2, 0.815, "n/a", ha="center", fontsize=8, color=GREY)
    ax.set_xticks(x, tissues)
    ax.set_ylabel("Test PCC ($r$)")
    ax.set_ylim(0.78, 0.97)
    ax.set_xlim(-0.6, 4.85)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("Per-tissue PCC: federation gain over isolated training",
                 loc="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "figure6_tissue_silo_breakdown")


def fig_aggregation():
    fig, ax = plt.subplots(figsize=(3.8, 3.1))
    ax.plot(ROUNDS, CPU_VAL_PCC, "o-", color=GREEN, lw=2, ms=4,
            label="Sample-weighted (main)")
    ax.plot(ROUNDS, UNWEIGHTED_VAL_PCC, "s--", color=ORANGE, lw=2, ms=4,
            label="Equal-weight (1/$K$)")
    ax.scatter([10], [0.8807], s=80, facecolors="none", edgecolors=GREEN, linewidths=1.6)
    ax.scatter([10], [0.8792], s=80, facecolors="none", edgecolors=ORANGE, linewidths=1.6)
    ax.text(0.03, 0.97,
            "Final test PCC (seed 42):\nweighted 0.8682\nequal-weight 0.8698",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9,
                      edgecolor=GREY, linewidth=0.6))
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Validation PCC ($r$)")
    ax.set_xticks(ROUNDS)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Aggregation weighting ablation", loc="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "figure7_aggregation_mechanism_ablation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions",
                        default=str(Path.home() / "workspace/results/test_predictions_t4.npz"),
                        help="NPZ with predictions_raw/targets_raw for hexbin")
    parser.add_argument("--label", default="Tesla T4, seed 42",
                        help="Device label shown in hexbin title")
    args = parser.parse_args()

    fig_convergence()
    fig_pareto()
    fig_hexbin(args.predictions, args.label)
    fig_energy()
    fig_ablation_panel()
    fig_tissue()
    fig_aggregation()


if __name__ == "__main__":
    main()
