"""Generate publication-quality paired OT-IID comparison figures from archived JSON summaries."""
import json
import pathlib
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

if len(sys.argv) > 1:
    base_path = pathlib.Path(sys.argv[1]) / "results/frozen-v2/full/n16-b64-d256-q5/report/comparison.json"
    short_path = pathlib.Path(sys.argv[1]) / "sampling_budget_ablation/report/short/comparison.json"
else:
    base_path = pathlib.Path("work/extracted/results/results/frozen-v2/full/n16-b64-d256-q5/report/comparison.json")
    short_path = pathlib.Path("work/extracted/ablation/sampling_budget_ablation/report/short/comparison.json")

out_dir = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("artifacts/file_generation/ttl=63d/intermediate")
out_dir.mkdir(parents=True, exist_ok=True)

base = json.loads(base_path.read_text())
short = json.loads(short_path.read_text())

labels = [
    "4 modes, $k_Q=10$\n(online)",
    "4 modes, $k_Q=5000$\n(local-only)",
    "16 modes, $k_Q=10$\n(online)",
    "16 modes, $k_Q=5000$\n(local-only)",
]

COLOR_FAVOR = "#1b6b5c"    # Deep teal: 95% CI favors OT
COLOR_WORSE = "#b84a39"    # Muted terracotta: 95% CI favors IID
COLOR_NULL = "#5b6770"     # Slate gray: 95% CI includes zero

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
})

def pick_color(lo, hi, lower_is_better):
    if lower_is_better:
        if hi < 0:
            return COLOR_FAVOR
        if lo > 0:
            return COLOR_WORSE
    else:
        if lo > 0:
            return COLOR_FAVOR
        if hi < 0:
            return COLOR_WORSE
    return COLOR_NULL

# Figure 1: Efficiency (ODE steps, Coordinate ESS / total s, Mode ESS / total s)
fig, axs = plt.subplots(1, 3, figsize=(9.2, 3.05), sharey=True, layout="constrained")
panels = [
    ("ode_steps_mean", "ODE steps / solve\n(lower favors OT)", True),
    ("ess_per_total_second", "Coordinate ESS / total s\n(higher favors OT)", False),
    ("mode_ess_per_total_second", "Mode ESS / total s\n(higher favors OT)", False),
]
for ax, (key, title, lower_better) in zip(axs, panels):
    for i, c in enumerate(base["cases"]):
        v = c["comparisons"]["iid"]["metrics"][key]
        p = 100.0 * v["mean_difference"] / v["mean_reference"]
        lo, hi = np.array(v["ci95"]) * 100.0 / v["mean_reference"]
        col = pick_color(lo, hi, lower_better)
        ax.errorbar(
            p, i, xerr=[[p - lo], [hi - p]],
            fmt="o", color=col, ecolor=col, markersize=5.5,
            elinewidth=1.4, capsize=3.2, capthick=1.1, zorder=3,
        )
    ax.axvline(0, color="#555555", linestyle="--", lw=0.9, zorder=2)
    ax.set_title(title, pad=6, fontweight="bold")
    ax.set_xlabel("Relative change vs. IID (%)")
    ax.grid(axis="x", alpha=0.22, linestyle=":")
    ax.set_yticks(range(4), labels)
    ax.set_ylim(3.55, -0.55)

legend_handles = [
    Line2D([0], [0], marker="o", color=COLOR_FAVOR, lw=1.4, markersize=5.5, label="95% CI favors OT"),
    Line2D([0], [0], marker="o", color=COLOR_NULL, lw=1.4, markersize=5.5, label="95% CI crosses zero"),
]
fig.legend(handles=legend_handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.54, -0.07), fontsize=8.8)
fig.savefig(out_dir / "efficiency.pdf", bbox_inches="tight")
plt.close(fig)

# Figure 2: Accuracy (Direct-flow MMD, Direct-flow KSD U, Frozen squared MMD at 1024 cycles)
fig, axs = plt.subplots(1, 3, figsize=(9.2, 3.05), sharey=True, layout="constrained")
acc_panels = [
    (base, "mmd", "Direct-flow MMD\n(unit-bandwidth RBF)", 1e3, r"OT $-$ IID ($\times 10^{-3}$)"),
    (base, "ksd_u", "Direct-flow KSD U\n(IMQ kernel)", 1e3, r"OT $-$ IID ($\times 10^{-3}$)"),
    (short, "frozen_mmd", "Frozen squared MMD\n(1024 cycles, median RBF)", 1e3, r"OT $-$ IID ($\times 10^{-3}$)"),
]
for ax, (data, key, title, scale, xlabel) in zip(axs, acc_panels):
    for i, c in enumerate(data["cases"]):
        v = c["comparisons"]["iid"]["metrics"][key]
        p = scale * v["mean_difference"]
        lo, hi = np.array(v["ci95"]) * scale
        col = pick_color(lo, hi, lower_is_better=True)
        ax.errorbar(
            p, i, xerr=[[p - lo], [hi - p]],
            fmt="o", color=col, ecolor=col, markersize=5.5,
            elinewidth=1.4, capsize=3.2, capthick=1.1, zorder=3,
        )
    ax.axvline(0, color="#555555", linestyle="--", lw=0.9, zorder=2)
    ax.set_title(title, pad=6, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.22, linestyle=":")
    ax.set_yticks(range(4), labels)
    ax.set_ylim(3.55, -0.55)

legend_handles_acc = [
    Line2D([0], [0], marker="o", color=COLOR_FAVOR, lw=1.4, markersize=5.5, label="95% CI favors OT"),
    Line2D([0], [0], marker="o", color=COLOR_NULL, lw=1.4, markersize=5.5, label="95% CI crosses zero"),
    Line2D([0], [0], marker="o", color=COLOR_WORSE, lw=1.4, markersize=5.5, label="95% CI favors IID"),
]
fig.legend(handles=legend_handles_acc, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.54, -0.07), fontsize=8.8)
fig.savefig(out_dir / "accuracy.pdf", bbox_inches="tight")
plt.close(fig)
print("Generated efficiency.pdf and accuracy.pdf successfully.")
