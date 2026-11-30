"""Render the report's direct-flow scatter from the archived evaluation draws."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import jax
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mfm"))
from ot_mfm.run import setup_target


RESULTS = HERE.parent / "mfm_comparison" / "results"
ARCHIVE = RESULTS / "full" / "artifacts"
FROZEN_RECORDS = RESULTS / "frozen-v2" / "full" / "n16-b64-d256-q5" / "records"
SEED = 0  # First study seed, chosen by index rather than a diagnostic.
DISPLAY_COUNT = 4096
ROWS = (
    ("4-mode-k10", "4-mode", 15, (-10, 0, 10)),
    ("16-mode-k10", "16-mode", 20, (-15, 0, 15)),
)
COLORS = {"Target": "#008875", "IID direct flow": "#0072B2", "OT direct flow": "#D55E00"}
INK = "#172B3A"
MUTED = "#4F636D"
CONTOUR = "#32453F"


def load_row(condition):
    arms = {}
    configs = []
    for method, pairing in (("iid", "independent"), ("ot", "ot")):
        directory = ARCHIVE / condition / f"seed-{SEED}" / method
        config = json.loads((directory / "config.json").read_text())
        if (config["seed"], config["k_q"], config["pairing"]) != (SEED, 10, pairing):
            raise ValueError(f"Unexpected evaluation identity in {directory}")
        samples = np.load(directory / pairing / "flow_samples.npy", allow_pickle=False)
        if samples.shape != (config["eval_samples"], 2) or not np.isfinite(samples).all():
            raise ValueError(f"Invalid archived flow draws in {directory}")
        configs.append(config)
        arms[method] = samples[:DISPLAY_COUNT]

    iid, ot = configs
    shared = ("example", "target_centers", "dim", "particles", "eval_samples", "jax_version")
    if any(iid[key] != ot[key] for key in shared) or jax.__version__ != iid["jax_version"]:
        raise ValueError(f"Target configuration or JAX version differs for {condition}")
    target = setup_target(SimpleNamespace(**iid))
    np.testing.assert_allclose(np.asarray(target.centers), iid["target_centers"], rtol=0, atol=1e-12)
    frozen = json.loads((FROZEN_RECORDS / condition / f"seed-{SEED}" / "iid.json").read_text())
    np.testing.assert_allclose(np.asarray(target.weights), frozen["diagnostics"]["mode"]["target_weights"],
                               rtol=0, atol=1e-12)

    # Reconstruct the exact analytic reference draws from the archived evaluator's
    # truth key and full batch size. Model draws are read directly from disk.
    evaluation_key = jax.random.split(jax.random.PRNGKey(SEED), 6)[5]
    truth_key = jax.random.split(evaluation_key, 3)[1]
    truth = np.asarray(target.sample_truth(truth_key, iid["eval_samples"]))[:DISPLAY_COUNT]
    return target, (truth, arms["iid"], arms["ot"])


def target_contours(target):
    grid = np.linspace(-24, 24, 601)
    xx, yy = np.meshgrid(grid, grid)
    density = np.zeros_like(xx)
    for (cx, cy), (vx, vy), weight in zip(target.centers, target.variances, target.weights):
        vx, vy, cx, cy, weight = map(float, (vx, vy, cx, cy, weight))
        exponent = -0.5 * ((xx - cx) ** 2 / vx + (yy - cy) ** 2 / vy)
        density += weight * np.exp(exponent) / (2 * np.pi * np.sqrt(vx * vy))

    descending = np.sort(density.ravel())[::-1]
    area = (grid[1] - grid[0]) ** 2
    mass = np.cumsum(descending) * area
    np.testing.assert_allclose(mass[-1], 1.0, rtol=0, atol=1e-5)
    levels = descending[np.searchsorted(mass, (0.95, 0.80, 0.50))]
    return grid, density, levels


def plot(output):
    jax.config.update("jax_enable_x64", True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 5.55))
    fig.subplots_adjust(left=0.113, right=0.985, bottom=0.13, top=0.912, wspace=0.089, hspace=0.17)
    contour_colors = ("#53716D", "#385A53", "#244842")
    contour_styles = (":", "--", "-")
    for row_index, ((condition, title, limit, ticks), row) in enumerate(zip(ROWS, axes)):
        target, samples = load_row(condition)
        grid, density, levels = target_contours(target)
        for column, (ax, (label, color), cloud) in enumerate(zip(row, COLORS.items(), samples)):
            if len(cloud) != DISPLAY_COUNT or np.max(np.abs(cloud)) > limit:
                raise ValueError(f"The {condition} {label} panel would omit some displayed draws")
            ax.contourf(grid, grid, density, levels=(*levels, density.max() * 1.01),
                        colors=("#F0F7F5", "#E3F0EC", "#D5E8E2"), zorder=1)
            ax.scatter(*cloud.T, s=2.2, color=color, alpha=0.27, linewidths=0, zorder=2)
            ax.contour(grid, grid, density, levels=levels, colors=contour_colors,
                       linestyles=contour_styles, linewidths=(0.66, 0.69, 0.73), zorder=3)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xticks=ticks, yticks=ticks,
                   aspect="equal", adjustable="box")
            ax.tick_params(length=2.6, width=0.6, labelsize=8.1, labelleft=column == 0)
            ax.grid(color="#E7EDF0", linewidth=0.55, zorder=0)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set(color="#C6D1D6", linewidth=0.65)
            panel = "ABCDEF"[row_index * 3 + column]
            ax.text(0.045, 0.955, panel, transform=ax.transAxes, ha="left", va="top",
                    color=INK, fontsize=8.5, fontweight="bold")
            if row_index == 0:
                ax.set_title(("Target", "IID-MFM", "OT-MFM")[column],
                             fontsize=11.2, fontweight="bold", color=color, pad=9)
        label_center = (row[0].get_position().ymin + row[0].get_position().ymax) / 2
        fig.text(0.025, label_center, title, rotation=90, ha="center", va="center",
                 color=INK, fontweight="bold")

    fig.text(0.55, 0.057, r"$x_1$", ha="center", color=INK)
    fig.text(0.062, 0.514, r"$x_2$", rotation=90, ha="center", va="center", color=INK)
    contours = [Line2D([], [], color=color, linestyle=style, linewidth=0.85, label=mass)
                for color, style, mass in zip(contour_colors, contour_styles, ("95%", "80%", "50%"))]
    fig.legend(handles=[Line2D([], [], color="none", label="Target probability mass"), *contours],
               loc="lower center", bbox_to_anchor=(0.55, -0.002), frameon=False, fontsize=8.5,
               ncols=4, labelcolor=MUTED, handlelength=1.85, columnspacing=1.4)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Title": "Target and direct-flow sample distributions",
                                 "Subject": "k_Q=10, training seed 0, archived direct-flow draws"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "figures" / "sample_distributions.pdf")
    plot(parser.parse_args().output)
