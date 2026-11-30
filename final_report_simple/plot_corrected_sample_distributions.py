"""Compare archived direct-flow draws and retained MH-corrected chain states."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import jax
import numpy as np

from plot_sample_distributions import (
    ARCHIVE, COLORS, DISPLAY_COUNT, HERE, INK, MUTED, ROWS, SEED, load_row, target_contours,
)
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


STUDY = HERE.parent / "mfm_comparison" / "sampling_budget_ablation"
ARMS = (("iid", "independent"), ("ot", "ot"))
CONTOUR_COLORS = ("#53716D", "#385A53", "#244842")
CONTOUR_STYLES = (":", "--", "-")


def corrected_clouds(condition):
    experiment = Path(condition) / f"seed-{SEED}"
    clouds = []
    protocols = []
    for method, pairing in ARMS:
        record_path = STUDY / "short" / "records" / experiment / f"{method}.json"
        record = json.loads(record_path.read_text())
        protocol = record["evaluation_protocol"]
        design = {"chains": 16, "burn": 256, "draws": 1024, "local_steps": 5, "evaluation_seed": SEED}
        if ((record["training_condition"], record["method"], record["seed"], record["budget_tier"])
                != (condition, method, SEED, "short") or any(protocol[k] != v for k, v in design.items())):
            raise ValueError(f"Unexpected longer-chain record {record_path}")

        trajectory = record["trajectory"]
        start, stop = trajectory["retained_start"], trajectory["retained_stop"]
        if (start, stop) != (protocol["burn"], protocol["burn"] + protocol["draws"]):
            raise ValueError(f"Wrong retained window in {record_path}")
        checkpoint = ARCHIVE / experiment / method / pairing / "params.msgpack"
        checkpoint_hash = sha256(checkpoint.read_bytes()).hexdigest()
        path = STUDY / "trajectories" / experiment / f"{method}.npz"
        with np.load(path, allow_pickle=False) as archive:
            identity = json.loads(archive["metadata"].item())["identity"]
            samples = archive["samples"]
            shared_prefix = sha256(samples[64:320].tobytes())
            shared_prefix.update(archive["log_target_density"][64:320].tobytes())
            if (checkpoint_hash != record["checkpoint"]["sha256"]
                    or checkpoint_hash != identity["checkpoint_sha256"]
                    or identity["method"] != method or identity["example"] != record["case"]
                    or identity["protocol"]["evaluation_seed"] != SEED
                    or shared_prefix.hexdigest() != trajectory["sha256"]
                    or samples.shape[1:] != (protocol["chains"], 2) or len(samples) < stop):
                raise ValueError(f"Trajectory identity mismatch for {path}")

        indices = np.asarray(record["discrepancy_draw_indices"])
        np.testing.assert_array_equal(indices, np.arange(2, protocol["draws"], 4))
        clouds.append(samples[start:stop][indices].reshape(DISPLAY_COUNT, 2))
        protocols.append(protocol)

    if protocols[0] != protocols[1]:
        raise ValueError(f"Longer-chain protocols differ for {condition}")
    return clouds


def plot(output):
    jax.config.update("jax_enable_x64", True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12.0,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "mathtext.fontset": "dejavusans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(10.4, 5.35))
    lefts = (0.090, 0.282, 0.453, 0.645, 0.816)
    width = 0.165
    height = width * fig.get_figwidth() / fig.get_figheight()
    middles = [left + width / 2 for left in lefts]
    colors = tuple(COLORS.values()) + (COLORS["IID direct flow"], COLORS["OT direct flow"])

    for columns, heading in (((1, 2), "Direct flow"), ((3, 4), "MH-corrected chains")):
        left, right = lefts[columns[0]], lefts[columns[-1]] + width
        fig.text((left + right) / 2, 0.956, heading, color=INK, ha="center", va="center",
                 fontsize=16, fontweight="bold")
        fig.add_artist(Line2D([left, right], [0.919, 0.919], transform=fig.transFigure,
                              color="#CAD7D9", linewidth=0.7))
    fig.text(middles[0], 0.889, "Target", ha="center", va="center", fontsize=15.8,
             color=colors[0], fontweight="bold")
    for middle, label, color in zip(middles[1:], ("IID-MFM", "OT-MFM") * 2, colors[1:]):
        fig.text(middle, 0.875, label, ha="center", va="center", color=color,
                 fontsize=14, fontweight="bold")

    for row, ((condition, title, limit, ticks), bottom) in enumerate(zip(ROWS, (0.508, 0.120))):
        target, direct_clouds = load_row(condition)
        clouds = (*direct_clouds, *corrected_clouds(condition))
        grid, density, levels = target_contours(target)
        fig.text(0.020, bottom + height / 2, title, ha="center", va="center", rotation=90,
                 color=INK, fontsize=14, fontweight="bold")
        for column, (left, color, cloud) in enumerate(zip(lefts, colors, clouds)):
            if cloud.shape != (DISPLAY_COUNT, 2) or not np.isfinite(cloud).all() or np.abs(cloud).max() > limit:
                raise ValueError(f"Invalid or clipped points in {condition} panel {column + 1}")
            ax = fig.add_axes((left, bottom, width, height))
            ax.contourf(grid, grid, density, levels=(*levels, density.max() * 1.01),
                        colors=("#F0F7F5", "#E3F0EC", "#D5E8E2"), zorder=1)
            ax.scatter(*cloud.T, s=2.6, color=color, alpha=0.22, linewidths=0, zorder=2)
            ax.contour(grid, grid, density, levels=levels, colors=CONTOUR_COLORS, linestyles=CONTOUR_STYLES,
                       linewidths=(0.68, 0.75, 0.80), zorder=3)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xticks=ticks, yticks=ticks, aspect="equal")
            ax.tick_params(length=3.5, width=0.7, labelsize=11.0, labelleft=column == 0)
            ax.grid(color="#E7EDF0", linewidth=0.62)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set(color="#C6D1D6", linewidth=0.70)
            ax.text(0.044, 0.952, "ABCDEFGHIJ"[row * len(lefts) + column], transform=ax.transAxes,
                    va="top", ha="left", color=INK, fontsize=11.4, fontweight="bold")

    fig.text(0.051, 0.474, r"$x_2$", rotation=90, ha="center", va="center", color=INK)
    fig.text(0.54, 0.063, r"$x_1$", ha="center", va="center", color=INK)
    contours = [Line2D([], [], color=color, linestyle=style, linewidth=1, label=mass)
                for color, style, mass in zip(CONTOUR_COLORS, CONTOUR_STYLES, ("95%", "80%", "50%"))]
    fig.legend(handles=[Line2D([], [], color="none", label="Target probability mass"), *contours],
               loc="lower center", bbox_to_anchor=(0.54, -0.008), frameon=False, fontsize=11.6,
               ncols=4, labelcolor=MUTED, columnspacing=1.6)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Title": "Direct-flow and MH-corrected sample distributions",
                                 "Subject": "k_Q=10, seed 0, 4096 draws or retained states per panel"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "figures" / "sample_distributions_corrected.pdf")
    plot(parser.parse_args().output)
