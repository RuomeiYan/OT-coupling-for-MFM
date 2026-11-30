"""Render deterministic method illustrations without running a model."""

from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch


OUTPUT = Path(__file__).resolve().parent / "figures"
INK = "#172B3A"
MUTED = "#4F636D"
BORDER = "#C6D1D6"
GRID = "#E7EDF0"
IID = "#0072B2"
OT = "#D55E00"
TARGET = "#008875"
REFERENCE = "#667786"
FLOW = "#63478D"
REFERENCE_MODES = [(0.0, 0.0, 1.03, 0.92)]
TARGET_MODES = [(-1.94, 0.81, 0.52, 0.62), (1.80, -0.72, 0.63, 0.56)]
LIMITS = ((-3.48, 3.48), (-2.55, 2.55))


def schematic_points(count, modes, phase=0.0):
    """Place points on deterministic normal quantiles without sampling a model."""
    index = np.arange(count)
    radius = np.sqrt(-2 * np.log1p(-(index + 0.5) / count))
    angle = phase + index * np.pi * (3 - np.sqrt(5))
    normal = np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=-1)
    return np.concatenate([normal * [sx, sy] + [x, y] for x, y, sx, sy in modes])


def draw_density(ax, modes, *, target):
    xs = np.linspace(*LIMITS[0], 180)
    ys = np.linspace(*LIMITS[1], 145)
    xx, yy = np.meshgrid(xs, ys)
    density = np.zeros_like(xx)
    for x, y, sx, sy in modes:
        exponent = -0.5 * (((xx - x) / sx) ** 2 + ((yy - y) / sy) ** 2)
        density += np.exp(exponent) / (2 * np.pi * sx * sy * len(modes))
    levels = np.max(density) * np.array([0.10, 0.28, 0.53, 0.77])
    if target:
        fills = ("#EAF6F2", "#D6EEE6", "#BFE2D6", "#A5D6C8")
        outline = TARGET
    else:
        fills = ("#F0F3F7", "#E5ECF2", "#D7E2EB", "#C6D7E3")
        outline = REFERENCE
    ax.contourf(xs, ys, density, levels=[*levels, np.max(density) * 1.001], colors=fills,
                alpha=0.72, antialiased=True, zorder=0.5)
    ax.contour(xs, ys, density, levels=levels, colors=outline, linewidths=0.6, alpha=0.58, zorder=1)


def connect(fig, ax_from, start, ax_to, end, color, *, rad, scale=12):
    fig.add_artist(ConnectionPatch(
        start, end, "data", "data", axesA=ax_from, axesB=ax_to,
        arrowstyle="-|>", connectionstyle=f"arc3,rad={rad}", shrinkA=4.2, shrinkB=5,
        mutation_scale=scale, color=color, linewidth=1.45, clip_on=False, zorder=4,
    ))


def workflow():
    fig = plt.figure(figsize=(7.12, 2.63))
    reference_ax = fig.add_axes((0.012, 0.18, 0.356, 0.70))
    target_ax = fig.add_axes((0.630, 0.18, 0.356, 0.70))
    for ax, modes, target, phase in (
        (reference_ax, REFERENCE_MODES, False, 0.35),
        (target_ax, TARGET_MODES, True, 0.95),
    ):
        draw_density(ax, modes, target=target)
        cloud = schematic_points(56 if target else 92, modes, phase)
        ax.scatter(*cloud.T, s=5.2, color=TARGET if target else REFERENCE,
                   linewidth=0, alpha=0.42, zorder=2)
        ax.set(xlim=LIMITS[0], ylim=LIMITS[1], aspect="equal")
        ax.axis("off")

    fig.text(0.190, 0.952, r"Gaussian reference  $(t=0)$", ha="center", va="center",
             color=INK, fontsize=11.1, fontweight="bold")
    fig.text(0.808, 0.952, r"Target distribution  $(t=1)$", ha="center", va="center",
             color=TARGET, fontsize=11.1, fontweight="bold")

    x = (-1.93, 0.90)
    z = (0.72, 0.90)
    new_z = (0.02, -1.00)
    y = (1.46, -0.80)
    connect(fig, target_ax, x, reference_ax, z, FLOW, rad=0.065)
    connect(fig, reference_ax, new_z, target_ax, y, FLOW, rad=0.073)
    connect(fig, reference_ax, z, reference_ax, new_z, MUTED, rad=-0.25)

    halo = [pe.withStroke(linewidth=3, foreground="white")]
    for ax, point, mark, color, offset in (
        (target_ax, x, r"Current $x$", TARGET, (0, 6)),
        (reference_ax, z, r"$z$", REFERENCE, (0, 6)),
        (reference_ax, new_z, r"$z'$", REFERENCE, (-4, -8)),
        (target_ax, y, r"Proposal $y$", TARGET, (0, 6)),
    ):
        ax.scatter(*point, s=53, facecolor=color, edgecolor="white", linewidth=1.15, zorder=3.5)
        ax.annotate(mark, point, xytext=offset, textcoords="offset points",
                    ha="center", va="bottom" if offset[1] > 0 else "top",
                    fontsize=9.5 if ax is target_ax else 11.7, color=INK, path_effects=halo, zorder=6)

    fig.text(0.494, 0.708, "Inverse ODE", ha="center", fontsize=10, color=FLOW, fontweight="bold")
    fig.text(0.494, 0.288, "Forward ODE", ha="center", fontsize=10, color=FLOW, fontweight="bold")
    reference_ax.text(-1.30, -0.20, "Gaussian\nrandom walk", ha="center", va="center",
                      fontsize=8.7, color=INK, path_effects=halo, zorder=6)

    fig.text(0.025, 0.099, "Illustrative densities and points", ha="left", va="center",
             color=MUTED, fontsize=8.5)
    fig.text(0.975, 0.099, r"Metropolis–Hastings  ·  accept $y$ or retain $x$", ha="right", va="center",
             color=INK, fontsize=9.4)
    fig.text(0.50, 0.025, "Both ODE solves track the log-Jacobian for the acceptance test.",
             ha="center", va="center", color=MUTED, fontsize=8.5)
    fig.savefig(OUTPUT / "workflow.pdf", metadata={"Title": "A global Markovian Flow Matching proposal",
                                                    "Subject": "Method schematic with illustrative probability densities"})
    plt.close(fig)


def coupling():
    # IID matches the fixed particle input order. Only OT uses pair distances.
    reference = 0.90 * schematic_points(12, REFERENCE_MODES, phase=0.62)
    natural = 0.31 * schematic_points(6, [(0, 0, 1, 1)], phase=0.32)
    particles = np.concatenate([natural + [x, y] for x, y, _, _ in TARGET_MODES])
    iid_order = np.arange(len(reference))
    particles = particles[(5 * iid_order + 4) % len(particles)]
    squared_distances = cdist(reference, particles, metric="sqeuclidean")
    _, ot_order = linear_sum_assignment(squared_distances)

    fig, axes = plt.subplots(1, 2, figsize=(7.12, 3.24), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.062, right=0.981, bottom=0.196, top=0.841, wspace=0.115)
    for ax, (name, color, order) in zip(axes, [("IID pairing", IID, iid_order), ("OT pairing", OT, ot_order)]):
        ax.set(xlim=LIMITS[0], ylim=LIMITS[1], xticks=(-3, 0, 3), yticks=(-2, 0, 2), aspect="equal")
        ax.set_axisbelow(True)
        ax.grid(color=GRID, linewidth=0.55)
        ax.tick_params(colors=MUTED, labelsize=8.2, length=2.8, width=0.6)
        for spine in ax.spines.values():
            spine.set(color=BORDER, linewidth=0.65)
        draw_density(ax, REFERENCE_MODES, target=False)
        draw_density(ax, TARGET_MODES, target=True)

        segments = np.stack((reference, particles[order]), axis=1)
        ax.add_collection(LineCollection(segments, colors=color, linewidths=1.24, alpha=0.56, zorder=2))
        ax.scatter(*reference.T, s=28, marker="o", facecolor="white", edgecolor=INK,
                   linewidth=0.78, zorder=3)
        ax.scatter(*particles.T, s=29, marker="D", facecolor=TARGET, edgecolor="white",
                   linewidth=0.65, zorder=3)
        cost = squared_distances[iid_order, order].sum()
        ax.set_title(name, y=1.125, pad=2, fontsize=11.55, fontweight="bold", color=color)
        ax.text(0.50, 1.03, f"Squared-distance cost  {cost:.1f}", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=8.6, color=MUTED)

    points = [Line2D([], [], marker="o", color="none", markeredgecolor=INK,
                     markerfacecolor="white", markersize=5.5, label="Reference endpoints"),
              Line2D([], [], marker="D", color="none", markeredgecolor="white",
                     markerfacecolor=TARGET, markersize=6, label="Target-side endpoints")]
    fig.legend(handles=points, loc="lower center", bbox_to_anchor=(0.52, 0.047), ncol=2, frameon=False,
               fontsize=8.9, labelcolor=INK, handletextpad=0.35)
    fig.text(0.52, 0.023, "Illustrative densities and pair assignments", ha="center", va="center",
             color=MUTED, fontsize=8.25)
    fig.savefig(OUTPUT / "coupling.pdf", metadata={"Title": "Independent and optimal transport endpoint pairing",
                                                   "Subject": "Method illustration with fixed toy endpoints"})
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "mathtext.fontset": "dejavusans",
                         "pdf.fonttype": 42})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    workflow()
    coupling()
