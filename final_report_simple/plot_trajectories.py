"""Plot the prespecified trajectory comparison from a saved checkpoint replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import msgpack_restore
from jax.experimental.ode import odeint
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter

from plot_sample_distributions import (
    ARCHIVE, COLORS, CONTOUR, FROZEN_RECORDS, HERE, INK, MUTED, setup_target, target_contours,
)
from exe_flow_matching import VectorFieldNet
from matplotlib import pyplot as plt


SEEDS = (0, 1, 1024)
METHODS = (("iid", "independent", "IID"), ("ot", "ot", "OT"))
CONDITION = "4-mode-k10"
START_COUNT = 128
SHOW_COUNT = 24
TIMES = np.linspace(0, 1, 101)
MIN_DISPLACEMENT = 1e-3


def checkpoint(seed, method, pairing):
    saved = ARCHIVE / CONDITION / f"seed-{seed}" / method
    config = json.loads((saved / "config.json").read_text())
    expected = {
        "example": "4-mode", "dim": 2, "seed": seed, "pairing": pairing, "k_q": 10,
        "train_steps": 5000, "particles": START_COUNT, "width": 128, "fourier": 128,
        "reference_scale": 1.0, "rtol": 1e-5, "atol": 1e-5, "jax_version": "0.4.38",
    }
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError(f"Unexpected checkpoint configuration in {saved}")
    params_path = saved / pairing / "params.msgpack"
    params = params_path.read_bytes()
    digest = sha256(params).hexdigest()
    frozen = json.loads((FROZEN_RECORDS / CONDITION / f"seed-{seed}" / f"{method}.json").read_text())
    if frozen["checkpoint"]["sha256"] != digest:
        raise ValueError(f"Checkpoint differs from the frozen study in {params_path}")
    return config, params, digest, saved / pairing / "flow_samples.npy"


def replay(output):
    if output.exists():
        raise FileExistsError(output)
    if jax.__version__ != "0.4.38" or jax.default_backend() != "cpu":
        raise RuntimeError("Use CPU JAX 0.4.38 for checkpoint replay")

    paths = []
    checksums = []
    endpoint_errors = []
    for seed in SEEDS:
        pair = []
        keys = jax.random.split(jax.random.PRNGKey(seed), 6)
        source_key = jax.random.split(keys[5], 3)[0]
        for method, pairing, _ in METHODS:
            started = perf_counter()
            config, params, digest, archived_samples = checkpoint(seed, method, pairing)
            starts = jax.random.normal(source_key, (config["eval_samples"], 2))[:START_COUNT]
            target = setup_target(SimpleNamespace(**config))
            widths = [config["width"]] * 2
            field = VectorFieldNet(jax.random.normal(keys[2], (config["fourier"],)),
                                   jax.grad(target.logprob), widths, widths, widths)
            times = jnp.asarray(TIMES)

            def integrate(start, parameters):
                def velocity(position, time):
                    return field.apply(parameters, position, time)

                return odeint(velocity, start, times, rtol=config["rtol"], atol=config["atol"], mxstep=1000)

            solve = jax.jit(jax.vmap(integrate, in_axes=(0, None)))
            positions = np.asarray(solve(starts, msgpack_restore(params)))
            if not np.isfinite(positions).all():
                raise RuntimeError(f"Nonfinite positions for seed {seed}, {method}")
            np.testing.assert_array_equal(positions[:, 0], starts)
            pair.append(positions)
            checksums.append(digest)
            archived_endpoints = np.load(archived_samples, allow_pickle=False)[:START_COUNT]
            endpoint_distance = np.linalg.norm(positions[:, -1] - archived_endpoints, axis=-1)
            endpoint_errors.append(np.quantile(endpoint_distance, (0.5, 0.95)))
            print(f"{seed} {method}: {perf_counter() - started:.2f} s", flush=True)
        np.testing.assert_array_equal(pair[0][:, 0], pair[1][:, 0])
        paths.append(pair)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, seeds=SEEDS, methods=[method for method, _, _ in METHODS], times=TIMES,
                        positions=paths, condition=CONDITION, checkpoint_sha256=checksums,
                        endpoint_error_median_p95=endpoint_errors)


def length_ratios(positions):
    lengths = np.linalg.norm(np.diff(positions, axis=-2), axis=-1).sum(axis=-1)
    displacements = np.linalg.norm(positions[..., -1, :] - positions[..., 0, :], axis=-1)
    usable = displacements >= MIN_DISPLACEMENT
    ratios = np.divide(lengths, displacements, out=np.full_like(lengths, np.nan), where=usable)
    if (ratios[usable] < 1 - 1e-10).any():
        raise ValueError("A computed polyline is shorter than its endpoint distance")
    return ratios, np.count_nonzero(~usable, axis=-1)


def plot(data, output):
    with np.load(data, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["seeds"], SEEDS)
        np.testing.assert_array_equal(saved["times"], TIMES)
        np.testing.assert_array_equal(saved["methods"], [method for method, _, _ in METHODS])
        paths = saved["positions"]
    if paths.shape != (len(SEEDS), len(METHODS), START_COUNT, len(TIMES), 2):
        raise ValueError("Unexpected positions array shape")
    np.testing.assert_array_equal(paths[:, 0, :, 0], paths[:, 1, :, 0])
    ratios, omitted = length_ratios(paths)
    quartiles = np.nanquantile(ratios, (0.25, 0.5, 0.75), axis=-1)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "mathtext.fontset": "dejavusans", "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(7.5, 5.84))
    colorbar_ax = fig.add_axes((0.32, 0.369, 0.40, 0.014))
    target = setup_target(SimpleNamespace(example="4-mode", dim=2, particles=START_COUNT))
    density_grid, density, levels = target_contours(target)
    time_norm = Normalize(0, 1)
    shown = paths[0, :, :SHOW_COUNT]
    limit = max(15, int(np.ceil(np.max(np.abs(shown)) / 5)) * 5)
    ticks = (-limit + 5, 0, limit - 5)
    for index, (_, _, label) in enumerate(METHODS):
        ax = fig.add_axes((0.094 + index * 0.454, 0.435, 0.398, 0.485))
        ax.contourf(density_grid, density_grid, density, levels=(*levels, density.max() * 1.01),
                    colors=("#F4F9F7", "#EDF4F1", "#E4F0EB"), zorder=0)
        ax.contour(density_grid, density_grid, density, levels=levels, colors=CONTOUR,
                   alpha=0.45, linewidths=0.68, linestyles=(":", "--", "-"), zorder=1)
        curves = shown[index]
        segments = np.stack((curves[:, :-1], curves[:, 1:]), axis=2).reshape(-1, 2, 2)
        lines = LineCollection(segments, cmap="viridis", norm=time_norm, linewidths=1.55,
                               alpha=0.83, capstyle="round", zorder=3)
        lines.set_array(np.tile((TIMES[:-1] + TIMES[1:]) * 0.5, SHOW_COUNT))
        ax.add_collection(lines)
        ax.scatter(*curves[:, 0].T, s=13, facecolors="white", edgecolors="#442660", linewidths=0.75, zorder=4)
        ax.scatter(*curves[:, -1].T, s=15, marker="D", c="#F1DF46", edgecolors="#6A611A",
                   linewidths=0.55, zorder=4)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xticks=ticks, yticks=ticks, aspect="equal")
        ax.tick_params(labelleft=index == 0, length=2.6, labelsize=8.3)
        ax.set_title(f"{label}-MFM", color=COLORS[f"{label} direct flow"],
                     fontweight="bold", fontsize=11.5, pad=7)
        ax.text(0.036, 0.954, "AB"[index], transform=ax.transAxes, va="top", ha="left",
                color=INK, fontweight="bold", fontsize=9)
        if index == 0:
            ax.set_ylabel(r"$x_2$", labelpad=1)
        for spine in ax.spines.values():
            spine.set(color="#C6D1D6", linewidth=0.65)

    colorbar = fig.colorbar(ScalarMappable(norm=time_norm, cmap="viridis"), cax=colorbar_ax,
                           orientation="horizontal", ticks=(0, 0.5, 1))
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    colorbar.ax.tick_params(length=2.2, labelsize=7.5, pad=1.4)
    colorbar.outline.set_linewidth(0)
    fig.text(0.52, 0.408, r"$x_1$", ha="center", va="center", color=INK)
    fig.text(0.300, 0.375, "Flow time", ha="right", va="center", color=MUTED, fontsize=8.5)
    fig.text(0.515, 0.986, f"Seed {SEEDS[0]} · first {SHOW_COUNT} matched starts", ha="center",
             va="top", color=MUTED, fontsize=9)
    fig.legend(handles=[
        Line2D([], [], linestyle="none", marker="o", markersize=4, markerfacecolor="white",
               markeredgecolor="#442660", label="Start"),
        Line2D([], [], linestyle="none", marker="D", markersize=4, markerfacecolor="#F1DF46",
               markeredgecolor="#6A611A", label="End"),
    ], loc="center", bbox_to_anchor=(0.838, 0.375), ncols=2, frameon=False,
        fontsize=8, labelcolor=MUTED, handletextpad=0.25, columnspacing=1.0)

    fig.text(0.094, 0.310, "Path-length ratio distributions", color=INK,
             fontsize=10.5, fontweight="bold")
    distribution_styles = (("-", "o"), ("--", "s"))
    fig.legend(handles=[
        Line2D([], [], color=COLORS[f"{label} direct flow"], linestyle=linestyle,
               marker=marker, markersize=3, linewidth=1.3, label=f"{label}-MFM")
        for (_, _, label), (linestyle, marker) in zip(METHODS, distribution_styles)
    ], loc="center right", bbox_to_anchor=(0.945, 0.315), ncols=2, frameon=False,
        borderaxespad=0, fontsize=9, labelcolor=INK, handlelength=2.3, columnspacing=1.4)
    detour = np.maximum(0, 100 * (ratios - 1))
    detour_quartiles = np.maximum(0, 100 * (quartiles - 1))
    detour_limit = max(0.15, np.nanmax(detour) * 1.07)
    for seed_index, seed in enumerate(SEEDS):
        metric_ax = fig.add_axes((0.094 + seed_index * 0.302, 0.104, 0.25, 0.159))
        for index, (_, _, label) in enumerate(METHODS):
            values = np.sort(detour[seed_index, index][np.isfinite(detour[seed_index, index])])
            color = COLORS[f"{label} direct flow"]
            linestyle, marker = distribution_styles[index]
            fraction = np.arange(1, len(values) + 1) / len(values)
            metric_ax.step(np.r_[0, values, detour_limit], np.r_[0, fraction, 1], where="post",
                           color=color, linewidth=1.3, linestyle=linestyle, zorder=3)
            low, middle, high = detour_quartiles[:, seed_index, index]
            position = -0.10 if index == 0 else -0.20
            metric_ax.plot([low, high], [position, position], color=color, linewidth=1.4)
            metric_ax.scatter(middle, position, marker=marker, s=10,
                              color=color, zorder=4)
        metric_ax.set(xlim=(-0.001, detour_limit), ylim=(-0.28, 1.04), yticks=(0, 0.5, 1))
        metric_ax.set_xscale("symlog", linthresh=0.01)
        metric_ax.set_xticks([value for value in (0, 0.01, 0.1, 1, 2.5, 10, 100)
                              if value < detour_limit])
        metric_ax.minorticks_off()
        metric_ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        metric_ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        metric_ax.grid(axis="both", color="#E7EDF0", linewidth=0.55)
        metric_ax.set_axisbelow(True)
        metric_ax.spines[["top", "right"]].set_visible(False)
        metric_ax.spines[["bottom", "left"]].set_color("#C6D1D6")
        metric_ax.tick_params(axis="both", labelleft=seed_index == 0, labelsize=7.8, length=2.6)
        metric_ax.set_title(f"{'CDE'[seed_index]}    Seed {seed}", loc="left", color=INK,
                            fontweight="bold", fontsize=9.4, pad=5)
    fig.text(0.52, 0.041, "Path length above straight line (%) · scale expanded near 0", ha="center", color=INK)
    fig.text(0.022, 0.195, "Cumulative share", rotation=90, ha="center", va="center", color=INK, fontsize=8.4)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Title": "Exploratory learned-flow geometry"})
    plt.close(fig)
    for seed, method_stats, exclusions in zip(SEEDS, quartiles.transpose(1, 2, 0), omitted):
        for (_, _, label), (q1, median, q3), excluded in zip(METHODS, method_stats, exclusions):
            print(f"{seed:4} {label:3} median={median:.4f}, IQR=[{q1:.4f}, {q3:.4f}], excluded={excluded}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "figures" / "trajectory_data.npz")
    parser.add_argument("--output", type=Path, default=HERE / "figures" / "trajectories.pdf")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--checkpoints", action="store_true", help="verify six checkpoint files without solving")
    operation.add_argument("--replay", action="store_true", help="integrate the six saved models, then plot")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.checkpoints:
        for seed in SEEDS:
            for method, pairing, _ in METHODS:
                checkpoint(seed, method, pairing)
    else:
        if args.replay:
            replay(args.data)
        plot(args.data, args.output)
