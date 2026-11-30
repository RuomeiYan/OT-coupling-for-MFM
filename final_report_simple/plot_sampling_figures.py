"""Render solver work and sampling efficiency from the report's frozen records."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import t

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / "mfm_comparison" / "results" / "frozen-v2" / "full" / "n16-b64-d256-q5"
CONDITIONS = (
    ("4-mode-k10", r"4-mode, $k_Q=10$"),
    ("4-mode-k5000", r"4-mode, $k_Q=5000$"),
    ("16-mode-k10", r"16-mode, $k_Q=10$"),
    ("16-mode-k5000", r"16-mode, $k_Q=5000$"),
)
METHODS = (("iid", "IID", "#0072B2", "-", "o"), ("ot", "OT", "#D55E00", "--", "s"))
NFE = "nfe_mean"
STEPS = "ode_steps_mean"
TIME = "frozen_sampling_seconds"
ESS_RATE = "ess_per_sampling_second"
METRICS = (NFE, STEPS, TIME, ESS_RATE)
INK = "#172B3A"
MUTED = "#4F636D"
DOT = "#79909D"
GRID = "#E1E8EC"
EDGE = "#BAC9D1"
CONNECTOR = "#A4B6C0"
PANEL = "#F3F6F7"


def read_json(path):
    with path.open() as handle:
        return json.load(handle)


def paired_interval(iid, ot):
    differences = ot - iid
    mean = differences.mean()
    margin = t.ppf(0.975, len(differences) - 1) * differences.std(ddof=1) / np.sqrt(len(differences))
    return mean, mean - margin, mean + margin


def load_results():
    report = read_json(FROZEN / "report" / "comparison.json")
    cases = {case["condition"].split(" | ")[0]: case for case in report["cases"]}
    results = {}
    for condition, _ in CONDITIONS:
        comparison = cases[condition]["comparisons"]["iid"]
        seeds = comparison["common_seeds"]
        if len(seeds) != 10 or len(set(seeds)) != 10:
            raise ValueError(f"Expected ten distinct matched seeds for {condition}")

        pairs = []
        for seed in seeds:
            records = []
            for method, *_ in METHODS:
                path = FROZEN / "records" / condition / f"seed-{seed}" / f"{method}.json"
                record = read_json(path)
                if (record["training_condition"], record["method"], record["seed"]) != (condition, method, seed):
                    raise ValueError(f"Record identity does not match its path: {path}")
                if not record["execution"]["timing_valid"]:
                    raise ValueError(f"Invalid timing in {path}")

                counts = record["ode_work"]["aggregate"]
                if counts["solves"] != 10240 or counts["solves"] != counts["completed_solves"]:
                    raise ValueError(f"Unexpected count of completed solves in {path}")
                np.testing.assert_allclose(
                    [record["metrics"][NFE], record["metrics"][STEPS]],
                    [counts["nfe_mean"], counts["steps_mean"]], rtol=0, atol=1e-12,
                )
                np.testing.assert_allclose(counts["nfe_mean"], 2 + 6 * counts["steps_mean"],
                                           rtol=0, atol=1e-12)
                records.append(record)

            iid, ot = records
            if iid["evaluation_protocol"] != ot["evaluation_protocol"]:
                raise ValueError(f"Frozen sampling protocols differ for {condition}, seed {seed}")
            for metric in (TIME, ESS_RATE):
                context = iid["timing_contexts"][metric]
                if not context["exclusive"] or context != ot["timing_contexts"][metric]:
                    raise ValueError(f"Incompatible {metric} timing for {condition}, seed {seed}")
            pairs.append(records)

        results[condition] = {}
        for metric in METRICS:
            iid, ot = np.asarray([[record["metrics"][metric] for record in pair] for pair in pairs]).T
            mean, low, high = paired_interval(iid, ot)
            summary = comparison["metrics"][metric]
            if summary["seeds"] != seeds or summary["n"] != len(seeds) or summary["excluded_seeds"]:
                raise ValueError(f"The summary uses a different set of pairs for {condition}, {metric}")
            np.testing.assert_allclose(
                [iid.mean(), ot.mean(), mean, low, high, 100 * mean / iid.mean()],
                [summary["mean_reference"], summary["mean_ot"], summary["mean_difference"],
                 *summary["ci95"], summary["relative_difference_percent"]],
                rtol=1e-10, atol=1e-10,
            )
            results[condition][metric] = iid, ot
    return results


def paired_axes(fig, grid, panel_row, results, metric, observed, effect):
    raw = fig.add_subplot(grid[panel_row, 0])
    diff = fig.add_subplot(grid[panel_row, 1], sharey=raw)
    changes = fig.add_subplot(grid[panel_row, 2], sharey=raw)
    changes.set_axis_off()
    raw.set_yticks(np.arange(len(CONDITIONS)), [label for _, label in CONDITIONS])
    raw.set_ylim(len(CONDITIONS) - 0.45, -0.53)
    for ax, (label, limits, ticks) in zip((raw, diff), (observed, effect)):
        ax.set(xlim=limits, xticks=ticks, xlabel=label)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.55)
        ax.tick_params(axis="y", length=0, labelleft=ax is raw, pad=6)
        ax.tick_params(axis="x", length=2.8, color=EDGE, pad=2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(EDGE)
    diff.axvline(0, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)

    _, raw_limits, _ = observed
    _, diff_limits, _ = effect
    for row, (condition, _) in enumerate(CONDITIONS):
        iid, ot = results[condition][metric]
        differences = ot - iid
        mean, low, high = paired_interval(iid, ot)
        if (min(iid.min(), ot.min()) < raw_limits[0] or max(iid.max(), ot.max()) > raw_limits[1]
                or min(differences.min(), low) < diff_limits[0] or max(differences.max(), high) > diff_limits[1]):
            raise ValueError(f"Plot limits hide observations for {condition}, {metric}")

        if row % 2 == 0:
            for ax in (raw, diff, changes):
                ax.axhspan(row - 0.46, row + 0.46, color=PANEL, linewidth=0, zorder=0)
        seed_rows = row + np.linspace(-0.37, 0.37, len(iid))
        raw.hlines(seed_rows, np.minimum(iid, ot), np.maximum(iid, ot), color=CONNECTOR, linewidth=0.62, zorder=2)
        for values, (_, _, color, _, marker) in zip((iid, ot), METHODS):
            raw.scatter(values, seed_rows, s=10.0, color=color, marker=marker, edgecolor="white",
                        linewidth=0.23, zorder=3)

        offsets = np.resize((-0.29, -0.13, -0.21), len(differences))
        diff.scatter(differences, row + offsets, s=12, color=DOT, edgecolor="white",
                     linewidth=0.3, zorder=3)
        diff.errorbar(mean, row + 0.17, xerr=[[mean - low], [high - mean]], fmt="D",
                      color=INK, capsize=2.0, elinewidth=1.25, markersize=4.1, zorder=4)
        relative = f"{100 * mean / iid.mean():+.1f}%".replace("-", "\N{MINUS SIGN}")
        directional = high < 0 or low > 0
        changes.text(0.50, row + 0.06, relative, ha="center", va="center", fontsize=8.55,
                     color=INK if directional else MUTED, fontweight="bold" if directional else "normal")
    return raw, diff, changes


def paired_legend(fig):
    handles = [Line2D([], [], color=color, marker=marker, linestyle="none", markersize=4.4, label=method)
               for _, method, color, _, marker in METHODS]
    handles.extend((
        Line2D([], [], color=DOT, marker="o", linestyle="none", markersize=4.4, label="Seed difference"),
        Line2D([], [], color=INK, marker="D", markersize=4.1, label="Paired mean and 95% CI"),
    ))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.57, 0.003), ncol=4,
               frameon=False, fontsize=8.35, labelcolor=MUTED, handletextpad=0.35, columnspacing=1.1)


def draw_solver_work(results, output):
    fig = plt.figure(figsize=(7.2, 2.66))
    grid = fig.add_gridspec(1, 3, width_ratios=(1.55, 1.36, 0.34), wspace=0.105,
                           left=0.197, right=0.986, bottom=0.25, top=0.69)
    raw, diff, changes = paired_axes(fig, grid, 0, results, NFE,
                                    ("Mean NFE per solve", (140, 320), (150, 200, 250, 300)),
                                    ("OT − IID (NFE per solve)", (-74, 5), (-60, -40, -20, 0)))
    raw_steps = raw.secondary_xaxis("top", functions=(lambda x: (x - 2) / 6, lambda x: 2 + 6 * x))
    diff_steps = diff.secondary_xaxis("top", functions=(lambda x: x / 6, lambda x: 6 * x))
    for axis, label, ticks in (
        (raw_steps, "Mean attempted steps per solve", (25, 30, 35, 40, 45, 50)),
        (diff_steps, "OT − IID (attempted steps per solve)", (-10, -5, 0)),
    ):
        axis.set_xticks(ticks)
        axis.set_xlabel(label, fontsize=8.1, labelpad=2)
        axis.tick_params(length=2.6, color=EDGE, labelsize=7.8, pad=2)
        axis.spines["top"].set_color(EDGE)
    for ax, heading in ((raw, "Observed seed means"), (diff, "Paired change")):
        fig.text(ax.get_position().x0, 0.94, heading, fontsize=10.6, weight="bold", va="top")
    fig.text(changes.get_position().x0 + changes.get_position().width / 2, 0.762, "% change",
             color=MUTED, fontsize=8.2, ha="center", va="bottom")
    paired_legend(fig)
    save(fig, output, "Observed and paired changes in ODE solver work")


def draw_sampling_efficiency(results, output):
    fig = plt.figure(figsize=(7.2, 3.45))
    grid = fig.add_gridspec(2, 3, width_ratios=(1.55, 1.36, 0.34), hspace=0.88, wspace=0.105,
                           left=0.197, right=0.986, bottom=0.185, top=0.895)
    for row, (metric, heading, observed, effect) in enumerate((
        (TIME, "Retained sampling time", ("Seconds", (45, 100), (50, 60, 70, 80, 90, 100)),
         ("OT − IID (seconds)", (-24, 10), (-20, -10, 0, 10))),
        (ESS_RATE, "Effective samples per second", ("ESS/s", (1, 17.5), (2, 6, 10, 14)),
         ("OT − IID (ESS/s)", (-2.5, 7), (-2, 0, 2, 4, 6))),
    )):
        raw, diff, changes = paired_axes(fig, grid, row, results, metric, observed, effect)
        raw.set_title(heading, fontsize=10.35, weight="bold", loc="left", pad=5)
        diff.set_title("Paired change", fontsize=10.35, weight="bold", loc="left", pad=5)
        changes.set_title("% change", fontsize=8.2, color=MUTED, pad=5)
    paired_legend(fig)
    save(fig, output, "Observed and paired changes in retained sampling efficiency")


def draw_ecdf(results, output):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.12), sharex=True, sharey=True)
    xlim = (140, 320)
    fig.subplots_adjust(left=0.120, right=0.979, bottom=0.235, top=0.91, hspace=0.38, wspace=0.17)
    for ax, (condition, label) in zip(axes.flat, CONDITIONS):
        ax.set_title(label, loc="left", fontsize=9.7, fontweight="bold", pad=5)
        ax.set(xlim=xlim, ylim=(-0.23, 1.05), xticks=(150, 200, 250, 300),
               yticks=(0, 0.5, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(color=GRID, linewidth=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.8, color=EDGE, pad=3)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(EDGE)

        for rug_y, values, (_, method, color, style, marker) in zip((-0.078, -0.165), results[condition][NFE], METHODS):
            points, counts = np.unique(values, return_counts=True)
            if points[0] < xlim[0] or points[-1] > xlim[1]:
                raise ValueError(f"ECDF limits hide observations for {condition}, {method}")
            cumulative = np.cumsum(counts) / len(values)
            ax.step([xlim[0], *points, xlim[1]], [0, *cumulative, 1], where="post",
                    color=color, linestyle=style, linewidth=1.4)
            ax.scatter(points, cumulative, color=color, edgecolor="white", linewidth=0.3,
                       marker=marker, s=10, zorder=3)
            ax.vlines(values, rug_y - 0.04, rug_y + 0.04, color=color, linewidth=0.67, alpha=0.80)

    fig.supylabel("Cumulative share of seeds", x=0.030, y=0.575)
    fig.supxlabel("Mean NFE per solve", x=0.55, y=0.103)
    fig.legend(handles=[Line2D([], [], label=method, color=color, linestyle=style, linewidth=1.55,
                               marker=marker, markersize=4) for _, method, color, style, marker in METHODS],
               loc="lower center", bbox_to_anchor=(0.55, 0.000), ncol=2, frameon=False,
               fontsize=8.4, labelcolor=MUTED)
    save(fig, output, "Empirical distributions of seed mean function evaluations")


def save(fig, output, title):
    fig.savefig(output, metadata={"Title": title, "Subject": "Ten paired seeds per setting, frozen-v2 evaluation"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
    })
    results = load_results()
    draw_solver_work(results, output / "nfe_effects.pdf")
    draw_ecdf(results, output / "nfe_distribution.pdf")
    draw_sampling_efficiency(results, output / "sampling_effects.pdf")


if __name__ == "__main__":
    main()
