"""Summarize paired frozen-chain sampling-budget changes for the Gaussian mixtures."""

import argparse
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import NamedTuple

from compare import METHODS, RunRecord, has_frozen_protocol, summarize_metric


BUDGETS = {
    "current": {"burn": 64, "draws": 256},
    "short": {"burn": 256, "draws": 1024},
    "medium": {"burn": 500, "draws": 2000},
    "long": {"burn": 1000, "draws": 5000},
}
TARGET_ROWS = {
    "4-mode": ("4-mode-k10", "4-mode-k5000"),
    "gaussian-mixture": ("16-mode-k10", "16-mode-k5000"),
}
METRICS = {
    "frozen_mmd": "lower",
    "frozen_ksd_u": "lower",
    "frozen_ksd_v": "lower",
    "mode_weight_tv": "lower",
    "rhat_max": None,
    "mode_rhat_max": None,
    "ess_bulk_min": "higher",
    "ess_tail_min": "higher",
    "ess_log_density": "higher",
    "ess_mode_responsibility_min": "higher",
    "ess_mode_tail_min": "higher",
    "mode_switching_rate": None,
}
UNSCALED_METRICS = {"frozen_mmd", "frozen_ksd_u", "rhat_max", "mode_rhat_max"}
SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")


class BudgetRun(NamedTuple):
    checkpoint: str | None
    trajectory: str | None
    stats: RunRecord


def digest(metadata):
    value = metadata.get("sha256") if isinstance(metadata, dict) else None
    return value.lower() if isinstance(value, str) and SHA256.fullmatch(value) else None


def trajectory_digest(metadata, budget):
    if (isinstance(metadata, dict) and metadata.get("retained_start") == budget["burn"]
            and metadata.get("retained_stop") == budget["burn"] + budget["draws"]):
        return digest(metadata)
    return None


def load_tier(tier, directory):
    records = {}
    if not directory.is_dir():
        return records
    for path in sorted(directory.rglob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            continue
        case, row, method = (record.get(key) for key in ("case", "training_condition", "method"))
        if not isinstance(case, str) or row not in TARGET_ROWS.get(case, ()) or method not in METHODS:
            continue
        seed = record.get("seed")
        protocol = record.get("evaluation_protocol")
        metrics = record.get("metrics")
        if type(seed) is not int or not isinstance(metrics, dict):
            raise ValueError(f"{path} requires an integer seed and a metrics object")
        if not has_frozen_protocol(protocol) or not isinstance(protocol.get("discrepancy"), dict) or not protocol["discrepancy"]:
            raise ValueError(f"{path} requires the new frozen discrepancy protocol")
        if any(protocol[key] != value for key, value in BUDGETS[tier].items()):
            raise ValueError(f"{path} does not use the specified {tier} burn-in and retained budget")
        if protocol["evaluation_seed"] != seed or protocol["chains"] != 16 or protocol["local_steps"] != 5:
            raise ValueError(f"{path} does not use the matched seed, 16 chains, and five local moves")
        discrepancy = protocol["discrepancy"]
        if (discrepancy.get("draws_per_chain") != 256 or discrepancy.get("chains") != 16
                or discrepancy.get("sample_count") != 4096 or discrepancy.get("reference_count") != 4096
                or not all(digest({"sha256": discrepancy.get(key)}) for key in ("reference_sha256", "target_sha256"))):
            raise ValueError(f"{path} requires 4096 frozen draws and a verified 4096-draw exact-mixture reference")
        key = (case, row, method, seed)
        if key in records:
            raise ValueError(f"Duplicate record {key} in {path} and {records[key].stats.path}")
        # Direct-flow discrepancy is a separate experiment. The nested comparison uses only retained-chain metrics.
        science_protocol = {name: value for name, value in protocol.items() if name != "direct_flow"}
        stats = RunRecord(path, metrics, False, {}, science_protocol)
        records[key] = BudgetRun(digest(record.get("checkpoint")), trajectory_digest(record.get("trajectory"), BUDGETS[tier]), stats)
    return records


def metric_summaries(first, reference, seeds, *, contrast):
    metrics = {}
    for name, direction in METRICS.items():
        result = summarize_metric(first, reference, seeds, name, direction if contrast == "ot" else None)
        result["mean_method" if contrast == "ot" else "mean_tier"] = result.pop("mean_ot")
        if contrast != "ot":
            result["mean_current"] = result.pop("mean_reference")
        if name in UNSCALED_METRICS:
            result["relative_difference_percent"] = None
        metrics[name] = result
    return metrics


def within_tier(records):
    groups = {}
    for (case, row, method, seed), record in records.items():
        groups.setdefault((case, row), {name: {} for name in METHODS})[method][seed] = record.stats
    cases = []
    for (case, row), methods in sorted(groups.items()):
        comparisons = {}
        for reference in ("iid", "original"):
            common = sorted(methods["ot"].keys() & methods[reference].keys())
            comparisons[reference] = {
                "common_seeds": common,
                "metrics": metric_summaries(methods["ot"], methods[reference], common, contrast="ot"),
            }
        cases.append({
            "case": case, "training_condition": row, "comparisons": comparisons,
            "seeds_by_method": {method: sorted(runs) for method, runs in methods.items()},
        })
    return {"difference": "OT minus reference", "primary_reference": "iid", "confidence_level": 0.95, "cases": cases}


def same_checkpoint_and_trajectory(tier, current):
    if not tier.checkpoint or not current.checkpoint:
        return "checkpoint_unverified"
    if tier.checkpoint != current.checkpoint:
        return "checkpoint_mismatch"
    if not tier.trajectory or not current.trajectory:
        return "trajectory_unverified"
    return "trajectory_mismatch" if tier.trajectory != current.trajectory else None


def cross_tier(tier_runs, current_runs):
    common = sorted(tier_runs.keys() & current_runs.keys())
    exclusions = {name: [] for name in ("checkpoint_unverified", "checkpoint_mismatch",
                                        "trajectory_unverified", "trajectory_mismatch")}
    current, tier = {}, {}
    for seed in common:
        first, reference = tier_runs[seed], current_runs[seed]
        reason = same_checkpoint_and_trajectory(first, reference)
        if reason:
            exclusions[reason].append(seed)
            continue
        # Match every scientific protocol field other than the two budget settings
        # intentionally varied in this experiment.
        protocol = {**first.stats.evaluation_protocol, **BUDGETS["current"]}
        tier[seed] = first.stats._replace(evaluation_protocol=protocol)
        current[seed] = reference.stats
    paired = sorted(tier)
    return {
        "tier_seeds": sorted(tier_runs), "current_seeds": sorted(current_runs), "common_seeds": common,
        "checkpoint_and_trajectory_matched_seeds": paired,
        "pairing_exclusions": exclusions,
        "metrics": metric_summaries(tier, current, paired, contrast="budget"),
    }


def compare_budgets(tiers):
    groups = {}
    for tier, records in tiers.items():
        for (case, row, method, seed), record in records.items():
            groups.setdefault((case, row, method), {}).setdefault(tier, {})[seed] = record
    comparisons = []
    for (case, row, method), runs in (sorted(groups.items()) if tiers.get("current") else ()):
        comparisons.append({
            "case": case, "training_condition": row, "method": method,
            "tiers": {tier: cross_tier(runs.get(tier, {}), runs.get("current", {}))
                      for tier in tiers if tier != "current"},
        })
    return {
        "difference": "larger tier minus current", "confidence_level": 0.95,
        "budgets": BUDGETS, "metric_names": list(METRICS),
        "record_counts": {tier: len(records) for tier, records in tiers.items()},
        "comparisons": comparisons,
        "within_tier": {tier: within_tier(records) for tier, records in tiers.items()},
    }


def number(value):
    return "—" if value is None else f"{value:.6g}"


def append_metric_table(lines, metrics, first_key, second_key, first_label, second_label):
    lines.extend([
        f"| Metric | n | Seeds | {first_label} mean | {second_label} mean | Difference | Relative change | 95% paired interval |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for name, value in metrics.items():
        seeds = ", ".join(map(str, value["seeds"])) or "—"
        interval = "—" if value["ci95"] is None else "[{:.6g}, {:.6g}]".format(*value["ci95"])
        relative = "—" if value["relative_difference_percent"] is None else f"{value['relative_difference_percent']:+.2f}%"
        means = [number(value[key]) for key in (first_key, second_key, "mean_difference")]
        lines.append("| " + " | ".join([name, str(value["n"]), seeds, *means, relative, interval]) + " |")
    lines.append("")

def render_cross_tier(summary):
    lines = [
        "# Gaussian frozen sampling-budget ablation", "",
        "Each pair uses the same target, trained checkpoint, seed, and underlying trajectory. The burn-in and "
        "retained slices change across tiers. Frozen discrepancy metrics compare the same number of retained "
        "states per chain, and MMD uses a fixed exact-mixture reference for each target and seed. The squared "
        "MMD and KSD U estimators can yield signed values, and both are descriptive for autocorrelated draws.", "",
        "Differences are the larger tier minus current. The table reports the seed-paired mean differences and "
        "two-sided 95% t intervals, which require at least two usable pairs. Relative changes use positive comparable "
        "means and are omitted for the signed discrepancy estimators and R-hat. The tables describe finite-budget "
        "sensitivity on these checkpoints. Testing numerical solver bias requires varying the solver settings under a fixed sampling "
        "budget. ESS uses the full retained budget and can increase with the number of retained draws.", "",
        "| Tier | Burn-in cycles | Retained cycles | Records |",
        "|---|---:|---:|---:|",
    ]
    for tier, budget in summary["budgets"].items():
        count = summary["record_counts"].get(tier)
        lines.append(f"| {tier} | {budget['burn']} | {budget['draws']} | {number(count)} |")
    lines.append("")

    if not summary["record_counts"].get("current"):
        lines.extend(["Current records have yet to be collected. For seed-paired method comparisons within the "
                      "available budgets, see the corresponding tier reports.", ""])
        for tier in summary["record_counts"]:
            if summary["record_counts"][tier]:
                lines.append(f"- [{tier.title()} paired report]({tier}/comparison.md)")
        return "\n".join(lines) + "\n"

    for item in summary["comparisons"]:
        lines.extend([f"## {item['training_condition']} · {item['method'].upper()}", ""])
        for tier, result in item["tiers"].items():
            matched = len(result["checkpoint_and_trajectory_matched_seeds"])
            lines.extend([f"### {tier.title()} versus current", ""])
            lines.extend([
                f"{matched} checkpoint and trajectory pairs out of {len(result['common_seeds'])} common seeds.", "",
            ])
            for reason, seeds in result["pairing_exclusions"].items():
                if seeds:
                    lines.append(f"- {reason.replace('_', ' ').capitalize()} for seeds {', '.join(map(str, seeds))}.")
            if any(result["pairing_exclusions"].values()):
                lines.append("")
            if matched:
                append_metric_table(lines, result["metrics"], "mean_tier", "mean_current", tier.title(), "Current")
    return "\n".join(lines)


def render_within_tier(tier, summary):
    budget = BUDGETS[tier]
    lines = [
        f"# Frozen Gaussian method comparison for the {tier} sampling budget", "",
        f"This tier uses {budget['burn']} burn-in cycles and {budget['draws']} retained cycles per chain. "
        "Differences are OT minus the reference on the listed seed pairs. OT versus IID is the primary "
        "coupling comparison. The intervals are descriptive and unadjusted for multiple comparisons.", "",
    ]
    for case in summary["cases"]:
        lines.extend([f"## {case['training_condition']}", ""])
        for reference, result in case["comparisons"].items():
            common = len(result["common_seeds"])
            lines.extend([f"### OT versus {reference.upper()} ({common} common seeds)", ""])
            if common:
                append_metric_table(lines, result["metrics"], "mean_method", "mean_reference", "OT", reference.upper())
    return "\n".join(lines)


def parse_tiers(args):
    paths = {}
    for entry in args:
        tier, delimiter, path = entry.partition("=")
        if not delimiter or tier not in BUDGETS or not path or tier in paths:
            raise ValueError(f"Expected a distinct current, short, medium or long path as TIER=DIR, got {entry!r}")
        paths[tier] = Path(path).resolve()
    if "current" in paths and not paths["current"].is_dir():
        raise ValueError(f"Current records folder does not exist: {paths['current']}")
    if len(set(paths.values())) != len(paths):
        raise ValueError("Each budget tier requires its own record directory")
    return {tier: paths[tier] for tier in BUDGETS if tier in paths}


def write_report(out, name, summary, markdown):
    out.mkdir(parents=True, exist_ok=True)
    outputs = {"json": json.dumps(summary, indent=2, allow_nan=False) + "\n", "md": markdown}
    for extension, contents in outputs.items():
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out, delete=False) as stream:
            staging = Path(stream.name)
            try:
                stream.write(contents)
                stream.close()
                staging.replace(out / f"{name}.{extension}")
            finally:
                staging.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", action="append", required=True, metavar="TIER=DIR",
                        help="Records directory for current, short, medium or long. Repeat for each tier.")
    parser.add_argument("--out", type=Path, required=True, help="Directory for the cross-tier and per-tier reports.")
    args = parser.parse_args()
    try:
        paths = parse_tiers(args.records)
        out = args.out.resolve()
        if any(out.is_relative_to(path) for path in paths.values()):
            raise ValueError("Write reports outside the input record directories")
        tiers = {tier: load_tier(tier, path) for tier, path in paths.items()}
        summary = compare_budgets(tiers)
        repository = Path(__file__).resolve().parents[1]
        summary["record_directories"] = {
            tier: str(path.relative_to(repository)) if path.is_relative_to(repository) else str(path)
            for tier, path in paths.items()
        }
        write_report(out, "budget-comparison", summary, render_cross_tier(summary))
        for tier, report in summary["within_tier"].items():
            write_report(out / tier, "comparison", report, render_within_tier(tier, report))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
