#!/usr/bin/env python3
"""Summarize matched-seed MFM runs without conflating the comparison settings."""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
from typing import NamedTuple
from zoneinfo import ZoneInfo

from scipy.stats import t


METHODS = ("original", "iid", "ot")
REFERENCES = ("iid", "original")
RECORD_FIELDS = {"case", "seed", "method", "metrics"}
METRIC_DIRECTIONS = {
    "mmd": "lower",
    "ksd_u": "lower",
    "ksd_v": "lower",
    "training_seconds": "lower",
    "wall_seconds": "lower",
    "assignment_seconds": None,
    "global_acceptance": "higher",
    "ode_steps": None,
    "bulk_ess": "higher",
    "tail_ess": "higher",
    "ess_bulk_min": "higher",
    "ess_bulk_median": "higher",
    "ess_tail_min": "higher",
    "ess_log_density": "higher",
    "ess_log_density_tail": "higher",
    "ess_mode_min": "higher",
    "ess_mode_tail_min": "higher",
    "ess_mode_responsibility_min": "higher",
    "ess_mode_indicator_min": "higher",
    "ess_mode_indicator_tail_min": "higher",
    "rhat": None,
    "mode_switches": "higher",
    "mode_switching_rate": None,
    "local_mode_switching_rate": None,
    "global_mode_switching_rate": None,
    "local_block_mode_switching_rate": None,
    "mode_weight_tv": "lower",
    "ess_per_sampling_second": "higher",
    "ess_per_total_second": "higher",
    "mode_ess_per_sampling_second": "higher",
    "mode_ess_per_total_second": "higher",
    "frozen_sampling_seconds": "lower",
    "frozen_burnin_seconds": "lower",
    "frozen_setup_seconds": "lower",
    "frozen_compile_seconds": "lower",
    "end_to_end_seconds": "lower",
    "ode_steps_mean": "lower",
    "ode_steps_median": "lower",
    "ode_steps_total": "lower",
    "nfe_mean": "lower",
    "nfe_median": "lower",
    "nfe_total": "lower",
}
TIMING_METRICS = {
    name for name in METRIC_DIRECTIONS if name.endswith(("_seconds", "_second"))
}
METRIC_SECTIONS = {
    "distribution_accuracy": ("Distribution accuracy", (
        "mmd", "ksd_u", "ksd_v", "mode_weight_tv",
    )),
    "mcmc_mixing_and_effective_sample_size": ("MCMC mixing and effective sample size", (
        "ess_bulk_min", "ess_bulk_median", "ess_tail_min", "ess_log_density", "ess_log_density_tail",
        "ess_mode_min", "ess_mode_tail_min", "ess_mode_responsibility_min",
        "ess_mode_indicator_min", "ess_mode_indicator_tail_min", "bulk_ess", "tail_ess", "rhat",
        "mode_switching_rate", "local_mode_switching_rate", "global_mode_switching_rate",
        "local_block_mode_switching_rate", "mode_switches", "global_acceptance",
    )),
    "computational_sampling_efficiency": ("Computational sampling efficiency", (
        "ess_per_sampling_second", "ess_per_total_second", "mode_ess_per_sampling_second", "mode_ess_per_total_second",
    )),
    "ode_integration_efficiency": ("ODE integration efficiency", (
        "ode_steps_mean", "ode_steps_median", "ode_steps_total", "nfe_mean", "nfe_median", "nfe_total", "ode_steps",
    )),
    "runtime_breakdown": ("Runtime breakdown", (
        "training_seconds", "wall_seconds", "assignment_seconds", "frozen_setup_seconds", "frozen_compile_seconds",
        "frozen_burnin_seconds", "frozen_sampling_seconds", "end_to_end_seconds",
    )),
}
ACTUAL_ODE_METRICS = set(METRIC_SECTIONS["ode_integration_efficiency"][1]) - {"ode_steps"}
DIRECT_FLOW_METRICS = {"mmd", "ksd_u", "ksd_v"}
MODE_ESS_WITH_CHANGED_OBSERVABLE = {
    "ess_mode_min", "ess_mode_tail_min", "mode_ess_per_sampling_second", "mode_ess_per_total_second",
}
TRAINING_TIMING_METRICS = {"training_seconds", "wall_seconds", "assignment_seconds"}
FROZEN_PROTOCOL_KEYS = {"sampler", "chains", "draws", "burn", "local_steps", "evaluation_seed", "seed_derivation", "ode"}
ODE_PROTOCOL_KEYS = {"solver", "rtol", "atol", "mxstep", "dtype", "trace", "count_method"}
LEGACY_FROZEN_METRICS = {
    "bulk_ess", "tail_ess", "rhat", "ess_per_sampling_second", "ess_per_total_second", "mode_switches", "mode_weight_tv",
    "global_acceptance", "ode_steps",
}
EXCLUSION_FIELDS = {
    "nonexclusive_timing": "nonexclusive_excluded_seeds",
    "unverified_timing": "timing_unverified_seeds",
    "timing_scope_mismatch": "scope_excluded_seeds",
    "timing_environment_mismatch": "environment_excluded_seeds",
    "timing_budget_mismatch": "budget_excluded_seeds",
    "unverified_protocol": "protocol_unverified_seeds",
    "protocol_mismatch": "protocol_excluded_seeds",
    "ode_solver_mismatch": "solver_excluded_seeds",
}
ASSESSMENTS = {
    "ot_improved": "OT improved",
    "ot_worse": "OT worse",
    "inconclusive": "Inconclusive",
    "insufficient_data": "Insufficient data",
    "descriptive": "Descriptive",
    "timing_scope_mismatch": "Different timing scopes",
    "timing_environment_mismatch": "Different timing environments",
    "timing_budget_mismatch": "Different timing budgets",
    "nonexclusive_timing": "Non-exclusive timing excluded",
    "unverified_timing": "Timing metadata unavailable",
    "unverified_protocol": "Evaluation protocol unavailable",
    "protocol_mismatch": "Different evaluation protocols",
    "ode_solver_mismatch": "Different ODE solver settings",
}


class RunRecord(NamedTuple):
    path: Path
    metrics: dict
    timing_valid: bool
    timing_contexts: dict
    evaluation_protocol: dict | None


def validate_timing_contexts(path, contexts):
    if not isinstance(contexts, dict):
        raise ValueError(f"{path}: timing_contexts must be an object")
    for name, context in contexts.items():
        if (not isinstance(context, dict) or not isinstance(context.get("scope"), str)
                or not context["scope"].strip() or type(context.get("exclusive")) is not bool
                or not all(isinstance(context.get(key), dict) and context[key]
                           for key in ("environment", "budget"))):
            raise ValueError(f"{path}: timing context for {name!r} requires a scope, environment, budget and exclusive flag")


def load_runs(directory):
    if not directory.is_dir():
        raise ValueError(f"Results directory does not exist: {directory}")

    groups = {}
    for path in sorted(directory.rglob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if not isinstance(record, dict) or not RECORD_FIELDS <= record.keys():
            continue

        case = record["case"]
        condition = record.get("condition", "")
        seed = record["seed"]
        method = record["method"]
        metrics = record["metrics"]
        timing_scope = record.get("timing_scope")
        execution = record.get("execution", {"timing_valid": True})
        timing_contexts = record.get("timing_contexts", {})
        evaluation_protocol = record.get("evaluation_protocol")
        if not isinstance(case, str) or not case.strip() or not isinstance(condition, str):
            raise ValueError(f"{path}: case must be a nonempty string and condition a string")
        if type(seed) is not int or method not in METHODS or not isinstance(metrics, dict):
            raise ValueError(f"{path}: expected an integer seed, a known method and a metrics object")
        if timing_scope is not None and not isinstance(timing_scope, str):
            raise ValueError(f"{path}: timing_scope must be a string or null")
        if not isinstance(execution, dict) or type(execution.get("timing_valid")) is not bool:
            raise ValueError(f"{path}: execution.timing_valid must be a boolean")
        if evaluation_protocol is not None and not isinstance(evaluation_protocol, dict):
            raise ValueError(f"{path}: evaluation_protocol must be an object or null")
        validate_timing_contexts(path, timing_contexts)

        runs = groups.setdefault((case, condition), {name: {} for name in METHODS})
        if seed in runs[method]:
            previous_path = runs[method][seed].path
            raise ValueError(f"Duplicate {case!r}/{condition!r}/{method}/seed {seed}: {previous_path}, {path}")
        runs[method][seed] = RunRecord(path, metrics, execution["timing_valid"], timing_contexts, evaluation_protocol)

    if not groups:
        raise ValueError(f"No run records found in {directory}")
    return groups


def finite_number(value):
    if type(value) not in (int, float):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def primary_frozen_metrics(diagnostics):
    if not diagnostics:
        return {}
    observables = [diagnostics["observables"][name] for name in diagnostics["primary_observables"]]
    metrics = {}
    for output, key, reducer in (("bulk_ess", "ess_bulk", min), ("tail_ess", "ess_tail", min),
                                 ("rhat", "rhat", max)):
        values = [observable[key] for observable in observables]
        metrics[output] = reducer(values) if values and None not in values else None
    mode = diagnostics.get("mode") or {}
    if mode:
        metrics["mode_switches"] = sum(mode["map_mode_switches_by_chain"])
        metrics["mode_weight_tv"] = mode["weight_total_variation"]
    if "phase" in diagnostics:
        metrics["mode_switches"] = sum(diagnostics["phase"]["switches_by_chain"])
    coordinates = diagnostics.get("coordinates", {})
    metrics.update(ess_bulk_min=coordinates.get("bulk_ess_min"),
                   ess_bulk_median=coordinates.get("bulk_ess_median"),
                   ess_tail_min=coordinates.get("tail_ess_min"))
    density = diagnostics["observables"].get("log_target_density", {})
    metrics.update(ess_log_density=density.get("ess_bulk"), ess_log_density_tail=density.get("ess_tail"))
    responsibility_bulk = mode.get("responsibility_bulk_ess_min")
    metrics.update(ess_mode_min=responsibility_bulk,
                   ess_mode_tail_min=mode.get("responsibility_tail_ess_min"),
                   ess_mode_responsibility_min=responsibility_bulk,
                   ess_mode_indicator_min=mode.get("indicator_bulk_ess_min"),
                   ess_mode_indicator_tail_min=mode.get("indicator_tail_ess_min"))
    switching = diagnostics.get("mode_switching") or {}
    metrics["mode_switching_rate"] = switching.get("overall_rate")
    by_update = switching.get("by_update") or {}
    for kind in ("local", "global", "local_block"):
        metrics[f"{kind}_mode_switching_rate"] = (by_update.get(kind) or {}).get("overall_rate")
    return metrics


def timing_exclusion(ot_record, reference, metric):
    left = ot_record.timing_contexts.get(metric)
    right = reference.timing_contexts.get(metric)
    if (not (ot_record.timing_valid and reference.timing_valid)
            or any(context is not None and not context["exclusive"] for context in (left, right))):
        return "nonexclusive_timing"
    if left is None or right is None:
        return "unverified_timing"
    for key in ("scope", "environment", "budget"):
        if left[key] != right[key]:
            return f"timing_{key}_mismatch"
    return None


def has_frozen_protocol(protocol):
    return (isinstance(protocol, dict) and FROZEN_PROTOCOL_KEYS <= protocol.keys()
            and all(isinstance(protocol[key], str) and protocol[key].strip()
                    for key in ("sampler", "seed_derivation"))
            and all(type(protocol[key]) is int and protocol[key] > 0 for key in ("chains", "draws", "local_steps"))
            and all(type(protocol[key]) is int and protocol[key] >= 0 for key in ("burn", "evaluation_seed")))


def has_counted_solver(ode):
    return (isinstance(ode, dict) and ODE_PROTOCOL_KEYS <= ode.keys()
            and all(isinstance(ode[key], str) and ode[key].strip() for key in ("solver", "dtype", "trace", "count_method"))
            and all((finite_number(ode[key]) or 0) > 0 for key in ("rtol", "atol", "mxstep")))


def protocol_exclusion(ot_record, reference, metric):
    left = ot_record.evaluation_protocol
    right = reference.evaluation_protocol
    if metric in DIRECT_FLOW_METRICS:
        if left is None and right is None:
            return None
        direct_left = (left or {}).get("direct_flow")
        direct_right = (right or {}).get("direct_flow")
        if not all(isinstance(flow, dict) and flow for flow in (direct_left, direct_right)):
            return "unverified_protocol"
        return "protocol_mismatch" if direct_left != direct_right else None
    if metric in TRAINING_TIMING_METRICS:
        return None
    if metric in LEGACY_FROZEN_METRICS and left is None and right is None:
        return None
    if not (has_frozen_protocol(left) and has_frozen_protocol(right)):
        return "unverified_protocol"
    if metric in ACTUAL_ODE_METRICS:
        left_ode = left["ode"]
        right_ode = right["ode"]
        if not (has_counted_solver(left_ode) and has_counted_solver(right_ode)):
            return "unverified_protocol"
        if left_ode != right_ode:
            return "ode_solver_mismatch"
    left_frozen, right_frozen = ({key: value for key, value in spec.items() if key != "direct_flow"}
                                 for spec in (left, right))
    return "protocol_mismatch" if left_frozen != right_frozen else None


def summarize_metric(ot, reference, common_seeds, metric, direction):
    seeds, excluded = [], []
    exclusions = {reason: [] for reason in EXCLUSION_FIELDS}
    ot_values, reference_values, differences = [], [], []
    # Earlier extended records reported MAP indicators under these metric names.
    uses_responsibilities = metric in MODE_ESS_WITH_CHANGED_OBSERVABLE and any(
        "ess_mode_responsibility_min" in record.metrics
        for seed in common_seeds for record in (ot[seed], reference[seed])
    )
    for seed in common_seeds:
        ot_record, ref_record = ot[seed], reference[seed]
        first = finite_number(ot_record.metrics.get(metric))
        second = finite_number(ref_record.metrics.get(metric))
        if first is None or second is None or not math.isfinite(first - second):
            excluded.append(seed)
            continue
        if metric in TIMING_METRICS:
            reason = timing_exclusion(ot_record, ref_record, metric)
            if reason:
                exclusions[reason].append(seed)
                continue
        if uses_responsibilities and not all("ess_mode_responsibility_min" in record.metrics
                                             for record in (ot_record, ref_record)):
            exclusions["protocol_mismatch"].append(seed)
            continue
        reason = protocol_exclusion(ot_record, ref_record, metric)
        if reason:
            exclusions[reason].append(seed)
            continue

        seeds.append(seed)
        ot_values.append(first)
        reference_values.append(second)
        differences.append(first - second)

    n = len(seeds)
    difference = mean(differences) if n else None
    mean_ot = mean(ot_values) if n else None
    mean_reference = mean(reference_values) if n else None
    relative_difference = None
    if n and mean_reference > 0 and mean_ot >= 0 and metric != "rhat":
        relative_difference = finite_number((difference / mean_reference) * 100)
    lower = upper = None
    assessment = "insufficient_data"
    if not n:
        assessment = next((reason for reason, rejected in exclusions.items() if rejected), assessment)
    if n >= 2:
        margin = float(t.ppf(0.975, n - 1)) * (stdev(differences) / math.sqrt(n))
        candidate_interval = difference - margin, difference + margin
        if all(map(math.isfinite, candidate_interval)):
            lower, upper = candidate_interval
            assessment = "descriptive"
            if direction:
                assessment = "inconclusive"
                if upper < 0:
                    assessment = "ot_improved" if direction == "lower" else "ot_worse"
                elif lower > 0:
                    assessment = "ot_improved" if direction == "higher" else "ot_worse"

    return {
        "n": n,
        "seeds": seeds,
        "excluded_seeds": excluded,
        **{field: exclusions[reason] for reason, field in EXCLUSION_FIELDS.items()},
        "mean_ot": mean_ot,
        "mean_reference": mean_reference,
        "mean_difference": difference,
        "relative_difference_percent": relative_difference,
        "ci95": [lower, upper] if lower is not None else None,
        "preferred_direction": direction,
        "assessment": assessment,
    }


def compare(groups):
    cases = []
    for (case, condition), runs in sorted(groups.items()):
        metric_names = {name for method in runs.values() for record in method.values() for name in record.metrics}
        frozen_only = not metric_names.intersection(DIRECT_FLOW_METRICS)
        if frozen_only and "ess_bulk_min" in metric_names:
            primary_metrics = ["ess_bulk_min", "ess_tail_min", "ess_per_sampling_second", "ess_per_total_second"]
        elif frozen_only and "bulk_ess" in metric_names:
            primary_metrics = ["bulk_ess", "tail_ess", "ess_per_sampling_second"]
        else:
            primary_metrics = ["mmd"] if any(word in case.lower() for word in ("mode", "mixture")) else ["ksd_u", "ksd_v"]
        comparisons = {}
        for reference in REFERENCES:
            common = sorted(runs["ot"].keys() & runs[reference].keys())
            comparisons[reference] = {
                "common_seeds": common,
                "metrics": {
                    metric: summarize_metric(runs["ot"], runs[reference], common, metric, direction)
                    for metric, direction in METRIC_DIRECTIONS.items()
                },
            }
        cases.append({
            "case": case,
            "condition": condition,
            "primary_metrics": primary_metrics,
            "seeds_by_method": {method: sorted(runs[method]) for method in METHODS},
            "comparisons": comparisons,
        })
    sections = {key: {"title": title, "metrics": names} for key, (title, names) in METRIC_SECTIONS.items()}
    return {"difference": "OT minus reference", "confidence_level": 0.95,
            "primary_reference": "iid", "metric_sections": sections, "cases": cases}


def render_markdown(summary):
    lines = [
        "# Paired OT-MFM comparison",
        "",
        "Differences are OT minus reference. Each metric uses the same finite seed pairs for both means "
        "and their difference. OT versus IID is the primary comparison for the effect of OT pairing. "
        "Two-sided paired t intervals use at least two pairs. Relative differences use positive reference means "
        "and comparable nonnegative values. "
        "Runtime and ESS per second use verified exclusive-run pairs with matching per-metric timing scopes, "
        "environments, and budgets. Historical raw timings are retained in the run records. "
        "Frozen-chain comparisons require matching sampling protocols when available. Actual ODE work also requires "
        "matching solver settings. Mode ESS uses posterior component responsibilities in new records. "
        "Historical extended records use MAP mode indicators. Read mode switching together with ESS and mode weight accuracy. "
        "Assessments apply to individual intervals without multiplicity adjustment.",
        "",
    ]
    for case in summary["cases"]:
        title = case["case"]
        if case["condition"]:
            title += f" ({case['condition']})"
        lines.extend([
            f"## {title}",
            "",
            "Available runs include " + ", ".join(f"{len(seeds)} {method}" for method, seeds in case["seeds_by_method"].items()) + ".",
            "",
        ])
        for reference, comparison in case["comparisons"].items():
            n_common = len(comparison["common_seeds"])
            lines.extend([f"### OT versus {reference.upper()} ({n_common} common seeds)", ""])
            if not n_common:
                lines.extend(["No paired runs yet.", ""])
                continue

            for section in summary["metric_sections"].values():
                lines.extend([f"#### {section['title']}", ""])
                rows = []
                for metric in section["metrics"]:
                    result = comparison["metrics"][metric]
                    primary = metric in case["primary_metrics"]
                    if not primary and not result["n"] and not any(result[field] for field in EXCLUSION_FIELDS.values()):
                        continue
                    name = f"**{metric}**" if primary else metric
                    means = [f"{result[key]:.6g}" if result[key] is not None else "—"
                             for key in ("mean_ot", "mean_reference", "mean_difference")]
                    relative = result["relative_difference_percent"]
                    interval = "—"
                    if result["ci95"] is not None:
                        lower, upper = result["ci95"]
                        interval = f"[{lower:.6g}, {upper:.6g}]"
                    seeds = ", ".join(map(str, result["seeds"])) or "—"
                    rows.append("| " + " | ".join([
                        name, f"{result['n']}/{n_common}", seeds, *means,
                        "—" if relative is None else f"{relative:+.2f}%", interval, ASSESSMENTS[result["assessment"]],
                    ]) + " |")
                if rows:
                    lines.extend([
                        "| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |",
                        "|---|---:|---|---:|---:|---:|---:|---:|---|",
                        *rows,
                    ])
                else:
                    lines.append("No paired measurements available.")
                lines.append("")
    return "\n".join(lines)


def complete_handoff(results):
    request_path = results.parent / ".handoff.json"
    if not request_path.is_file():
        return
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
        if not isinstance(request, dict) or request.get("pid") != os.getppid():
            return
        request_path.rename(request_path.with_name(".handoff.ready"))
    except (OSError, ValueError):
        return
    now = datetime.now(ZoneInfo("America/Vancouver")).isoformat(timespec="seconds")
    reason = request.get("reason", "parallelism probe")
    print(f"[{now} America/Vancouver] Completed row/seed. Handing off queue for {reason}.", flush=True)
    raise SystemExit(75)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing per-seed JSON files")
    parser.add_argument("--out", type=Path, required=True, help="Directory for comparison.json and comparison.md")
    args = parser.parse_args()

    try:
        summary = compare(load_runs(args.results))
        report = render_markdown(summary)
        args.out.mkdir(parents=True, exist_ok=True)
        json_report = json.dumps(summary, indent=2, allow_nan=False) + "\n"
        (args.out / "comparison.json").write_text(json_report, encoding="utf-8")
        (args.out / "comparison.md").write_text(report, encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    complete_handoff(args.results)


if __name__ == "__main__":
    main()
