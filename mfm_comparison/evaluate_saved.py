"""Evaluate compatible saved full-run checkpoints in a serial, separate results directory."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "mfm_reproduction"
FULL_RESULTS = HERE / "results" / "full"
BASELINE_RESULTS = BASELINE / "results" / "full"
METHODS = ("original", "iid", "ot")
sys.path.insert(0, str(BASELINE))
from run import ROWS, timestamped_status, write_json


def read_object(path):
    record = json.loads(path.read_text())
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return record


def training_roots(comparison_root, baseline_root, quick):
    comparison = Path(comparison_root).resolve()
    if baseline_root is None:
        if quick or comparison != FULL_RESULTS.resolve():
            raise ValueError("Supply --baseline-root explicitly for a custom or quick comparison root.")
        local_baseline = comparison.parent / "baseline" / comparison.name
        baseline_root = local_baseline if local_baseline.is_dir() else BASELINE_RESULTS
    baseline = Path(baseline_root).resolve()
    archived = not quick and comparison == FULL_RESULTS.resolve() and baseline == BASELINE_RESULTS.resolve()
    return comparison, baseline, archived


def observed_pairs(*, comparison_root=FULL_RESULTS, baseline_root=None, quick=False):
    comparison, baseline, archived = training_roots(comparison_root, baseline_root, quick)
    pairs = set()
    sources = [((path.parent.parent.name, path.parent.name) for path in (comparison / "records").glob("*/seed-*/*.json"))]
    if archived:
        sources.append(((path.parent.name, path.stem) for path in baseline.glob("*/seed-*.json")))
    for source in sources:
        for row, seed_name in source:
            seed = seed_name.removeprefix("seed-")
            if row in ROWS and seed.isascii() and seed.isdigit():
                pairs.add((row, int(seed)))
    return pairs


def selected_pairs(rows, seeds, *, comparison_root=FULL_RESULTS, baseline_root=None, quick=False):
    available = observed_pairs(comparison_root=comparison_root, baseline_root=baseline_root, quick=quick)
    row_order = rows or [row for row in ROWS if any(candidate == row for candidate, _ in available)]
    available_seeds = sorted({seed for _, seed in available})
    for row in row_order:
        # Explicit seeds provide an inventory even when the checkpoint is absent.
        matching = sorted(seed for candidate, seed in available if candidate == row)
        for seed in seeds or matching or available_seeds:
            yield row, seed


def discover_checkpoint(row, seed, method, *, comparison_root=FULL_RESULTS, baseline_root=None, quick=False):
    comparison, baseline, archived = training_roots(comparison_root, baseline_root, quick)
    spec = ROWS[row]
    canonical = comparison / "records" / row / f"seed-{seed}" / f"{method}.json"
    record = None
    if canonical.is_file():
        record = read_object(canonical)
        expected = (row, seed, method, spec.example)
        actual = tuple(record.get(key) for key in ("condition", "seed", "method", "case"))
        if actual != expected:
            raise ValueError(f"Training record identity differs from its location in {canonical}")

    if method == "original":
        training = baseline / row / f"seed-{seed}.json"
        checkpoint = training.with_suffix(".msgpack")
        if not archived and record is None:
            raise FileNotFoundError(f"This run has no canonical original training record at {canonical}")
        if not training.is_file() or not checkpoint.is_file():
            raise FileNotFoundError(f"Saved original training record or checkpoint is missing at {training.parent}")
        identity = read_object(training).get("identity", {})
        if (not isinstance(identity, dict) or identity.get("row") != row or identity.get("seed") != seed
                or identity.get("upstream_arguments") != spec.arguments(quick)):
            raise ValueError(f"Original checkpoint training settings do not match the selected row in {training}")
    else:
        pairing = "independent" if method == "iid" else "ot"
        artifact = comparison / "artifacts" / row / f"seed-{seed}" / method
        checkpoint = artifact / pairing / "params.msgpack"
        if record is None or not checkpoint.is_file():
            raise FileNotFoundError(f"Saved {method} training record or checkpoint is missing at {artifact}")
        config = read_object(artifact / "config.json")
        steps = 12 if quick else spec.steps
        local_steps = min(spec.local_steps, steps) if quick else spec.local_steps
        expected = {"example": spec.example, "seed": seed, "pairing": pairing, "width": spec.width, "fourier": 128,
                    "train_steps": steps, "k_q": local_steps, "hutchs": spec.hutchinson, "fixed_bank": None}
        if differences := [key for key, value in expected.items() if key not in config or config[key] != value]:
            raise ValueError(f"Checkpoint configuration differs at {artifact / 'config.json'} for {', '.join(differences)}")
        training = checkpoint.with_name("summary.json")

    if not archived:
        detail = record.get("details")
        if not isinstance(detail, str) or not detail or (canonical.parent / detail).resolve() != training.resolve():
            raise ValueError(f"Canonical training record in {canonical} does not point to {training}")
        if not training.is_file():
            raise FileNotFoundError(f"Saved training details are missing at {training}")
    return checkpoint, canonical if record is not None else training


def matches_output(path, row, seed, method, budget):
    record = read_object(path)
    protocol = record.get("evaluation_protocol")
    expected_budget = {key: budget[key] for key in ("chains", "burn", "draws")}
    expected_budget.update(local_steps=budget["production_local_steps"], evaluation_seed=seed)
    condition = (
        f"{row} | frozen-v2 n{budget['chains']} b{budget['burn']} d{budget['draws']} q{budget['production_local_steps']}"
    )
    if (record.get("schema_version") != 2 or record.get("condition") != condition
            or (record.get("training_condition"), record.get("seed"), record.get("method"), record.get("case"))
            != (row, seed, method, ROWS[row].example)
            or not isinstance(protocol, dict)
            or any(protocol.get(key) != value for key, value in expected_budget.items())
            or not isinstance(record.get("metrics"), dict)):
        raise ValueError(f"Frozen output is incompatible with this evaluation in {path}")


def evaluate(job, out, budget, exclusive, *, comparison_root=FULL_RESULTS, baseline_root=None, quick=False):
    row, seed, method = (job[key] for key in ("row", "seed", "method"))
    destination = out / "records" / row / f"seed-{seed}" / f"{method}.json"
    job["output"] = str(destination)
    if destination.is_file():
        matches_output(destination, row, seed, method, budget)
        return "existing"

    checkpoint, training = discover_checkpoint(row, seed, method, comparison_root=comparison_root,
                                               baseline_root=baseline_root, quick=quick)
    job.update(checkpoint=str(checkpoint), training_record=str(training))
    log = out / "logs" / row / f"seed-{seed}" / f"{method}.log"
    job["log"] = str(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".evaluating-", dir=destination.parent) as temporary_dir:
        staging = Path(temporary_dir) / "result.json"
        command = [
            sys.executable, "-u", str(HERE / "frozen_metrics.py"), "--extended", "--training-record", str(training),
            "--condition", row, "--method", method, "--params", str(checkpoint), "--example", ROWS[row].example,
            "--out", str(staging), "--seed", str(seed),
            "--chains", str(budget["chains"]), "--burn", str(budget["burn"]), "--draws", str(budget["draws"]),
            "--production-local-steps", str(budget["production_local_steps"]),
        ]
        if exclusive:
            command.append("--exclusive-timing")
        with log.open("a") as stream:
            print(f"\nAttempt {datetime.now(timezone.utc).isoformat()}", file=stream, flush=True)
            subprocess.run(command, cwd=HERE, stdout=stream, stderr=subprocess.STDOUT, check=True)
        if not staging.is_file():
            raise RuntimeError(f"Evaluator exited without writing a record. See {log}")
        matches_output(staging, row, seed, method, budget)
        # Atomically publish without replacing a file created by another process.
        os.link(staging, destination)
    return "completed"


def persist_inventory(path, inventory):
    inventory["counts"] = dict(Counter(job["status"] for job in inventory["jobs"]))
    write_json(path, inventory)


def run_batch(out, args, rows, seeds, budget, *, comparison_root=FULL_RESULTS, baseline_root=None, quick=False,
              methods=METHODS):
    inventory_path = out / "inventory.json"
    protocol = {"budget": budget, "exclusive_timing": args.exclusive_timing}
    comparison, baseline, archived = training_roots(comparison_root, baseline_root, quick)
    sources = {"comparison_root": str(comparison), "baseline_root": str(baseline), "quick": quick}
    prior = None
    if inventory_path.is_file():
        prior = read_object(inventory_path)
        prior_sources = prior.get("training_sources", sources if archived else None)
        if isinstance(prior_sources, dict):
            # The published inventory stores these paths relative to the checkout.
            for name in ("comparison_root", "baseline_root"):
                value = prior_sources.get(name)
                if isinstance(value, str) and value:
                    prior_sources[name] = str((HERE.parent / value).resolve())
        if prior.get("protocol") != protocol or prior_sources != sources:
            raise ValueError("Evaluation settings or training roots differ from the existing inventory. Use a different --out directory.")
    elif any((out / "records").rglob("*.json")):
        raise ValueError("Existing records lack an evaluation inventory. Use a different --out directory.")

    jobs = {(job["row"], job["seed"], job["method"]): job for job in (prior or {}).get("jobs", [])}
    selected_jobs = []
    for row, seed in selected_pairs(rows, seeds, comparison_root=comparison, baseline_root=baseline, quick=quick):
        for method in methods:
            job = jobs.setdefault((row, seed, method), {"row": row, "seed": seed, "method": method})
            job["status"] = "pending"
            job.pop("reason", None)
            selected_jobs.append(job)
    inventory = {"protocol": protocol, "training_sources": sources, "started_utc": datetime.now(timezone.utc).isoformat(),
                 "filters": {"rows": rows, "seeds": seeds, "methods": list(methods)}, "jobs": list(jobs.values())}
    persist_inventory(inventory_path, inventory)
    interrupted = False
    for job in selected_jobs:
        try:
            job["status"] = evaluate(job, out, budget, args.exclusive_timing, comparison_root=comparison,
                                     baseline_root=baseline, quick=quick)
        except FileNotFoundError as error:
            job.update(status="missing", reason=str(error))
        except ValueError as error:
            job.update(status="incompatible", reason=str(error))
        except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
            job.update(status="error", reason=str(error))
        except KeyboardInterrupt:
            job.update(status="skipped", reason="Evaluation interrupted")
            interrupted = True
            break
        print(timestamped_status(f"{job['row']} seed {job['seed']} {job['method']} {job['status']}"), flush=True)
        persist_inventory(inventory_path, inventory)

    if interrupted:
        for job in selected_jobs:
            if job["status"] == "pending":
                job.update(status="skipped", reason="Evaluation interrupted")
    report_log = out / "logs" / "report.log"
    if any((out / "records").rglob("*.json")):
        report_log.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(HERE / "compare.py"), str(out / "records"), "--out", str(out / "report")]
        with report_log.open("a") as stream:
            report = subprocess.run(command, cwd=HERE, stdout=stream, stderr=subprocess.STDOUT)
        inventory["report"] = {"status": "completed" if report.returncode == 0 else "error",
                               "directory": str(out / "report"), "log": str(report_log)}
    else:
        inventory["report"] = {"status": "skipped", "reason": "No evaluation records"}
    inventory["finished_utc"] = datetime.now(timezone.utc).isoformat()
    persist_inventory(inventory_path, inventory)
    print(inventory_path, flush=True)
    errors = any(job["status"] == "error" for job in selected_jobs) or inventory["report"]["status"] == "error"
    return 130 if interrupted else int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--comparison-root", type=Path, default=FULL_RESULTS,
                        help="Training directory containing records/ and artifacts/ directly")
    parser.add_argument("--baseline-root", type=Path,
                        help="Original training directory containing raw row subdirectories directly")
    parser.add_argument("--quick", action="store_true", help="Require checkpoints from quick training runs")
    parser.add_argument("--rows", nargs="+", action="extend", choices=ROWS)
    parser.add_argument("--seeds", nargs="+", action="extend", type=int)
    parser.add_argument("--methods", nargs="+", action="extend", choices=METHODS)
    parser.add_argument("--chains", type=int, default=16)
    parser.add_argument("--burn", type=int, default=32)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--production-local-steps", type=int, default=5)
    parser.add_argument("--exclusive-timing", action="store_true",
                        help="Assert that no training or other evaluation overlaps this serial batch")
    args = parser.parse_args()
    rows = list(dict.fromkeys(args.rows or []))
    seeds = list(dict.fromkeys(args.seeds or []))
    methods = list(dict.fromkeys(args.methods or METHODS))
    if any(seed < 0 or seed >= 2**32 for seed in seeds):
        parser.error("Seeds must be unsigned 32-bit integers.")
    if min(args.chains, args.draws) < 4 or args.burn < 0 or args.production_local_steps < 1:
        parser.error("Use at least four chains and draws, nonnegative burn-in, and at least one local step.")
    budget = {key: getattr(args, key) for key in ("chains", "burn", "draws", "production_local_steps")}
    out = args.out.resolve()
    try:
        comparison, baseline, _ = training_roots(args.comparison_root, args.baseline_root, args.quick)
    except ValueError as error:
        parser.error(str(error))
    protected = (comparison, baseline, FULL_RESULTS, HERE / "results" / "quick", HERE / "results" / "frozen",
                 BASELINE / "results")
    if any(out.is_relative_to(path.resolve()) or path.resolve().is_relative_to(out) for path in protected):
        parser.error("Use an output directory separate from the existing training and frozen results.")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A saved-checkpoint evaluator is already running under {out}")
        try:
            return run_batch(out, args, rows, seeds, budget, comparison_root=comparison, baseline_root=baseline,
                             quick=args.quick, methods=methods)
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
