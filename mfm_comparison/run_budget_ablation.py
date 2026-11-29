"""Evaluate nested frozen-chain budgets on the trained Gaussian checkpoints."""

import argparse
from datetime import datetime
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
import subprocess
import sys
from zoneinfo import ZoneInfo


HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "sampling_budget_ablation"
OFFICIAL = HERE / "results/frozen-v2/full/n16-b64-d256-q5/records"
BUDGETS = {"current": (64, 256), "short": (256, 1024), "medium": (500, 2000), "long": (1000, 5000)}
ROWS = {"4-mode-k5000": "4-mode", "4-mode-k10": "4-mode",
        "16-mode-k5000": "gaussian-mixture", "16-mode-k10": "gaussian-mixture"}
METHODS = ("original", "iid", "ot")
PAUSED = 75


def now():
    return datetime.now(ZoneInfo("America/Vancouver")).isoformat(timespec="seconds")


def note(message):
    print(f"[{now()}] {message}", flush=True)


def dependency_path(value):
    repository = HERE.parent
    path = (repository / value).resolve()
    return str(path.relative_to(repository)) if path.is_relative_to(repository) else str(path)


def portable_study(definition):
    jobs = [
        {**job, "source": dependency_path(job["source"]),
         "checkpoint": {**job["checkpoint"], "file": dependency_path(job["checkpoint"]["file"])}}
        for job in definition["jobs"]
    ]
    return {**definition, "frozen_records": dependency_path(definition["frozen_records"]), "jobs": jobs}


def write_json(path, payload, *, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False)
    stage = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
        if replace:
            stage.replace(path)
        else:
            os.link(stage, path)
    finally:
        stage.unlink(missing_ok=True)


def load_job(path):
    record = json.loads(path.read_text())
    row, method, seed = (record[name] for name in ("training_condition", "method", "seed"))
    if (row not in ROWS or record["case"] != ROWS[row] or method not in METHODS
            or type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError(f"Invalid archived identity at {path}")
    protocol = record["evaluation_protocol"]
    if any(protocol.get(k) != v for k, v in {"chains": 16, "burn": 64, "draws": 256, "local_steps": 5,
                                             "evaluation_seed": seed}.items()):
        raise ValueError(f"Archived frozen protocol differs from the study design at {path}")
    checkpoint = record["checkpoint"]
    resolved = (HERE.parent / checkpoint["file"]).resolve()
    if not resolved.is_file() or sha256(resolved.read_bytes()).hexdigest() != checkpoint["sha256"]:
        raise ValueError(f"Checkpoint missing or changed for {row} seed {seed} {method}: {resolved}")
    return {"row": row, "case": ROWS[row], "method": method, "seed": seed, "source": str(path),
            "checkpoint": {"file": str(resolved), "sha256": checkpoint["sha256"]}}


def destinations(out, job):
    relative = Path(job["row"]) / f"seed-{job['seed']}" / f"{job['method']}.json"
    return {tier: out / tier / "records" / relative for tier in BUDGETS}


def completed_tiers(out, job):
    completed = set()
    for tier, destination in destinations(out, job).items():
        if not destination.is_file():
            continue
        saved = json.loads(destination.read_text())
        protocol = saved["evaluation_protocol"]
        profile = (saved["training_condition"], saved["method"], saved["seed"], saved["checkpoint"]["sha256"],
                   protocol["burn"], protocol["draws"])
        expected = (job["row"], job["method"], job["seed"], job["checkpoint"]["sha256"], *BUDGETS[tier])
        if profile != expected:
            raise ValueError(f"An incompatible record is already present at {destination}")
        completed.add(tier)
    return completed


def regenerate_report(out):
    command = [sys.executable, str(HERE / "compare_budgets.py"), "--out", str(out / "report")]
    for tier in BUDGETS:
        records = out / tier / "records"
        if any(records.glob("*/*/*.json")):
            command.extend(("--records", f"{tier}={records}"))
    if len(command) > 4:
        subprocess.run(command, cwd=HERE, check=True)


def publish_progress(out, completed_cycles, total_cycles):
    path = out / "status.json"
    if path.is_file():
        status = json.loads(path.read_text())
        status["updated_at"] = now()
        status["active"].update(completed_cycles=completed_cycles, total_cycles=total_cycles)
        status["completed_by_budget"] = {
            tier: sum(1 for _ in (out / tier / "records").glob("*/*/*.json")) for tier in BUDGETS
        }
        write_json(path, status, replace=True)


def worker(args):
    from ablation_diagnostics import evaluate_budget
    from ablation_sampling import iter_budget_samples

    out = args.out
    job = load_job(args.worker)
    already_saved = completed_tiers(out, job)
    sampler = SimpleNamespace(example=job["case"], method=job["method"], seed=job["seed"], chains=16,
                              params=Path(job["checkpoint"]["file"]), production_local_steps=5)
    files = destinations(out, job)
    trajectory_file = out / "trajectories" / job["row"] / f"seed-{job['seed']}" / f"{job['method']}.npz"
    budget_tiers = {budget: tier for tier, budget in BUDGETS.items()}
    requested = set(args.tiers)
    target_cycles = max(sum(BUDGETS[tier]) for tier in requested)
    reached = 0
    digest = None

    def progress(completed, _maximum):
        nonlocal reached
        reached = completed
        note(f"Sampled {min(completed, target_cycles)}/{target_cycles} cycles for the requested budgets")
        publish_progress(out, min(completed, target_cycles), target_cycles)

    def should_pause():
        return reached >= target_cycles or (out / "stop.request").is_file()

    windows = iter_budget_samples(
        sampler, tuple(BUDGETS.values()), resume_path=trajectory_file, checkpoint_interval=250,
        on_progress=progress, should_pause=should_pause,
    )
    for window in windows:
        tier = budget_tiers[window.burn, window.draws]
        if tier == "current":
            identity = sha256(window.samples.tobytes())
            identity.update(window.log_target_density.tobytes())
            digest = identity.hexdigest()
        if digest is None:
            raise RuntimeError("The sampler must yield the shared current window first.")
        if tier not in requested:
            continue
        destination = files[tier]
        if tier in already_saved:
            existing = json.loads(destination.read_text())
            if existing["trajectory"]["sha256"] != digest:
                raise ValueError(f"Stored results and sample checkpoint differ at {destination}")
            continue
        target = window.target
        measured = evaluate_budget(
            window.samples, case=job["case"], seed=job["seed"],
            centers=target.centers, variances=target.variances, weights=target.weights,
            log_target_density=window.log_target_density, discrepancy_draws_per_chain=256,
        )
        protocol = {**window.evaluation_protocol, "discrepancy": measured["kernel_protocol"]}
        payload = {
            "schema_version": 1, "case": job["case"], "training_condition": job["row"],
            "condition": f"{job['row']} | budget {tier}", "budget_tier": tier,
            "method": job["method"], "seed": job["seed"],
            "checkpoint": {**job["checkpoint"], "file": dependency_path(job["checkpoint"]["file"])},
            "source_record": dependency_path(job["source"]), "evaluation_protocol": protocol,
            "trajectory": {"file": dependency_path(trajectory_file), "sha256": digest,
                           "digest_scope": "shared current retained states and log densities",
                           "retained_start": window.burn, "retained_stop": window.burn + window.draws},
            "metrics": measured["metrics"], "diagnostics": measured["diagnostics"],
            "discrepancy_draw_indices": measured["discrepancy_draw_indices"],
            "sampling_seconds": {"burn_in": window.burn_in_seconds, "retained": window.retained_sampling_seconds},
        }
        write_json(destination, payload)
        publish_progress(out, min(max(reached, window.burn + window.draws), target_cycles), target_cycles)
        note(f"Saved {tier} for {job['row']} seed {job['seed']} {job['method']}")
        regenerate_report(out)
    if not requested.issubset(completed_tiers(out, job)):
        if (out / "stop.request").exists():
            return PAUSED
        raise RuntimeError("Sampling exited before the requested budgets without a stop request.")
    return 0


def collect_jobs(args):
    jobs = []
    identities = set()
    for source in sorted(args.frozen_records.glob("*/*/*.json")):
        row, seed_folder, name = source.parent.parent.name, source.parent.name, source.stem
        if row not in args.rows or name not in args.methods:
            continue
        if args.seeds is not None and seed_folder not in {f"seed-{seed}" for seed in args.seeds}:
            continue
        job = load_job(source)
        identity = (job["row"], job["seed"], job["method"])
        if identity in identities:
            raise ValueError(f"Duplicate frozen checkpoint identity at {source}")
        identities.add(identity)
        jobs.append(job)
    if not jobs:
        raise ValueError("No matching saved checkpoints were found.")
    return sorted(jobs, key=lambda j: (j["seed"] != 1, j["seed"], tuple(ROWS).index(j["row"]),
                                       METHODS.index(j["method"])))


def run(args):
    out = args.out
    jobs = collect_jobs(args)
    requested = set(args.tiers)
    selected = {"rows": args.rows, "methods": args.methods, "seeds": args.seeds}
    definition = {"frozen_records": str(args.frozen_records), "budgets": BUDGETS,
                  "chains": 16, "local_updates_per_global": 5, "discrepancy_draws_per_chain": 256,
                  "selected": selected, "jobs": jobs}
    portable = portable_study(definition)
    manifest = out / "study.json"
    if manifest.is_file():
        if portable_study(json.loads(manifest.read_text())) != json.loads(json.dumps(portable)):
            raise ValueError(f"Existing study settings differ at {manifest}")
    else:
        write_json(manifest, portable)
    def status(state, active=None, error=None):
        counts = {tier: 0 for tier in BUDGETS}
        complete = 0
        for job in jobs:
            saved = completed_tiers(out, job)
            complete += requested.issubset(saved)
            for tier in saved:
                counts[tier] += 1
        write_json(out / "status.json", {"state": state, "updated_at": now(), "total_checkpoints": len(jobs),
                                        "requested_budgets": args.tiers,
                                        "completed_checkpoints": complete, "completed_by_budget": counts,
                                        "active": active, "error": error}, replace=True)

    env = {**os.environ, "JAX_PLATFORMS": "cpu", "WANDB_MODE": "disabled", "MPLBACKEND": "Agg"}
    for job in jobs:
        if requested.issubset(completed_tiers(out, job)):
            continue
        if (out / "stop.request").is_file():
            status("paused")
            return 0
        log = out / "logs" / job["row"] / f"seed-{job['seed']}" / f"{job['method']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        label = f"{job['row']} seed {job['seed']} {job['method']}"
        status("running", {"label": label, "log": str(log)})
        note(f"Running {label}")
        with log.open("a") as stream:
            result = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--out", str(out),
                                     "--worker", job["source"], "--tiers", *args.tiers], cwd=HERE, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT)
        if result.returncode == PAUSED:
            status("paused", {"label": label, "log": str(log)})
            note(f"Paused safely during {label}")
            return 0
        if result.returncode:
            status("failed", {"label": label, "log": str(log)}, f"Worker exited with code {result.returncode}")
            note(f"Worker failed for {label}. See {log}")
            return 1
        note(f"Completed {', '.join(args.tiers)} for {label}")
    regenerate_report(out)
    status("completed")
    note(f"Completed {len(jobs)} checkpoints")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--frozen-records", type=Path, default=OFFICIAL)
    parser.add_argument("--rows", nargs="+", choices=ROWS, default=list(ROWS))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--tiers", nargs="+", choices=BUDGETS, default=["short"])
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.frozen_records = args.frozen_records.resolve()
    args.tiers = list(dict.fromkeys(args.tiers))
    for protected in (HERE / "results", HERE / "mala_results", args.frozen_records):
        if args.out.is_relative_to(protected.resolve()) or protected.resolve().is_relative_to(args.out):
            parser.error("Choose an independent output folder for the sampling-budget experiment.")
    if args.worker is not None:
        return worker(args)
    args.out.mkdir(parents=True, exist_ok=True)
    with (HERE / "results/.suite.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another experiment is active. Run the sampling-budget ablation serially.")
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
