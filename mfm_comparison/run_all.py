"""Run paired local MFM experiments with one or two independent workers."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from threading import Lock
from uuid import uuid4


HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "results"
UPSTREAM = HERE.parent / "mfm"
BASELINE = HERE.parent / "mfm_reproduction"
sys.path.insert(0, str(BASELINE))
from run import PAPER_SEEDS, ROWS, timestamped_status, write_json
from compare import primary_frozen_metrics
from evaluation_timing import execution_environment


PAPER_TARGETS = {
    "4-mode": (128, 0.2, 12800),
    "gaussian-mixture": (128, 0.2, 12800),
    "phi-four": (1024, 0.0001, 1024),
    "pines": (128, 0.01, 128),
}
METHODS = ("original", "iid", "ot")
GAUSSIAN_ROWS = [name for name, row in ROWS.items() if row.table == 1]


@dataclass(frozen=True)
class Job:
    row_name: str
    seed: int
    method: str

    @property
    def group(self):
        return self.row_name, self.seed

    def identity(self):
        return {"condition": self.row_name, "seed": self.seed, "method": self.method}


@dataclass
class Attempt:
    started_at: str
    ref: dict
    peers: dict = field(default_factory=dict)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class ExecutionAudit:
    def __init__(self, path, worker_limit):
        self.path = path
        self.worker_limit = worker_limit
        self.session = uuid4().hex
        self.lock = Lock()
        self.active = {}

    def append(self, event):
        with self.path.open("a") as stream:
            stream.write(json.dumps({"session": self.session, "worker_limit": self.worker_limit, **event}) + "\n")

    def start(self, job, reused):
        with self.lock:
            ref = {**job.identity(), "attempt": uuid4().hex}
            attempt = Attempt(utc_now(), ref)
            for peer in self.active.values():
                peer.peers[ref["attempt"]] = ref
                attempt.peers[peer.ref["attempt"]] = peer.ref
            self.active[job] = attempt
            self.append({"event": "started", "at": attempt.started_at, **ref,
                         "reused_artifact": reused, "active_jobs": [item.ref for item in self.active.values()]})

    def finish(self, job, reused, success):
        with self.lock:
            attempt = self.active.pop(job)
            result = {
                "session": self.session,
                "attempt": attempt.ref["attempt"],
                "worker_limit": self.worker_limit,
                "started_at": attempt.started_at,
                "finished_at": utc_now(),
                "overlapped_with": list(attempt.peers.values()),
                "reused_artifact": reused,
                # A cached artifact may predate the scheduler that recovered it.
                "timing_valid": self.worker_limit == 1 and not reused,
            }
            self.append({"event": "finished" if success else "failed", **job.identity(), **result})
            return result


def run_logged(command, log, cwd):
    with log.open("a") as stream:
        subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)


def baseline_output(root):
    local_baseline = root.parent / "baseline"
    if root.parent == DEFAULT_RESULTS and not (local_baseline / root.name).is_dir():
        return BASELINE / "results"
    return local_baseline


def baseline_metrics(row_name, seed, mode, log, output, *, save_params):
    command = [sys.executable, "-u", str(BASELINE / "run.py"), "--out", str(output),
               "--rows", row_name, "--seeds", str(seed)]
    if mode == "quick":
        command.append("--quick")
    if save_params:
        command.append("--save-params")
    run_logged(command, log, BASELINE)
    path = output / mode / row_name / f"seed-{seed}.json"
    result = json.loads(path.read_text())
    return {
        **result["flow"],
        "wall_seconds": result["wall_seconds"],
    }, path


def report_metrics(row, seed, method, args, output, log):
    particles, mala_step, evaluations = PAPER_TARGETS[row.example]
    steps = row.steps
    local_steps = row.local_steps
    production_draws = args.production_draws
    if args.quick:
        steps = 12
        local_steps = min(local_steps, steps)
        evaluations = particles
    output.parent.mkdir(parents=True, exist_ok=True)
    pairing = "independent" if method == "iid" else "ot"
    summary = output / pairing / "summary.json"
    if not summary.is_file():
        temporary = Path(mkdtemp(prefix=f".{method}-", dir=output.parent)) / "run"
        command = [
            sys.executable, "-u", "-m", "ot_mfm.run", "--example", row.example,
            "--seed", str(seed), "--pairing", pairing, "--out", str(temporary),
            "--train-steps", str(steps), "--k-q", str(local_steps), "--particles", str(particles),
            "--width", str(row.width), "--mala-step", str(mala_step), "--eval-samples", str(evaluations),
            "--draws", str(production_draws), "--burn", str(args.production_burn),
        ]
        if row.hutchinson:
            command.append("--hutchs")
        run_logged(command, log, UPSTREAM)
        temporary.rename(output)
        temporary.parent.rmdir()
    result = json.loads(summary.read_text())
    acceptance = result["frozen_global_acceptance"] if production_draws else result["online_global_acceptance"]
    return {
        **result["flow_metrics"],
        **primary_frozen_metrics(result.get("frozen_diagnostics")),
        "training_seconds": result["training_seconds"],
        "assignment_seconds": result["assignment_seconds"],
        "wall_seconds": result["total_seconds"],
        "global_acceptance": acceptance,
        "ode_steps": result.get("ode_steps_per_global_proposal"),
        "ess_per_total_second": result["ess_per_total_second"],
    }, summary


def evaluate_frozen_group(args, root, mode, group, methods):
    row_name, seed = group
    budget = f"n{args.frozen_chains}-b{args.frozen_burn}-d{args.frozen_draws}-q{args.frozen_local_steps}"
    output = root.parent / "frozen-v2" / mode / budget
    command = [
        sys.executable, "-u", str(HERE / "evaluate_saved.py"), "--out", str(output),
        "--comparison-root", str(root), "--baseline-root", str(baseline_output(root) / mode),
        "--rows", row_name, "--seeds", str(seed), "--methods", *methods, "--exclusive-timing",
        "--chains", str(args.frozen_chains), "--burn", str(args.frozen_burn),
        "--draws", str(args.frozen_draws), "--production-local-steps", str(args.frozen_local_steps),
    ]
    if mode == "quick":
        command.append("--quick")
    print(timestamped_status(f"Evaluating frozen chains for {row_name} seed {seed}."), flush=True)
    subprocess.run(command, cwd=HERE, check=True)


def group_dir(root, kind, group):
    row_name, seed = group
    return root / kind / row_name / f"seed-{seed}"


def job_timing_contexts(row, method, args, execution):
    particles, _, evaluation_draws = PAPER_TARGETS[row.example]
    steps = 12 if args.quick else row.steps
    budget = {"training_updates": steps, "training_particles": particles,
              "local_updates_before_global": min(row.local_steps, steps), "hidden_width": row.width}
    environment = execution_environment(os.environ["JAX_PLATFORMS"])
    exclusive = execution["timing_valid"]
    if method == "original":
        training = "released MFM training timer with per-update diagnostics"
        wall = "released MFM training, direct-flow evaluation, resampling and plot generation"
    else:
        training = "report MFM training timer with assignment when applicable"
        wall = "report MFM setup, training, evaluation and optional frozen cycles"
    timings = {
        "training_seconds": {"scope": training, "budget": budget},
        "wall_seconds": {"scope": wall, "budget": {**budget, "direct_flow_draws": particles if args.quick else evaluation_draws,
                                                  "frozen_draws": args.production_draws, "frozen_burn": args.production_burn}},
    }
    if method != "original":
        timings["assignment_seconds"] = {"scope": "minibatch assignment within report MFM training", "budget": budget}
    return {metric: {**context, "environment": environment, "exclusive": exclusive}
            for metric, context in timings.items()}


def run_job(job, args, root, mode, audit):
    row_name, seed, method = job.row_name, job.seed, job.method
    row = ROWS[row_name]
    log_dir = group_dir(root, "logs", job.group)
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{method}.log"
    output = group_dir(root, "artifacts", job.group) / method
    if method == "original":
        detail_path = baseline_output(root) / mode / row_name / f"seed-{seed}.json"
    else:
        pairing = "independent" if method == "iid" else "ot"
        detail_path = output / pairing / "summary.json"
    reused = detail_path.is_file()
    print(timestamped_status(f"Running {row_name} seed {seed} {method} (worker limit {args.workers}). Log {log}"),
          flush=True)
    audit.start(job, reused)
    completed = False
    try:
        try:
            if method == "original":
                metrics, detail = baseline_metrics(row_name, seed, mode, log, baseline_output(root),
                                                   save_params=not reused and not args.skip_frozen_evaluation)
                scope = "author diagnostics, resampling and plots"
            else:
                metrics, detail = report_metrics(row, seed, method, args, output, log)
                scope = "paired report setup, training, evaluation and optional frozen sampling"
            completed = True
        finally:
            execution = audit.finish(job, reused, completed)
        write_json(group_dir(root, "records", job.group) / f"{method}.json", {
            "case": row.example,
            **job.identity(),
            "timing_scope": scope,
            "metrics": metrics,
            "details": str(detail),
            "execution": execution,
            "timing_contexts": job_timing_contexts(row, method, args, execution),
            "direct_flow_protocol": {
                "draws": PAPER_TARGETS[row.example][0 if args.quick else 2],
                "estimators": "upstream direct-flow RBF MMD and IMQ KSD U/V",
            },
        })
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        message = f"Failed {row_name} seed {seed} {method}. {error}"
        print(timestamped_status(message), file=sys.stderr, flush=True)
        return False
    message = f"Saved {row_name} seed {seed} {method}. Distinct overlapping jobs {len(execution['overlapped_with'])}."
    print(timestamped_status(message), flush=True)
    return True


def next_job_index(pending, active):
    active_groups = {job.group for job in active}
    original_active = any(job.method == "original" for job in active)
    return next((index for index, job in enumerate(pending)
                 if job.group not in active_groups and (job.method != "original" or not original_active)), None)


def run_queue(args, root, mode, groups, stop_file):
    audit = ExecutionAudit(root / "execution.jsonl", args.workers)
    methods = tuple(dict.fromkeys(args.methods))
    pending = [Job(*group, method) for group in groups for method in methods
               if not (group_dir(root, "records", group) / f"{method}.json").is_file()]
    outstanding = Counter(job.group for job in pending)
    evaluations = [] if args.skip_frozen_evaluation else list(groups)
    failures = []
    evaluation_failures = []
    active = {}
    paused = False
    needs_report = any((root / "records").glob("*/*/*.json"))
    print(timestamped_status(f"Queue worker limit {args.workers}. Execution audit {audit.path}"), flush=True)
    audit.append({"event": "queue_started", "at": utc_now(), "pending_jobs": len(pending)})

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while pending or active or evaluations or needs_report:
            if needs_report:
                subprocess.run([sys.executable, str(HERE / "compare.py"), str(root / "records"),
                                "--out", str(root / "report")], check=True)
                needs_report = False
            if not paused and stop_file.exists():
                paused = True
                print(timestamped_status(f"Queue stop requested. Finishing {len(active)} active jobs."), flush=True)

            ready = next((group for group in evaluations if not outstanding[group]), None)
            if ready is not None and not paused and not active:
                evaluations.remove(ready)
                completed = [method for method in methods
                             if (group_dir(root, "records", ready) / f"{method}.json").is_file()]
                if completed:
                    row_name, seed = ready
                    audit.append({"event": "exclusive_frozen_evaluation_started", "at": utc_now(),
                                  "condition": row_name, "seed": seed})
                    try:
                        evaluate_frozen_group(args, root, mode, ready, completed)
                    except (OSError, ValueError, subprocess.CalledProcessError) as error:
                        evaluation_failures.append(ready)
                        print(timestamped_status(f"Frozen evaluation failed for {row_name} seed {seed}. {error}"),
                              file=sys.stderr, flush=True)
                    finally:
                        audit.append({"event": "exclusive_frozen_evaluation_finished", "at": utc_now(),
                                      "condition": row_name, "seed": seed})
                continue

            if not paused and ready is None:
                while len(active) < args.workers:
                    index = next_job_index(pending, active.values())
                    if index is None:
                        break
                    job = pending.pop(index)
                    active[pool.submit(run_job, job, args, root, mode, audit)] = job
            if not active:
                break
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                job = active.pop(future)
                if not future.result():
                    failures.append(job)
                outstanding[job.group] -= 1
                if not outstanding[job.group] and any(group_dir(root, "records", job.group).glob("*.json")):
                    needs_report = True

    audit.append({"event": "queue_stopped" if paused else "queue_finished", "at": utc_now(),
                  "remaining_jobs": len(pending), "failed_jobs": len(failures),
                  "failed_evaluations": len(evaluation_failures)})
    return int(bool(failures or evaluation_failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--rows", nargs="+", choices=ROWS, help="Run specific paper configurations.")
    selection.add_argument("--all-rows", action="store_true", help="Also include the two high-dimensional tasks.")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--quick", action="store_true", help="Use 12 updates for an integration check.")
    parser.add_argument("--production-draws", type=int, default=0)
    parser.add_argument("--production-burn", type=int, default=0)
    parser.add_argument("--skip-frozen-evaluation", action="store_true",
                        help="Run only the existing training and direct-flow evaluation.")
    parser.add_argument("--frozen-chains", type=int, default=16)
    parser.add_argument("--frozen-burn", type=int, default=32)
    parser.add_argument("--frozen-draws", type=int, default=64)
    parser.add_argument("--frozen-local-steps", type=int, default=5)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1,
                        help="Maximum active methods, with one original method at a time.")
    parser.add_argument("--stop-file", type=Path,
                        help="Finish active jobs when this file appears. Defaults to <result directory>/stop.request.")
    args = parser.parse_args()
    rows = args.rows or (list(ROWS) if args.all_rows else GAUSSIAN_ROWS)
    seeds = list(dict.fromkeys(args.seeds or ([1] if args.quick else PAPER_SEEDS)))
    if min(seeds) < 0 or max(seeds) >= 2**32:
        parser.error(timestamped_status("Seeds must be unsigned 32-bit integers."))
    if args.production_draws < 0 or args.production_burn < 0:
        parser.error(timestamped_status("Production draws and burn-in must be nonnegative."))
    if min(args.frozen_chains, args.frozen_draws) < 4 or args.frozen_burn < 0 or args.frozen_local_steps < 1:
        parser.error(timestamped_status("Frozen evaluation requires at least four chains and draws, nonnegative burn-in, and a local update."))

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["MPLBACKEND"] = "Agg"
    mode = "quick" if args.quick else "full"
    root = args.out.resolve() / mode
    root.mkdir(parents=True, exist_ok=True)
    settings = {
        "quick": args.quick,
        "jax_platforms": os.environ["JAX_PLATFORMS"],
        "production_draws": args.production_draws,
        "production_burn": args.production_burn,
        "upstream_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UPSTREAM, text=True).strip(),
        "ot_entry_sha256": sha256((UPSTREAM / "ot_mfm" / "run.py").read_bytes()).hexdigest(),
    }

    DEFAULT_RESULTS.mkdir(parents=True, exist_ok=True)
    legacy_locks = [DEFAULT_RESULTS / candidate / "run.lock" for candidate in ("full", "quick")
                    if (DEFAULT_RESULTS / candidate / "run.lock").is_file()]
    lock_paths = dict.fromkeys([DEFAULT_RESULTS / ".suite.lock", *legacy_locks, root / "run.lock"])
    with ExitStack() as locks:
        for path in lock_paths:
            lock = locks.enter_context(path.open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(timestamped_status(f"A comparison is already running under {path.parent}"))
        settings_path = root / "settings.json"
        if settings_path.is_file() and json.loads(settings_path.read_text()) != settings:
            parser.error(timestamped_status("These settings differ from an existing run. Use another --out directory."))
        write_json(settings_path, settings)
        groups = [(row_name, seed) for seed in seeds for row_name in dict.fromkeys(rows)]
        stop_file = args.stop_file.resolve() if args.stop_file else root / "stop.request"
        return run_queue(args, root, mode, groups, stop_file)


if __name__ == "__main__":
    raise SystemExit(main())
