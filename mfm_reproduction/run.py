"""Reproduce the MFM rows in Tables 1–2 using the unmodified author checkout."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys
import time
from zoneinfo import ZoneInfo


HERE = Path(__file__).resolve().parent
PAPER_SEEDS = tuple(index**10 for index in range(10))
METRICS = ("mean_log_density", "ksd_u", "ksd_v", "mmd", "training_seconds")
STATUS_TIMEZONE = ZoneInfo("America/Vancouver")


def timestamped_status(message):
    now = datetime.now(STATUS_TIMEZONE).isoformat(timespec="seconds")
    return f"[{now} {STATUS_TIMEZONE.key}] {message}"


@dataclass(frozen=True)
class PaperRow:
    example: str
    steps: int
    local_steps: int
    width: int
    hutchinson: bool
    table: int
    reference: dict

    def arguments(self, quick):
        steps = 12 if quick else self.steps
        local_steps = min(self.local_steps, steps) if quick else self.local_steps
        result = [
            "--example", self.example,
            "--learning_iter", str(steps),
            "--mcmc_per_flow_steps", str(local_steps),
            "--seed", "1",  # Upstream treats --seed 0 as a request for all seeds.
        ]
        for option in ("--hidden_x", "--hidden_t", "--hidden_xt"):
            result.extend((option, str(self.width), str(self.width)))
        if self.hutchinson:
            result.append("--hutchs")
        if quick:
            result.extend(("--eval_iter", "1", "--grid_width", "32"))
        return result


ROWS = {
    "4-mode-k5000": PaperRow("4-mode", 5000, 5000, 128, False, 1, {
        "mmd": (2.37e-3, 2.29e-3), "training_seconds": (27.9, 1.27),
    }),
    "4-mode-k10": PaperRow("4-mode", 5000, 10, 128, False, 1, {
        "mmd": (8.13e-4, 4.41e-4), "training_seconds": (117, 5.65),
    }),
    "16-mode-k5000": PaperRow("gaussian-mixture", 5000, 5000, 128, False, 1, {
        "mmd": (1.88e-2, 3.67e-3), "training_seconds": (28.2, 2.84),
    }),
    "16-mode-k10": PaperRow("gaussian-mixture", 5000, 10, 128, False, 1, {
        "mmd": (2.87e-3, 9.67e-4), "training_seconds": (89.6, 5.19),
    }),
    "allen-cahn-k10000": PaperRow("phi-four", 10000, 10000, 256, True, 2, {
        "ksd_u": (2.61, 2.00), "ksd_v": (20.9, 2.49), "training_seconds": (52.3, 1.23),
    }),
    "allen-cahn-k1000-hte": PaperRow("phi-four", 10000, 1000, 256, True, 2, {
        "ksd_u": (2.67, 2.16), "ksd_v": (21.0, 2.66), "training_seconds": (53.6, 1.33),
    }),
    "cox-k10000": PaperRow("pines", 10000, 10000, 1024, True, 2, {
        "ksd_u": (1.13e-1, .05), "ksd_v": (28.1, .24), "training_seconds": (117, 4.19),
    }),
    "cox-k1000-hte": PaperRow("pines", 10000, 1000, 1024, True, 2, {
        "ksd_u": (1.12e-1, .04), "ksd_v": (28.1, .23), "training_seconds": (143, 14.5),
    }),
}


def result_path(root, row_name, seed):
    return root / row_name / f"seed-{seed}.json"


def write_bytes(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def write_json(path, payload):
    write_bytes(path, (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode())


def find_existing(path, identity):
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    if result.get("identity") != identity:
        raise ValueError(f"Result settings differ at {path}. Use a separate output directory.")
    return result


def row_identity(row_name, seed, quick, commit, backend):
    return {
        "row": row_name,
        "seed": seed,
        "upstream_commit": commit,
        "jax_platforms": backend,
        "upstream_arguments": ROWS[row_name].arguments(quick),
    }


def metric_values(array, has_mmd):
    values = dict(zip(METRICS, array.tolist(), strict=True))
    if not has_mmd:
        values["mmd"] = None
    return {name: value if value is None or math.isfinite(value) else None
            for name, value in values.items()}


def run_worker(repo, root, identity, save_params=False):
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["JAX_PLATFORMS"] = identity["jax_platforms"]
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".matplotlib"))
    os.chdir(repo)
    sys.path.insert(0, str(repo))

    import jax
    import exe_flow_matching as upstream

    row_name = identity["row"]
    seed = identity["seed"]
    destination = result_path(root, row_name, seed)
    checkpoint = destination.with_suffix(".msgpack")
    existing = find_existing(destination, identity) if save_params else None
    checkpoint_only = existing is not None
    original_run = upstream.run
    captured = []
    final_params = None

    class ParametersCaptured(Exception):
        pass

    if save_params:
        from flax import serialization

        if checkpoint_only and existing["jax_version"] != jax.__version__:
            raise ValueError("Use the same JAX version as the existing run to regenerate its checkpoint.")
        create_train_data = upstream.create_train_data_gn

        def capture_train_data(*args, **kwargs):
            generate, init, transform = create_train_data(*args, **kwargs)

            def capture_final_params(key, sample, params, **kwargs):
                # Upstream calls the returned transform after its optimizer loop.
                # The training kernels call their internal transform directly.
                nonlocal final_params
                final_params = params
                if checkpoint_only:
                    raise ParametersCaptured
                return transform(key, sample, params, **kwargs)

            return generate, init, capture_final_params

        upstream.create_train_data_gn = capture_train_data

    def record_run(dist, args, target_gn):
        args.seed = seed
        started = time.perf_counter()
        raw, resampled = original_run(dist, args, target_gn)
        captured.append({
            "identity": identity,
            "jax_version": jax.__version__,
            "devices": [str(device) for device in jax.devices()],
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "wall_seconds": time.perf_counter() - started,
            "flow": metric_values(raw, target_gn is not None),
            "importance_resampled": metric_values(resampled, target_gn is not None),
        })
        return raw, resampled

    upstream.run = record_run
    entry = repo / "multi_modal.py"
    sys.argv = [str(entry), *identity["upstream_arguments"]]
    try:
        runpy.run_path(str(entry), run_name="__main__")
    except ParametersCaptured:
        if not checkpoint_only:
            raise
    if not checkpoint_only and len(captured) != 1:
        raise RuntimeError(f"Expected one author run for seed {seed}, got {len(captured)}")
    if save_params:
        if final_params is None:
            raise RuntimeError(f"No final parameters captured for seed {seed}")
        write_bytes(checkpoint, serialization.to_bytes(final_params))
    if not checkpoint_only:
        write_json(destination, captured[0])


def aggregate(root, quick, commit, backend):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary = {"quick": quick, "upstream_commit": commit, "jax_platforms": backend, "rows": {}}
        for row_name, row in ROWS.items():
            records = []
            for path in (root / row_name).glob("seed-*.json"):
                seed = int(path.stem.removeprefix("seed-"))
                records.append(find_existing(path, row_identity(row_name, seed, quick, commit, backend)))
            actual = {}
            for name in METRICS:
                values = [record["flow"][name] for record in records if record["flow"][name] is not None]
                if values:
                    actual[name] = {
                        "mean": statistics.fmean(values),
                        "half_width_1_96_population_sd": 1.96 * statistics.pstdev(values),
                        "n": len(values),
                    }
            completed = sorted(record["identity"]["seed"] for record in records)
            summary["rows"][row_name] = {
                "paper_table": row.table,
                "paper_mean_and_reported_half_width": row.reference,
                "completed_seeds": completed,
                "remaining_paper_seeds": [] if quick else sorted(set(PAPER_SEEDS) - set(completed)),
                "flow_metrics": actual,
            }
        write_json(root / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parent / "mfm")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--rows", nargs="+", choices=ROWS, default=tuple(ROWS))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--quick", action="store_true", help="Run a short smoke test in a separate results folder.")
    parser.add_argument("--save-params", action="store_true", help="Save final flow parameters for frozen-chain diagnostics.")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()

    repo = args.repo.resolve()
    if not (repo / "multi_modal.py").is_file():
        parser.error(timestamped_status(f"Could not find the authors' multi_modal.py under {repo}"))
    root = args.out.resolve() / ("quick" if args.quick else "full")
    backend = os.environ.get("JAX_PLATFORMS", "cpu")
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if args.worker:
        row_name, seed = args.worker
        run_worker(repo, root, row_identity(row_name, int(seed), args.quick, commit, backend), args.save_params)
        return 0

    seeds = dict.fromkeys(args.seeds or ((0,) if args.quick else PAPER_SEEDS))
    if any(seed < 0 or seed > 2**32 - 1 for seed in seeds):
        parser.error(timestamped_status("Seeds must be unsigned 32-bit integers."))
    failures = []
    for row_name in dict.fromkeys(args.rows):
        for seed in seeds:
            path = result_path(root, row_name, seed)
            checkpoint = path.with_suffix(".msgpack")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                existing = find_existing(path, row_identity(row_name, seed, args.quick, commit, backend))
                if existing and (not args.save_params or checkpoint.is_file()):
                    print(timestamped_status(f"Completed earlier {row_name} seed {seed}"), flush=True)
                    continue
                command = [sys.executable, "-u", __file__, "--repo", str(repo), "--out", str(args.out.resolve()),
                           "--worker", row_name, str(seed)]
                if args.quick:
                    command.append("--quick")
                if args.save_params:
                    command.append("--save-params")
                log_path = path.with_suffix(".log")
                print(timestamped_status(f"Running {row_name} seed {seed} ({log_path})"), flush=True)
                with log_path.open("a") as log:
                    print(f"\nAttempt {datetime.now(timezone.utc).isoformat()}", file=log, flush=True)
                    process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
                completed = path.is_file() and (not args.save_params or checkpoint.is_file())
                if process.returncode != 0 or not completed:
                    failures.append(f"{row_name} seed {seed}")
                    print(timestamped_status(f"Failed {failures[-1]} ({log_path})"), file=sys.stderr, flush=True)
                else:
                    print(timestamped_status(f"{'Kept' if existing else 'Saved'} {path}"), flush=True)
                    if args.save_params:
                        print(timestamped_status(f"Saved {checkpoint}"), flush=True)
                aggregate(root, args.quick, commit, backend)
    aggregate(root, args.quick, commit, backend)
    print(timestamped_status(f"Summary {root / 'summary.json'}"), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
