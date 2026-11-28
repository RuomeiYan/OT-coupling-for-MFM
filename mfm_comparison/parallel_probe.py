"""Measure local queue throughput and verify the results under worker overlap."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import runpy
import subprocess
import sys
from datetime import datetime, timezone
from time import perf_counter


HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "mfm"
REPRO = HERE.parent / "mfm_reproduction"
METHODS = ("original", "ot")
SEED = 1
STEPS = 144
K_Q = 10
CHAINS = 128
EVALUATION_BATCHES = 100
METRICS = ("mmd", "ksd_u", "ksd_v", "mean_log_density")
MIN_SAVING = 0.08
MAX_COMBINED_RSS = 10 * 1024**3
EXECUTION_ENV = {
    "JAX_PLATFORMS": "cpu",
    "JAX_ENABLE_X64": "true",
    "WANDB_MODE": "disabled",
    "MPLBACKEND": "Agg",
    "TQDM_DISABLE": "1",
}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measured_workload(method, out):
    """Run inside its own process and record its own peak RSS, in bytes."""
    started_utc, started = timestamp(), perf_counter()
    result = {"started_utc": started_utc, "method": method}
    try:
        if method == "original":
            sys.path.insert(0, str(REPRO))
            from run import ROWS, row_identity, run_worker

            row = "4-mode-k10"
            commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
            identity = row_identity(row, SEED, False, commit, "cpu")
            arguments = list(ROWS[row].arguments(False))
            arguments[arguments.index("--learning_iter") + 1] = str(STEPS)
            arguments.extend(("--num_chain", str(CHAINS), "--eval_iter", str(EVALUATION_BATCHES)))
            identity["upstream_arguments"] = arguments
            result["parameters"] = identity
            run_worker(REPO, out, identity, save_params=True)
            raw = out / row / f"seed-{SEED}.json"
            result["metrics"] = json.loads(raw.read_text())["flow"]
            result["checkpoint_sha256"] = sha256(raw.with_suffix(".msgpack"))
        else:
            sys.path.insert(0, str(REPO))
            os.chdir(REPO)
            run_dir = out / "fit"
            arguments = ["--example", "4-mode", "--pairing", "ot", "--seed", str(SEED),
                         "--train-steps", str(STEPS), "--k-q", str(K_Q), "--particles", str(CHAINS),
                         "--width", "128", "--mala-step", "0.2", "--eval-samples",
                         str(CHAINS * EVALUATION_BATCHES), "--draws", "0", "--burn", "0", "--out", str(run_dir)]
            result["parameters"] = arguments
            sys.argv = ["ot_mfm.run", *arguments]
            runpy.run_module("ot_mfm.run", run_name="__main__")
            artifact = run_dir / "ot"
            summary = json.loads((artifact / "summary.json").read_text())
            result["metrics"] = summary["flow_metrics"]
            result["checkpoint_sha256"] = sha256(artifact / "params.msgpack")
            result["flow_samples_sha256"] = sha256(artifact / "flow_samples.npy")
        result["succeeded"] = True
    except BaseException as error:
        result.update(succeeded=False, error=f"{type(error).__name__}: {error}")
        raise
    finally:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result.update(finished_utc=timestamp(), wall_seconds=perf_counter() - started,
                      peak_rss_bytes=int(rss if sys.platform == "darwin" else rss * 1024))
        save_json(out / "job.json", result)


def vm_counters():
    try:
        text = subprocess.check_output(["/usr/bin/vm_stat"], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return {}
    return {key.lower(): int(value) for key, value in
            re.findall(r"^(Swapouts|Pageouts):\s*(\d+)\.", text, re.MULTILINE)}


def run_phase(root, workers, environment):
    root.mkdir()
    before = vm_counters()
    started_utc, started = timestamp(), perf_counter()
    jobs = {}
    try:
        for method in METHODS:
            out = root / method
            out.mkdir()
            with (out / "stdout.log").open("wb") as stream:
                job = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--out", str(out),
                                        "--worker", method], env=environment, cwd=HERE, stdout=stream,
                                       stderr=subprocess.STDOUT)
            jobs[method] = job
            if workers == 1:
                job.wait()
    finally:
        for job in jobs.values():
            job.wait()
    elapsed, finished_utc = perf_counter() - started, timestamp()
    after = vm_counters()
    results = {}
    for method, job in jobs.items():
        record = root / method / "job.json"
        data = json.loads(record.read_text()) if record.is_file() else {"succeeded": False}
        results[method] = {**data, "returncode": job.returncode, "stdout": str(record.with_name("stdout.log"))}
    return {"workers": workers, "started_utc": started_utc, "finished_utc": finished_utc,
            "combined_wall_seconds": elapsed, "jobs": results, "vm_before": before, "vm_after": after,
            "vm_delta": {key: after[key] - before[key] for key in before.keys() & after.keys()}}


def succeeded(phase):
    return all(item["succeeded"] and item["returncode"] == 0 for item in phase["jobs"].values())


def compare_phases(serial, parallel):
    if not succeeded(serial) or not succeeded(parallel):
        return {"recommended_workers": 1, "reason": "At least one probe job failed."}
    differences = {}
    for method in METHODS:
        a, b = serial["jobs"][method], parallel["jobs"][method]
        metrics = {key: {"serial": a["metrics"].get(key), "parallel": b["metrics"].get(key)}
                   for key in METRICS}
        for item in metrics.values():
            x, y = item["serial"], item["parallel"]
            item["matches"] = isinstance(x, (float, int)) and isinstance(y, (float, int)) and math.isclose(
                x, y, rel_tol=1e-10, abs_tol=1e-12)
        differences[method] = {"metrics": metrics, "checkpoint_bytes_match":
                               a["checkpoint_sha256"] == b["checkpoint_sha256"],
                               "flow_sample_bytes_match": None if method == "original" else
                               a["flow_samples_sha256"] == b["flow_samples_sha256"]}
    matches = all(metric["matches"] for job in differences.values() for metric in job["metrics"].values())
    bytes_match = all(job["checkpoint_bytes_match"] and job["flow_sample_bytes_match"] is not False
                      for job in differences.values())
    peak_sum = sum(job["peak_rss_bytes"] for job in parallel["jobs"].values())
    swapouts = parallel["vm_delta"].get("swapouts")
    serial_swapouts = serial["vm_delta"].get("swapouts")
    memory_safe = peak_sum <= MAX_COMBINED_RSS and swapouts == 0 and serial_swapouts is not None
    saving = 1 - parallel["combined_wall_seconds"] / serial["combined_wall_seconds"]
    passes = matches and bytes_match and memory_safe and saving >= MIN_SAVING
    return {"recommended_workers": 2 if passes else 1, "wall_time_fraction_saved": saving,
            "statistical_metrics_match": matches, "artifact_bytes_match": bytes_match,
            "metric_comparison": differences,
            "combined_peak_rss_upper_bound_bytes": peak_sum, "memory_safe": memory_safe,
            "minimum_wall_time_fraction_saved": MIN_SAVING, "combined_rss_limit_bytes": MAX_COMBINED_RSS,
            "reason": "Two workers passed the throughput, memory, and reproducibility checks." if passes else
            "Two workers did not pass every throughput, memory, and reproducibility check."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.worker:
        measured_workload(args.worker, out)
        return

    out.mkdir(parents=True)
    result = {"started_utc": timestamp(), "recommended_workers": 1,
              "probe": {"seed": SEED, "steps": STEPS, "k_q": K_Q, "chains": CHAINS,
                        "evaluation_samples": CHAINS * EVALUATION_BATCHES}, "environment": EXECUTION_ENV}
    environment = {**os.environ, **EXECUTION_ENV}
    try:
        print(f"[{timestamp()}] Measuring serial original and OT probe", flush=True)
        serial = result["serial"] = run_phase(out / "serial", 1, environment)
        save_json(out / "probe.json", result)
        if succeeded(serial):
            print(f"[{timestamp()}] Measuring concurrent original and OT probe", flush=True)
            parallel = result["parallel"] = run_phase(out / "parallel", 2, environment)
            result.update(compare_phases(serial, parallel))
        else:
            result["reason"] = "Serial workload failed. Two-worker workloads were not started."
    except (OSError, ValueError, KeyError, ZeroDivisionError) as error:
        result["reason"] = f"Probe could not complete: {error}"
    finally:
        result["finished_utc"] = timestamp()
        save_json(out / "probe.json", result)
    print(f"[{timestamp()}] Recommended workers: {result['recommended_workers']}. {out / 'probe.json'}", flush=True)


if __name__ == "__main__":
    main()
