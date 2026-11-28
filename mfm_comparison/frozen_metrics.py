"""Compare trained MFM flows using the same exact-trace, beta-one MCMC protocol."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import msgpack_restore
from jax.experimental.ode import odeint


UPSTREAM = Path(__file__).resolve().parents[1] / "mfm"
sys.path.insert(0, str(UPSTREAM))
from exe_flow_matching import VectorFieldNet
from ot_mfm.diagnostics import frozen_diagnostics
from ot_mfm.run import TARGET_DEFAULTS, GeometricBridge, frozen_sample, setup_target
from compare import primary_frozen_metrics
from evaluation_timing import efficiency_metrics, execution_environment, frozen_timing_contexts


RTOL = ATOL = 1e-5
MAX_ODE_STEPS = 1000
MIXTURE_TARGETS = {"4-mode", "gaussian-mixture"}


def load_training_record(args):
    if args.training_record is None:
        return {}, {}, None
    record = json.loads(args.training_record.read_text())
    if "flow" in record:
        expected = {"seed": args.seed, "row": args.condition}
        if args.method != "original" or any(record["identity"].get(key) != value for key, value in expected.items()):
            raise ValueError("The original training record does not match this checkpoint selection.")
        return {**record["flow"], "wall_seconds": record.get("wall_seconds")}, {}, None
    expected = {"case": args.example, "condition": args.condition, "method": args.method, "seed": args.seed}
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError("The training record does not match this checkpoint selection.")
    contexts = record.get("timing_contexts", {}) if record.get("execution", {}).get("timing_valid") is True else {}
    return record["metrics"], contexts, record.get("direct_flow_protocol")


def evaluate_extended(args, target, bridge, field, integrate, initial, key, params, times, checkpoint_digest):
    from frozen_sampling import measure_frozen_sample
    from ode_work import COUNT_METHOD, frozen_ode_work, scalar_ode_metrics

    training, training_contexts, direct_flow_protocol = load_training_record(args)
    result = measure_frozen_sample(args, bridge, field, integrate, initial, key, params,
                                  capture_modes=args.example in MIXTURE_TARGETS, capture_ode=not args.skip_ode_work)
    diagnostics = frozen_diagnostics(
        result["samples"], args.example, centers=target.centers, variances=target.variances, weights=target.weights,
        log_target_density=result["log_target_density"], pre_global_states=result.get("pre_global_states"),
        local_transition_states=result.get("local_transition_states"),
    )
    ode_start = perf_counter()
    if args.skip_ode_work:
        work = {"status": "unavailable", "reason": "ODE replay was disabled for this evaluation."}
    else:
        try:
            work = frozen_ode_work(args, bridge, field, params, times, result["telemetry"])
        except (RuntimeError, TypeError, ValueError, AttributeError) as error:
            work = {"status": "unavailable", "reason": f"Counted replay failed: {type(error).__name__}: {error}"}
    ode_seconds = perf_counter() - ode_start if not args.skip_ode_work else None
    coordinates = diagnostics["coordinates"]
    log_density = diagnostics["observables"]["log_target_density"]
    mode = diagnostics.get("mode", {})
    switching = diagnostics["mode_switching"]
    by_update = switching.get("by_update", {})
    bulk_min = None if coordinates["undefined_counts"]["ess_bulk"] else coordinates["bulk_ess_min"]
    tail_min = None if coordinates["undefined_counts"]["ess_tail"] else coordinates["tail_ess_min"]
    metrics = {name: training[name] for name in ("mmd", "ksd_u", "ksd_v", "mean_log_density", "training_seconds",
                                                  "assignment_seconds", "wall_seconds") if name in training}
    metrics.update(primary_frozen_metrics(diagnostics))
    metrics.update({
        "ess_bulk_min": bulk_min,
        "ess_bulk_median": coordinates["bulk_ess_median"] if bulk_min is not None else None,
        "ess_tail_min": tail_min,
        "ess_log_density": log_density["ess_bulk"],
        "ess_log_density_tail": log_density["ess_tail"],
        "ess_mode_min": mode.get("responsibility_bulk_ess_min"),
        "ess_mode_tail_min": mode.get("responsibility_tail_ess_min"),
        "mode_switching_rate": switching.get("overall_rate"),
        "local_mode_switching_rate": by_update.get("local", {}).get("overall_rate"),
        "global_mode_switching_rate": by_update.get("global", {}).get("overall_rate"),
        "mode_weight_tv": mode.get("weight_total_variation"),
        "global_acceptance": float(result["global_accepted"].mean()),
        "local_acceptance": float(result["local_accepted"].mean()),
    })
    metrics.update(efficiency_metrics(metrics["ess_bulk_min"], metrics["ess_mode_min"], result["timings"],
                                      training.get("training_seconds")))
    metrics.update(scalar_ode_metrics(work))
    solver = {
        "solver": "JAX odeint (Dormand–Prince 5(4))", "jax_version": jax.__version__,
        "rtol": RTOL, "atol": ATOL, "mxstep": MAX_ODE_STEPS, "max_step_size": "unbounded",
        "evaluation_times": times.tolist(),
        "dtype": str(initial.dtype), "trace": "exact", "count_method": COUNT_METHOD,
    }
    protocol = {
        "sampler": "common frozen beta=1, local MALA + global latent random walk v2",
        "chains": args.chains, "draws": args.draws, "burn": args.burn,
        "local_steps": args.production_local_steps, "mala_step": args.mala_step,
        "evaluation_seed": args.seed, "seed_derivation": "PRNGKey(seed), fold_in(21), split(init, sampling)",
        "ess_implementation": diagnostics["ess_estimator"],
        "mode_assignment": "maximum posterior component responsibility" if args.example in MIXTURE_TARGETS else None,
        "mode_ess_observable": "posterior component responsibility" if args.example in MIXTURE_TARGETS else None,
        "ode": solver,
    }
    if any(name in metrics for name in ("mmd", "ksd_u", "ksd_v")):
        protocol["direct_flow"] = direct_flow_protocol or {
            "draws": TARGET_DEFAULTS[args.example][-1], "estimators": "upstream direct-flow RBF MMD and IMQ KSD U/V"
        }
    budget_label = f"frozen-v2 n{args.chains} b{args.burn} d{args.draws} q{args.production_local_steps}"
    condition = f"{args.condition} | {budget_label}" if args.condition else budget_label
    environment = execution_environment(jax.default_backend())
    return {
        "schema_version": 2, "case": args.example, "condition": condition, "training_condition": args.condition,
        "method": args.method, "seed": args.seed, "evaluation_protocol": protocol,
        "execution": {"timing_valid": args.exclusive_timing},
        "timing_contexts": frozen_timing_contexts(protocol, environment, args.exclusive_timing, training_contexts),
        "timings": {**result["timings"], "training_seconds": training.get("training_seconds"),
                    "assignment_included_in_training_seconds": training.get("assignment_seconds"),
                    "ode_replay_seconds_excluded_from_efficiency": ode_seconds},
        "checkpoint": {"file": str(args.params.resolve()), "sha256": checkpoint_digest},
        "training_record": str(args.training_record.resolve()) if args.training_record else None,
        "metrics": metrics, "diagnostics": diagnostics, "ode_work": work,
    }


def write_new_record(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", dir=path.parent, delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.link(staged, path)
    finally:
        staged.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=TARGET_DEFAULTS, required=True)
    parser.add_argument("--method", choices=("original", "iid", "ot"), required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--condition", default="", help="Optional comparison label for the training configuration")
    parser.add_argument("--seed", type=int, required=True, help="Training seed used to reconstruct Fourier features")
    parser.add_argument("--chains", type=int, default=16)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--burn", type=int, default=32)
    parser.add_argument("--production-local-steps", type=int, default=5)
    parser.add_argument("--extended", action="store_true", help="Write version-2 diagnostics and separate timing scopes")
    parser.add_argument("--training-record", type=Path, help="Copy existing direct-flow metrics and training timing")
    parser.add_argument("--exclusive-timing", action="store_true", help="Attest that no other experiment is running")
    parser.add_argument("--skip-ode-work", action="store_true", help="Skip the untimed ODE solver-work replay")
    args = parser.parse_args()
    if min(args.chains, args.draws) < 4 or args.burn < 0 or args.production_local_steps <= 0:
        parser.error("Use at least four chains and draws, nonnegative burn-in, and at least one local move.")
    if args.out.exists():
        parser.error(f"Result already exists at {args.out}")

    jax.config.update("jax_enable_x64", True)
    args.dim, _, width, args.mala_step, _ = TARGET_DEFAULTS[args.example]
    args.particles = args.chains
    args.hutchs = False
    args.sigma = 1e-4
    target = setup_target(args)
    keys = jax.random.split(jax.random.PRNGKey(args.seed), 6)
    fourier_key = keys[4] if args.method == "original" else keys[2]
    initial_key, production_key = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(args.seed), 21))
    initial = target.sample_base(initial_key)
    layer_widths = [width, width]
    field = VectorFieldNet(
        jax.random.normal(fourier_key, (128,)), jax.grad(target.logprob),
        layer_widths, layer_widths, layer_widths, grad_clip=1.0 if args.dim > 128 else None,
    )
    checkpoint = args.params.read_bytes()
    parameters = msgpack_restore(checkpoint)
    times = jnp.linspace(0.0, 1.0, 5 if args.example == "4-mode" else 2)

    def integrate(vector_field, position):
        return odeint(vector_field, position, times, rtol=RTOL, atol=ATOL, mxstep=MAX_ODE_STEPS)

    bridge = GeometricBridge(initial, target)
    if args.extended:
        payload = evaluate_extended(args, target, bridge, field.apply, integrate, initial, production_key, parameters,
                                    times, sha256(checkpoint).hexdigest())
        write_new_record(args.out, payload)
        print(args.out)
        return
    result, sampling_seconds = frozen_sample(args, bridge, field.apply, integrate, initial, production_key, parameters)
    diagnostics = frozen_diagnostics(
        result["samples"], args.example, centers=target.centers,
        variances=getattr(target, "variances", None), weights=target.weights,
    )
    metrics = primary_frozen_metrics(diagnostics)
    minimum_ess = metrics["bulk_ess"]
    metrics["global_acceptance"] = float(np.mean(result["global_acceptance"]))
    metrics["ess_per_sampling_second"] = minimum_ess / sampling_seconds if minimum_ess is not None else None
    payload = {
        "case": args.example,
        "condition": args.condition,
        "method": args.method,
        "seed": args.seed,
        "timing_scope": "common frozen kernel with burn-in",
        "burn": args.burn,
        "local_moves_per_global": args.production_local_steps,
        "sampling_seconds_including_burn": sampling_seconds,
        "local_acceptance": float(np.mean(result["local_acceptance"])),
        "metrics": metrics,
        "diagnostics": diagnostics,
    }
    write_new_record(args.out, payload)
    print(args.out)


if __name__ == "__main__":
    main()
