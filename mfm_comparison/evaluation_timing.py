"""Timing scopes and environment provenance for checkpoint evaluation."""

from hashlib import sha256
from importlib.metadata import version
import os
import platform


FROZEN_PHASES = {
    "setup_seconds": "frozen state and kernel setup",
    "compile_and_warmup_seconds": "frozen JIT compilation and disposable warm-up",
    "burn_in_seconds": "frozen compiled burn-in cycles",
    "retained_sampling_seconds": "frozen compiled retained cycles",
}


def execution_environment(backend):
    """Identify this host without writing its name into result records."""
    return {
        "host_id": sha256(platform.node().encode()).hexdigest(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "backend": backend,
        "package_versions": {name: version(name) for name in ("jax", "jaxlib", "numpy", "scipy")},
        "thread_settings": {name: os.environ.get(name) for name in (
            "JAX_PLATFORMS", "XLA_FLAGS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"
        )},
    }


def per_second(ess, seconds):
    return ess / seconds if ess is not None and seconds is not None and seconds > 0 else None


def efficiency_metrics(coordinate_ess, mode_ess, timings, training_seconds):
    retained_seconds = timings["retained_sampling_seconds"]
    # Assignment is already part of training_seconds. The replay for solver
    # counts and all post-sampling diagnostics are outside these four phases.
    total = None if training_seconds is None else training_seconds + sum(timings[key] for key in FROZEN_PHASES)
    return {
        "ess_per_sampling_second": per_second(coordinate_ess, retained_seconds),
        "ess_per_total_second": per_second(coordinate_ess, total),
        "mode_ess_per_sampling_second": per_second(mode_ess, retained_seconds),
        "mode_ess_per_total_second": per_second(mode_ess, total),
        "frozen_sampling_seconds": retained_seconds,
        "frozen_burnin_seconds": timings["burn_in_seconds"],
        "frozen_setup_seconds": timings["setup_seconds"],
        "frozen_compile_seconds": timings["compile_and_warmup_seconds"],
        "end_to_end_seconds": total,
    }


def frozen_timing_contexts(protocol, environment, exclusive, training_contexts):
    budget = {key: protocol[key] for key in ("sampler", "chains", "draws", "burn", "local_steps", "ode")}
    scopes = {
        "frozen_sampling_seconds": FROZEN_PHASES["retained_sampling_seconds"],
        "frozen_burnin_seconds": FROZEN_PHASES["burn_in_seconds"],
        "frozen_compile_seconds": FROZEN_PHASES["compile_and_warmup_seconds"],
        "frozen_setup_seconds": FROZEN_PHASES["setup_seconds"],
        "ess_per_sampling_second": FROZEN_PHASES["retained_sampling_seconds"],
        "mode_ess_per_sampling_second": FROZEN_PHASES["retained_sampling_seconds"],
    }
    contexts = {metric: {"scope": scope, "budget": budget, "environment": environment, "exclusive": exclusive}
                for metric, scope in scopes.items()}
    training = training_contexts.get("training_seconds")
    for metric in ("ess_per_total_second", "mode_ess_per_total_second", "end_to_end_seconds"):
        if training is not None:
            contexts[metric] = {
                "scope": f"{training['scope']} + frozen setup, JIT/warm-up, burn-in and retained cycles",
                "budget": {"training": training["budget"], "frozen": budget},
                "environment": {"training": training["environment"], "frozen": environment},
                "exclusive": exclusive and training["exclusive"],
            }
    return {**training_contexts, **contexts}
