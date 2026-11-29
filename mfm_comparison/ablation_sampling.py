"""Generate nested frozen-flow draw windows for sampling-budget ablation."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import msgpack_restore
from jax.experimental.ode import odeint

from frozen_metrics import ATOL, MAX_ODE_STEPS, MIXTURE_TARGETS, RTOL

from bblackjax.mcmc.mala import MALAState
from exe_flow_matching import VectorFieldNet, create_train_data_gn
from ot_mfm.run import TARGET_DEFAULTS, GeometricBridge, setup_target, upstream_options


DEFAULT_BUDGETS = ((64, 256), (256, 1024), (500, 2000), (1000, 5000))
TRACE_FIELDS = ("samples", "log_target_density", "local_accepted", "global_accepted", "elapsed_cycle_seconds")
SEED_DERIVATION = "PRNGKey(seed), fold_in(21), split(init, sampling)"


@dataclass(frozen=True)
class BudgetSample:
    burn: int
    draws: int
    samples: np.ndarray
    log_target_density: np.ndarray
    local_accepted: np.ndarray
    global_accepted: np.ndarray
    burn_in_seconds: float
    retained_sampling_seconds: float
    cumulative_cycle_seconds: float
    setup_seconds: float
    compile_and_warmup_seconds: float
    checkpoint_sha256: str
    target: SimpleNamespace
    evaluation_protocol: dict
    resumed: bool


def _prepare(args):
    options = SimpleNamespace(**vars(args))
    options.dim, _, width, options.mala_step, _ = TARGET_DEFAULTS[args.example]
    options.particles = args.chains
    options.hutchs = False
    options.sigma = 1e-4
    target = setup_target(options)
    root_key = jax.random.PRNGKey(args.seed)
    keys = jax.random.split(root_key, 6)
    fourier_key = keys[4] if args.method == "original" else keys[2]
    initial_key, sample_key = jax.random.split(jax.random.fold_in(root_key, 21))
    initial = target.sample_base(initial_key)
    layer_widths = [width, width]
    field = VectorFieldNet(jax.random.normal(fourier_key, (128,)), jax.grad(target.logprob),
                           layer_widths, layer_widths, layer_widths, grad_clip=None)
    checkpoint = Path(args.params).read_bytes()
    parameters = msgpack_restore(checkpoint)
    times = jnp.linspace(0.0, 1.0, 5 if args.example == "4-mode" else 2)

    def integrate(vector_field, position):
        return odeint(vector_field, position, times, rtol=RTOL, atol=ATOL, mxstep=MAX_ODE_STEPS)

    return SimpleNamespace(options=options, target=target, initial=initial, sample_key=sample_key,
                           field=field.apply, parameters=parameters, integrate=integrate, times=times,
                           checkpoint_sha256=sha256(checkpoint).hexdigest())


def _compile_cycle(flow):
    setup_start = perf_counter()
    local_steps = flow.options.production_local_steps
    options = upstream_options(flow.options, local_steps)
    bridge = GeometricBridge(flow.initial, flow.target)
    move, initialize, _ = create_train_data_gn(bridge, flow.field, flow.integrate, options)

    @jax.jit
    def cycle(key, state, parameters):
        keys = jax.random.split(key, local_steps + 1)

        def local_move(index, carry):
            local_state, accepted, masks = carry
            local_state, info = move(keys[index], local_state, index + 1, parameters, 1.0)
            masks = masks.at[index].set(info.is_accepted)
            return local_state, accepted + info.is_accepted.mean(), masks

        local_masks = jnp.empty((local_steps, state.position.shape[0]), dtype=bool)
        state, local_rate, local_masks = jax.lax.fori_loop(
            0, local_steps, local_move, (state, jnp.float32(0.0), local_masks)
        )
        state, info = move(keys[-1], state, local_steps + 1, parameters, 1.0)
        finite = jnp.isfinite(state.position).all() & jnp.isfinite(info.proposed_position).all()
        return state, local_rate / local_steps, local_masks, info.is_accepted.mean(), info.is_accepted, finite

    chain = jax.block_until_ready(initialize(flow.initial, 1.0))
    setup_seconds = perf_counter() - setup_start
    compile_start = perf_counter()
    _, first_key = jax.random.split(flow.sample_key)
    compiled = cycle.lower(first_key, chain, flow.parameters).compile()
    jax.block_until_ready(compiled(first_key, chain, flow.parameters))
    return compiled, chain, setup_seconds, perf_counter() - compile_start


def _save_resume(path, identity, trace, completed, key, chain, setup_seconds, compile_seconds):
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"identity": identity, "setup_seconds": setup_seconds, "compile_and_warmup_seconds": compile_seconds}
    prefix = {name: trace[name][:completed + (name == "elapsed_cycle_seconds")] for name in TRACE_FIELDS}
    stream = NamedTemporaryFile(mode="wb", dir=path.parent, delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            np.savez(stream, metadata=json.dumps(metadata), cycle_key=np.asarray(key),
                     position_gradient=np.asarray(chain.logdensity_grad), **prefix)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _load_resume(path, identity, trace):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(saved["metadata"].item())
        if metadata["identity"] != identity:
            raise ValueError(f"Budget ablation resume file has a different run identity: {path}")
        completed = len(saved["samples"])
        if not 0 < completed <= len(trace["samples"]):
            raise ValueError(f"Invalid completed cycle count in {path}")
        for name in TRACE_FIELDS:
            values = saved[name]
            expected = trace[name][:completed + (name == "elapsed_cycle_seconds")]
            if values.shape != expected.shape or values.dtype != expected.dtype:
                raise ValueError(f"Invalid resume data for {name} in {path}")
            expected[:] = values
        key, gradient = saved["cycle_key"], saved["position_gradient"]
        if (key.shape != (2,) or key.dtype != np.uint32 or gradient.shape != trace["samples"].shape[1:]
                or gradient.dtype != trace["samples"].dtype or not np.isfinite(gradient).all()):
            raise ValueError(f"Invalid final chain state in {path}")
        elapsed = trace["elapsed_cycle_seconds"][:completed + 1]
        if elapsed[0] != 0 or not np.isfinite(elapsed).all() or np.any(np.diff(elapsed) < 0):
            raise ValueError(f"Invalid cumulative cycle timings in {path}")
        chain = MALAState(jnp.asarray(trace["samples"][completed - 1]),
                          jnp.asarray(trace["log_target_density"][completed - 1]), jnp.asarray(gradient))
        return completed, jnp.asarray(key), chain, metadata["setup_seconds"], metadata["compile_and_warmup_seconds"]


def iter_budget_samples(args, budgets=DEFAULT_BUDGETS, *, resume_path=None, checkpoint_interval=250,
                        on_progress=None, should_pause=None):
    """Yield windows from one synchronized trajectory, ordered by their final cycle.

    args supplies example, method, params, seed, chains, and production_local_steps.
    After a checkpoint or budget boundary on_progress receives (completed, maximum).
    should_pause is checked at the same safe boundaries. A resume file retains the
    completed prefix and next cycle key and always re-yields any reached windows.
    Cycle timing excludes intermediate diagnostics, checkpoint IO, and resume
    compilation. Resumed timings should be treated as unverified.
    """
    budgets = tuple(sorted(budgets, key=sum))
    if (not budgets or len(set(budgets)) != len(budgets)
            or any(burn < 0 or draws < 4 for burn, draws in budgets)):
        raise ValueError("Require unique budgets with nonnegative burn and at least four retained draws.")
    if (args.example not in MIXTURE_TARGETS or args.method not in ("original", "iid", "ot")
            or not 0 <= args.seed < 2**32 or args.chains < 4 or args.production_local_steps < 1
            or checkpoint_interval < 1):
        raise ValueError("Invalid Gaussian frozen experiment, MCMC, or checkpoint interval settings.")
    jax.config.update("jax_enable_x64", True)
    flow = _prepare(args)
    common_protocol = {
        "sampler": "common frozen beta=1, local MALA + global latent random walk v2",
        "chains": args.chains, "local_steps": args.production_local_steps, "mala_step": flow.options.mala_step,
        "evaluation_seed": args.seed, "seed_derivation": SEED_DERIVATION,
        "ess_implementation": "rank_normalized_split_geyer",
        "mode_assignment": "maximum posterior component responsibility",
        "mode_ess_observable": "posterior component responsibility",
        "ode": {"solver": "JAX odeint (Dormand–Prince 5(4))", "jax_version": jax.__version__,
                "rtol": RTOL, "atol": ATOL, "mxstep": MAX_ODE_STEPS, "max_step_size": "unbounded",
                "evaluation_times": flow.times.tolist(), "dtype": str(flow.initial.dtype),
                "trace": "exact", "count_method": None},
    }
    identity = {"schema_version": 1, "example": args.example, "method": args.method,
                "checkpoint_sha256": flow.checkpoint_sha256, "budgets": [list(pair) for pair in budgets],
                "protocol": common_protocol, "backend": jax.default_backend()}
    maximum = sum(budgets[-1])
    trace = {
        "samples": np.empty((maximum, *flow.initial.shape), dtype=flow.initial.dtype),
        "log_target_density": np.empty((maximum, args.chains), dtype=flow.initial.dtype),
        "local_accepted": np.empty((maximum, args.production_local_steps, args.chains), dtype=bool),
        "global_accepted": np.empty((maximum, args.chains), dtype=bool),
        "elapsed_cycle_seconds": np.empty(maximum + 1, dtype=float),
    }
    trace["elapsed_cycle_seconds"][0] = 0.0
    resume_path = Path(resume_path) if resume_path is not None else None
    resumed = resume_path is not None and resume_path.exists()
    if resumed:
        completed, key, chain, setup_seconds, compile_seconds = _load_resume(resume_path, identity, trace)
    else:
        completed, key = 0, flow.sample_key
    elapsed = trace["elapsed_cycle_seconds"]

    def make_sample(burn, draws):
        stop = burn + draws
        return BudgetSample(
            burn=burn, draws=draws,
            samples=trace["samples"][burn:stop].copy(),
            log_target_density=trace["log_target_density"][burn:stop].copy(),
            local_accepted=trace["local_accepted"][burn:stop].copy(),
            global_accepted=trace["global_accepted"][burn:stop].copy(),
            burn_in_seconds=float(elapsed[burn]),
            retained_sampling_seconds=float(elapsed[stop] - elapsed[burn]),
            cumulative_cycle_seconds=float(elapsed[stop]),
            setup_seconds=setup_seconds, compile_and_warmup_seconds=compile_seconds,
            checkpoint_sha256=flow.checkpoint_sha256, target=flow.target,
            evaluation_protocol={**common_protocol, "burn": burn, "draws": draws}, resumed=resumed,
        )

    for burn, draws in budgets:
        if burn + draws <= completed:
            yield make_sample(burn, draws)
    if completed and on_progress is not None:
        on_progress(completed, maximum)
    if completed == maximum or (should_pause is not None and should_pause()):
        return

    compiled, initial_chain, current_setup_seconds, current_compile_seconds = _compile_cycle(flow)
    if not resumed:
        chain, setup_seconds, compile_seconds = initial_chain, current_setup_seconds, current_compile_seconds
    budgets_by_stop = {}
    for burn, draws in budgets:
        budgets_by_stop.setdefault(burn + draws, []).append((burn, draws))

    previous_seconds = elapsed[completed]
    started = perf_counter()
    for cycle_number in range(completed + 1, maximum + 1):
        key, cycle_key = jax.random.split(key)
        chain, _, local, _, global_, finite = jax.block_until_ready(compiled(cycle_key, chain, flow.parameters))
        if not bool(finite):
            raise RuntimeError(f"Non-finite output in frozen ablation cycle {cycle_number}")
        draw_number = cycle_number - 1
        trace["samples"][draw_number] = np.asarray(chain.position)
        trace["log_target_density"][draw_number] = np.asarray(chain.logdensity)
        trace["local_accepted"][draw_number] = np.asarray(local)
        trace["global_accepted"][draw_number] = np.asarray(global_)
        elapsed[cycle_number] = previous_seconds + (perf_counter() - started)
        windows = budgets_by_stop.get(cycle_number, ())
        if cycle_number % checkpoint_interval == 0 or windows:
            if resume_path is not None:
                _save_resume(resume_path, identity, trace, cycle_number, key, chain, setup_seconds, compile_seconds)
            if on_progress is not None:
                on_progress(cycle_number, maximum)
            for burn, draws in windows:
                yield make_sample(burn, draws)
            if should_pause is not None and should_pause():
                return
            previous_seconds = elapsed[cycle_number]
            started = perf_counter()
