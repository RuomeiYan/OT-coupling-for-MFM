"""Count Dormand–Prince work in an untimed replay of frozen global proposals."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import custom_derivatives, lax
from jax.experimental import ode
from jax.flatten_util import ravel_pytree


SUPPORTED_JAX = "0.4.38"
COUNT_METHOD = "jax-0.4.38-dopri5-counted-replay-v1"
DIRECTIONS = ("forward", "inverse")
SCALAR_FIELDS = ("ode_steps_mean", "ode_steps_median", "ode_steps_total", "nfe_mean", "nfe_median", "nfe_total")


# The state updates and interpolation below follow jax.experimental.ode._odeint
# from JAX 0.4.38 (Copyright 2018 The JAX Authors, Apache License 2.0).
# Only the accepted-attempt counter and interval completion flag are extra.
@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4))
def _counted_wrapper(converted, rtol, atol, mxstep, hmax, initial, times, *constants):
    y0, unravel = ravel_pytree(initial)
    vector_field = ode.ravel_first_arg(converted, unravel)

    def rhs(y, t):
        return vector_field(y, t, *constants)

    def advance_to(carry, target):
        def should_attempt(state):
            attempts, _, _, t, dt, _, _, _ = state
            return (t < target) & (attempts < mxstep) & (dt > 0)

        def attempt_step(state):
            attempts, y, f, t, dt, last_t, coefficients, accepted_count = state
            next_y, next_f, error, stages = ode.runge_kutta_step(rhs, y, f, t, dt)
            next_t = t + dt
            error_ratio = ode.mean_error_ratio(error, rtol, atol, y, next_y)
            next_coefficients = ode.interp_fit_dopri(y, next_y, stages, dt)
            dt = jnp.clip(ode.optimal_step_size(dt, error_ratio), min=0.0, max=hmax)
            accept = error_ratio <= 1.0
            new = [next_y, next_f, next_t, dt, t, next_coefficients]
            old = [y, f, t, dt, last_t, coefficients]
            numerical = [jnp.where(accept, a, b) for a, b in zip(new, old, strict=True)]
            return [attempts + 1, *numerical, accepted_count + accept.astype(jnp.int32)]

        attempts, *remainder = lax.while_loop(should_attempt, attempt_step, [0, *carry, jnp.int32(0)])
        next_carry, accepted = remainder[:-1], remainder[-1]
        _, _, t, _, last_t, coefficients = next_carry
        relative_time = ((target - last_t) / (t - last_t)).astype(coefficients.dtype)
        y_target = jnp.polyval(coefficients, relative_time)
        return next_carry, (y_target, attempts, accepted, t >= target)

    f0 = rhs(y0, times[0])
    dt = jnp.clip(ode.initial_step_size(rhs, times[0], y0, 4, rtol, atol, f0), min=0.0, max=hmax)
    start = [y0, f0, times[0], dt, times[0], jnp.array([y0] * 5)]
    _, (trajectory, attempts, accepted, completed) = lax.scan(advance_to, start, times[1:])
    total_attempts, total_accepted = attempts.sum(), accepted.sum()
    # The pinned JAX implementation calls the RHS once for f0, once for
    # the initial step-size estimate, and exactly six times per attempt.
    # Rejected steps still evaluate all six stages. Interpolation calls no RHS.
    counts = jnp.stack([total_accepted, total_attempts - total_accepted,
                        2 + 6 * total_attempts, jnp.all(completed).astype(jnp.int32)])
    return jax.vmap(unravel)(jnp.concatenate((y0[None], trajectory))), counts


def counted_odeint(rhs, initial, times, *, rtol=1e-5, atol=1e-5, mxstep=1000):
    if jax.__version__ != SUPPORTED_JAX:
        raise RuntimeError(f"Counted solver requires JAX {SUPPORTED_JAX}")
    converted, constants = custom_derivatives.closure_convert(rhs, initial, times[0])
    return _counted_wrapper(converted, rtol, atol, mxstep, jnp.inf, initial, times, *constants)


def summarize_solves(rows):
    if not rows:
        return {"status": "no_solves", "solves": 0}
    accepted, rejected, nfe, completed = np.asarray(rows, dtype=np.int64).T
    attempted = accepted + rejected
    summary = {"status": "available" if completed.all() else "incomplete_integration",
               "solves": len(rows), "completed_solves": int(completed.sum())}
    for name, values in (("steps", attempted), ("accepted_steps", accepted), ("rejected_steps", rejected), ("nfe", nfe)):
        summary[f"{name}_mean"] = float(values.mean())
        summary[f"{name}_median"] = float(np.median(values))
        summary[f"{name}_total"] = int(values.sum())
    return summary


def frozen_ode_work(args, bridge, field, params, times, telemetry):
    """Replay the released global kernel with the original states and keys."""
    if jax.__version__ != SUPPORTED_JAX:
        return {"status": "unavailable", "reason": f"Counter implementation is validated for JAX {SUPPORTED_JAX}."}
    from exe_flow_matching import create_train_data_gn
    from ot_mfm.run import upstream_options

    rows = {direction: [] for direction in DIRECTIONS}

    def integrate(rhs, initial):
        name = rhs.__qualname__
        direction = "inverse" if ".inverse_and_logdet." in name else "forward"
        solution, counts = counted_odeint(rhs, initial, times)
        jax.debug.callback(lambda work: rows[direction].append(tuple(map(int, work))), counts)
        return solution

    local_steps = args.production_local_steps
    options = upstream_options(args, local_steps)
    options.hutchs = False
    move, _, _ = create_train_data_gn(bridge, field, integrate, options)

    @jax.jit
    def global_move(key, state, parameters):
        _, info = move(key, state, local_steps + 1, parameters, 1.0)
        return info.proposed_position, info.is_accepted

    phases = {}
    all_rows = {direction: [] for direction in DIRECTIONS}
    for phase, proposals in telemetry.items():
        for values in rows.values():
            values.clear()
        expected_solves = 0
        mismatched_proposals = mismatched_decisions = 0
        largest_difference = 0.0
        for proposal in proposals:
            positions, accepted = jax.block_until_ready(global_move(proposal.key, proposal.pre_state, params))
            expected_solves += len(proposal.accepted)
            positions, observed = np.asarray(positions), np.asarray(proposal.proposed_positions)
            mismatched_proposals += int(np.count_nonzero(~np.isclose(positions, observed, rtol=1e-10, atol=1e-11).all(axis=-1)))
            mismatched_decisions += int(np.count_nonzero(np.asarray(accepted) != np.asarray(proposal.accepted)))
            largest_difference = max(largest_difference, float(np.max(np.abs(positions - observed))))
        jax.effects_barrier()
        observed_solves = {direction: len(values) for direction, values in rows.items()}
        if mismatched_proposals or mismatched_decisions or any(count != expected_solves for count in observed_solves.values()):
            return {"status": "unavailable", "reason": f"Replay validation failed in {phase}.",
                    "validation": {"mismatched_proposals": mismatched_proposals, "mismatched_decisions": mismatched_decisions,
                                   "max_absolute_position_difference": largest_difference if np.isfinite(largest_difference) else None,
                                   "expected_solves_per_direction": expected_solves, "observed_solves": observed_solves}}
        for direction, values in rows.items():
            all_rows[direction].extend(values)
        phases[phase] = {direction: summarize_solves(values) for direction, values in rows.items()}

    aggregate = summarize_solves([work for values in all_rows.values() for work in values])
    return {
        "status": aggregate["status"],
        "count_method": COUNT_METHOD,
        "scope": "all frozen global proposals in burn-in and retained sampling",
        "augmentation": "position and log-Jacobian in both directions",
        "position_only_solves": {"status": "not_applicable"},
        "replay_validation": "all proposed positions and accept/reject decisions matched the timed sampler",
        "aggregate": aggregate,
        "directions": {direction: summarize_solves(values) for direction, values in all_rows.items()},
        "phases": phases,
    }


def scalar_ode_metrics(work):
    metrics = dict.fromkeys(SCALAR_FIELDS)
    if work["status"] == "available":
        aggregate = work["aggregate"]
        for name in SCALAR_FIELDS:
            metrics[name] = aggregate[name.removeprefix("ode_")]
    return metrics
