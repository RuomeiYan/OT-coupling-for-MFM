"""Observe and time the existing exact-trace frozen MCMC transition."""

from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from bblackjax.mcmc.mala import MALAState
from exe_flow_matching import create_train_data_gn
from ot_mfm.run import upstream_options


class GlobalProposal(NamedTuple):
    """Inputs and observed outputs of a batched global update for untimed replay."""

    key: jax.Array
    pre_state: MALAState
    proposed_positions: jax.Array
    accepted: jax.Array


def measure_frozen_sample(
    args, bridge, field, integrate, initial, sample_key, params, *, capture_modes=False, capture_ode=False
):
    """Run the legacy frozen chain with retained draws and separate timing scopes.

    The setup phase builds and initializes the kernel. A compiled cycle is
    warmed up on the original state and a copy of the first cycle key. The
    timed trajectory restarts at the original state and key. Both timed phases
    include key generation, synchronization, finite checks and host recording
    of any retained data. Post-sampling diagnostic calculations happen outside
    this function. The optional ODE replay data collect key and state outputs
    without any solver callbacks in the timed path.
    """
    if args.burn < 0 or args.draws < 1 or args.production_local_steps < 1:
        raise ValueError("Require positive retained draws and local steps and nonnegative burn-in")

    setup_start = perf_counter()
    local_steps = args.production_local_steps
    options = upstream_options(args, local_steps)
    options.hutchs = False
    move, initialize, _ = create_train_data_gn(bridge, field, integrate, options)

    @jax.jit
    def cycle(key, state, parameters):
        keys = jax.random.split(key, local_steps + 1)

        def local_move(index, carry):
            local_state, accepted, masks, positions = carry
            local_state, info = move(keys[index], local_state, index + 1, parameters, 1.0)
            if capture_modes:
                positions = positions.at[index + 1].set(local_state.position)
            masks = masks.at[index].set(info.is_accepted)
            return local_state, accepted + info.is_accepted.mean(), masks, positions

        local_positions = None
        if capture_modes:
            shape = (local_steps + 1, *state.position.shape)
            local_positions = jnp.empty(shape, state.position.dtype).at[0].set(state.position)
        local_masks = jnp.empty((local_steps, state.position.shape[0]), dtype=bool)
        carry = (state, jnp.float32(0.0), local_masks, local_positions)
        state, local_rate, local_masks, local_positions = jax.lax.fori_loop(0, local_steps, local_move, carry)
        pre_global = state
        state, info = move(keys[-1], state, local_steps + 1, parameters, 1.0)
        finite = jnp.isfinite(state.position).all() & jnp.isfinite(info.proposed_position).all()
        proposal = GlobalProposal(keys[-1], pre_global, info.proposed_position, info.is_accepted) if capture_ode else None
        return (state, local_rate / local_steps, local_masks, info.is_accepted.mean(),
                info.is_accepted, local_positions, finite, proposal)

    chain = jax.block_until_ready(initialize(initial, 1.0))
    setup_seconds = perf_counter() - setup_start
    compile_start = perf_counter()
    _, first_cycle_key = jax.random.split(sample_key)
    compiled_cycle = cycle.lower(first_cycle_key, chain, params).compile()
    jax.block_until_ready(compiled_cycle(first_cycle_key, chain, params))
    compile_and_warmup_seconds = perf_counter() - compile_start

    def run_phase(chain, key, count, first_index, retain):
        recorded = []
        proposals = []
        if count == 0:
            return chain, key, recorded, proposals, 0.0
        start = perf_counter()
        for index in range(first_index, first_index + count):
            key, cycle_key = jax.random.split(key)
            result = jax.block_until_ready(compiled_cycle(cycle_key, chain, params))
            chain, local_rate, local_mask, global_rate, global_mask, local_positions, finite, proposal = result
            if not bool(finite):
                raise RuntimeError(f"Non-finite output in frozen cycle {index + 1}")
            if capture_ode:
                proposals.append(proposal)
            if retain:
                record = [chain.position, chain.logdensity, local_rate, local_mask, global_rate, global_mask]
                if capture_modes:
                    record.append(local_positions)
                recorded.append(tuple(np.asarray(value) for value in record))
        return chain, key, recorded, proposals, perf_counter() - start

    chain, sample_key, _, burn_proposals, burn_in_seconds = run_phase(chain, sample_key, args.burn, 0, False)
    _, _, recorded, retained_proposals, retained_sampling_seconds = run_phase(
        chain, sample_key, args.draws, args.burn, True
    )
    keys = ["samples", "log_target_density", "local_acceptance", "local_accepted", "global_acceptance", "global_accepted"]
    if capture_modes:
        keys.append("local_transition_states")
    result = {name: np.stack(values) for name, values in zip(keys, zip(*recorded), strict=True)}
    if capture_modes:
        result["pre_global_states"] = result["local_transition_states"][:, -1]
    if capture_ode:
        result["telemetry"] = {"burn_in": tuple(burn_proposals), "retained": tuple(retained_proposals)}
    result["timings"] = {
        "setup_seconds": setup_seconds,
        "compile_and_warmup_seconds": compile_and_warmup_seconds,
        "burn_in_seconds": burn_in_seconds,
        "retained_sampling_seconds": retained_sampling_seconds,
    }
    return result
