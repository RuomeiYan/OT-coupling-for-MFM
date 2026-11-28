"""Run exact minibatch OT-MFM and its independent-pairing control."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import to_bytes
from jax.experimental.ode import odeint
from jax.scipy.special import logsumexp
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from distributions import GaussianMixture, LogGaussianCoxPines, PhiFour
from exe_flow_matching import (
    VectorFieldNet,
    create_learning_rate_fn,
    create_train_data_gn,
    create_train_state,
)


CENTERS = 8.0 * np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
TARGET_DEFAULTS = {
    "4-mode": (2, 128, 128, 0.2, 12800),
    "gaussian-mixture": (2, 128, 128, 0.2, 12800),
    "phi-four": (64, 1024, 256, 0.0001, 1024),
    "pines": (1600, 128, 1024, 0.01, 128),
}


def setup_target(args):
    sample_truth = None
    centers = variances = mode_weights = None
    base_scale = 16.0 if args.example == "4-mode" else 1.0
    target = None
    if args.example == "phi-four":
        target = PhiFour(args.dim)
        logprob = target.logprob
    elif args.example == "pines":
        target = LogGaussianCoxPines(args.dim, file_path=Path(__file__).resolve().parents[1] / "finpines.csv")
        logprob = target.logprob
    else:
        if args.example == "4-mode":
            centers, variances, mode_weights = jnp.asarray(CENTERS), jnp.ones((4, 2)), jnp.full(4, 0.25)
        else:
            mode_key, variance_key, weight_key = jax.random.split(jax.random.PRNGKey(0), 3)
            centers = jax.random.uniform(mode_key, (16, 2), minval=-12.8, maxval=12.8)
            variances = jnp.exp(0.5 * jax.random.normal(variance_key, (16, 2)))
            mode_weights = jax.random.dirichlet(weight_key, 4.0 * jnp.ones(16))
        target = GaussianMixture(centers, variances, mode_weights)
        sample_truth = target.sample
        # Log-space mixture evaluation stays finite in the tails of the wide base.
        def logprob(x):
            component_logs = -0.5 * (((x - centers) ** 2 / variances) + jnp.log(2 * jnp.pi * variances)).sum(axis=1)
            return logsumexp(jnp.log(mode_weights) + component_logs)

    if args.example == "pines":
        def sample_base(key):
            target.initialize_model(key, args.particles)
            return target.init_params

        base_logprob = target.logprior
        log_ratio = target.loglik
        base_name = "Cox Gaussian-process prior"
    else:
        def sample_base(key):
            return base_scale * jax.random.normal(key, (args.particles, args.dim))

        def base_logprob(x):
            return -0.5 * jnp.sum((x / base_scale) ** 2)

        def log_ratio(x):
            return logprob(x) - base_logprob(x)

        base_name = f"isotropic Gaussian (scale {base_scale:g})"

    return SimpleNamespace(logprob=logprob, logprior=base_logprob, sample_base=sample_base,
                           log_ratio=log_ratio, sample_truth=sample_truth, centers=centers,
                           variances=variances, weights=mode_weights, base_name=base_name)


class GeometricBridge:
    """Supply the upstream kernels with log pi_beta = logprior + beta * loglik."""

    def __init__(self, positions, target):
        self.init_params = positions
        self.logprior = target.logprior
        self.loglik = target.log_ratio


def pair_endpoints(reference, particles, pairing):
    if pairing == "independent":
        return particles
    if pairing != "ot":
        raise ValueError(f"Unknown endpoint pairing {pairing!r}")
    if reference.shape != particles.shape or reference.ndim != 2:
        raise ValueError("Endpoint arrays must have the same (particle, dimension) shape")
    costs = cdist(np.asarray(reference), np.asarray(particles), metric="sqeuclidean")
    _, columns = linear_sum_assignment(costs)
    return particles[columns]


def cfm_data(reference, particles, times, sigma):
    a = 1.0 - sigma
    t = times[:, None]
    return (1.0 - a * t) * reference + t * particles, particles - a * reference


def relative_ess(beta, previous_beta, log_ratios):
    weights = (beta - previous_beta) * log_ratios
    return jnp.exp(2 * logsumexp(weights) - logsumexp(2 * weights)) / len(log_ratios)


@jax.jit
def next_temperature(previous_beta, log_ratios, threshold):
    def bisect(_, interval):
        lower, upper = interval
        midpoint = (lower + upper) / 2.0
        acceptable = relative_ess(midpoint, previous_beta, log_ratios) >= threshold
        return jnp.where(acceptable, midpoint, lower), jnp.where(acceptable, upper, midpoint)

    def find_intermediate(_):
        return jax.lax.fori_loop(0, 40, bisect, (previous_beta, 1.0))[0]

    return jax.lax.cond(
        relative_ess(1.0, previous_beta, log_ratios) >= threshold,
        lambda _: 1.0,
        find_intermediate,
        operand=None,
    )


def upstream_options(args, local_steps):
    return SimpleNamespace(
        dim=args.dim,
        ref_dist="stdgauss",
        sigma=args.sigma,
        cond_flow=False,
        ot_cond_flow=False,
        num_importance_samples=0,
        mcmc_per_flow_steps=local_steps,
        step_size=args.mala_step,
        hutchs=args.hutchs,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        weight_decay=1e-4,
        gradient_clip=1.0,
    )


def rbf_sum(left, right):
    return sum(
        float(np.exp(-0.5 * cdist(left[start:start + 128], right, metric="sqeuclidean")).sum())
        for start in range(0, len(left), 128)
    )


def kernel_metrics(samples, scores, truth=None):
    """Compute upstream IMQ KSD and RBF MMD with bounded pairwise memory."""
    n, dim = samples.shape
    if n < 2:
        raise ValueError("Kernel metrics require at least two samples")
    score_x = np.einsum("ij,ij->i", samples, scores)
    stein_sum = 0.0
    for start in range(0, n, 128):
        end = start + 128
        squared_dist = cdist(samples[start:end], samples, metric="sqeuclidean")
        one_plus_dist = 1.0 + squared_dist
        diff_dot = (score_x[start:end, None] + score_x[None, :]
                    - scores[start:end] @ samples.T - samples[start:end] @ scores.T)
        score_dot = scores[start:end] @ scores.T
        kernel = (-3.0 * squared_dist / one_plus_dist ** 2.5
                  + (dim + diff_dot) / one_plus_dist ** 1.5
                  + score_dot / np.sqrt(one_plus_dist))
        stein_sum += float(kernel.sum())
    diagonal = n * dim + np.square(scores).sum()
    mmd = None
    if truth is not None:
        mmd = ((rbf_sum(samples, samples) + rbf_sum(truth, truth) - 2 * n) / (n * (n - 1))
               - 2 * rbf_sum(samples, truth) / n**2)
    return {"ksd_u": float((stein_sum - diagonal) / (n * (n - 1))),
            "ksd_v": stein_sum / n**2, "mmd": mmd}


def evaluate_flow(args, target, transform, params, key):
    source_key, truth_key, probe_key = jax.random.split(key, 3)
    reference = jax.random.normal(source_key, (args.eval_samples, args.dim))
    transform_batch = jax.jit(jax.vmap(transform, in_axes=(None, 0, None)))
    score_batch = jax.jit(jax.vmap(jax.value_and_grad(target.logprob)))
    samples, scores, values = [], [], []
    for start in range(0, args.eval_samples, 128):
        moved, _ = transform_batch(probe_key, reference[start:start + 128], params)
        log_prob, score = score_batch(moved)
        samples.append(np.asarray(moved))
        scores.append(np.asarray(score))
        values.append(np.asarray(log_prob))
    samples, scores, values = map(np.concatenate, (samples, scores, values))
    if not all(np.isfinite(value).all() for value in (samples, scores, values)):
        raise RuntimeError("Non-finite direct-flow evaluation")
    truth = None if target.sample_truth is None else np.asarray(target.sample_truth(truth_key, args.eval_samples))
    metrics = kernel_metrics(samples, scores, truth)
    metrics["mean_log_density"] = float(values.mean())
    return samples, metrics


def run_arm(args, pairing, output, bank, target, target_setup_seconds):
    setup_start = perf_counter()
    root_key = jax.random.PRNGKey(args.seed)
    initial_key, network_key, fourier_key, train_key, sample_key, eval_key = jax.random.split(root_key, 6)
    initial = target.sample_base(initial_key)
    bridge = GeometricBridge(initial, target)
    widths = [args.width, args.width]
    model = VectorFieldNet(
        jax.random.normal(fourier_key, (args.fourier,)), jax.grad(target.logprob), widths, widths, widths,
        grad_clip=1.0 if args.dim > 128 else None,
    )
    parameters = model.init(network_key, initial[0], 0.0)
    options = upstream_options(args, args.k_q)
    schedule = create_learning_rate_fn(args.train_steps, 0, args.learning_rate)
    train_state = create_train_state(model.apply, parameters, schedule, options)

    def integrate(field, state):
        times = jnp.linspace(0.0, 1.0, 5 if args.example == "4-mode" else 2)
        return odeint(field, state, times, rtol=args.rtol, atol=args.atol, mxstep=1000)

    step_chains, initialize_chains, transform = create_train_data_gn(bridge, model.apply, integrate, options)
    step_chains = jax.jit(step_chains)
    initialize_chains = jax.jit(initialize_chains)
    log_ratios = jax.jit(jax.vmap(bridge.loglik))

    def loss_fn(params, reference, endpoints, times):
        x, velocity = cfm_data(reference, endpoints, times, args.sigma)
        prediction = jax.vmap(model.apply, in_axes=(None, 0, 0))(params, x, times)
        return jnp.square(prediction - velocity).sum(axis=1).mean()

    @jax.jit
    def update(state, reference, endpoints, times):
        loss, grads = jax.value_and_grad(loss_fn)(state.params, reference, endpoints, times)
        return state.apply_gradients(grads=grads), loss

    beta = 0.0 if bank is None else 1.0
    chain = jax.block_until_ready(initialize_chains(initial, beta))
    setup_seconds = target_setup_seconds + perf_counter() - setup_start
    train_start = perf_counter()
    assignment_seconds = 0.0
    online_acceptance = {"local": [], "global": []}
    history = []
    for iteration in range(1, args.train_steps + 1):
        train_key, transition_key, reference_key, time_key, bank_key = jax.random.split(train_key, 5)
        if bank is None:
            if beta < 1.0:
                new_beta = float(next_temperature(beta, log_ratios(chain.position), args.anneal_ess))
                if new_beta > beta:
                    beta = new_beta
                    chain = initialize_chains(chain.position, beta)
            chain, info = step_chains(transition_key, chain, iteration, train_state.params, beta)
            kind = "global" if iteration % (args.k_q + 1) == 0 else "local"
            online_acceptance[kind].append(float(info.is_accepted.mean()))
            particles = chain.position
        else:
            indices = jax.random.randint(bank_key, (args.particles,), 0, len(bank))
            particles = bank[indices]
        reference = jax.random.normal(reference_key, particles.shape)
        times = jax.random.uniform(time_key, (args.particles,))
        if pairing == "ot":
            assignment_start = perf_counter()
            particles = pair_endpoints(reference, particles, pairing)
            assignment_seconds += perf_counter() - assignment_start
        train_state, loss = update(train_state, reference, particles, times)
        loss_value = float(loss)
        if not np.isfinite(loss_value):
            raise RuntimeError(f"Non-finite training loss at iteration {iteration}")
        if iteration == 1 or iteration % 100 == 0 or iteration == args.train_steps:
            history.append({"iteration": iteration, "beta": beta, "loss": loss_value})
            print(f"{pairing}: update {iteration}/{args.train_steps} beta={beta:.6f} loss={loss_value:.4f}", flush=True)
    jax.block_until_ready(train_state.params)
    training_seconds = perf_counter() - train_start

    evaluation_start = perf_counter()
    flow_samples, flow_metrics = evaluate_flow(args, target, transform, train_state.params, eval_key)
    evaluation_seconds = perf_counter() - evaluation_start
    frozen, sampling_seconds = (None, 0.0) if not args.draws else frozen_sample(
        args, bridge, model.apply, integrate, initial, sample_key, train_state.params
    )
    diagnostics = None
    if frozen is not None:
        from ot_mfm.diagnostics import frozen_diagnostics
        diagnostics = frozen_diagnostics(frozen["samples"], args.example, centers=target.centers,
                                         variances=target.variances, weights=target.weights)
    total_seconds = setup_seconds + training_seconds + evaluation_seconds + sampling_seconds
    observable_ess = {} if diagnostics is None else {
        name: diagnostics["observables"][name]["ess_bulk"] for name in diagnostics["primary_observables"]
    }
    minimum_ess = min(observable_ess.values()) if observable_ess and None not in observable_ess.values() else None
    summary = dict(
        pairing=pairing,
        protocol="online" if bank is None else "fixed_bank",
        setup_seconds=setup_seconds,
        training_seconds=training_seconds,
        assignment_seconds=assignment_seconds,
        evaluation_seconds=evaluation_seconds,
        sampling_seconds=sampling_seconds,
        total_seconds=total_seconds,
        ess_per_total_second=None if minimum_ess is None else minimum_ess / total_seconds,
        ess_observables=list(observable_ess),
        final_training_beta=beta,
        production_beta=1.0 if frozen is not None else None,
        online_local_acceptance=mean_if_present(online_acceptance["local"]),
        online_global_acceptance=mean_if_present(online_acceptance["global"]),
        online_global_proposals=len(online_acceptance["global"]) * args.particles,
        frozen_local_acceptance=None if frozen is None else float(np.mean(frozen["local_acceptance"])),
        frozen_global_acceptance=None if frozen is None else float(np.mean(frozen["global_acceptance"])),
        frozen_global_proposals=0 if frozen is None else (args.burn + args.draws) * args.particles,
        ode_integrations_per_global_proposal=2,
        frozen_diagnostics=diagnostics,
        flow_metrics=flow_metrics,
        training_history=history,
    )
    output.mkdir()
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (output / "params.msgpack").write_bytes(to_bytes(train_state.params))
    np.save(output / "flow_samples.npy", flow_samples)
    if frozen is not None:
        np.savez_compressed(output / "samples.npz", **frozen)
    return summary


def frozen_sample(args, bridge, field, integrate, initial, sample_key, params):
    sampling_start = perf_counter()
    local_steps = args.production_local_steps
    options = upstream_options(args, local_steps)
    # The production MH kernel uses an exact trace even if training used HTE.
    options.hutchs = False
    move, initialize, _ = create_train_data_gn(bridge, field, integrate, options)

    @jax.jit
    def cycle(key, state, params):
        keys = jax.random.split(key, local_steps + 1)

        def local_move(index, carry):
            local_state, accepted = carry
            local_state, info = move(keys[index], local_state, index + 1, params, 1.0)
            return local_state, accepted + info.is_accepted.mean()

        state, local_rate = jax.lax.fori_loop(0, local_steps, local_move, (state, jnp.float32(0.0)))
        state, info = move(keys[-1], state, local_steps + 1, params, 1.0)
        return state, local_rate / local_steps, info.is_accepted.mean(), info.proposed_position

    # Common starts rule out initialization differences in paired production runs.
    chain = initialize(initial, 1.0)
    samples, local_acceptance, global_acceptance = [], [], []
    for index in range(args.burn + args.draws):
        sample_key, cycle_key = jax.random.split(sample_key)
        chain, local_rate, global_rate, proposed = cycle(cycle_key, chain, params)
        positions = np.asarray(chain.position)
        if not np.isfinite(positions).all() or not np.isfinite(np.asarray(proposed)).all():
            raise RuntimeError(f"Non-finite output in frozen cycle {index + 1}")
        if index >= args.burn:
            samples.append(positions)
            local_acceptance.append(float(local_rate))
            global_acceptance.append(float(global_rate))
    return {"samples": np.stack(samples), "local_acceptance": local_acceptance,
            "global_acceptance": global_acceptance}, perf_counter() - sampling_start


def mean_if_present(values):
    return float(np.mean(values)) if values else None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=tuple(TARGET_DEFAULTS), default="4-mode")
    parser.add_argument("--pairing", choices=("independent", "ot", "both"), default="both")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixed-bank", type=Path, help="NumPy .npy file of MCMC states of shape (..., dimension)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--train-steps", type=int, default=1000)
    parser.add_argument("--k-q", type=int, default=10, help="Local steps before each global proposal")
    parser.add_argument("--particles", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--fourier", type=int, default=128)
    parser.add_argument("--mala-step", type=float)
    parser.add_argument("--eval-samples", type=int, help="Direct-flow samples used in the paper diagnostics")
    parser.add_argument("--hutchs", action="store_true", help="Use the author's Hutchinson estimator in training and direct-flow evaluation")
    parser.add_argument("--anneal-ess", type=float, default=0.95)
    parser.add_argument("--sigma", type=float, default=1e-4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--burn", type=int, default=100, help="Frozen cycles discarded if production is enabled")
    parser.add_argument("--draws", type=int, default=0, help="Frozen cycles retained per chain (0 skips production)")
    parser.add_argument("--production-local-steps", type=int, default=5)
    args = parser.parse_args()
    args.dim, *defaults = TARGET_DEFAULTS[args.example]
    for key, default in zip(("particles", "width", "mala_step", "eval_samples"), defaults):
        if getattr(args, key) is None:
            setattr(args, key, default)
    if min(args.train_steps, args.k_q, args.particles, args.width, args.fourier, args.production_local_steps) < 1:
        parser.error("Training counts and model dimensions must be positive")
    if args.draws < 0 or args.eval_samples < 2 or not 0 <= args.seed < 2**32:
        parser.error("Require nonnegative draws, at least two evaluation samples and a uint32 seed")
    positive_scales = (args.mala_step, args.learning_rate, args.rtol, args.atol)
    if not np.isfinite(positive_scales).all() or min(positive_scales) <= 0 or args.burn < 0:
        parser.error("Burn-in must be nonnegative and step sizes and ODE tolerances must be positive")
    if not 0 < args.anneal_ess < 1 or not 0 <= args.sigma < 1:
        parser.error("Require 0 < anneal ESS < 1 and 0 <= sigma < 1")
    return args


def main():
    jax.config.update("jax_enable_x64", True)
    args = parse_args()
    target_setup_start = perf_counter()
    target = setup_target(args)
    bank = None
    if args.fixed_bank is not None:
        bank = np.load(args.fixed_bank, allow_pickle=False)
        if not isinstance(bank, np.ndarray) or bank.ndim < 2 or bank.shape[-1] != args.dim \
                or not bank.size or not np.isfinite(bank).all():
            raise ValueError("Fixed bank must be an .npy array of finite MCMC states with shape (..., dimension)")
        bank = jnp.asarray(bank.reshape(-1, args.dim), dtype=jnp.float64)
    target_setup_seconds = perf_counter() - target_setup_start
    args.out.mkdir(parents=True)
    configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    configuration.update(target_centers=None if target.centers is None else target.centers.tolist(),
                         annealing_base=target.base_name,
                         reference_scale=1.0, backend=jax.default_backend(), jax_version=jax.__version__)
    (args.out / "config.json").write_text(json.dumps(configuration, indent=2) + "\n")
    arms = ("independent", "ot") if args.pairing == "both" else (args.pairing,)
    for pairing in arms:
        result = run_arm(args, pairing, args.out / pairing, bank, target, target_setup_seconds)
        print(f"{pairing}: total {result['total_seconds']:.2f}s, flow metrics {result['flow_metrics']}", flush=True)


if __name__ == "__main__":
    main()
