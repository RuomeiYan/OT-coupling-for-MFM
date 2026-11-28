"""Diagnostics for retained frozen Markov-chain draws."""

import numpy as np
from scipy.special import logsumexp, ndtri
from scipy.stats import rankdata


def rank_normalize(values):
    ranks = rankdata(values, method="average").reshape(values.shape)
    return ndtri((ranks - 0.375) / (values.size + 0.25))


def split_chains(values):
    half = len(values) // 2
    return np.concatenate((values[:half], values[-half:]), axis=1)


def chain_variance(values):
    draws = len(values)
    means = values.mean(axis=0)
    within = float(values.var(axis=0, ddof=1).mean()) if np.any(values != values[0]) else 0.0
    pooled = (draws - 1) / draws * within + float(means.var(ddof=1))
    return within, pooled


def split_rhat(values):
    within, pooled = chain_variance(values)
    return float(np.sqrt(pooled / within)) if within > 0 else None


def geyer_ess(values, *, allow_constant=False):
    """Estimate ESS with Geyer's initial positive and monotone sequences."""
    draws, chains = values.shape
    total = draws * chains
    if allow_constant and values.max() == values.min():
        return float(total)
    within, pooled = chain_variance(values)
    if within <= 0 or pooled <= 0:
        return None

    centered = values - values.mean(axis=0)
    size = 1 << (2 * draws - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=size, axis=0)
    autocovariance = np.fft.irfft(np.abs(spectrum) ** 2, n=size, axis=0)[:draws].mean(axis=1) / draws
    correlations = 1 - (within - autocovariance) / pooled
    correlations[0] = 1.0

    # The last inspected even lag contributes half weight, matching ArviZ.
    later_even = np.arange(2, draws - 2, 2)
    first_pair = correlations[0] + correlations[1]
    time = 0.0
    if first_pair > 0 and later_even.size:
        later_pairs = correlations[later_even] + correlations[later_even + 1]
        nonpositive = np.flatnonzero(later_pairs <= 0)
        last = nonpositive[0] if nonpositive.size else len(later_pairs) - 1
        pairs = np.r_[first_pair, later_pairs[:last]]
        boundary = correlations[later_even[last]]
        if boundary < 0 and later_pairs[last] < 0:
            boundary = 0
        time = -1 + 2 * np.minimum.accumulate(pairs).sum() + boundary
    return float(total / max(time, 1 / np.log10(total)))


def scalar_diagnostics(values):
    """Summarize one observable from an array shaped (draw, chain)."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) == 0:
        raise ValueError("An observable must have shape (draw, chain)")
    draws, chains = values.shape
    result = {"ess_bulk": None, "ess_tail": None, "rhat": None, "constant_chains": None}
    if not np.isfinite(values).all():
        result["status"] = "nonfinite_draws"
        return result
    constant_chains = int(np.count_nonzero(np.all(values == values[0], axis=0)))
    result["constant_chains"] = constant_chains
    if draws < 8 or chains < 2:
        result["status"] = "too_few_draws_or_chains"
        return result
    if constant_chains == chains:
        result["status"] = "all_chains_constant"
        return result

    split = split_chains(values)
    ranked = rank_normalize(split)
    folded = rank_normalize(np.abs(split - np.median(split)))
    rank_rhat, fold_rhat = split_rhat(ranked), split_rhat(folded)
    rhats = [value for value in (rank_rhat, fold_rhat) if value is not None]
    lower, upper = np.quantile(values, [0.05, 0.95])
    lower_indicator, upper_indicator = split <= lower, split <= upper
    lower_ess = geyer_ess(lower_indicator, allow_constant=True)
    upper_ess = geyer_ess(upper_indicator, allow_constant=True)

    result["ess_bulk"] = geyer_ess(ranked)
    result["ess_tail"] = min(lower_ess, upper_ess) if lower_ess is not None and upper_ess is not None else None
    result["rhat"] = max(rhats) if rhats else None
    if result["ess_bulk"] is None:
        result["status"] = "constant_split_chains"
    elif constant_chains:
        result["status"] = "some_chains_constant"
    elif result["ess_tail"] is None:
        result["status"] = "tail_indicator_constant"
    else:
        result["status"] = "ok"
    return result


def aggregate_coordinates(samples):
    diagnostics = [{"coordinate": index, **scalar_diagnostics(samples[..., index])}
                   for index in range(samples.shape[-1])]
    summary = {"undefined_counts": {}, "per_coordinate": diagnostics}
    summary["coordinates_with_constant_chains"] = sum((row["constant_chains"] or 0) > 0 for row in diagnostics)
    for metric in ("ess_bulk", "ess_tail", "rhat"):
        available = [row[metric] for row in diagnostics if row[metric] is not None]
        summary["undefined_counts"][metric] = len(diagnostics) - len(available)
        if metric == "rhat":
            summary["rhat_max"] = max(available) if available else None
        else:
            prefix = "bulk_ess" if metric == "ess_bulk" else "tail_ess"
            summary[f"{prefix}_min"] = min(available) if available else None
            summary[f"{prefix}_median"] = float(np.median(available)) if available else None
    return summary


def mixture_parameters(samples, centers, variances, weights):
    centers = np.asarray(centers, dtype=float)
    variances = np.asarray(variances, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (centers.ndim != 2 or not len(centers) or centers.shape[-1] != samples.shape[-1]
            or variances.shape != centers.shape or weights.shape != (len(centers),)
            or not all(np.isfinite(values).all() for values in (centers, variances, weights))
            or np.any(variances <= 0) or np.any(weights < 0) or not np.isclose(weights.sum(), 1.0)):
        raise ValueError("Invalid diagonal Gaussian mixture parameters")
    return centers, variances, weights


def mixture_responsibilities(samples, centers, variances, weights):
    log_weights = np.full_like(weights, -np.inf)
    np.log(weights, out=log_weights, where=weights > 0)
    log_probabilities = np.stack([
        log_weight - 0.5 * (np.log(variance).sum() + (np.square(samples - center) / variance).sum(axis=-1))
        for center, variance, log_weight in zip(centers, variances, log_weights, strict=True)
    ], axis=-1)
    return np.exp(log_probabilities - logsumexp(log_probabilities, axis=-1, keepdims=True))


def minimum_complete(values):
    return min(values) if values and all(value is not None for value in values) else None


def summarize_responsibilities(responsibilities, weights):
    estimated_weights = responsibilities.mean(axis=(0, 1))
    absolute_errors = np.abs(estimated_weights - weights)
    labels = responsibilities.argmax(axis=-1)
    observables = {f"component_responsibility_{index}": responsibilities[..., index] for index in range(len(weights))}
    indicators = [{"mode": index, **scalar_diagnostics(labels == index)} for index in range(len(weights))]
    mode = {
        "target_weights": weights.tolist(),
        "estimated_weights": estimated_weights.tolist(),
        "weight_total_variation": float(absolute_errors.sum() / 2),
        "weight_absolute_error_by_mode": absolute_errors.tolist(),
        "map_mode_occupancy": (np.bincount(labels.ravel(), minlength=len(weights)) / labels.size).tolist(),
        "map_mode_switches_by_chain": np.count_nonzero(labels[1:] != labels[:-1], axis=0).tolist(),
        "map_modes_visited_by_chain": [len(np.unique(chain)) for chain in labels.T],
        "indicator_ess": indicators,
        "indicator_bulk_ess_min": minimum_complete([item["ess_bulk"] for item in indicators]),
        "indicator_tail_ess_min": minimum_complete([item["ess_tail"] for item in indicators]),
    }
    return observables, mode, labels


def mixture_observables(samples, centers, variances, weights):
    parameters = mixture_parameters(samples, centers, variances, weights)
    observables, mode, _ = summarize_responsibilities(mixture_responsibilities(samples, *parameters), parameters[2])
    return observables, mode


def switch_summary(changes):
    """Compute per-chain and pooled switching rates from paired states."""
    counts = np.count_nonzero(changes, axis=tuple(range(changes.ndim - 1)))
    chains = changes.shape[-1]
    transitions = changes.size // chains
    return {
        "overall_rate": float(counts.sum() / changes.size) if transitions else None,
        "per_chain_rates": (counts / transitions).tolist() if transitions else [None] * chains,
        "switches_by_chain": counts.tolist(),
        "transitions_per_chain": transitions,
    }


def mode_switching(samples, labels, parameters, pre_global_states, local_transition_states):
    summary = switch_summary(labels[1:] != labels[:-1])
    summary["status"] = "available" if len(labels) > 1 else "too_few_draws"
    summary["by_update"] = {"status": "intermediate_states_unavailable"}
    if local_transition_states is not None:
        states = np.asarray(local_transition_states)
        if (states.ndim != 4 or states.shape[0] != len(samples) or states.shape[1] < 2
                or states.shape[2:] != samples.shape[1:] or not np.isfinite(states).all()
                or not np.array_equal(states[1:, 0], samples[:-1])):
            raise ValueError("Local trajectories must start at the preceding retained state")
        if pre_global_states is not None and not np.array_equal(states[:, -1], pre_global_states):
            raise ValueError("Local trajectories must end at the pre-global state")
        local_modes = mixture_responsibilities(states[1:], *parameters).argmax(axis=-1)
        summary["by_update"] = {
            "status": "available",
            "local": switch_summary(local_modes[:, 1:] != local_modes[:, :-1]),
            "global": switch_summary(local_modes[:, -1] != labels[1:]),
        }
    elif pre_global_states is not None:
        states = np.asarray(pre_global_states)
        if states.shape != samples.shape or not np.isfinite(states).all():
            raise ValueError("Pre-global states must have the same shape as retained samples")
        before_global = mixture_responsibilities(states[1:], *parameters).argmax(axis=-1)
        summary["by_update"] = {
            "status": "individual_local_steps_unavailable",
            "local_block": switch_summary(before_global != labels[:-1]),
            "global": switch_summary(before_global != labels[1:]),
        }
    return summary


def frozen_diagnostics(samples, example, *, centers=None, variances=None, weights=None,
                       log_target_density=None, pre_global_states=None, local_transition_states=None):
    """Summarize retained (draw, chain, dimension) states and optional transitions."""
    samples = np.asarray(samples)
    if samples.ndim != 3 or min(samples.shape) < 1 or not np.isfinite(samples).all():
        raise ValueError("Samples must be finite and have shape (draw, chain, dimension)")
    draws, chains, dimension = samples.shape
    output = {"draws": draws, "chains": chains, "dimension": dimension, "coordinates": aggregate_coordinates(samples),
              "ess_estimator": "rank_normalized_split_geyer", "mode_switching": {"status": "not_applicable"},
              "mode_weight_accuracy": {"status": "not_applicable"}}
    observables = {}
    if example in ("4-mode", "gaussian-mixture"):
        if all(value is None for value in (centers, variances, weights)):
            output["mode_switching"] = {"status": "mixture_parameters_unavailable"}
            output["mode_weight_accuracy"] = {"status": "mixture_parameters_unavailable"}
        else:
            parameters = mixture_parameters(samples, centers, variances, weights)
            responsibilities = mixture_responsibilities(samples, *parameters)
            observables, output["mode"], labels = summarize_responsibilities(responsibilities, parameters[2])
            output["mode_switching"] = mode_switching(samples, labels, parameters, pre_global_states,
                                                      local_transition_states)
            output["mode_weight_accuracy"] = {
                "status": "available",
                "estimator": "mean_posterior_component_responsibility",
            }
    elif example == "phi-four":
        field_mean = samples.mean(axis=-1)
        phase = field_mean > 0
        observables = {"field_mean": field_mean, "positive_phase": phase}
        output["phase"] = {
            "positive_fraction": float(phase.mean()),
            "switches_by_chain": np.count_nonzero(phase[1:] != phase[:-1], axis=0).tolist(),
        }
    elif example == "pines":
        observables = {"log_total_intensity": logsumexp(samples, axis=-1) - np.log(dimension)}

    output["primary_observables"] = list(observables)
    output["observables"] = {name: scalar_diagnostics(values) for name, values in observables.items()}
    if mode := output.get("mode"):
        responsibilities = [
            {"mode": index, **output["observables"][f"component_responsibility_{index}"]}
            for index in range(len(mode["target_weights"]))
        ]
        mode["responsibility_ess"] = responsibilities
        mode["responsibility_bulk_ess_min"] = minimum_complete([row["ess_bulk"] for row in responsibilities])
        mode["responsibility_tail_ess_min"] = minimum_complete([row["ess_tail"] for row in responsibilities])
    if log_target_density is not None:
        values = np.asarray(log_target_density)
        if values.shape != samples.shape[:2]:
            raise ValueError("Log target density must have shape (draw, chain)")
        output["observables"]["log_target_density"] = scalar_diagnostics(values)
    return output
