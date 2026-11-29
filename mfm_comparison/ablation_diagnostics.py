"""Comparable kernel discrepancies and full-chain diagnostics for a budget study."""

from functools import lru_cache
from hashlib import sha256
import json
from operator import index
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.special import logsumexp


UPSTREAM = Path(__file__).resolve().parents[1] / "mfm"
sys.path.insert(0, str(UPSTREAM))
from ot_mfm.diagnostics import frozen_diagnostics, minimum_complete, mixture_parameters


PAIR_BLOCK_ROWS = 128
BANDWIDTH_CALIBRATION_DRAWS = 512


def _target_key(case, parameters):
    return json.dumps([case, *(array.tolist() for array in parameters)], separators=(",", ":"))


def _draw_target(target_key, seed, count, purpose):
    # Separate streams keep the requested reference's prefixes stable as count changes.
    key = json.dumps(["sampling-budget-v1", purpose, target_key, seed], separators=(",", ":"))
    rng = np.random.SeedSequence(int.from_bytes(sha256(key.encode()).digest(), "big"))
    component_key, noise_key = rng.spawn(2)
    _, centers, variances, weights = json.loads(target_key)
    centers, variances, weights = map(np.asarray, (centers, variances, weights))
    indices = np.random.default_rng(component_key).choice(len(weights), size=count, p=weights / weights.sum())
    noise = np.random.default_rng(noise_key).normal(size=(count, centers.shape[1]))
    return centers[indices] + np.sqrt(variances[indices]) * noise


@lru_cache(maxsize=8)
def _bandwidth_squared(target_key):
    calibration = _draw_target(target_key, 0, BANDWIDTH_CALIBRATION_DRAWS, "bandwidth")
    bandwidth = float(np.median(pdist(calibration, metric="sqeuclidean")))
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Target calibration must have a finite positive squared bandwidth")
    return bandwidth


def _rbf_sum(x, y, bandwidth_squared):
    total = 0.0
    for first in range(0, len(x), PAIR_BLOCK_ROWS):
        block = cdist(x[first:first + PAIR_BLOCK_ROWS], y, metric="sqeuclidean")
        block *= -0.5 / bandwidth_squared
        np.exp(block, out=block)
        total += block.sum()
    return float(total)


@lru_cache(maxsize=8)
def _reference(target_key, seed, count):
    samples = _draw_target(target_key, seed, count, "reference")
    samples.setflags(write=False)
    bandwidth = _bandwidth_squared(target_key)
    return samples, _rbf_sum(samples, samples, bandwidth), sha256(samples.astype("<f8").tobytes()).hexdigest()


def _mixture_density_and_score(samples, centers, variances, weights, *, with_score):
    centered = samples[..., None, :] - centers
    precision_difference = centered / variances
    prior = np.full_like(weights, -np.inf)
    np.log(weights, out=prior, where=weights > 0)
    log_components = prior - 0.5 * (np.log(variances).sum(axis=-1) + (centered * precision_difference).sum(axis=-1))
    log_normalizer = logsumexp(log_components, axis=-1)
    density = log_normalizer - samples.shape[-1] * 0.5 * np.log(2 * np.pi)
    if not with_score:
        return density, None
    responsibilities = np.exp(log_components - log_normalizer[..., None])
    score = -(responsibilities[..., None] * precision_difference).sum(axis=-2)
    return density, score


def _imq_ksd(samples, scores):
    # Stein kernel from the upstream evaluator at IMQ scale 1 and power -1/2.
    sample_count, dimension = samples.shape
    score_on_sample = np.einsum("ij,ij->i", scores, samples)
    total = 0.0
    for first in range(0, sample_count, PAIR_BLOCK_ROWS):
        block = slice(first, first + PAIR_BLOCK_ROWS)
        distance2 = cdist(samples[block], samples, metric="sqeuclidean")
        base = 1.0 + distance2
        difference_dot = (score_on_sample[block, None] + score_on_sample[None, :]
                          - scores[block] @ samples.T - samples[block] @ scores.T)
        score_dot = scores[block] @ scores.T
        total += (-3.0 * distance2 / base ** 2.5
                  + (dimension + difference_dot) / base ** 1.5
                  + score_dot / np.sqrt(base)).sum()
    diagonal = dimension * sample_count + np.square(scores).sum()
    return float((total - diagonal) / (sample_count * (sample_count - 1))), float(total / sample_count**2)


def _draw_indices(draws, cap):
    # Exact integer midpoints of equally spaced bins, preserving all draws at cap.
    return ((2 * np.arange(cap) + 1) * draws) // (2 * cap)


def evaluate_budget(samples, *, case, seed, centers, variances, weights, log_target_density=None,
                    discrepancy_draws_per_chain=256, reference_draw_count=None):
    """Evaluate retained Gaussian-mixture MCMC draws in (draw, chain, coordinate) order.

    ESS, rank-split R-hat, and mode diagnostics use all retained draws with
    their chain layout intact. The RBF MMD squared and IMQ KSD U/V forms use
    identically sized evenly spaced within-chain subsets. A seed-specific exact
    target reference is shared across methods and budgets. Its RBF bandwidth
    comes from a separate target-only calibration, fixed across seeds.

    MMD and KSD are descriptive for the retained Markov chains. Autocorrelation
    means their off-diagonal forms need not be unbiased finite-sample estimates.
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 3 or min(samples.shape) < 1 or not np.isfinite(samples).all():
        raise ValueError("Samples must be finite and have shape (draw, chain, coordinate)")
    draws, chains, dimension = samples.shape
    discrepancy_draws_per_chain = index(discrepancy_draws_per_chain)
    if not 1 <= discrepancy_draws_per_chain <= draws:
        raise ValueError("The fixed discrepancy draw count per chain must fit the retained budget")
    sample_count = discrepancy_draws_per_chain * chains
    reference_count = sample_count if reference_draw_count is None else index(reference_draw_count)
    if min(sample_count, reference_count) < 2:
        raise ValueError("Kernel metrics require at least two draws and two reference draws")

    parameters = mixture_parameters(samples, centers, variances, weights)
    indices = _draw_indices(draws, discrepancy_draws_per_chain)
    pooled = samples[indices].reshape(sample_count, dimension)
    subset_log_density, scores = _mixture_density_and_score(pooled, *parameters, with_score=True)
    if log_target_density is None:
        if len(indices) == draws:
            log_target_density = subset_log_density.reshape(draws, chains)
        else:
            log_target_density, _ = _mixture_density_and_score(samples, *parameters, with_score=False)
    diagnostics = frozen_diagnostics(samples, "gaussian-mixture", centers=parameters[0], variances=parameters[1],
                                     weights=parameters[2], log_target_density=log_target_density)

    target = _target_key(case, parameters)
    bandwidth = _bandwidth_squared(target)
    reference, reference_sum, reference_hash = _reference(target, index(seed), reference_count)
    sample_sum = _rbf_sum(pooled, pooled, bandwidth)
    cross_sum = _rbf_sum(pooled, reference, bandwidth)
    mmd = ((sample_sum - sample_count) / (sample_count * (sample_count - 1))
           + (reference_sum - reference_count) / (reference_count * (reference_count - 1))
           - 2.0 * cross_sum / (sample_count * reference_count))
    ksd_u, ksd_v = _imq_ksd(pooled, scores)

    coordinates = diagnostics["coordinates"]
    mode = diagnostics["mode"]
    mode_rhat = [row["rhat"] for row in mode["responsibility_ess"]]
    density_ess = diagnostics["observables"]["log_target_density"]
    metrics = {
        "frozen_mmd": mmd, "frozen_ksd_u": ksd_u, "frozen_ksd_v": ksd_v,
        "rhat_max": coordinates["rhat_max"] if not coordinates["undefined_counts"]["rhat"] else None,
        "mode_rhat_max": max(mode_rhat) if mode_rhat and None not in mode_rhat else None,
        "ess_bulk_min": minimum_complete([row["ess_bulk"] for row in coordinates["per_coordinate"]]),
        "ess_tail_min": minimum_complete([row["ess_tail"] for row in coordinates["per_coordinate"]]),
        "ess_bulk_median": coordinates["bulk_ess_median"],
        "ess_log_density": density_ess["ess_bulk"], "ess_log_density_tail": density_ess["ess_tail"],
        "ess_mode_min": mode["responsibility_bulk_ess_min"],
        "ess_mode_responsibility_min": mode["responsibility_bulk_ess_min"],
        "ess_mode_tail_min": mode["responsibility_tail_ess_min"],
        "ess_mode_indicator_min": mode["indicator_bulk_ess_min"],
        "ess_mode_indicator_tail_min": mode["indicator_tail_ess_min"],
        "mode_switching_rate": diagnostics["mode_switching"]["overall_rate"],
        "mode_weight_tv": mode["weight_total_variation"],
    }
    return {
        "metrics": metrics,
        "diagnostics": diagnostics,
        "discrepancy_draw_indices": indices.tolist(),
        "kernel_protocol": {
            "draws_per_chain": discrepancy_draws_per_chain, "chains": chains, "sample_count": sample_count,
            "subset_rule": "integer midpoints of equally spaced retained-time bins in each chain",
            "reference_count": reference_count, "reference_sha256": reference_hash,
            "reference_sampler": "exact iid Gaussian mixture with PCG64 keyed by target and evaluation seed",
            "target_sha256": sha256(target.encode()).hexdigest(),
            "mmd": {"estimator": "off-diagonal squared MMD", "kernel": "RBF", "bandwidth_squared": bandwidth,
                    "bandwidth_calibration": "median squared pair distance from independent target-only draws",
                    "bandwidth_calibration_draws": BANDWIDTH_CALIBRATION_DRAWS},
            "ksd": {"estimator": "U and V forms", "kernel": "IMQ", "scale": 1.0, "power": -0.5,
                    "score": "analytic Gaussian-mixture log density gradient"},
        },
    }
