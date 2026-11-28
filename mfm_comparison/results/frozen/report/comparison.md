# Paired OT-MFM comparison

Differences are OT minus reference. Each metric uses the same finite seed pairs for both means and their difference. OT versus IID is the primary comparison for the effect of OT pairing. Two-sided paired t intervals use at least two pairs. Relative differences use positive reference means and comparable nonnegative values. Runtime and ESS per second use verified exclusive-run pairs with matching per-metric timing scopes, environments, and budgets. Historical raw timings are retained in the run records. Frozen-chain comparisons require matching sampling protocols when available. Actual ODE work also requires matching solver settings. Mode ESS uses posterior component responsibilities in new records. Historical extended records use MAP mode indicators. Read mode switching together with ESS and mode weight accuracy. Assessments apply to individual intervals without multiplicity adjustment.

## 4-mode

Available runs include 1 original, 1 iid, 1 ot.

### OT versus IID (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| mode_weight_tv | 1/1 | 1 | 0.0664062 | 0.0576172 | 0.00878906 | +15.25% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **bulk_ess** | 1/1 | 1 | 107.172 | 146.084 | -38.9115 | -26.64% | — | Insufficient data |
| **tail_ess** | 0/1 | — | — | — | — | — | — | Insufficient data |
| rhat | 1/1 | 1 | 1.09978 | 1.08084 | 0.0189334 | — | — | Insufficient data |
| mode_switches | 1/1 | 1 | 190 | 196 | -6 | -3.06% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.314453 | 0.311523 | 0.00292969 | +0.94% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **ess_per_sampling_second** | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

No paired measurements available.

### OT versus ORIGINAL (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| mode_weight_tv | 1/1 | 1 | 0.0664062 | 0.0996094 | -0.0332031 | -33.33% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **bulk_ess** | 1/1 | 1 | 107.172 | 172.152 | -64.9799 | -37.75% | — | Insufficient data |
| **tail_ess** | 0/1 | — | — | — | — | — | — | Insufficient data |
| rhat | 1/1 | 1 | 1.09978 | 1.05694 | 0.0428408 | — | — | Insufficient data |
| mode_switches | 1/1 | 1 | 190 | 198 | -8 | -4.04% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.314453 | 0.316406 | -0.00195312 | -0.62% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **ess_per_sampling_second** | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

No paired measurements available.

## 4-mode (4-mode-k10)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus IID (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| mode_weight_tv | 1/1 | 1 | 0.121094 | 0.0966797 | 0.0244141 | +25.25% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **bulk_ess** | 1/1 | 1 | 102.555 | 100.986 | 1.56963 | +1.55% | — | Insufficient data |
| **tail_ess** | 0/1 | — | — | — | — | — | — | Insufficient data |
| rhat | 1/1 | 1 | 1.11068 | 1.11869 | -0.00801227 | — | — | Insufficient data |
| mode_switches | 1/1 | 1 | 186 | 196 | -10 | -5.10% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.308594 | 0.307617 | 0.000976562 | +0.32% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **ess_per_sampling_second** | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

No paired measurements available.

### OT versus ORIGINAL (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| mode_weight_tv | 1/1 | 1 | 0.121094 | 0.116211 | 0.00488281 | +4.20% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **bulk_ess** | 1/1 | 1 | 102.555 | 132.895 | -30.34 | -22.83% | — | Insufficient data |
| **tail_ess** | 0/1 | — | — | — | — | — | — | Insufficient data |
| rhat | 1/1 | 1 | 1.11068 | 1.10339 | 0.00728895 | — | — | Insufficient data |
| mode_switches | 1/1 | 1 | 186 | 192 | -6 | -3.12% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.308594 | 0.318359 | -0.00976562 | -3.07% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **ess_per_sampling_second** | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

No paired measurements available.

## gaussian-mixture (16-mode-k10)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus IID (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| mode_weight_tv | 1/1 | 1 | 0.0974286 | 0.0808031 | 0.0166255 | +20.58% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **ess_bulk_min** | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| ess_bulk_median | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| **ess_tail_min** | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| ess_mode_min | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| ess_mode_tail_min | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| ess_mode_responsibility_min | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| ess_mode_indicator_min | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| ess_mode_indicator_tail_min | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| bulk_ess | 1/1 | 1 | 118.321 | 88.0943 | 30.2268 | +34.31% | — | Insufficient data |
| tail_ess | 1/1 | 1 | 120.618 | 132.799 | -12.1808 | -9.17% | — | Insufficient data |
| rhat | 1/1 | 1 | 1.1011 | 1.15006 | -0.0489562 | — | — | Insufficient data |
| mode_switching_rate | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| mode_switches | 1/1 | 1 | 332 | 346 | -14 | -4.05% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.297852 | 0.318359 | -0.0205078 | -6.44% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **ess_per_sampling_second** | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| **ess_per_total_second** | 0/1 | — | — | — | — | — | — | Insufficient data |

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

No paired measurements available.

### OT versus ORIGINAL (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| mode_weight_tv | 1/1 | 1 | 0.0974286 | 0.0931138 | 0.00431483 | +4.63% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **ess_bulk_min** | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| ess_bulk_median | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| **ess_tail_min** | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| ess_mode_min | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| ess_mode_tail_min | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| ess_mode_responsibility_min | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| ess_mode_indicator_min | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| ess_mode_indicator_tail_min | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| bulk_ess | 1/1 | 1 | 118.321 | 74.7587 | 43.5624 | +58.27% | — | Insufficient data |
| tail_ess | 1/1 | 1 | 120.618 | 58.1194 | 62.4985 | +107.53% | — | Insufficient data |
| rhat | 1/1 | 1 | 1.1011 | 1.15795 | -0.0568442 | — | — | Insufficient data |
| mode_switching_rate | 0/1 | — | — | — | — | — | — | Evaluation protocol unavailable |
| mode_switches | 1/1 | 1 | 332 | 310 | 22 | +7.10% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.297852 | 0.276367 | 0.0214844 | +7.77% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **ess_per_sampling_second** | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| **ess_per_total_second** | 0/1 | — | — | — | — | — | — | Insufficient data |

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

No paired measurements available.

## gaussian-mixture (16-mode-k5000)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus IID (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| mode_weight_tv | 1/1 | 1 | 0.0690323 | 0.125901 | -0.0568691 | -45.17% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **bulk_ess** | 1/1 | 1 | 128.541 | 74.8468 | 53.6946 | +71.74% | — | Insufficient data |
| **tail_ess** | 1/1 | 1 | 138.396 | 57.7214 | 80.6746 | +139.77% | — | Insufficient data |
| rhat | 1/1 | 1 | 1.1239 | 1.15988 | -0.0359799 | — | — | Insufficient data |
| mode_switches | 1/1 | 1 | 347 | 314 | 33 | +10.51% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.311523 | 0.276367 | 0.0351562 | +12.72% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **ess_per_sampling_second** | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

No paired measurements available.

### OT versus ORIGINAL (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| mode_weight_tv | 1/1 | 1 | 0.0690323 | 0.112174 | -0.043142 | -38.46% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **bulk_ess** | 1/1 | 1 | 128.541 | 46.4775 | 82.0639 | +176.57% | — | Insufficient data |
| **tail_ess** | 1/1 | 1 | 138.396 | 63.5266 | 74.8695 | +117.86% | — | Insufficient data |
| rhat | 1/1 | 1 | 1.1239 | 1.25808 | -0.134181 | — | — | Insufficient data |
| mode_switches | 1/1 | 1 | 347 | 336 | 11 | +3.27% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.311523 | 0.287109 | 0.0244141 | +8.50% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **ess_per_sampling_second** | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

No paired measurements available.

#### Runtime breakdown

No paired measurements available.
