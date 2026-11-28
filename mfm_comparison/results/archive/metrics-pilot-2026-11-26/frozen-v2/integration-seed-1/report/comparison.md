# Paired OT-MFM comparison

Differences are OT minus reference. Each metric uses the same finite seed pairs for both means and their difference. OT versus IID is the primary comparison for the effect of OT pairing. Two-sided paired t intervals use at least two pairs. Relative differences use positive reference means and comparable nonnegative values. Runtime and ESS per second use verified exclusive-run pairs with matching per-metric timing scopes, environments, and budgets. Historical raw timings are retained in the run records. Frozen-chain comparisons require matching sampling protocols when available. Actual ODE work also requires matching solver settings. Read mode switching together with ESS and mode weight accuracy. Assessments apply to individual intervals without multiplicity adjustment.

## 4-mode (4-mode-k5000 | frozen-v2 n4 b2 d8 q5)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus IID (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 1 | 0.00398691 | 0.00393717 | 4.97397e-05 | +1.26% | — | Insufficient data |
| ksd_u | 1/1 | 1 | 0.00888793 | 0.00589966 | 0.00298827 | +50.65% | — | Insufficient data |
| ksd_v | 1/1 | 1 | 0.00925374 | 0.00623981 | 0.00301393 | +48.30% | — | Insufficient data |
| mode_weight_tv | 1/1 | 1 | 0.46875 | 0.3125 | 0.15625 | +50.00% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_bulk_min | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_bulk_median | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_tail_min | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_log_density | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_log_density_tail | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| bulk_ess | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| tail_ess | 1/1 | 1 | 32 | 32 | 0 | +0.00% | — | Insufficient data |
| rhat | 1/1 | 1 | 2.83328 | 3.62803 | -0.794754 | — | — | Insufficient data |
| mode_switching_rate | 1/1 | 1 | 0.0357143 | 0.107143 | -0.0714286 | -66.67% | — | Insufficient data |
| local_mode_switching_rate | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| global_mode_switching_rate | 1/1 | 1 | 0.0357143 | 0.107143 | -0.0714286 | -66.67% | — | Insufficient data |
| mode_switches | 1/1 | 1 | 1 | 3 | -2 | -66.67% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.25 | 0.3125 | -0.0625 | -20.00% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_per_sampling_second | 1/1 | 1 | 64.6044 | 56.9309 | 7.67343 | +13.48% | — | Insufficient data |
| ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ode_steps_mean | 1/1 | 1 | 21.325 | 28.7875 | -7.4625 | -25.92% | — | Insufficient data |
| ode_steps_median | 1/1 | 1 | 18.5 | 28 | -9.5 | -33.93% | — | Insufficient data |
| ode_steps_total | 1/1 | 1 | 1706 | 2303 | -597 | -25.92% | — | Insufficient data |
| nfe_mean | 1/1 | 1 | 129.95 | 174.725 | -44.775 | -25.63% | — | Insufficient data |
| nfe_median | 1/1 | 1 | 113 | 170 | -57 | -33.53% | — | Insufficient data |
| nfe_total | 1/1 | 1 | 10396 | 13978 | -3582 | -25.63% | — | Insufficient data |

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| wall_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| assignment_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| frozen_setup_seconds | 1/1 | 1 | 0.968003 | 0.989115 | -0.0211128 | -2.13% | — | Insufficient data |
| frozen_compile_seconds | 1/1 | 1 | 2.82664 | 2.94037 | -0.113732 | -3.87% | — | Insufficient data |
| frozen_burnin_seconds | 1/1 | 1 | 0.119721 | 0.188447 | -0.068726 | -36.47% | — | Insufficient data |
| frozen_sampling_seconds | 1/1 | 1 | 0.745535 | 0.846022 | -0.100487 | -11.88% | — | Insufficient data |
| end_to_end_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

### OT versus ORIGINAL (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 1 | 0.00398691 | 0.00438276 | -0.000395852 | -9.03% | — | Insufficient data |
| ksd_u | 1/1 | 1 | 0.00888793 | 0.00913073 | -0.0002428 | -2.66% | — | Insufficient data |
| ksd_v | 1/1 | 1 | 0.00925374 | 0.0094907 | -0.000236954 | -2.50% | — | Insufficient data |
| mode_weight_tv | 1/1 | 1 | 0.46875 | 0.40625 | 0.0625 | +15.38% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_bulk_min | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_bulk_median | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_tail_min | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_log_density | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| ess_log_density_tail | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| bulk_ess | 1/1 | 1 | 48.1648 | 48.1648 | 0 | +0.00% | — | Insufficient data |
| tail_ess | 1/1 | 1 | 32 | 32 | 0 | +0.00% | — | Insufficient data |
| rhat | 1/1 | 1 | 2.83328 | 2.85357 | -0.0202888 | — | — | Insufficient data |
| mode_switching_rate | 1/1 | 1 | 0.0357143 | 0.0357143 | 0 | +0.00% | — | Insufficient data |
| local_mode_switching_rate | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| global_mode_switching_rate | 1/1 | 1 | 0.0357143 | 0.0357143 | 0 | +0.00% | — | Insufficient data |
| mode_switches | 1/1 | 1 | 1 | 1 | 0 | +0.00% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.25 | 0.25 | 0 | +0.00% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_per_sampling_second | 1/1 | 1 | 64.6044 | 57.5108 | 7.09359 | +12.33% | — | Insufficient data |
| ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ode_steps_mean | 1/1 | 1 | 21.325 | 29.3 | -7.975 | -27.22% | — | Insufficient data |
| ode_steps_median | 1/1 | 1 | 18.5 | 29 | -10.5 | -36.21% | — | Insufficient data |
| ode_steps_total | 1/1 | 1 | 1706 | 2344 | -638 | -27.22% | — | Insufficient data |
| nfe_mean | 1/1 | 1 | 129.95 | 177.8 | -47.85 | -26.91% | — | Insufficient data |
| nfe_median | 1/1 | 1 | 113 | 176 | -63 | -35.80% | — | Insufficient data |
| nfe_total | 1/1 | 1 | 10396 | 14224 | -3828 | -26.91% | — | Insufficient data |

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| wall_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| frozen_setup_seconds | 1/1 | 1 | 0.968003 | 1.01641 | -0.0484103 | -4.76% | — | Insufficient data |
| frozen_compile_seconds | 1/1 | 1 | 2.82664 | 3.04653 | -0.219888 | -7.22% | — | Insufficient data |
| frozen_burnin_seconds | 1/1 | 1 | 0.119721 | 0.122364 | -0.00264321 | -2.16% | — | Insufficient data |
| frozen_sampling_seconds | 1/1 | 1 | 0.745535 | 0.837492 | -0.091957 | -10.98% | — | Insufficient data |
| end_to_end_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
