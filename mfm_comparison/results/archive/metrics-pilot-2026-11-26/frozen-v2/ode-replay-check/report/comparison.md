# Paired OT-MFM comparison

Differences are OT minus reference. Each metric uses the same finite seed pairs for both means and their difference. OT versus IID is the primary comparison for the effect of OT pairing. Two-sided paired t intervals use at least two pairs. Relative differences use positive reference means and comparable nonnegative values. Runtime and ESS per second use verified exclusive-run pairs with matching per-metric timing scopes, environments, and budgets. Historical raw timings are retained in the run records. Frozen-chain comparisons require matching sampling protocols when available. Actual ODE work also requires matching solver settings. Read mode switching together with ESS and mode weight accuracy. Assessments apply to individual intervals without multiplicity adjustment.

## 4-mode (4-mode-k5000 | frozen-v2 n16 b32 d64 q5)

Available runs include 1 original, 1 iid, 1 ot.

### OT versus IID (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 1 | 0.00398691 | 0.00393717 | 4.97397e-05 | +1.26% | — | Insufficient data |
| ksd_u | 1/1 | 1 | 0.00888793 | 0.00589966 | 0.00298827 | +50.65% | — | Insufficient data |
| ksd_v | 1/1 | 1 | 0.00925374 | 0.00623981 | 0.00301393 | +48.30% | — | Insufficient data |
| mode_weight_tv | 1/1 | 1 | 0.0664062 | 0.0576172 | 0.00878906 | +15.25% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_bulk_min | 1/1 | 1 | 149.742 | 156.225 | -6.48273 | -4.15% | — | Insufficient data |
| ess_bulk_median | 1/1 | 1 | 178.477 | 209.487 | -31.0096 | -14.80% | — | Insufficient data |
| ess_tail_min | 1/1 | 1 | 693.325 | 698.078 | -4.75314 | -0.68% | — | Insufficient data |
| ess_log_density | 1/1 | 1 | 815.525 | 819.938 | -4.413 | -0.54% | — | Insufficient data |
| ess_log_density_tail | 1/1 | 1 | 918.956 | 776.773 | 142.183 | +18.30% | — | Insufficient data |
| ess_mode_min | 1/1 | 1 | 83.1448 | 108.072 | -24.9275 | -23.07% | — | Insufficient data |
| ess_mode_tail_min | 1/1 | 1 | 83.1448 | 108.072 | -24.9275 | -23.07% | — | Insufficient data |
| bulk_ess | 1/1 | 1 | 112.997 | 151.18 | -38.183 | -25.26% | — | Insufficient data |
| tail_ess | 1/1 | 1 | 380.758 | 457.667 | -76.9094 | -16.80% | — | Insufficient data |
| rhat | 1/1 | 1 | 1.09978 | 1.08084 | 0.0189334 | — | — | Insufficient data |
| mode_switching_rate | 1/1 | 1 | 0.188492 | 0.194444 | -0.00595238 | -3.06% | — | Insufficient data |
| local_mode_switching_rate | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| global_mode_switching_rate | 1/1 | 1 | 0.188492 | 0.194444 | -0.00595238 | -3.06% | — | Insufficient data |
| mode_switches | 1/1 | 1 | 190 | 196 | -6 | -3.06% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.314453 | 0.311523 | 0.00292969 | +0.94% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_per_sampling_second | 1/1 | 1 | 7.38267 | 8.47571 | -1.09304 | -12.90% | — | Insufficient data |
| ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| mode_ess_per_sampling_second | 1/1 | 1 | 4.09925 | 5.86327 | -1.76402 | -30.09% | — | Insufficient data |
| mode_ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ode_steps_mean | 1/1 | 1 | 30.2168 | 37.2305 | -7.01367 | -18.84% | — | Insufficient data |
| ode_steps_median | 1/1 | 1 | 28 | 37 | -9 | -24.32% | — | Insufficient data |
| ode_steps_total | 1/1 | 1 | 92826 | 114372 | -21546 | -18.84% | — | Insufficient data |
| nfe_mean | 1/1 | 1 | 183.301 | 225.383 | -42.082 | -18.67% | — | Insufficient data |
| nfe_median | 1/1 | 1 | 170 | 224 | -54 | -24.11% | — | Insufficient data |
| nfe_total | 1/1 | 1 | 563100 | 692376 | -129276 | -18.67% | — | Insufficient data |

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| wall_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| assignment_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| frozen_setup_seconds | 1/1 | 1 | 0.983492 | 1.01827 | -0.0347743 | -3.42% | — | Insufficient data |
| frozen_compile_seconds | 1/1 | 1 | 3.43518 | 3.2909 | 0.144282 | +4.38% | — | Insufficient data |
| frozen_burnin_seconds | 1/1 | 1 | 10.3236 | 9.35732 | 0.966327 | +10.33% | — | Insufficient data |
| frozen_sampling_seconds | 1/1 | 1 | 20.2829 | 18.4321 | 1.85085 | +10.04% | — | Insufficient data |
| end_to_end_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

### OT versus ORIGINAL (1 common seeds)

#### Distribution accuracy

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **mmd** | 1/1 | 1 | 0.00398691 | 0.00438276 | -0.000395852 | -9.03% | — | Insufficient data |
| ksd_u | 1/1 | 1 | 0.00888793 | 0.00913073 | -0.0002428 | -2.66% | — | Insufficient data |
| ksd_v | 1/1 | 1 | 0.00925374 | 0.0094907 | -0.000236954 | -2.50% | — | Insufficient data |
| mode_weight_tv | 1/1 | 1 | 0.0664062 | 0.0996094 | -0.0332031 | -33.33% | — | Insufficient data |

#### MCMC mixing and effective sample size

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_bulk_min | 1/1 | 1 | 149.742 | 234.622 | -84.8799 | -36.18% | — | Insufficient data |
| ess_bulk_median | 1/1 | 1 | 178.477 | 246.165 | -67.6883 | -27.50% | — | Insufficient data |
| ess_tail_min | 1/1 | 1 | 693.325 | 731.636 | -38.3109 | -5.24% | — | Insufficient data |
| ess_log_density | 1/1 | 1 | 815.525 | 791.186 | 24.3392 | +3.08% | — | Insufficient data |
| ess_log_density_tail | 1/1 | 1 | 918.956 | 707.648 | 211.309 | +29.86% | — | Insufficient data |
| ess_mode_min | 1/1 | 1 | 83.1448 | 155.91 | -72.765 | -46.67% | — | Insufficient data |
| ess_mode_tail_min | 1/1 | 1 | 83.1448 | 155.91 | -72.765 | -46.67% | — | Insufficient data |
| bulk_ess | 1/1 | 1 | 112.997 | 172.152 | -59.1554 | -34.36% | — | Insufficient data |
| tail_ess | 1/1 | 1 | 380.758 | 454.416 | -73.6582 | -16.21% | — | Insufficient data |
| rhat | 1/1 | 1 | 1.09978 | 1.05694 | 0.0428408 | — | — | Insufficient data |
| mode_switching_rate | 1/1 | 1 | 0.188492 | 0.196429 | -0.00793651 | -4.04% | — | Insufficient data |
| local_mode_switching_rate | 1/1 | 1 | 0 | 0 | 0 | — | — | Insufficient data |
| global_mode_switching_rate | 1/1 | 1 | 0.188492 | 0.196429 | -0.00793651 | -4.04% | — | Insufficient data |
| mode_switches | 1/1 | 1 | 190 | 198 | -8 | -4.04% | — | Insufficient data |
| global_acceptance | 1/1 | 1 | 0.314453 | 0.316406 | -0.00195312 | -0.62% | — | Insufficient data |

#### Computational sampling efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ess_per_sampling_second | 1/1 | 1 | 7.38267 | 12.311 | -4.92835 | -40.03% | — | Insufficient data |
| ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| mode_ess_per_sampling_second | 1/1 | 1 | 4.09925 | 8.18085 | -4.08161 | -49.89% | — | Insufficient data |
| mode_ess_per_total_second | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |

#### ODE integration efficiency

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| ode_steps_mean | 1/1 | 1 | 30.2168 | 36.2894 | -6.07259 | -16.73% | — | Insufficient data |
| ode_steps_median | 1/1 | 1 | 28 | 37 | -9 | -24.32% | — | Insufficient data |
| ode_steps_total | 1/1 | 1 | 92826 | 111481 | -18655 | -16.73% | — | Insufficient data |
| nfe_mean | 1/1 | 1 | 183.301 | 219.736 | -36.4355 | -16.58% | — | Insufficient data |
| nfe_median | 1/1 | 1 | 170 | 224 | -54 | -24.11% | — | Insufficient data |
| nfe_total | 1/1 | 1 | 563100 | 675030 | -111930 | -16.58% | — | Insufficient data |

#### Runtime breakdown

| Metric | Pairs | Seeds | OT mean | Reference mean | Difference | Relative difference | 95% paired interval | Assessment |
|---|---:|---|---:|---:|---:|---:|---:|---|
| training_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| wall_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
| frozen_setup_seconds | 1/1 | 1 | 0.983492 | 1.07338 | -0.0898863 | -8.37% | — | Insufficient data |
| frozen_compile_seconds | 1/1 | 1 | 3.43518 | 3.68482 | -0.249643 | -6.77% | — | Insufficient data |
| frozen_burnin_seconds | 1/1 | 1 | 10.3236 | 9.90803 | 0.415618 | +4.19% | — | Insufficient data |
| frozen_sampling_seconds | 1/1 | 1 | 20.2829 | 19.0579 | 1.22505 | +6.43% | — | Insufficient data |
| end_to_end_seconds | 0/1 | — | — | — | — | — | — | Timing metadata unavailable |
